"""Adapter for the FFNO (Factorized Fourier Neural Operator) model.

`models/FFNO/FFNO.py`, `models/FFNO/utils/feedforward.py`, and
`models/FFNO/utils/linear.py` are vendored from
https://github.com/Naman-Choudhary-AI-ML/pregenerating-pde and left unmodified.

Native interface summary
------------------------
`FFNO` (`models/FFNO/FFNO.py`):
    model = FFNO(input_dim=6, output_dim=3, modes_x=12, modes_y=12, width=64, ...)
    y = model(x)
        # x: (B, Nx, Ny, 6) float32 — [Ux, Uy, P, Re, SDF, ValidMask]
        # y: (B, Nx, Ny, output_dim) float32 — masked by ValidMask

For compatibility with both FFNO's native 4D channel-last layout and the
framework's 5D window layout `(T, B, C, Nx, Ny)`, `forward()` accepts:
  - `(B, Nx, Ny, 6)` directly -> returns `(B, Nx, Ny, output_dim)`
  - `(T, B, C, Nx, Ny)` -> takes last frame, packs to 6 channels with an
    all-ones ValidMask if `C < 6`, runs `FFNO`, and returns `(B, output_dim, Nx, Ny)`.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import torch
from torch import Tensor
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present

from core.base_model import (
    BaseModel,
    CanonicalSample,
    Mode,
    ModelMetadata,
    TrainingResult,
    WeightSource,
    register,
)

# Expose vendored FFNO helper modules under `utils.feedforward` and
# `utils.linear` so unmodified `FFNO.py` imports resolve cleanly without
# clobbering SciFMBench's own `utils` package.
from .utils import feedforward as _ffno_feedforward
from .utils import linear as _ffno_linear

sys.modules.setdefault("utils.linear", _ffno_linear)
sys.modules.setdefault("utils.feedforward", _ffno_feedforward)

# Vendored, unmodified.
from .FFNO import FFNO  # noqa: E402


# --- Defaults -------------------------------------------------------------

_FFNO_DEFAULTS: Dict[str, Any] = dict(
    input_dim=6,         # fixed by vendored FFNO: [Ux, Uy, P, Re, SDF, ValidMask]
    output_dim=3,        # [Ux, Uy, P] by default
    modes_x=12,
    modes_y=12,
    width=64,
    n_layers=4,
    factor=4,
    n_ff_layers=2,
    share_weight=True,
    ff_weight_norm=True,
    layer_norm=False,
)

_FFNO_KEYS = tuple(_FFNO_DEFAULTS.keys())


def _pack_to_6_channels(x_bhwc: Tensor) -> Tensor:
    """Pack `(B, Nx, Ny, C)` into FFNO's 6-channel `[Ux, Uy, P, Re, SDF, ValidMask]`."""
    c = x_bhwc.shape[-1]
    if c == 6:
        return x_bhwc
    if c > 6:
        return x_bhwc[..., :6]
    B, Nx, Ny, _ = x_bhwc.shape
    phys = torch.zeros(B, Nx, Ny, 5, dtype=x_bhwc.dtype, device=x_bhwc.device)
    n_copy = min(c, 5)
    phys[..., :n_copy] = x_bhwc[..., :n_copy]
    mask = torch.ones(B, Nx, Ny, 1, dtype=x_bhwc.dtype, device=x_bhwc.device)
    return torch.cat([phys, mask], dim=-1)


# --- Adapter --------------------------------------------------------------


@register
class FFNOAdapter(BaseModel):
    """Thin adapter around the vendored `FFNO` model."""

    metadata = ModelMetadata(
        name="FFNO",
        family="factorized_fourier_neural_operator",
        supported_modes=[Mode.FROM_SCRATCH, Mode.FINETUNE, Mode.ZERO_SHOT],
        default_mode=Mode.FROM_SCRATCH,
        native_input_layout=(
            "(B, Nx, Ny, 6) float32 — [Ux, Uy, P, Re, SDF, ValidMask] "
            "(also accepts (T, B, C, Nx, Ny) window)"
        ),
        native_output_layout=(
            "(B, Nx, Ny, output_dim) float32 (or (B, output_dim, Nx, Ny) for 5D window input)"
        ),
        canonical_layout="(B, Nx, Ny, T, C) float32",
        upstream_version="pregenerating-pde-ffno-0.1",
        paper="Tran et al., 'Factorized Fourier Neural Operators' (ICLR 2023)",
    )

    # --- Construction -----------------------------------------------------

    def __init__(self, native: FFNO, cfg: Dict[str, Any]):
        self._native = native
        self._cfg = cfg

    @classmethod
    def build(cls, cfg: Dict[str, Any]) -> "FFNOAdapter":
        params: Dict[str, Any] = dict(_FFNO_DEFAULTS)
        if "_C" in cfg and "output_dim" not in cfg and "out_channels" not in cfg:
            params["output_dim"] = int(cfg["_C"])
        if "out_channels" in cfg and "output_dim" not in cfg:
            params["output_dim"] = int(cfg["out_channels"])
        for key in _FFNO_KEYS:
            if key in cfg:
                params[key] = cfg[key]
        # Vendored FFNO enforces input_dim == 6.
        params["input_dim"] = 6
        native = FFNO(**params)
        return cls(native=native, cfg=dict(cfg))

    # --- Inference (NATIVE) -----------------------------------------------

    def forward(self, x: Tensor) -> Tensor:
        """Run native single-step inference.

        Parameters
        ----------
        x : Tensor
            Either native `(B, Nx, Ny, 6)` or framework window `(T, B, C, Nx, Ny)`.

        Returns
        -------
        Tensor
            `(B, Nx, Ny, output_dim)` for 4D input, or `(B, output_dim, Nx, Ny)`
            for 5D framework window input.
        """
        if x.ndim == 4:
            x_in = _pack_to_6_channels(x)
            return self._native(x_in)
        if x.ndim == 5:
            # (T, B, C, Nx, Ny) -> last step (B, Nx, Ny, C) -> pack to 6
            last = x[-1].permute(0, 2, 3, 1).contiguous()
            y = self._native(_pack_to_6_channels(last))  # (B, Nx, Ny, C_out)
            return y.permute(0, 3, 1, 2).contiguous()     # (B, C_out, Nx, Ny)
        raise ValueError(
            f"FFNOAdapter expects (B, Nx, Ny, 6) or (T, B, C, Nx, Ny); got {tuple(x.shape)}"
        )

    # --- Canonicalization (used by the evaluator) -------------------------

    def to_canonical(self, y_native: Tensor) -> CanonicalSample:
        """Convert FFNO output `(B, C_out, Nx, Ny)` or `(B, Nx, Ny, C_out)`
        to canonical `(B, Nx, Ny, T=1, C_out)`.
        """
        if y_native.ndim != 4:
            raise ValueError(
                f"FFNOAdapter.to_canonical expects a 4D tensor; got {tuple(y_native.shape)}"
            )
        c_out = int(self._native.out[-1].out_features)
        if y_native.shape[1] == c_out and y_native.shape[-1] != c_out:
            # Channel-first (B, C_out, Nx, Ny) -> (B, Nx, Ny, 1, C_out)
            y_canon = y_native.permute(0, 2, 3, 1).unsqueeze(3).contiguous()
        elif y_native.shape[-1] == c_out:
            # Channel-last (B, Nx, Ny, C_out) -> (B, Nx, Ny, 1, C_out)
            y_canon = y_native.unsqueeze(3).contiguous()
        else:
            # Fallback: assume channel-first (B, C, Nx, Ny)
            y_canon = y_native.permute(0, 2, 3, 1).unsqueeze(3).contiguous()
        return CanonicalSample(
            fields=y_canon,
            metadata={"source": "FFNO", "layout": "single_step"},
        )

    def from_canonical(self, sample: CanonicalSample) -> Tensor:
        """Convert canonical `(B, Nx, Ny, T, C)` to FFNO's native `(B, Nx, Ny, 6)`."""
        x = sample.fields
        if x.ndim != 5:
            raise ValueError(
                f"FFNOAdapter.from_canonical expects (B, Nx, Ny, T, C); got {tuple(x.shape)}"
            )
        return _pack_to_6_channels(x[:, :, :, -1, :].contiguous())

    # --- Weights ----------------------------------------------------------

    def load_weights(self, source: WeightSource, *, strict: bool = True) -> None:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"No FFNO weights at {path}.")
        raw = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(raw, dict) and "model_state_dict" in raw:
            state = dict(raw["model_state_dict"])
        elif isinstance(raw, dict) and "state_dict" in raw:
            state = dict(raw["state_dict"])
        else:
            state = dict(raw)
        consume_prefix_in_state_dict_if_present(state, "module.")
        consume_prefix_in_state_dict_if_present(state, "_orig_mod.")
        state.pop("_metadata", None)
        missing, unexpected = self._native.load_state_dict(state, strict=strict)
        if not strict and (missing or unexpected):
            print(
                f"[FFNO] load_weights(strict=False): "
                f"missing={len(missing)} unexpected={len(unexpected)}"
            )

    def save_weights(self, destination: WeightSource) -> None:
        dest = Path(destination)
        dest.parent.mkdir(parents=True, exist_ok=True)
        state = dict(self._native.state_dict())
        consume_prefix_in_state_dict_if_present(state, "module.")
        consume_prefix_in_state_dict_if_present(state, "_orig_mod.")
        torch.save(state, dest)

    # --- Training (NATIVE loop delegation) --------------------------------

    def train(
        self,
        train_dataset: Any,
        val_dataset: Optional[Any] = None,
        *,
        cfg: Dict[str, Any],
        callbacks: Optional[list[Callable]] = None,
    ) -> TrainingResult:
        """Run a native PyTorch training loop for `FFNO` (AdamW + MSE loss)."""
        device = torch.device(
            cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        )
        lr = float(cfg.get("lr", 1e-3))
        epochs = int(cfg.get("epochs", 1))
        weight_decay = float(cfg.get("weight_decay", 1e-4))
        grad_clip = cfg.get("grad_clip", 1.0)

        self._native.to(device).train()
        optim = torch.optim.AdamW(
            [p for p in self._native.parameters() if p.requires_grad],
            lr=lr,
            weight_decay=weight_decay,
        )
        loss_fn = torch.nn.MSELoss()

        history: Dict[str, list[float]] = {"train_loss": []}
        if val_dataset is not None:
            history["val_loss"] = []

        for epoch in range(epochs):
            self._native.train()
            epoch_loss = 0.0
            n_batches = 0
            for batch in train_dataset:
                x, target = batch[0].to(device), batch[1].to(device)
                pred = self.forward(x)
                loss = loss_fn(pred, target)

                optim.zero_grad()
                loss.backward()
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(
                        self._native.parameters(), float(grad_clip)
                    )
                optim.step()

                epoch_loss += loss.item()
                n_batches += 1

            avg_train = epoch_loss / max(n_batches, 1)
            history["train_loss"].append(avg_train)

            if val_dataset is not None:
                self._native.eval()
                val_loss = 0.0
                n_val = 0
                with torch.no_grad():
                    for batch in val_dataset:
                        x, target = batch[0].to(device), batch[1].to(device)
                        pred = self.forward(x)
                        val_loss += loss_fn(pred, target).item()
                        n_val += 1
                history["val_loss"].append(val_loss / max(n_val, 1))

            for cb in callbacks or []:
                cb(epoch=epoch, loss=avg_train)

        return TrainingResult(history=history)

    # --- Introspection ----------------------------------------------------

    @property
    def native_model(self) -> FFNO:
        return self._native
