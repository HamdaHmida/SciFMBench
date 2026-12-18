"""Adapter for the CNO (Convolutional Neural Operator — time-conditioned CIN) model.

`models/CNO/CNO_timeModule_CIN.py`, `training/`, `torch_utils/`, and `dnnlib/`
are vendored from https://github.com/Naman-Choudhary-AI-ML/pregenerating-pde
and left unmodified.

Native interface summary
------------------------
`CNO_time` (`models/CNO/CNO_timeModule_CIN.py`):
    model = CNO_time(in_dim=C, in_size=H, N_layers=..., out_dim=C_out, ...)
    y = model(x, time)
        # x:    (B, in_dim, Nx, Ny) float32
        # time: (B,) float32 — lead time conditioning
        # y:    (B, out_dim, Nx, Ny) float32

For compatibility with both CNO's native 4D layout and the framework's 5D
window layout `(T, B, C, Nx, Ny)`, `forward()` accepts:
  - `(B, C, Nx, Ny)` directly,
  - `(T, B, C, Nx, Ny)` (uses the last timestep `x[-1]`), or
  - a `(x, time)` tuple.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple, Union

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


def _prepare_cno_imports(vendor_dir: Path) -> None:
    """Ensure unmodified `CNO_timeModule_CIN.py` imports resolve cleanly without
    requiring `pytorch_lightning` or upstream `DataLoaders` scripts.
    """
    vendor_str = str(vendor_dir)
    if vendor_str not in sys.path:
        sys.path.insert(0, vendor_str)

    # Stub pkg_resources.parse_version using packaging.version (Python 3.13+
    # / modern setuptools no longer bundles pkg_resources).
    if "pkg_resources" not in sys.modules:
        try:
            import pkg_resources  # noqa: F401
        except ImportError:
            from packaging.version import parse as _parse_version

            pr_stub = types.ModuleType("pkg_resources")
            pr_stub.parse_version = _parse_version  # type: ignore[attr-defined]
            sys.modules["pkg_resources"] = pr_stub

    # Stub pytorch_lightning.LightningModule -> nn.Module if PL is not installed.
    if "pytorch_lightning" not in sys.modules:
        try:
            import pytorch_lightning  # noqa: F401
        except ImportError:
            pl_stub = types.ModuleType("pytorch_lightning")
            pl_stub.LightningModule = torch.nn.Module  # type: ignore[attr-defined]
            sys.modules["pytorch_lightning"] = pl_stub

    # Stub upstream DataLoaders (only referenced in Lightning dataloader hooks).
    if "DataLoaders" not in sys.modules:
        dl_pkg = types.ModuleType("DataLoaders")
        dl_load = types.ModuleType("DataLoaders.load_utils")
        dl_load._load_dataset = None  # type: ignore[attr-defined]
        dl_time = types.ModuleType("DataLoaders.CNO_TimeLoaders")
        dl_time.NSFlowTimeDataset = None  # type: ignore[attr-defined]
        dl_pkg.load_utils = dl_load  # type: ignore[attr-defined]
        dl_pkg.CNO_TimeLoaders = dl_time  # type: ignore[attr-defined]
        sys.modules["DataLoaders"] = dl_pkg
        sys.modules["DataLoaders.load_utils"] = dl_load
        sys.modules["DataLoaders.CNO_TimeLoaders"] = dl_time


_prepare_cno_imports(Path(__file__).resolve().parent)

# Vendored, unmodified.
from .CNO_timeModule_CIN import CNO_time  # noqa: E402


# --- Defaults -------------------------------------------------------------

_CNO_DEFAULTS: Dict[str, Any] = dict(
    in_dim=4,
    in_size=128,
    N_layers=4,
    N_res=1,
    N_res_neck=6,
    channel_multiplier=32,
    conv_kernel=3,
    cutoff_den=2.0001,
    filter_size=6,
    lrelu_upsampling=2,
    half_width_mult=0.8,
    radial=False,
    batch_norm=True,
    out_dim=4,
    out_size=1,
    expand_input=False,
    latent_lift_proj_dim=64,
    add_inv=True,
    activation="cno_lrelu_torch",
    is_att=False,
    patch_size=1,
    dim_multiplier=1.0,
    depth=4,
    heads=4,
    dim_head_multiplier=1.0,
    mlp_dim_multiplier=1.0,
    emb_dropout=0.0,
    time_steps=5,
    is_time=4,
    nl_dim=[1],
)

_CNO_KEYS = tuple(_CNO_DEFAULTS.keys())


# --- Adapter --------------------------------------------------------------


@register
class CNOAdapter(BaseModel):
    """Thin adapter around the vendored `CNO_time` model."""

    metadata = ModelMetadata(
        name="CNO",
        family="convolutional_neural_operator",
        supported_modes=[Mode.FROM_SCRATCH, Mode.FINETUNE, Mode.ZERO_SHOT],
        default_mode=Mode.FROM_SCRATCH,
        native_input_layout=(
            "(B, in_dim, Nx, Ny) float32 + time (B,) "
            "(also accepts (T, B, C, Nx, Ny) window, taking last step)"
        ),
        native_output_layout="(B, out_dim, Nx, Ny) float32 — predicted 2D snapshot",
        canonical_layout="(B, Nx, Ny, T, C) float32",
        upstream_version="pregenerating-pde-cno-0.1",
        paper="Raonic et al., 'Convolutional Neural Operators for robust and accurate learning of PDEs' (NeurIPS 2023)",
    )

    # --- Construction -----------------------------------------------------

    def __init__(self, native: CNO_time, cfg: Dict[str, Any]):
        self._native = native
        self._cfg = cfg
        self._lead_time: float = float(cfg.get("lead_time", 1.0))

    @classmethod
    def build(cls, cfg: Dict[str, Any]) -> "CNOAdapter":
        params: Dict[str, Any] = dict(_CNO_DEFAULTS)

        # Support framework shape/channel aliases.
        if "_Nx" in cfg and "in_size" not in cfg:
            params["in_size"] = int(cfg["_Nx"])
        if "_C" in cfg:
            if "in_dim" not in cfg and "in_channels" not in cfg:
                params["in_dim"] = int(cfg["_C"])
            if "out_dim" not in cfg and "out_channels" not in cfg:
                params["out_dim"] = int(cfg["_C"])
        if "in_channels" in cfg and "in_dim" not in cfg:
            params["in_dim"] = int(cfg["in_channels"])
        if "out_channels" in cfg and "out_dim" not in cfg:
            params["out_dim"] = int(cfg["out_channels"])

        for key in _CNO_KEYS:
            if key in cfg:
                params[key] = cfg[key]

        native = CNO_time(**params)
        return cls(native=native, cfg=dict(cfg))

    def set_lead_time(self, lead_time: float) -> None:
        """Set the default lead time forwarded to `CNO_time.forward(x, time)`."""
        self._lead_time = float(lead_time)

    # --- Helpers ----------------------------------------------------------

    def _unpack_input(
        self, x: Union[Tensor, Tuple[Tensor, Optional[Tensor]]]
    ) -> Tuple[Tensor, Tensor]:
        time: Optional[Tensor] = None
        if isinstance(x, (tuple, list)):
            x_tensor, time = x[0], x[1]
        else:
            x_tensor = x

        if x_tensor.ndim == 5:
            # Framework native window (T, B, C, Nx, Ny) -> last frame (B, C, Nx, Ny).
            x_tensor = x_tensor[-1]
        elif x_tensor.ndim != 4:
            raise ValueError(
                f"CNOAdapter expects (B, C, Nx, Ny) or (T, B, C, Nx, Ny); "
                f"got {tuple(x_tensor.shape)}"
            )

        if time is None:
            time = torch.full(
                (x_tensor.shape[0],),
                self._lead_time,
                dtype=x_tensor.dtype,
                device=x_tensor.device,
            )
        return x_tensor, time

    # --- Inference (NATIVE) -----------------------------------------------

    def forward(
        self,
        x: Union[Tensor, Tuple[Tensor, Optional[Tensor]]],
        time: Optional[Tensor] = None,
    ) -> Tensor:
        """Run native single-step inference.

        Parameters
        ----------
        x : Tensor or (Tensor, Tensor)
            `(B, in_dim, Nx, Ny)` snapshot, `(T, B, C, Nx, Ny)` window, or
            `(x, time)` pair.
        time : Tensor, optional
            Lead-time tensor `(B,)`.

        Returns
        -------
        Tensor
            Predicted field of shape `(B, out_dim, Nx, Ny)`.
        """
        x_in, unpacked_time = self._unpack_input(x)
        t = time if time is not None else unpacked_time
        return self._native(x_in, t)

    # --- Canonicalization (used by the evaluator) -------------------------

    def to_canonical(self, y_native: Tensor) -> CanonicalSample:
        """Convert CNO output `(B, out_dim, Nx, Ny)` to canonical `(B, Nx, Ny, T=1, out_dim)`."""
        if y_native.ndim != 4:
            raise ValueError(
                f"CNOAdapter.to_canonical expects (B, C, Nx, Ny); got {tuple(y_native.shape)}"
            )
        y_canon = y_native.permute(0, 2, 3, 1).unsqueeze(3).contiguous()
        return CanonicalSample(
            fields=y_canon,
            metadata={"source": "CNO", "layout": "single_step"},
        )

    def from_canonical(self, sample: CanonicalSample) -> Tensor:
        """Convert canonical `(B, Nx, Ny, T, C)` to CNO's native `(B, C, Nx, Ny)`."""
        x = sample.fields
        if x.ndim != 5:
            raise ValueError(
                f"CNOAdapter.from_canonical expects (B, Nx, Ny, T, C); got {tuple(x.shape)}"
            )
        return x[:, :, :, -1, :].permute(0, 3, 1, 2).contiguous()

    # --- Weights ----------------------------------------------------------

    def load_weights(self, source: WeightSource, *, strict: bool = True) -> None:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"No CNO weights at {path}.")
        raw = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(raw, dict) and "state_dict" in raw:
            state = dict(raw["state_dict"])
        elif isinstance(raw, dict) and "model_state_dict" in raw:
            state = dict(raw["model_state_dict"])
        else:
            state = dict(raw)
        consume_prefix_in_state_dict_if_present(state, "module.")
        consume_prefix_in_state_dict_if_present(state, "_orig_mod.")
        state.pop("_metadata", None)
        missing, unexpected = self._native.load_state_dict(state, strict=strict)
        if not strict and (missing or unexpected):
            print(
                f"[CNO] load_weights(strict=False): "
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
        """Run a native PyTorch training loop for `CNO_time` (AdamW + L1/MSE loss)."""
        device = torch.device(
            cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        )
        lr = float(cfg.get("lr", 5e-4))
        epochs = int(cfg.get("epochs", 1))
        weight_decay = float(cfg.get("weight_decay", 1e-6))
        grad_clip = cfg.get("grad_clip", 1.0)
        p_loss = int(cfg.get("p_loss", 2))
        loss_fn: torch.nn.Module = torch.nn.L1Loss() if p_loss == 1 else torch.nn.MSELoss()

        self._native.to(device).train()
        optim = torch.optim.AdamW(
            [p for p in self._native.parameters() if p.requires_grad],
            lr=lr,
            weight_decay=weight_decay,
        )

        def _unpack_batch(batch: Any) -> Tuple[Tensor, Tensor, Tensor]:
            if len(batch) == 3:
                x_raw, t_raw, target = batch
                x_in, t_in = self._unpack_input((x_raw.to(device), t_raw.to(device)))
            else:
                x_raw, target = batch[0], batch[1]
                x_in, t_in = self._unpack_input(x_raw.to(device))
            return x_in, t_in, target.to(device)

        history: Dict[str, list[float]] = {"train_loss": []}
        if val_dataset is not None:
            history["val_loss"] = []

        for epoch in range(epochs):
            self._native.train()
            epoch_loss = 0.0
            n_batches = 0
            for batch in train_dataset:
                x_in, t_in, target = _unpack_batch(batch)
                pred = self._native(x_in, t_in)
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
                        x_in, t_in, target = _unpack_batch(batch)
                        pred = self._native(x_in, t_in)
                        val_loss += loss_fn(pred, target).item()
                        n_val += 1
                history["val_loss"].append(val_loss / max(n_val, 1))

            for cb in callbacks or []:
                cb(epoch=epoch, loss=avg_train)

        return TrainingResult(history=history)

    # --- Introspection ----------------------------------------------------

    @property
    def native_model(self) -> CNO_time:
        return self._native
