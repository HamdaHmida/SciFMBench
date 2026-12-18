"""Adapter for the Poseidon (ScOT — Scalable Operator Transformer) model.

`models/Poseidon/model.py` is vendored from upstream and left unmodified.

Native interface summary
------------------------
`ScOT` (`models/Poseidon/model.py`):
    config = ScOTConfig(...)
    model = ScOT(config)
    out = model(pixel_values=x, time=t, labels=y)
        # x: (B, C, H, W) float32 — single 2D snapshot
        # t: (B,) float32 — optional lead time when `use_conditioning=True`
        # out.output: (B, C_out, H, W) float32

For compatibility with both ScOT's native 4D layout and the framework's 5D
window layout `(T, B, C, Nx, Ny)`, `forward()` accepts:
  - `(B, C, Nx, Ny)` directly,
  - `(T, B, C, Nx, Ny)` (uses the last timestep `x[-1]`), or
  - a `(pixel_values, time)` tuple.
"""
from __future__ import annotations

from pathlib import Path
import inspect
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

# Vendored, unmodified.
from .model import ScOT, ScOTConfig


# --- Defaults (Poseidon-T / ScOT small defaults) --------------------------

_SCOT_DEFAULTS: Dict[str, Any] = dict(
    image_size=128,
    patch_size=4,
    num_channels=4,
    num_out_channels=4,
    embed_dim=48,
    depths=[4, 4, 4, 4],
    num_heads=[3, 6, 12, 24],
    skip_connections=[2, 2, 2, 0],
    window_size=16,
    mlp_ratio=4.0,
    qkv_bias=True,
    hidden_dropout_prob=0.0,
    attention_probs_dropout_prob=0.0,
    drop_path_rate=0.0,
    hidden_act="gelu",
    use_absolute_embeddings=False,
    initializer_range=0.02,
    layer_norm_eps=1e-5,
    p=1,
    channel_slice_list_normalized_loss=None,
    residual_model="convnext",
    use_conditioning=True,
    learn_residual=False,
)

_SCOT_CONFIG_KEYS = tuple(_SCOT_DEFAULTS.keys())


def _build_scot_config(cfg: Dict[str, Any]) -> ScOTConfig:
    """Translate a flat framework config dict into a `ScOTConfig`."""
    params: Dict[str, Any] = dict(_SCOT_DEFAULTS)

    # Support convenient framework aliases.
    if "_Nx" in cfg and "image_size" not in cfg:
        params["image_size"] = int(cfg["_Nx"])
    if "_C" in cfg:
        if "num_channels" not in cfg and "in_channels" not in cfg:
            params["num_channels"] = int(cfg["_C"])
        if "num_out_channels" not in cfg and "out_channels" not in cfg:
            params["num_out_channels"] = int(cfg["_C"])
    if "in_channels" in cfg and "num_channels" not in cfg:
        params["num_channels"] = int(cfg["in_channels"])
    if "out_channels" in cfg and "num_out_channels" not in cfg:
        params["num_out_channels"] = int(cfg["out_channels"])

    for key in _SCOT_CONFIG_KEYS:
        if key in cfg:
            params[key] = cfg[key]

    # Coerce float fields (PyYAML 1.1 parses unquoted '1e-5' as str).
    for fkey in (
        "mlp_ratio",
        "hidden_dropout_prob",
        "attention_probs_dropout_prob",
        "drop_path_rate",
        "initializer_range",
        "layer_norm_eps",
    ):
        params[fkey] = float(params[fkey])

    # ScOT.forward iterates over all `len(depths)` encoder stages against
    # `self.residual_blocks[i]`, so `skip_connections` must match `len(depths)`.
    depths = list(params["depths"])
    skip_connections = list(params["skip_connections"])
    if len(skip_connections) < len(depths):
        skip_connections.extend([0] * (len(depths) - len(skip_connections)))
    elif len(skip_connections) > len(depths):
        skip_connections = skip_connections[: len(depths)]
    params["depths"] = depths
    params["skip_connections"] = skip_connections

    scot_cfg = ScOTConfig(**params)
    # Ensure pretrained_window_sizes has at least len(depths) entries.
    if len(scot_cfg.pretrained_window_sizes) < len(depths):
        scot_cfg.pretrained_window_sizes = tuple([0] * len(depths))
    return scot_cfg


# --- Adapter --------------------------------------------------------------


@register
class PoseidonAdapter(BaseModel):
    """Thin adapter around the vendored Poseidon (`ScOT`) model."""

    metadata = ModelMetadata(
        name="Poseidon",
        family="operator_transformer",
        supported_modes=[Mode.FROM_SCRATCH, Mode.FINETUNE, Mode.ZERO_SHOT],
        default_mode=Mode.ZERO_SHOT,
        native_input_layout=(
            "(B, C, Nx, Ny) float32 — single 2D snapshot "
            "(also accepts (T, B, C, Nx, Ny) window, taking last step)"
        ),
        native_output_layout="(B, C_out, Nx, Ny) float32 — predicted 2D snapshot",
        canonical_layout="(B, Nx, Ny, T, C) float32",
        upstream_version="scOT-vendored-0.1",
        paper="Herde et al., 'Poseidon: Efficient Foundation Models for PDEs' (2024)",
    )

    # --- Construction -----------------------------------------------------

    def __init__(self, native: ScOT, cfg: Dict[str, Any]):
        # transformers >=5 removed PreTrainedModel.get_head_mask, which the
        # vendored ScOT.forward still calls. Shim it on the instance without
        # modifying upstream model.py.
        if not hasattr(native, "get_head_mask"):
            def _get_head_mask(
                head_mask: Optional[Tensor],
                num_hidden_layers: int,
                is_attention_chunked: bool = False,
            ):
                if head_mask is None:
                    return [None] * num_hidden_layers
                if head_mask.dim() == 1:
                    head_mask = head_mask.unsqueeze(0).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
                    head_mask = head_mask.expand(num_hidden_layers, -1, -1, -1, -1)
                elif head_mask.dim() == 2:
                    head_mask = head_mask.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
                if is_attention_chunked:
                    head_mask = head_mask.unsqueeze(-1)
                return head_mask

            native.get_head_mask = _get_head_mask  # type: ignore[attr-defined]

        # transformers >=5 removed `head_mask` from Swinv2Attention.forward,
        # while vendored ScOTLayer.forward passes `(x, attn_mask, head_mask,
        # output_attentions=...)`. Shim attention modules without editing model.py.
        from transformers.models.swinv2.modeling_swinv2 import Swinv2Attention

        if "head_mask" not in inspect.signature(Swinv2Attention.forward).parameters:
            for mod in native.modules():
                if isinstance(mod, Swinv2Attention):
                    _orig_fwd = mod.forward

                    def _compat_fwd(
                        hidden_states,
                        attention_mask=None,
                        head_mask=None,
                        output_attentions=False,
                        _fn=_orig_fwd,
                    ):
                        return _fn(
                            hidden_states,
                            attention_mask=attention_mask,
                            output_attentions=output_attentions,
                        )

                    mod.forward = _compat_fwd  # type: ignore[method-assign]

        self._native = native
        self._cfg = cfg
        self._lead_time: float = float(cfg.get("lead_time", 1.0))

    @classmethod
    def build(cls, cfg: Dict[str, Any]) -> "PoseidonAdapter":
        scot_cfg = _build_scot_config(cfg)
        use_mask_token = bool(cfg.get("use_mask_token", False))
        native = ScOT(scot_cfg, use_mask_token=use_mask_token)
        return cls(native=native, cfg=dict(cfg))

    def set_lead_time(self, lead_time: float) -> None:
        """Set the default lead time used when `use_conditioning=True`."""
        self._lead_time = float(lead_time)

    # --- Helpers ----------------------------------------------------------

    def _unpack_input(
        self, x: Union[Tensor, Tuple[Tensor, Optional[Tensor]]]
    ) -> Tuple[Tensor, Optional[Tensor]]:
        time: Optional[Tensor] = None
        if isinstance(x, (tuple, list)):
            pixel_values, time = x[0], x[1]
        else:
            pixel_values = x

        if pixel_values.ndim == 5:
            # Framework native window (T, B, C, Nx, Ny) -> last frame (B, C, Nx, Ny).
            pixel_values = pixel_values[-1]
        elif pixel_values.ndim != 4:
            raise ValueError(
                f"PoseidonAdapter expects (B, C, Nx, Ny) or (T, B, C, Nx, Ny); "
                f"got {tuple(pixel_values.shape)}"
            )

        if self._native.config.use_conditioning and time is None:
            time = torch.full(
                (pixel_values.shape[0],),
                self._lead_time,
                dtype=pixel_values.dtype,
                device=pixel_values.device,
            )
        return pixel_values, time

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
            `(B, C, Nx, Ny)` snapshot, `(T, B, C, Nx, Ny)` window, or
            `(pixel_values, time)` pair.
        time : Tensor, optional
            Lead-time tensor `(B,)` when `use_conditioning=True`.

        Returns
        -------
        Tensor
            Predicted field of shape `(B, C_out, Nx, Ny)`.
        """
        pixel_values, unpacked_time = self._unpack_input(x)
        t = time if time is not None else unpacked_time
        out = self._native(pixel_values=pixel_values, time=t, return_dict=True)
        return out.output

    # --- Canonicalization (used by the evaluator) -------------------------

    def to_canonical(self, y_native: Tensor) -> CanonicalSample:
        """Convert ScOT's native output `(B, C_out, Nx, Ny)` to canonical
        `(B, Nx, Ny, T=1, C_out)`.
        """
        if y_native.ndim == 4:
            # (B, C, Nx, Ny) -> (B, Nx, Ny, 1, C)
            y_canon = y_native.permute(0, 2, 3, 1).unsqueeze(3).contiguous()
            layout = "single_step"
        elif y_native.ndim == 5:
            # (B, T, C, Nx, Ny) -> (B, Nx, Ny, T, C)
            y_canon = y_native.permute(0, 3, 4, 1, 2).contiguous()
            layout = "multi_step"
        else:
            raise ValueError(
                f"PoseidonAdapter.to_canonical expects (B, C, Nx, Ny) or "
                f"(B, T, C, Nx, Ny); got {tuple(y_native.shape)}"
            )
        return CanonicalSample(
            fields=y_canon,
            metadata={"source": "Poseidon", "layout": layout},
        )

    def from_canonical(self, sample: CanonicalSample) -> Tensor:
        """Convert canonical `(B, Nx, Ny, T, C)` to ScOT's native `(B, C, Nx, Ny)`
        using the last timestep in the window.
        """
        x = sample.fields
        if x.ndim != 5:
            raise ValueError(
                f"PoseidonAdapter.from_canonical expects (B, Nx, Ny, T, C); "
                f"got {tuple(x.shape)}"
            )
        # (B, Nx, Ny, T, C) -> last step (B, Nx, Ny, C) -> (B, C, Nx, Ny)
        return x[:, :, :, -1, :].permute(0, 3, 1, 2).contiguous()

    # --- Weights ----------------------------------------------------------

    def load_weights(self, source: WeightSource, *, strict: bool = True) -> None:
        """Load weights from a HuggingFace `from_pretrained` directory/repo or
        a PyTorch checkpoint file (`.pt`/`.pth`/`.bin`/`.safetensors`).
        """
        path = Path(source)
        if path.is_dir():
            loaded = ScOT.from_pretrained(str(path), ignore_mismatched_sizes=not strict)
            self._native.load_state_dict(loaded.state_dict(), strict=strict)
            return

        if not path.exists():
            raise FileNotFoundError(
                f"No Poseidon weights at {path}. Provide a checkpoint file or "
                f"a HuggingFace model directory."
            )

        if path.suffix == ".safetensors":
            from safetensors.torch import load_file
            state = dict(load_file(str(path), device="cpu"))
        else:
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
                f"[Poseidon] load_weights(strict=False): "
                f"missing={len(missing)} unexpected={len(unexpected)}"
            )

    def save_weights(self, destination: WeightSource) -> None:
        dest = Path(destination)
        if dest.suffix == "":
            dest.mkdir(parents=True, exist_ok=True)
            self._native.save_pretrained(str(dest))
            return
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
        """Run a native PyTorch training loop for `ScOT`.

        Uses `ScOT`'s built-in loss (controlled by `config.p` — L1 or L2 — and
        optional `channel_slice_list_normalized_loss`) with AdamW. Each batch
        yields `(x, target)` or `(x, time, target)` where `x` is `(B, C, Nx, Ny)`
        or `(T, B, C, Nx, Ny)` and `target` is `(B, C_out, Nx, Ny)`.
        """
        device = torch.device(
            cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        )
        lr = float(cfg.get("lr", 1e-4))
        epochs = int(cfg.get("epochs", 1))
        weight_decay = float(cfg.get("weight_decay", 1e-4))
        grad_clip = cfg.get("grad_clip", 1.0)

        self._native.to(device).train()
        optim = torch.optim.AdamW(
            [p for p in self._native.parameters() if p.requires_grad],
            lr=lr,
            weight_decay=weight_decay,
            betas=tuple(cfg.get("betas", (0.9, 0.999))),
        )

        def _unpack_batch(batch: Any) -> Tuple[Tensor, Optional[Tensor], Tensor]:
            if len(batch) == 3:
                x_raw, time_raw, target = batch
                x_in, t_in = self._unpack_input((x_raw.to(device), time_raw.to(device)))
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
                out = self._native(
                    pixel_values=x_in, time=t_in, labels=target, return_dict=True
                )
                loss = out.loss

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
                        out = self._native(
                            pixel_values=x_in,
                            time=t_in,
                            labels=target,
                            return_dict=True,
                        )
                        val_loss += out.loss.item()
                        n_val += 1
                history["val_loss"].append(val_loss / max(n_val, 1))

            for cb in callbacks or []:
                cb(epoch=epoch, loss=avg_train)

        return TrainingResult(history=history)

    # --- Introspection ----------------------------------------------------

    @property
    def native_model(self) -> ScOT:
        return self._native
