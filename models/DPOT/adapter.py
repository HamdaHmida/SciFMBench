"""Adapter for the DPOT (Denoising Pretrained Operator Transformer) model.

`models/DPOT/dpot.py` is vendored from upstream and left unmodified.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from core.base_model import (
    BaseModel,
    CanonicalSample,
    Mode,
    ModelMetadata,
    TrainingResult,
    WeightSource,
    register,
)

from .dpot import DPOTNet


_DEFAULTS: Dict[str, Any] = dict(
    img_size=128,
    patch_size=8,
    mixing_type="afno",
    in_channels=4,
    out_channels=4,
    in_timesteps=10,
    out_timesteps=1,
    n_blocks=4,
    embed_dim=512,
    out_layer_dim=32,
    depth=4,
    modes=32,
    mlp_ratio=1.0,
    n_cls=12,
    normalize=False,
    act="gelu",
    time_agg="exp_mlp",
)


def _cfg_to_dpot_kwargs(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Translate either SciFMBench keys or upstream `dpot_Ti.yaml` keys to `DPOTNet` kwargs."""
    n_channels = int(cfg.get("in_channels", cfg.get("n_channels", _DEFAULTS["in_channels"])))
    patch_size = cfg.get("patch_size", _DEFAULTS["patch_size"])
    if isinstance(patch_size, (list, tuple)):
        patch_size = int(patch_size[0])

    return {
        "img_size": int(cfg.get("img_size", cfg.get("res", _DEFAULTS["img_size"]))),
        "patch_size": int(patch_size),
        "mixing_type": str(cfg.get("mixing_type", _DEFAULTS["mixing_type"])),
        "in_channels": n_channels,
        "out_channels": int(cfg.get("out_channels", n_channels)),
        "in_timesteps": int(cfg.get("in_timesteps", cfg.get("T", _DEFAULTS["in_timesteps"]))),
        "out_timesteps": int(cfg.get("out_timesteps", cfg.get("T_bundle", _DEFAULTS["out_timesteps"]))),
        "n_blocks": int(cfg.get("n_blocks", _DEFAULTS["n_blocks"])),
        "embed_dim": int(cfg.get("embed_dim", cfg.get("width", _DEFAULTS["embed_dim"]))),
        "out_layer_dim": int(cfg.get("out_layer_dim", _DEFAULTS["out_layer_dim"])),
        "depth": int(cfg.get("depth", cfg.get("n_layers", _DEFAULTS["depth"]))),
        "modes": int(cfg.get("modes", _DEFAULTS["modes"])),
        "mlp_ratio": float(cfg.get("mlp_ratio", _DEFAULTS["mlp_ratio"])),
        "n_cls": int(cfg.get("n_cls", cfg.get("n_class", _DEFAULTS["n_cls"]))),
        "normalize": bool(cfg.get("normalize", _DEFAULTS["normalize"])),
        "act": str(cfg.get("act", _DEFAULTS["act"])),
        "time_agg": str(cfg.get("time_agg", _DEFAULTS["time_agg"])),
    }


@register
class DPOTAdapter(BaseModel):
    """Thin SciFMBench wrapper around the vendored `DPOTNet` model."""

    metadata = ModelMetadata(
        name="DPOT",
        family="fourier_neural_operator_transformer",
        supported_modes=[Mode.FROM_SCRATCH, Mode.FINETUNE, Mode.ZERO_SHOT],
        default_mode=Mode.FINETUNE,
        native_input_layout="(B, Nx, Ny, T, C) float32 — input window of length in_timesteps",
        native_output_layout="(B, Nx, Ny, T_out, C) float32 — next T_out predicted steps",
        canonical_layout="(B, Nx, Ny, T, C) float32",
        upstream_version="vendored-0.1",
        paper="https://arxiv.org/abs/2403.03542",
    )

    def __init__(self, native: DPOTNet, cfg: Dict[str, Any]):
        self._native = native
        self._cfg = cfg
        self.last_cls_pred: Optional[Tensor] = None

    @classmethod
    def build(cls, cfg: Dict[str, Any]) -> "DPOTAdapter":
        kwargs = _cfg_to_dpot_kwargs(cfg)
        native = DPOTNet(**kwargs)
        return cls(native=native, cfg=cfg)

    # --- Inference (NATIVE tensors in/out) --------------------------------

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass accepting native `(B, Nx, Ny, T, C)` and returning `(B, Nx, Ny, T_out, C)`."""
        y, cls_pred = self._native(x)
        self.last_cls_pred = cls_pred
        return y

    # --- Canonicalization (used by evaluator) -----------------------------

    def to_canonical(self, y_native: Tensor) -> CanonicalSample:
        """Wrap DPOT's `(B, Nx, Ny, T_out, C)` prediction in a `CanonicalSample`."""
        if y_native.ndim != 5:
            raise ValueError(
                f"DPOTAdapter.to_canonical expects (B, Nx, Ny, T, C); got {tuple(y_native.shape)}"
            )
        return CanonicalSample(
            fields=y_native.contiguous(),
            metadata={
                "source": "DPOT",
                "already_in_input_units": bool(self._native.normalize),
            },
        )

    def from_canonical(self, sample: CanonicalSample | Tensor) -> Tensor:
        """Extract native `(B, Nx, Ny, T, C)` tensor from a `CanonicalSample` or raw tensor."""
        x = sample.fields if isinstance(sample, CanonicalSample) else sample
        if x.ndim != 5:
            raise ValueError(
                f"DPOTAdapter.from_canonical expects (B, Nx, Ny, T, C); got {tuple(x.shape)}"
            )
        return x.contiguous()

    # --- Weights ----------------------------------------------------------

    def load_weights(
        self,
        source: WeightSource,
        *,
        strict: bool = True,
        load_components: Optional[Sequence[str]] = None,
    ) -> None:
        """Load pretrained DPOT weights, handling DDP prefixes, component subsets, and 4D pos_embed."""
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"No DPOT weights found at {path}.")

        ckpt = torch.load(path, map_location="cpu")
        if isinstance(ckpt, dict):
            state_dict = ckpt.get("model", ckpt.get("state_dict", ckpt))
        else:
            state_dict = ckpt

        components = list(load_components or self._cfg.get("load_components", ["all"]))
        load_all = not components or "all" in components

        model_state = self._native.state_dict()
        filtered: Dict[str, Tensor] = {}

        for k, v in state_dict.items():
            key = k[len("module.") :] if k.startswith("module.") else k
            if not load_all and not any(key.startswith(prefix) for prefix in components):
                continue
            if key not in model_state:
                continue

            target_shape = model_state[key].shape
            if key == "pos_embed" and v.shape != target_shape:
                # DPOTNet.pos_embed is 4D: (1, embed_dim, H_p, W_p)
                v = F.interpolate(v, size=target_shape[2:], mode="bilinear", align_corners=False)

            if v.shape == target_shape:
                filtered[key] = v

        missing, unexpected = self._native.load_state_dict(filtered, strict=strict)
        if not strict and (missing or unexpected):
            print(
                f"[DPOT] load_weights(strict=False): "
                f"loaded={len(filtered)} missing={len(missing)} unexpected={len(unexpected)}"
            )

    def save_weights(self, destination: WeightSource) -> None:
        torch.save({"model": self._native.state_dict()}, Path(destination))

    # --- Training (NATIVE loop delegation) --------------------------------

    def train(
        self,
        train_dataset: Any,
        val_dataset: Optional[Any] = None,
        *,
        cfg: Dict[str, Any],
        callbacks: Optional[list[Callable]] = None,
    ) -> TrainingResult:
        """Native DPOT training loop supporting noise injection, Adam/OneCycleLR, and grad clipping."""
        device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
        epochs = int(cfg.get("epochs", 1))
        lr = float(cfg.get("lr", 1e-3))
        beta1 = float(cfg.get("beta1", 0.9))
        beta2 = float(cfg.get("beta2", 0.9))
        weight_decay = float(cfg.get("weight_decay", 1e-4))
        grad_clip = float(cfg.get("grad_clip", 10000.0))
        noise_scale = float(cfg.get("noise_scale", 0.0))
        lr_method = str(cfg.get("lr_method", "cycle"))
        step_size = int(cfg.get("step_size", 100))
        step_gamma = float(cfg.get("step_gamma", 0.5))

        self._native.to(device).train()
        optimizer = torch.optim.Adam(
            [p for p in self._native.parameters() if p.requires_grad],
            lr=lr,
            betas=(beta1, beta2),
            weight_decay=weight_decay,
        )

        steps_per_epoch = len(train_dataset) if hasattr(train_dataset, "__len__") else 1
        if lr_method == "cycle":
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=lr,
                epochs=max(epochs, 1),
                steps_per_epoch=max(steps_per_epoch, 1),
            )
        else:
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=step_size, gamma=step_gamma
            )

        history: Dict[str, list[float]] = {"train_loss": []}

        for epoch in range(epochs):
            epoch_loss = 0.0
            n_batches = 0

            for batch in train_dataset:
                x, y = batch[0].to(device), batch[1].to(device)
                if noise_scale > 0.0:
                    x = x + noise_scale * torch.randn_like(x)

                pred, _ = self._native(x)
                # Relative L2 loss (standard DPOT objective)
                diff_norm = torch.norm((pred - y).reshape(pred.shape[0], -1), dim=1)
                y_norm = torch.norm(y.reshape(y.shape[0], -1), dim=1).clamp_min(1e-8)
                loss = torch.mean(diff_norm / y_norm)

                optimizer.zero_grad()
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self._native.parameters(), grad_clip)
                optimizer.step()
                if lr_method == "cycle":
                    scheduler.step()

                epoch_loss += loss.item()
                n_batches += 1

            if lr_method != "cycle":
                scheduler.step()

            avg_loss = epoch_loss / max(n_batches, 1)
            history["train_loss"].append(avg_loss)
            for cb in callbacks or []:
                cb(epoch=epoch, loss=avg_loss)

        return TrainingResult(history=history)

    # --- Introspection ----------------------------------------------------

    @property
    def native_model(self) -> DPOTNet:
        return self._native