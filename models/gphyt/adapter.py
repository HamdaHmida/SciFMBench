"""Adapter for the GPhyT (General Physics Transformer) model.

This file and `__init__.py` are the only files in `models/GPhyT/` that we
author. The upstream files (`model_specs.py`, `tokenizer/`, `transformer/`)
are vendored from https://github.com/FloWsnr/General-Physics-Transformer and
left untouched.

Why the adapter exists
----------------------
The vendored model's native surface is:

    model = get_model(model_config)          # nested dict: img_size, transformer, tokenizer
    y = model(x, step_size=1.0)              # x: (B, T, Nx, Ny, C); y: (B, 1, Nx, Ny, C)

Our framework's canonical layout is `(B, Nx, Ny, T, C)`. The adapter bridges
config translation (accepting both flat framework configs and nested upstream
YAML configs, defaulting to `GPT_S`), layout conversion, checkpoint prefix
sanitization, and native training.

Normalization note
------------------
`PhysicsTransformer` does NOT apply internal z-score normalization; its
residual update `differentiate(x) + x` produces outputs directly in the same
units as its input `x`. In upstream GPhyT, normalization is handled outside
the model (in the dataset/benchmark layer), so `to_canonical` wraps the native
output without extra arithmetic.
"""
from __future__ import annotations

import importlib.machinery
import importlib.util
import pathlib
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


def _register_vendored_package(vendor_dir: Path) -> None:
    """Expose `models/GPhyT/` as `gphyt.models` so unmodified upstream files
    (which use `from gphyt.models...` imports) resolve directly from this folder.
    """
    search_path = [str(vendor_dir)]
    for pkg_name in ("gphyt", "gphyt.models"):
        if pkg_name not in sys.modules:
            spec = importlib.machinery.ModuleSpec(
                pkg_name, loader=None, is_package=True
            )
            spec.submodule_search_locations = search_path
            pkg = importlib.util.module_from_spec(spec)
            sys.modules[pkg_name] = pkg
    sys.modules["gphyt"].models = sys.modules["gphyt.models"]


_register_vendored_package(Path(__file__).resolve().parent)

from .transformer.model import (  # noqa: E402
    PhysicsTransformer,
    get_model as get_gpt_model,
)


# --- config -> native model_config translation ----------------------------

_DEFAULTS: Dict[str, Any] = dict(
    architecture="gphyt",
    img_size=(4, 128, 128),
    # Transformer parameters (defaults to GPT_S)
    model_size="GPT_S",
    input_channels=5,
    att_mode="full",
    dropout=0.0,
    pos_enc_mode="rope",
    patch_size=(1, 16, 16),
    stochastic_depth_rate=0.0,
    use_derivatives=True,
    integrator="Euler",
    # Tokenizer / detokenizer parameters
    tokenizer_mode="linear",
    detokenizer_mode="linear",
    tokenizer_overlap=0,
    detokenizer_overlap=0,
)

_TRANSFORMER_KEYS = (
    "model_size",
    "input_channels",
    "att_mode",
    "dropout",
    "pos_enc_mode",
    "patch_size",
    "stochastic_depth_rate",
    "use_derivatives",
    "integrator",
)

_TOKENIZER_KEYS = (
    "tokenizer_mode",
    "detokenizer_mode",
    "tokenizer_overlap",
    "detokenizer_overlap",
)


def _to_tuple(value: Any) -> Any:
    return tuple(value) if isinstance(value, list) else value


def _cfg_to_native_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Translate flat or nested framework config dict to GPhyT's native `model_config`."""
    nested_transformer = cfg.get("transformer") if isinstance(cfg.get("transformer"), dict) else {}
    nested_tokenizer = cfg.get("tokenizer") if isinstance(cfg.get("tokenizer"), dict) else {}

    # Allow `num_fields` as a convenient flat alias for `input_channels`.
    flat_overrides = dict(cfg)
    if "num_fields" in flat_overrides and "input_channels" not in flat_overrides and "input_channels" not in nested_transformer:
        flat_overrides["input_channels"] = flat_overrides["num_fields"]

    transformer_cfg = {
        key: nested_transformer.get(key, flat_overrides.get(key, _DEFAULTS[key]))
        for key in _TRANSFORMER_KEYS
    }
    transformer_cfg["patch_size"] = _to_tuple(transformer_cfg["patch_size"])

    tokenizer_cfg = {
        key: nested_tokenizer.get(key, flat_overrides.get(key, _DEFAULTS[key]))
        for key in _TOKENIZER_KEYS
    }

    img_size = _to_tuple(cfg.get("img_size", _DEFAULTS["img_size"]))

    return {
        "architecture": cfg.get("architecture", _DEFAULTS["architecture"]),
        "img_size": img_size,
        "transformer": transformer_cfg,
        "tokenizer": tokenizer_cfg,
    }


# --- the adapter ----------------------------------------------------------


@register
class GPhyTAdapter(BaseModel):
    """Thin wrapper around the vendored GPhyT (General Physics Transformer) model."""

    metadata = ModelMetadata(
        name="GPhyT",
        family="physics_transformer",
        supported_modes=[Mode.FROM_SCRATCH, Mode.FINETUNE, Mode.ZERO_SHOT],
        default_mode=Mode.ZERO_SHOT,
        # Native layouts (documented so the evaluator knows what to canonicalize).
        native_input_layout="(B, T, Nx, Ny, C) float32 — time window of length T",
        native_output_layout="(B, 1, Nx, Ny, C) float32 — next predicted step",
        # Framework canonical layout (the contract every adapter maps to):
        canonical_layout="(B, Nx, Ny, T, C) float32",
        upstream_version="vendored-0.1",
        paper="https://arxiv.org/abs/2509.13805",
    )

    # --- Construction -----------------------------------------------------

    def __init__(self, native: PhysicsTransformer, cfg: Dict[str, Any]):
        self._native = native
        self._cfg = cfg
        self._step_size: float = float(cfg.get("step_size", 1.0))

    @classmethod
    def build(cls, cfg: Dict[str, Any]) -> "GPhyTAdapter":
        native_cfg = _cfg_to_native_config(cfg)
        native = get_gpt_model(native_cfg)
        return cls(native=native, cfg=cfg)

    def set_step_size(self, step_size: float) -> None:
        """Set the integration step size forwarded to `PhysicsTransformer.forward`."""
        self._step_size = float(step_size)

    # --- Inference (NATIVE) -----------------------------------------------

    def forward(self, x: Tensor) -> Tensor:
        """Run native single-step inference.

        Parameters
        ----------
        x : Tensor
            Native input tensor of shape `(B, T, Nx, Ny, C)`.

        Returns
        -------
        Tensor
            Native next-step prediction of shape `(B, 1, Nx, Ny, C)`.
        """
        return self._native(x, step_size=self._step_size)

    # --- Canonicalization (used by the evaluator) -------------------------
    #
    # Layout contract:
    #     canonical    = (B, Nx, Ny, T, C) float32
    #     GPhyT native = (B, T, Nx, Ny, C) float32  (input window)
    #                    (B, 1, Nx, Ny, C) float32  (single-step output)

    def to_canonical(self, y_native: Tensor) -> CanonicalSample:
        """Convert GPhyT's native output `(B, T_out, Nx, Ny, C)` to canonical
        `(B, Nx, Ny, T_out, C)`.
        """
        if y_native.ndim != 5:
            raise ValueError(
                f"GPhyTAdapter.to_canonical expects (B, T_out, Nx, Ny, C); "
                f"got {tuple(y_native.shape)}"
            )
        # (B, T_out, Nx, Ny, C) -> (B, Nx, Ny, T_out, C)
        y_canon = y_native.permute(0, 2, 3, 1, 4).contiguous()
        return CanonicalSample(
            fields=y_canon,
            metadata={
                "source": "GPhyT",
                "layout": "single_step" if y_native.shape[1] == 1 else "multi_step",
                "already_in_input_units": True,  # residual update in input units
            },
        )

    def from_canonical(self, sample: CanonicalSample) -> Tensor:
        """Convert a canonical `(B, Nx, Ny, T, C)` window to GPhyT's native
        `(B, T, Nx, Ny, C)` input layout.
        """
        x = sample.fields
        if x.ndim != 5:
            raise ValueError(
                f"GPhyTAdapter.from_canonical expects (B, Nx, Ny, T, C); "
                f"got {tuple(x.shape)}"
            )
        # (B, Nx, Ny, T, C) -> (B, T, Nx, Ny, C)
        return x.permute(0, 3, 1, 2, 4).contiguous()

    # --- Weights ----------------------------------------------------------

    def load_weights(self, source: WeightSource, *, strict: bool = True) -> None:
        """Load weights into the vendored `PhysicsTransformer`.

        Supports both raw PyTorch `state_dict` files and official GPhyT
        training checkpoints (`{"model_state_dict": ...}`), automatically
        stripping DDP (`module.`) and `torch.compile` (`_orig_mod.`) prefixes.
        """
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(
                f"No GPhyT weights at {path}. Drop a state_dict or GPhyT "
                f"checkpoint (.pt/.pth) here."
            )

        torch.serialization.add_safe_globals([pathlib.PosixPath, pathlib.WindowsPath])
        raw = torch.load(path, map_location="cpu", weights_only=False)

        if isinstance(raw, dict) and "model_state_dict" in raw:
            state = dict(raw["model_state_dict"])
        elif isinstance(raw, dict) and "state_dict" in raw:
            state = dict(raw["state_dict"])
        else:
            state = dict(raw)

        # Strip distributed / torch.compile prefixes just like upstream checkpoint_utils.
        consume_prefix_in_state_dict_if_present(state, "module.")
        consume_prefix_in_state_dict_if_present(state, "_orig_mod.")
        state.pop("_metadata", None)

        missing, unexpected = self._native.load_state_dict(state, strict=strict)
        if not strict and (missing or unexpected):
            print(
                f"[GPhyT] load_weights(strict=False): "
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
        """Run a native PyTorch training loop for `PhysicsTransformer`.

        Follows upstream `train.yml` conventions (AdamW, MSE/MAE criterion,
        optional gradient clipping). Each batch from `train_dataset` (and
        optional `val_dataset`) should yield `(window, target)` in native
        layout `(B, T, Nx, Ny, C)` and `(B, 1, Nx, Ny, C)` (or `(B, Nx, Ny, C)`
        / multi-step `(B, T_out, Nx, Ny, C)`, from which step 0 is taken).
        """
        device = torch.device(
            cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        )
        lr = float(cfg.get("lr", 1e-4))
        epochs = int(cfg.get("epochs", 1))
        weight_decay = float(cfg.get("weight_decay", 1e-4))
        grad_clip = cfg.get("grad_clip", 5.0)
        criterion_name = str(cfg.get("criterion", "MSE")).upper()

        if criterion_name == "MSE":
            loss_fn: torch.nn.Module = torch.nn.MSELoss()
        elif criterion_name == "MAE":
            loss_fn = torch.nn.L1Loss()
        else:
            raise ValueError(f"Unsupported criterion: {criterion_name} (expected 'MSE' or 'MAE')")

        self._native.to(device).train()
        optim = torch.optim.AdamW(
            [p for p in self._native.parameters() if p.requires_grad],
            lr=lr,
            weight_decay=weight_decay,
            betas=tuple(cfg.get("betas", (0.9, 0.999))),
        )

        def _align_target(target: Tensor) -> Tensor:
            if target.ndim == 4:
                return target.unsqueeze(1)
            if target.ndim == 5 and target.shape[1] > 1:
                return target[:, :1, ...]
            return target

        history: Dict[str, list[float]] = {"train_loss": []}
        if val_dataset is not None:
            history["val_loss"] = []

        for epoch in range(epochs):
            self._native.train()
            epoch_loss = 0.0
            n_batches = 0
            for batch in train_dataset:
                window, target = batch[0].to(device), _align_target(batch[1].to(device))
                pred = self._native(window, step_size=self._step_size)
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
                        window, target = batch[0].to(device), _align_target(batch[1].to(device))
                        pred = self._native(window, step_size=self._step_size)
                        val_loss += loss_fn(pred, target).item()
                        n_val += 1
                history["val_loss"].append(val_loss / max(n_val, 1))

            for cb in callbacks or []:
                cb(epoch=epoch, loss=avg_train)

        return TrainingResult(history=history)

    # --- Introspection ----------------------------------------------------

    @property
    def native_model(self) -> PhysicsTransformer:
        return self._native
