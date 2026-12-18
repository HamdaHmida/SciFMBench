# SciFMBench

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)

A unified benchmarking framework for **fluid-dynamics Scientific Foundation Models (SciFMs)** and neural operators.

<p align="center">
  <img src="assets/banner.png" alt="SciFMBench Banner" width="100%">
</p>

Open-source SciFMs and neural operators ship with different tensor layouts, conditioning conventions, checkpoint formats, and training pipelines. **SciFMBench** wraps each model behind a single adapter contract so they can be trained, finetuned, smoke-tested, and evaluated apples-to-apples—without modifying upstream model code.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│  Engine / CLI        train | finetune | test | smoke-test       │
├─────────────────────────────────────────────────────────────────┤
│  Benchmark Layer     shared splits, normalization, metrics      │
├─────────────────────────────────────────────────────────────────┤
│  Model Adapters      thin BaseModel wrappers (no upstream edits)│
├─────────────────────────────────────────────────────────────────┤
│  Vendored Models     MPP, DPOT, GPhyT, Poseidon, CNO, FFNO, ... │
└─────────────────────────────────────────────────────────────────┘
```

### Design Principles

1. **Adapter Pattern (Zero Upstream Edits)**  
   Each model lives in `models/<Name>/` with unmodified upstream source files and a thin `adapter.py` implementing `core.base_model.BaseModel`. Upstream updates only require syncing the vendored files and, if needed, adjusting the adapter.

2. **Native Training, Canonical Evaluation**  
   - **Training** delegates to each model's native loop (`adapter.train(...)`), preserving author-intended optimizers, schedulers, and losses.
   - **Evaluation** operates on a shared canonical tensor layout, shared splits, and shared metrics so comparisons reflect model performance rather than wrapper artifacts.

3. **Canonical Fluid-Dynamics Tensor Contract**  
   Every adapter implements `from_canonical` and `to_canonical` to map between its native format and the framework's canonical 5D tensor:

   ```text
   canonical = (B, Nx, Ny, T, C) float32
   ```

   | Axis | Description |
   | --- | --- |
   | `B` | Batch size |
   | `Nx` | Grid points along x |
   | `Ny` | Grid points along y |
   | `T` | Time-window length |
   | `C` | Physical state channels (e.g. `vx`, `vy`, `pressure`, `density`) |

---

## Supported Models

| Registry ID | Architecture / Family | Native Input → Output | Config File |
| --- | --- | --- | --- |
| `MPP` | Axial Vision Transformer (`AViT`) | `(T, B, C, Nx, Ny)` → `(B, C, Nx, Ny)` | `mpp_avit_s_config.yaml`, `mpp_avit_ti_config.yaml` |
| `DPOT` | Denoising Pretrained Operator Transformer | `(B, Nx, Ny, T, C)` → `(B, Nx, Ny, T_out, C)` | `dpot_ti_config.yaml` |
| `GPhyT` | General Physics Transformer (`GPT_S`/`M`/`L`/`XL`) | `(B, T, Nx, Ny, C)` → `(B, 1, Nx, Ny, C)` | *(adapter defaults to `GPT_S`)* |
| `Poseidon` | Scalable Operator Transformer (`ScOT`, SwinV2) | `(B, C, Nx, Ny)` → `(B, C_out, Nx, Ny)` | `poseidon_t_config.yaml` |
| `CNO` | Time-Conditioned Convolutional Neural Operator | `(B, C, Nx, Ny)` + `t` → `(B, C_out, Nx, Ny)` | `cno_config.yaml` |
| `FFNO` | Factorized Fourier Neural Operator | `(B, Nx, Ny, 6)` → `(B, C_out, Nx, Ny)` | `ffno_config.yaml` |
| `FactFormer` | Factorized Attention Block (`FABlock2D`) | `(T, B, C, Nx, Ny)` → `(B, C_out, Nx, Ny)` | `factformer_config.yaml` |
| `OFormer` | Mesh-Free Operator Transformer Autoencoder | `(T, B, C, Nx, Ny)` → `(B, C_out, Nx, Ny)` | `oformer_autoencoder_config.yaml` |
| `KAN` / `KANConv` | Kolmogorov–Arnold Network Baselines | `(T, B, C, Nx, Ny)` → `(B, C_out, Nx, Ny)` | — |
| `my_model` | Minimal adapter template / scaffold | `(T, B, C, Nx, Ny)` → `(B, C, Nx, Ny)` | — |

All config files live in `configs/models/`.

---

## Installation

```bash
# 1. Clone the repository
git clone <repo-url>
cd SciFMBench

# 2. Create and activate a virtual environment (or conda environment)
python3 -m venv .venv
source .venv/bin/activate

# 3. Install core dependencies
pip install -r requirements.txt

# 4. Optional: required for Poseidon (ScOT)
pip install transformers
```

---

## Quick Start

### 1. List Registered Models

```bash
python3 -m engine.test_models --list-models
```

### 2. Smoke-Test a Model

Before launching a full training run, verify that an adapter builds, runs forward, round-trips through `from_canonical` / `to_canonical`, and completes one training epoch with finite, well-behaved losses on synthetic data:

```bash
# Test a single model
python3 -m engine.test_models --model DPOT
python3 -m engine.test_models --model GPhyT
python3 -m engine.test_models --model Poseidon
python3 -m engine.test_models --model CNO
python3 -m engine.test_models --model FFNO

# Run smoke tests across all registered models
python3 -m engine.test_models --list-passing
```

Exit code is `0` on `PASS` and `1` on `FAIL`, making it suitable for CI and pre-flight checks.

### 3. Train, Finetune, or Evaluate via the Unified CLI

`engine.run` (or top-level `run.py`) dispatches `train`, `finetune`, and `test` modes using YAML (or JSON) configs:

```bash
# Train from scratch (uses `basic_config` section by default)
python3 -m engine.run \
    --model MPP \
    --mode train \
    --config configs/models/mpp_avit_s_config.yaml

# Finetune from pretrained weights (uses `finetune` section)
python3 -m engine.run \
    --model Poseidon \
    --mode finetune \
    --config configs/models/poseidon_t_config.yaml \
    --weights ../weights/Poseidon-T

# Zero-shot evaluation
python3 -m engine.run \
    --model MPP \
    --mode test \
    --config configs/models/mpp_avit_s_config.yaml \
    --weights ../weights/MPP_AViT_S

# Select a specific YAML section explicitly (or use --auto-section)
python3 -m engine.run \
    --model DPOT \
    --mode finetune \
    --config configs/models/dpot_ti_config.yaml \
    --section frozen
```

### 4. YAML Config Variants

Model configs use YAML anchors to define consistent experiment variants:

| Section | Purpose |
| --- | --- |
| `basic_config` | Train from scratch (`pretrained: False`, all parameters trainable) |
| `finetune` | Load `pretrained_ckpt_path`, fine-tune all layers |
| `frozen` | Load pretrained weights, freeze backbone, train head/projections only |
| `less_frozen` | Partial unfreezing (e.g., embeddings/projections + head) |

### 5. Dedicated Model Scripts

For specialized training/finetuning workflows, `engine/` also provides model-specific runners:

```bash
# Finetune MPP (AViT-S or AViT-Ti) with variant & CLI overrides
python3 -m engine.finetune_mpp \
    --config configs/models/mpp_avit_s_config.yaml \
    --variant frozen \
    --weights ../weights/MPP_AViT_S \
    --output ../weights/MPP_AViT_S_finetuned.pt \
    --epochs 10 --lr 1e-4 --batch-size 1 --device cuda

# Train / finetune FactFormer (single FABlock2D)
python3 -m engine.finetune_factformer \
    --config configs/models/factformer_config.yaml \
    --variant basic_config \
    --epochs 10 --lr 1e-4 --batch-size 1 --device cuda

# Train OFormer autoencoder
python3 -m engine.train_oformer_autoencoder \
    --config configs/models/oformer_autoencoder_config.yaml
```

> **Note on FactFormer checkpoints:** Upstream `FactFormer_checkpoint.pth` contains weights for the full 4-layer encoder + propagator + decoder architecture, whereas the current adapter wraps a single `FABlock2D` layer. Train from scratch unless using a matching checkpoint.

---

## Project Structure

```text
SciFMBench/
├── assets/
│   └── banner.png                   # Project banner
├── configs/
│   ├── datasets/                    # Dataset path & split configs
│   └── models/                      # Per-model YAML experiment configs
│       ├── cno_config.yaml
│       ├── dpot_ti_config.yaml
│       ├── factformer_config.yaml
│       ├── ffno_config.yaml
│       ├── mpp_avit_s_config.yaml
│       ├── mpp_avit_ti_config.yaml
│       ├── oformer_autoencoder_config.yaml
│       └── poseidon_t_config.yaml
├── core/                            # Framework contracts (ABCs)
│   ├── base_model.py                # BaseModel ABC, CanonicalSample, registry
│   ├── base_processor.py            # Pre/post-processing contract
│   └── base_metric.py               # Shared canonical evaluation metrics
├── data/                            # Data utilities & synthetic smoke-test loader
│   ├── data_utils.py
│   └── synthetic.py
├── engine/                          # CLI runners & verification scripts
│   ├── run.py                       # Unified train / finetune / test CLI
│   ├── test_models.py               # Automated adapter smoke-test suite
│   ├── finetune_mpp.py              # MPP finetuning runner
│   ├── finetune_factformer.py       # FactFormer training/finetuning runner
│   └── train_oformer_autoencoder.py # OFormer autoencoder training runner
├── models/                          # One subpackage per model (vendored + adapter)
│   ├── CNO/
│   ├── DPOT/
│   ├── FFNO/
│   ├── FactFormer/
│   ├── KAN/
│   ├── MPP/
│   ├── OFormer/
│   ├── Poseidon/
│   ├── gphyt/
│   └── my_model/                    # Minimal adapter scaffold
├── processing/                      # Model-specific pre/post processors
├── utils/                           # Config loading and global seeding
│   ├── config.py
│   └── seed.py
├── data_import.py
├── run.py                           # Top-level launcher (delegates to engine.run)
├── requirements.txt
└── README.md
```

---

## Adding a New Model

1. **Vendor upstream code** into `models/<Name>/` without editing upstream files.
2. **Create `models/<Name>/adapter.py`** subclassing `core.base_model.BaseModel` and decorated with `@register`:
   - `metadata` (`ModelMetadata` with unique `name`)
   - `build(cfg)` — translate flat/nested config dict and instantiate the upstream model
   - `forward(x)` — native forward pass
   - `from_canonical(sample)` / `to_canonical(y_native)` — layout conversions to/from `(B, Nx, Ny, T, C)`
   - `load_weights(source)` / `save_weights(destination)` — checkpoint I/O
   - `train(train_dataset, val_dataset, *, cfg, callbacks)` — native training loop returning `TrainingResult`
   - `native_model` property — expose underlying `nn.Module`
3. **Export the adapter** in `models/<Name>/__init__.py`.
4. **Add a YAML config** in `configs/models/<name>_config.yaml` and register a smoke-test entry in `engine/test_models.py`, then verify with:

   ```bash
   python3 -m engine.test_models --model <Name>
   ```

---

## Weights & Datasets Convention

Large checkpoints and raw datasets are kept **outside** the repository as sibling directories:

```text
<workspace>/
├── SciFMBench/              # This repository
├── weights/                 # Pretrained & finetuned checkpoints
│   ├── MPP_AViT_S
│   ├── MPP_AViT_Ti
│   ├── Poseidon-T/          # HuggingFace snapshot (camlab-ethz/Poseidon-T)
│   └── ...
└── datasets/                # Raw PDE datasets (e.g., PDEBench HDF5 files)
    └── PDEBench/
        └── 2D/
            ├── shallow-water/
            ├── NS_incom/
            ├── CFD/
            └── diffusion-reaction/
```

Point `--weights` (or `pretrained_ckpt_path` in YAML) to `../weights/<checkpoint>`. Any in-repo `weights/` directory is ignored by `.gitignore`.

> **Note:** The in-repo `data/` directory contains framework code (loaders, transforms, synthetic data generator), not raw dataset files.

---

## Roadmap

| Component | Status |
| --- | --- |
| `BaseModel` ABC, `CanonicalSample`, and model registry | Done |
| Adapters for MPP, DPOT, GPhyT, Poseidon, CNO, FFNO, FactFormer, OFormer, KAN | Done |
| Per-model YAML configs with `basic_config` / `finetune` / `frozen` / `less_frozen` | Done |
| Automated smoke-test suite (`engine/test_models.py`) | Done |
| Unified CLI runner (`engine/run.py`) | Done |
| Real PDEBench / multi-dataset loader integration | In progress |
| Canonical multi-model benchmark evaluation suite | Planned |
| Unified training runner (experiment tracking, checkpointing, AMP) | Planned |

---

## License

TBD.
