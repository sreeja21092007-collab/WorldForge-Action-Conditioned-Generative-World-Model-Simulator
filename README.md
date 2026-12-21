# WorldForge — `week1-latent-encoding`

**GitHub Branch:** `week1-latent-encoding`  
**Purpose:** Encode preprocessed `week1-dataset` RGB frames into validated PyTorch latent tensors using a frozen pretrained Variational Autoencoder (`stabilityai/sd-vae-ft-mse`).

## Directory Layout

```
week1-latent-encoding/
├── models/
│   └── vae_encoder.py          # Pretrained AutoencoderKL wrapper
├── encoding/
│   └── encode_frames.py        # Batch CLI encoder reading week1-dataset manifest
├── utils/
│   └── tensor_utils.py         # Image loaders, shape/NaN/Inf validators, safe I/O
├── outputs/
│   ├── latents/                # Saved .pt latent tensors ([1, 4, 32, 32])
│   └── sample_encoding_report.json
├── requirements.txt
└── README.md
```

## Setup

```bash
cd week1-latent-encoding
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Ensure `week1-dataset/dataset/preprocessed/preprocess_manifest.json` exists first, then run:

```bash
python encoding/encode_frames.py \
  --dataset-dir ../week1-dataset \
  --output-dir outputs \
  --model-id stabilityai/sd-vae-ft-mse \
  --target-size 256
```

Quick smoke test on the first 4 frames on CPU:

```bash
python encoding/encode_frames.py --device cpu --limit 4
```

## Tensor Contract

| Stage | Shape | Dtype | Range |
| :--- | :---: | :---: | :--- |
| Input RGB frame | `[1, 3, 256, 256]` | `torch.float32` | `[-1.0, 1.0]` |
| Output VAE latent | `[1, 4, 32, 32]` | `torch.float32` | Scaled by `0.18215` |

- **Spatial downsampling:** `8×` (`256 → 32` per axis)
- **Element reduction:** `196,608 → 4,096` (`48.0×`)
- **Validation checks:** tensor rank, RGB channel count, divisibility by 8, range bounds, finite check (`torch.isfinite`), exact output shape assertion.

## Verification

Inspect a saved latent tensor:

```bash
python -c "import torch; t = torch.load('outputs/latents/wf_ep001_0000.pt'); print(t.shape, t.dtype, bool(torch.isfinite(t).all()))"
```

Expected output:
```
torch.Size([1, 4, 32, 32]) torch.float32 True
```
