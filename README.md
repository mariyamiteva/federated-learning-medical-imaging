# UPENN-GBM Federated Learning Prototype

Prototype for **federated learning on medical imaging** using the public **UPENN-GBM** glioblastoma MRI collection as the target dataset format. The prototype is designed to be presentation-ready and technically credible without requiring the full dataset to be bundled into the repo.

## What it demonstrates

- A realistic **federated learning topology** with multiple hospitals/clients
- A medical-imaging data pipeline tailored to **multi-parametric brain MRI**
- A lightweight **2D tumor segmentation** workflow using MONAI + PyTorch
- Simulation mode for local demo and development
- Clear path to switch from synthetic demo data to real **UPENN-GBM** NIfTI volumes and labels

## Model choice

To keep the prototype lightweight and presentable, the project uses a **small 2D UNet** trained on axial slices. This is simpler than a full 3D production pipeline, but preserves the most important architectural ideas:

- multi-modal MRI input (e.g. FLAIR, T1, T1GD, T2)
- segmentation label supervision
- federated client isolation
- server-side aggregation (FedAvg)

## Project structure

```text
upenn-gbm-fl-prototype/
├── app/
│   ├── preview_case.py           # quick local preview for one study
│   └── build_manifest.py         # create a manifest from downloaded NIfTI folders
├── data/
│   └── manifests/
│       └── sample_manifest.csv   # example format
├── docs/
│   └── architecture.md           # architecture explanation
├── fl/
│   ├── client.py                 # Flower client
│   ├── data.py                   # dataset loading, transforms, partitioning
│   ├── model.py                  # MONAI/PyTorch model
│   ├── server.py                 # Flower strategy and simulation entrypoint
│   ├── train.py                  # local train/eval loops
│   ├── types.py                  # config dataclasses
│   └── utils.py                  # helpers
├── scripts/
│   ├── create_demo_dataset.py    # create synthetic NIfTI demo dataset
│   └── run_simulation.sh         # helper shell script
├── requirements.txt
└── .env.example
```

## Expected data layout

The project assumes each study has these files available:

```text
<study_dir>/
  flair.nii.gz
  t1.nii.gz
  t1gd.nii.gz
  t2.nii.gz
  seg.nii.gz
```

The manifest CSV maps each study to file paths and optionally to a pseudo-site / hospital.

## Quick start (demo mode)

### 1) Create environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Create a synthetic demo dataset

```bash
python scripts/create_demo_dataset.py --output-dir ./demo_data --num-studies 24
python app/build_manifest.py --data-dir ./demo_data --output ./data/manifests/demo_manifest.csv
```

### 3) Run a federated simulation

```bash
python -m fl.server \
  --manifest ./data/manifests/demo_manifest.csv \
  --num-clients 4 \
  --rounds 3 \
  --local-epochs 1 \
  --batch-size 4 \
  --num-workers 0
```

## Using real UPENN-GBM data

1. Download the collection from TCIA.
2. Organize studies into the expected folder structure or adapt `app/build_manifest.py`.
3. Build a manifest CSV.
4. Run the same Flower simulation command against the real manifest.

## Example manifest

See `data/manifests/sample_manifest.csv`.

Required columns:

- `study_id`
- `site_id`
- `flair`
- `t1`
- `t1gd`
- `t2`
- `seg`
- `split` (`train` / `val`)

## Notes on federated partitioning

Real federated data usually lives at separate institutions. For a local simulation, this project supports two approaches:

1. **True site-aware partitioning** if your manifest contains real `site_id` values.
2. **Pseudo-site partitioning** by hashing study IDs when the source data comes from a single archive.

That makes the prototype useful even before a real multi-center deployment exists.

## Limitations

- This is a **prototype**, not a clinical model.
- The default pipeline is **2D**, not full 3D volumetric segmentation.
- It assumes local access to NIfTI data after download; it does not bundle TCIA assets.
- No PHI handling or deployment hardening is included.

## Next steps

- Add 3D UNet / SwinUNETR support
- Add Dice + Hausdorff metrics
- Add differential privacy via Opacus
- Add secure aggregation or enclave-based aggregation
- Add experiment tracking (MLflow / Weights & Biases)
- Add MONAI Label or simple web demo for qualitative slice review
