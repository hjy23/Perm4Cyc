# Perm4Cyc

Perm4Cyc predicts cyclic peptide permeability from molecular structure. The repository includes processed **Caco-2** and **PAMPA** assay data, fixed train/test splits, and a PyTorch training pipeline for regression and binary classification. The default experiment predicts the continuous `Caco2` measurement.

## Model overview

The default model combines four representations of each peptide.

| Input | Encoder | Representation |
| --- | --- | --- |
| SMILES | PeptideCLM-2 | Molecular sequence |
| 2D molecular graph | Graphormer | Atom features and bond connectivity |
| 3D conformers | Graphormer | Spatial relationships, averaged over up to five conformers |
| HELM | Frozen HELM-BERT | Peptide monomers and their connections |

The prediction head takes the concatenated encoder outputs. For regression, training combines mean squared error with two contrastive objectives. One encourages peptides with similar target values to have similar representations within each modality. The other aligns representations of the same peptide across modalities.

[config.yaml](config.yaml) controls the active modalities, data paths, model settings, and training schedule. The environment and some experiment names retain the original `MCPerm` identifier.

## Environment setup

Run the commands below from the repository root in **Bash on Linux or WSL2**. The [Conda environment](environment.yml) pins Linux packages, Python 3.12.11, PyTorch 2.7.1 with CUDA 11.8, PyTorch Geometric 2.6.1, RDKit 2025.3.3, and Transformers 4.53.0. The GPU launcher requires an NVIDIA GPU visible to PyTorch.

```bash
PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu118 \
PIP_FIND_LINKS=https://data.pyg.org/whl/torch-2.7.0+cu118.html \
conda env create -f environment.yml
conda activate MCPerm

python -c "import torch, torch_geometric, rdkit, transformers; print(torch.__version__, torch.cuda.is_available())"
python script/train.py --help
```

The two package sources supply the pinned [PyTorch CUDA wheels](https://pytorch.org/get-started/previous-versions/) and [PyG extensions](https://data.pyg.org/whl/torch-2.7.0+cu118.html). Check that the first Python command prints `True` for CUDA before using `run_train.sh`.

### Pretrained encoders

The full model needs two external checkpoints. Download each complete repository, including tokenizer files, configuration, weights, and custom Python modules. Review the custom code before loading it. For reproducible runs, record the checkpoint revisions you use.

| Checkpoint | Local directory expected by `config.yaml` |
| --- | --- |
| [PeptideCLM-2](https://huggingface.co/aaronfeller/peptideclm-2-mlm-base) | `models/peptideclm-2-mlm-base/` |
| [HELM-BERT](https://huggingface.co/Flansma/helm-bert) | `models/helm-bert/` |

```bash
huggingface-cli download aaronfeller/peptideclm-2-mlm-base --local-dir models/peptideclm-2-mlm-base
huggingface-cli download Flansma/helm-bert --local-dir models/helm-bert
```

## Data

The [data directory](data/) contains processed CycPeptMPDB records. Each assay has two alternative partitions of the same molecules. The random split uses the standard filenames. The scaffold split uses filenames containing `_scaffold_`. Always pair files from the same assay and split.

| Assay and target column | Split | Training rows | Test rows |
| --- | --- | ---: | ---: |
| `Caco2` | Random | 1,135 | 127 |
| `Caco2` | Scaffold | 1,136 | 126 |
| `PAMPA` | Random | 6,264 | 696 |
| `PAMPA` | Scaffold | 6,264 | 696 |

The counts describe the CSV files before feature preprocessing. The loader requires `SMILES`, `HELM`, and the selected target column. It rejects duplicate SMILES within a file and overlapping SMILES across a train/test pair. Regression uses the assay column. Classification uses the binary `label` column.

> **Caco-2 missing values.** [utils/preprocess.py](utils/preprocess.py) defines `-10` as a missing-value marker. Each Caco-2 split contains nine such training rows and one such test row. [script/train.py](script/train.py) accepts these values as numeric regression targets. The commands below preserve them, so they can affect both training and reported metrics. Document your handling of these rows when comparing experiments.

### Prepare features and conformers

The default configuration points to a shared `data/CycPeptMPDB_Peptide_Assay_All_processed.csv` and a conformer directory. These resources are external. The following steps build inputs from the supplied splits and override the feature and cache paths at training time.

**1. Create one structure table per assay.** The two assays can assign different HELM strings to the same SMILES. Separate tables preserve those assignments. Each table contains only molecular inputs. Training and test labels stay in their original files. The random and scaffold splits for each assay share the same set of SMILES–HELM pairs.

```bash
python - <<'PY'
from pathlib import Path
import pandas as pd

cache = Path("data/cache")
cache.mkdir(parents=True, exist_ok=True)
for assay in ("Caco2", "PAMPA"):
    prefix = f"data/CycPeptMPDB_Peptide_Assay_{assay}_processed"
    structures = pd.concat([
        pd.read_csv(f"{prefix}_{part}.csv", usecols=["SMILES", "HELM"])
        for part in ("train", "test")
    ], ignore_index=True)
    assert structures["SMILES"].is_unique and not structures.isna().any().any()
    structures.to_csv(cache / f"{assay}_features.csv", index=False)
    print(assay, len(structures))
PY
```

Expect `Caco2 1262` and `PAMPA 6960`.

**2. Generate 3D conformers.** Start with the assay you plan to train. Set `assay=PAMPA` and repeat the block before running the PAMPA example.

```bash
assay=Caco2
python utils/3D_conformation_generation.py \
  --csv-path "data/cache/${assay}_features.csv" \
  --output-dir data/conformation_All_conf5 \
  --num-conformers 50 --num-output-conformers 5 --random-seed 42
```

The generator writes SDF files keyed by SMILES. Review generation failures before training. The trainer builds a tensor cache on first use. The examples enable `--strict-preprocessing` so that missing features stop the run instead of silently changing the evaluation set. Check `data/cache/*_failures.csv` for errors such as missing SDF files or molecules above the configured 128-heavy-atom limit. After fixing inputs, use `--rebuild-cache` for a new run.

## Model training

### Caco-2 regression on the random split

The default training schedule uses five shuffled folds, seed 42, a batch size of 64, AdamW with an initial learning rate of `1e-4`, cosine decay, and up to 200 epochs. Early stopping uses a patience of 15 epochs.

```bash
bash run_train.sh 0 \
  --run-name Perm4Cyc_Caco2_random \
  --feature-csv-path data/cache/Caco2_features.csv \
  --cache-path data/cache/Caco2_conf5.pt \
  --strict-preprocessing
```

The first argument selects the GPU. The launcher passes subsequent options to [script/train.py](script/train.py). For a short check, append `--fold 1 --num-epochs 1 --batch-size 4 --num-workers 0`. A single fold produces no five-model ensemble.

### PAMPA regression on the scaffold split

Change the regression target, both split files, the feature table, and the cache together. This example sets a 100-epoch limit.

```bash
bash run_train.sh 0 \
  --run-name Perm4Cyc_PAMPA_scaffold \
  --regression-target PAMPA \
  --train-csv-path data/CycPeptMPDB_Peptide_Assay_PAMPA_processed_scaffold_train.csv \
  --test-csv-path data/CycPeptMPDB_Peptide_Assay_PAMPA_processed_scaffold_test.csv \
  --feature-csv-path data/cache/PAMPA_features.csv \
  --cache-path data/cache/PAMPA_conf5.pt \
  --num-epochs 100 --strict-preprocessing
```

For the other two combinations, add `_scaffold` after `processed` in both Caco-2 filenames or remove it from both PAMPA filenames. The scaffold designation applies to the outer train/test split. Regression still uses shuffled K-fold validation within the training pool.

### Evaluation and outputs

The trainer selects each fold's checkpoint by validation R² for regression or validation ROC AUC for classification. It also logs test metrics every epoch. Use validation metrics for model selection. Once all five checkpoints are present, the trainer averages their predictions on the fixed test set. Regression metrics include MAE, RMSE, R², and Pearson correlation.

Each experiment creates a directory under `runs/<run_name>_<timestamp>_<task>/`.

| Path within the run | Contents |
| --- | --- |
| `config_resolved.yaml` | Effective settings and input metadata |
| `checkpoints/best_model_fold*.pt` | Selected model for each fold |
| `checkpoints/training_state_fold*.pt` | State for resuming training |
| `results/holdout_split.csv` | Train/test assignments after preprocessing |
| `results/epoch_metrics_fold*.csv` | Per-epoch metrics |
| `results/ensemble_test_metrics.csv` | Final ensemble scores and test sample count |
| `results/ensemble_test_predictions.csv` | Targets, per-fold predictions, and ensemble predictions |
| `tensorboard/` | TensorBoard logs |

To resume an interrupted run, use its existing directory and keep the original feature cache available. Replace the example path with your run directory.

```bash
python script/train.py --resume-run runs/Perm4Cyc_Caco2_random_YYYYMMDD_HHMMSS_regression
```
