# VAEDecon

**Cell-type-specific gene expression deconvolution by a single-cell generative model**

VAEDecon is a deep learning framework for deconvolving bulk gene expression
profiles into cell-type proportions and cell-type-specific gene expression
profiles. The current `main` branch uses a staged workflow to reduce the
difficulty of optimizing cell-proportion inference and cell-type-specific gene
expression reconstruction jointly from the beginning, where both tasks can
have large errors. By separating cell-proportion learning, reconstruction
learning, and joint fine-tuning, the workflow helps balance inference
accuracy for both cell proportions and cell-type-specific expression
profiles.

## Features

- **Three-stage training workflow** for cell-proportion predictor pretraining,
  cell-type-specific gene expression profile (GEP) reconstruction training,
  and joint fine-tuning
- **Dedicated DeSide-style predictor branch** for cell-proportion
  learning in Stage 1
- **Multi-encoder VAE backbone** with `EncoderMLP`, `EncoderResMLP`,
  `GeneTransformerEncoder`, `EncoderPathNet`, `EncoderSGNN`, and
  `EncoderHybrid`
- **Inter-sample similarity loss** preserves sample-level variation within the
  same cell type so reconstructed cell-type-specific GEPs do not collapse to
  an over-smoothed average.
- **Hierarchy-aware repulsion loss** separates the latent embeddings of
  different cell types while preserving the hierarchy described in
  [Hierarchical structure of cell types](#hierarchical-structure-of-cell-types).
- **Residual GEP learning** lets the model predict sample-specific deviations
  around the average GEP profile of each cell type instead of learning only a
  single fixed profile.

## Installation

Create and activate the shared environment before installing either the source
checkout or the packaged release:

```bash
conda create -n vaedecon python=3.12
conda activate vaedecon
# Install the core scientific dependencies from conda-forge.
conda install -c conda-forge --strict-channel-priority "numpy>=1.26,<2.3" "scipy>=1.12,<1.16" "anndata=0.12.16" pip
```

### Install from source

From the repository root:

```bash
git clone https://github.com/OnlyBelter/VAEDecon.git
cd VAEDecon

# PyTorch (here CUDA 12.6 was used)
# For Linux or Windows with CUDA, install a compatible CUDA build first.
pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu126

# Install VAEDecon in editable mode
pip install -e .

```

### Install the packaged release

```bash
pip install vaedecon
```

## Quick start

Use `vaedecon-easy-train` for both training and prediction. Run the commands
from a directory where the relative paths in your YAML configuration resolve.

### Train and predict

The command trains a model and then runs any test sets configured in the YAML
file.

```bash
vaedecon-easy-train -c path/to/training_config.yaml
```

### Predict with an existing model

Use `--skip-training` to reuse a trained model. Set `data.test_sets` in the
prediction YAML to the datasets you want to predict. The model's saved
configuration supplies its architecture and training settings.

```bash
vaedecon-easy-train \
  -c path/to/prediction_config.yaml \
  --skip-training \
  --model-dir path/to/final_model
```

Add `--overwrite-outputs` when you want to rerun in a location that already
contains outputs. VAEDecon moves existing outputs to a backup before
proceeding. For training, it starts a fresh run rather than resuming the
previous one. In prediction-only mode, it backs up existing prediction
results and configuration, then writes new ones. You can include this option
on every invocation; it has nothing to back up when the output location is
new or empty.

For test-set setup and prediction details, see the
[usage guide](docs/usage.md). For YAML fields and staged-training options, see
the [configuration guide](docs/configuration.md).

## Data and configuration

VAEDecon uses one YAML configuration file to control data loading, staged
training, model architecture, loss terms, and evaluation outputs. Start with
[`vaedecon/configs/example_config.yaml`](vaedecon/configs/example_config.yaml)
and see the [configuration guide](docs/configuration.md) for details.


## Examples

See the `examples/` directory for runnable scripts:

- `examples/train_example.py`
- `examples/inference_example.py`

## Hierarchical structure of cell types

```mermaid
flowchart LR
    TME["Tumor Microenvironment (TME)"] --> Lym["Lymphoid lineage"]
    TME --> Mye["Myeloid lineage"]
    TME --> Stro["Stromal lineage"]
    TME --> Cancer["Tumor compartment"]

    Lym --> NK["NK"]
    Lym --> B_cells["B cells"]
    B_cells --> Non_plasma_B["Non-plasma B cells"]
    B_cells --> Plasma_B["Plasma B cells"]

    Lym --> T_cells["T cells"]
    T_cells --> CD4_T["CD4 T cells"]
    T_cells --> CD8_T_GZMK["GZMK+ CD8 T cells"]
    T_cells --> CD8_T_eff["Effector CD8 T cells"]
    T_cells --> DN_T["Double-negative-like T cells"]

    Mye --> Mono["Mononuclear phagocytes"]
    Mono --> Monocytes["Monocytes"]
    Mono --> Macrophages["Macrophages"]

    Mye --> DC["Dendritic cells (DC)"]
    Mye --> Mast_cells["Mast cells"]
    Mye --> Neutrophils["Neutrophils"]

    Stro --> Endo["Endothelial cells"]
    Stro --> Fib["Fibroblasts"]
    Fib --> CAFs["Cancer-associated fibroblasts (CAFs)"]
    Fib --> Myofibroblasts["Myofibroblasts"]

    Cancer --> Cancer_cells["Cancer cells"]

    style TME fill:#f9f,stroke:#333,stroke-width:2px
    style Lym fill:#bbf,stroke:#333
    style Mye fill:#bfb,stroke:#333
    style Stro fill:#fbb,stroke:#333
    style Cancer fill:#ffb,stroke:#333
```
