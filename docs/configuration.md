# Configuration guide

This guide explains how to use `vaedecon/configs/example_config.yaml` on the
current `main` branch. It focuses on the configuration structure that you
edit most often when training and evaluating VAEDecon.

Use this page when you want to:

- understand what each top-level config section does,
- decide which fields matter for your workflow,
- configure staged training on `main`, or
- find the right place to tune losses and outputs.

For concrete defaults, start with
`vaedecon/configs/example_config.yaml`. For design history and feature
rationale, see the files in `docs/superpowers/specs/`.

## How the config is organized

VAEDecon uses one YAML file with four top-level sections:

- `data`: training inputs, reference inputs, preprocessing, and inference
  datasets,
- `training`: optimizer settings, checkpoint behavior, staged training, and
  logging,
- `model`: architecture, routing, cell-proportion prediction, residual
  learning, and loss weights,
- `evaluation`: plotting, exported outputs, and inference-time settings.

In practice, most runs only need edits in a small subset of fields:

1. Update file paths in `data`.
2. Turn staged training on or off in `training.staged_training`.
3. Choose the predictor and loss weights in `model`.
4. Choose plots and saved outputs in `evaluation`.

## Data section

The `data` section controls what VAEDecon reads and how it prepares training
and inference inputs.

### Core training inputs

These fields define the main training inputs:

- `data.simu_bulk_file_path`: mixed bulk training datasets,
- `data.sct_file_path`: single-cell-type GEP (sctGEP) reference datasets used for reference statistics
  and related workflows,
- `data.data_dir`: base dataset directory when relative paths are used.

The current code accepts lists for `sct_file_path` and
`simu_bulk_file_path`. That keeps the layout flexible for multi-dataset
workflows.

### Preprocessing and scaling

These fields control input preprocessing:

- `data.scaling_by_constant`
- `data.scaling_factor`
- `data.remove_low_var_genes`
- `data.min_var`
- `data.force_reprocess`

Use `remove_low_var_genes` carefully in staged runs. The staged workflow
depends on a shared gene space across stages, so data consistency matters more
than aggressive per-stage filtering.

For bulk-only stage one, VAEDecon intersects the input genes. If variance
filtering is enabled, it renormalizes the common genes to one million and
filters by sample variance in linear TPM space before the train/validation
split. It then renormalizes the selected genes to one million, applies
`log2(TPM + 1)`, and optionally scales by a constant. No further gene-length
correction is applied. Reconstruction and joint fine-tuning reuse the selected
gene list and cached bulk inputs without filtering or preprocessing them again.

For newly trained staged models, inference uses the saved ordered gene list
without filtering by test-set variance. Extra input genes are ignored, and
missing model genes are zero-padded after normalization of the genes present.
Pathway values are calculated separately from the normalized gene profile;
the combined gene and pathway profile is not normalized to one million.

#### Processed-data cache behavior

`data.force_reprocess` controls whether VAEDecon rebuilds the processed-data
cache for the current cache key:

- `false` (the default) reuses a valid cache when one exists. The cache key
  includes resolved input paths and preprocessing settings.
- `true` ignores a valid cache for the current key and preprocesses the data
  again.

Changing training input paths selects a different cache key. If that key has
no cache yet, VAEDecon preprocesses the inputs even when
`force_reprocess: false`. The cache is stored under
`data.data_dir/processed_training_sets/`.

The general training cache key uses paths, not file contents. Bulk-only
stage-one caches also include source file sizes and modification times.
Neither is a full content hash. If you replace a file in place without
changing its identity metadata, `force_reprocess: false` can reuse old data.
Set `force_reprocess: true` to rebuild that cache.

When reusing a stage-one predictor for reconstruction, VAEDecon rebuilds a
missing or incomplete bulk-only cache in a separate directory if the configured
sources and preprocessing fingerprint match the saved predictor. It checks
the saved gene order, cell types, sample split, and exclusions before starting
reconstruction. A source or configuration mismatch stops the run. The source
fingerprint uses file metadata, not a full content hash.

Training asks for confirmation before replacing a forced or incomplete cache
and preserves the old cache in a `previous_outputs_*` directory. A
noninteractive run requires `--overwrite-outputs` or
`overwrite_outputs=True`. If cache files appear after the initial check,
training stops without replacing them.

This setting only controls preprocessing; it does not force model training.
If the configured model directory already contains a checkpoint,
`train_vaedecon` skips training. To train with changed data, use a new
`training.naming_postfix` so the run uses a new model directory.

#### Indexed matched targets

Set `data.matched_sct_target_storage: indexed` to build an experimental
float32 reference-profile bank and integer indices for matched SCT targets.
The default, `dense`, retains the existing cache format. Indexed and dense
caches use separate keys; changing the setting does not modify an existing
cache. Indexed profiles use the ordered model gene list and are renormalized
over that selected list before log transformation and optional scaling.
Cache validation uses file paths, sizes, and modification times rather than
full file hashes.

The reference reader processes profiles in source order, one bounded block of
rows at a time, instead of loading the entire expression matrix into memory.
It uses a 32 MiB target to estimate block size; this is not a limit on total
memory use, which also includes the profile bank and temporary arrays.

CSC (Compressed Sparse Column) is a matrix storage format that groups stored
values by column and avoids storing most zeros. In an SCT reference, rows are
profiles and columns are genes. For CSC references, the reader scans selected
gene columns for each row block to manage memory use. This access pattern can
be slower, so preprocessing speed depends on the input layout.

### Reference gene mean and standard deviation

VAEDecon can compute reference gene mean and standard deviation from either
SCT references or pooled single-cell data:

- `data.gene_mean_std_source: "sct_gep"` uses SCT reference data and is the
  default option.
- `data.gene_mean_std_source: "pooled_sc"` uses a pooled single-cell
  `.h5ad`.

Related fields:

- `data.gene_mean_std_sct_gep_file_path`
- `data.pooled_sc_h5ad_path`
- `data.pooled_sc_cell_type_col`
- `data.pooled_sc_cell_subtype_col`
- `data.pooled_sc_sample_size`
- `data.pooled_sc_seed`

Use the pooled single-cell fields only when
`gene_mean_std_source="pooled_sc"`.

### Matched supervision bundles

`data.training_target_sets` defines named bulk inputs and optional matched
supervision bundles.

Each named entry can include:

- `training_set_file_path`
- `training_set_sample2cell_id_file_path`
- `training_sct_gep_file_path`

This section is especially relevant when you enable matched sctGEP
supervision losses.

Matched SCT profiles are restricted to the model's ordered genes, normalized
to one million in linear expression space, and transformed to `log2(x + 1)`.
Training applies the configured constant scaling afterward. SCT evaluation
uses the same gene-subset normalization without constant scaling. The existing
mean-centered residual supervision remains in place before final decoder
normalization.

The corrected SCT target scale requires a new target cache and a new
reconstruction training run. Existing checkpoints remain usable for evaluation,
but use a fresh evaluation output directory so old SCT artifacts are not
reused or overwritten.

For `cell_prop_predictor_pretrain`, only `training_set_file_path` is required.
The stage ignores mapping and SCT paths until reconstruction begins. When
`simu_bulk_file_path` is also set, it must specify the same bulk files.
Sample IDs are recorded as `<training-set-name>::<sample-id>`.

When `model.loss_coefficient.cell_type_sct_gep_weight` is greater than zero,
VAEDecon uses `training_set_file_path` values from these bundles as bulk
training inputs when `data.simu_bulk_file_path` is empty. The processed-data
cache key includes the bulk, sample-to-cell mapping, and SCT reference paths
from each bundle.

### Training sctGEP cell-proportion threshold

`data.training_sct_gep_cell_prop_threshold` is used by the current code to
mask matched sctGEP supervision for very small cell-type fractions.

Treat it as a stability threshold, not as a biological definition.

### Named test sets

`data.test_sets` lets you define multiple named inference datasets in one
config. Each named entry can include:

- `test_set_file_path`
- `sct_gep_file_path`
- `test_set_sample2cell_id_file_path`
- `dataset_type`: `test` by default, or `tcga` for a linear TPM CSV.
- `tcga_comparisons`: optional reference paths for TCGA comparisons.

This is useful when you want one trained model to run across several
benchmark or ablation datasets without rewriting the config each time.

For TCGA, provide a sample-by-gene CSV with sample IDs in the first column.
Don't provide SCT or sample-to-cell mapping files for a TCGA entry. The
optional comparison paths are:

- `deside_proportion_file_path`: enables the DeSide comparison.
- `cancer_purity_file_path`, `cancer_type_mapping_file_path`, and
  `deside_cpe_ccc_file_path`: together enable the CPE comparison.

The last file contains precomputed DeSide-versus-CPE CCC values, not the
output from the current model. Missing comparison inputs skip the affected
comparison without skipping prediction. A malformed input records a failed
comparison in the run manifest.

For end-to-end training and inference steps, see the
[usage guide](usage.md).

## Training section

The `training` section controls optimization, checkpointing, staged training,
and logging.

### Core optimization settings

The most commonly edited fields are:

- `training.output_dir`
- `training.naming_postfix`
- `training.learning_rate`
- `training.batch_size`
- `training.num_epochs`
- `training.n_early_stopping_patience`
- `training.optimizer_cls`
- `training.saved_model_selection`

`saved_model_selection` controls which checkpoint inference loads:

- `best`: load the lowest validation-loss checkpoint,
- `last`: load the final completed checkpoint.

### Device and data loader settings

Use these fields to control hardware and loader behavior:

- `training.devices`: the number of accelerator devices to use for training
  and inference. In most runs, this means the number of GPUs.
- `training.device`: the backend type to use. The current code accepts
  `auto`, `cuda`, and `cpu`. Use `auto` to let the framework choose an
  available accelerator automatically.
- `training.train_dataloader_num_workers`
- `training.eval_dataloader_num_workers`

### Warmup and scheduler settings

The example config uses a warmup schedule plus a learning-rate scheduler.
The main fields are:

- `training.warmup_epochs`
- `training.scheduler_cls`
- `training.scheduler_params`

### Progress bar metrics

`training.prog_bar_metrics` controls which metrics appear in the progress bar
and logging loop. This only changes reporting, not training behavior.

### Debug overfit mode

`training.debug_overfit` creates a reproducible tiny-subset workflow for
diagnosis. It is useful when you need to answer questions like:

- can the model overfit a tiny dataset,
- is a new loss term wired correctly,
- are predictions saved correctly after training.

You usually do not need this block for normal experiments.

### Short performance comparisons

Use a small dataset for a quick correctness check. For representative
throughput, use the full training set and set each selected stage's
`max_epochs` to a small value such as 10 in a separate configuration. Use a
fresh `training.naming_postfix` for each comparison and preserve existing
checkpoints and caches. Keep the same seed, batch size, worker counts,
precision, stage checkpoints, and input files when comparing two versions.
These short runs measure speed, not convergence or final model quality. A
10-epoch run may not complete the configured learning-rate warmup.

From the repository root, use the read-only component benchmark to compare
the original and current similarity loss, finite checks, or target loading:

```bash
python -m examples.benchmark_training_performance loss --device cuda
python -m examples.benchmark_training_performance loss --device cuda --phase validation
python -m examples.benchmark_training_performance finite --device cuda
python -m examples.benchmark_training_performance loader --storage indexed --cache-dir /path/to/processed-cache
```

Use `--storage dense` with a dense cache. Loader mode reads uncompressed
`.npy` target caches only. Compare the same number of batches and worker
counts on both caches, and record server GPU utilization, CPU memory, and
storage activity. Loader memory reporting covers the parent process only.
The benchmark reports warmup separately; `--compile` enables compilation for
the similarity comparison. Whole-stage timings remain necessary to establish
whether an optimization improves end-to-end training.

To compare reference-profile reading without writing a target cache, run each
implementation in a separate process with the same input, model gene list,
profile count, and seed:

```bash
python -m examples.benchmark_training_performance reference --reference /path/to/reference.h5ad --gene-list-file /path/to/input_gene_list.txt --implementation baseline
python -m examples.benchmark_training_performance reference --reference /path/to/reference.h5ad --gene-list-file /path/to/input_gene_list.txt --implementation candidate
```

The benchmark reports read and normalization time, profile count, a value
sum, and parent-process peak memory. It does not time writing the profile
bank or the full training workflow. File-system caching and concurrent load
can affect results; repeat and alternate runs before comparing them.

## Staged training on main

The `main` branch supports a three-stage workflow through
`training.staged_training`.

The expected stage order is:

1. `cell_prop_predictor_pretrain`
2. `reconstruction_training`
3. `joint_finetune`

At a high level:

1. Stage 1 trains only the cell-proportion predictor from bulk inputs and
   cell-fraction labels. It does not instantiate an encoder or decoder.
2. Stage 2 trains the encoder and decoder for GEP reconstruction while the
   predictor stays frozen.
3. Stage 3 fine-tunes the full system jointly with a smaller learning rate.

This staged workflow reduces the difficulty of optimizing cell-proportion
prediction and cell-type-specific GEP reconstruction jointly from the start.
The historical stage-one objective also included reconstruction through a
frozen decoder; its loss curves are not directly comparable with this
proportion-only objective.

Stage one retains stored label precision, excludes zero-total-label and
zero-expression rows, and saves `split_manifest.csv`, `excluded_samples.csv`, and held-out
`validation_results`. PyTorch assigns the split using `training.seed`.
The predictor-only checkpoint can be used for H5AD or CSV inference without
SCT reference files. When test sets are configured, a multi-stage run
evaluates the best stage-one checkpoint before reconstruction starts. Set
`model.torch_compile: true` to enable compilation on CUDA for stage one as
well as later stages.

The optional `model.deside_group_cell_types` mapping combines named subtypes;
`model.deside_cell_types` selects and orders the resulting cell types.
Sigmoid models require the cancer cell type in that selection. Prediction
options include `deside_one_minus_alpha`, `deside_prediction_threshold`,
`deside_renormalize_non_cancer`, and `deside_fill_cancer_residual`. The
threshold is applied before normalization. Predictor-only CSV output uses
pandas' default floating-point serialization.

Grouped predictors can transfer only when the reconstruction inputs have the
same gene and cell-type order and the full VAE supports those cell types.

### Minimal staged training block

```yaml
training:
  staged_training:
    enabled: true
    run_stages:
      - cell_prop_predictor_pretrain
      - reconstruction_training
      - joint_finetune
    stage_init_checkpoints: {}
    stages:
      - name: cell_prop_predictor_pretrain
        max_epochs: 300
        train_modules: ["cell_prop_predictor"]
        freeze_modules: ["encoders", "decoder"]
        learning_rate_scale: 1.0
        loss_overrides:
          cell_prop: 1.0e4
        early_stopping:
          monitor: "val_cell_prop_loss"
          patience: 30
          min_delta: 0.0
      - name: reconstruction_training
        max_epochs: 500
        train_modules: ["encoders", "decoder"]
        freeze_modules: ["cell_prop_predictor"]
        learning_rate_scale: 1.0
        loss_overrides:
          cell_prop: 0.0
        early_stopping:
          monitor: "val_loss"
          patience: 50
          min_delta: 0.0
      - name: joint_finetune
        max_epochs: 100
        train_modules: ["cell_prop_predictor", "encoders", "decoder"]
        freeze_modules: []
        learning_rate_scale: 0.1
        early_stopping:
          monitor: "val_loss"
          patience: 20
          min_delta: 0.0
```

### Important staged-training requirements

The config validators enforce several requirements for staged training:

- `training.staged_training.enabled` requires at least one configured stage,
- stage names must be unique,
- staged training requires `model.cell_prop_predictor_cls`,
- staged training requires `model.predict_cell_prop: true`,
- reconstruction and joint stages require configured bulk and SCT inputs.

When staged training is enabled, the predictor branch is not optional in
practice. The staged workflow is built around explicit cell-proportion
pretraining.

### Reusing a stage checkpoint

Checkpoint keys name the **target stage**, not the source stage. To skip
predictor pretraining and initialize reconstruction from its predictor
checkpoint, use:

```yaml
training:
  staged_training:
    enabled: true
    run_stages: [reconstruction_training, joint_finetune]
    stage_init_checkpoints:
      reconstruction_training: /path/to/cell_prop_predictor_state_dict.pt
```

Keep the complete `stages` definitions in the configuration. If
`run_stages` is omitted, all stages run; an unused checkpoint entry is an
error. Checkpoint files are checked before training, and weights are checked
for compatibility when loaded.

### Protecting existing training outputs

Choose a new `training.naming_postfix` to keep separate runs. If a run would
replace existing stage or final-model outputs, the trainer lists the paths
and asks for confirmation. Approved outputs are moved to a uniquely named
`previous_outputs_<id>` directory under the run directory. A checkpoint
that overlaps an output scheduled for replacement is always protected.

Noninteractive runs fail instead of prompting. To authorize backup and
replacement for one invocation, pass `--overwrite-outputs` to
`vaedecon train` or `examples/easy_train_cli.py`, or pass
`overwrite_outputs=True` to `train_vaedecon()` or `VAEDeconTrainer()`.
This option does not force retraining when a completed final model is
already being reused; use a fresh run name for a new training run.
When `examples/easy_train_cli.py` predicts with a reused model, it separately
checks existing `test_results` and `used_config.yaml` before replacing them.
The same flag authorizes their backup for that invocation.

## Model section

The `model` section controls the network architecture, routing, prediction
behavior, residual-learning mode, and loss weights.

### Core architecture

The most common architecture fields are:

- `model.input_dim`
- `model.latent_dim`
- `model.n_cell_types`
- `model.encoders`
- `model.decoders`
- `model.encoder_hidden_dims`
- `model.encoder_normalization_layer`
- `model.decoder_hidden_dims`
- `model.encoder_dropout_rate`
- `model.decoder_dropout_rate`

`model.encoder_normalization_layer` controls LayerNorm independently for the
flattened encoder input and each hidden stage in `EncoderMLP` and
`EncoderResMLP`. Its length must be `len(encoder_hidden_dims) + 1`; use `0`
to disable normalization and `1` to enable it. When omitted, the mask defaults
to `[0] + [1] * len(encoder_hidden_dims)`, preserving the existing encoder
architecture while leaving raw-input normalization disabled. This setting does
not affect the DeSide predictor or either decoder.

The codebase currently supports multiple encoder backbones, including MLP,
ResMLP, Transformer, pathway-based, GNN, and hybrid variants.

### Encoder aliases and output routing

If you use more than one encoder branch, `model.encoder_aliases` gives each
active encoder a stable name. `model.encoder_output_routing` then decides
which branch provides:

- cell-proportion features,
- the latent posterior,
- decoder conditioning context.

If you only use the standard single-encoder setup, you can usually leave
these fields close to their defaults.

### Stage 1 cell-proportion prediction

Cell-proportion prediction is controlled by:

- `model.predict_cell_prop`
- `model.cell_prop_predictor_cls`
- `model.cell_prop_activation_function`
- `model.cancer_cell_type_name`

On the current `main` branch, staged training is designed around
`DeSideCellPropPredictor` for Stage 1 cell-proportion learning.

For the staged workflow, the common pattern is:

```yaml
model:
  predict_cell_prop: true
  cell_prop_predictor_cls: "DeSideCellPropPredictor"
  cell_prop_activation_function: "sigmoid"
  cancer_cell_type_name: "Cancer Cells"
```

If you set `predict_cell_prop: true`, the validation rules also check that
the cell-proportion settings are internally consistent. For example, the
DeSide predictor currently expects the `sigmoid` activation path.

### DeSide predictor architecture

These fields tune the dedicated Stage 1 predictor:

- `model.deside_pathway_network`
- `model.deside_hidden_dims`
- `model.deside_dropout_rate`
- `model.deside_pathway_hidden_dims`
- `model.deside_pathway_dropout_rate`
- `model.deside_normalization`
- `model.deside_normalization_layer`

You typically edit these only when you are actively tuning the predictor
architecture.

With `model.deside_input_gene_list: intersection_with_pathway_genes`,
stage one restricts its ordered input genes to pathway genes before
normalization. A later reconstruction stage reuses the stage-one gene list.

### Residual GEP learning

Residual learning is controlled by:

- `model.learn_gep_residual`
- `model.learn_gep_residual_mode`

When residual learning is enabled, the model predicts sample-specific
deviations around a reference mean GEP instead of always predicting the full
cell-type-specific GEP directly.

The current code supports two residual modes:

- `zscore`
- `mean_centered`

Some auxiliary losses are mode-specific. For example,
`z_score_kl_weight` and `z_score_reg_weight` must be `0` when
`learn_gep_residual_mode="mean_centered"`.

### Loss coefficients

`model.loss_coefficient` is the main place to tune training objectives.

Set `model.cell_prop_loss_type` to `deside_mae_rmse` to combine the mean
absolute error and root mean squared error over all values in a batch. Set
`cell_prop_loss_alpha_weight` to the absolute-error coefficient; the
root-mean-squared-error coefficient is `1 - alpha`. Set
`cell_prop_loss_weighting` to `none` to match DeSide's unweighted objective.
The existing `l1_rmse` option uses per-sample sums and remains unchanged.

Common fields include:

- `beta`: KL weight for the VAE latent objective,
- `gamma`: hierarchy-aware repulsion strength in latent space,
- `cell_prop`: supervised cell-proportion loss weight,
- `kld_p`: Dirichlet-style regularization for cell proportions,
- `cross_sample_gene_var_weight`: cross-sample gene-variance matching,
- `inter_sample_similarity_weight`: within-cell-type sample-structure
  preservation,
- `cell_type_sct_gep_weight`: matched sctGEP supervision,
- `cell_type_existence_weight`: cell-type existence supervision,
- `hierarchical_code_weight`: hierarchy-code supervision weight.

Two loss terms are especially relevant if you want better cell-type geometry
and better per-sample variation:

- `gamma` controls the hierarchy-aware repulsion term, which pushes unrelated
  cell types farther apart while allowing sibling subtypes to remain more
  similar.
- `inter_sample_similarity_weight` preserves within-cell-type sample
  structure, which helps prevent reconstructed GEPs from collapsing toward a
  single average pattern.

## Evaluation section

The `evaluation` section controls exported outputs and plotting during
validation and inference.

Common fields include:

- `evaluation.n_samples`
- `evaluation.visualize_n_sample`
- `evaluation.cell_prop_threshold`
- `evaluation.plot_cell_proportions`
- `evaluation.plot_single_cell_gep`
- `evaluation.plot_bulk_gep`
- `evaluation.plot_latent_space`
- `evaluation.figure_format`
- `evaluation.save_reconstructed_gep`
- `evaluation.save_cell_type_specific_gep_metrics`
- `evaluation.save_bulk_gep_input`
- `evaluation.save_recon_bulk_gep_conv`

Use this section to decide what artifacts you want after prediction. If you
are running large sweeps, limiting plots and saved outputs can reduce
runtime and disk usage.

## Recommended workflow for editing the config

If you are starting from the example config, use this order:

1. Update the dataset paths in `data`.
2. Confirm whether you want staged training in `training.staged_training`.
3. Set the Stage 1 predictor fields in `model`.
4. Choose the main loss weights in `model.loss_coefficient`.
5. Set the outputs you want in `evaluation`.

This order keeps the most important experiment decisions near the top of your
editing workflow.

## Where to look next

Use these files together:

- `vaedecon/configs/example_config.yaml` for a runnable starting point,
- `README.md` for the project overview,
- `docs/superpowers/specs/` for feature-specific design notes.

## Next steps

After you finish the config:

1. Run a short staged training job to confirm the data paths and stage order.
2. Review the saved checkpoints and staged summary outputs.
3. Tune the loss weights and exported evaluation artifacts for your study.
