# Training throughput design

This design improves staged-training throughput while retaining the existing
training objective, precision, data split, checkpoint behavior, and safety
checks. Measure each candidate before claiming a speedup.

## Baseline and scope

The December 2 server run used 1,000,000 samples, 6,025 genes, 16 cell types,
and a batch size of 256. Its reconstruction stage completed 432 epochs at
338 seconds of training and 21.9 seconds of validation per epoch on average.
The joint stage completed 200 epochs at 574.9 seconds of training and
50.1 seconds of validation per epoch on average. Joint-stage epoch times
varied substantially, and the log does not identify their cause.

The log reports a `torch.compile` graph break at the scalar extraction in
the cell-type similarity loss. Matched targets are large and can generate
considerable random I/O. Both are profiling hypotheses, not proven shares of
the elapsed time. The available development machine has no CUDA device or
the original processed target cache.

## Measurement

Provide a reproducible, bounded benchmark for synthetic similarity-loss
forward and backward execution, finite checks, and a representative complete
training step. Support CPU and CUDA, warmup, synchronized CUDA timing, peak
device memory, multiple repetitions, and machine-readable results. Record
shapes, dtype, device, PyTorch version, compile mode, and random seed.

Provide a separate read-only data-loader benchmark for an existing training
dataset or cache. Compare worker counts using the same fixed sample order,
and report data-fetch throughput and observed process memory. Do not modify
the dataset or reuse a training output directory. Document how to collect
GPU utilization and storage measurements alongside the benchmark on the
training server.

Compare baseline and candidate in separate fresh processes with the same
inputs, warmup, software, and device. Record compilation time separately
from steady-state timing. Benchmark both training and validation. Treat
macOS timings as local diagnostics, not as evidence of server speedup.

## Behavior-preserving candidates

Replace per-cell-type host scalar extraction and dynamic indexing in the
similarity loss with a tensor-only masked computation where practical.
Preserve the existing normalization, off-diagonal pair averaging, equal
weight per eligible cell type, zero behavior for fewer than two eligible
samples, and gradient flow. Avoid an unbounded intermediate allocation:
measure peak memory and retain a suitable fallback if necessary.

Reduce synchronization in finite-output checking without disabling checks.
Continue checking every currently checked output at every training and
validation step. Preserve error context and detailed NaN and infinity counts
when an invalid value occurs. Compare check-only timings and end-to-end step
timings before adopting the change.

Investigate target-loading overhead with the read-only benchmark. Compare the
existing dense cache with the indexed profile-bank design below, and retain
the existing format until the indexed implementation passes compatibility and
performance checks.

## Indexed matched targets

Store each selected reference sctGEP once as a float32 row in a profile bank.
Store a signed integer bank-row index for each bulk-sample and cell-type pair;
use a sentinel for a missing target. Gather only the current batch's profiles
and reconstruct the existing target tensor and presence mask. Keep the
sample, cell-type, and gene order unchanged. Namespace profile identities by
reference source so identical cell IDs from different files cannot collide.

Prepare each bank for the exact model gene list and its order. For existing
log2(CPM + 1) inputs, first select and reorder the model genes, filling
missing genes with zero as in the existing path. Convert the selected values
to linear expression, normalize each nonzero profile to 1,000,000 over the
selected genes, and apply log2(CPM + 1). Apply the configured constant
scaling afterwards, when enabled. Match existing errors for invalid or
zero-total selected-gene profiles. Do not normalize the full gene set and
then merely slice it: that produces a different scale.

Version and fingerprint the bank using the source identities, exact ordered
gene list, selected profile IDs, normalization version, scaling settings,
and mapping inputs. Reject or rebuild incompatible and incomplete indexed
caches; never silently reuse a bank for a different gene subset. Preserve
existing dense caches and their readers during migration, without destructive
conversion. Preserve existing duplicate-mapping and missing-profile behavior.

Keep target construction bounded in memory, and benchmark bank gathering,
data-loader workers, peak host memory, and full training-step throughput on
representative hardware. Smaller files do not guarantee faster training.

## Precision and convergence experiments

Keep full precision, the current batch size, loss weights, and early stopping
as defaults. Compare existing mixed precision and eligible float32 matrix
multiplication modes as explicit experiments on the target GPU. Check finite
losses and gradients, validation loss components, cell-proportion accuracy,
and sctGEP quality against the baseline before recommending a mode.

Fewer epochs or larger batches change optimization and require separate,
controlled experiments. Do not present either as behavior-preserving.

## Verification and acceptance

Compare the original and optimized similarity loss values and gradients for
random, sparse, singleton, empty, and low-proportion masks, both residual and
full-sctGEP paths, and supported dtypes and devices. Use explicit numerical
tolerances and test finite gradients. Verify the graph break is removed for
the affected operation when CUDA compilation is available.

Test finite checks with valid and invalid scalar and multidimensional outputs,
including NaN, positive infinity, and negative infinity. Preserve the same
reported tensor names, counts, sample IDs, and batch context.

Compare indexed and dense targets and masks for repeated profiles, multiple
reference sources, missing profiles, shuffled sample orders, and multiple
workers. Verify target losses, per-sample variance targets, and gradients.
Test reordered and subset gene lists with unequal omitted expression; after
inverting log and configured scaling, each valid profile must sum to
1,000,000 across the selected genes within numerical tolerance. Test
zero-total and invalid inputs, cache fingerprint changes, and existing dense
cache compatibility.

Run targeted loss, trainer, data, and staged-training tests, followed by the
relevant broader suite. On the server, compare steady-state batch throughput, GPU
memory, loader throughput, and validation metrics with fixed inputs and
settings. Report actual measured differences and any unavailable tests. Do
not claim server gains from CPU timings alone.
