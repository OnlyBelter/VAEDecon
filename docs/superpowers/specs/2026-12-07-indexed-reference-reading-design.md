# Indexed reference reading design

Reduce the time needed to build an indexed matched-sctGEP bank while
preserving its target values, sample mappings, and existing cache format.
The current implementation opens the same backed reference file once per
4,096 selected profiles and repeatedly discovers observation and gene names.
The reported log does not establish how much time is spent reopening the file
versus reading, normalization, or writing.

## Reading

Open each reference source once per bank build and close it on success or
failure. Resolve the selected cell IDs and the model's ordered gene list once
per source. Read selected profiles in bounded, source-friendly row blocks.
Prefer contiguous row access where appropriate for the file layout; avoid
materializing the entire reference matrix. Limit temporary data by a byte
budget, including dense conversion for sparse inputs.

Preserve cell-ID association even if the read order differs from mapping
order. Keep reference sources separate when cell IDs overlap. Preserve the
existing behavior for duplicate mappings, missing profiles, missing genes,
and zero-total or invalid profiles. Support both dense and sparse backed
AnnData matrices and the existing HDF5 compatibility fallback.

## Normalization and cache safety

For each profile, select and reorder genes first, convert from log expression
to linear values, renormalize over the selected genes, and apply the existing
log transform and optional scaling. The optimized path must match the existing
float32 bank and masks within the established numerical tolerance.

Retain the current indexed cache files, validation, fingerprint, and reuse
rules. Do not rewrite a completed cache or modify an active training process.
Incomplete builds must not be accepted as completed caches.

## Progress and measurement

Report overall completed and total selected profiles per source, elapsed
time, and throughput at a bounded interval. Avoid a new progress bar and
duplicate scaling message for every small chunk. Retain useful final progress
messages for redirected logs.

Compare old and new reference-bank construction on identical synthetic dense
and sparse fixtures, including reordered and missing genes, repeated and
missing cell IDs, and more than one source. Verify target arrays, masks,
normalization, and file closure after errors. Test that each source is opened
once and that completed caches are reused without opening the reference.

Measure wall time and peak memory on a bounded fixture locally. The original
large reference is unavailable locally, so compare both versions on the
server using separate fresh cache directories and the same inputs. Report
actual timings without claiming an unmeasured speedup.
