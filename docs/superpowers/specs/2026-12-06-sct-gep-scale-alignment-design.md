# SCT GEP scale alignment

## Goal

Correct the scale mismatch between reconstructed SCT gene expression profiles
and matched SCT references in training and evaluation. Preserve the existing
decoder architecture, latent sampling, loss weights, and residual-loss
formulation.

## Expression contract

For a matched SCT profile stored as `log2(expression + 1)`, first select the
ordered model genes. Convert the selected values to linear expression,
normalize each profile over those genes to sum to one million, and apply
`log2(expression + 1)`. For training, divide this result by the configured
scaling factor only when constant scaling is enabled. Do not apply gene-length
correction.

Evaluation uses the same selected-gene normalized truth without constant
scaling, matching the saved reconstructed log-expression profiles. Keep sample
IDs, SCT IDs, cell-type order, gene order, and existing presence and
cell-proportion masks intact.

Handle invalid or zero-total selected-gene SCT profiles explicitly: fail with an
actionable error that identifies the source and affected profile, rather than
silently inventing a normalized profile. Existing metric handling of non-finite
values remains unchanged.

## Training

Normalize each unique matched SCT reference profile after aligning to the final
model gene list and before writing training targets. Apply the contract to
staged and non-staged target builds, including small and large, compressed and
uncompressed paths. Keep large-data processing chunked and disk-backed.

Continue supervising the existing mean-centered decoder residual before its
final CPM normalization. The true residual is the normalized matched target
minus the existing model-gene-normalized mean reference, in the configured
scaled log space. Preserve the existing matched loss, similarity loss, and
per-sample residual-variance loss formulations and masks. Their target values
and derived variance artifacts must reflect the corrected target scale.
Normalizing the target does not guarantee that the pre-normalization decoder
residual loss is identical to a loss on the final normalized output.

## Evaluation and compatibility

Apply the same normalization to ground-truth SCT profiles before saving,
plotting, or calculating SCT metrics, including inter-sample comparisons.
Existing trained models remain loadable, and their weights and inference
preprocessing are unchanged.

Version the SCT target preprocessing identity and associated derived variance
artifacts so legacy targets and statistics cannot be silently reused for new
training. Do not alter an existing query cache in place with normalized values:
the cache must preserve raw source data and correctly account for the requested
gene list. Reject incompatible or unverifiable target caches with an actionable
message, or use a distinct versioned cache location; do not delete user data.

Existing evaluation CSVs and figures may contain old-scale truth or stale
predictions. Do not silently reuse them as corrected results or overwrite them.
Require a fresh result location when existing artifacts lack matching scale and
input provenance. A new evaluation can compare an existing checkpoint on the
corrected scale without retraining. A new training run is required to train
with corrected targets; do not silently resume an old reconstruction or joint
training stage under the new target contract.

## Verification

Use synthetic profiles with extra genes to verify that selecting model genes,
converting to linear space, normalizing to one million, and transforming back
produces the expected truth values. Check missing genes, zero and invalid
profiles, repeated SCT IDs, and non-default scaling factors.

Test target alignment, cell-type masks, training loss inputs, and consistency
between small and large target builders. Verify that derived residual variance
statistics use corrected targets, cache identities separate old and new
contracts, and existing input files remain unchanged.

Test evaluation truth, reconstructed profiles, plots, per-sample metrics, and
inter-sample metrics on a common scale. Verify that legacy or mismatched output
artifacts are preserved and not silently reused, while a fresh evaluation of an
existing checkpoint remains possible. Run relevant regression tests and the
full suite when practical.
