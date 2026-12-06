# Stage-one cache recovery

Reusing a stage-one predictor for reconstruction must not require retaining
the stage-one bulk feature cache. A compatible cache remains a performance
optimization, not the only way to resume.

## Recovery

When the saved stage-one predictor is selected, retain the existing validation
of the predictor configuration, input contract, and bulk fingerprint. Reject
changed inputs or settings before rebuilding. If the matching bulk cache is
complete, reuse it as before. If it is missing or incomplete, rebuild the
bulk features from the configured source files using the same preprocessing
contract. A rebuilt cache may require substantial time and disk space.

Preserve any incomplete cache without modifying it. Build the replacement in
a separate location and use it only after confirming that its ordered genes,
cell types, valid sample identities, and exclusions match the stage-one
artifacts. Restore the exact saved training and validation assignments from
`split_manifest.csv`. Reject invalid, missing, or mismatched artifacts before
starting reconstruction. Never retrain or modify the stage-one predictor.

The existing fingerprint includes source paths, sizes, modification times, and
preprocessing parameters, not full file contents. A match is not proof of
byte-identical source data; the workflow must not claim otherwise.

## Verification

Test that a missing or incomplete cache rebuilds and that reconstruction uses
the same saved predictor, genes, exclusions, labels, and split. Compare rebuilt
features with the original cache on a synthetic fixture. Test missing files,
changed input fingerprints, changed genes or sample identities, incomplete
stage artifacts, and failure preservation. Confirm that a valid cache is
reused without rebuilding and that source data and prior outputs are unchanged.
