# Shared GP implementation and execution status

Implementation adds a pure NumPy/scikit-learn GP search module, MapTR evaluator,
checkpoint exports, and a separate launcher. The old attack modes remain available.

- Default protocol: RSA and ETA, official 100 tokens, at most three sources,
  400 total model calls per sample/objective, including one clean call and 36
  initialization calls; checkpoints at 100/200/400 use cached predictions.
- State is written atomically and calls are charged before inference. A crash
  during a pending evaluation stops automatic resume for review rather than
  silently granting another query. Completed samples reuse cached results.
- The official config disables temporal inference; each query deep-copies image
  metadata and resets model state. Genuine compensation geometry is required;
  unsupported RSA domains are logged and block full-panel results.
- GP initial configurations span all nine allocations; one GP is refitted from
  all observed cardinalities. All coordinates can change between proposals.
- Five mock-objective unit tests pass locally in an isolated uv environment.
  No MapTR/GPU results have yet been verified by this initial implementation.

Server deployment uses the existing public SSH key (authorized by the user),
never the password in files. If GitHub is inaccessible without credentials,
transport a Git bundle over SSH; incremental bundles can carry later commits.
Do not transfer local credential stores. nuScenes blobs are streamed from the
read-only shared mount and only manifest-referenced camera images are extracted.

Launch in a prepared environment using `bash run_shared_gp_maptr.sh`; this is a
long-running offline research workload. Record GPU/environment/checkpoint hashes,
actual coverage, and per-query diagnostics before comparing historical numbers.
