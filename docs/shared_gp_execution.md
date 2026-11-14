# Shared GP implementation and execution status

**Final status (2026-11-14): COMPLETE.** Both official 100-frame panels reached
400 calls each (80,000 formal calls total), all 600 offline planning cases and six
full-panel checkpoint summaries completed, and the full audit passed. Results and
historical comparisons are in [shared_gp_results_20261114.md](shared_gp_results_20261114.md).
The dated entries below preserve preparation failures, handovers and source history;
they are not the current completion state.

## RSA connectivity implementation and authorized campaign (2026-11-14)

### Authorized campaign

**Live state: COMPLETE / FULL-PANEL AUDIT PASSED.** New RSA completed 100 frames,
40,000 calls and all 300 offline planning cases. Q100/Q200/Q400 mAP:
43.77/43.59/42.57; UGR: 51%/55%/56%. Same-budget old BO Q400 UGR was 41%.
Details and comparison limits: [new RSA full report](shared_gp_rsa_connectivity_results_20261114.md).
Runtime commit `2c52ad3`
was deployed with SHA256 verification and a backup of the prior runtime source.
The real first-frame clean and attack losses were `0.6411768607713924` and
`0.6470396066656137`; both recomputed identically from saved real predictions.
Calls 1 and 2 were charged, pending state was cleared, and the same search
continued from call 3. All frames have all three snapshots; full-panel metrics
and original per-goal rate reconstruction passed the audit.
Supervisor PID at launch: `72319`; integration/run evidence is mirrored under
`outputs/shared_gp_k3_q400_20261114/loss_validation/campaign/`.

The user authorized deployment and a new RSA-only 100-frame / 400-call campaign.
The first two charged calls on the first frame are a real-model integration gate;
after checking the cached clean map, loss recomputation and persisted budget state,
the same trajectory continues from call 3. Q100/Q200/Q400 are retained. Offline
planning uses the unchanged Hybrid A* evaluator, existing clean/GT trajectories,
eight reserved CPU slots, and full cache/input audits. ETA is not rerun.
Campaign logs: `logs/rsa_connectivity_campaign`; output tag:
`shared_gp_k3_q400_rsa_connectivity_v1`. Status and results will be appended below.

Implementation checkpoint before campaign authorization: **IMPLEMENTED / CACHE CHECKS PASSED / FORMAL RUN NOT STARTED**.
The new RSA entry uses `ego_connectivity_v1` and a separate output tag; ETA and
the historical Chamfer launcher are unchanged. All 21 tests passed locally and
on the server, including fixture-only evaluator dispatch/query accounting.
The 100 clean + 300 attack-map replay matches the frozen diagnostic to floating
precision. Server CPU timing averaged 45.68 ms per map, estimating 30.5 minutes
added over 40,000 calls; this is not end-to-end search timing. No real model
inference or Hybrid A* run was started, and the server's production checkout was
not modified. Details, limitations and commands: [readiness report](rsa_connectivity_readiness.md).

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

## Server preparation observed on 2026-11-14

- SSH public-key login verified on the user-specified AutoDL server. No password
  or private key is stored in this repository.
- GPU: RTX 4080 SUPER, 32 GB; Ubuntu 20.04; existing Python 3.8 / Torch 1.11 / CUDA 11.3.
- Writable root disk: 30 GB. Shared nuScenes mount contains ten compressed blob
  archives, not an extracted image tree. The official infos reference exactly 600
  camera images for 100 frames. Full dataset extraction is not attempted.
- GitHub cloning on the server requested authentication. Local GitHub push works;
  deployment uses a minimal 6.8 MB runtime package over SSH rather than copying
  credentials. Large-file SSH transfer has been slow and is not yet verified complete.
- The initial Torch 1.9 download stalled; it was stopped in favor of building
  MMCV 1.4 against the existing Torch 1.11 in an isolated environment. Environment
  compilation failed: Torch 1.11 removed THC/THC.h used by MMCV 1.4. The setup
  script now reinstates the repository's Torch 1.9.1 / MMCV 1.4 wheel pair.
  The corrected environment is not yet verified; this is not a working MapTR setup.
- Official Google Drive checkpoint download failed via gdown; the official content
  domain also timed out. No usable model weights or measured MapTR results exist yet.
- Geometry-only audit finds four RSA samples outside the current domain rule;
  see `shared_gp_geometry_audit.md`. Rules remain unchanged at the user's request.
- Formal RSA/ETA experiments have not started. Background preparation logs are
  on the server under `/root/MultiAngleBlind/logs/`.

## Full-panel compatibility run (user requested after geometry audit)

The requested 100-token RSA/ETA runs explicitly set
`attack.shared_gp.rsa_domain_fallback=legacy`. For the four audited RSA samples,
the second candidate curve is the desired straight target, matching the old
TwinIR `on_straight` fallback. All other RSA samples use the selected genuine
partner edge; ETA uses the complete reference edge. This preserves the official
panel without removing/replacing frames. It changes the earlier strict-domain
pilot policy and is an explicitly labeled historical-compatibility run.

The library default remains strict. `domain_preflight.json`, query records, and
resume state record `two_real_boundaries` versus `legacy_on_straight`. Report
full-panel results and the 96 genuine-partner RSA subset separately. Do not claim
that all 100 RSA cases use two independently annotated physical boundaries.

## Verified user-supplied checkpoint and unattended sequencing

The user supplied the official checkpoint locally on 2026-11-14. Expected SHA256:
`77c14027f91dda5cd86a1a6eb3504806cfa9539576ba8dd700989c2956f740d2`.
The launcher verifies it; run manifests record checkpoint, infos and map annotation
hashes. CPU BLAS thread counts are bounded to avoid oversubscription during GP fits.

`tools/watch_and_run_shared_gp.py` uses a process lock and waits for source identity,
full-sized and hash-verified weights, the completed environment freeze, the final
600-image data inventory, and a successful import probe before starting RSA/ETA.
Preparation has a finite timeout. It writes a compact status JSON and a measured
results JSON. It does not claim completion from process launch alone or silently
restart failed experiment runs.

The environment resolver exposed two additional SDK constraints: nuScenes-devkit
1.1.10 requires Shapely <=1.8.5 and matplotlib <=3.5.2. The setup now pins those
compatible versions, along with legacy build tools and NumPy 1.23.5. These are
explicit environment compatibility choices, not changes to the attack objective.

The compiled environment now imports MMCV CUDA ops. The first full entry-point
probe exposed the legacy `numba.errors` path; the warning class is imported from
`numba.core.errors` for the pinned Numba 0.57.1. This changes no augmentation or
attack computation. All 600 selected camera images have been extracted; metadata
extraction and the actual model entry-point probe must still complete.

The full entry-point import probe succeeds after the Numba import correction.
Nested q100/q200/q400 planner outputs use an explicit original goal-directory
argument; the previous default is retained for old invocations. GT/clean planning
caches come from RSA q100 and are reused for later checkpoints/objectives with
the same clean inputs. Planning equations, thresholds and metrics are unchanged.

The first model startup loaded the checkpoint strictly and passed all geometry
checks, then stopped before any inference: MMCV's config formatter cannot format
a nested `Config` object for provenance hashing. The shared-GP entry now embeds
the attack settings as `ConfigDict`; other modes retain their previous behavior.
The failed startup log is preserved separately. It consumed zero model queries.

The next startup attempted one clean forward, which failed inside GPU matrix
inversion with the bundled cuSPARSE on Ada. Loading the installed CUDA 11.3
`libcusparse.so.11` explicitly makes the same GPU inverse pass. The launcher now
sets `LD_PRELOAD`, recorded together with Torch/CUDA versions in each manifest.
No model calculation or weights are changed. The failed clean-call state and log
are archived; the new measured run starts separately and retains its 400-call
budget. The failed diagnostic forward is additional setup cost, not hidden as a
successful run query.

## Live execution checkpoint (2026-11-14, not final results)

- Deployed algorithm/runtime source: `2e465a6f2c51113d9f55a1bc4baabc4f4cc28fa3`.
- All 600 images and required nuScenes metadata/maps are prepared for the
  original 100-token panel; no samples were substituted. Around 20 GB remains.
- Strict checkpoint loading and real GPU forwards succeed. The first RSA frame
  completed all 400 calls and saved q100/q200/q400. This is a pipeline check,
  not evidence of full-panel mAP or planning performance.
- Independent RSA and ETA workloads are scheduled concurrently to use available
  GPU/CPU capacity. The original launcher shell is paused while its RSA child
  continues; `logs/run_eta_parallel.py` runs ETA once with identical arguments,
  then resumes the shell. Its later ETA invocation reuses completed states and
  cached predictions, consuming no additional model queries. Search code and
  per-token seeds/budgets are unchanged.
- Progress: `logs/shared_gp_status.json`, `logs/eta_parallel_status.json`;
  outputs: the two `dataset/maptr-bevpool/train_invisible_dual_*_asymmetric_shared_gp_k3_q400`
  trees. Logs and `logs/environment_freeze.txt` remain on the server. The extra
  CUDA library fingerprint is saved as `logs/cusparse_sha256.txt`.
- Complete results are pending. Never present partial coverage as the 100-frame
  experiment, and do not delete state files to obtain a fresh query budget.

`tools/audit_shared_gp.py` independently reconstructs checkpoint choices from
query logs and checks query order, duplicate configurations, cardinalities and
finite losses. `--require-complete` also checks saved 400-call state, rebuilds
sample-level planning rates from saved per-goal trajectories with the unchanged
0.5 m rule, and reports the genuine-boundary subset separately. It performs no
model inference. The partial-panel audit has passed on available real outputs;
the full-state/planning audit remains pending until those outputs exist. This
postprocessing tool is deployed separately from the frozen running search source.

## Overlapping CPU planning with the continuing GPU searches

The real one-frame planning probe finished without caught exceptions or timeouts,
but took 328.29 s for GT/clean/attack together. Serial processing would dominate
the full experiment. `tools/plan_shared_gp_parallel.py` therefore prepares only
completed, cached predictions and runs the unchanged planner once per token and
checkpoint, up to eight cases concurrently. GT/clean trajectories are computed
once per token from RSA and reused, matching the original launcher policy.

The server exposes 144 CPU affinity IDs but a 16-CPU cgroup quota. The manager
reserves disjoint CPU sets for GPU-search/AP processes and eight single-core
planner slots, avoiding AP worker pools stealing the wall-time timeout budget.
The 180 s per-goal timeout, geometry, costs and 0.5 m unsafe-distance rule are
unchanged. Every case retains its input signature, command, stdout and trajectories.
Caught planner exceptions invalidate a case rather than becoming a claimed attack.

Only the ETA controller parent is held while its model child continues. That
keeps the original serial launcher held until all 600 planning cases are ready.
The manager verifies each one-frame map against the eventual full-panel exports,
then publishes complete, hash-validated trajectory caches. Resuming the controller
lets the original launcher aggregate those caches without planning again. No model
forward is added, and the running search source stays at `2e465a6`.

Cache reuse requires matching map, GT, goal, planner-source/config and trajectory
hashes. A real one-frame cache replay reproduced every original summary value
exactly. Partial outputs and smoke metrics remain under `logs/`, outside canonical
full-panel results. Progress and held process IDs are stored in
`logs/shared_gp_planning/status.json`; failures retain cases and release parents.
If a manager is killed outside its cleanup handler, inspect that status and resume
its held controller with SIGCONT before restarting anything; never reset queries.

The manager's error cleanup releases only the ETA controller; the serial launcher
must remain gated until ETA completes. For the already-loaded first manager,
`tools/guard_shared_gp_parents.py` enforces that gate on failure without changing
its loaded code or replaying any work. The running manager's source is separately
recorded as `2541770`; subsequent source commits do not alter that process.

## Equivalent sampler performance repair and exact-counter resume

RSA token `9454ea23d85241468b8757a0bd89964d` has a 4.4368 m compensation curve.
Three sources at pairwise distance >=3 m require at least 6 m of arc length.
The initial sampler nevertheless spent 1000 attempts per pool draw on that
impossible allocation. Evaluation itself remained about 0.5 s; sampling dominated.

The repair skips only allocations ruled out by that necessary arc-length bound,
or a bounding-box diagonal below the required pair distance (2.7371 m here),
with a conservative numeric margin, and advances exactly the same uniform RNG
draws as all 1000 failed attempts. Tests compare complete RNG state (including a
cached Gaussian variate), initialization, and subsequent GP acquisition proposals.
All seven tests pass locally; they are required again in the server environment
before resuming. Feasible allocations, proposals, losses, spacing, K/Q and seeds
are unchanged. Existing GT exports are preserved during cached-frame replay.

The old RSA process was stopped between evaluations at query **113**, with no
pending evaluation. Its state and trace were copied under `logs/rsa_sampler_pause/`.
`tools/resume_shared_gp_rsa.py` resumes those exact counters. The stopped process
must never be continued; it is retired only after the replacement finishes and
the full planning caches are ready. No already-completed frame/query is repeated.

`search_manifest.json` retains the initial/base source `2e465a6`. The separate
`logs/rsa_sampler_execution_segment.json` records the performance-overlay Git SHA,
actual changed-file hashes, paused counter and continuation command/status. This
is an explicit base-plus-overlay provenance record, not a claim that later RSA
queries ran unmodified source. ETA remains on its already-loaded initial source.
The frozen planning manager stays at `2541770` and keeps its existing case inputs.

After cache publication, the resume controller retires the old waiting serial
wrapper and acquires its lock. It retains the wrapper's handover status/log, then
runs only the original six cached planner aggregations and the full audit. Its
completion state requires all six 100-frame results; an intentional wrapper
handover is distinct from a failed scientific model query. Progress is in
`logs/shared_gp_rsa_resume_status.json`.

The real paused-state comparison also passed: identical next proposal and full
RNG state at query 113, with proposal generation reduced from **13.67 s to
0.049 s** in that diagnostic. This is a CPU sampling check, not extra model
queries or a new performance comparison with the historical attack baseline.
`tools/verify_sampler_equivalence.py` and the exported original sampler make this
check reproducible; the resumed first proposal is checked against its hash.
