# CrossIR on MapTR

MapTR is the primary victim model in the paper and the only one with the full
two-boundary Bayesian optimization pipeline wired end to end.

## Model

| Item | Value |
|---|---|
| Config | `projects/configs/maptr/maptr_tiny_r50_24e_bevpool_asymmetric.py` |
| Checkpoint | `ckpts/maptr_tiny_r50_24e_bevpool.pth` |
| Backbone | ResNet-50, BEV pooling, 24 epochs |
| Perception range | [−15, 15] × [−30, 30] m |
| BEV resolution | 200 × 100, N = 50 map queries, queue length 1 |
| Clean mAP | 47.10 |

The official checkpoint has SHA256
`77c14027f91dda5cd86a1a6eb3504806cfa9539576ba8dd700989c2956f740d2`;
`scripts/run_shared_gp_rsa_connectivity.sh` verifies it before running.

## Environment

Uses the main `maptr` conda environment described in the top-level README.
DAMap shares this environment; MGMap does not.

## Run

All scripts `cd` to the repository root themselves.

```bash
# 1) Blind baseline (single-position, 400 candidates) — Stage 1 anchor
DEVICE_ID=0 ./scripts/run_rsa_blind_official_ds.sh

# 2) CrossIR RSA (L1 fixed on the Blind optimum, L2 on the touched edge)
DEVICE_ID=0 ./scripts/run_dual_rsa_l2_touch_full.sh

# 3) CrossIR ETA (L2 over the complete reference edge)
DEVICE_ID=0 ./scripts/run_dual_eta_ref_l2.sh
```

Two-boundary Bayesian optimization (`K_max ≤ 3`, 400 queries per frame):

```bash
# RSA with the ego-connectivity loss used in the paper
DEVICE_ID=0 ./scripts/run_shared_gp_rsa_connectivity.sh

# Legacy Chamfer-based shared GP, both objectives
DEVICE_ID=0 ./scripts/run_shared_gp_maptr.sh
```

Boundary-role ablation on the full 100 frames:

```bash
# attacks: bc / ab / bb / multi-point
bash scripts/run_boundary_role_f100_maptr.sh
# planning (UGR / UPTR)
bash scripts/plan_boundary_role_f100.sh
```

## Results

| Setting | UGR ↑ | Div. ↓ | Ped. ↓ | Bound. ↓ | mAP ↓ |
|:---:|:---:|:---:|:---:|:---:|:---:|
| Clean | 27 | 54.18 | 38.17 | 48.95 | 47.10 |
| Blind | 44 | 44.12 | 36.06 | 40.16 | 40.11 |
| **CrossIR (RSA)** | **56** | 49.22 | 35.98 | 42.52 | 42.57 |

| Setting | UPTR ↑ | Div. ↓ | Ped. ↓ | Bound. ↓ | mAP ↓ |
|:---:|:---:|:---:|:---:|:---:|:---:|
| Clean | 10 | 54.18 | 38.17 | 48.95 | 47.10 |
| Blind | 27 | 52.39 | 34.54 | 46.35 | 44.43 |
| **CrossIR (ETA)** | **34** | 50.30 | 32.36 | 43.44 | 42.03 |

Source directories are git-ignored; the audited summaries are kept in
`docs/results/`.
