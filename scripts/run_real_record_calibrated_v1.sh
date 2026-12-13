#!/usr/bin/env bash
# Approximate-calibration rerun; preserves the original result directories.
set -euo pipefail
cd "$(dirname "$0")/.."

SOURCE_ROOT="${SOURCE_ROOT:-data/2026-0330-record}"
RECORD_ROOT="${RECORD_ROOT:-data/2026-0330-record-calibrated-v1}"
RESULT_ROOT="${RESULT_ROOT:-result/calibrated_v1}"
LOG="${LOG:-logs/real_record_calibrated_v1.log}"

mkdir -p "$RESULT_ROOT/maps" "$RESULT_ROOT/with_cameras" logs
exec > >(tee -a "$LOG") 2>&1

echo "===== CALIBRATED V1 START $(date) ====="

/home/hhb/miniconda3/envs/maptr/bin/python -u \
  tools/prepare_2026_record_calibrated.py \
  --source-root "$SOURCE_ROOT" \
  --output-root "$RECORD_ROOT" \
  --horizontal-fov 90

/home/hhb/miniconda3/envs/maptr/bin/python -u \
  tools/run_maptr_inference_2026_record.py \
  --record-root "$RECORD_ROOT" \
  --out-dir "$RESULT_ROOT/maps/maptr"

/home/hhb/miniconda3/envs/mgmap/bin/python -u \
  tools/run_mgmap_inference_2026_record.py \
  --record-root "$RECORD_ROOT" \
  --out-dir "$RESULT_ROOT/maps/mgmap"

/home/hhb/miniconda3/envs/maptr/bin/python -u \
  tools/run_damap_inference_2026_record.py \
  --record-root "$RECORD_ROOT" \
  --out-dir "$RESULT_ROOT/maps/damap"

/home/hhb/miniconda3/envs/maptr/bin/python -u \
  tools/build_2026_record_camera_map_comparisons.py \
  --record-root "$RECORD_ROOT" \
  --maps-root "$RESULT_ROOT/maps" \
  --output-root "$RESULT_ROOT/with_cameras"

python3 - "$RECORD_ROOT" "$RESULT_ROOT" <<'PY'
import pickle
import sys
from pathlib import Path

record_root, result_root = map(Path, sys.argv[1:])
with (record_root / "maptr_record_infos.pkl").open("rb") as f:
    expected = len(pickle.load(f)["infos"])
for model in ("maptr", "mgmap", "damap"):
    maps = len(list((result_root / "maps" / model).glob("*.png")))
    comparisons = len(list((result_root / "with_cameras" / model).glob("*.jpg")))
    print(f"[verify] {model}: maps={maps}, with_cameras={comparisons}, expected={expected}")
    if maps != expected or comparisons != expected:
        raise SystemExit(f"{model} output count mismatch")
print("CALIBRATED_V1_DONE")
PY

echo "===== CALIBRATED V1 DONE $(date) ====="
