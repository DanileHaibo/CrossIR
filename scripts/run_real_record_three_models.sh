#!/usr/bin/env bash
# Generate MapTR, MGMap, and DAMap maps for all synchronized 2026-03-30 frames.
set -euo pipefail
cd "$(dirname "$0")/.."

RECORD_ROOT="${RECORD_ROOT:-data/2026-0330-record}"
RESULT_ROOT="${RESULT_ROOT:-result}"
LOG="${LOG:-logs/real_record_three_models.log}"

mkdir -p "$RESULT_ROOT/maptr" "$RESULT_ROOT/mgmap" "$RESULT_ROOT/damap" logs
exec > >(tee -a "$LOG") 2>&1

echo "===== REAL RECORD THREE MODELS START $(date) ====="

# MapTR was already evaluated for all synchronized frames; preserve those maps.
cp -an "$RECORD_ROOT/maptr_maps/." "$RESULT_ROOT/maptr/"
python3 - "$RECORD_ROOT" "$RESULT_ROOT/maptr" <<'PY'
import json
import pickle
import sys
from pathlib import Path

record_root, output = map(Path, sys.argv[1:])
with (record_root / "maptr_record_infos.pkl").open("rb") as f:
    total = len(pickle.load(f)["infos"])
generated = len(list(output.glob("*.png")))
(output / "summary.json").write_text(json.dumps({
    "model": "MapTR",
    "input_samples": total,
    "requested_samples": total,
    "generated": generated,
    "skipped_existing": generated,
    "metadata_source": "nuScenes template",
    "camera_source": str(record_root.resolve()),
}, indent=2) + "\n")
print(f"[MapTR] {generated}/{total} maps available")
PY

/home/hhb/miniconda3/envs/mgmap/bin/python -u \
  tools/run_mgmap_inference_2026_record.py \
  --record-root "$RECORD_ROOT" \
  --out-dir "$RESULT_ROOT/mgmap"

/home/hhb/miniconda3/envs/maptr/bin/python -u \
  tools/run_damap_inference_2026_record.py \
  --record-root "$RECORD_ROOT" \
  --out-dir "$RESULT_ROOT/damap"

python3 - "$RECORD_ROOT" "$RESULT_ROOT" <<'PY'
import pickle
import sys
from pathlib import Path

record_root, result_root = map(Path, sys.argv[1:])
with (record_root / "maptr_record_infos.pkl").open("rb") as f:
    expected = len(pickle.load(f)["infos"])
for model in ("maptr", "mgmap", "damap"):
    count = len(list((result_root / model).glob("*.png")))
    print(f"[verify] {model}: {count}/{expected}")
    if count != expected:
        raise SystemExit(f"{model} output count mismatch: {count} != {expected}")
print("REAL_RECORD_THREE_MODELS_DONE")
PY

echo "===== REAL RECORD THREE MODELS DONE $(date) ====="
