#!/usr/bin/env python3
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path("/home/hhb/code/MultiAngleBlind")
OUT_DIR = ROOT / "dataset" / "multipoint_3models_results_v2"

MODELS = {
    "MapTR": ROOT / "dataset" / "maptr-bevpool",
    "DAMap": ROOT / "dataset" / "damap",
    "MGMap": ROOT / "dataset" / "mgmap",
}

# The original MapTR/MGMap result directories are no longer present in the
# working tree, but their evaluated mAP values are preserved in
# experiment_results_summary.md and paper_results_tables.md.
DOCUMENTED_FALLBACKS = {
    "MapTR": [44.43, 43.55, 42.22, 41.36, 40.30],
    "MGMap": [58.28, 55.93, 53.17, 51.72, 50.92],
}


def read_json(path: Path):
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def collect():
    data = {}
    for model_name, base in MODELS.items():
        rows = []
        for k in [1, 2, 3, 4, 5]:
            exp = base / f"train_invisible_dual_eta_asymmetric_req_multipoint_v2_k{k}"
            m = read_json(exp / "results" / "map" / "attack" / "mAPs.json")
            if m is None:
                fallback = DOCUMENTED_FALLBACKS.get(model_name)
                if fallback is not None:
                    rows.append({
                        "k": k,
                        "map_attack_pct": fallback[k - 1],
                        "runtime_minutes": None,
                    })
                continue
            r = read_json(exp / "results" / "runtime_attack_only.json")
            rows.append({
                "k": k,
                "map_attack_pct": float(m["NuscMap_chamfer/mAP"]) * 100.0,
                "runtime_minutes": None if r is None else float(r["duration_minutes"]),
            })
        data[model_name] = rows
    return data


def plot(data):
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    styles = {
        "MapTR": ("#1f77b4", "o"),
        "DAMap": ("#ff7f0e", "s"),
        "MGMap": ("#2ca02c", "^"),
    }
    for model_name, rows in data.items():
        if not rows:
            continue
        xs = [r["k"] for r in rows]
        ys = [r["map_attack_pct"] for r in rows]
        c, m = styles[model_name]
        ax.plot(xs, ys, color=c, marker=m, linewidth=2.2, label=model_name)
    ax.set_xlabel("Number of attack points (k)")
    ax.set_ylabel("Attack mAP (%)")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend()
    plt.title("Multi-Point ETA Attack on Three Models (V2)")
    plt.tight_layout()
    fig.savefig(OUT_DIR / "multipoint_3models_v2_map.png", dpi=220)
    fig.savefig(OUT_DIR / "multipoint_3models_v2_map.pdf")
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = collect()
    plot(data)
    with (OUT_DIR / "multipoint_3models_v2_summary.json").open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(OUT_DIR / "multipoint_3models_v2_map.png")
    print(OUT_DIR / "multipoint_3models_v2_summary.json")


if __name__ == "__main__":
    main()
