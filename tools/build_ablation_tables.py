#!/usr/bin/env python3
"""Summarize MapTR ETA/RSA ablations as CSV and LaTeX."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "dataset" / "maptr-bevpool"
OUT_DIR = ROOT / "logs"

EXPERIMENTS = [
    ("ETA", "Blind (L1)", "train_blind_eta_asymmetric", None, "blind"),
    ("ETA", "Full reference, N=50", "train_invisible_dual_eta_asymmetric_ref_full_gate_n50", 50, "strict"),
    ("ETA", "Full reference, N=100", "train_invisible_dual_eta_asymmetric_ref_full_gate_n100", 100, "strict"),
    ("ETA", "Full reference, N=200", "train_invisible_dual_eta_asymmetric_ref_full_gate_n200", 200, "strict"),
    ("ETA", "Full reference, N=400", "train_invisible_dual_eta_asymmetric_ref_full_gate", 400, "strict"),
    ("ETA", "Curved reference only", "train_invisible_dual_eta_asymmetric_ref_curve_gate", 400, "curve"),
    ("ETA", "Independent dual optimization", "train_invisible_dual_eta_asymmetric_ref_full_independent_dual", 400, "independent"),
    ("ETA", "Free L1, no Blind gate", "train_invisible_dual_eta_asymmetric_ref_full_free_l1", 400, "free_l1"),
    ("RSA", "Blind (L1)", "train_blind_rsa_asymmetric_official_ds", None, "blind"),
    ("RSA", "Touched edge, N=100, expand=2", "train_invisible_dual_rsa_asymmetric_rsa_l2_touch_n100_expand2", 100, "expand2"),
    ("RSA", "Touched edge, N=400, expand=0", "train_invisible_dual_rsa_asymmetric_rsa_l2_touch_no_expand", 400, "no_expand"),
    ("RSA", "Touched edge, N=400, expand=2", "train_invisible_dual_rsa_asymmetric_rsa_l2_touch_full", 400, "main"),
]


def load_json(path: Path):
    if not path.exists():
        return None
    with path.open() as f:
        return json.load(f)


def dual_accept_rate(exp: Path):
    rows = load_json(exp / "results/map/attack/per_sample_rsa.json")
    if not isinstance(rows, list) or not rows:
        return None
    dual = 0
    valid = 0
    for row in rows:
        lights = row.get("attack_lights_xyz")
        if not isinstance(lights, list):
            continue
        valid += 1
        if len(lights) >= 2 and isinstance(lights[0], list):
            dual += 1
    return (100.0 * dual / valid) if valid else None


def gather():
    output = []
    for loss, setting, folder, candidates, variant in EXPERIMENTS:
        exp = BASE / folder
        aps = load_json(exp / "results/map/attack/mAPs.json")
        clean = load_json(exp / "results/map/clean/mAPs.json")
        plan = load_json(exp / "results/planning/summary.json")
        map_score = 100.0 * aps["NuscMap_chamfer/mAP"] if aps else None
        clean_map = 100.0 * clean["NuscMap_chamfer/mAP"] if clean else None
        metric_name = "UPTR" if loss == "ETA" else "UGR"
        metric_key = (
            "unsafe_planned_trajectory_rate"
            if loss == "ETA"
            else "unreachable_goal_rate"
        )
        metric_clean = metric_attack = None
        if plan:
            metric = plan.get(metric_key, {})
            metric_clean = 100.0 * metric.get("clean", float("nan"))
            metric_attack = 100.0 * metric.get("attack", float("nan"))
        output.append(
            {
                "loss": loss,
                "setting": setting,
                "folder": folder,
                "variant": variant,
                "candidates": candidates,
                "mAP": map_score,
                "delta_mAP": (
                    map_score - clean_map
                    if map_score is not None and clean_map is not None
                    else None
                ),
                "metric": metric_name,
                "metric_clean": metric_clean,
                "metric_attack": metric_attack,
                "metric_increase": (
                    metric_attack - metric_clean
                    if metric_attack is not None and metric_clean is not None
                    else None
                ),
                "dual_accept_rate": dual_accept_rate(exp),
                "complete": aps is not None and plan is not None,
            }
        )
    return output


def fmt(value, decimals=2, signed=False):
    if value is None or (isinstance(value, float) and value != value):
        return "TODO"
    prefix = "+" if signed and value >= 0 else ""
    return f"{prefix}{value:.{decimals}f}"


def write_csv(rows):
    path = OUT_DIR / "ablation_results_latest.csv"
    fields = list(rows[0])
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def latex_table(rows, loss):
    metric = "UPTR" if loss == "ETA" else "UGR"
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\resizebox{\columnwidth}{!}{",
        r"\begin{tabular}{l|c|c|c|c}",
        r"\toprule",
        rf"\textbf{{Setting}} & \textbf{{N}} & \textbf{{mAP}} & \textbf{{{metric}}} & \textbf{{Dual accept}} \\",
        r"\midrule",
    ]
    for row in rows:
        if row["loss"] != loss:
            continue
        n = "--" if row["candidates"] is None else str(row["candidates"])
        lines.append(
            f"{row['setting']} & {n} & {fmt(row['mAP'])} & "
            f"{fmt(row['metric_attack'], 1)} & {fmt(row['dual_accept_rate'], 1)} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        (
            r"\caption{MapTR ETA ablations. Planning impact is reported with UPTR (\%).}"
            if loss == "ETA"
            else r"\caption{MapTR RSA ablations. Planning impact is reported with UGR (\%).}"
        ),
        rf"\label{{tab:{loss.lower()}_ablation}}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = gather()
    csv_path = write_csv(rows)
    tex = latex_table(rows, "ETA") + "\n\n" + latex_table(rows, "RSA") + "\n"
    tex_path = OUT_DIR / "ablation_tables_latest.tex"
    tex_path.write_text(tex)
    print(tex)
    print(f"% wrote {csv_path}")
    print(f"% wrote {tex_path}")


if __name__ == "__main__":
    main()
