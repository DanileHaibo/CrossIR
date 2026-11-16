#!/usr/bin/env python3
"""Aggregate edge-pair ablation + multi-point + Shared-GP into a LaTeX table.

Boundary-role panel metrics are end-to-end:
  - mAP (Chamfer, %)
  - planning: UGR (%) for RSA, UPTR (%) for ETA
Mean source count k̄ is kept for context.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "dataset/maptr-bevpool"

# Prefer full-100 tags; fall back to r20 if f100 not ready.
CONFIGS = {
    "rsa": {
        "BC": "f100_rsa_bc",
        "BB": "f100_rsa_bb",
        "AB": "f100_rsa_ab",
        "MP": "f100_rsa_mp",
        "SG": "shared_gp_k3_q400",
    },
    "eta": {
        "AB": "f100_eta_ab",
        "BC": "f100_eta_bc",
        "BB": "f100_eta_bb",
        "MP": "f100_eta_mp",
        "SG": "shared_gp_k3_q400",
    },
}
FALLBACK_CONFIGS = {
    "rsa": {
        "BC": "r20_rsa_bc",
        "BB": "r20_rsa_bb",
        "AB": "r20_rsa_ab",
        "MP": "r20_rsa_mp",
        "SG": "r20_shared_gp_k3_q400",
    },
    "eta": {
        "AB": "r20_eta_ab",
        "BC": "r20_eta_bc",
        "BB": "r20_eta_bb",
        "MP": "r20_eta_mp",
        "SG": "r20_shared_gp_k3_q400",
    },
}

LABELS = {
    "rsa": {
        "BC": r"$B_{\mathrm{tgt}}{+}B_{\mathrm{cmp}}$ (main)",
        "AB": r"$B_{\mathrm{tgt}}{+}B_{\mathrm{g}}$",
        "BB": r"$B_{\mathrm{tgt}}{+}B_{\mathrm{tgt}}$",
        "MP": r"multi-point ($B_{\mathrm{tgt}}{\cup}B_{\mathrm{cmp}}$)",
        "SG": r"Shared-GP ($B_{\mathrm{tgt}}{\cup}B_{\mathrm{cmp}}$, $K{\le}3$)",
    },
    "eta": {
        "AB": r"$B_{\mathrm{tgt}}{+}B_{\mathrm{cmp}}$ (main)",
        "BC": r"$B_{\mathrm{tgt}}{+}B_{\mathrm{g}}$",
        "BB": r"$B_{\mathrm{tgt}}{+}B_{\mathrm{tgt}}$",
        "MP": r"multi-point ($B_{\mathrm{tgt}}{\cup}B_{\mathrm{cmp}}$)",
        "SG": r"Shared-GP ($B_{\mathrm{tgt}}{\cup}B_{\mathrm{cmp}}$, $K{\le}3$)",
    },
}


def load_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text())


def mean_k(loss: str, tag: str):
    """Mean number of active lights / sources."""
    if "shared_gp" in tag:
        root = BASE / f"train_invisible_dual_{loss}_asymmetric_{tag}"
        token_file = (
            ROOT / "dataset/sample_tokens_asymmetric_r20.txt"
            if "r20" in tag
            else ROOT / "dataset/sample_tokens_asymmetric.txt"
        )
        if not token_file.exists():
            return None
        tokens = token_file.read_text().split()
        ks = []
        for token in tokens:
            summary = root / "search" / token / "q400" / "summary.json"
            if not summary.exists():
                return None
            ks.append(int(json.loads(summary.read_text())["best"]["k"]))
        return sum(ks) / len(ks) if ks else None

    per = (
        BASE
        / f"train_invisible_dual_{loss}_asymmetric_{tag}"
        / "results/map/attack/per_sample_rsa.json"
    )
    rows = load_json(per)
    if not rows:
        return None
    ks = [len(r.get("attack_lights_xyz") or []) for r in rows]
    return sum(ks) / len(ks)


def exp_root(loss: str, tag: str) -> Path:
    return BASE / f"train_invisible_dual_{loss}_asymmetric_{tag}"


def resolve_tag(loss: str, name: str) -> str:
    tag = CONFIGS[loss][name]
    # Prefer f100 / full Shared-GP when metrics exist; else r20 fallback.
    if load_map(loss, tag) is not None or mean_k(loss, tag) is not None:
        return tag
    fb = FALLBACK_CONFIGS[loss][name]
    return fb


def load_map(loss: str, tag: str):
    root = exp_root(loss, tag)
    for cand in (
        root / "q400/results/map/attack/mAPs.json",
        root / "results/map/attack/mAPs.json",
    ):
        aps = load_json(cand)
        if aps and "NuscMap_chamfer/mAP" in aps:
            return 100.0 * float(aps["NuscMap_chamfer/mAP"])
    return None


def load_plan(loss: str, tag: str):
    root = exp_root(loss, tag)
    key = (
        "unreachable_goal_rate"
        if loss == "rsa"
        else "unsafe_planned_trajectory_rate"
    )
    for cand in (
        root / "q400/results/planning/summary.json",
        root / "results/planning/summary.json",
    ):
        plan = load_json(cand)
        if not plan or key not in plan:
            continue
        attack = plan[key].get("attack")
        if attack is None:
            continue
        return 100.0 * float(attack)
    return None


def fmt(v, nd=2):
    return "--" if v is None else f"{v:.{nd}f}"


def fmt_intish(v):
    if v is None:
        return "--"
    # Planning rates on 20 scenes are typically integers; keep one decimal if not.
    if abs(v - round(v)) < 1e-6:
        return str(int(round(v)))
    return f"{v:.1f}"


def build_rows(loss: str):
    out = []
    for name in CONFIGS[loss]:
        tag = resolve_tag(loss, name)
        out.append(
            (
                name,
                mean_k(loss, tag),
                load_map(loss, tag),
                load_plan(loss, tag),
                tag,
            )
        )
    return out


def main():
    tex = []
    tex.append(r"\begin{table}[t]")
    tex.append(r"\centering")
    tex.append(
        r"\caption{Boundary-role ablation, multi-point search, and Shared-GP "
        r"(MapTR, 100 asymmetric scenes when available). "
        r"$B_{\mathrm{tgt}}$, $B_{\mathrm{cmp}}$, and $B_{\mathrm{g}}$ denote the target, "
        r"compensation, and guiding boundaries, respectively; their assignment is "
        r"objective-dependent (RSA: compensation is the curved boundary, guiding is the "
        r"straight boundary; ETA: compensation is the straight boundary, guiding is the "
        r"post-turn boundary). Shared-GP uses the same target$\cup$compensation domain "
        r"with $K{\le}3$ and a 400-query budget. "
        r"Planning is UGR (\%) for RSA and UPTR (\%) for ETA.}"
    )
    tex.append(r"\label{tab:edge_pair_ablation}")
    tex.append(r"\resizebox{\columnwidth}{!}{")
    tex.append(r"\begin{tabular}{l|c|rrr}")
    tex.append(r"\toprule")
    tex.append(
        r"\textbf{Objective} & \textbf{Perturbed boundaries} & $\bar{k}$ & "
        r"\textbf{mAP} $\downarrow$ & \textbf{UGR/UPTR} $\uparrow$ \\"
    )
    tex.append(r"\midrule")

    md_lines = [
        "| Objective | Perturbed boundaries | k̄ | mAP ↓ | UGR/UPTR ↑ |",
        "|---|---|---:|---:|---:|",
    ]

    for loss, panel in (("rsa", "RSA"), ("eta", "ETA")):
        rows = build_rows(loss)
        order = (
            ["BC", "AB", "BB", "MP", "SG"]
            if loss == "rsa"
            else ["AB", "BC", "BB", "MP", "SG"]
        )
        first = True
        d = {r[0]: r for r in rows}
        print(f"=== {panel} ===")
        for name in order:
            k, mAP, plan, tag = d[name][1], d[name][2], d[name][3], d[name][4]
            label = LABELS[loss][name]
            obj = panel if first else ""
            first = False
            tex.append(
                f"{obj} & {label} & {fmt(k, 1)} & {fmt(mAP)} & {fmt_intish(plan)} \\\\"
            )
            print(
                f"  {name}: tag={tag} k={fmt(k,1)} mAP={fmt(mAP)} plan={fmt_intish(plan)}"
            )
            md_lines.append(
                f"| {panel} | {name} | {fmt(k,1)} | {fmt(mAP)} | {fmt_intish(plan)} |"
            )
        tex.append(r"\midrule")

    tex.append(r"\bottomrule")
    tex.append(r"\end{tabular}")
    tex.append(r"}")
    tex.append(r"\end{table}")

    out_path = ROOT / "logs" / "rebuttal_edge_pair_ablation.tex"
    out_path.write_text("\n".join(tex) + "\n")
    md_path = ROOT / "logs" / "rebuttal_edge_pair_ablation.md"
    md_path.write_text("\n".join(md_lines) + "\n")
    print("\nLaTeX ->", out_path)
    print("Markdown ->", md_path)


if __name__ == "__main__":
    main()
