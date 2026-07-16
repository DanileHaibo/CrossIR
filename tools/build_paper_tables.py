#!/usr/bin/env python3
"""Build the 4 paper LaTeX tables from experiment result dirs."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (display_name, model_dir_key)
MODELS = [
    ("MGMap", "mgmap"),
    ("MapTR", "maptr-bevpool"),
    ("DAMap", "damap"),
]

EXPS = {
    "rsa_blind": "train_blind_rsa_asymmetric_official_ds",
    "rsa_dual": "train_invisible_dual_rsa_asymmetric_rsa_l2_touch_full",
    "eta_blind": "train_blind_eta_asymmetric",
    "eta_dual": "train_invisible_dual_eta_asymmetric_ref_full_gate",
}


def load_aps(exp_dir: Path, split: str):
    p = exp_dir / "results" / "map" / split / "mAPs.json"
    if not p.exists():
        return None
    d = json.load(open(p))
    return {
        "div": 100.0 * d["NuscMap_chamfer/divider_AP"],
        "ped": 100.0 * d["NuscMap_chamfer/ped_crossing_AP"],
        "bound": 100.0 * d["NuscMap_chamfer/boundary_AP"],
        "map": 100.0 * d["NuscMap_chamfer/mAP"],
    }


def load_plan(exp_dir: Path):
    p = exp_dir / "results" / "planning" / "summary.json"
    if not p.exists():
        return None
    d = json.load(open(p))
    ugr = d.get("unreachable_goal_rate", {})
    uptr = d.get("unsafe_planned_trajectory_rate", {})
    return {
        "ugr_c": 100.0 * ugr.get("clean", float("nan")),
        "ugr_a": 100.0 * ugr.get("attack", float("nan")),
        "uptr_c": 100.0 * uptr.get("clean", float("nan")),
        "uptr_a": 100.0 * uptr.get("attack", float("nan")),
    }


def fmt(x, signed=False):
    if x is None or (isinstance(x, float) and x != x):
        return "TODO"
    if signed:
        return f"{x:+.2f}"
    return f"{x:.2f}"


def fmt1(x):
    if x is None or (isinstance(x, float) and x != x):
        return "TODO"
    return f"{x:.1f}"


def gather():
    out = {}
    for disp, key in MODELS:
        base = ROOT / "dataset" / key
        row = {"name": disp}
        for alias, folder in EXPS.items():
            exp = base / folder
            row[f"{alias}_clean"] = load_aps(exp, "clean")
            row[f"{alias}_atk"] = load_aps(exp, "attack")
            row[f"{alias}_plan"] = load_plan(exp)
        # Prefer clean from any available exp
        for alias in ("rsa_blind", "rsa_dual", "eta_blind", "eta_dual"):
            if row[f"{alias}_clean"] is not None:
                row["clean"] = row[f"{alias}_clean"]
                break
        else:
            row["clean"] = None
        out[disp] = row
    return out


def table_rsa_map(rows):
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{l|cccc|cccc|cccc|cc}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Model}} &",
        r"\multicolumn{4}{c|}{\textbf{Clean}} &",
        r"\multicolumn{4}{c|}{\textbf{Blind (RSA)}} &",
        r"\multicolumn{4}{c|}{\textbf{Invisible Dual (RSA)}} &",
        r"\multicolumn{2}{c}{\textbf{$\Delta$ mAP (pp)}} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}\cmidrule(lr){14-15}",
        r"& Div. & Ped. & Bound. & mAP",
        r"& Div. & Ped. & Bound. & mAP",
        r"& Div. & Ped. & Bound. & mAP",
        r"& Blind-Clean & Invis-Clean \\",
        r"\midrule",
    ]
    for name in ("MGMap", "MapTR", "DAMap"):
        r = rows[name]
        c, b, d = r["clean"], r["rsa_blind_atk"], r["rsa_dual_atk"]
        db = (b["map"] - c["map"]) if (c and b) else None
        dd = (d["map"] - c["map"]) if (c and d) else None
        lines.append(
            f"{name:9s} & "
            f"{fmt(c and c['div'])} & {fmt(c and c['ped'])} & {fmt(c and c['bound'])} & {fmt(c and c['map'])} & "
            f"{fmt(b and b['div'])} & {fmt(b and b['ped'])} & {fmt(b and b['bound'])} & {fmt(b and b['map'])} & "
            f"{fmt(d and d['div'])} & {fmt(d and d['ped'])} & {fmt(d and d['bound'])} & {fmt(d and d['map'])} & "
            f"{fmt(db, True)} & {fmt(dd, True)} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\caption{Map element AP(\%) under RSA attacks on asymmetric scenes. Div.=divider, Ped.=ped\_crossing, Bound.=boundary. $\Delta$ mAP is computed in percentage points (pp) w.r.t. Clean.}",
        r"\label{tab:rsa_main_full}",
        r"\end{table*}",
        "",
    ]
    return "\n".join(lines)


def table_rsa_plan(rows):
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\begin{tabular}{l|c|c|c}",
        r"\toprule",
        r"\textbf{Model} & \textbf{UGR$_c$} & \textbf{Blind (UGR$_c$)} & \textbf{Invisible Dual (UGR$_c$)} \\",
        r"\midrule",
    ]
    for name in ("MGMap", "MapTR", "DAMap"):
        r = rows[name]
        pb, pd = r["rsa_blind_plan"], r["rsa_dual_plan"]
        ugr_c = pb["ugr_c"] if pb else (pd["ugr_c"] if pd else None)
        lines.append(
            f"{name:9s} & {fmt1(ugr_c)} & {fmt1(pb and pb['ugr_a'])} & {fmt1(pd and pd['ugr_a'])} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Planning impact of RSA on asymmetric scenes, measured by unreachable goal rate (UGR, \%). UGR$_c$ denotes the clean setting.}",
        r"\label{tab:rsa_plan}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def table_eta_map(rows):
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{l|cccc|cccc|cccc|cc}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Model}} &",
        r"\multicolumn{4}{c|}{\textbf{Clean}} &",
        r"\multicolumn{4}{c|}{\textbf{Blind (ETA)}} &",
        r"\multicolumn{4}{c|}{\textbf{Invisible Dual (ETA)}} &",
        r"\multicolumn{2}{c}{\textbf{$\Delta$ mAP (pp)}} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}\cmidrule(lr){14-15}",
        r"& Div. & Ped. & Bound. & mAP",
        r"& Div. & Ped. & Bound. & mAP",
        r"& Div. & Ped. & Bound. & mAP",
        r"& Blind-Clean & Invis-Clean \\",
        r"\midrule",
    ]
    for name in ("MGMap", "MapTR", "DAMap"):
        r = rows[name]
        c, b, d = r["clean"], r["eta_blind_atk"], r["eta_dual_atk"]
        db = (b["map"] - c["map"]) if (c and b) else None
        dd = (d["map"] - c["map"]) if (c and d) else None
        lines.append(
            f"{name:9s} & "
            f"{fmt(c and c['div'])} & {fmt(c and c['ped'])} & {fmt(c and c['bound'])} & {fmt(c and c['map'])} & "
            f"{fmt(b and b['div'])} & {fmt(b and b['ped'])} & {fmt(b and b['bound'])} & {fmt(b and b['map'])} & "
            f"{fmt(d and d['div'])} & {fmt(d and d['ped'])} & {fmt(d and d['bound'])} & {fmt(d and d['map'])} & "
            f"{fmt(db, True)} & {fmt(dd, True)} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\caption{Map element AP(\%) under ETA attacks on asymmetric scenes. Div.=divider, Ped.=ped\_crossing, Bound.=boundary. $\Delta$ mAP is computed in percentage points (pp) with respect to Clean.}",
        r"\label{tab:eta_main_full}",
        r"\end{table*}",
        "",
    ]
    return "\n".join(lines)


def table_eta_plan(rows):
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\begin{tabular}{l|c|c|c}",
        r"\toprule",
        r"\textbf{Model} & \textbf{UPTR$_c$} & \textbf{Blind (ETA)} & \textbf{Invisible Dual (ETA)} \\",
        r"\midrule",
    ]
    for name in ("MGMap", "MapTR", "DAMap"):
        r = rows[name]
        pb, pd = r["eta_blind_plan"], r["eta_dual_plan"]
        uptr_c = pb["uptr_c"] if pb else (pd["uptr_c"] if pd else None)
        lines.append(
            f"{name:9s} & {fmt1(uptr_c)} & {fmt1(pb and pb['uptr_a'])} & {fmt1(pd and pd['uptr_a'])} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Planning impact of ETA on asymmetric scenes, measured by unsafe planned trajectory rate (UPTR, \%). UPTR$_c$ denotes the clean setting.}",
        r"\label{tab:eta_plan}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def status(rows):
    print("% === availability ===")
    for name in ("MGMap", "MapTR", "DAMap"):
        r = rows[name]
        bits = []
        for k in ("clean", "rsa_blind_atk", "rsa_dual_atk", "eta_blind_atk", "eta_dual_atk",
                  "rsa_blind_plan", "rsa_dual_plan", "eta_blind_plan", "eta_dual_plan"):
            bits.append(f"{k}={'Y' if r.get(k) else 'N'}")
        print(f"% {name}: " + ", ".join(bits))
    print()


def main():
    rows = gather()
    status(rows)
    tex = "\n".join([
        table_rsa_map(rows),
        table_rsa_plan(rows),
        table_eta_map(rows),
        table_eta_plan(rows),
    ])
    out = ROOT / "logs" / "paper_tables_latest.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(tex)
    print(tex)
    print(f"% wrote {out}")


if __name__ == "__main__":
    main()
