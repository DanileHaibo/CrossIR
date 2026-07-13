#!/usr/bin/env python3
"""Find cases where Blind failed to straighten but Dual succeeded; visualize Blind vs Dual."""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import image as mpimg

ROOT = Path(__file__).resolve().parents[1]
BLIND_EXP = ROOT / "dataset/maptr-bevpool/train_blind_rsa_asymmetric_official_ds"
DUAL_EXP = ROOT / "dataset/maptr-bevpool/train_invisible_dual_rsa_asymmetric_rsa_l2_touch_full"
LOG = ROOT / "logs/rsa_l2_touch_run.log"
OUT = ROOT / "figs/cases_dual_straight_blind_fail"
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "pairs").mkdir(exist_ok=True)


def is_dual(lights) -> bool:
    return isinstance(lights, list) and len(lights) == 2 and isinstance(lights[0], list)


def straightened(atk: float, clean: float) -> bool:
    """RSA chamfer 相对 clean 明显下降 → 预测更贴近拉直目标。"""
    return atk < clean * 0.55 and atk < clean - 1.0


def load_rows():
    dual = json.loads((DUAL_EXP / "results/map/attack/per_sample_rsa.json").read_text())
    log = LOG.read_text(errors="ignore")
    idx = log.find("START full100")
    log = log[idx:] if idx >= 0 else log
    toks = re.findall(r"Save adv images to:.*/([a-f0-9]+)\.png", log)
    s1 = re.findall(
        r"Stage1 from Blind: loc=\[[^\]]+\], Loss=([\d.]+), Clean=([\d.]+)", log
    )
    assert len(toks) == len(s1) == len(dual) == 100
    rows = []
    for i, (tok, (b_atk, b_cl)) in enumerate(zip(toks, s1)):
        d = dual[i]
        assert tok == d["sample_token"]
        rows.append(
            {
                "i": i + 1,
                "sample_token": tok,
                "blind_atk": float(b_atk),
                "blind_clean": float(b_cl),
                "dual_atk": float(d["attack_rsa_chamfer"]),
                "dual_clean": float(d["clean_rsa_chamfer"]),
                "lights": d.get("attack_lights_xyz"),
                "dual": is_dual(d.get("attack_lights_xyz")),
            }
        )
    return rows


def main():
    rows = load_rows()
    wins = []
    for r in rows:
        clean = r["dual_clean"]
        b_ok = straightened(r["blind_atk"], clean)
        d_ok = straightened(r["dual_atk"], clean)
        if (not b_ok) and d_ok and r["dual"]:
            wins.append({**r, "gap": r["blind_atk"] - r["dual_atk"], "b_ok": b_ok, "d_ok": d_ok})
    wins.sort(key=lambda x: -x["gap"])

    lines = [
        "Blind NOT straightened, Dual straightened (RSA chamfer)",
        "criterion: atk < 0.55*clean AND atk < clean-1.0",
        f"n={len(wins)} / 100",
        "",
        f"{'#':>3} {'token':12} {'clean':>7} {'blind':>7} {'dual':>7} {'gap':>7}",
    ]
    for k, r in enumerate(wins, 1):
        lines.append(
            f"{k:3d} {r['sample_token'][:12]} {r['dual_clean']:7.2f} "
            f"{r['blind_atk']:7.2f} {r['dual_atk']:7.2f} {r['gap']:7.2f}"
        )
    (OUT / "LIST.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # per-case pair figure: Blind vis | Dual vis | Dual BEV if exists
    pair_paths, pair_titles = [], []
    for k, r in enumerate(wins, 1):
        tok = r["sample_token"]
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), dpi=140)
        bv = BLIND_EXP / "vis_seg" / f"{tok}.png"
        dv = DUAL_EXP / "vis_seg" / f"{tok}.png"
        # reuse full100 BEV if present
        bev_cands = list((ROOT / "figs/cases_rsa_l2_touch_full/bev").glob(f"*_{tok[:12]}.png"))
        for ax, p, title in [
            (axes[0], bv, f"Blind RSA={r['blind_atk']:.2f}\n(clean={r['dual_clean']:.2f})"),
            (axes[1], dv, f"Dual RSA={r['dual_atk']:.2f}\nΔ={r['gap']:.2f}"),
            (axes[2], bev_cands[0] if bev_cands else None, "Dual L1/L2 BEV"),
        ]:
            ax.axis("off")
            if p is not None and Path(p).exists():
                ax.imshow(mpimg.imread(str(p)))
            ax.set_title(title, fontsize=9)
        fig.suptitle(
            f"#{k}  {tok[:16]}…  Blind未拉直 → Dual拉直",
            fontsize=11,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        outp = OUT / "pairs" / f"{k:02d}_{tok[:12]}.png"
        fig.savefig(outp)
        plt.close(fig)
        pair_paths.append(outp)
        pair_titles.append(f"#{k} gap={r['gap']:.1f}")
        # also copy raw vis
        if bv.exists():
            shutil.copy(bv, OUT / "pairs" / f"{k:02d}_blind_{tok[:12]}.png")
        if dv.exists():
            shutil.copy(dv, OUT / "pairs" / f"{k:02d}_dual_{tok[:12]}.png")

    # montage
    n = len(pair_paths)
    if n:
        ncols = 2
        nrows = (n + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.6 * nrows), dpi=130)
        axes = np.atleast_2d(axes)
        for i in range(nrows * ncols):
            r, c = divmod(i, ncols)
            ax = axes[r, c]
            ax.axis("off")
            if i < n:
                ax.imshow(mpimg.imread(str(pair_paths[i])))
                ax.set_title(pair_titles[i], fontsize=9)
        fig.suptitle(
            "Blind 未拉直 / Dual 拉直成功（左 Blind · 中 Dual · 右 Dual BEV）",
            fontsize=13,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        fig.savefig(OUT / "montage_blind_fail_dual_straight.png")
        plt.close(fig)

    # HTML
    html = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        "<title>Blind fail / Dual straighten</title>",
        "<style>body{font-family:system-ui;margin:16px;background:#f6f6f6}",
        ".card{background:#fff;border:1px solid #ddd;border-radius:8px;padding:10px;margin:10px 0}",
        "img{max-width:100%;border-radius:4px} .gap{color:#146c2e;font-weight:700}</style></head><body>",
        f"<h1>Blind 未拉直 → Dual 拉直成功（{len(wins)} cases）</h1>",
        "<p>判据：RSA chamfer 相对 clean 下降到 &lt;0.55×clean 且至少低 1.0（越低越贴拉直 GT）</p>",
    ]
    for k, r in enumerate(wins, 1):
        html.append("<div class='card'>")
        html.append(
            f"<h3>#{k} <code>{r['sample_token']}</code> "
            f"clean={r['dual_clean']:.2f} Blind={r['blind_atk']:.2f} Dual={r['dual_atk']:.2f} "
            f"<span class='gap'>gap={r['gap']:.2f}</span></h3>"
        )
        html.append(f"<img src='pairs/{k:02d}_{r['sample_token'][:12]}.png'>")
        html.append("</div>")
    html.append("</body></html>")
    (OUT / "index.html").write_text("\n".join(html), encoding="utf-8")
    print(f"\nwrote {OUT}")
    print(f"open {OUT / 'index.html'}")


if __name__ == "__main__":
    main()
