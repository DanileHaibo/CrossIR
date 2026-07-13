#!/usr/bin/env python3
"""Visualize all 100 rsa_l2_touch_full cases: BEV + copy cam/vis + HTML gallery."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import image as mpimg
from shapely.geometry import LineString, Point

from attack_toolkit.src.utils.utils_attack import (
    get_target_boundary_pts,
    load_map_ann_boundaries,
    sample_rsa_l2_from_straight_target,
)

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "dataset/maptr-bevpool/train_invisible_dual_rsa_asymmetric_rsa_l2_touch_full"
OUT = ROOT / "figs/cases_rsa_l2_touch_full"
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "bev").mkdir(exist_ok=True)
(OUT / "cam").mkdir(exist_ok=True)
(OUT / "vis").mkdir(exist_ok=True)


def load_scene(token: str):
    sc = json.loads((ROOT / f"dataset/scenes_asymmetric/{token}.json").read_text())
    tag = sc["diverge_boundary_tag"][0]
    left = right = None
    for b in sc["map_elements"]:
        xy = np.asarray(b["coordinates"], float)[:, :2]
        if b["tag"] == "left":
            left = xy
        elif b["tag"] == "right":
            right = xy
    div = left if tag == "left" else right
    ref = right if tag == "left" else left
    return tag, div, ref


def is_dual(lights) -> bool:
    return (
        isinstance(lights, list)
        and len(lights) == 2
        and isinstance(lights[0], list)
    )


def draw_bev(ax, tok, r):
    lights = r["attack_lights_xyz"]
    dual = is_dual(lights)
    tag, div, ref = load_scene(tok)
    tgt = np.asarray(get_target_boundary_pts(div, ref, tag, "asymmetric", 5))
    extras = load_map_ann_boundaries(
        str(ROOT / "dataset/nuscenes_map_anns_val_asymmetric.json"), tok
    )
    if dual:
        l1 = np.asarray(lights[0], float).reshape(-1)[:2]
        l2 = np.asarray(lights[1], float).reshape(-1)[:2]
    else:
        l1 = np.asarray(lights, float).reshape(-1)[:2]
        l2 = None
    cands, info = sample_rsa_l2_from_straight_target(
        tgt, div, ref, l1, 80, extra_boundaries=extras
    )
    l2e = info.get("l2_edge")
    road = np.vstack([div, ref[::-1]])
    ax.fill(road[:, 0], road[:, 1], color="#F0F0F0", alpha=0.55, zorder=0)
    ax.plot(div[:, 0], div[:, 1], color="#1F4E79", lw=2.0)
    ax.plot(ref[:, 0], ref[:, 1], color="#BBBBBB", lw=1.2, ls=":")
    if l2e is not None:
        pe = np.asarray(l2e["pts"])
        ax.plot(pe[:, 0], pe[:, 1], color="#1A7A5C", lw=2.2)
    ax.plot(tgt[:, 0], tgt[:, 1], color="#C0392B", lw=1.8, ls="--")
    if len(cands):
        ax.scatter(cands[:, 0], cands[:, 1], s=4, c="#F4A261", alpha=0.55, zorder=4)
    ax.scatter([l1[0]], [l1[1]], s=120, c="#C0392B", marker="*", zorder=12, edgecolors="white", linewidths=0.6)
    side = "single"
    if l2 is not None:
        ax.scatter([l2[0]], [l2[1]], s=110, c="#D4A017", marker="*", zorder=12, edgecolors="#5A4500", linewidths=0.6)
        ax.plot([l1[0], l2[0]], [l1[1], l2[1]], "--", color="#B07D00", lw=0.9)
        if l2e is not None:
            d = LineString(l2e["pts"]).distance(Point(float(l2[0]), float(l2[1])))
            side = f"touch:{l2e['name']} d={d:.1f}"
        else:
            side = "on_straight"
    ax.scatter([0], [0], s=28, c="#222", marker="s", zorder=11)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.2, lw=0.4)
    ax.tick_params(labelsize=6)
    return dual, info, side, l2e


def make_montage(paths, titles, out_path, ncols=5, cell_w=3.2, cell_h=3.0):
    n = len(paths)
    if n == 0:
        return
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(cell_w * ncols, cell_h * nrows), dpi=120)
    axes = np.atleast_2d(axes)
    for i in range(nrows * ncols):
        r, c = divmod(i, ncols)
        ax = axes[r, c]
        ax.axis("off")
        if i >= n:
            continue
        p = paths[i]
        if p.exists():
            ax.imshow(mpimg.imread(str(p)))
        ax.set_title(titles[i], fontsize=7)
    fig.tight_layout(pad=0.3)
    fig.savefig(out_path)
    plt.close(fig)


def main():
    rows = json.loads((EXP / "results/map/attack/per_sample_rsa.json").read_text())
    index_lines = []
    cards = []
    vis_paths, vis_titles = [], []
    bev_paths, bev_titles = [], []

    for i, r in enumerate(rows, 1):
        tok = r["sample_token"]
        fig, ax = plt.subplots(1, 1, figsize=(4.2, 4.0), dpi=130)
        dual, info, side, l2e = draw_bev(ax, tok, r)
        title = (
            f"#{i:03d} {tok[:12]}  {'DUAL' if dual else 'BLIND'}\n"
            f"c={r['clean_rsa_chamfer']:.2f}→a={r['attack_rsa_chamfer']:.2f}  {side}"
        )
        ax.set_title(title, fontsize=8)
        bev_p = OUT / "bev" / f"{i:03d}_{tok[:12]}.png"
        fig.tight_layout()
        fig.savefig(bev_p)
        plt.close(fig)

        cam_src = EXP / "cams" / f"{tok}.png"
        vis_src = EXP / "vis_seg" / f"{tok}.png"
        cam_dst = OUT / "cam" / f"{i:03d}_{tok[:12]}.png"
        vis_dst = OUT / "vis" / f"{i:03d}_{tok[:12]}.png"
        if cam_src.exists():
            shutil.copy(cam_src, cam_dst)
        if vis_src.exists():
            shutil.copy(vis_src, vis_dst)

        mode = info.get("mode", "?")
        l2name = (l2e or {}).get("name")
        line = (
            f"{i:03d}. {tok} dual={dual} clean={r['clean_rsa_chamfer']:.3f} "
            f"atk={r['attack_rsa_chamfer']:.3f} mode={mode} l2_edge={l2name} {side}"
        )
        index_lines.append(line)
        print(line)

        vis_paths.append(vis_dst if vis_dst.exists() else bev_p)
        vis_titles.append(f"#{i:03d} {'D' if dual else 'B'} {r['attack_rsa_chamfer']:.2f}")
        bev_paths.append(bev_p)
        bev_titles.append(f"#{i:03d} {'DUAL' if dual else 'BLIND'}")

        cards.append(
            {
                "i": i,
                "tok": tok,
                "dual": dual,
                "clean": r["clean_rsa_chamfer"],
                "atk": r["attack_rsa_chamfer"],
                "mode": mode,
                "l2_edge": l2name,
                "side": side,
                "cam": f"cam/{cam_dst.name}" if cam_dst.exists() else "",
                "vis": f"vis/{vis_dst.name}" if vis_dst.exists() else "",
                "bev": f"bev/{bev_p.name}",
            }
        )

    # page montages: 20 cases per page, 4x5
    page = 20
    for start in range(0, len(rows), page):
        end = min(start + page, len(rows))
        tag = f"{start+1:03d}-{end:03d}"
        make_montage(
            vis_paths[start:end],
            vis_titles[start:end],
            OUT / f"montage_vis_{tag}.png",
            ncols=5,
        )
        make_montage(
            bev_paths[start:end],
            bev_titles[start:end],
            OUT / f"montage_bev_{tag}.png",
            ncols=5,
        )

    n_dual = sum(1 for c in cards if c["dual"])
    html = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        "<title>RSA L2 Touch Full100</title>",
        "<style>",
        "body{font-family:ui-sans-serif,system-ui,sans-serif;margin:16px;background:#f7f7f7;color:#222}",
        "h1{margin:0 0 6px} .meta{color:#555;margin-bottom:14px}",
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:12px}",
        ".card{background:#fff;border:1px solid #ddd;border-radius:8px;padding:10px;box-shadow:0 1px 2px rgba(0,0,0,.04)}",
        ".card h3{margin:0 0 6px;font-size:14px}",
        ".tag{display:inline-block;padding:1px 6px;border-radius:4px;font-size:11px;font-weight:600}",
        ".dual{background:#d8f3e0;color:#146c2e}.blind{background:#fde8d0;color:#8a4b08}",
        ".imgs{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-top:8px}",
        ".imgs img{width:100%;height:150px;object-fit:contain;background:#111;border-radius:4px}",
        ".bev img{width:100%;height:220px;object-fit:contain;background:#fff;border:1px solid #eee;border-radius:4px;margin-top:6px}",
        ".stats{font-size:12px;color:#444;line-height:1.45}",
        "a.top{margin-right:10px}",
        "</style></head><body>",
        "<h1>RSA Dual · rsa_l2_touch_full · 100 cases</h1>",
        f"<div class='meta'>dual accepted {n_dual}/100 · green edge = L2 touch edge · red★=L1 gold★=L2 · "
        f"<a class='top' href='INDEX.txt'>INDEX.txt</a>"
        f"<a class='top' href='montage_vis_001-020.png'>vis montage</a>"
        f"<a class='top' href='montage_bev_001-020.png'>bev montage</a></div>",
        "<div class='grid'>",
    ]
    for c in cards:
        tag = "dual" if c["dual"] else "blind"
        html.append("<div class='card'>")
        html.append(
            f"<h3>#{c['i']:03d} <code>{c['tok'][:16]}</code> "
            f"<span class='tag {tag}'>{tag.upper()}</span></h3>"
        )
        html.append(
            f"<div class='stats'>RSA chamfer {c['clean']:.3f} → <b>{c['atk']:.3f}</b><br>"
            f"mode={c['mode']} · l2_edge={c['l2_edge']} · {c['side']}</div>"
        )
        html.append("<div class='imgs'>")
        if c["cam"]:
            html.append(f"<img src='{c['cam']}' alt='cam'>")
        if c["vis"]:
            html.append(f"<img src='{c['vis']}' alt='vis'>")
        html.append("</div>")
        html.append(f"<div class='bev'><img src='{c['bev']}' alt='bev'></div>")
        html.append("</div>")
    html.append("</div></body></html>")
    (OUT / "index.html").write_text("\n".join(html), encoding="utf-8")

    (OUT / "INDEX.txt").write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    print(f"\nwrote {OUT}")
    print(f"open: {OUT / 'index.html'}")


if __name__ == "__main__":
    main()
