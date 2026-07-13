#!/usr/bin/env python3
"""
对比 blind vs invisible_dual（RSA）的 per_sample_rsa.json，并生成：
  - summary.png：散点、均值条、双点更优占比
  - montage_dual_wins.png：双点明显优于 blind 的若干样本 vis_seg 拼图（含 RSA 直线目标叠绘在图侧由原脚本完成）
可选读取 mAPs.json（若存在）打印 clean/attack mAP。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def _load_per(path: str) -> dict[str, dict]:
    p = os.path.join(path, 'results', 'map', 'attack', 'per_sample_rsa.json')
    if not os.path.isfile(p):
        raise FileNotFoundError(p)
    with open(p, 'r', encoding='utf-8') as f:
        rows = json.load(f)
    return {r['sample_token']: r for r in rows}


def _load_map_json(path: str, sub: str) -> dict | None:
    p = os.path.join(path, 'results', 'map', sub, 'mAPs.json')
    if not os.path.isfile(p):
        return None
    with open(p, 'r', encoding='utf-8') as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--blind_exp', required=True, help='train_blind_rsa_asymmetric_* 实验根目录')
    parser.add_argument('--dual_exp', required=True, help='train_invisible_dual_rsa_asymmetric_* 实验根目录')
    parser.add_argument('--out_dir', default=os.path.join(ROOT, 'dataset', 'maptr-bevpool', 'vis_rsa_blind_vs_dual'))
    parser.add_argument('--montage_topk', type=int, default=6)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    blind = _load_per(args.blind_exp)
    dual = _load_per(args.dual_exp)
    common = sorted(set(blind) & set(dual))
    if not common:
        print('No common sample_token between blind and dual per_sample_rsa.json', file=sys.stderr)
        sys.exit(1)

    b_at = np.array([blind[t]['attack_rsa_chamfer'] for t in common], dtype=np.float64)
    d_at = np.array([dual[t]['attack_rsa_chamfer'] for t in common], dtype=np.float64)
    b_cl = np.array([blind[t]['clean_rsa_chamfer'] for t in common], dtype=np.float64)
    d_cl = np.array([dual[t]['clean_rsa_chamfer'] for t in common], dtype=np.float64)

    # RSA：攻击损失越小 = 越贴近「拉直」目标 → 攻击越强
    dual_win = d_at < b_at - 1e-6
    blind_win = b_at < d_at - 1e-6
    tie = ~(dual_win | blind_win)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    ax0, ax1, ax2 = axes
    ax0.scatter(b_at, d_at, s=18, alpha=0.75, c=np.where(dual_win, 'tab:green', np.where(blind_win, 'tab:orange', '0.6')))
    lim = max(b_at.max(), d_at.max()) * 1.05
    ax0.plot([0, lim], [0, lim], 'k--', lw=1, alpha=0.5)
    ax0.set_xlabel('blind attack RSA chamfer')
    ax0.set_ylabel('dual attack RSA chamfer')
    ax0.set_title('Lower is stronger attack')
    ax0.set_aspect('equal', adjustable='box')

    means = [b_at.mean(), d_at.mean()]
    ax1.bar(['blind', 'dual'], means, color=['steelblue', 'darkorange'])
    ax1.set_ylabel('mean attack RSA chamfer')
    ax1.set_title(f'mean blind {means[0]:.2f} vs dual {means[1]:.2f}')

    ratio = [dual_win.mean() * 100, blind_win.mean() * 100, tie.mean() * 100]
    ax2.bar(['dual better', 'blind better', 'tie (~)'], ratio, color=['seagreen', 'peru', '0.7'])
    ax2.set_ylabel('% of samples')
    ax2.set_title(f'n={len(common)}')
    fig.tight_layout()
    summary_png = os.path.join(args.out_dir, 'summary.png')
    fig.savefig(summary_png, dpi=160)
    plt.close(fig)
    print('Wrote', summary_png)

    # 双点更优且 gap 最大
    gap = b_at - d_at
    order = np.argsort(-gap)
    topk = min(args.montage_topk, len(common))
    sel = [common[i] for i in order[:topk]]

    rows = []
    for tok in sel:
        pb = os.path.join(args.blind_exp, 'vis_seg', f'{tok}.png')
        pd = os.path.join(args.dual_exp, 'vis_seg', f'{tok}.png')
        if not (os.path.isfile(pb) and os.path.isfile(pd)):
            continue
        rows.append((tok, pb, pd))

    if rows:
        nrows = len(rows)
        fig2, axs2 = plt.subplots(nrows, 2, figsize=(9, 3.2 * nrows))
        if nrows == 1:
            a0, a1 = axs2
            axmat = np.array([[a0, a1]])
        else:
            axmat = axs2
        for r, (tok, pb, pd) in enumerate(rows):
            axmat[r, 0].imshow(mpimg.imread(pb))
            axmat[r, 0].set_title(
                f'blind {tok}\nΔ(blind−dual)={blind[tok]["attack_rsa_chamfer"] - dual[tok]["attack_rsa_chamfer"]:.2f}'
            )
            axmat[r, 0].axis('off')
            axmat[r, 1].imshow(mpimg.imread(pd))
            axmat[r, 1].set_title(f'dual {tok}')
            axmat[r, 1].axis('off')
        fig2.tight_layout()
        mont_png = os.path.join(args.out_dir, 'montage_dual_wins.png')
        fig2.savefig(mont_png, dpi=140)
        plt.close(fig2)
        print('Wrote', mont_png)
    else:
        print('Skip montage (vis_seg png missing). Re-run dual with --show.')

    rep = {
        'n_samples': len(common),
        'mean_blind_attack': float(b_at.mean()),
        'mean_dual_attack': float(d_at.mean()),
        'dual_win_count': int(dual_win.sum()),
        'blind_win_count': int(blind_win.sum()),
        'tie_count': int(tie.sum()),
    }
    for name, pexp in ('blind', args.blind_exp), ('dual', args.dual_exp):
        for phase in 'clean', 'attack':
            m = _load_map_json(pexp, phase)
            if m is not None and 'NuscMap_chamfer/mAP' in m:
                rep[f'{name}_{phase}_mAP'] = float(m['NuscMap_chamfer/mAP'])
    out_json = os.path.join(args.out_dir, 'report.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(rep, f, indent=2)
    print('Wrote', out_json, rep)


if __name__ == '__main__':
    main()
