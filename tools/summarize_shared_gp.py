#!/usr/bin/env python3
"""Summarize measured checkpoints and mark unavailable outputs explicitly."""
import json
from pathlib import Path

root=Path('dataset/maptr-bevpool')
rows=[]
for objective in ('rsa','eta'):
    exp=root/('train_invisible_dual_'+objective+'_asymmetric_shared_gp_k3_q400')
    for q in (100,200,400):
        maps=exp/('q%d/results/map/attack/mAPs.json'%q)
        plan=exp/('q%d/results/planning/summary.json'%q)
        samples=[]
        for s in sorted((exp/'search').glob('*/q%d/summary.json'%q)):
            samples.append(json.loads(s.read_text())['best'])
        row=dict(objective=objective,queries=q,coverage=len(samples),status='NOT RUN')
        if samples:
            row.update(status='PARTIAL',mean_loss=sum(s['loss'] for s in samples)/len(samples),
                       source_counts={str(k):sum(s['k']==k for s in samples) for k in (1,2,3)})
        if maps.exists():
            row['map_metrics']=json.loads(maps.read_text())
        if plan.exists():
            row['planning']=json.loads(plan.read_text())
        if len(samples)==100 and maps.exists() and plan.exists():
            row['status']='COMPLETE'
        rows.append(row)
print(json.dumps(rows,indent=2))
