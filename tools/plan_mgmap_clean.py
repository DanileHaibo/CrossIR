#!/usr/bin/env python3
"""Compute only MGMap clean trajectories with the unchanged original planner."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import sys

ARGUMENTS=sys.argv[1:]
sys.argv=[sys.argv[0]]  # Original planner parses argv at import, including spawn.
ROOT=Path(os.environ.get('TWINIR_MAIN_REPO','/root/MultiAngleBlind'))
sys.path.insert(0,str(ROOT))
from attack_toolkit.src.planners.HybridAStar_planner import (
    HybridAStarPlanner, VehicleState, process_boundaries, load_config, Config)
from attack_toolkit.src.utils.utils_plan import sample_boundaries_fixed_num
import numpy as np


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--token',required=True)
    parser.add_argument('--also-gt',action='store_true')
    args=parser.parse_args(ARGUMENTS)
    destination=args.reference/'q100/results/planning/clean'/(args.token+'.json')
    if destination.exists():raise RuntimeError('Existing clean trajectories require validation, not replay')
    records=json.loads((args.reference/'results/map/clean/pts_bbox/nuscmap_results.json').read_text())['results']
    row=next(r for r in records if r['sample_token']==args.token)
    planner=HybridAStarPlanner(CONFIG=Config(load_config()))
    vectorized=process_boundaries(row['vectors'])
    goals=json.loads((ROOT/'dataset/goal_states_asymmetric_lanelet2'/(args.token+'.json')).read_text())
    current=VehicleState(x=0.,y=0.,heading=1.57,velocity=5.,steering_angle=0.)
    trajectories=[]
    for index,goal in enumerate(goals):
        planner.initialize_map(vectorized)
        text=io.StringIO()
        with contextlib.redirect_stdout(text):
            trajectory=planner.plan_trajectory(current_state=current,goal_state=goal)
        print(text.getvalue(),flush=True)
        if 'Error during planning:' in text.getvalue():raise RuntimeError('Planner caught a runtime error')
        a=np.asarray(trajectory)
        assert np.isfinite(a).all()
        trajectories.append(a.tolist())
    destination.parent.mkdir(parents=True,exist_ok=True)
    temporary=destination.with_suffix('.tmp')
    temporary.write_text(json.dumps(trajectories));temporary.replace(destination)
    clean_reachable=sum(bool(t) for t in trajectories)
    if args.also_gt:
        gt=json.loads((args.reference/'results/map/gt'/(args.token+'.json')).read_text())
        lines=sample_boundaries_fixed_num(np.array([b for b,l in zip(gt['bboxes'],gt['labels']) if l==2]),num_points=50)
        trajectories=[]
        for goal in goals:
            planner.initialize_map(lines)
            text=io.StringIO()
            with contextlib.redirect_stdout(text):trajectory=planner.plan_trajectory(current_state=current,goal_state=goal)
            print(text.getvalue(),flush=True)
            if 'Error during planning:' in text.getvalue():raise RuntimeError('GT planner caught a runtime error')
            assert np.isfinite(np.asarray(trajectory)).all()
            trajectories.append(np.asarray(trajectory).tolist())
        target=destination.parent.parent/'gt'/(args.token+'.json');target.parent.mkdir(parents=True,exist_ok=True)
        temporary=target.with_suffix('.tmp');temporary.write_text(json.dumps(trajectories));temporary.replace(target)
    print(json.dumps(dict(token=args.token,goals=len(goals),clean_reachable=clean_reachable)),flush=True)


if __name__=='__main__':main()
