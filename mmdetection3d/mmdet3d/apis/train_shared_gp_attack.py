"""MapTR-only shared GP search. Existing attack modes are untouched."""
import copy
import hashlib
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from attack_toolkit.src.search.shared_gp import SharedGP, nondominated, charge_query
from attack_toolkit.src.utils.utils_attack import (
    get_target_boundary_pts, find_best_matching_boundary, chamfer_distance,
    outward_inward_loss_interpolated, load_map_ann_boundaries,
    find_edges_touched_by_rsa_straight)
from attack_toolkit.src.utils.utils_blind_attack import ensure_global2img
from attack_toolkit.src.utils.utils_invisible_dual_attack import generate_invisible_light_blind


def cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: cpu(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu(v) for v in value)
    return value


def atomic_save(value, path):
    tmp = str(path)+'.tmp'
    torch.save(value, tmp)
    os.replace(tmp, path)


def _config_sha256(cfg):
    """Hash config without depending on yapf FormatCode(verify=...)."""
    try:
        return hashlib.sha256(cfg.pretty_text.encode()).hexdigest()
    except TypeError:
        payload = pickle.dumps(cfg._cfg_dict, protocol=4)
        return hashlib.sha256(payload).hexdigest()


def scene_geometry(token, objective, rsa_fallback=False):
    scene = json.loads(Path('dataset/scenes_asymmetric', token+'.json').read_text())
    curves = {a['tag']: np.array(a['coordinates'], dtype=float) for a in scene['map_elements']}
    div_tag = scene['diverge_boundary_tag'][0]
    div = curves[div_tag][:, :2]
    ref = curves['right' if div_tag == 'left' else 'left'][:, :2]
    if objective == 'rsa':
        target = get_target_boundary_pts(div, ref, div_tag, 'asymmetric', step=5)
        extra = load_map_ann_boundaries('dataset/nuscenes_map_anns_val_asymmetric.json', token)
        partner = find_edges_touched_by_rsa_straight(target, div, ref, extra_boundaries=extra)
        if partner['l2_edge'] is None:
            if not rsa_fallback:
                raise ValueError('No genuine RSA compensation edge for '+token)
            comp = target  # Explicit compatibility with old TwinIR on_straight branch.
            mode = 'legacy_on_straight'
        else:
            comp = partner['l2_edge']['pts']
            mode = 'two_real_boundaries'
    else:
        comp = ref
        mode = 'two_real_boundaries'
        target = np.array(json.loads(Path('dataset/diverge_route_centerlines_asymmetric',token+'.json').read_text()))
    return div, ref, comp, target, mode


def single_gpu_attack_shared_gp(model, data_loader, cfg, out_dir, checkpoint_path):
    options = cfg.attack.get('shared_gp', {})
    budget = int(options.get('budget', 400))
    initial = int(options.get('initial', 36))
    seed = int(options.get('seed', 0))
    max_points = int(options.get('max_points',3))
    if not 1<=max_points<=4:
        raise ValueError('max_points must be in [1,4]')
    if budget < initial+1 or budget > 400:
        raise ValueError('Budget must include clean and initialization, at most 400')
    device = next(model.parameters()).device
    model.eval()
    if model.module.video_test_mode:
        raise ValueError('Shared-GP evaluator requires video_test_mode=False')
    objective = cfg.attack.loss
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    token_file = options.get('token_file', 'dataset/sample_tokens_asymmetric.txt')
    manifest_tokens = Path(token_file).read_text().split()
    observed = [info['token'] for info in data_loader.dataset.data_infos]
    if len(observed) != len(manifest_tokens) or set(observed) != set(manifest_tokens):
        raise ValueError(
            f'Dataset must contain exactly the tokens in {token_file}: '
            f'got {len(observed)}, expected {len(manifest_tokens)}'
        )
    # Different model infos may shuffle the same panel; canonicalize to manifest order.
    if observed != manifest_tokens:
        by_token = {info['token']: info for info in data_loader.dataset.data_infos}
        data_loader.dataset.data_infos = [by_token[t] for t in manifest_tokens]
        observed = list(manifest_tokens)
        print(f'[shared-gp] reordered dataset to {token_file}', flush=True)
    if objective not in ('rsa', 'eta'):
        raise ValueError('Unknown objective')
    rsa_loss = options.get('rsa_loss', 'chamfer')
    if objective == 'rsa' and rsa_loss not in ('chamfer', 'ego_connectivity_v1'):
        raise ValueError('Unknown RSA loss version: '+str(rsa_loss))
    use_connectivity = objective == 'rsa' and rsa_loss == 'ego_connectivity_v1'
    if use_connectivity:
        from attack_toolkit.src.search.rsa_connectivity_inputs import guard_output, prepare_reference
        guard_output(root)
        if not options.get('rsa_clean_reference'):
            raise ValueError('Connectivity RSA requires an audited rsa_clean_reference cache')
    prepared, errors = {}, []
    for token in observed:
        try:
            prepared[token] = scene_geometry(token, objective,
                rsa_fallback=options.get('rsa_domain_fallback', 'strict') == 'legacy')
        except (ValueError, KeyError, OSError) as error:
            errors.append(dict(token=token,error=str(error)))
    domain_report = dict(
        objective=objective,total=len(observed),valid=len(prepared),errors=errors,
        domain_modes={token: geometry[4] for token,geometry in prepared.items()})
    if not use_connectivity:
        (root/'domain_preflight.json').write_text(json.dumps(domain_report,indent=2))
    if errors:
        if use_connectivity:
            raise ValueError('Geometry preflight failed; no model queries performed: '+json.dumps(errors))
        raise ValueError('Geometry preflight failed for %d samples; no model queries performed; see domain_preflight.json'%len(errors))
    def file_sha256(path):
        digest = hashlib.sha256()
        with open(path, 'rb') as source:
            for block in iter(lambda: source.read(1024*1024), b''):
                digest.update(block)
        return digest.hexdigest()
    model_fingerprint = hashlib.sha256(pickle.dumps(dict(options))).hexdigest()
    infos_path = getattr(data_loader.dataset, 'ann_file', None) or \
        'dataset/nuscenes_infos_temporal_val_maptr_asymmetric.pkl'
    run_manifest = dict(schema=1, objective=objective, budget=budget, initial=initial,
                        seed=seed, options_hash=model_fingerprint, tokens=observed,
                        runtime=dict(torch=torch.__version__,cuda=torch.version.cuda,
                                     ld_preload=os.environ.get('LD_PRELOAD','')),
                        checkpoint_sha256=file_sha256(checkpoint_path),
                        infos_path=str(infos_path),
                        infos_sha256=file_sha256(infos_path),
                        annotations_sha256=file_sha256('dataset/nuscenes_map_anns_val_asymmetric.json'),
                        code=(Path('.source_commit').read_text().strip() if Path('.source_commit').exists()
                              else os.popen('git rev-parse HEAD').read().strip()),
                        config_sha256=_config_sha256(cfg))
    connectivity_contexts = {}
    if max_points!=3:
        run_manifest['max_points']=max_points
    if use_connectivity:
        connectivity_contexts, spec = prepare_reference(
            options['rsa_clean_reference'], observed, 'dataset/goal_states_asymmetric_lanelet2',
            expected_fingerprints={key: run_manifest[key] for key in
                                   ('checkpoint_sha256', 'infos_sha256', 'annotations_sha256')})
        run_manifest['connectivity'] = spec
    mf = root/'search_manifest.json'
    if mf.exists() and json.loads(mf.read_text()) != run_manifest:
        raise ValueError('Resume manifest differs; choose a new output directory')
    if use_connectivity:
        (root/'domain_preflight.json').write_text(json.dumps(domain_report,indent=2))
    mf.write_text(json.dumps(run_manifest, indent=2))
    results, clean_results = [], []
    for data in data_loader:
        meta0 = copy.deepcopy(data['img_metas'][0].data[0][0])
        token = meta0['sample_idx']
        folder = root/'search'/token
        folder.mkdir(parents=True, exist_ok=True)
        div, ref, comp, target, domain_mode = prepared[token]
        domain = [div, comp]
        arcs = [np.r_[0., np.cumsum(np.linalg.norm(np.diff(edge, axis=0),axis=1))]
                for edge in domain]
        def location(b, s):
            edge = domain[b]
            arc = arcs[b]
            if arc[-1] <= 0:
                raise ValueError('Degenerate boundary')
            return np.array([np.interp(s*arc[-1],arc,edge[:,0]),
                             np.interp(s*arc[-1],arc,edge[:,1]),-1.84])
        spacing = 3. if objective == 'rsa' else 1e-3
        def feasible(p):
            xyz = [location(b,s) for b,s in p]
            return all(np.linalg.norm(xyz[i][:2]-xyz[j][:2]) >= spacing
                       for i in range(len(xyz)) for j in range(i))
        scene_seed = (seed+int(hashlib.sha256(token.encode()).hexdigest()[:8],16)) % (2**32)
        opt = SharedGP(feasible,seed=scene_seed,max_points=max_points,candidates_per_allocation=int(options.get('pool',128)),
                       boundary_lengths=[arc[-1] for arc in arcs],min_spacing=spacing,
                       boundary_diameter_bounds=[np.linalg.norm(np.ptp(edge[:,:2],axis=0)) for edge in domain])
        state_file = folder/'state.pt'
        state = dict(calls=0, best_predictions={}, clean=None, last_error=None, domain_mode=domain_mode)
        if use_connectivity:
            state['connectivity_version'] = rsa_loss
        if state_file.exists():
            state = torch.load(str(state_file),map_location='cpu')
            if use_connectivity and state.get('connectivity_version') != rsa_loss:
                raise ValueError('Search state belongs to another RSA loss; do not reuse it')
            if state.get('last_error'):
                raise RuntimeError('Prior failed query requires review: '+str(state_file))
            if state['optimizer']['max_points']!=max_points:
                raise ValueError('Cannot resume a different point cap')
            for k,v in state['optimizer'].items():
                setattr(opt,k,v)
        def save():
            state['optimizer'] = {k:v for k,v in opt.__dict__.items() if k != 'feasible'}
            atomic_save(state,state_file)
        original = data['img'][0].data[0].detach().cpu().clone()
        gt = torch.as_tensor(div,device=device)
        tgt = torch.as_tensor(target,device=device)
        ref_tensor = torch.as_tensor(ref,device=device)
        def evaluate(p):
            if state['calls'] >= budget:
                raise RuntimeError('Model query budget exhausted')
            start = time.perf_counter()
            meta = copy.deepcopy(meta0)
            ensure_global2img(meta)
            images = original.clone()
            h,w,_ = meta['img_shape'][0]
            for b,s in p:
                light = dict(position=location(b,s),power=3000.,beam_angle=np.radians(40))
                for cam in range(6):
                    images = generate_invisible_light_blind(images,meta,light,meta['img_norm_cfg'],cam,(h,w))
            data['img'][0].data[0] = images
            data['img_metas'][0].data[0][0] = meta
            model.module.prev_frame_info = dict(prev_bev=None,scene_token=None,prev_pos=0,prev_angle=0)
            state['calls'] = charge_query(state['calls'], budget)
            state['last_error'] = dict(query=state['calls'], error='pending model evaluation')
            save()  # Write-ahead charge: interrupted calls cannot be silently replayed.
            try:
                with torch.no_grad():
                    prediction = cpu(model(return_loss=False,rescale=True,**data))
                box = prediction[0]['pts_bbox']
                if use_connectivity:
                    diagnostics = connectivity_contexts[token].score(
                        (box['pts_3d'].numpy(), box['scores_3d'].numpy(), box['labels_3d'].numpy()),
                        verify_clean=not p)
                    loss, status = diagnostics.pop('loss'), diagnostics.pop('status')
                else:
                    keep = (box['scores_3d'] > .3) & (box['labels_3d'] == 2)
                    boundary = find_best_matching_boundary(box['pts_3d'][keep].to(device),gt,device=device)
                    status = 'matched_boundary'
                    if boundary is None:
                        loss = 20. if objective == 'rsa' or not p else -20.
                        status = 'no_boundary'
                    else:
                        if boundary[:,1].max() > 0:
                            boundary = boundary[boundary[:,1] > 0]
                        if not len(boundary):
                            raise ValueError('Empty matched boundary after front filter')
                        loss = float((chamfer_distance(boundary,tgt,device=device) if objective == 'rsa'
                                      else outward_inward_loss_interpolated(boundary,gt,tgt,ref_tensor)).item())
                log = dict(query=state['calls'],points=p,k=len(p),loss=loss,status=status,domain_mode=domain_mode,
                           seconds=time.perf_counter()-start)
                if use_connectivity:
                    log.update(loss_version=rsa_loss, connectivity=diagnostics)
                with (folder/'queries.jsonl').open('a') as f:
                    f.write(json.dumps(log)+'\n')
                state['last_error'] = None
                return loss,prediction
            except Exception as e:
                state['last_error'] = dict(query=state['calls'],error=str(e))
                save()
                raise
        if state['clean'] is None:
            loss,pred = evaluate(())
            state['clean'] = pred
            opt.ref = loss+1.
            save()
        def integration_gate():
            if options.get('integration_probe', False) and token == observed[0] and state['calls'] == 2:
                signature = file_sha256(mf)
                (root/'integration_probe.json').write_text(json.dumps(dict(
                    token=token, calls=2, manifest_sha256=signature, pending=state['last_error']),indent=2))
                release = root/'integration_release.json'
                print('[shared-gp] real-model integration probe ready; waiting for validated release',flush=True)
                while not release.exists():
                    time.sleep(1)
                if json.loads(release.read_text()).get('manifest_sha256') != signature:
                    raise ValueError('Integration release belongs to another run')
        integration_gate()
        while state['calls'] < budget:
            p = opt.ask(initial=initial)
            loss,pred = evaluate(p)
            opt.tell(p,loss,state['calls'])
            for k in range(1,max_points+1):
                best = opt.best(k)
                if best and best['points'] == p:
                    state['best_predictions'][k] = pred
            if state['calls'] in (100,200,400):
                checkpoint = folder/('q%d'%state['calls'])
                checkpoint.mkdir(exist_ok=True)
                best = opt.best()
                atomic_save(state['best_predictions'][best['k']],checkpoint/'prediction.pt')
                (checkpoint/'summary.json').write_text(json.dumps(dict(best=best,archive=nondominated(opt.records)),indent=2))
            save()
            integration_gate()
            if state['calls'] % 50 == 0:
                print('[shared-gp] %s %s q=%d loss=%.4f k=%d'%(objective,token,state['calls'],opt.best()['loss'],opt.best()['k']),flush=True)
        best = opt.best()
        results.extend(state['best_predictions'][best['k']])
        clean_results.extend(state['clean'])
        gt_dir = root/'results/map/gt'
        gt_dir.mkdir(parents=True,exist_ok=True)
        boxes = data['gt_bboxes_3d'].data[0][0]
        labels = data['gt_labels_3d'].data[0][0]
        gt_path = gt_dir/(token+'.json')
        if not gt_path.exists():
            gt_path.write_text(json.dumps(dict(
                bboxes=[b.tolist() for b in boxes.fixed_num_sampled_points],labels=labels.tolist())))
    for q in (100,200,400):
        preds = [torch.load(str(root/'search'/token/('q%d'%q)/'prediction.pt'),map_location='cpu')
                 for token in observed]
        flat = [p for batch in preds for p in batch]
        qroot = root/('q%d'%q)
        mp = qroot/'results/map'
        mp.mkdir(parents=True,exist_ok=True)
        for name in ('gt','clean'):
            link = mp/name
            if not link.exists() and not link.is_symlink():
                link.symlink_to((root/'results/map'/name).resolve(),target_is_directory=True)
        metrics = data_loader.dataset.evaluate(flat,metric=['chamfer'],jsonfile_prefix=str(mp/'attack'))
        (mp/'attack/mAPs.json').write_text(json.dumps(metrics,indent=2))
    return results,clean_results
