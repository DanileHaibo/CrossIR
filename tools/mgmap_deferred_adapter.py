"""Run already-qualified MGMap frames while leaving six policy cases unresolved.

The execution manifest retains the full panel. No prediction, query, goal or
result is fabricated for deferred frames. Full-panel export waits for their
explicit resolution. All scoring uses the unchanged original loss implementation.
"""
import json
from pathlib import Path
import time

from attack_toolkit.src.search import rsa_connectivity_inputs as inputs

STRICT_PREPARE=inputs.prepare_reference


def read(p):return json.loads(Path(p).read_text())


def immutable(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        assert read(p)==value,'Existing reference differs: '+str(p)
    else:
        tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(p)


class DeferredReference:
    def __init__(self,workspace=Path('/root/MGMap-setup')):
        self.workspace=Path(workspace)
        self.parent=self.workspace/'clean_reference'
        diagnosis=read(self.workspace/'logs/goal_eligibility_diagnosis.json')
        self.pending=[v['token'] for v in diagnosis['NA']]
        assert self.pending and len(self.pending)==len(set(self.pending))

    def prepare(self,reference_root,tokens,goal_dir,expected_fingerprints=None):
        assert Path(reference_root).resolve()==self.parent.resolve()
        original=read(self.parent/'search_manifest.json')
        cache=read(self.parent/'q100/results/planning/validated_cache_manifest.json')
        assert original['tokens']==tokens and cache['tokens']==tokens
        active=[t for t in tokens if t not in self.pending]
        assert len(active)+len(self.pending)==len(tokens)
        for token in self.pending:
            path=self.parent/'q100/results/planning/clean'/(token+'.json')
            trajectories=read(path)
            assert trajectories and not any(trajectories),'Deferred frame has a reachable goal'
            assert inputs.file_sha256(path)==cache['trajectories']['clean'][token]
        subset=self.workspace/'eligible_reference_only'
        source=self.parent/'results/map/clean/pts_bbox/nuscmap_results.json'
        assert inputs.file_sha256(source)==cache['clean']
        maps=read(source)
        assert [r['sample_token'] for r in maps['results']]==tokens
        maps=dict(maps,results=[r for r in maps['results'] if r['sample_token'] in active])
        dest=subset/'results/map/clean/pts_bbox/nuscmap_results.json'
        immutable(dest,maps)
        immutable(subset/'search_manifest.json',dict(original,tokens=active,
                  role='Reference subset only; execution panel is still the original 100',
                  parent_manifest_sha256=inputs.file_sha256(self.parent/'search_manifest.json')))
        clean=subset/'q100/results/planning/clean';clean.parent.mkdir(parents=True,exist_ok=True)
        if not clean.exists():clean.symlink_to(self.parent/'q100/results/planning/clean',target_is_directory=True)
        immutable(subset/'q100/results/planning/validated_cache_manifest.json',dict(cache,
            tokens=active,clean=inputs.file_sha256(dest),
            goals={t:cache['goals'][t] for t in active},
            trajectories={'clean':{t:cache['trajectories']['clean'][t] for t in active}}))
        contexts,spec=STRICT_PREPARE(subset,active,goal_dir,expected_fingerprints)
        spec['deferred_execution']=dict(full_panel=tokens,active=active,pending=self.pending,
            adapter_sha256=inputs.file_sha256(__file__),
            parent_manifest_sha256=inputs.file_sha256(self.parent/'search_manifest.json'),
            parent_clean_map_sha256=cache['clean'],
            policy='No treatment assigned to pending frames; full-panel export is held')
        return contexts,spec

    def filter_loader(self,loader):
        pending=set(self.pending)
        class QualifiedLoader:
            dataset=loader.dataset
            def __iter__(self):
                for data in loader:
                    token=data['img_metas'][0].data[0][0]['sample_idx']
                    if token not in pending:yield data
        return QualifiedLoader()

    def install(self,api,output):
        inputs.prepare_reference=self.prepare # This independent MGMap process only.
        original=api.torch;pending=set(self.pending)
        class TorchFacade:
            def __getattr__(self,name):return getattr(original,name)
            def load(self,path,*args,**kwargs):
                p=Path(path)
                if (p.name=='prediction.pt' and p.parent.name in ('q100','q200','q400')
                    and p.parent.parent.name in pending and not p.exists()):
                    immutable(Path(output)/'deferred_frames_waiting.json',dict(
                        phase='QUALIFIED_SEARCH_DONE_PENDING_POLICY',pending=sorted(pending),
                        note='Full 100-frame metrics cannot be exported yet'))
                    while not p.exists():time.sleep(5)
                return original.load(path,*args,**kwargs)
        api.torch=TorchFacade()
