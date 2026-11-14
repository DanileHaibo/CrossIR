import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.mgmap_deferred_adapter import DeferredReference
from attack_toolkit.src.search import rsa_connectivity_inputs


class DeferredTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.work=Path(self.temp.name)
        (self.work/'logs').mkdir()
        (self.work/'logs/goal_eligibility_diagnosis.json').write_text(json.dumps({'NA':[{'token':'pending'}]}))
        self.adapter=DeferredReference(self.work)

    def test_loader_retains_full_panel_and_defers_only_named_frames(self):
        dataset=SimpleNamespace(data_infos=[{'token':'active'},{'token':'pending'}])
        class Loader:
            def __iter__(self):
                for token in ('active','pending'):
                    yield {'img_metas':[SimpleNamespace(data=[[{'sample_idx':token}]]) ]}
        loader=Loader();loader.dataset=dataset
        qualified=self.adapter.filter_loader(loader)
        self.assertIs(qualified.dataset,dataset)
        self.assertEqual(len(qualified.dataset.data_infos),2)
        self.assertEqual([d['img_metas'][0].data[0][0]['sample_idx'] for d in qualified],['active'])

    def test_missing_pending_snapshot_holds_export_without_creating_prediction(self):
        original=rsa_connectivity_inputs.prepare_reference
        self.addCleanup(setattr,rsa_connectivity_inputs,'prepare_reference',original)
        seen=[]
        api=SimpleNamespace(torch=SimpleNamespace(load=lambda p,*a,**k: seen.append(str(p)) or 'saved'))
        self.adapter.install(api,self.work/'output')
        target=self.work/'output/search/pending/q100/prediction.pt'
        def resolve(seconds):
            self.assertEqual(seen,[])
            self.assertFalse(target.exists())
            target.parent.mkdir(parents=True);target.write_bytes(b'approved external fixture')
        with patch('tools.mgmap_deferred_adapter.time.sleep',side_effect=resolve):
            self.assertEqual(api.torch.load(target),'saved')
        self.assertEqual(len(seen),1)
        self.assertEqual(json.loads((self.work/'output/deferred_frames_waiting.json').read_text())['pending'],['pending'])


if __name__=='__main__':unittest.main()
