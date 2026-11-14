"""The prepared clean forward counts once, including across search resumes."""
import ast
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest


class CleanAccountingTests(unittest.TestCase):
    def setUp(self):
        self.directory=tempfile.TemporaryDirectory();self.addCleanup(self.directory.cleanup)
        root=Path(self.directory.name)
        self.state=dict(calls=1,clean=None,optimizer={'records':[]})
        self.real_calls=[]
        class Model:
            module=SimpleNamespace()
            def __call__(model,**data):self.real_calls.append(data);return 'real'
        reference=root/'reference';folder=reference/'acquisition/frame';folder.mkdir(parents=True)
        path=folder/'prediction.pt';path.write_bytes(b'clean fixture')
        sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
        self.acquisition=folder/'state.json'
        self.acquisition.write_text(json.dumps(dict(status='COMPLETE',actual_model_calls=1,prediction_sha256=sha(path))))
        def load(path,**kwargs):return self.state if str(path).endswith('/state.pt') else 'cached'
        env=dict(model=Model(),reference=reference,output=root/'output',torch=SimpleNamespace(load=load),json=json,sha=sha)
        source=Path(__file__).resolve().parents[1]/'tools/prepare_mgmap_rsa.py'
        tree=ast.parse(source.read_text())
        cls=next(n for n in ast.walk(tree) if isinstance(n,ast.ClassDef) and n.name=='ReuseAcquiredClean')
        exec(compile(ast.Module(body=[cls],type_ignores=[]),str(source),'exec'),env)
        self.model=env['ReuseAcquiredClean']()
        self.data=dict(img_metas=[SimpleNamespace(data=[[{'sample_idx':'frame'}]])])

    def test_prepared_clean_is_reused_only_once(self):
        self.assertEqual(self.model(**self.data),'cached')
        self.assertEqual(self.model(**self.data),'real')
        self.assertEqual(len(self.real_calls),1)
        self.assertEqual(1+len(self.real_calls),2) # One acquired clean + one new query.

    def test_resume_first_attack_does_not_receive_clean_prediction(self):
        self.state.update(calls=45,clean='already saved clean')
        self.assertEqual(self.model(**self.data),'real')
        self.assertEqual(len(self.real_calls),1)

    def test_invalid_acquisition_does_not_trigger_a_free_real_forward(self):
        self.acquisition.write_text(json.dumps(dict(status='COMPLETE',actual_model_calls=2)))
        with self.assertRaises(AssertionError):self.model(**self.data)
        self.assertEqual(self.real_calls,[])


if __name__=='__main__':unittest.main()
