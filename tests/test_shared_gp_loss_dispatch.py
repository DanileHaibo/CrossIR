"""Exercise the real evaluator closure with a counting fixture, never MapTR."""
import ast
import contextlib
import copy
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest

import numpy as np

from attack_toolkit.src.search.shared_gp import charge_query
from attack_toolkit.src.search.rsa_connectivity import ClearanceGrid, ConnectivityObjective, VERSION


class Array(np.ndarray):
    def numpy(self):
        return np.asarray(self)

    def to(self, device):
        return self


def array(value):
    return np.asarray(value).view(Array)


class ImageFixture:
    def clone(self):
        return ImageFixture()


class DispatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        path = Path(__file__).resolve().parents[1]/'mmdetection3d/mmdet3d/apis/train_shared_gp_attack.py'
        tree = ast.parse(path.read_text())
        function = next(node for node in ast.walk(tree)
                        if isinstance(node, ast.FunctionDef) and node.name == 'evaluate')
        self.arrays = ([np.c_[np.full(20, x), np.linspace(0, 6, 20)] for x in (-3., 3.)],
                       [.9, .8], [2, 2])
        self.context = ConnectivityObjective(ClearanceGrid(), [[0, 6]], [True], self.arrays)
        self.box = dict(pts_3d=array(self.arrays[0]), scores_3d=array(self.arrays[1]),
                        labels_3d=array(self.arrays[2]))
        self.calls, self.writes = [], []
        state = dict(calls=0, last_error=None)
        meta = dict(img_shape=[(8, 8, 3)]*6, img_norm_cfg={})
        data = dict(img=[SimpleNamespace(data=[None])],
                    img_metas=[SimpleNamespace(data=[[meta]])])
        test = self

        class CountingFixture:
            module = SimpleNamespace()

            def __call__(self, **kwargs):
                test.assertEqual(state['last_error']['error'], 'pending model evaluation')
                test.assertEqual(test.writes[-1]['calls'], state['calls'])
                test.calls.append(state['calls'])
                return [dict(pts_bbox=test.box)]

        def unexpected_matching(*args, **kwargs):
            raise AssertionError('Connectivity RSA must not select only the target boundary')

        self.env = dict(budget=2, state=state, time=time, copy=copy, np=np, json=json,
                        meta0=meta, data=data, original=ImageFixture(),
                        ensure_global2img=lambda meta: None,
                        location=lambda boundary, position: np.array([position, 4., -1.84]),
                        generate_invisible_light_blind=lambda images, *args: images,
                        charge_query=charge_query, save=lambda: self.writes.append(copy.deepcopy(state)),
                        model=CountingFixture(), torch=SimpleNamespace(no_grad=contextlib.nullcontext),
                        cpu=lambda prediction: prediction, use_connectivity=True,
                        connectivity_contexts={'frame': self.context}, token='frame',
                        folder=Path(self.temp.name), rsa_loss=VERSION, domain_mode='two_real_boundaries',
                        find_best_matching_boundary=unexpected_matching, objective='rsa',
                        device='cpu', gt=None, tgt=None, ref_tensor=None)
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), self.env)
        self.evaluate = self.env['evaluate']

    def test_clean_and_attack_are_each_charged_once_and_budget_is_shared(self):
        self.evaluate(())
        self.evaluate(((0, .4), (1, .6)))
        with self.assertRaisesRegex(RuntimeError, 'budget exhausted'):
            self.evaluate(((0, .7),))
        self.assertEqual(self.calls, [1, 2])
        rows = [json.loads(line) for line in (self.env['folder']/'queries.jsonl').read_text().splitlines()]
        self.assertEqual([row['query'] for row in rows], [1, 2])
        self.assertEqual([row['k'] for row in rows], [0, 2])
        self.assertTrue(all(row['loss_version'] == VERSION for row in rows))
        self.assertTrue(all(row['connectivity']['eligible_goal_ids'] == [0] for row in rows))
        self.assertIsNone(self.env['state']['last_error'])

    def test_live_clean_mismatch_is_charged_and_persisted_as_failure(self):
        self.box['pts_3d'][0, :, 0] += .2
        with self.assertRaisesRegex(ValueError, 'Live clean'):
            self.evaluate(())
        self.assertEqual(self.calls, [1])
        self.assertEqual(self.env['state']['calls'], 1)
        self.assertIn('Live clean', self.writes[-1]['last_error']['error'])
        self.assertFalse((self.env['folder']/'queries.jsonl').exists())

    def test_eta_still_uses_legacy_loss_and_legacy_log_schema(self):
        self.env.update(use_connectivity=False, objective='eta',
                        find_best_matching_boundary=lambda points, *args, **kwargs: points[0],
                        outward_inward_loss_interpolated=lambda *args: np.float64(-3.25))
        loss, _ = self.evaluate(((0, .4),))
        self.assertEqual(loss, -3.25)
        row = json.loads((self.env['folder']/'queries.jsonl').read_text())
        self.assertEqual(row['status'], 'matched_boundary')
        self.assertNotIn('connectivity', row)
        self.assertNotIn('loss_version', row)


if __name__ == '__main__':
    unittest.main()
