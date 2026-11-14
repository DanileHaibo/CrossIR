import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from attack_toolkit.src.search.rsa_connectivity import (
    VERSION, ClearanceGrid, ConnectivityObjective, arrays_from_vectors, boundary_obstacles)
from attack_toolkit.src.search.rsa_connectivity_inputs import (
    file_sha256, guard_output, prepare_reference)


REPO = Path(__file__).resolve().parents[1]


def road_vectors():
    return [dict(pts=[[x, 0.], [x, 6.]], type=2, confidence_level=.9)
            for x in (-3., 3.)]


class ConnectivityTests(unittest.TestCase):
    def setUp(self):
        self.grid = ClearanceGrid(step=.5, roi=(-3., 3., 0., 6.))

    def test_accelerated_whole_edges_match_exhaustive_distances(self):
        rng = np.random.RandomState(17)
        for points in (rng.uniform([-5, -2], [5, 8], (47, 2)),
                       np.array([[1000., 1000.], [1000., 1000.]]),
                       np.array([[.25, 2.], [0., 0.]])):
            ego, actual = self.grid.edge_clearances(points)
            expected = []
            for a, b in zip(self.grid.u, self.grid.v):
                delta = points-a
                v = b-a
                t = np.clip((delta*v).sum(axis=1)/np.dot(v, v), 0, 1)
                expected.append(np.linalg.norm(delta-t[:, None]*v, axis=1).min())
            np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
            self.assertAlmostEqual(ego, np.linalg.norm(points, axis=1).min())

    def test_obstacle_between_vertices_cannot_be_skipped(self):
        a, b = np.array([0., 2.]), np.array([.5, 2.])
        edge = np.flatnonzero(np.all(self.grid.u == a, axis=1) &
                              np.all(self.grid.v == b, axis=1))[0]
        _, weights = self.grid.edge_clearances(np.array([[.25, 2.]]))
        self.assertEqual(weights[edge], 0.)

    def test_bottleneck_scores_remain_continuous_below_vehicle_radius(self):
        regions = self.grid.goal_regions([[0., 6.]])
        scores = []
        for gap in (.4, .8):
            x = np.r_[np.linspace(-3, -gap, 30), np.linspace(gap, 3, 30)]
            capacities, _ = self.grid.capacities(np.c_[x, np.full(len(x), 3.)], regions)
            self.assertAlmostEqual(capacities[0], gap)
            scores.append(capacities[0]/(1+capacities[0]))
        self.assertTrue(0 < scores[0] < scores[1] < .5)

    def test_fixed_clean_goals_and_minimum_without_main_road_protection(self):
        arrays = arrays_from_vectors(road_vectors())
        context = ConnectivityObjective(self.grid, [[0, 1], [0, 6]], [True, True], arrays)
        wall = dict(pts=[[-3., 4.], [3., 4.]], type=2, confidence_level=.95)
        attacked = context.score(arrays_from_vectors(road_vectors()+[wall]))
        self.assertEqual(attacked['selected_goal'], 1)
        self.assertEqual(context.eligible, [0, 1])
        self.assertLess(attacked['loss'], .5)
        excluded = ConnectivityObjective(self.grid, [[0, 1], [0, 6]], [True, False], arrays)
        self.assertGreater(excluded.score(arrays_from_vectors(road_vectors()+[wall]))['loss'], .5)
        both = ConnectivityObjective(self.grid, [[-1, 6], [1, 6]], [True, True], arrays)
        self.assertLess(both.score(arrays_from_vectors(road_vectors()+[wall]))['loss'], .5)

    def test_empty_map_is_open_not_attack_success(self):
        context = ConnectivityObjective(self.grid, [[0, 6]], [True], arrays_from_vectors(road_vectors()))
        result = context.score(arrays_from_vectors([]))
        self.assertEqual(result['loss'], 1.)
        self.assertEqual(result['status'], 'open_map')
        self.assertEqual(result['goal_clearances'], [None])

    def test_no_applicable_goal_and_invalid_maps_fail_explicitly(self):
        arrays = arrays_from_vectors(road_vectors())
        with self.assertRaisesRegex(ValueError, 'not applicable'):
            ConnectivityObjective(self.grid, [[0, 6]], [False], arrays)
        with self.assertRaises(ValueError):
            self.grid.goal_regions([[100., 100.]])
        with self.assertRaises(ValueError):
            boundary_obstacles([[[0., 1.], [float('nan'), 2.]]], [.9], [2])

    def test_changed_live_clean_map_is_rejected(self):
        context = ConnectivityObjective(self.grid, [[0, 6]], [True], arrays_from_vectors(road_vectors()))
        context.score(arrays_from_vectors(road_vectors()), verify_clean=True)
        changed = road_vectors()
        changed[0]['pts'][0][0] += .1
        with self.assertRaisesRegex(ValueError, 'Live clean'):
            context.score(arrays_from_vectors(changed), verify_clean=True)

    def test_filtering_preserves_legacy_nms_last_item_and_ego_mask(self):
        base = dict(pts=[[3., 0.], [3., 6.]], type=2, confidence_level=.9)
        # Legacy NMS keeps the final remaining line, even when it overlaps.
        self.assertEqual(len(boundary_obstacles(*arrays_from_vectors([base, base]))), 100)
        self.assertEqual(len(boundary_obstacles(*arrays_from_vectors([base, base, base]))), 50)
        ignored = dict(base, type=1)
        below = dict(base, confidence_level=.3)
        self.assertEqual(len(boundary_obstacles(*arrays_from_vectors([base, ignored, below]))), 50)
        inside = dict(pts=[[0., 0.], [0., 2.]], type=2, confidence_level=.9)
        self.assertEqual(len(boundary_obstacles(*arrays_from_vectors([inside]))), 0)


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.reference, self.goals = self.root/'reference', self.root/'goals'
        self.tokens = ['frame_a']
        self.plan = self.reference/'q100/results/planning'
        self.clean = self.reference/'results/map/clean/pts_bbox/nuscmap_results.json'
        self.goal_file = self.goals/'frame_a.json'
        self.trajectory_file = self.plan/'clean/frame_a.json'
        self.write(self.clean, dict(results=[dict(sample_token='frame_a', vectors=road_vectors())]))
        self.write(self.goal_file, [[0., 6., 0.]])
        self.write(self.trajectory_file, [[[0., 0., 0.], [0., 6., 0.]]])
        self.write(self.reference/'search_manifest.json', dict(tokens=self.tokens,
                   checkpoint_sha256='checkpoint', infos_sha256='infos', annotations_sha256='annotations'))
        self.manifest = dict(schema=1, tokens=self.tokens, clean=file_sha256(self.clean),
                             goals={'frame_a': file_sha256(self.goal_file)},
                             trajectories={'clean': {'frame_a': file_sha256(self.trajectory_file)}},
                             planner={'attack_toolkit/configs/HybridAStar.yaml':
                                      file_sha256(REPO/'attack_toolkit/configs/HybridAStar.yaml')})
        self.write(self.plan/'validated_cache_manifest.json', self.manifest)

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def prepare(self, **kwargs):
        return prepare_reference(self.reference, self.tokens, self.goals, **kwargs)

    def test_reference_requires_exact_clean_cache_and_model(self):
        contexts, spec = self.prepare(expected_fingerprints={'checkpoint_sha256': 'checkpoint'})
        self.assertEqual(contexts['frame_a'].eligible, [0])
        self.assertEqual(spec['protocol']['version'], VERSION)
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            self.prepare(expected_fingerprints={'checkpoint_sha256': 'other'})
        self.clean.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'clean prediction'):
            self.prepare()

    def test_changed_goals_and_trajectories_cannot_be_reused(self):
        self.write(self.goal_file, [[1., 6., 0.]])
        with self.assertRaisesRegex(ValueError, 'Goals differ'):
            self.prepare()
        self.write(self.goal_file, [[0., 6., 0.]])
        self.write(self.trajectory_file, [[]])
        with self.assertRaisesRegex(ValueError, 'trajectory cache changed'):
            self.prepare()

    def test_legacy_or_unmanifested_output_is_rejected_without_writes(self):
        out = self.root/'output'
        self.write(out/'search_manifest.json', dict(objective='rsa'))
        before = (out/'search_manifest.json').read_bytes()
        with self.assertRaisesRegex(ValueError, 'another RSA loss'):
            guard_output(out)
        self.assertEqual(before, (out/'search_manifest.json').read_bytes())
        (out/'search_manifest.json').unlink()
        state = out/'search/frame_a/state.pt'
        state.parent.mkdir(parents=True)
        state.write_bytes(b'historical state')
        with self.assertRaisesRegex(ValueError, 'no loss manifest'):
            guard_output(out)


if __name__ == '__main__':
    unittest.main()
