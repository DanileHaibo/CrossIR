import unittest
import numpy as np
from attack_toolkit.src.search.shared_gp import SharedGP, canonical, features, ei, nondominated, charge_query


class SearchTests(unittest.TestCase):
    def test_permutation_and_off(self):
        self.assertEqual(canonical([(1,.3),(0,.5)]), canonical([(0,.5),(1,.3)]))
        self.assertFalse(np.array_equal(features([]),features([(0,0)])))
        self.assertEqual(features([(0,.2)]).shape,(9,))

    def test_ei(self):
        self.assertTrue(np.all(ei(np.array([0.,1.]),np.ones(2),.5)>=0))
        self.assertGreater(ei(np.array([0.]),np.ones(1),.5)[0],ei(np.array([1.]),np.ones(1),.5)[0])

    def test_archive(self):
        rows=[dict(k=1,loss=2),dict(k=2,loss=3),dict(k=3,loss=1)]
        self.assertEqual(nondominated(rows),[rows[0],rows[2]])

    def test_budget(self):
        calls = charge_query(0,400)  # clean
        checkpoints = []
        for _ in range(399):
            calls = charge_query(calls,400)
            if calls in (100,200,400):
                checkpoints.append(calls)
        self.assertEqual(checkpoints,[100,200,400])
        with self.assertRaises(RuntimeError):
            charge_query(calls,400)

    def test_shared_search(self):
        opt=SharedGP(lambda p: True,seed=7,candidates_per_allocation=2)
        opt.ref=3
        for q in range(1,42):
            p=opt.ask()
            opt.tell(p,sum((s-.4)**2 for _,s in p)-len(p)*.1,q)
        self.assertEqual(len(opt.records),41)
        self.assertEqual(len(opt.seen),41)
        self.assertEqual(opt.gp.X_train_.shape[1],9)
        self.assertEqual(opt.gp.X_train_.shape[0],40)
        self.assertEqual([sum(r['k']==k for r in opt.records[:36]) for k in (1,2,3)],[12,12,12])
        self.assertLessEqual(opt.best()['k'],3)
        with self.assertRaises(ValueError):
            opt.tell(opt.records[0]['points'],0,42)

    def test_impossible_allocation_preserves_random_state(self):
        old=SharedGP(lambda p: False,seed=19)
        fast=SharedGP(lambda p: False,seed=19,boundary_lengths=(1.,4.4),min_spacing=3.,
                      boundary_diameter_bounds=(1.,2.))
        old.rng.normal();fast.rng.normal()  # Also preserve the cached Gaussian variate.
        for allocation in old.allocations:
            self.assertIsNone(old.sample(allocation))
            self.assertIsNone(fast.sample(allocation))
            a,b=old.rng.get_state(),fast.rng.get_state()
            self.assertEqual(a[0],b[0]);np.testing.assert_array_equal(a[1],b[1])
            self.assertEqual(a[2:],b[2:])

    def test_fast_rejection_preserves_complete_proposals(self):
        feasible=lambda p: sum(b==1 for b,_ in p)<2
        old=SharedGP(feasible,seed=5,candidates_per_allocation=2)
        fast=SharedGP(feasible,seed=5,candidates_per_allocation=2,
                      boundary_lengths=(20.,4.4),min_spacing=3.,boundary_diameter_bounds=(20.,2.))
        old.ref=fast.ref=3.
        for query in range(1,40):
            a,b=old.ask(),fast.ask()
            self.assertEqual(a,b)
            loss=sum((s-.4)**2 for _,s in a)-len(a)*.1
            old.tell(a,loss,query);fast.tell(b,loss,query)


if __name__=='__main__':
    unittest.main()
