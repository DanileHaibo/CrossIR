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


if __name__=='__main__':
    unittest.main()
