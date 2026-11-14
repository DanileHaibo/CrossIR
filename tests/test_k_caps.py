import unittest
import numpy as np
from attack_toolkit.src.search.shared_gp import SharedGP,features


class CapTests(unittest.TestCase):
    def test_all_requested_caps_search_without_exceeding_the_cap(self):
        for cap in (1,2,4):
            opt=SharedGP(lambda p:True,seed=7,max_points=cap,candidates_per_allocation=1)
            opt.ref=3.
            for q in range(1,39):
                points=opt.ask(initial=36)
                self.assertTrue(1<=len(points)<=cap)
                opt.tell(points,sum((s-.4)**2 for _,s in points)-len(points)*.1,q)
            self.assertEqual(opt.gp.X_train_.shape[1],3*cap)
            self.assertEqual([sum(r['k']==k for r in opt.records[:36]) for k in range(1,cap+1)],[36//cap]*cap)
            self.assertEqual(len(opt.allocations),sum(k+1 for k in range(1,cap+1)))

    def test_slots_and_rejected_observations(self):
        p=[(0,.1),(0,.2),(1,.3),(1,.4)]
        self.assertEqual(features(p,4).shape,(12,))
        with self.assertRaises(ValueError):features(p,3)
        opt=SharedGP(lambda p:True,max_points=1)
        with self.assertRaises(ValueError):opt.tell(p,0.,1)
        self.assertEqual(opt.records,[])
        for cap in (0,5):
            with self.assertRaises(ValueError):SharedGP(lambda p:True,max_points=cap)


if __name__=='__main__':unittest.main()
