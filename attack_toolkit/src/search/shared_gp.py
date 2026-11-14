"""A single scalar GP over canonical, variable-cardinality configurations.

This module has no dependency on the victim model or PyTorch.
"""
import warnings
import numpy as np
from scipy.special import ndtr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel


def charge_query(calls, budget):
    if calls >= budget:
        raise RuntimeError('Model query budget exhausted')
    return calls + 1


def canonical(points):
    return tuple(sorted((int(b), round(float(s), 10)) for b, s in points))


def features(points, max_points=3):
    if len(points)>max_points:
        raise ValueError('Configuration exceeds feature slots')
    x = np.zeros((max_points, 3), dtype=float)
    for i, (b, s) in enumerate(canonical(points)):
        x[i] = (b == 0, b == 1, s)
    return x.ravel()


def nondominated(records):
    return [r for r in records if not any(
        a['k'] <= r['k'] and a['loss'] <= r['loss'] and
        (a['k'] < r['k'] or a['loss'] < r['loss']) for a in records)]


def ei(mu, sd, threshold):
    sd = np.maximum(sd, 1e-12)
    z = (threshold - mu) / sd
    return (threshold - mu) * ndtr(z) + sd * np.exp(-.5*z*z) / np.sqrt(2*np.pi)


class SharedGP:
    def __init__(self, feasible, seed=0, max_points=3, candidates_per_allocation=128,
                 boundary_lengths=None, min_spacing=0., boundary_diameter_bounds=None):
        if not 1 <= max_points <= 4:
            raise ValueError('max_points must be in [1, 4]')
        self.rng = np.random.RandomState(seed)
        self.max_points = max_points
        self.feasible = feasible
        self.pool_size = candidates_per_allocation
        self.allocations = [(t, k-t) for k in range(1, max_points+1) for t in range(k+1)]
        # Consecutive sources on a curve need at least (n-1)*spacing arc length.
        # Its bounding-box diagonal also bounds every pair's separation.
        # A conservative margin avoids rejecting numerical boundary cases.
        self.impossible_allocations = set()
        if boundary_lengths is not None:
            diameters = ([float('inf')]*len(boundary_lengths) if boundary_diameter_bounds is None
                         else boundary_diameter_bounds)
            self.impossible_allocations = {a for a in self.allocations if any(
                n > 1 and (length < (n-1)*min_spacing-1e-9 or diameter < min_spacing-1e-9)
                for n, length, diameter in zip(a, boundary_lengths, diameters))}
        self.records = []
        self.seen = set()
        self.gp = None
        self.ref = None
        self.mean = 0.
        self.scale = 1.

    def sample(self, allocation):
        t, c = allocation
        if allocation in self.impossible_allocations:
            # Exactly the uniform draws of 1000 unsuccessful attempts. Preserve
            # the original proposal stream, including cached Gaussian state.
            self.rng.rand(1000*(t+c))
            return None
        for _ in range(1000):
            p = canonical([(0, s) for s in self.rng.rand(t)] +
                          [(1, s) for s in self.rng.rand(c)])
            if p not in self.seen and self.feasible(p):
                return p
        return None

    def tell(self, points, loss, query):
        if not np.isfinite(loss):
            raise ValueError('Nonfinite loss cannot be added to GP')
        p = canonical(points)
        if not 1<=len(p)<=self.max_points:
            raise ValueError('Observation exceeds configured source cap')
        if p in self.seen:
            raise ValueError('Duplicate observation')
        self.seen.add(p)
        self.records.append(dict(points=p, loss=float(loss), k=len(p), query=int(query)))

    def ask(self, initial=36):
        if len(self.records) < initial:
            n = len(self.records)
            k = n % self.max_points + 1
            group = [a for a in self.allocations if sum(a) == k]
            preferred = group[(n // self.max_points) % len(group)]
            for a in [preferred] + [a for a in self.allocations if a != preferred]:
                p = self.sample(a)
                if p is not None:
                    return p
            raise RuntimeError('No feasible unseen initial configuration')
        X = np.array([features(r['points'],self.max_points) for r in self.records])
        y = np.array([r['loss'] for r in self.records])
        self.mean = float(y.mean())
        self.scale = max(float(y.std()), 1e-6)
        kernel = ConstantKernel(1., (.01, 100.)) * Matern(
            np.ones(3*self.max_points), length_scale_bounds=(.03, 10.), nu=2.5) + WhiteKernel(1e-6, (1e-8, .01))
        refit = self.gp is None or (len(y)-initial) % 10 == 0
        if self.gp is not None:
            kernel = self.gp.kernel_
        self.gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-8,
                    optimizer='fmin_l_bfgs_b' if refit else None, random_state=0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            self.gp.fit(X, (y-self.mean)/self.scale)
        pool = set()
        archive = nondominated(self.records)
        for a in self.allocations:
            for _ in range(self.pool_size):
                p = self.sample(a)
                if p is not None:
                    pool.add(p)
            same = [r for r in archive if sum(b == 0 for b, _ in r['points']) == a[0]
                    and len(r['points']) == sum(a)]
            for _ in range(32 if same else 0):
                r = same[self.rng.randint(len(same))]
                p = canonical([(b, np.clip(s+self.rng.normal(0, .08), 0, 1))
                               for b, s in r['points']])
                if p not in self.seen and self.feasible(p):
                    pool.add(p)
        pool = sorted(pool)
        if not pool:
            raise RuntimeError('No feasible unseen configuration')
        mu, sd = self.gp.predict(np.array([features(p,self.max_points) for p in pool]), return_std=True)
        mu = mu*self.scale+self.mean
        sd = sd*self.scale
        score = np.zeros(len(pool))
        for m in range(1, self.max_points+1):
            incumbent = min([self.ref] + [r['loss'] for r in self.records if r['k'] <= m])
            score += ei(mu, sd, incumbent) * np.array([len(p) <= m for p in pool])
        return pool[int(np.argmax(score))]

    def best(self, max_points=None):
        rows = [r for r in self.records if max_points is None or r['k'] <= max_points]
        if not rows:
            return None
        lo = min(r['loss'] for r in rows)
        return min((r for r in rows if r['loss'] <= lo+1e-6), key=lambda r:(r['k'], r['query']))
