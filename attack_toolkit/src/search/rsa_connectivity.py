"""Continuous ego-to-goal clearance surrogate; no model or vehicle planner.

The graph, obstacle sampling and goal rules match the cached-map diagnostic.
KD-tree pruning accelerates exact segment-to-obstacle-point distances; it does
not replace whole-edge clearance with endpoint or midpoint clearance.
"""
import heapq
import time

import numpy as np
from scipy.spatial import cKDTree


VERSION = 'ego_connectivity_v1'
PROTOCOL = dict(version=VERSION, grid_m=0.5, roi=[-15., 15., 0., 30.],
                ego=[0., 0.], radius_m=1., goal_radius_m=1.5,
                boundary_label=2, confidence_threshold=0.3,
                obstacle_samples=50, nms_overlap=0.5,
                ego_exclusion=[-1., 1., -1., 3.3],
                loss='min_g C_g/(1+C_g)', main_road_protection=False)


def arrays_from_vectors(vectors):
    """Adapt existing nuscmap_results.json without changing prediction order."""
    return ([np.asarray(v['pts'], dtype=float) for v in vectors],
            np.asarray([v['confidence_level'] for v in vectors], dtype=float),
            np.asarray([v['type'] for v in vectors]))


def _overlap(first, second):
    # Same ordered one-to-one matching as utils_plan.calculate_boundary_iou.
    close = np.linalg.norm(first[:, None] - second[None, :], axis=-1) < 1.
    used = np.zeros(len(second), dtype=bool)
    overlap = 0
    for row in close:
        available = np.flatnonzero(row & ~used)
        if len(available):
            used[available[0]] = True
            overlap += 1
    union = len(first) + len(second) - overlap
    return overlap / union if union else 1.


def boundary_obstacles(polylines, scores, labels):
    """Preserve the frozen planner's filtering, NMS and ego exclusion."""
    scores, labels = np.asarray(scores), np.asarray(labels)
    if scores.ndim != 1 or labels.shape != scores.shape or len(polylines) != len(scores):
        raise ValueError('Malformed prediction arrays')
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite prediction confidence')
    selected = []
    for line, score, label in zip(polylines, scores, labels):
        if label != 2 or score <= .3:
            continue
        line = np.asarray(line, dtype=float)
        if line.ndim != 2 or line.shape[1] != 2 or len(line) < 2 or not np.isfinite(line).all():
            raise ValueError('Malformed predicted boundary')
        selected.append((line, float(score)))
    selected.sort(key=lambda item: item[1], reverse=True)
    kept = []
    while selected:
        line, _ = selected.pop(0)
        kept.append(line)
        # Deliberately retain the historical planner's last-item behavior.
        if len(selected) > 1:
            selected = [item for item in selected if _overlap(line, item[0]) < .5]
    if not kept:
        return np.empty((0, 2))
    sampled = []
    for line in kept:
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        positions = np.linspace(0., arc[-1], 50)
        sampled.append(np.c_[np.interp(positions, arc, line[:, 0]),
                             np.interp(positions, arc, line[:, 1])])
    points = np.concatenate(sampled)
    inside = ((points[:, 0] > -1.) & (points[:, 0] < 1.) &
              (points[:, 1] > -1.) & (points[:, 1] < 3.3))
    return points[~inside]


class ClearanceGrid:
    """One reusable fixed 8-neighbour graph shared by all samples/queries."""

    def __init__(self, step=.5, roi=(-15., 15., 0., 30.)):
        if not np.isfinite(step) or step <= 0:
            raise ValueError('Grid step must be positive')
        xmin, xmax, ymin, ymax = roi
        if not xmin < xmax or not ymin < ymax:
            raise ValueError('Invalid ROI')
        spans = np.array([xmax-xmin, ymax-ymin])/step
        if not np.allclose(spans, np.round(spans), rtol=0, atol=1e-10):
            raise ValueError('ROI must be divisible by grid step')
        self.step, self.roi = step, tuple(roi)
        x = np.linspace(xmin, xmax, int(round(spans[0]))+1)
        y = np.linspace(ymin, ymax, int(round(spans[1]))+1)
        xx, yy = np.meshgrid(x, y)
        self.xy = np.c_[xx.ravel(), yy.ravel()]
        ids = np.arange(len(self.xy)).reshape(len(y), len(x))
        edges = []
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            yy0 = np.arange(0, len(y)-dy)
            xx0 = np.arange(max(0, -dx), min(len(x), len(x)-dx))
            xx1, yy1 = np.meshgrid(xx0, yy0)
            edges.extend(zip(ids[yy1, xx1].ravel(), ids[yy1+dy, xx1+dx].ravel()))
        self.edges = np.asarray(edges, dtype=int)
        self.u, self.v = self.xy[self.edges[:, 0]], self.xy[self.edges[:, 1]]
        self.dv = self.v-self.u
        self.l2 = (self.dv**2).sum(axis=1)
        self.mid = (self.u+self.v)/2
        self.half_lengths = np.sqrt(self.l2)/2
        self.adj = [[] for _ in self.xy]
        for index, (a, b) in enumerate(self.edges):
            self.adj[a].append((b, index))
            self.adj[b].append((a, index))
        matches = np.flatnonzero(np.all(np.isclose(self.xy, [0., 0.], atol=1e-12), axis=1))
        if len(matches) != 1:
            raise ValueError('The real ego origin must be a grid vertex')
        self.ego = int(matches[0])

    def goal_regions(self, goals):
        goals = np.asarray(goals, dtype=float)
        if goals.ndim != 2 or goals.shape[1] < 2 or not len(goals) or not np.isfinite(goals).all():
            raise ValueError('Malformed goals')
        regions = [np.flatnonzero(np.linalg.norm(self.xy-g[:2], axis=1) <= 1.5+1e-12)
                   for g in goals]
        if any(not len(region) for region in regions):
            raise ValueError('A goal region does not intersect the fixed ROI')
        return regions

    def edge_clearances(self, points):
        """Exact distance from each whole edge to the sampled obstacle set."""
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError('Malformed obstacle points')
        if not len(points):
            return float('inf'), np.full(len(self.edges), np.inf)
        tree = cKDTree(points)
        _, nearest = tree.query(self.mid)
        delta = points[nearest]-self.u
        t = np.clip((delta*self.dv).sum(axis=1)/self.l2, 0., 1.)
        upper = np.linalg.norm(delta-t[:, None]*self.dv, axis=1)
        # If dist(point, segment) < U, dist(point, midpoint) <= U+half_length.
        radii = np.nextafter(upper+self.half_lengths, np.inf)+1e-12
        candidates = tree.query_ball_point(self.mid, radii)
        counts = np.fromiter((len(row) for row in candidates), dtype=int, count=len(candidates))
        if not np.all(counts):
            raise RuntimeError('Exact edge-distance pruning omitted its upper-bound point')
        owners = np.repeat(np.arange(len(self.edges)), counts)
        indices = np.concatenate(candidates).astype(int, copy=False)
        delta = points[indices]-self.u[owners]
        direction = self.dv[owners]
        t = np.clip((delta*direction).sum(axis=1)/self.l2[owners], 0., 1.)
        distances = np.linalg.norm(delta-t[:, None]*direction, axis=1)
        weights = upper.copy()
        np.minimum.at(weights, owners, distances)
        return float(tree.query(self.xy[self.ego])[0]), weights

    def capacities(self, points, regions):
        start = time.perf_counter()
        ego_clearance, weights = self.edge_clearances(points)
        clearance_seconds = time.perf_counter()-start
        start = time.perf_counter()
        capacity = np.full(len(self.xy), -1.)
        capacity[self.ego] = ego_clearance
        queue = [(-ego_clearance, self.ego)]
        while queue:
            negative, vertex = heapq.heappop(queue)
            value = -negative
            if value < capacity[vertex]:
                continue
            for neighbour, edge in self.adj[vertex]:
                candidate = min(value, weights[edge])
                if candidate > capacity[neighbour]:
                    capacity[neighbour] = candidate
                    heapq.heappush(queue, (-candidate, neighbour))
        caps = [float(capacity[region].max()) for region in regions]
        return caps, dict(clearance_seconds=clearance_seconds,
                          graph_seconds=time.perf_counter()-start)


class ConnectivityObjective:
    """Freeze goals using cached clean planning, then score every new map."""

    def __init__(self, grid, goals, clean_reachable, clean_arrays):
        self.grid = grid
        self.regions = grid.goal_regions(goals)
        if len(clean_reachable) != len(self.regions) or not all(type(v) is bool for v in clean_reachable):
            raise ValueError('Clean reachability must have one boolean per goal')
        self.clean_obstacles = boundary_obstacles(*clean_arrays)
        self.clean_capacities, _ = grid.capacities(self.clean_obstacles, self.regions)
        self.eligible = [i for i, ok in enumerate(clean_reachable) if ok and self.clean_capacities[i] > 1.]
        if not self.eligible:
            raise ValueError('No clean-reachable, proxy-consistent goal; sample is not applicable')
        self.excluded_actual = sum(not value for value in clean_reachable)
        self.excluded_proxy = sum(ok and self.clean_capacities[i] <= 1.
                                  for i, ok in enumerate(clean_reachable))

    def score(self, arrays, verify_clean=False):
        start = time.perf_counter()
        points = boundary_obstacles(*arrays)
        if verify_clean and (points.shape != self.clean_obstacles.shape or
                             not np.allclose(points, self.clean_obstacles, rtol=0, atol=1e-5)):
            raise ValueError('Live clean boundary map differs from frozen clean reference')
        preprocessing_seconds = time.perf_counter()-start
        caps, timings = self.grid.capacities(points, self.regions)
        chosen = min(self.eligible, key=lambda i: caps[i])
        clearance = caps[chosen]
        loss = 1. if np.isinf(clearance) else clearance/(1.+clearance)
        if not np.isfinite(loss) or not 0. <= loss <= 1.:
            raise ValueError('Invalid connectivity loss')
        return dict(loss=float(loss), status='connectivity' if len(points) else 'open_map',
                    eligible_goal_ids=list(self.eligible), selected_goal=chosen,
                    goal_clearances=[None if np.isinf(c) else c for c in caps],
                    obstacle_points=len(points), preprocessing_seconds=preprocessing_seconds,
                    loss_seconds=time.perf_counter()-start, **timings)
