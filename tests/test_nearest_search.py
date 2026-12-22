"""`NearestSearch` (pipeline/steps/body_refit.py) answers exactly what a full
search answers, however far the vertices are from the points."""

from __future__ import annotations

import unittest

try:
    import torch
except ImportError:  # the light venv; the image has it
    torch = None

from pipeline.steps.body_refit import NearestSearch


@unittest.skipIf(torch is None, "needs torch")
class TestNearestSearch(unittest.TestCase):
    def _check(self, search, points, verts, subset=None):
        nn, dmin, arg = search.query(verts, subset)
        p = points if subset is None else points[subset]
        d = torch.cdist(p.double(), verts.double())
        # Compared by distance: in float32 two neighbours can tie.
        self.assertLess(float((d.gather(1, nn[:, None])[:, 0] - d.amin(1)).abs().max()), 1e-6)
        self.assertLess(float((d.gather(0, arg[None])[0] - d.amin(0)).abs().max()), 1e-6)
        self.assertLess(float((dmin - d.amin(0)).abs().max()), 1e-6)

    def test_same_answer_as_the_full_search(self):
        gen = torch.Generator().manual_seed(0)
        points = torch.randn(4000, 3, generator=gen)
        points = points / points.norm(dim=1, keepdim=True) * 1.02
        verts = torch.randn(700, 3, generator=gen)
        verts = verts / verts.norm(dim=1, keepdim=True)
        search = NearestSearch(points, pairs_per_chunk=500)
        for shift in (0.0, 0.001, 0.07, 0.5):          # one optimiser step can move 7 cm
            moved = verts + shift
            self._check(search, points, moved)
            self._check(search, points, moved, torch.randperm(4000, generator=gen)[:1999])

    def test_two_far_apart_clusters(self):
        """A patch that straddles two limbs has a huge radius, not a wrong answer."""
        gen = torch.Generator().manual_seed(1)
        points = torch.rand(501, 3, generator=gen) * 0.1
        points[200:] += 1.0
        verts = torch.rand(90, 3, generator=gen) * 0.1
        verts[30:] += 1.0
        self._check(NearestSearch(points), points, verts)

    def test_fewer_points_than_a_patch(self):
        gen = torch.Generator().manual_seed(2)
        points, verts = torch.rand(5, 3, generator=gen), torch.rand(3, 3, generator=gen)
        self._check(NearestSearch(points), points, verts)

    def test_coincident_points(self):
        points = torch.zeros(100, 3)
        self._check(NearestSearch(points), points, torch.zeros(4, 3))


if __name__ == "__main__":
    unittest.main()
