"""`NearestCache` (pipeline/steps/body_refit.py) answers exactly what a full
search answers, while the vertices move, and without searching every time."""

from __future__ import annotations

import unittest

try:
    import torch
except ImportError:  # the light venv; the image has it
    torch = None

from pipeline.steps.body_refit import NearestCache


@unittest.skipIf(torch is None, "needs torch")
class TestNearestCache(unittest.TestCase):
    def _walk(self, k=16, k_points=48, step=0.001):
        gen = torch.Generator().manual_seed(0)
        points = torch.randn(4000, 3, generator=gen)
        points = points / points.norm(dim=1, keepdim=True) * 1.02
        verts = torch.randn(700, 3, generator=gen)
        verts = verts / verts.norm(dim=1, keepdim=True)
        drift = torch.randn(700, 3, generator=gen) * step
        cache = NearestCache(points, k=k, k_points=k_points, chunk=512)
        for it in range(30):
            v = verts + drift * it
            subset = torch.randperm(len(points), generator=gen)[:2000]
            nn, dmin, arg = cache.query(subset, v)
            d = torch.cdist(points[subset].double(), v.double())
            self.assertTrue(torch.equal(nn, d.argmin(1)))
            self.assertTrue(torch.equal(arg, d.argmin(0)))
            self.assertLess(float((dmin - d.min(0).values).abs().max()), 1e-6)
        return cache

    def test_same_answer_as_the_full_search_while_moving(self):
        self.assertLess(self._walk().rebuilds, 15)

    def test_lists_too_short_to_prove_anything_still_answer_right(self):
        self._walk(k=2, k_points=2, step=0.01)

    def test_k_larger_than_the_sets(self):
        points, verts = torch.rand(20, 3), torch.rand(10, 3)
        nn, dmin, arg = NearestCache(points).query(torch.arange(20), verts)
        d = torch.cdist(points, verts)
        self.assertTrue(torch.equal(nn, d.argmin(1)))
        self.assertTrue(torch.equal(arg, d.argmin(0)))


if __name__ == "__main__":
    unittest.main()
