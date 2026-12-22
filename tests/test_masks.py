"""pipeline/masks.py: `defringe`, the edge-colour extension of a training frame."""

import unittest

import numpy as np

from pipeline.masks import defringe


def _disc(size=120, radius=40.0, rim=3.0):
    """A dark disc on grey with a bright rim on its outline, and its soft matte."""
    yy, xx = np.mgrid[0:size, 0:size]
    r = np.hypot(yy - size / 2, xx - size / 2)
    image = np.full((size, size, 3), 120, np.uint8)
    image[r < radius] = 40
    image[np.abs(r - radius) < rim] = 230
    mask = np.clip((radius - r) / 4.0 + 0.5, 0.0, 1.0).astype(np.float32)
    return image, mask, r


class TestDefringe(unittest.TestCase):
    def test_the_rim_takes_the_inside_colour_and_nothing_else_moves(self):
        image, mask, r = _disc()
        out = defringe(image, mask, core_px=6, reach_px=8)
        self.assertIsNot(out, image)
        band = (r > 40 - 5) & (r < 40 + 7)
        self.assertTrue((image[band] == 230).any())
        self.assertTrue((out[band] == 40).all())            # rim gone, in and just out of the matte
        deep = r < 40 - 8
        far = r > 40 + 10
        np.testing.assert_array_equal(out[deep], image[deep])
        np.testing.assert_array_equal(out[far], image[far])

    def test_alpha_rides_along_untouched(self):
        image, mask, _r = _disc()
        rgba = np.dstack([image, (mask * 255).astype(np.uint8)])
        out = defringe(rgba, mask, core_px=6)
        np.testing.assert_array_equal(out[..., 3], rgba[..., 3])
        self.assertFalse(np.array_equal(out[..., :3], rgba[..., :3]))

    def test_a_part_thinner_than_the_core_keeps_its_own_colour(self):
        # A wide dark block with a thin bright bar ("finger") sticking out of
        # it: the bar has no pixel `core_px` deep, and must not be painted
        # with the block's colour.
        image = np.full((100, 160, 3), 120, np.uint8)
        mask = np.zeros((100, 160), np.float32)
        image[20:80, 10:70] = 40
        mask[20:80, 10:70] = 1.0
        image[47:53, 70:150] = 200
        mask[47:53, 70:150] = 1.0
        out = defringe(image, mask, core_px=6)
        np.testing.assert_array_equal(out[47:53, 90:150], image[47:53, 90:150])

    def test_off_and_degenerate_inputs_return_the_image_itself(self):
        image, mask, _r = _disc()
        self.assertIs(defringe(image, mask, core_px=0), image)
        self.assertIs(defringe(image, np.zeros_like(mask), core_px=6), image)
        self.assertIs(defringe(image, np.ones_like(mask), core_px=6), image)
        self.assertIs(defringe(image, (_disc(radius=3.0)[1]), core_px=6), image)   # nothing 6 px deep

    def test_uint8_masks_are_read_like_float_ones(self):
        image, mask, _r = _disc()
        np.testing.assert_array_equal(defringe(image, mask, core_px=6),
                                      defringe(image, (mask * 255).astype(np.uint8), core_px=6))


if __name__ == "__main__":
    unittest.main()
