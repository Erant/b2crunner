"""`defringe_px` on the brush step: the training frames go to the trainer with
their edge colour replaced from inside and their matte exactly as it was;
off (the default) writes them untouched."""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from pipeline.registry import get_step_class

import pipeline.steps  # noqa: F401

from .test_brush_evidence import _inputs
from .test_masks import _disc


class TestBrushDefringe(unittest.TestCase):
    def _run(self, **overrides):
        from body2colmap.camera import Camera

        image, mask, r = _disc()
        inputs = _inputs()
        size = image.shape[0]
        inputs["cameras"] = [
            Camera(focal_length=(100.0, 100.0), image_size=(size, size), principal_point=(size / 2, size / 2),
                   position=np.array([0.0, 0.0, float(i + 1)], dtype=np.float32), rotation=np.eye(3, dtype=np.float32))
            for i in range(2)
        ]
        inputs["images"] = [image.copy(), image.copy()]
        inputs["masks"] = [mask.copy(), mask.copy()]
        step_class = get_step_class("brush")
        step = step_class()
        seen = {}

        def fake_run_brush(cmd, ply_path, colmap_dir=None):
            seen["frame"] = cv2.imread(str(Path(colmap_dir) / "images" / "frame_00001_.png"), cv2.IMREAD_UNCHANGED)
            Path(ply_path).write_text("ply\n")

        step._run_brush = fake_run_brush
        with tempfile.TemporaryDirectory() as tmp:
            step.run(inputs, step_class.resolve_params({"export_dir": tmp, "align_iters": 0, **overrides}))
        return seen["frame"], image, mask, r

    def test_off_by_default(self):
        self.assertEqual(get_step_class("brush").declared_params()["defringe_px"].default, 0)
        frame, image, _mask, _r = self._run()
        np.testing.assert_array_equal(frame[..., :3], image)

    def test_on_replaces_the_rim_and_keeps_the_matte(self):
        frame, image, mask, r = self._run(defringe_px=6)
        band = (r > 35) & (r < 47)
        self.assertTrue((image[band] == 230).any())
        self.assertTrue((frame[..., :3][band] == 40).all())
        np.testing.assert_array_equal(frame[..., 3], np.clip(mask * 255.0, 0, 255).astype(np.uint8))

    def test_negative_is_refused(self):
        with self.assertRaises(ValueError):
            self._run(defringe_px=-1)


if __name__ == "__main__":
    unittest.main()
