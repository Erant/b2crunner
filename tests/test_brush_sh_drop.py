"""SH dropout (`--sh-drop`) on the brush step's argv: off by default in the step, on every
invocation when set, and dropped with a warning when the trainer has no such
flag (an image whose b2ctrain predates it must still train)."""

from __future__ import annotations

import unittest
from unittest import mock

from pipeline.registry import get_step_class

import pipeline.steps  # noqa: F401
from pipeline.steps import brush as brush_module

from .test_brush_evidence import TestBrushEvidenceArgv


class TestBrushShDropArgv(TestBrushEvidenceArgv):
    def test_off_by_default(self):
        self.assertEqual(get_step_class("brush").declared_params()["sh_drop"].default, 0.0)
        self.assertNotIn("--sh-drop", self._argv())

    def test_passed_when_the_trainer_has_it(self):
        with mock.patch.object(brush_module, "_trainer_help", lambda path: "--align-iters --sh-drop"):
            argv = self._argv(sh_drop=0.3)
        self.assertEqual(argv.count("--sh-drop"), 1)
        self.assertEqual(float(argv[argv.index("--sh-drop") + 1]), 0.3)

    def test_an_older_trainer_trains_without_it(self):
        with mock.patch.object(brush_module, "_trainer_help", lambda path: "--align-iters"), \
                self.assertLogs(brush_module.logger, "WARNING") as logs:
            argv = self._argv(sh_drop=0.3)
        self.assertNotIn("--sh-drop", argv)
        self.assertIn("--sh-drop", "\n".join(logs.output))


if __name__ == "__main__":
    unittest.main()
