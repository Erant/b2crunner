"""The Animate tab's run: the video steps, b2crig's call (a stand-in), the submission and the tab's texts."""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

import pipeline.steps  # noqa: F401
from pipeline import animate_ui as UI
from pipeline import runs as R
from pipeline import subjects as SJ
from pipeline.cli import image_workflows, resolve_workflow
from pipeline.run_state import RunState
from pipeline.steps import video_motion as VM
from pipeline.workflow import WorkflowSpec
from tests.helpers import run_step

FAKE = r'''
import json, sys
from pathlib import Path
subject, video, out = map(Path, sys.argv[1:4])
if (video / "FAIL").exists(): sys.exit(3)
out.write_text(json.dumps(sys.argv[4:]))
print(json.dumps({"frames": 5, "seconds": 1.0, "face": {"error": "ValueError: no face"}}))
'''


def write_glb(path: Path, layers=("body",), rigged=True, body_index=True, sections=()):
    prims = [{"attributes": {"POSITION": 0}}] + [
        {"attributes": {"POSITION": 0, **({"_B2CRIG_BODY_INDEX": 1} if body_index else {})}} for _ in layers[1:]]
    doc = {"asset": {"version": "2.0"}, "nodes": [{"mesh": 0}], "meshes": [{"primitives": prims}],
           "extensions": {SJ.RIG: {"cageNode": 0, "layers": [{"name": n} for n in layers]},
                          **{s: {"layer": "hair"} for s in sections}} if rigged else {}}
    body = json.dumps(doc).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<4sIIII", b"glTF", 2, 20 + len(body), len(body), 0x4E4F534A) + body)


def video_file(path: Path, seconds=1.0, fps=60, size="320x240"):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=duration={seconds}:size={size}:rate={fps}",
                    "-pix_fmt", "yuv420p", str(path)], check=True)


class Tmp(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.tmp = Path(t.name)


class VideoStepTests(Tmp):
    def test_frames_are_thinned_and_cut(self):
        video_file(self.tmp / "v.mp4", 2.0)
        out = Path(run_step("video_frames", {}, {"video": str(self.tmp / "v.mp4"), "directory": str(self.tmp / "o"),
                                                 "start": 0.5, "seconds": 1.0, "max_side": 160})["video_dir"])
        frames, meta = VM.frame_files(out), json.loads((out / VM.META).read_text())
        self.assertAlmostEqual(len(frames), 30, delta=1)
        self.assertEqual((meta["fps"], meta["width"], meta["height"]), (30.0, 160, 120))
        self.assertTrue((out / VM.PREVIEW).stat().st_size > 0)

    def test_small_frames_are_not_enlarged_and_a_slow_video_keeps_its_rate(self):
        video_file(self.tmp / "v.mp4", 1.0, "24000/1001")
        run_step("video_frames", {}, {"video": str(self.tmp / "v.mp4"), "directory": str(self.tmp / "o")})
        meta = json.loads((self.tmp / "o" / VM.META).read_text())
        self.assertAlmostEqual(meta["fps"], 24000 / 1001, places=6)
        self.assertEqual(meta["width"], 320)

    def test_what_is_not_a_video_says_so(self):
        (self.tmp / "v.mp4").write_text("no")
        with self.assertRaisesRegex(ValueError, "not a video"):
            VM.probe(self.tmp / "v.mp4")

    def test_the_person_is_the_largest_region_with_its_pieces(self):
        lab = np.zeros((400, 300), np.uint8)
        lab[100:300, 100:160] = 5
        lab[150:170, 165:185] = 7     # a hand cut off by a prop
        lab[10:30, 270:290] = 3       # someone far behind
        self.assertEqual(VM.person_box(lab).tolist(), [100, 100, 185, 300])
        self.assertIsNone(VM.person_box(np.zeros_like(lab)))

    def test_the_person_followed_stays_the_same_one(self):
        lab = np.zeros((400, 600), np.uint8)
        lab[100:300, 50:110] = 5
        lab[80:320, 450:530] = 5
        self.assertEqual(VM.person_box(lab, np.array([45, 100, 105, 300.]))[0], 50)

    def test_missing_boxes_are_filled_and_an_empty_video_is_refused(self):
        a, b = np.array([0, 0, 10, 10.]), np.array([20, 0, 30, 10.])
        self.assertEqual(VM.fill_boxes([None, a, None, b])[:, 0].tolist(), [0, 0, 10, 20])
        with self.assertRaisesRegex(ValueError, "1 of the video's 4"):
            VM.fill_boxes([a, None, None, None])


class LensModelTests(unittest.TestCase):
    def test_the_cached_file_is_used_without_asking_the_hub(self):
        from pipeline.steps.sam3d_body import cached_model_pt

        with mock.patch("huggingface_hub.hf_hub_download", return_value="/c/model.pt") as ask:
            self.assertEqual(cached_model_pt("a/b"), "/c/model.pt")
        self.assertTrue(ask.call_args.kwargs["local_files_only"])
        with mock.patch("huggingface_hub.hf_hub_download", side_effect=OSError):
            self.assertEqual(cached_model_pt("a/b"), "a/b")

    def test_a_copy_cached_before_the_repo_moved_still_serves_the_default(self):
        from pipeline import models
        from pipeline.steps.sam3d_body import DEFAULT_FOV_CHECKPOINT_REPO as NEW, OLD_FOV_CHECKPOINT_REPO as OLD
        from pipeline.steps.sam3d_body import cached_model_pt

        def only_old(repo, name, local_files_only):
            if repo != OLD:
                raise OSError(repo)
            return "/c/old/model.pt"

        with mock.patch("huggingface_hub.hf_hub_download", side_effect=only_old):
            self.assertEqual(cached_model_pt(NEW), "/c/old/model.pt")
            self.assertEqual(cached_model_pt("a/b"), "a/b")
            self.assertTrue(models._probe_moge())
        with mock.patch("huggingface_hub.hf_hub_download", side_effect=OSError):
            self.assertFalse(models._probe_moge())


class AnimateStepTests(Tmp):
    def setUp(self):
        super().setUp()
        (self.tmp / "b2crig" / "tools").mkdir(parents=True)
        (self.tmp / "b2crig" / "tools" / "animate_subject.py").write_text(FAKE)
        self.subject = self.tmp / "run" / "ply" / "scene.glb"
        write_glb(self.subject)
        self.video = self.tmp / "anim" / "video"
        (self.video / "frames").mkdir(parents=True)

    def animate(self, **extra):
        with mock.patch("pipeline.steps.animate_subject.face_env", return_value=dict(os.environ)):
            return Path(run_step("animate_subject", {"video_dir": str(self.video)}, {
                "subject": str(self.subject), "output_dir": str(self.tmp / "anim" / "clip"), "name": "my dance",
                "b2crig_dir": str(self.tmp / "b2crig"), "python": sys.executable, **extra})["clip_path"])

    def test_the_clip_lands_beside_the_subject_and_in_the_run(self):
        clip = self.animate()
        self.assertEqual(clip, self.subject.parent / "my-dance.clip.glb")
        self.assertTrue(clip.samefile(self.tmp / "anim" / "clip" / clip.name))
        self.assertEqual(sorted(p.name for p in self.subject.parent.iterdir()), ["my-dance.clip.glb", "scene.glb"])
        self.assertEqual(json.loads(clip.read_text()), ["--name", "my-dance"])
        self.assertFalse((self.video / "frames").exists())
        self.assertEqual(json.loads((self.tmp / "anim" / "animation.json").read_text())["name"], "my-dance")

    def test_a_second_clip_does_not_replace_the_first(self):
        self.animate()
        self.assertEqual(self.animate().name, "my-dance-2.clip.glb")

    def test_the_face_switch_reaches_b2crig(self):
        self.assertIn("--no-face", json.loads(self.animate(face=False).read_text()))

    def test_a_failure_leaves_nothing_beside_the_subject(self):
        (self.video / "FAIL").write_text("")
        with self.assertRaises(Exception):
            self.animate()
        self.assertEqual([p.name for p in self.subject.parent.iterdir()], ["scene.glb"])


class SubjectTests(Tmp):
    def state(self, name, **kw):
        write_glb(self.tmp / name / "ply" / "scene.glb", **kw)
        return RunState(name=name, status="done", output_dir=self.tmp / name)

    def test_which_subjects_can_be_animated(self):
        plain, face = self.state("plain", layers=("body", "hair")), self.state("face", layers=("body", "lip_upper"))
        old, unrigged = self.state("old", layers=("body", "hair"), body_index=False), self.state("no", rigged=False)
        shell = self.state("shell", layers=("body", "hair"), body_index=False, sections=(SJ.HAIR,))
        got = {s.run: s for s in SJ.rigged_subjects([plain, face, old, unrigged, shell])}
        self.assertEqual(sorted(got), ["face", "old", "plain", "shell"])
        for name in ("plain", "shell"):
            self.assertEqual((got[name].problem, got[name].face), ("", False))
        self.assertIn("rig data", got["face"].problem)
        self.assertIn("rig data", got["old"].problem)
        got = SJ.rigged_subjects([self.state("face", layers=("body", "lip_upper"), sections=(SJ.FACE, SJ.HAIR))])[0]
        self.assertEqual((got.problem, got.face), ("", True))
        self.assertEqual(UI.subject_choices([got]), [("face · face", "face")])

    def test_submission(self):
        state, sent = self.state("plain"), []
        scheduler = mock.Mock(submit=sent.append)
        video_file(self.tmp / "my dance.mp4")
        with mock.patch.object(R, "find_run", return_value=state), mock.patch.object(R, "output_dir", return_value=self.tmp), \
                mock.patch.object(R, "upload_dir", return_value=self.tmp):
            go = lambda **s: R.submit_animation(scheduler, str(self.tmp / "my dance.mp4"), "plain", s)
            name = go(seconds=5)
            with self.assertRaisesRegex(R.SubmitError, "past its end"):
                go(start=9)
            with self.assertRaises(R.SubmitError):
                go(output_root="/elsewhere")
            with self.assertRaisesRegex(R.SubmitError, "Not a video"):
                R.submit_animation(scheduler, str(self.tmp / "x.txt"), "plain")
        self.assertEqual(len(sent), 1)
        self.assertTrue(name.startswith("animate-my-dance"))
        self.assertEqual(sent[0].global_overrides["subject"], str(self.tmp / "plain" / "ply" / "scene.glb"))
        self.assertTrue(Path(sent[0].global_overrides["video"]).is_file())


class WorkflowTests(unittest.TestCase):
    def test_it_validates_and_is_not_a_run_tab_pipeline(self):
        spec = WorkflowSpec.from_yaml(resolve_workflow("animate"))
        spec.validate()
        self.assertEqual(spec.input, "video")
        self.assertNotIn("animate", [p.stem for p in image_workflows()])
        self.assertEqual([s.id for s in spec.steps], list(UI.STEP_LABELS))

    def test_an_image_submission_of_it_is_refused(self):
        with self.assertRaisesRegex(R.SubmitError, "does not start from an image"):
            R.submit_runs(mock.Mock(), [object()], workflow="animate")

    def test_the_tab_s_texts(self):
        self.assertEqual(UI.progress_text(RunState()), "")
        self.assertIn("Waiting", UI.progress_text(RunState(name="a", status="queued")))
        self.assertIn("boom", UI.progress_text(RunState(name="a", status="failed", message="boom")))
        self.assertIn("Rig splat", UI.subject_note([]))
