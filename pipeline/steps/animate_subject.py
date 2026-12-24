"""animate_subject: a video's motion on a rigged subject, as a clip beside the subject file.

b2crig does it (its tools/animate_subject.py: the motion, the face, the clip); this step runs it on what
steps/video_motion.py measured and places the result. The clip is written into the subject's own `ply/`, where the
viewer lists it with the subject, and linked into this run's `clip/`, where the Results tab packages it.
`clip/../animation.json` says which subject, clip and report belong to the run, for the Animate tab.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict

from ..registry import register_step
from ..step import REQUIRED, Param, Step
from ..subjects import CLIP_SUFFIX, clip_name, has_face
from .rig_subject import b2crig_dir, b2crig_python, face_env

logger = logging.getLogger(__name__)

ENTRY = Path("tools") / "animate_subject.py"
RECORD = "animation.json"


@register_step("animate_subject")
class AnimateSubjectStep(Step):
    """A clip of the video's motion for a rigged subject.

    inputs:  {"video_dir": what video_body_fit filled}
    outputs: {"clip_path": the clip beside the subject file}
    """

    PARAMS = (
        Param("subject", str, REQUIRED, "The rigged subject file"),
        Param("output_dir", str, REQUIRED, "This run's clip directory"),
        Param("name", str, "", "The clip's name; one the subject already has gets a number"),
        Param("face", bool, True, "Follow the face too, on a subject with a rigged face"),
        Param("keep_frames", bool, False, "Keep the video's frames (about 1 GB per 10 s)", advanced=True),
        Param("b2crig_dir", str, "", "The b2crig checkout (as rig_subject's)", advanced=True),
        Param("python", str, "", "The interpreter that runs b2crig (as rig_subject's)", advanced=True),
    )

    def run(self, inputs: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        from ..proc import stream_command

        root = b2crig_dir(params["b2crig_dir"], ENTRY)
        if root is None:
            raise RuntimeError("animate_subject: no b2crig checkout with tools/animate_subject.py")
        subject, video, out = Path(params["subject"]), Path(inputs["video_dir"]), Path(params["output_dir"])
        if not subject.is_file():
            raise FileNotFoundError(f"the subject file is gone: {subject}")
        name = clip_name(params["name"] or "video", subject.parent)
        out.mkdir(parents=True, exist_ok=True)
        # Beside its destination: the same filesystem, so the move and the link below are instant and whole.
        work = Path(tempfile.mkdtemp(prefix=".animate_", dir=subject.parent))
        try:
            made = work / f"{name}{CLIP_SUFFIX}"
            cmd = [b2crig_python(root, params["python"]), str(root / ENTRY), str(subject), str(video.resolve()), str(made),
                   "--name", name]
            if not params["face"]:
                cmd += ["--no-face"]
            env = face_env() if params["face"] and has_face(subject) else dict(os.environ)
            tail = stream_command(cmd, "b2crig", cwd=str(root), throttle=False, env=env)
            clip = subject.parent / made.name
            os.replace(made, clip)
        finally:
            shutil.rmtree(work, ignore_errors=True)
        try:
            (out / clip.name).unlink(missing_ok=True)
            os.link(clip, out / clip.name)
        except OSError:   # another filesystem
            shutil.copy(clip, out / clip.name)
        report = next((json.loads(line) for line in reversed(tail) if line.startswith("{")), {})
        (out.parent / RECORD).write_text(json.dumps({"subject": str(subject), "clip": str(clip), "name": name, "report": report}, indent=1))
        if report.get("face", {}).get("error"):
            logger.warning("animate_subject: the face could not be followed in this video, only the body moves: %s",
                           report["face"]["error"])
        if not params["keep_frames"]:
            shutil.rmtree(video / "frames", ignore_errors=True)
        logger.info("animate_subject: %s (%.0f MB, %s frames, %ss)", clip, clip.stat().st_size / 1e6, report.get("frames"),
                    report.get("seconds"))
        return {"clip_path": str(clip)}
