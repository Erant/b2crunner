"""What `animate_subject` needs to know about a video: its frames, where the person is, and their body in each frame.

The three steps share one directory, which is also b2crig's input (its tools/animate_subject.py):

    frames/0000.png ...   video.json {fps, width, height, focal}   video_fit.npz   preview.mp4

One person, a still camera. The person's box comes from Sapiens2's body parts rather than a detector: the image has
it already, and it holds through poses a detector drops.
"""
from __future__ import annotations

import contextlib
import io
import json
import logging
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from ..registry import register_step
from ..step import REQUIRED, Param, Step

logger = logging.getLogger(__name__)

FRAMES, META, BOXES, FIT, PREVIEW = "frames", "video.json", "boxes.npy", "video_fit.npz", "preview.mp4"
MAX_SECONDS = 30.0
LOG_EVERY = 50


def frame_files(video_dir: Path) -> List[Path]:
    return sorted((Path(video_dir) / FRAMES).glob("*.png"))


def probe(video: Path) -> Dict[str, Any]:
    """{"fps": Fraction, "seconds": float} of a file's first video stream."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=avg_frame_rate,r_frame_rate,duration:format=duration", "-of", "json", f"file:{video}"],
        capture_output=True, text=True)
    streams = json.loads(out.stdout or "{}").get("streams") if out.returncode == 0 else None
    if not streams:
        raise ValueError(f"{Path(video).name} is not a video ffmpeg can read")
    rates = [streams[0].get(k, "0/0") for k in ("avg_frame_rate", "r_frame_rate")]
    fps = next((Fraction(r) for r in rates if not r.endswith("/0") and Fraction(r) > 0), None)
    if fps is None:
        raise ValueError(f"{Path(video).name} has no frame rate")
    length = streams[0].get("duration") or json.loads(out.stdout).get("format", {}).get("duration") or 0
    return {"fps": fps, "seconds": float(length)}


@register_step("video_frames")
class VideoFramesStep(Step):
    """A stretch of a video as PNG frames, and an .mp4 of the same stretch to look at beside the result.

    outputs: {"video_dir": the directory}
    """

    PARAMS = (
        Param("video", str, REQUIRED, "The video file"),
        Param("directory", str, REQUIRED, "Where the frames go"),
        Param("start", float, 0.0, "Seconds into the video to begin at", minimum=0.0),
        Param("seconds", float, 0.0, "Length to take; 0 is to the end", minimum=0.0),
        Param("max_fps", float, 30.0, "Faster videos are thinned to this", minimum=1.0, advanced=True),
        Param("max_side", int, 1920, "Larger frames are shrunk to this", minimum=256, advanced=True),
    )

    def run(self, inputs: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        video, out = Path(params["video"]), Path(params["directory"])
        info = probe(video)
        length = min(params["seconds"] or MAX_SECONDS, MAX_SECONDS)
        if info["seconds"] and params["start"] >= info["seconds"]:
            raise ValueError(f"the video is {info['seconds']:.1f} s long: nothing starts at {params['start']:g} s")
        left = info["seconds"] - params["start"] if info["seconds"] else 0
        if left > MAX_SECONDS and not 0 < params["seconds"] <= MAX_SECONDS:
            logger.warning("video_frames: only the first %g s of the %.1f s are used", MAX_SECONDS, left)
        fps = info["fps"] if info["fps"] <= params["max_fps"] else Fraction(params["max_fps"]).limit_denominator(1001)
        shutil.rmtree(out / FRAMES, ignore_errors=True)
        (out / FRAMES).mkdir(parents=True)
        side = params["max_side"]
        shape = f"fps={fps},scale='min({side},iw)':'min({side},ih)':force_original_aspect_ratio=decrease:force_divisible_by=2"
        done = subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-y", "-ss", str(params["start"]), "-i", f"file:{video}",
             "-t", str(length), "-filter_complex", f"[0:v:0]{shape},split[a][b]",
             "-map", "[a]", "-start_number", "0", str(out / FRAMES / "%04d.png"),
             "-map", "[b]", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
             str(out / PREVIEW)], capture_output=True, text=True)
        files = frame_files(out)
        if done.returncode or len(files) < 2:
            raise ValueError(f"{video.name}: ffmpeg took {len(files)} frames from it. {done.stderr.strip()[-400:]}")
        height, width = cv2.imread(str(files[0])).shape[:2]
        (out / META).write_text(json.dumps({"fps": float(fps), "width": width, "height": height}))
        logger.info("video_frames: %d frames of %dx%d at %.3g fps", len(files), width, height, float(fps))
        return {"video_dir": str(out)}


def person_box(labels: np.ndarray, near: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """x0, y0, x1, y1 of the person in a class map: the largest region (`near`: the one that overlaps this box best)
    with the pieces close to it, so that an arm cut off by a prop counts and someone in the background does not."""
    n, _, stats, _ = cv2.connectedComponentsWithStats((labels > 0).astype(np.uint8))
    if n < 2 or stats[1:, cv2.CC_STAT_AREA].max() < 1e-3 * labels.size:
        return None
    x, y, w, h, area = stats[1:].T.astype(float)
    boxes = np.stack([x, y, x + w, y + h], 1)
    score = area.copy()
    if near is not None:
        cover = (np.minimum(boxes[:, 2:], near[2:]) - np.maximum(boxes[:, :2], near[:2])).clip(0).prod(1)
        score = score * (0.05 + cover / np.maximum(w * h, 1))
    main = boxes[score.argmax()]
    margin = 0.1 * (main[2:] - main[:2]).max()
    close = ((boxes[:, :2] < main[2:] + margin) & (boxes[:, 2:] > main[:2] - margin)).all(1) & (area > 0.002 * area.max())
    close[score.argmax()] = True
    return np.r_[boxes[close][:, :2].min(0), boxes[close][:, 2:].max(0)]


def fill_boxes(boxes: List[Optional[np.ndarray]]) -> np.ndarray:
    """[T, 4], a frame without a person taking its box from the frames around it."""
    seen = np.array([b is not None for b in boxes])
    if seen.mean() < 0.5:
        raise ValueError(f"a person is only seen in {seen.sum()} of the video's {len(seen)} frames")
    known = np.array([b for b in boxes if b is not None], float)
    t = np.arange(len(boxes))
    return np.stack([np.interp(t, t[seen], known[:, k]) for k in range(4)], 1)


@register_step("video_person")
class VideoPersonStep(Step):
    """Where the person is in every frame (Sapiens2 body parts) -> boxes.npy

    inputs: {"video_dir"}   outputs: {"video_dir"}
    """

    PARAMS = (Param("checkpoint", str, None, "HF repo of the segmentation model", advanced=True),)

    def run(self, inputs: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        from .sapiens2 import Sapiens2SegStep

        out = Path(inputs["video_dir"])
        given = {"checkpoint": params["checkpoint"]} if params["checkpoint"] else {}
        options = Sapiens2SegStep.resolve_params({"dtype": "bfloat16", **given})
        seg, boxes, near, files = Sapiens2SegStep(), [], None, frame_files(out)
        seg.load(options)
        try:
            for i, f in enumerate(files):
                boxes.append(person_box(seg.label_map(cv2.imread(str(f))), near))
                near = boxes[-1] if boxes[-1] is not None else near
                if i % LOG_EVERY == 0:
                    logger.info("video_person: frame %d of %d", i, len(files))
        finally:
            seg.unload()
        np.save(out / BOXES, fill_boxes(boxes))
        missing = sum(b is None for b in boxes)
        if missing:
            logger.warning("video_person: no person in %d of %d frames", missing, len(files))
        return {"video_dir": str(out)}


class BodyFitter:
    """SAM-3D-Body on frames with a known person box and lens, with the TorchScript body model's parameter row."""

    def __init__(self, repo: str):
        from huggingface_hub import snapshot_download
        from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body

        from .head_fit import build_mhr_head

        ck = Path(snapshot_download(repo))
        model, cfg = load_sam_3d_body(str(ck / "model.ckpt"), device="cuda", mhr_path=str(ck / "assets" / "mhr_model.pt"))
        self.estimator = SAM3DBodyEstimator(model, cfg)
        self.head = build_mhr_head(repo, None, None, "cuda")
        self.scales = int(self.head.scale_mean.shape[0])

    def __call__(self, frame: Path, box: np.ndarray, K: np.ndarray) -> Optional[Dict[str, np.ndarray]]:
        """`frame` a 3-channel image file, `box` the person's x0, y0, x1, y1. None when nobody is found.

        model_params [204] (hand PCA expanded, as tools/export_mhr_subject), cam_t, joints [J, 3] (camera frame),
        global_rots [J, 3, 3], expr [72], bbox (the padded box)."""
        import torch

        pad = 0.05 * max(box[2] - box[0], box[3] - box[1])
        padded = np.array([[box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad]], np.float32)
        with contextlib.redirect_stdout(io.StringIO()):   # it prints three lines per image
            found = self.estimator.process_one_image(str(frame), bboxes=padded,
                                                     cam_int=torch.as_tensor(K, dtype=torch.float32)[None])
        if not found:
            return None
        r = found[0]

        def t(key):
            x = torch.as_tensor(np.asarray(r[key], np.float32), device="cuda")
            return x[None] if x.ndim == 1 else x
        with torch.no_grad():
            _, _, row, _ = self.head.mhr_forward(
                global_trans=torch.zeros(1, 3, device="cuda"),
                **{k: t(k) for k in ("global_rot", "body_pose_params", "hand_pose_params", "scale_params", "shape_params",
                                     "expr_params")},
                scale_offsets=torch.zeros(1, self.scales, device="cuda"),
                return_joint_coords=True, return_model_params=True, return_joint_rotations=True)
        cam_t = np.asarray(r["pred_cam_t"], np.float32)
        return {"model_params": row[0].cpu().numpy(), "cam_t": cam_t,
                "joints": np.asarray(r["pred_joint_coords"], np.float32) + cam_t,
                "global_rots": np.asarray(r["pred_global_rots"], np.float32),
                "expr": np.asarray(r["expr_params"], np.float32), "bbox": padded[0]}


@register_step("video_body_fit")
class VideoBodyFitStep(Step):
    """The video's lens (MoGe-2, the median over a dozen frames) and the person's body in every frame (SAM-3D-Body)
    -> video.json's focal, video_fit.npz

    inputs: {"video_dir"}   outputs: {"video_dir"}
    """

    PARAMS = (
        Param("focal_frames", int, 12, "Frames the focal length is estimated on", minimum=1, advanced=True),
        Param("checkpoint_repo", str, None, "HF repo of the body model", advanced=True),
        Param("fov_checkpoint", str, None, "HF repo of the lens estimator", advanced=True),
    )

    def run(self, inputs: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        import torch

        from .sam3d_body import DEFAULT_CHECKPOINT_REPO, DEFAULT_FOV_CHECKPOINT_REPO, _MoGeFOVEstimator

        out = Path(inputs["video_dir"])
        files, boxes = frame_files(out), np.load(out / BOXES)
        meta = json.loads((out / META).read_text())
        lens = _MoGeFOVEstimator("cuda", params["fov_checkpoint"] or DEFAULT_FOV_CHECKPOINT_REPO)
        picked = np.unique(np.linspace(0, len(files) - 1, params["focal_frames"]).round().astype(int))
        focals = [float(lens.get_cam_intrinsics(cv2.imread(str(files[i]))[:, :, ::-1].copy())[0, 1, 1]) for i in picked]
        del lens
        torch.cuda.empty_cache()
        meta["focal"] = float(np.median(focals))
        logger.info("video_body_fit: focal %.0f px (%.0f to %.0f over %d frames)", meta["focal"], min(focals), max(focals), len(focals))
        K = np.array([[meta["focal"], 0, meta["width"] / 2], [0, meta["focal"], meta["height"] / 2], [0, 0, 1]])
        fit = BodyFitter(params["checkpoint_repo"] or DEFAULT_CHECKPOINT_REPO)
        rows, missing = [], 0
        for i, f in enumerate(files):
            r = fit(f, boxes[i], K)
            if r is None:
                missing += 1
            rows.append(r)
            if i % LOG_EVERY == 0:
                logger.info("video_body_fit: frame %d of %d", i, len(files))
        if missing > len(files) / 2:
            raise ValueError(f"no body could be fitted in {missing} of the video's {len(files)} frames")
        for order in (range(len(rows)), range(len(rows) - 1, -1, -1)):   # a missed frame holds its neighbour's pose
            last = None
            for i in order:
                rows[i] = last = rows[i] if rows[i] is not None else last
        np.savez(out / FIT, **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
        (out / META).write_text(json.dumps(meta))
        logger.info("video_body_fit: %d frames, %d without a fit", len(files), missing)
        return {"video_dir": str(out)}
