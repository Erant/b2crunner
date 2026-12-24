"""SAM-3D-Body on every frame of a clip: per-frame MHR parameters, camera-frame joints and root rotation.

Runs in the sam3dbody environment (sam_3d_body and head_fit's imports)::

    python3 tools/run.py video_fit CLIP_DIR [--frames wan]

One implementation with the Animate tab's `video_body_fit` step (steps/video_motion.BodyFitter). The person box comes from the clip's Sapiens2 seg (seg/), the intrinsics from its cameras.json, so neither the
detector nor MoGe is needed. Writes CLIP_DIR/video_fit.npz: model_params [T, 204] (the TorchScript row, hand PCA
expanded, as tools/export_mhr_subject.py), cam_t [T, 3], joints [T, J, 3] (camera frame, + cam_t), global_rots
[T, J, 3, 3], expr [T, 72].
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # this b2crunner checkout

from pipeline.steps.video_motion import BodyFitter  # noqa: E402

REPO = "facebook/sam-3d-body-dinov3"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("clip", type=Path)
    ap.add_argument("--frames", default="wan")
    a = ap.parse_args()
    fit = BodyFitter(REPO)
    cams = json.loads((a.clip / "cameras.json").read_text())
    frames = sorted(f for f in (a.clip / a.frames).glob("*.png") if f.stem.isdigit())
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, f in enumerate(frames):
            c = cams["cameras"][min(i, len(cams["cameras"]) - 1)]
            K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]], np.float32)
            ys, xs = np.nonzero(cv2.imread(str(a.clip / "seg" / f.name), 0) > 0)
            p = Path(tmp) / "f.png"
            cv2.imwrite(str(p), cv2.imread(str(f)))   # without an alpha channel
            row = fit(p, np.array([xs.min(), ys.min(), xs.max(), ys.max()], float), K)
            if row is None:
                raise SystemExit(f"{f.name}: no person")
            rows.append(row)
            if i % 10 == 0:
                print(f"video_fit: {f.name}", flush=True)
    np.savez(a.clip / "video_fit.npz", **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
    print(f"video_fit: {len(frames)} frames -> {a.clip / 'video_fit.npz'}")


if __name__ == "__main__":
    main()
