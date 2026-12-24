"""The rigged subjects on the volume, and what an animation of one needs."""
from __future__ import annotations

import json
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from .run_state import RunState

SPLAT_DIR = "ply"
CLIP_SUFFIX = ".clip.glb"
RIG, FACE, HAIR = "B2CRIG_rig", "B2CRIG_face", "B2CRIG_hair"


@dataclass(frozen=True)
class Subject:
    run: str
    path: Path
    face: bool      # its face is rigged and can be followed
    problem: str    # why it cannot be animated, or ""


def clip_name(wanted: str, directory: Path) -> str:
    """`wanted` as a file name no clip in `directory` has yet."""
    base = re.sub(r"[^\w-]+", "-", wanted).strip("-_")[:60] or "video"
    name, n = base, 2
    while any((Path(directory) / f"{name}{s}").exists() for s in (CLIP_SUFFIX, ".clip.zip")):
        name, n = f"{base}-{n}", n + 1
    return name


def _glb_json(path: Path) -> Optional[dict]:
    try:
        with open(path, "rb") as f:
            magic, _version, _length, size, kind = struct.unpack("<4sIIII", f.read(20))
            return json.loads(f.read(size)) if magic == b"glTF" and kind == 0x4E4F534A else None
    except (OSError, ValueError, struct.error):
        return None


_CAGES: Dict[Path, Tuple[Tuple[int, int], Optional[Tuple[bool, bool]]]] = {}


def _cage(path: Path) -> Optional[Tuple[bool, bool]]:
    """(its face is rigged, the file holds all that animating it takes) of a rigged subject file, else None."""
    try:
        stat = path.stat()
    except OSError:
        return None
    signature = (stat.st_mtime_ns, stat.st_size)
    if _CAGES.get(path, (None,))[0] != signature:
        doc, found = _glb_json(path), None
        extensions = (doc or {}).get("extensions", {})
        rig = extensions.get(RIG)
        if rig:
            layers = [layer["name"] for layer in rig.get("layers", [])]
            prims = doc["meshes"][doc["nodes"][rig["cageNode"]]["mesh"]]["primitives"]
            face, shell = "lip_upper" in layers, extensions.get(HAIR, {}).get("layer")
            # b2crig/rigged.py's own conditions: a face has its section; a layer copies the body or is the hair shell
            found = face, FACE in extensions if face else all(
                name == shell or "_B2CRIG_BODY_INDEX" in p["attributes"] for name, p in list(zip(layers, prims))[1:])
        _CAGES[path] = signature, found
    return _CAGES[path][1]


def has_face(path: Path) -> bool:
    """Whether the subject file's face is rigged."""
    return bool((_cage(Path(path)) or (False,))[0])


def rigged_subjects(runs: Iterable[RunState]) -> List[Subject]:
    """The rigged subject of every finished run, in the order given."""
    found = []
    for state in runs:
        directory = Path(state.output_dir) / SPLAT_DIR if state.output_dir else None
        if not state.name or state.status in ("queued", "running") or directory is None or not directory.is_dir():
            continue
        for path in sorted(p for p in directory.glob("*.glb") if not p.name.endswith(CLIP_SUFFIX)):
            cage = _cage(path)
            if cage is None:
                continue
            face, complete = cage
            problem = ""
            if not complete:
                problem = "it was rigged before its file kept the rig data; run it again to animate it"
            elif not os.access(directory, os.W_OK):
                problem = f"its folder {directory} cannot be written to"
            found.append(Subject(state.name, path, face, problem))
            break
    return found
