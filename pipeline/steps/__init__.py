"""Importing this package registers every known Step (via @register_step).

Each step module must defer its own heavy/conflicting imports (torch,
diffusers, detectron2, ...) to inside Step.load()/run() rather than at module
top level. That's what lets this package import cleanly inside *any*
isolated env's worker process — pipeline.worker only ever exercises the one
step it was told to run, but it still imports this whole package to find it.
"""

from . import animate_subject  # noqa: F401
from . import anchor_stub  # noqa: F401
from . import body_refit  # noqa: F401
from . import body_rig  # noqa: F401
from . import brush  # noqa: F401
from . import colmap_export  # noqa: F401
from . import crop  # noqa: F401
from . import dataset_io  # noqa: F401
from . import delight  # noqa: F401
from . import elevation_views  # noqa: F401
from . import extend_orbit  # noqa: F401
from . import face_priority  # noqa: F401
from . import orbit_record  # noqa: F401
from . import splat_lods  # noqa: F401
from . import subject_glb  # noqa: F401
from . import rig_subject  # noqa: F401
from . import photo_priority  # noqa: F401
from . import face_views  # noqa: F401
from . import face_detailer  # noqa: F401
from . import face_landmarks  # noqa: F401
from . import head_fit  # noqa: F401
from . import mask_splat  # noqa: F401
from . import pixel_ops  # noqa: F401
from . import pointmap_splat  # noqa: F401
from . import reference_sheet  # noqa: F401
from . import reference_view  # noqa: F401
from . import refine_cameras  # noqa: F401
from . import relight  # noqa: F401
from . import reupscale  # noqa: F401
from . import render  # noqa: F401
from . import resize  # noqa: F401
from . import rmbg  # noqa: F401
from . import sam3d_body  # noqa: F401
from . import sapiens2  # noqa: F401
from . import seedvr2  # noqa: F401
from . import splat  # noqa: F401
from . import video_motion  # noqa: F401
from . import views  # noqa: F401
from . import wan22_vace_denoise  # noqa: F401
