# Model licences

Checked at each source on 2026-12-24. b2crunner is not a commercial project,
so the non-commercial models are fine to use; this is here in case that
changes. A reading of the licences, not legal advice.

## Models the pipeline downloads

| Model | Used for | Licence | Commercial use |
|---|---|---|---|
| `briaai/RMBG-2.0` | mattes | CC BY-NC 4.0, gated | **no** |
| MoGe-2 (`microsoft/moge-2-vitl-normal`) | focal length for `sam3d_body` | CC BY-NC-SA 4.0 since 2026-12-11, MIT before | **no** |
| `facebook/sapiens2-{normal,pointmap,seg}-1b` | normals, depth, body parts | Sapiens2 licence | yes, with use limits (below) |
| `facebook/sam-3d-body-dinov3` | body fit, video motion | SAM licence, gated | yes, no military use |
| `facebookresearch/dinov3` (code only) | SAM 3D Body's backbone | DINOv3 licence | yes, no military use |
| `silveroxides/Wan_2.2-fp8_scaled_hybrid` | denoise | Apache 2.0 | yes |
| `linoyts/Wan2.2-VACE-Fun-14B-diffusers` | Wan text encoder, VAE | none stated; the original is Apache 2.0 | most likely |
| `lightx2v/Wan2.2-Lightning` | distill LoRAs | Apache 2.0 | yes |
| SeedVR2 3B | upscale | Apache 2.0 | yes |
| ALIKED, LightGlue | camera refinement | BSD-3, Apache 2.0 | yes |
| MediaPipe landmarker, person detector | face points, sheet split | Apache 2.0 (project; model cards not checked) | most likely |

Used around the pipeline, not by it: FLUX.2 klein 9B (non-commercial model;
its images may be used commercially), Qwen-Image-2.1 (research and evaluation
only), and the SMPL-X body files for b2crig's optional AMASS import (believed
non-commercial, not checked).

## Limits that apply to non-commercial use too

- **Sapiens2** bans "biometric processing", deepfakes, "impersonating any
  individual" and pornographic use, and lets Meta audit use. This matters for
  splats of real people.
- **MoGe-2** requires adapted versions to be shared under the same licence.
- Redistributing the Meta models means passing their licence along with them.

## If this ever becomes commercial

| Replace | With | What is known |
|---|---|---|
| RMBG-2.0 | `ZhengPeng7/BiRefNet` (MIT) | same architecture; mattes overlap 99.3-99.5 % (IoU) on 28 images |
| MoGe-2 | `Ruicheng/moge-vitl`, v1 (MIT) | needs `moge.model.v1`; focal 9 % shorter on average, 23 % at worst, over 14 images |
| Sapiens2 | several separate models | large job; no equal known for the body parts |
| SAM 3D Body | nothing good | the rig is built on its body model |
| klein 9B | FLUX.2 klein 4B or Qwen-Image-Edit-2511 (Apache 2.0) | not tested |

Both comparisons used images whose background was already removed, and the
MoGe one used back views, so repeat them on original photos first. Neither
MoGe was checked against a known lens. MoGe v1's model card says MIT, but the
MoGe README now calls its weights non-commercial without naming versions.
