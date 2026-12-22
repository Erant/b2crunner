"""One place for the mask convention, because there are two of them.

This pipeline's rule is **foreground = 1** everywhere (the inverse of
ComfyUI's MASK, which is 1.0 = background — see steps/mask_splat.py). But
the *range* varies by origin, and both forms circulate freely through a
`Dataset`:

  * `steps/rmbg.py` and `steps/render.py` produce float32 in [0, 1].
  * `Dataset.from_disk()` produces the raw uint8 alpha channel, [0, 255].

Anything consuming `dataset.masks` therefore has to handle both. Doing that
inline is how `colmap_export` ended up with `np.clip(m * 255.0, 0, 255)`,
which silently binarises a uint8 mask (every value >= 1 saturates to 255)
and so throws away the soft edge of a mask that came from disk. The same
mistake was live in `Dataset.to_disk()`, which dropped masks entirely.

Use these helpers instead of re-deriving the rule.
"""

from __future__ import annotations

import numpy as np


def normalize_mask(mask: np.ndarray) -> np.ndarray:
    """Return a float32 HxW mask in [0, 1] with foreground = 1.

    Accepts float [0,1], uint8 [0,255], and HxWx1 / HxWxC forms (the first
    channel wins). The range is inferred from the data rather than the
    dtype, since a float32 array carrying 0-255 values shows up whenever a
    mask has been through an image codec.
    """
    arr = np.asarray(mask, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if arr.size and arr.max() > 1.0:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def mask_to_alpha_u8(mask: np.ndarray) -> np.ndarray:
    """Return a uint8 [0, 255] alpha channel from a mask of either form."""
    return np.clip(normalize_mask(mask) * 255.0, 0, 255).astype(np.uint8)


def defringe(image: np.ndarray, mask: np.ndarray, core_px: int, reach_px: int = 8,
             slack_px: float = 2.0) -> np.ndarray:
    """`image` with the colour of the matte's edge band replaced from inside.

    The generated frames carry a light rim on the subject's outline — about
    4 px wide at 1080p, centred on the matte's 0.5 contour, brighter than
    BOTH the subject inside it and the grey backdrop outside (measured
    2026-11-13 on light-FULL-DL: 185 on the contour against 133 a few px in
    and 115 out). It is not backdrop mixed in by the soft matte, so it cannot
    be unmixed; and the matte is still 0.3 on the contour and 0.85 two px
    in, so a training that composites the frame by its alpha fits the rim as
    the subject's own edge colour.

    Every pixel from `core_px` inside the contour to `reach_px` outside it
    takes the colour of the nearest pixel at least `core_px` deep — an edge
    extension, as `anchor_stub._bleed_outward`, with the matte untouched.
    Only where that pixel is as near as a straight edge would put it (plus
    `slack_px`): a part thinner than 2 x `core_px` (a finger, a strand of
    hair) has no pixel that deep, and without the test it would be painted
    with whatever wider part lies nearest.

    `image` is HxWx3 or HxWx4 (the alpha rides along unchanged); `mask` any
    form `normalize_mask` takes. `core_px` <= 0 returns `image` itself.
    """
    if core_px <= 0:
        return image
    from scipy import ndimage

    inside = normalize_mask(mask) > 0.5
    if not inside.any() or inside.all():
        return image
    # Work in the subject's bounding box: two distance transforms of a whole
    # 1080x1920 frame are ~0.3 s, and the subject is a fraction of it.
    pad = int(core_px + reach_px + slack_px) + 2
    rows = np.flatnonzero(inside.any(1))
    cols = np.flatnonzero(inside.any(0))
    r0, r1 = max(rows[0] - pad, 0), min(rows[-1] + pad + 1, inside.shape[0])
    c0, c1 = max(cols[0] - pad, 0), min(cols[-1] + pad + 1, inside.shape[1])
    sub = inside[r0:r1, c0:c1]
    # No padding past the frame: where the subject runs off the image (a
    # close-up clip) the border is not an edge, and nothing is replaced there.
    depth = ndimage.distance_transform_edt(sub)            # inside: px to the nearest outside pixel
    core = depth >= core_px
    if not core.any():
        return image
    outside = ndimage.distance_transform_edt(~sub)         # outside: px to the nearest inside pixel
    to_core, nearest = ndimage.distance_transform_edt(~core, return_indices=True)
    signed = outside - depth                               # + outside the contour, - inside it
    band = (~core) & (signed <= reach_px) & (to_core <= signed + core_px + slack_px)
    if not band.any():
        return image
    out = image.copy()
    view = out[r0:r1, c0:c1]
    source = image[r0:r1, c0:c1]
    channels = min(image.shape[2], 3) if image.ndim == 3 else None
    if channels is None:
        view[band] = source[nearest[0][band], nearest[1][band]]
    else:
        view[band, :channels] = source[nearest[0][band], nearest[1][band], :channels]
    return out
