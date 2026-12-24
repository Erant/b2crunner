"""Gradio front end: submit work, watch it run, pull the results back.

Why this exists at all: the pipeline's real home is a rented GPU pod, where
the only things you have are a log pane and, if you set it up in advance,
an HTTP port. A run takes tens of minutes to hours, so "start it and watch
stdout over SSH" means a dropped connection loses the view of a run that is
still going. And the image is meant to be built once and not rebuilt, so
anything you might want to do on the pod has to already be in it.

One upload box, and what it holds decides what runs — there is no input
picker (`resolve_upload`). Two shapes are understood:

  * **a single reference-sheet image** — the from-scratch path, via
    `Dataset.from_reference_image` and `helical.yaml`. One
    square image with the subject facing front on the left and seen from
    behind on the right, as a diffusion model generates it; the workflow's
    first step halves it (see steps/reference_sheet.py). One run.
  * **a .zip of image/prompt pairs** — `image1.jpg` + `image1.txt`,
    `image2.png` + `image2.txt`, ... Each image is submitted as its own
    reference-sheet run with the text file as its prompt, and `GpuScheduler`
    fans them across every GPU on the box. The "twelve subjects, four cards"
    path — one upload instead of twelve. A zip of images with no `.txt`
    files works too: each is a reference sheet and the Subject box is the
    prompt for all of them.

    An image may also carry `image1.yaml` (or `.yml`/`.json`), a settings
    sidecar holding this run's own `settings:` and `step_params:` on top of
    whatever the form below says. That is what makes the same box a sweep:
    one image copied a dozen times, a dozen sidecars, one submission — and
    twelve runs differing by exactly the knob under test. See
    `runs.read_settings_sidecar`.

Both shapes run the same workflow, `helical`, so there is no
workflow picker either.

**The form is the pipeline's, not this module's.** A workflow declares what
it exposes — a `settings:` block of typed, labelled, documented knobs and an
`outputs:` block of deliverables (see pipeline/workflow.py) — and the Run tab
draws exactly that: a Settings box (the settings plus the outputs that
have a switch), and nothing else in front. The per-step params are still all there, editable, behind one
"Per-step settings" fold in the second column, which is where they belong:
there are ~300 of them and on any given run you touch none.

This module used to hold five tables naming the globals of that one file
(OUTPUT_PARAMS, RESULT_SUBDIRS, HIDDEN_GLOBALS, RESOLUTION_CHOICES,
GLOBAL_CHOICES), each with a comment asking whoever came next to keep it in
step with the YAML. Promoting a step knob to the form is now an edit to the
workflow file alone.

The reference-sheet path is the least proven part of the pipeline — its
front half (split / render / generate_firstlast / inject_anchor) has never
executed end to end.

**Each run is its own OS process, the UI only ever polls it.** A
`pipeline.run_worker` child owns the run and publishes a JSON snapshot; the
page reads it on a two-second `gr.Timer`, every tick a short event that
sends only what changed. Nothing streams: a generator holding an SSE
connection for the length of a three-hour run over a pod proxy is not
something to design around, and the ones this page used to start from its
buttons were never cancelled, so they stacked up and fought over the same
outputs. Closing the tab does nothing to the work; reopening it shows the
run again, because the picker is read off the volume, not this process.

One run per idle GPU, automatically: `GpuScheduler` (pipeline/gpu_scheduler.py)
spawns one `pipeline.run_worker` process per submitted run, `CUDA_VISIBLE_DEVICES`
-pinned to whichever physical GPU is free, and queues the rest. Two runs on
two different cards do not contend for either's VRAM — CUDA context
isolation is a property of the OS process boundary, not something this
process negotiates.

**What a run hands back** is a choice made before it starts, not after: each
Outputs checkbox writes the workflow global its export steps read through
`when:`, and a step switched off there never runs (see pipeline/workflow.py).
That matters because the .ply is a full 30,000-iteration brush training — an
hour of GPU you do not want to spend discovering you only wanted the COLMAP
dataset. The Results tab then offers exactly those: one .zip holding the
`dir:` of every output that actually got written, plus the `log.txt` the run
wrote, and nothing else.

**All results** is that same archive for every run at once. Both it and
the Active-run picker read the *volume*, not this process: `GpuScheduler`
keeps its runs in memory and forgets them on a restart, so `merged_runs`
lays its states over what `discover_runs` finds in the status files the
workers published — plus any output directory nobody published a status
for, which is what a `pipeline.cli` run leaves.

**This module is the browser's view and nothing else.** What a submission
means, how it is queued, and how a finished run is packaged all live in
pipeline/runs.py, which pipeline/api.py drives over HTTP against the same
scheduler — so a curl and a button press queue identical work. `build_server`
is where the two are put on one port: the API first, the UI mounted under it.
"""

from __future__ import annotations

import html
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote

import gradio as gr
import yaml

from . import steps  # noqa: F401  registers every Step; the UI is an entrypoint
from .animate_ui import animate_tab
from .gpu_scheduler import GpuScheduler, detect_gpu_count
from .models import registry
from .paths import data_dir, output_dir, run_jobs_dir, upload_dir
from .run_state import PREVIEW_FRAMES, RunState, tail_lines
from .cli import image_workflows
from .runs import (
    COLMAP_DIR,
    DEFAULT_SPLAT_FORMAT, IMAGE_SUFFIXES, WORKFLOW_DEFAULT, SubmitError,
    build_bundle_zip, build_result_zip, bundle_path, clear_finished_runs, completed_runs, existing_result_zip,
    packaged_format,
    find_run, merged_runs, resolve_upload, result_dirs, result_subdirs,
    run_contents, run_log_path, run_recency, submit_runs,
    workflow_param_panel,
)
from .step import Param
from .viewer import VIEWER_PATH, guard_viewer, has_subject_file, mount_viewer, viewer_dir, viewer_link
from .workflow import WorkflowSpec, load_envs, truthy

logger = logging.getLogger(__name__)

# The gallery is a sanity check ("did it render a person or grey mush"),
# not a contact sheet — 81 full-resolution PNGs into a browser over a pod
# proxy is slow enough to look broken.
_GALLERY_MAX = 24

PREVIEW_ALL = "All steps"

# Run on every gallery's `preview_close` — see the note where it is wired.
_EXIT_FULLSCREEN_JS = (
    "() => { if (document.fullscreenElement) document.exitFullscreen(); }"
)

# Nothing about a particular workflow's settings or deliverables lives in
# this module any more: the Settings box and the download's
# contents are all read off the workflow's own `settings:` / `outputs:`
# blocks (see pipeline/workflow.py). What used to be here — OUTPUT_PARAMS,
# RESULT_SUBDIRS, HIDDEN_GLOBALS, RESOLUTION_CHOICES, GLOBAL_CHOICES — was
# five tables naming the globals of one file, each with its own comment
# asking the next person to keep it in step with that file.
#
# Nor does the lifecycle: what an upload means, how a run is queued, and how
# a finished one is packaged all live in pipeline/runs.py, which the HTTP
# API drives too. This module is the browser's view of that and nothing else.


# --------------------------------------------------------------------------
# drawing one param
# --------------------------------------------------------------------------


# A string default long enough (or with a line break in it) that a one-line
# box is unusable — the denoise prompts are the case this exists for.
_MULTILINE_AT = 80


def _choice_label(value: Any) -> str:
    """How one entry of a param's `choices` reads in a dropdown.

    Gradio's choices have to be scalars, and a declared choice may not be:
    `resolution` picks between [width, height] pairs. Rendering a sequence
    as "720 x 1280" and mapping the label back to the value it came from
    (`_choice_map`) keeps that generic — this used to be a hardcoded
    RESOLUTION_CHOICES list plus a parser for its own label format, which
    only worked for the one setting it was written for.
    """
    if isinstance(value, (list, tuple)):
        return " x ".join(str(item) for item in value)
    # The empty string is a real choice on several params — no backdrop, no
    # camera path — and it draws as a blank, unclickable-looking row unless
    # it is given something to read. `_choice_map` maps the label back, so
    # the value the step sees is still "".
    if value == "":
        return "(none)"
    return str(value)


def _choice_map(param: Param) -> Dict[str, Any]:
    """{label -> the value that label stands for} for a param's choices."""
    return {_choice_label(choice): choice for choice in param.choices}


def _widget_for(param: Param, value: Any, label: str, key: str):
    """One Gradio control for one declared param, prefilled with `value`.

    Everything the widget needs — type, bounds, choices, help — comes off
    the Param, which is why declaring params was worth doing: the UI has no
    per-step knowledge in it at all.

    `key` is a stable identity for this widget within the `@gr.render` block.
    Gradio uses it to reuse the same DOM element across re-renders instead of
    destroying and recreating it, which also preserves a value the user typed
    but has not yet committed. The keys embed the workflow name, so switching
    workflows changes every key and forces a full redraw — matching
    `on_workflow_change`, which clears the override state at the same moment.
    """
    info = param.help or None
    # `interactive=True` on every widget: these are created inside a
    # `@gr.render` block, where Gradio does not reliably infer that a
    # component wired as an event input should be editable. Constructed with
    # a `value=`, it otherwise defaults to display-only and the whole panel
    # renders read-only.
    if param.type is bool:
        return gr.Checkbox(value=bool(value), label=label, info=info,
                           interactive=True, key=key)
    if param.type in (int, float):
        if param.minimum is not None and param.maximum is not None:
            return gr.Slider(
                minimum=param.minimum, maximum=param.maximum,
                step=1 if param.type is int else None,
                value=value, label=label, info=info, interactive=True, key=key,
            )
        return gr.Number(
            value=value, label=label, info=info,
            precision=0 if param.type is int else None, interactive=True, key=key,
        )
    # Choices are checked before `type`, so a list-typed setting that
    # declares them (resolution) gets a dropdown rather than a YAML box a
    # user can type an unsupported shape into.
    if param.choices:
        labels = list(_choice_map(param))
        current = _choice_label(value) if value is not None else None
        if current is not None and current not in labels:
            # A workflow set something outside its own choice list. Show it
            # rather than silently snapping the control to another value.
            labels = [current, *labels]
        return gr.Dropdown(
            choices=labels, value=current, label=label, info=info,
            # A scalar choice list is a suggestion — a step param can take a
            # value nobody thought to list. A non-scalar one is not: there is
            # no sane way to type "[720, 1280]" into a dropdown.
            allow_custom_value=param.type is not list,
            interactive=True, key=key,
        )
    if param.type in (list, dict):
        shape = "YAML list" if param.type is list else "YAML mapping"
        # None is "the step decides" (see Param.default) and has to draw as an
        # EMPTY box, not as the word `null`: the box is round-tripped, and a
        # literal "null" is neither a list nor something a person would type.
        text = (
            "" if value is None
            else yaml.safe_dump(value, default_flow_style=True).strip()
        )
        return gr.Textbox(
            value=text,
            label=label, info=(info + f" ({shape})") if info else shape,
            interactive=True, key=key,
        )
    text = value if isinstance(value, str) else ""
    multiline = "\n" in text or len(text) > _MULTILINE_AT
    return gr.Textbox(
        value=text, label=label, info=info, lines=6 if multiline else 1,
        interactive=True, key=key,
    )


def _widget_display(param: Param, value: Any) -> Any:
    """`value` as `_widget_for`'s control for `param` shows it: what a
    `gr.update(value=...)` from a quality profile has to hand it."""
    if param.type is bool:
        return bool(value)
    if param.choices and param.type not in (int, float):
        return _choice_label(value) if value is not None else None
    if param.type in (list, dict):
        return "" if value is None else yaml.safe_dump(value, default_flow_style=True).strip()
    return value


#: The quality-profile picker's "apply nothing" entry (pipeline/workflow.py `Profile`).
CUSTOM_PROFILE = "custom"


def _widget_value(param: Param, raw: Any) -> Any:
    """Bring a widget's value back to the param's declared type.

    Two cases need real work: a dropdown hands back the label it drew, not
    the value behind it, and a list arrives as YAML text. The rest is left
    to `Step.resolve_params` and `WorkflowSpec.coerce_global`, which coerce
    at run time anyway; doing it twice would just mean two places to
    disagree.
    """
    if param.choices:
        mapping = _choice_map(param)
        if raw in mapping:
            return mapping[raw]
        # `allow_custom_value` lets someone type a value that is not on the
        # list. Fall through to the type handling below so it is still
        # brought to the right shape.
    if param.type in (list, dict):
        try:
            parsed = yaml.safe_load(raw) if isinstance(raw, str) else raw
        except yaml.YAMLError as exc:
            raise gr.Error(f"{param.name}: not valid YAML ({exc})")
        if param.type is dict:
            # An empty box is an empty mapping, not a refusal: `{}` is the
            # declared default of every dict param there is, and yaml reads
            # a blank string as None.
            if parsed is None:
                return {}
            if not isinstance(parsed, dict):
                raise gr.Error(f"{param.name}: expected a YAML mapping, got {raw!r}")
            return dict(parsed)
        if parsed is None and param.default is None:
            # A list param that declares None as its default has an off
            # position — `background_base_color` empty means "leave the
            # texture generator its own wall colour" — so clearing the box is
            # a real answer rather than a malformed list. Only for those: on a
            # param with a real list default, an empty box is still a mistake,
            # and returning None there would hand the step a None where it
            # expects three numbers.
            return None
        if not isinstance(parsed, (list, tuple)):
            raise gr.Error(f"{param.name}: expected a YAML list, got {raw!r}")
        return list(parsed)
    return raw


def workflow_summary(name: str) -> str:
    from .cli import resolve_workflow

    spec = WorkflowSpec.from_yaml(resolve_workflow(name))
    rows = [
        f"| {i} | `{s.id}` | `{s.step}` | {s.dispatch}{':' + s.env if s.env else ''} |"
        for i, s in enumerate(spec.steps, start=1)
    ]
    return (
        f"**{spec.name}** — {spec.description.strip()}\n\n"
        "| # | id | step | dispatch |\n|---|---|---|---|\n" + "\n".join(rows)
    )






def gallery_images(directory: Optional[Path]) -> List[str]:
    if not directory or not Path(directory).exists():
        return []
    frames = sorted(Path(directory).glob("frame_*.png"))
    if not frames:
        frames = sorted(Path(directory).glob("*.png"))
    if len(frames) <= _GALLERY_MAX:
        return [str(p) for p in frames]
    stride = max(1, len(frames) // _GALLERY_MAX)
    return [str(p) for p in frames[::stride][:_GALLERY_MAX]]


def preview_gallery(state: RunState, step_filter: str = "") -> List[Any]:
    """The per-step contact sheet, as (path, caption) pairs in run order.

    Captions carry the step's position and id, so at `columns=8` each row
    is one step and the sheet reads top to bottom as the run did.
    """
    items: List[Any] = []
    for record in state.steps:
        label = f"{record.index:02d} {record.step_id}"
        if step_filter and step_filter != PREVIEW_ALL and label != step_filter:
            continue
        for path in record.previews:
            items.append((path, f"{label} · {Path(path).stem.split('_', 1)[-1]}"))
    return items


def preview_step_choices(state: RunState) -> List[str]:
    return [PREVIEW_ALL] + [
        f"{record.index:02d} {record.step_id}"
        for record in state.steps if record.previews
    ]


def _format_status(state: RunState) -> str:
    if state.status == "idle":
        return "### idle\nPick a run above, or start one on the **Run** tab."
    if state.status == "queued":
        return f"### 🕓 queued — `{state.name}`\nWaiting for a free GPU."

    elapsed = (state.finished or time.time()) - state.started if state.started else 0.0
    icon = {"running": "⏳", "done": "✅", "failed": "❌", "cancelled": "⛔",
            "unknown": "•"}.get(state.status, "")
    lines = [
        f"### {icon} {state.status} — `{state.name}`"
        + (f" · **GPU** {state.gpu_index}" if state.gpu_index is not None else ""),
        f"**workflow** `{state.workflow}` · **elapsed** {elapsed:.0f}s "
        f"· **step** {state.current}/{state.total}",
    ]
    if state.message:
        lines.append(f"\n{state.message}")
    if state.output_dir:
        lines.append(f"\n**output** `{state.output_dir}`")
    if state.log_path:
        lines.append(f"**log** `{state.log_path}`")
    return "\n\n".join(lines)


def _fleet_status(scheduler: GpuScheduler) -> str:
    slots = scheduler.gpu_status()
    busy = sum(1 for slot in slots if slot["busy"])
    queued = scheduler.queued_count()
    parts = [f"**{busy} of {len(slots)}** GPU{'s' if len(slots) != 1 else ''} busy"]
    if queued:
        parts.append(f"**{queued}** queued")
    detail = ", ".join(
        f"gpu{slot['gpu']}: {slot['run'] if slot['busy'] else 'idle'}" for slot in slots
    )
    return " · ".join(parts) + (f"  \n_{detail}_" if detail else "")


def _run_choices(scheduler: GpuScheduler) -> List[tuple[str, str]]:
    """The Active-run picker's rows: every run this box knows about.

    `merged_runs`, not `scheduler.list_runs()`: the scheduler only holds
    what this process submitted, so the picker used to come up empty on
    every page load and stay empty after a UI restart while the runs sat
    on the volume — which is what the old "Refresh run list" button and
    half of the All-results tab's explanation existed to paper over.
    """
    icons = {"queued": "🕓", "running": "⏳", "done": "✅", "failed": "❌",
             "cancelled": "⛔", "unknown": "•"}
    return [
        (
            f"{icons.get(s.status, '?')} {s.name}"
            + (f" (gpu {s.gpu_index})" if s.gpu_index is not None else ""),
            s.name,
        )
        for s in merged_runs(scheduler)
    ]


# What the Progress tab's log box is sent: enough to read what the run is
# doing now, not the whole file. It used to be `tail_lines`' 4000-line /
# 2 MB default, into a 24-line box, once a second, per open view — a real
# run's log tails to ~330 KB, and several of those a second down one SSE
# connection through a pod proxy is what made every other click on the page
# feel hung. The whole log is one click away as a file.
_LOG_TAIL_LINES = 300
_LOG_TAIL_BYTES = 256_000


def _log_tail(state: RunState) -> str:
    path = run_log_path(state.output_dir, state.log_path)
    if path is None:
        return ""
    return tail_lines(path, max_lines=_LOG_TAIL_LINES, max_bytes=_LOG_TAIL_BYTES)


# The Results tabs' splat format dropdown (runs.SPLAT_FORMATS), glTF first and the default.
SPLAT_FORMAT_CHOICES = [
    ("glTF (.glb): splat, body, skeleton, cameras in one file", "gltf"),
    ("PLY (.ply): the bare splat", "ply"),
]
_SPLAT_FORMAT_INFO = (
    "glTF: the splat with its body, skeleton and cameras. PLY: the splat alone."
)


def _download_links(archives: List[str]) -> str:
    """`archives` as links onto Gradio's own `file=` route, for a `gr.HTML`.

    Not `gr.File` values: Gradio SHA-256s every file a component is given,
    whole, and copies it into its cache (`save_file_to_cache`) — a second
    full copy of every archive on the volume, and a full read each time a
    run with a built archive was looked at. The `file=` route serves a path
    under `allowed_paths` (`build_server` lists the output directory) as it
    stands, behind the same login as the page, with Range support. Relative,
    so it holds under a proxy's prefix. Empty for no archives.
    """
    items = []
    for archive in archives:
        path = Path(archive)
        try:
            size = f" — {path.stat().st_size / 1e9:.2f} GB"
        except OSError:
            size = ""
        href = html.escape(f"gradio_api/file={quote(str(path.resolve()))}", quote=True)
        items.append(
            f'<li><a href="{href}" download="{html.escape(path.name, quote=True)}">'
            f"{html.escape(path.name)}</a>{size}</li>"
        )
    return f"<ul>{''.join(items)}</ul>" if items else ""


def _result_summary(
    state: RunState, debug: bool = False, fmt: str = DEFAULT_SPLAT_FORMAT, colmap: bool = False,
) -> tuple[str, List[str], Optional[str]]:
    """What the Results tab says about a run: (markdown, final frames, archive).

    `debug` is the tab's "Include debug/" checkbox and `fmt` its splat format:
    the archive reported is the one packaged that way.

    Read-only. The archive is only reported when one is already built and
    current (`existing_result_zip`); building one is the Package button's
    job, so that looking at a run — which the picker now does on every
    switch — never costs a multi-gigabyte copy.
    """
    directory = state.output_dir
    if not directory or not Path(directory).exists():
        return "No output directory yet — pick or start a run first.", [], None

    directories = result_dirs(Path(directory), state.workflow)
    if not directories:
        # Distinguish "still running" from "ran and produced nothing":
        # the second means the export steps were switched off or
        # failed, and looking in the run directory is the next move.
        note = (
            "still running — the exports are the last steps"
            if state.status in ("queued", "running")
            else "the run produced neither; check the Progress tab's step list"
        )
        wanted = ", ".join(
            f"`{sub}/`" for sub in result_subdirs(state.workflow)
        ) or "any deliverable"
        return (
            f"### `{directory}`\n\nNo {wanted} here yet — {note}.",
            gallery_images(directory),
            None,
        )

    lines = []
    packaged = packaged_format(Path(directory), state.workflow, fmt)
    suffix = {"gltf": ".glb", "ply": ".ply"}.get(packaged or "")
    for name, path in sorted(directories.items()):
        if name == COLMAP_DIR and not colmap and len(directories) > 1:
            continue
        if name == "ply":
            files = sorted(f for f in path.glob(f"*{suffix}") if f.is_file()) if suffix else []
            for f in files:
                what = ("the subject file: splat, body, skeleton, cameras" if suffix == ".glb"
                        else "the bare splat")
                lines.append(f"- **`ply/{f.name}`** — {what}, {f.stat().st_size / 1e9:.2f} GB")
            continue
        files = [f for f in path.rglob("*") if f.is_file()]
        size = sum(f.stat().st_size for f in files)
        lines.append(f"- **`{name}/`** — {len(files)} files, {size / 1e9:.2f} GB")
    if run_log_path(Path(directory), state.log_path):
        lines.append("- **`log.txt`** — the log this run wrote")
    if packaged and packaged != fmt:
        lines.append(
            "\n_This run has no glTF subject file, so the .zip carries the bare PLY._"
        )

    archive = existing_result_zip(
        Path(directory), state.workflow, state.log_path, debug=debug, fmt=fmt, colmap=colmap,
    )
    verb = "contains" if archive else "will contain"
    if archive:
        tail = ""
    elif state.status in ("queued", "running"):
        tail = "\n\n_Still running — package it once it ends._"
    else:
        tail = (
            "\n\n_Press **Package .zip** to build it._"
        )
    info = (
        f"### `{directory}`\n\nThe .zip {verb}:\n\n" + "\n".join(lines) + tail
    )
    return info, gallery_images(directory), archive


def _step_rows(state: RunState) -> List[List[Any]]:
    icons = {"pending": "·", "running": "▶", "done": "✓", "failed": "✗", "skipped": "–"}
    return [
        [record.index, icons.get(record.status, "?"), record.step_id, record.step_name,
         f"{record.elapsed:.1f}s" if record.elapsed else ""]
        for record in state.steps
    ]


# --------------------------------------------------------------------------
# the app
# --------------------------------------------------------------------------

def build_app(envs_path: str, gpu_count: Optional[int] = None, open_warning: str = "") -> gr.Blocks:
    scheduler = GpuScheduler(
        gpu_count=gpu_count if gpu_count is not None else detect_gpu_count(),
        work_dir=run_jobs_dir(),
    )
    default_workflow = WORKFLOW_DEFAULT
    # `build_server` mounts it from the same checkout; `build_app` alone
    # (tests) shows the button without the route behind it, harmlessly.
    viewer_on = viewer_dir() is not None

    with gr.Blocks(title="b2c_runner", analytics_enabled=False) as app:
        gr.Markdown("# b2c_runner\nBody2COLMAP pipeline — submit a run, watch it, collect the output.")
        # `launch` sets it when the UI is unguarded and reachable from beyond
        # this machine: the person at the page may never see the server log.
        if open_warning:
            gr.HTML(
                '<div style="background:#b91c1c;color:#fff;padding:0.6em 1em;border-radius:6px;'
                f'font-weight:600">⚠ {html.escape(open_warning)}</div>'
            )
        # A standing way into the viewer's own subject picker, beside the
        # Results tab's per-run button (which needs a run with a subject file).
        if viewer_on:
            gr.HTML(
                f'<div style="text-align:right;font-size:0.9em">'
                f'<a href="{VIEWER_PATH.lstrip("/")}/" target="_blank" rel="noopener">3D viewer ↗</a></div>'
            )

        # Shared across every tab: which run the Progress/Results controls
        # below are currently looking at. A run submitted on the Run tab
        # selects itself here automatically; picking a different one from
        # the dropdown re-points every other tab at it. Its rows are every
        # run on the volume, kept current by the timer wired at the bottom —
        # there is no button to press.
        with gr.Row(equal_height=True):
            run_picker = gr.Dropdown(
                choices=[], value=None, label="Active run",
                scale=4,
            )
            cancel_btn = gr.Button("Cancel run", variant="stop", scale=1)
            cancel_all_btn = gr.Button("Cancel all runs", variant="stop", scale=1)
            clear_btn = gr.Button("Clear runs", variant="secondary", scale=1)
        fleet_out = gr.Markdown()

        # Keeps the app object usable as a handle onto its own scheduler —
        # `launch()` needs it to forward a shutdown signal to every worker
        # this process spawned.
        app._gpu_scheduler = scheduler  # noqa: SLF001

        with gr.Tab("Run"):
            with gr.Row():
                with gr.Column(scale=1):
                    upload_in = gr.File(
                        label="Input",
                        file_types=[".zip", *sorted(IMAGE_SUFFIXES)],
                        file_count="single",
                    )
                    gr.Markdown(
                        "_An image (front/back sheet or frontal photo), or a "
                        ".zip of `name.jpg` + `name.txt` pairs for one run each._"
                    )
                    # Every workflow file in pipeline/workflows/, the shipped
                    # default selected. One entry today; the picker stays
                    # (added 2026-09-13 for an experiment since removed) so
                    # a second workflow needs no new wiring. The panel and
                    # the summary follow the pick, and
                    # the per-run overrides are dropped on a change because
                    # they are keyed to the workflow they were drawn for.
                    workflow_in = gr.Dropdown(
                        [p.stem for p in image_workflows()],
                        value=default_workflow,
                        label="Pipeline", interactive=True,
                    )
                    prompt_in = gr.Textbox(
                        label="Subject description",
                        placeholder="a woman in a red jacket",
                        info="Used in the prompt; a .zip pair's .txt overrides it.",
                    )
                    # Only what the user actually changed, in the two
                    # namespaces a run resolves: {"globals": {...},
                    # "steps": {step_id: {...}}}. Everything untouched stays
                    # owned by the workflow file and the step defaults,
                    # which is what keeps output_root's repoint working and
                    # what makes "reset" mean something.
                    param_state = gr.State({"globals": {}, "steps": {}})

                    def _record(scope: str, key: str, param, baseline, step_id=""):
                        """A .change() handler that files one widget's value.

                        A value equal to what the panel was drawn with is
                        *removed* rather than stored, so nudging a control
                        and putting it back leaves nothing pinned.
                        """
                        def handler(raw, state):
                            value = _widget_value(param, raw)
                            state = {
                                "globals": dict(state.get("globals", {})),
                                "steps": {k: dict(v) for k, v in state.get("steps", {}).items()},
                            }
                            bucket = (
                                state["globals"] if scope == "globals"
                                else state["steps"].setdefault(step_id, {})
                            )
                            if value == baseline:
                                bucket.pop(key, None)
                            else:
                                bucket[key] = value
                            return state
                        return handler

                    def _control(param, value, key, scope, step_id=""):
                        """Draw one param and wire it to `param_state`."""
                        widget = _widget_for(param, value, param.title, key=key)
                        widget.change(
                            _record(scope, param.name, param, value, step_id),
                            inputs=[widget, param_state], outputs=[param_state],
                        )
                        return widget

                    # The box a person actually uses, drawn from the
                    # workflow's own `settings:` and the switches of its
                    # `outputs:` (the trained .ply; an `always` output has
                    # none). The 300-odd per-step knobs live in the other
                    # column, behind one fold.
                    @gr.render(inputs=[workflow_in])
                    def render_settings(name):
                        spec, settings, outputs, _steps = workflow_param_panel(name)
                        values = spec.globals

                        switches = [o.as_param() for o in outputs if o.switch]
                        panel = list(settings) + switches
                        # A setting that requires an output's switch (Rig
                        # splat's De-light) is drawn right after that switch.
                        output_names = {o.name for o in switches}
                        followers = [p for p in settings if p.requires in output_names]
                        panel = [p for p in panel if p not in followers]
                        for follower in followers:
                            at = next(i for i, p in enumerate(panel) if p.name == follower.requires)
                            panel.insert(at + 1, follower)
                        plain = [s for s in panel if not s.advanced]
                        advanced = [s for s in panel if s.advanced]

                        def draw(param):
                            return _control(
                                param, values.get(param.name, param.default),
                                f"{name}:globals:{param.name}", "globals",
                            )

                        with gr.Accordion("Settings", open=True):
                            if not plain and not advanced:
                                gr.Markdown("_This pipeline declares no settings._")
                            # The workflow's `profiles:`: picking one sets the
                            # controls it names (their own .change handlers file
                            # the values in param_state, as if set by hand);
                            # Custom leaves them as they are. Editing any
                            # setting by hand afterwards drops the picker
                            # back to Custom.
                            profile_in = None
                            if spec.profiles:
                                profile_in = gr.Dropdown(
                                    choices=[(p.title, p.name) for p in spec.profiles]
                                    + [("Custom", CUSTOM_PROFILE)],
                                    value=CUSTOM_PROFILE, label="Quality profile",
                                    info=" ".join(
                                        [f"{p.title}: {' '.join(p.help.split())}" for p in spec.profiles]
                                        + ["Custom: your own settings."]
                                    ),
                                    interactive=True, key=f"{name}:profile",
                                )
                            controls = {}
                            for param in plain:
                                controls[param.name] = draw(param)
                            if advanced:
                                with gr.Accordion("More settings", open=False):
                                    for param in advanced:
                                        controls[param.name] = draw(param)

                            # `requires:` on a setting or an output: a knob
                            # only meaningful behind another switch is drawn
                            # greyed out while it is off and follows it — or,
                            # when both sit in the main panel, is hidden while
                            # it is off (Hair detailer under Face detailer).
                            # The run-side half is the steps' own `when:`
                            # and, for an output, `resolve_outputs`.
                            requires = {s.name: s.requires for s in settings}
                            requires.update({o.name: o.requires for o in outputs if o.switch})
                            plain_names = {p.name for p in plain}
                            for param in panel:
                                source_name = requires.get(param.name) or ""
                                source = controls.get(source_name)
                                if source is None:
                                    continue
                                attr = ("visible" if param.name in plain_names and source_name in plain_names
                                        else "interactive")
                                setattr(controls[param.name], attr, truthy(values.get(source_name)))
                                source.change(
                                    lambda on, attr=attr: gr.update(**{attr: truthy(on)}),
                                    inputs=[source], outputs=[controls[param.name]],
                                )

                            if profile_in is not None:
                                knobs = {p.name: p for p in panel}
                                covered = sorted({
                                    key for profile in spec.profiles
                                    for key in profile.settings if key in controls
                                })
                                wanted = {
                                    profile.name: {
                                        key: spec.coerce_global(key, value)
                                        for key, value in profile.settings.items()
                                        if key in controls
                                    }
                                    for profile in spec.profiles
                                }

                                def apply_profile(choice):
                                    values = wanted.get(choice)
                                    if values is None:
                                        return [gr.update() for _ in covered]
                                    return [
                                        gr.update(value=_widget_display(knobs[key], values[key]))
                                        if key in values else gr.update()
                                        for key in covered
                                    ]

                                profile_in.change(
                                    apply_profile, inputs=[profile_in],
                                    outputs=[controls[key] for key in covered],
                                )

                                # Any setting edited by hand (.input: the
                                # person, not a profile's own gr.update)
                                # means the panel is no longer the profile.
                                for control in controls.values():
                                    control.input(
                                        lambda: gr.update(value=CUSTOM_PROFILE),
                                        inputs=None, outputs=[profile_in],
                                    )

                    start_btn = gr.Button("Start run", variant="primary")
                with gr.Column(scale=1):
                    summary_out = gr.Markdown(workflow_summary(default_workflow))

                    # Everything the pipeline did not promote to a setting:
                    # one accordion per step, each holding that step's own
                    # declared params. Folded away by default and folded
                    # again inside — this is ~300 controls, and the reason
                    # the Settings box exists.
                    with gr.Accordion("Per-step settings", open=False):
                        gr.Markdown("_Expert knobs. • marks a value the pipeline sets._")

                        @gr.render(inputs=[workflow_in])
                        def render_steps(name):
                            _spec, _settings, _outputs, step_entries = (
                                workflow_param_panel(name)
                            )
                            for entry in step_entries:
                                label = f"{entry['id']}  ({entry['step']})"
                                with gr.Accordion(label, open=False):
                                    # Params wired to a setting are dropped, not
                                    # drawn read-only: the mirror never tracked
                                    # the Settings control, so it only ever added
                                    # a stale, confusing second value.
                                    refs = entry["global_refs"]
                                    plain = [p for p in entry["params"]
                                             if not p.advanced and p.name not in refs]
                                    advanced = [p for p in entry["params"]
                                                if p.advanced and p.name not in refs]

                                    def draw(param, entry=entry, name=name):
                                        overridden = param.name in entry["overrides"]
                                        value = (
                                            entry["overrides"][param.name] if overridden
                                            else param.default
                                        )
                                        widget = _widget_for(
                                            param, value,
                                            param.title + (" •" if overridden else ""),
                                            key=f"{name}:steps:{entry['id']}:{param.name}",
                                        )
                                        widget.change(
                                            _record("steps", param.name, param, value,
                                                    entry["id"]),
                                            inputs=[widget, param_state],
                                            outputs=[param_state],
                                        )

                                    for param in plain:
                                        draw(param)
                                    if advanced:
                                        with gr.Accordion("Advanced", open=False):
                                            for param in advanced:
                                                draw(param)

        with gr.Tab("Animate"):
            wire_animate = animate_tab(scheduler, envs_path, viewer_on, _download_links)

        with gr.Tab("Progress"):
            status_out = gr.Markdown(_format_status(RunState()))
            progress_out = gr.Slider(
                minimum=0, maximum=1, value=0, label="Progress", interactive=False,
            )
            steps_out = gr.Dataframe(
                headers=["#", "", "id", "step", "time"],
                datatype=["number", "str", "str", "str", "str"],
                interactive=False,
                label="Steps",
            )
            log_out = gr.Textbox(
                label=f"Log (last {_LOG_TAIL_LINES} lines)", lines=24, max_lines=24,
                autoscroll=True, interactive=False,
            )
            log_file = gr.File(label="Full log", visible=False)
            gr.Markdown("_Closing the page does not stop a run; pick it again from **Active run**._")

        with gr.Tab("Results"):
            results_info = gr.Markdown()
            with gr.Row():
                package_btn = gr.Button("Package .zip", variant="primary", scale=1)
                results_format_in = gr.Dropdown(
                    choices=SPLAT_FORMAT_CHOICES, value=DEFAULT_SPLAT_FORMAT,
                    label="Splat format", info=_SPLAT_FORMAT_INFO, scale=1,
                )
                results_colmap_in = gr.Checkbox(
                    value=False, label="Include COLMAP data", scale=1,
                    info="The colmap/ dataset; off = splat + log only.",
                )
                results_debug_in = gr.Checkbox(
                    value=False, label="Include debug/", scale=1,
                    info="Intermediate files, hundreds of MB.",
                )
                # Links, not gr.File: see `_download_links`.
                results_zip = gr.HTML(label="Result (.zip)", scale=3)
            # b2cviewer on this run's subject file, in a browser tab of its
            # own (`pipeline/viewer.py`); shown when both exist.
            results_viewer = gr.Button(
                "Open in 3D viewer ↗", link_target="_blank", visible=False,
            )
            results_gallery = gr.Gallery(label="Final frames", columns=6, height=400)

            gr.Markdown(
                f"### Per-step frames\n_{PREVIEW_FRAMES} frames after each step that changed them._"
            )
            preview_step_in = gr.Dropdown(
                choices=[PREVIEW_ALL], value=PREVIEW_ALL, label="Step",
            )
            preview_gallery_out = gr.Gallery(
                label="Per-step frames", columns=PREVIEW_FRAMES, height=600,
                object_fit="contain",
            )

        with gr.Tab("All results"):
            gr.Markdown(
                "_One .zip per finished run, as on the Results tab._"
            )
            with gr.Row():
                all_refresh = gr.Button(
                    "Scan and package everything", variant="primary", scale=2)
                all_format_in = gr.Dropdown(
                    choices=SPLAT_FORMAT_CHOICES, value=DEFAULT_SPLAT_FORMAT,
                    label="Splat format", info=_SPLAT_FORMAT_INFO, scale=1,
                )
                bundle_in = gr.Checkbox(
                    value=False, label="Also build one combined .zip", scale=1,
                    info="Uses as much disk again as the per-run archives.",
                )
                all_colmap_in = gr.Checkbox(
                    value=False, label="Include COLMAP data", scale=1,
                )
                all_debug_in = gr.Checkbox(
                    value=False, label="Include debug/", scale=1,
                )
            all_info = gr.Markdown()
            all_table = gr.Dataframe(
                headers=["", "run", "finished", "contents", "size"],
                datatype=["str", "str", "str", "str", "str"],
                interactive=False, label="Completed runs",
            )
            all_files = gr.HTML(label="Result archives — one per run")
            bundle_out = gr.HTML(label="Everything in one .zip", visible=False)
            all_gallery = gr.Gallery(
                label="One frame per run", columns=6, height=300,
                object_fit="contain",
            )

        with gr.Tab("Models"):
            gr.Markdown(
                "_Downloaded at startup; a run waits for the ones it needs._"
            )
            models_refresh = gr.Button("Refresh", variant="primary")
            models_out = gr.Dataframe(
                headers=["", "model", "size", "needed by", "detail"],
                datatype=["str", "str", "str", "str", "str"],
                interactive=False,
            )

        with gr.Tab("Doctor"):
            gr.Markdown(
                "_Checks the GPU, rendering, environments, model access and disk space._"
            )
            doctor_btn = gr.Button("Run checks", variant="primary")
            doctor_out = gr.Code(label="Report", lines=30)

        # Gradio 6.25's Gallery: its fullscreen button puts the component's
        # block into browser fullscreen, and closing the enlarged image
        # never leaves it — the page is left showing a fullscreened
        # thumbnail grid, and the only way out is to open another image and
        # press minimise. Its own code has no `exitFullscreen` at all, so
        # the call is made here, on every gallery, the moment a preview
        # closes. Frontend-only: no round trip, nothing to queue.
        for gallery in (results_gallery, preview_gallery_out, all_gallery):
            gallery.preview_close(None, js=_EXIT_FULLSCREEN_JS)

        # -- wiring --------------------------------------------------------
        #
        # One function paints everything the page shows about the selected
        # run, and three short events call it: the page load, a change of
        # the Active-run picker, and a two-second timer. Nothing streams.
        #
        # The previous shape — a per-button generator that polled until the
        # run ended — was the source of most of what made this page feel
        # broken. Started from two different buttons it ran twice, each
        # painting a different run into the same outputs on alternating
        # seconds; it was never cancelled, so switching runs added a third;
        # a button whose generator was still running silently ignored the
        # next click (Gradio's default `trigger_mode="once"`); and a fifth
        # copy queued forever behind four immortal ones. A timer tick is one
        # short event, Gradio drops a tick whose predecessor is still
        # pending, and there is nothing to cancel because nothing lingers.
        #
        # `memo` is per-session bookkeeping so a tick sends only what
        # changed: a finished run costs a few hundred bytes every two
        # seconds, not a repaint of every table and gallery on the page.
        memo = gr.State({})
        view_outputs = [
            fleet_out, status_out, progress_out, steps_out, log_out, log_file,
            results_info, results_gallery, results_zip, results_viewer,
            preview_step_in, preview_gallery_out, memo,
        ]

        def view(run_name: Optional[str], memo: Optional[dict], step_filter: str,
                 debug: bool, force: bool, fmt: str = DEFAULT_SPLAT_FORMAT,
                 colmap: bool = False) -> tuple:
            """Everything about `run_name`, or `gr.update()` where nothing moved.

            `force` repaints regardless — the page load and a picker change,
            where the previous contents belonged to another run. A tick
            repaints the live parts of a running run, and anything at all
            only when the run's status, step or completion changed (`sig`).
            """
            memo = dict(memo or {})
            keep = gr.update()
            run_name = run_name or ""
            state = (find_run(scheduler, run_name) if run_name else None) or RunState()
            live = state.status in ("queued", "running")
            fmt = fmt or DEFAULT_SPLAT_FORMAT
            sig = [run_name, state.status, state.current, state.total, int(state.finished),
                   bool(debug), fmt, bool(colmap)]
            stale = force or sig != memo.get("sig")

            fleet = _fleet_status(scheduler)
            fleet_upd = keep if fleet == memo.get("fleet") else fleet
            memo["fleet"] = fleet

            if stale or live:
                status_upd = _format_status(state)
                progress_upd = gr.update(
                    value=(state.current / state.total) if state.total else 0
                )
                steps_upd = _step_rows(state)
                text = _log_tail(state)
                log_sig = [run_name, len(text), hash(text)]
                log_upd = keep if log_sig == memo.get("log") else text
                memo["log"] = log_sig

                choices = preview_step_choices(state)
                chosen = step_filter if step_filter in choices else PREVIEW_ALL
                items = preview_gallery(state, chosen)
                preview_sig = [choices, chosen, [path for path, _ in items]]
                if preview_sig == memo.get("previews"):
                    filter_upd = previews_upd = keep
                else:
                    filter_upd = gr.update(choices=choices, value=chosen)
                    previews_upd = items
                memo["previews"] = preview_sig
            else:
                status_upd = progress_upd = steps_upd = log_upd = keep
                filter_upd = previews_upd = keep

            if stale:
                info_upd, frames_upd, archive = _result_summary(state, bool(debug), fmt, bool(colmap))
                zip_upd = _download_links([archive] if archive else [])
                viewable = viewer_on and has_subject_file(state.output_dir)
                viewer_upd = gr.update(
                    link=viewer_link(state.name) if viewable else None, visible=viewable,
                )
                path = run_log_path(state.output_dir, state.log_path)
                log_file_upd = gr.update(
                    value=str(path) if path else None, visible=path is not None,
                )
            else:
                info_upd = frames_upd = zip_upd = viewer_upd = log_file_upd = keep
            memo["sig"] = sig

            return (
                fleet_upd, status_upd, progress_upd, steps_upd, log_upd, log_file_upd,
                info_upd, frames_upd, zip_upd, viewer_upd, filter_upd, previews_upd, memo,
            )

        def on_tick(run_name, memo, step_filter, debug=False, fmt=DEFAULT_SPLAT_FORMAT, colmap=False):
            *painted, memo = view(run_name, memo, step_filter, debug, force=False, fmt=fmt, colmap=colmap)
            # The picker's rows carry each run's status icon, so they move
            # as runs start and finish; resent only then, so an open
            # dropdown is not redrawn under the pointer every two seconds.
            choices = _run_choices(scheduler)
            picker = gr.update() if choices == memo.get("choices") else gr.update(choices=choices)
            memo["choices"] = choices
            return (picker, *painted, memo)

        def on_load(run_name, memo, step_filter, debug=False, fmt=DEFAULT_SPLAT_FORMAT, colmap=False):
            """A fresh page: every run on the volume, the most recent selected."""
            choices = _run_choices(scheduler)
            names = [value for _, value in choices]
            selected = run_name if run_name in names else (names[0] if names else None)
            *painted, memo = view(selected, memo, step_filter, debug, force=True, fmt=fmt, colmap=colmap)
            memo["choices"] = choices
            return (gr.update(choices=choices, value=selected), *painted, memo)

        def on_change(run_name, memo, step_filter, debug=False, fmt=DEFAULT_SPLAT_FORMAT, colmap=False):
            return view(run_name, memo, step_filter, debug, force=True, fmt=fmt, colmap=colmap)

        timer = gr.Timer(2.0)
        timer.tick(
            on_tick, inputs=[run_picker, memo, preview_step_in, results_debug_in, results_format_in, results_colmap_in],
            outputs=[run_picker, *view_outputs],
        )
        app.load(
            on_load, inputs=[run_picker, memo, preview_step_in, results_debug_in, results_format_in, results_colmap_in],
            outputs=[run_picker, *view_outputs], show_progress="hidden",
        )
        wire_animate(timer, app, run_picker, _run_choices)
        # `.change`, not `.input`: a run submitted below selects itself
        # programmatically, and that has to repaint too.
        run_picker.change(
            on_change, inputs=[run_picker, memo, preview_step_in, results_debug_in, results_format_in, results_colmap_in],
            outputs=view_outputs, show_progress="hidden",
        )
        preview_step_in.change(
            on_change, inputs=[run_picker, memo, preview_step_in, results_debug_in, results_format_in, results_colmap_in],
            outputs=view_outputs, show_progress="hidden",
        )
        results_debug_in.change(
            on_change, inputs=[run_picker, memo, preview_step_in, results_debug_in, results_format_in, results_colmap_in],
            outputs=view_outputs, show_progress="hidden",
        )
        results_colmap_in.change(
            on_change, inputs=[run_picker, memo, preview_step_in, results_debug_in, results_format_in, results_colmap_in],
            outputs=view_outputs, show_progress="hidden",
        )
        results_format_in.change(
            on_change, inputs=[run_picker, memo, preview_step_in, results_debug_in, results_format_in, results_colmap_in],
            outputs=view_outputs, show_progress="hidden",
        )

        def on_start(upload_file, prompt, params, workflow):
            params = params or {}
            if not upload_file:
                raise gr.Error(
                    "Upload something: a .zip of image/prompt pairs, or a "
                    "single image (a front/back sheet or one frontal photo)."
                )
            path = upload_file if isinstance(upload_file, str) else upload_file.name
            # Everything from here down is `pipeline.runs`, which the HTTP
            # API calls the same way. Its refusals are `SubmitError`s whose
            # message is already a sentence to show someone; this is the one
            # place they become a toast.
            try:
                plan = resolve_upload(path, prompt or "")
                names = submit_runs(
                    scheduler, plan,
                    params.get("globals"), params.get("steps"),
                    envs_path=envs_path, workflow=workflow or default_workflow,
                )
            except SubmitError as exc:
                raise gr.Error(str(exc)) from None
            # Point the shared picker at the first run — its `.change`
            # paints the Progress and Results tabs — the rest are one
            # dropdown-hop away and already fanning out across the other GPUs.
            return gr.update(choices=_run_choices(scheduler), value=names[0])

        start_btn.click(
            on_start,
            inputs=[upload_in, prompt_in, param_state, workflow_in],
            outputs=[run_picker],
        )

        # A different pipeline: a different summary, and no overrides —
        # the ones filed were against the other file's settings and step
        # ids, and `submit_runs` would refuse them by name.
        workflow_in.change(
            lambda name: (workflow_summary(name), {"globals": {}, "steps": {}}),
            inputs=[workflow_in], outputs=[summary_out, param_state],
        )

        def on_cancel(run_name: Optional[str]) -> None:
            live = scheduler.snapshot(run_name) if run_name else RunState()
            if live.name != run_name or live.status not in ("queued", "running"):
                # Only this server's own scheduler can stop a run; a run
                # found on the volume, or one already over, has no process
                # here to signal.
                gr.Warning(f"`{run_name or '(none)'}` is not running in this server.")
                return
            scheduler.cancel(run_name)
            gr.Info(f"Cancelling `{run_name}` — the Progress tab shows it stop.")

        cancel_btn.click(on_cancel, inputs=[run_picker], outputs=[])

        def on_cancel_all() -> None:
            names = scheduler.cancel_all()
            if not names:
                gr.Warning("No runs are queued or running in this server.")
                return
            gr.Info(f"Cancelling {len(names)} run(s): "
                    + ", ".join(f"`{n}`" for n in names))

        cancel_all_btn.click(on_cancel_all, inputs=[], outputs=[])

        def on_clear(run_name: Optional[str]):
            names = clear_finished_runs(scheduler)
            if not names:
                gr.Warning("No finished, failed or cancelled runs to clear.")
                return gr.update()
            gr.Info(f"Deleted {len(names)} run(s) and their results.")
            choices = _run_choices(scheduler)
            keep = run_name if run_name in {value for _label, value in choices} else None
            return gr.update(choices=choices, value=keep)

        clear_btn.click(on_clear, inputs=[run_picker], outputs=[run_picker])

        def on_package(run_name: Optional[str], debug: bool = False, fmt: str = DEFAULT_SPLAT_FORMAT,
                       colmap: bool = False):
            """Build (or reuse) the selected run's archive — the one slow press.

            Separate from looking at a run on purpose: the first archive of
            a fresh 2 GB run is minutes of copying, and it used to happen as
            a side effect of opening the Results tab.
            """
            state = find_run(scheduler, run_name) if run_name else None
            if state is None or not state.output_dir:
                raise gr.Error("Pick a run above first.")
            # Same test the API's /result makes: a status file left at
            # `running` by a container that died is not a running run, but
            # one this scheduler is still watching is.
            if (state.status in ("queued", "running")
                    and scheduler.snapshot(run_name).name == run_name):
                raise gr.Error(
                    "Still running — the exports are its last steps; package it "
                    "once it ends."
                )
            archive = build_result_zip(
                Path(state.output_dir), state.workflow, state.log_path, reuse=True,
                debug=bool(debug), fmt=fmt or DEFAULT_SPLAT_FORMAT, colmap=bool(colmap),
            )
            if not archive:
                raise gr.Error("This run produced no deliverables to package.")
            info, _frames, _archive = _result_summary(state, bool(debug), fmt or DEFAULT_SPLAT_FORMAT, bool(colmap))
            return info, _download_links([archive])

        package_btn.click(
            on_package, inputs=[run_picker, results_debug_in, results_format_in, results_colmap_in],
            outputs=[results_info, results_zip],
        )

        def on_all_results(bundle: bool, debug: bool, fmt: str = DEFAULT_SPLAT_FORMAT, colmap: bool = False):
            """Package every finished run on the volume, streaming as it goes.

            A generator, unlike everything else on the page: the first press
            on a volume holding a dozen runs copies tens of gigabytes, and a
            button that returns nothing for four minutes is indistinguishable
            from a hung one. It ends when the packaging does, so it cannot
            linger the way the old polling generators did.

            The archives go out as links (`_download_links`), in the last
            yield only. They were `gr.File` values streamed with every yield,
            and Gradio hashed the whole growing list each time: 63 runs of
            0.6 GB hashed ~1.2 TB to write 38 GB, 2 s per run at the start and
            90 s at the end (2026-10-09).
            """
            icons = {"done": "✅", "failed": "❌", "cancelled": "⛔",
                     "unknown": "•"}
            fmt = fmt or DEFAULT_SPLAT_FORMAT
            runs = completed_runs()
            if not runs:
                yield ("No finished run on this volume has produced "
                       "deliverables yet.", [], None,
                       gr.update(visible=False, value=None), [])
                return

            rows: List[List[Any]] = []
            archives: List[str] = []
            thumbs: List[Any] = []
            for index, state in enumerate(runs, 1):
                yield (
                    f"Packaging **{index} of {len(runs)}** — `{state.name}`…",
                    rows, gr.update(), gr.update(), thumbs,
                )
                contents, size = run_contents(state, bool(debug), fmt, bool(colmap))
                archive = build_result_zip(
                    Path(state.output_dir), state.workflow, state.log_path,
                    reuse=True, debug=bool(debug), fmt=fmt, colmap=bool(colmap),
                )
                if archive:
                    archives.append(archive)
                when = run_recency(state)
                rows.append([
                    icons.get(state.status, "?"), state.name,
                    time.strftime("%Y-%m-%d %H:%M", time.localtime(when)) if when else "",
                    contents, f"{size / 1e9:.2f} GB",
                ])
                # One frame is enough to tell which subject a run was; the
                # whole point of this tab is not opening each one to find out.
                frames = gallery_images(state.output_dir)
                if frames:
                    thumbs.append((frames[0], state.name))

            packaged = sum(Path(a).stat().st_size for a in archives)
            info = [
                f"**{len(archives)} of {len(runs)}** runs packaged · "
                f"{packaged / 1e9:.2f} GB of archives in `{output_dir()}`."
            ]
            combined = gr.update(visible=False, value=None)
            if bundle:
                yield ("Building the combined .zip…", rows, gr.update(),
                       gr.update(), thumbs)
                path = build_bundle_zip(runs, reuse=True, debug=bool(debug), fmt=fmt, colmap=bool(colmap))
                if path:
                    combined = gr.update(visible=True, value=_download_links([path]))
                    info.append(
                        f"`{bundle_path(fmt).name}` holds all {len(archives)} under "
                        "`<run name>/`.")
            yield "\n\n".join(info), rows, _download_links(archives), combined, thumbs

        all_refresh.click(
            on_all_results, inputs=[bundle_in, all_debug_in, all_format_in, all_colmap_in],
            outputs=[all_info, all_table, all_files, bundle_out, all_gallery],
        )

        def on_models():
            from .models import read_status

            icons = {"ready": "✓", "fetching": "⏳", "pending": "·", "failed": "✗"}
            known = registry()
            return [
                [icons.get(str(entry["status"]), "?"), key,
                 f"{known[key].approx_gb:.1f} GB",
                 ", ".join(known[key].steps),
                 str(entry.get("detail", ""))[:80]]
                for key, entry in sorted(read_status().items())
            ]

        models_refresh.click(on_models, outputs=models_out)

        def on_doctor():
            from .doctor import format_report, run_checks

            return format_report(run_checks(load_envs(envs_path)), verbose=True)

        doctor_btn.click(on_doctor, outputs=doctor_out)

    return app


def build_server(
    envs_path: str = "", gpu_count: Optional[int] = None, serve_api: bool = True,
    open_warning: str = "",
) -> "fastapi.FastAPI":
    """The whole server: the HTTP API, then the Gradio UI mounted under it.

    One process on one port, sharing one `GpuScheduler` — which is the
    point. A second process with a scheduler of its own would start a run on
    a card this one already had busy, and neither would know.

    **Order matters.** `gr.mount_gradio_app` ends in `app.mount("/", ...)`,
    a Starlette mount that matches every path there is; Starlette walks its
    routes in registration order, so the API has to be attached first or it
    is unreachable — with no error, just the UI's 404 page where JSON should
    be. `tests/test_api.py` pins that.

    Auth is one shared token, `B2C_API_TOKEN`. The API requires it as a
    bearer header; the UI takes it as the password on Gradio's own login
    form (username `b2c`), which is a browser-shaped way to present the same
    secret. With no token set, neither is guarded and the API is not served
    at all — a dev box needs no ceremony, and a pod that forgets the
    variable serves nothing new rather than serving everything openly.
    """
    import contextlib

    import fastapi

    from .api import (
        API_PREFIX, SHUTDOWN_COMMAND_ENV, TOKEN_ENV, ShutdownController,
        add_schema_route, api_token, build_router, shutdown_command,
    )
    from .cli import DEFAULT_ENVS

    envs_path = envs_path or DEFAULT_ENVS
    blocks = build_app(envs_path, gpu_count=gpu_count, open_warning=open_warning)
    scheduler: GpuScheduler = blocks._gpu_scheduler  # noqa: SLF001
    token = api_token()

    # queue() is what makes the streaming generators above work at all. The
    # concurrency limit is UI-event concurrency (how many browser
    # connections Gradio itself services at once), unrelated to how many
    # GPU workers the scheduler runs — that is bounded by `gpu_count`.
    blocks.queue(default_concurrency_limit=4)

    # Nothing forwards SIGTERM/SIGINT to a child this process spawned with
    # `subprocess.Popen` on its own — Python does not do that for you. On a
    # pod stop, without this, every in-flight `pipeline.run_worker` would be
    # orphaned holding a CUDA context until the container's whole cgroup is
    # torn down. It hangs off the server's lifespan rather than off
    # `signal.signal` because uvicorn installs handlers of its own the
    # moment it starts, and the last one to register wins.
    @contextlib.asynccontextmanager
    async def lifespan(_app):
        yield
        logger.info("shutting down; stopping %d GPU worker slot(s)", scheduler.gpu_count)
        scheduler.shutdown()

    server = fastapi.FastAPI(
        title="b2c_runner",
        description="Submit a Body2COLMAP run, watch it, collect the output.",
        # Both off: FastAPI would serve them from the app, outside the
        # router's token check, advertising every route of a guarded API on
        # a public pod URL. `add_schema_route` puts the schema back behind
        # the guard.
        openapi_url=None,
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
    )

    shutdown = ShutdownController(scheduler)
    if not serve_api:
        logger.info("HTTP API disabled by --no-api; serving the web UI alone")
    elif token:
        server.include_router(
            build_router(scheduler, envs_path, shutdown), prefix=API_PREFIX,
        )
        add_schema_route(server, API_PREFIX)
        logger.info("HTTP API on %s (bearer %s), schema at %s/openapi.json",
                    API_PREFIX, TOKEN_ENV, API_PREFIX)
        command = shutdown_command()
        logger.info(
            "%s: %s", SHUTDOWN_COMMAND_ENV,
            command or "(unset — POST /shutdown stops this container and nothing else)",
        )
    else:
        logger.warning(
            "%s is not set: the HTTP API is not being served and the web UI is "
            "unauthenticated. Set it to enable both.", TOKEN_ENV,
        )

    # Keeps the app usable as a handle onto the scheduler it drives, the
    # way `build_app` does for the Blocks — `launch` needs it to stop the
    # workers before uvicorn starts waiting on connections.
    server.state.gpu_scheduler = scheduler
    server.state.shutdown = shutdown

    # Also before the Gradio mount, and like the API outside its login —
    # `guard_viewer` below puts it back behind that login.
    viewer_on = mount_viewer(server, lambda: merged_runs(scheduler))

    server = gr.mount_gradio_app(
        server, blocks, "/",
        auth=("b2c", token) if token else None,
        auth_message="Sign in with the pod's B2C_API_TOKEN as the password.",
        show_error=True,
        # Uploads and result downloads live on the volume, which is outside
        # Gradio's default allowlist (its own temp dir plus the cwd).
        allowed_paths=[str(data_dir()), str(output_dir()), str(upload_dir())],
    )
    if viewer_on and token:
        guard_viewer(server)
    return server


# What the host side publishes the UI on, when that is not `--host`: inside a
# container the server listens on 0.0.0.0 and the port publish decides who
# reaches it (docker-compose.yml sets this from B2C_BINDTO).
PUBLISHED_ENV = "B2C_PUBLISHED_ON"


def _is_loopback(host: str) -> bool:
    import ipaddress

    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def exposure(host: str, share: bool) -> str:
    """Who beyond this machine can reach the UI, in words; "" when only this machine can."""
    if share:
        return "a public gradio.live URL (--share): anyone on the internet who has the link"
    published = os.environ.get(PUBLISHED_ENV) or host
    if _is_loopback(published):
        return ""
    return f"{published}: anyone who can reach this machine's network"


def launch(
    host: str = "127.0.0.1", port: int = 7860, envs_path: str = "", share: bool = False,
    gpu_count: Optional[int] = None, serve_api: bool = True,
) -> None:
    """Serve until stopped, and take the GPU workers down first when it is.

    The signal handlers are ours rather than uvicorn's, and they run
    `scheduler.shutdown()` *before* asking uvicorn to wind down. That order
    is the whole point. A shutdown hook on the ASGI lifespan is not enough:
    uvicorn runs lifespan shutdown only after its graceful phase, which
    loops while any connection is still open — and every open browser tab
    holds Gradio's one SSE connection per session (`/queue/data`) for as
    long as the page is up, timer or no timer. So a pod stop with one tab
    open would sit in graceful shutdown until SIGKILL, and every in-flight
    `pipeline.run_worker` would be orphaned holding a CUDA context: exactly
    the failure the handler exists to prevent, reintroduced by moving it.
    The lifespan hook stays as well, for the shutdowns no signal announces.

    `timeout_graceful_shutdown` bounds the wait in any case — that
    connection is held by design and will not close on its own.
    """
    import signal

    import uvicorn

    from .api import TOKEN_ENV, api_token

    reach = exposure(host, share)
    open_warning = ""
    if reach and not api_token():
        open_warning = (f"This UI has no login and is reachable on {reach}. "
                        f"Anyone there can start runs and download every result. Set {TOKEN_ENV}.")
        _shout(open_warning)
    elif share:
        _shout(f"--share serves this UI on {reach}; only the {TOKEN_ENV} login stands in the way.")

    server = build_server(envs_path, gpu_count=gpu_count, serve_api=serve_api, open_warning=open_warning)
    scheduler: GpuScheduler = server.state.gpu_scheduler

    config = uvicorn.Config(
        server, host=host, port=port, timeout_graceful_shutdown=10,
    )
    running = uvicorn.Server(config)
    # The one thing `POST /api/v1/shutdown` cannot work out for itself.
    # Same `should_exit` the signal handler below sets, so a requested stop
    # and a SIGTERM wind down through exactly one path.
    server.state.shutdown.bind(lambda: setattr(running, "should_exit", True))
    # Uvicorn installs its own through `loop.add_signal_handler`, which
    # would replace anything set here; telling it not to is the supported
    # way to embed it.
    running.install_signal_handlers = lambda: None

    def _stop(signum, _frame) -> None:
        logger.info("received signal %s; stopping %d GPU worker slot(s)",
                    signum, scheduler.gpu_count)
        scheduler.shutdown()
        running.should_exit = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    logger.info("serving on http://%s:%d", host, port)
    if share:
        _open_tunnel(host, port)
    running.run()


def _shout(message: str) -> None:
    """A warning boxed in the log, where a one-line WARNING scrolls past unread."""
    bar = "!" * 78
    logger.warning("\n%s\n!! WARNING: %s\n%s", bar, message, bar)


def _open_tunnel(host: str, port: int) -> None:
    """`--share`'s gradio.live tunnel, which `mount_gradio_app` has no flag for.

    A development convenience — on a pod the access path is the provider's
    own proxy — so a tunnel that cannot be set up is logged and stepped
    over. Reaching past `Blocks.launch()` for it means reaching into
    Gradio's internals; failing to serve at all because that moved would be
    a much worse trade than losing the tunnel.
    """
    import secrets

    try:
        from gradio import networking

        url = networking.setup_tunnel(host, port, secrets.token_urlsafe(32), None, None)
    except Exception:
        logger.warning("could not open a share tunnel; serving locally only", exc_info=True)
        return
    logger.info("share tunnel: %s", url)
