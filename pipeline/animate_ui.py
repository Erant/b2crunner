"""The Animate tab: a video's motion on a rigged subject.

A browser's view of `runs.submit_animation` and what its run leaves (`animation.json`, the clip, the preview video);
the motion is b2crig's, the picture b2cviewer's, embedded with its own page's `?subject=&clip=`.
"""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import quote

import gradio as gr

from .gpu_scheduler import GpuScheduler
from .run_state import RunState
from .runs import ANIMATE_WORKFLOW, VIDEO_SUFFIXES, SubmitError, find_run, merged_runs, submit_animation
from .steps.animate_subject import RECORD
from .steps.video_motion import MAX_SECONDS, PREVIEW
from .subjects import Subject, rigged_subjects
from .viewer import viewer_link

STEP_LABELS = {"read_video": "Reading the video", "find_person": "Finding the person", "fit_body": "Following the body",
               "animate": "Moving the subject"}
ICONS = {"queued": "🕓", "running": "⏳", "done": "✅", "failed": "❌", "cancelled": "⛔"}
NO_SUBJECT = "No rigged subject yet: make one on the **Run** tab with **Rig splat** on."


def subject_choices(subjects: List[Subject]) -> List[Tuple[str, str]]:
    return [(s.run + (" · face" if s.face else ""), s.run) for s in subjects if not s.problem]


def subject_note(subjects: List[Subject]) -> str:
    """What the picker leaves out, and why."""
    left_out = [s for s in subjects if s.problem]
    if not subjects:
        return NO_SUBJECT
    if not left_out:
        return ""
    return f"_{len(left_out)} more cannot be animated, e.g. `{left_out[0].run}`: {left_out[0].problem}._"


def animation_choices(runs: List[RunState]) -> List[Tuple[str, str]]:
    return [(f"{ICONS.get(s.status, '•')} {s.name}", s.name) for s in runs if s.workflow == ANIMATE_WORKFLOW]


def progress_text(state: RunState) -> str:
    if not state.name:
        return ""
    if state.status == "queued":
        return "🕓 Waiting for a free GPU."
    if state.status == "running":
        if state.message.startswith("waiting for model"):
            return f"⏳ {state.message}"
        step = state.steps[state.current - 1].step_id if 0 < state.current <= len(state.steps) else ""
        return f"⏳ **{STEP_LABELS.get(step, 'Starting')}** ({max(state.current, 1)} of {state.total or len(STEP_LABELS)})"
    if state.status == "done":
        record = read_record(state)
        error = record.get("report", {}).get("face", {}).get("error")
        return "✅ Done." + (" The face could not be followed in this video, so only the body moves." if error else "")
    if state.status == "cancelled":
        return "⛔ Cancelled."
    return f"❌ {state.message or 'Failed'}\n\n_The full log is on the Progress tab._"


def read_record(state: RunState) -> Dict[str, Any]:
    try:
        return json.loads((Path(state.output_dir) / RECORD).read_text())
    except (OSError, TypeError, ValueError):
        return {}


def result_view(state: RunState, viewer_on: bool, links: Callable[[List[str]], str]) -> Tuple[Optional[str], str, str]:
    """(the preview video, the viewer's frame, the download link) of an animation run."""
    preview = Path(state.output_dir) / "video" / PREVIEW if state.output_dir else None
    shown = str(preview) if preview and state.status not in ("queued", "running") and preview.is_file() else None
    record = read_record(state) if state.status == "done" else {}
    clip = Path(record.get("clip", ""))
    if not record or not clip.is_file():
        return shown, "", ""
    # <run>/ply/scene.glb: the viewer names a subject after its run
    link = f"{viewer_link(Path(record['subject']).parent.parent.name)}&clip={quote(record['name'], safe='')}"
    full = html.escape(link, quote=True)
    frame = (f'<iframe src="{full}&amp;panel=0" style="width:100%;height:640px;border:0" title="3D viewer"></iframe>'
             f'<div style="text-align:right;font-size:0.9em"><a href="{full}" target="_blank" rel="noopener">'
             f'Open in a page of its own ↗</a></div>') if viewer_on else "_The 3D viewer is not installed here._"
    return shown, frame, links([str(clip)])


def animate_tab(scheduler: GpuScheduler, envs_path: str, viewer_on: bool, links: Callable[[List[str]], str]):
    """Draws the tab's contents; call inside its `gr.Tab`. -> wire(timer, app, run_picker, run_choices), to call with
    the page's own wiring: its clock, and the shared run picker a new animation selects itself in."""
    with gr.Row():
        with gr.Column(scale=1):
            subject_in = gr.Dropdown(choices=[], value=None, label="Subject", info="A rigged splat from an earlier run.")
            note_out = gr.Markdown()
            video_in = gr.File(label="Video", file_types=sorted(VIDEO_SUFFIXES), file_count="single")
            gr.Markdown("_One person, most of the body in view, from a camera that does not move._")
            with gr.Row():
                start_in = gr.Number(value=0, minimum=0, label="Start at (seconds)")
                seconds_in = gr.Number(value=0, minimum=0, maximum=MAX_SECONDS, label="Length (seconds)",
                                       info=f"0: to the end, {MAX_SECONDS:g} at most.")
            face_in = gr.Checkbox(value=True, label="Follow the face", visible=False,
                                  info="Expressions, blinks and gaze too.")
            go = gr.Button("Animate", variant="primary")
        with gr.Column(scale=2):
            animation_in = gr.Dropdown(choices=[], value=None, label="Animation")
            progress_out = gr.Markdown()
            with gr.Row():
                video_out = gr.Video(label="Video", interactive=False, scale=1, height=640)
                with gr.Column(scale=2):
                    viewer_out = gr.HTML()
            links_out = gr.HTML()

    memo = gr.State({})
    result = [progress_out, video_out, viewer_out, links_out]

    def paint(name: Optional[str], memo: dict, force: bool) -> list:
        state = (find_run(scheduler, name) if name else None) or RunState()
        text = progress_text(state)
        progress = gr.update() if text == memo.get("text") and not force else text
        memo["text"] = text
        shown = [state.name, state.status]
        if shown == memo.get("shown") and not force:   # never redraw a viewer someone is looking at
            return [progress, gr.update(), gr.update(), gr.update()]
        memo["shown"] = shown
        return [progress, *result_view(state, viewer_on, links)]

    def refresh(subject, animation, memo, force=False):
        memo = dict(memo or {})
        runs = merged_runs(scheduler)
        subjects, animations = rigged_subjects(runs), animation_choices(runs)
        choices, note = subject_choices(subjects), subject_note(subjects)
        names, runs_shown = [v for _, v in choices], [v for _, v in animations]
        subject = subject if subject in names else (names[0] if names else None)
        animation = animation if animation in runs_shown else (runs_shown[0] if runs_shown else None)
        drawn, listed = [choices, note], animations   # the selections are the page's own: sent only with new rows
        out = [gr.update(choices=choices, value=subject), note] if force or drawn != memo.get("drawn") else [gr.update()] * 2
        out.append(gr.update(choices=animations, value=animation) if force or listed != memo.get("listed") else gr.update())
        memo["drawn"], memo["listed"] = drawn, listed
        return [*out, *paint(animation, memo, force), memo]

    def wire(timer, app, run_picker, run_choices: Callable[[GpuScheduler], list]) -> None:
        everything = [subject_in, note_out, animation_in, *result, memo]
        timer.tick(refresh, inputs=[subject_in, animation_in, memo], outputs=everything, show_progress="hidden")
        app.load(lambda s, a, m: refresh(s, a, m, True), inputs=[subject_in, animation_in, memo], outputs=everything,
                 show_progress="hidden")

        def on_subject(name):
            state = find_run(scheduler, name) if name else None
            return gr.update(visible=any(s.face for s in rigged_subjects([state])) if state else False)

        subject_in.change(on_subject, inputs=[subject_in], outputs=[face_in], show_progress="hidden")

        def on_animation(name, memo):
            memo = dict(memo or {})
            return [*paint(name, memo, False), memo]

        animation_in.change(on_animation, inputs=[animation_in, memo], outputs=[*result, memo], show_progress="hidden")

        def on_go(subject, video, start, seconds, face):
            if not video:
                raise gr.Error("Upload a video first.")
            path = video if isinstance(video, str) else video.name
            try:
                name = submit_animation(scheduler, path, subject or "", {"start": start or 0, "seconds": seconds or 0,
                                                                         "follow_face": bool(face)}, envs_path)
            except SubmitError as exc:
                raise gr.Error(str(exc)) from None
            # the shared picker follows, so Cancel run and the Progress tab are about this run
            return (gr.update(choices=animation_choices(merged_runs(scheduler)), value=name),
                    gr.update(choices=run_choices(scheduler), value=name))

        go.click(on_go, inputs=[subject_in, video_in, start_in, seconds_in, face_in], outputs=[animation_in, run_picker])

    return wire
