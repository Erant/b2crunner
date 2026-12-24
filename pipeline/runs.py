"""What a run *is*, with no front end attached: what a submission means,
how it is queued, what a finished one left on the volume, and how that is
packaged for download.

All of this used to live in `pipeline.webui`, behind a top-level
`import gradio`, which made it reachable only from the browser. It is now
its own module for one reason: `pipeline.api` and `pipeline.webui` both
drive the same lifecycle, and the two must not be able to drift on what a
submission means. `submit_runs` is the single place a `RunJob` is built —
overrides validated, `requires:` applied, the run named, the fan-out
decided — so an HTTP client and a button press queue exactly the same work.

Nothing here imports gradio, so it also works in a headless install, and
its tests no longer skip when the UI's dependency is absent.

The user-facing refusals raise `SubmitError`, whose message is a sentence
meant to be read: the UI shows it in a toast, the API returns it as a 400.
"""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
import shutil
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from . import steps  # noqa: F401  registers every Step; the registry must be whole
from .gpu_scheduler import GpuScheduler
from .logging_setup import timestamped_run_name
from .paths import log_dir, output_dir, run_jobs_dir, upload_dir
from .run_state import RunJob, RunState, run_owner_alive
from .step import Param
from .workflow import (
    RETIRED_GLOBALS, Output, WorkflowSpec, apply_ui_overrides, retired_globals,
)

logger = logging.getLogger(__name__)

# The shipped default: every submission — an image, or a zip of
# image/prompt/settings triples — runs this workflow unless the caller
# names another (the UI's Pipeline picker, the API's `workflow` field). It
# is the only workflow shipped — `fast_helical_direct`, the one-denoise
# experiment that briefly sat beside it, was a dead end and is gone
# (2026-09-13) — but the picker and the field stay, so the next one
# needs no new wiring.
WORKFLOW_DEFAULT = "helical"


class SubmitError(Exception):
    """A submission this pipeline refuses, with a sentence saying why.

    A plain exception rather than `gr.Error` because both front ends raise
    it: the UI re-raises it as a toast, the API returns it as a 400. Its
    message is the whole payload — write it as something a person can act
    on ("Pick at least one output", not "invalid state").
    """


# --------------------------------------------------------------------------
# what a workflow declares
# --------------------------------------------------------------------------

def workflow_outputs(name: str) -> List["Output"]:
    """The deliverables this workflow declares, in the order it declares them."""
    from .cli import resolve_workflow

    return WorkflowSpec.from_yaml(resolve_workflow(name)).outputs


def resolve_outputs(spec: WorkflowSpec) -> Dict[str, bool]:
    """The output switches `spec.globals` should carry, `requires:` applied.

    An output whose `requires:` setting is switched off is forced off here
    rather than left to produce something under a name that no longer means
    what it says. The UI also disables that checkbox, so this is the second
    half of one rule, for the paths that do not go through a checkbox at all
    (`--param`, a stale panel). No output declares a `requires:` today — the
    pre-upscale COLMAP export did until it was folded into the debug bundle
    (a step `when:` naming both switches now says the same thing) — but the
    rule stays because it belongs to the outputs schema, not to that export.

    Raises `SubmitError` if nothing would be exported: a run that produces no
    deliverable leaves nothing to download, and it is an hour of GPU either
    way. An `always` output (the COLMAP dataset) is always something, so a
    workflow that declares one never trips this.
    """
    resolved = spec.apply_output_requirements()
    always = any(output.always for output in spec.outputs)
    if resolved and not always and not any(resolved.values()):
        raise SubmitError(
            "Pick at least one output — a run that exports nothing leaves "
            "nothing to download."
        )
    return resolved



# Exactly the fields `Dataset.from_reference_image` cannot fill in: a
# photo gives you `reference_image`, `prompt` and a resolution, and nothing
# else. A workflow that reads one of these before a step has written it is
# a workflow that needs a real dataset handed to it.
_NEEDS_A_REAL_DATASET = {
    "dataset.images", "dataset.image_names", "dataset.cameras", "dataset.points_3d",
}


def workflow_needs_a_dataset(name: str) -> bool:
    """Whether this workflow reads frames or cameras it does not produce.

    A from-a-photo workflow renders its own views first (sam3d_body ->
    render), so nothing reads `dataset.images` until something has written
    it. One that starts from a dataset reads it immediately. Walking the
    steps in order and asking which comes first answers "can this run from
    a photo?" from the steps themselves, rather than from a flag in the
    YAML that could disagree with them.

    A bare `dataset` read (what `save_dataset` takes) is deliberately not a
    trip: by the time a checkpoint runs, the earlier steps have populated
    the object it is handed.
    """
    from .cli import resolve_workflow

    spec = WorkflowSpec.from_yaml(resolve_workflow(name))
    written = set()
    for step in spec.steps:
        if any(path in _NEEDS_A_REAL_DATASET - written for path in step.inputs.values()):
            return True
        written.update(step.outputs.values())
    return False


def workflow_param_panel(
    name: str,
) -> tuple[WorkflowSpec, List[Param], List["Output"], List[Dict[str, Any]]]:
    """Everything the Run tab needs to draw itself, for one workflow.

    Also what `GET /api/v1/workflows/{name}` publishes, minus the widgets:
    a client discovering which `settings` keys a submission may carry is
    asking the same question the panel asks, and the two must not be able
    to answer it differently.

    Returns (spec, settings, outputs, steps):

      * `settings` — the workflow's declared knobs, as `Param`s, in file
        order. The panel draws these; a plain `globals:` entry gets no
        control at all, which is what keeps `output_root` off the form.
        That used to be a HIDDEN_GLOBALS denylist, and it mattered: `start()`
        only repoints `output_root` at the run's own timestamped directory
        when the submitted overrides do not contain the key, so a panel that
        round-tripped its literal default permanently defeated the repoint —
        colmap_export and the final training wrote under the process's cwd
        and the Results tab reported that the run had produced nothing.
        Undeclared means undrawable now, so that cannot come back.
      * `outputs` — the deliverables; the switchable ones draw in Settings.
      * `steps` — one entry per step, `{"id", "step", "params": [Param],
        "overrides": {...}, "global_refs": {...}}`, for the per-step fold.
        `overrides` is what this workflow set on top, already
        template-expanded so a field shows the value the run would really
        use, and keyed by the step's `id:` — which is the whole point: the
        two `brush` trainings in helical get their own section
        and their own controls.
    """
    from .cli import resolve_workflow
    from .registry import get_step_class
    from .templating import global_ref, resolve

    spec = WorkflowSpec.from_yaml(resolve_workflow(name))

    scope = {"globals": spec.globals}
    steps: List[Dict[str, Any]] = []
    for step in spec.steps:
        declared = get_step_class(step.step).declared_params()
        if not declared:
            continue
        steps.append({
            "id": step.id,
            "step": step.step,
            "params": list(declared.values()),
            "overrides": resolve(step.params, scope),
            # Params this step reads verbatim from a workflow global
            # ({param: "resolution"} etc.). The panel omits these entirely —
            # their one home is the Settings control. A read-only mirror was
            # worse: it did not track edits to the setting, so it just read as
            # a stale, contradictory second value (f4dca77).
            "global_refs": {
                pname: ref
                for pname, raw in step.params.items()
                if pname in declared and (ref := global_ref(raw)) is not None
            },
        })
    return spec, list(spec.settings), list(spec.outputs), steps



# --------------------------------------------------------------------------
# what an upload is, and the runs it fans out to
# --------------------------------------------------------------------------

# Image extensions a submission understands, bare or inside a zip.
# Kept in step with what `cv2.imread` (via `Dataset.from_reference_image`)
# can decode.
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# The settings sidecar a zip member may carry beside its image, in the
# order a stem is looked up. `.json` is read by the same loader — JSON is
# a subset of YAML — and exists only so a script can drop in the object it
# would otherwise have POSTed as `settings`/`step_params`.
SETTINGS_SUFFIXES = (".yaml", ".yml", ".json")


@dataclass
class PlannedRun:
    """One run a submission fans out to: a reference sheet, its prompt, and
    whatever settings file rode beside it.

    The overrides here are *per image*, applied on top of the
    submission-wide ones the front end sent (the param panel, or the API's
    `settings`/`step_params`), which is what turns a zip into a sweep
    rather than twelve subjects at one setting: `image1.yaml` says
    `align_iters: 8`, `image2.yaml` says `align_iters: 0`, and the two runs
    differ by exactly that and nothing else. The same image copied under a
    dozen names, each with its own sidecar, is a dozen variants of one
    subject.

    `settings_path` is carried only so a refusal can name the file somebody
    has to go and fix — by the time one is refused there is a zip of them.
    """

    reference_image: Path
    prompt: str = ""
    global_overrides: Dict[str, Any] = field(default_factory=dict)
    step_overrides: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    settings_path: Optional[Path] = None

    def __post_init__(self) -> None:
        # Both are read as paths (`.name` in a refusal, `.stem` in the run
        # name), and a caller building one of these by hand — a test, a
        # script driving `submit_runs` directly — reaches for a string.
        self.reference_image = Path(self.reference_image)
        if self.settings_path is not None:
            self.settings_path = Path(self.settings_path)


# One PlannedRun per run a submission fans out to.
RunPlan = List[PlannedRun]


def read_settings_sidecar(path: Path) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """`(settings, step_params)` from one `image1.yaml` beside its image.

    Deliberately the API's own two field names, so a sidecar and the JSON
    body you would otherwise have POSTed are the same document:

        settings:            # the workflow's declared knobs
          run_upscale: false
        step_params:         # a step id, then that step's own params
          brush_final:
            align_iters: 8

    Both keys are optional; an empty file is no overrides. Nothing here
    checks that a key names a real setting — that needs the workflow, and
    it happens in `submit_runs`, which refuses one that does not (see
    `_refuse_unknown_overrides`). This only refuses what is not a
    submission at all, and every refusal names the file: the caller is
    looking at an archive of a dozen of these, not at one.
    """
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        raise SubmitError(f"{path.name} does not parse as YAML or JSON: {exc}") from None
    if data is None:
        return {}, {}
    if not isinstance(data, dict):
        raise SubmitError(
            f"{path.name} must be a mapping with `settings:` and/or `step_params:`, "
            f"not a {type(data).__name__}."
        )

    unknown = sorted(set(data) - {"settings", "step_params"})
    if unknown:
        hint = (" The prompt belongs in the matching .txt file."
                if "prompt" in unknown else "")
        raise SubmitError(
            f"{path.name} has nowhere to put: {', '.join(unknown)}. A settings "
            f"sidecar holds `settings:` (the workflow's own knobs) and "
            f"`step_params:` (a step id, then that step's params).{hint}"
        )

    settings = data.get("settings") or {}
    step_params = data.get("step_params") or {}
    if not isinstance(settings, dict):
        raise SubmitError(
            f"{path.name}: `settings:` must be a mapping of setting to value."
        )
    if not isinstance(step_params, dict):
        raise SubmitError(
            f"{path.name}: `step_params:` must be a mapping of step id to that "
            f"step's params."
        )
    for step_id, values in step_params.items():
        if not isinstance(values, dict):
            raise SubmitError(
                f"{path.name}: `step_params: {step_id}:` must be a mapping of param "
                f"to value, not a {type(values).__name__}."
            )
    return dict(settings), {str(k): dict(v) for k, v in step_params.items()}


def _settings_sidecar(image: Path) -> Optional[Path]:
    """The settings file beside `image`, if it has one.

    Two spellings of the same stem is refused rather than picked between:
    `image1.yaml` next to `image1.json` means somebody edited one and
    forgot the other, and running the loser is the hours-of-GPU-at-the-
    wrong-settings failure the rest of this file exists to prevent.
    """
    found = [
        candidate
        for suffix in SETTINGS_SUFFIXES
        for candidate in (image.with_suffix(suffix), image.with_suffix(suffix.upper()))
        if candidate.exists()
    ]
    if len(found) > 1:
        raise SubmitError(
            f"{image.name} has more than one settings sidecar: "
            + ", ".join(p.name for p in found)
            + ". Keep one."
        )
    return found[0] if found else None


def _guarded_extract(zip_path: str, target: Path) -> Path:
    """Unpack `zip_path` under `target`, refusing absolute or `..` members.

    This unpacks onto the mounted volume, next to real data, so it cannot
    trust the member names the archive carries.
    """
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.namelist():
            resolved = (target / member).resolve()
            # `is_relative_to`, not a string prefix: `/x/upload-1-evil/f`
            # startswith `/x/upload-1`, so a prefix test lets a member
            # escape into a sibling directory whose name merely extends the
            # target's.
            if not resolved.is_relative_to(target.resolve()):
                raise SubmitError(f"Refusing to extract {member!r}: it escapes the target directory.")
        archive.extractall(target)
    return target


def _iter_files(root: Path):
    """Every real file under `root`, skipping a macOS `__MACOSX/` sidecar."""
    return (p for p in root.rglob("*") if p.is_file() and "__MACOSX" not in p.parts)


def pair_images_with_prompts(root: Path, fallback_prompt: str = "") -> RunPlan:
    """One `PlannedRun` per image under an already-extracted zip.

    Pairing is by stem within a directory — `image1.jpg` takes `image1.txt`
    and `image1.yaml` beside it — so a zip made by selecting files and one
    made by zipping a folder both work.

    Two prompt shapes are accepted. If the archive carries any `.txt` it is
    treated as image/prompt pairs and every image must have its match (a
    missing one is a slip, not an intent to run promptless). If it carries
    none, each image is a bare reference sheet and `fallback_prompt` — what
    the Subject box holds — is the prompt for all of them.

    The settings sidecar is optional for every image, unlike the prompt:
    it holds this run's overrides and having none is the ordinary case. One
    that matches no image is refused rather than ignored — a sidecar named
    for a stem that is not there is a typo, and a typo that quietly changes
    nothing is the worst outcome available: the batch completes, hours
    later, at settings nobody chose.
    """
    images = sorted(p for p in _iter_files(root) if p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise SubmitError(
            "Nothing usable in the zip: no images (reference sheets, or "
            "`image1.jpg` + `image1.txt` pairs)."
        )
    have_prompts = any(p.suffix.lower() == ".txt" for p in _iter_files(root))
    sidecars = {
        p for p in _iter_files(root) if p.suffix.lower() in SETTINGS_SUFFIXES
    }

    plan: RunPlan = []
    missing: List[str] = []
    matched: set = set()
    for image in images:
        prompt_file = next(
            (image.with_suffix(s) for s in (".txt", ".TXT") if image.with_suffix(s).exists()),
            None,
        )
        if prompt_file is None and have_prompts:
            missing.append(image.name)
            continue
        prompt = fallback_prompt
        if prompt_file is not None:
            prompt = prompt_file.read_text(encoding="utf-8").strip() or fallback_prompt

        settings_path = _settings_sidecar(image)
        overrides, step_overrides = (
            read_settings_sidecar(settings_path) if settings_path else ({}, {})
        )
        if settings_path is not None:
            matched.add(settings_path)
        plan.append(PlannedRun(
            reference_image=image,
            prompt=prompt,
            global_overrides=overrides,
            step_overrides=step_overrides,
            settings_path=settings_path,
        ))

    if missing:
        raise SubmitError(
            "No matching .txt prompt file for: " + ", ".join(missing)
            + ". Give every image a same-named .txt beside it, or remove all the "
            ".txt files to use the Subject box for each."
        )
    orphans = sorted(p.name for p in sidecars - matched)
    if orphans:
        raise SubmitError(
            "No image matches the settings file(s): " + ", ".join(orphans)
            + ". Name each one after the image it belongs to (`image1.jpg` + "
            "`image1.yaml`), or take it out of the zip."
        )
    return plan


def resolve_upload(upload_path: str, prompt: str) -> RunPlan:
    """Work out what one upload is, and the runs it fans out to.

    Content decides — there is no input picker any more:

      * a bare image file                    -> one reference-sheet run
      * a .zip of images (+ .txt, + .yaml)   -> one run per image, each at
                                                its own settings

    A bare image carries no sidecar: it is one file, and whatever a caller
    would have put in a settings file it can send as the submission's own
    overrides instead.
    """
    suffix = Path(upload_path).suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        return [PlannedRun(save_upload(upload_path, "reference"), prompt)]
    if suffix != ".zip":
        raise SubmitError(
            f"Don't know what to do with a {suffix or 'no-extension'} file — upload "
            "a .zip of image/prompt/settings triples or a single reference image."
        )

    # Same random suffix, and it matters more here: `_guarded_extract` is
    # `mkdir(exist_ok=True)`, so a second zip landing in the same second
    # would unpack *into* the first one's tree and `pair_images_with_prompts`
    # would then fan out over both archives — re-running someone else's
    # subjects at an hour of GPU each.
    root = _guarded_extract(
        upload_path,
        upload_dir() / f"upload-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}",
    )
    return list(pair_images_with_prompts(root, prompt))


def save_upload(path: str, prefix: str) -> Path:
    """Copy an upload onto the volume; a request's own temp file is not durable.

    The name carries a random suffix as well as a timestamp, for the same
    reason `timestamped_run_name` does: seconds are not fine-grained enough
    to tell two submissions apart. Without it a scripted batch — a loop over
    `POST /api/v1/runs`, which is the whole point of having an API —
    silently overwrites the first sheet with the second, and the run queued
    for subject A starts, an hour later, on subject B's photograph, with
    nothing in any log to say so.
    """
    stamp = f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"
    destination = upload_dir() / f"{prefix}-{stamp}{Path(path).suffix}"
    shutil.copy(path, destination)
    return destination



# --------------------------------------------------------------------------
# queueing them
# --------------------------------------------------------------------------

def _refuse_unknown_overrides(
    spec: WorkflowSpec,
    global_overrides: Dict[str, Any],
    step_overrides: Dict[str, Dict[str, Any]],
) -> None:
    """Refuse an override this workflow does not declare, naming what it does.

    `apply_ui_overrides` drops these instead, on purpose: a browser's param
    panel can go stale between being drawn and being submitted, and losing a
    control that is no longer on screen beats failing the run over it.

    A programmatic caller has no stale panel. It has a typo — and a typo'd
    override that silently does nothing is the worst outcome available here,
    because the run completes, at the wrong settings, after hours of GPU,
    looking exactly like one that honoured you. Same rule, and much the same
    wording, as `pipeline.cli`'s `--param`.

    Measured against the workflow's *declared* globals, not every global it
    has. The difference is `output_root`, which has no declaration and
    therefore no control anywhere — the UI cannot draw it, and this cannot
    accept it. That is not only tidiness: `pipeline.run_worker` repoints
    `output_root` at the run's own directory *unless the submission pinned
    it*, so an accepted `output_root` would send several GB of splat and
    COLMAP export wherever the caller named, outside the run directory the
    Results tab and `/result` look in.
    """
    from .registry import get_step_class

    declared = spec.declared_globals()
    retired = retired_globals(spec, global_overrides)
    for key in retired:
        logger.warning("ignoring %s: %s", key, RETIRED_GLOBALS[key])
    unknown = sorted(set(global_overrides) - set(declared) - set(retired))
    if unknown:
        raise SubmitError(
            f"Not settings of '{spec.name}': {', '.join(unknown)}. "
            f"It declares: {', '.join(sorted(declared))}. "
            f"For a step's own param, use step_params."
        )
    by_id = {step.id: step for step in spec.steps}
    missing = sorted(set(step_overrides) - set(by_id))
    if missing:
        raise SubmitError(
            f"No such step(s) in '{spec.name}': {', '.join(missing)}. "
            f"Its steps are: {', '.join(by_id)}"
        )
    for step_id, values in step_overrides.items():
        declared = get_step_class(by_id[step_id].step).declared_params()
        bad = sorted(set(values) - set(declared))
        if bad:
            raise SubmitError(
                f"Step '{step_id}' ({by_id[step_id].step}) does not declare "
                f"{', '.join(bad)}. It accepts: {', '.join(declared)}"
            )


def check_submission(
    global_overrides: Optional[Dict[str, Any]] = None,
    step_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    workflow: str = WORKFLOW_DEFAULT,
    strict: bool = False,
) -> None:
    """Raise `SubmitError` for anything `submit_runs` would refuse.

    Everything `submit_runs` checks except the plan, which it does not
    need: whether the overrides name real settings, whether their values
    fit, and whether the outputs they select leave a deliverable.

    It exists so a caller can ask *before* putting the submission's input
    on the volume. `resolve_upload` copies a sheet there (or extracts a
    whole zip), and a refusal after that leaves the copy behind with
    nothing that will ever read it.
    """
    from .cli import resolve_workflow

    spec = WorkflowSpec.from_yaml(resolve_workflow(workflow))
    global_overrides = dict(global_overrides or {})
    step_overrides = {k: dict(v) for k, v in (step_overrides or {}).items()}
    if strict:
        _refuse_unknown_overrides(spec, global_overrides, step_overrides)
    try:
        apply_ui_overrides(spec, global_overrides, step_overrides)
        spec.globals.update(resolve_outputs(spec))
        spec.validate()
    except ValueError as exc:
        raise SubmitError(str(exc)) from None


def submit_runs(
    scheduler: GpuScheduler,
    plan: RunPlan,
    global_overrides: Optional[Dict[str, Any]] = None,
    step_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    envs_path: str = "",
    workflow: str = WORKFLOW_DEFAULT,
    strict: bool = False,
) -> List[str]:
    """Queue one run per `PlannedRun` in `plan`; return their names.

    The one place a `RunJob` is built. Both front ends come through here, so
    a browser submission and an HTTP one cannot mean different things — the
    same overrides are applied, the same `requires:` rule forces the same
    outputs off, and the same workflow is validated before anything is
    queued.

    Each run's own settings sidecar is applied on top of the
    submission-wide overrides, key by key: a `settings:` the sidecar names
    replaces the panel's, a `step_params:` entry merges into that step's,
    and everything the sidecar is silent about is whatever the submission
    said. The sidecar wins because it is the more specific of the two —
    the panel is what this batch runs at, the sidecar is what *this image*
    runs at.

    Validated *here*, before the first job is queued, rather than inside the
    worker: a bad override should fail while the caller is still listening,
    not forty minutes into a run a `pipeline.run_worker` process reports as
    merely "failed". Once per plan entry, not once per batch: the entries no
    longer have to agree, so a sidecar that names a setting that does not
    exist, or one that switches every output off, has to be caught on its
    own run. Nothing is queued until every entry has passed — a batch that
    is half-submitted and then refused is the shape that wastes GPU.

    `strict` decides what a *submission-wide* override this workflow does
    not declare means: a typo to refuse (an API client) or a stale control
    to drop (a browser whose panel was drawn before the workflow changed
    under it). A sidecar's own keys are refused either way — a file
    somebody wrote by hand for this run has no stale panel to forgive. See
    `_refuse_unknown_overrides`.

    Returns the run names in plan order; `submit()` never blocks, so this
    returns as soon as the jobs are queued, whether or not a GPU was free.
    """
    from .cli import resolve_workflow

    if not plan:
        raise SubmitError(
            "Nothing to run: no reference sheet in this submission."
        )

    # Copied rather than mutated in place: `resolve_outputs` writes the
    # forced switches back into the overrides, and a caller's dict (the
    # UI's `param_state`) must not silently acquire them.
    global_overrides = dict(global_overrides or {})
    step_overrides = {k: dict(v) for k, v in (step_overrides or {}).items()}

    workflow_path = resolve_workflow(workflow)
    if WorkflowSpec.from_yaml(workflow_path).input != "image":
        raise SubmitError(f"The {workflow_path.stem} workflow does not start from an image.")
    fanned_out = len(plan) > 1
    jobs: List[RunJob] = []
    for planned in plan:
        merged_globals = {**global_overrides, **planned.global_overrides}
        merged_steps = {k: dict(v) for k, v in step_overrides.items()}
        for step_id, values in planned.step_overrides.items():
            merged_steps.setdefault(step_id, {}).update(values)

        # A fresh spec per entry: `apply_ui_overrides` mutates it, so two
        # entries sharing one would have the first one's settings under the
        # second one's sidecar.
        spec = WorkflowSpec.from_yaml(workflow_path)
        # Which file a refusal is about. Only worth saying when a sidecar
        # is in play — without one every entry carries the same overrides
        # and the message would be the same for all of them.
        blame = (
            f"{planned.reference_image.name} (with {planned.settings_path.name}): "
            if planned.settings_path is not None else ""
        )
        try:
            if strict:
                _refuse_unknown_overrides(spec, merged_globals, merged_steps)
            elif planned.settings_path is not None:
                _refuse_unknown_overrides(
                    spec, planned.global_overrides, planned.step_overrides
                )
            apply_ui_overrides(spec, merged_globals, merged_steps)
            # The deliverable switches, with every `requires:` applied and
            # "exports nothing" refused. Written back into both the spec (so
            # `validate` and the step list see the run that will actually
            # happen) and the overrides (so the worker, which re-reads the
            # pristine YAML, reaches the same answer).
            forced = resolve_outputs(spec)
            merged_globals.update(forced)
            spec.globals.update(forced)
            spec.validate()
        except (ValueError, SubmitError) as exc:
            # `ParamError` (a ValueError) for a value of the wrong type for
            # the setting it names, plain ValueError for a workflow this
            # submission's overrides have made invalid, `SubmitError` for
            # `resolve_outputs`' "exports nothing". Either way it is
            # something the caller can fix, and the exception's own message
            # already says what — so it becomes the refusal rather than
            # being restated, with only the offending file prepended.
            # Without this the UI shows a traceback and the API answers 500
            # for what is plainly a bad request.
            raise SubmitError(blame + str(exc)) from None

        # A fanned-out batch names each run after its image so the picker
        # reads `helical-image1-...`; a single run keeps the bare
        # workflow prefix it always had. The stem is squeezed to
        # filename-safe chars — it becomes a directory and a log-file name.
        prefix = spec.name
        if fanned_out:
            stem = re.sub(
                r"[^A-Za-z0-9._-]+", "-", planned.reference_image.stem
            ).strip("-")
            prefix = f"{spec.name}-{stem}" if stem else spec.name
        run_name = timestamped_run_name(prefix)
        jobs.append(RunJob(
            run_name=run_name,
            workflow_name=spec.name,
            workflow_path=str(workflow_path),
            output_dir=str(output_dir() / run_name),
            envs_path=envs_path,
            global_overrides=merged_globals,
            step_overrides=merged_steps,
            reference_image=str(planned.reference_image),
            prompt=planned.prompt,
        ))

    names: List[str] = []
    for job in jobs:
        scheduler.submit(job)
        names.append(job.run_name)
    logger.info(
        "queued %d run(s) of %s: %s", len(names), jobs[0].workflow_name, ", ".join(names)
    )
    return names


ANIMATE_WORKFLOW = "animate"
VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}


def submit_animation(
    scheduler: GpuScheduler, video: str, subject_run: str, settings: Optional[Dict[str, Any]] = None,
    envs_path: str = "",
) -> str:
    """Queue `video`'s motion for the rigged subject of `subject_run`; the run's name.

    `video` is copied onto the volume first. `settings`: animate.yaml's."""
    from .cli import resolve_workflow
    from .steps.video_motion import probe
    from .subjects import rigged_subjects

    if Path(video).suffix.lower() not in VIDEO_SUFFIXES:
        raise SubmitError(f"Not a video file: {Path(video).name}.")
    state = find_run(scheduler, subject_run) if subject_run else None
    subject = next(iter(rigged_subjects([state])), None) if state else None
    if subject is None:
        raise SubmitError("Pick a rigged subject first.")
    if subject.problem:
        raise SubmitError(f"{subject.run} cannot be animated: {subject.problem}.")
    workflow_path = resolve_workflow(ANIMATE_WORKFLOW)
    spec = WorkflowSpec.from_yaml(workflow_path)
    overrides = dict(settings or {})
    try:
        _refuse_unknown_overrides(spec, overrides, {})
        apply_ui_overrides(spec, overrides, {})
        spec.validate()
        length = probe(Path(video))["seconds"]
    except ValueError as exc:
        raise SubmitError(str(exc)) from None
    if length and float(overrides.get("start") or 0) >= length:
        raise SubmitError(f"The video is {length:.1f} seconds long; the start is past its end.")
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(video).stem).strip("-.")[:40] or "video"
    run_name = timestamped_run_name(f"{spec.name}-{stem}")
    scheduler.submit(RunJob(
        run_name=run_name, workflow_name=spec.name, workflow_path=str(workflow_path),
        output_dir=str(output_dir() / run_name), envs_path=envs_path,
        global_overrides={**overrides, "video": str(save_upload(video, "video")), "subject": str(subject.path),
                          "clip_name": stem},
    ))
    logger.info("queued %s: %s on %s", run_name, Path(video).name, subject.run)
    return run_name


# --------------------------------------------------------------------------
# what a finished run left behind
# --------------------------------------------------------------------------

def result_subdirs(workflow: str = "") -> List[str]:
    """The `dir:` of every output the named workflow declares.

    With no name — an older run whose status.json predates this, or one
    whose workflow file has since been renamed — the union across every
    shipped workflow, so a finished run is still packaged rather than
    reported as empty.

    A name that no longer resolves takes that same fallback. It has to be
    caught explicitly: `resolve_workflow` refuses with `SystemExit`, which
    is a BaseException and so passes straight through the `except` below
    and through a request handler's too — a run recorded against a
    workflow file that has since been renamed or removed (or one submitted
    by path, which is not under the workflow directory at all) turned
    packaging into a 500 rather than the documented fallback.
    """
    from .cli import available_workflows, resolve_workflow

    owned = set(DEBUG_SUBDIRS.values()) | set(DEBUG_SUBDIRS)
    return [
        directory for directory in _output_dirs(workflow).values()
        if directory not in owned
    ]


def _output_dirs(workflow: str = "") -> Dict[str, str]:
    """{output name -> its `dir:`}, for one workflow or the union of all."""
    from .cli import available_workflows, resolve_workflow

    paths = available_workflows()
    if workflow:
        try:
            paths = [resolve_workflow(workflow)]
        except SystemExit:
            logger.info(
                "run recorded workflow %r, which no longer resolves; packaging "
                "against every shipped workflow's deliverables", workflow,
            )
    dirs: Dict[str, str] = {}
    for path in paths:
        for name, directory in _spec_output_dirs(Path(path)).items():
            dirs.setdefault(name, directory)
    return dirs


# {workflow file -> ((mtime_ns, size) it was read at, its {output -> dir})}.
# Parsing a workflow is ~40 ms, and a press of the All results tab asked
# for it seven times per run — `completed_runs`, `run_contents`,
# `wants_debug`, `archive_is_current`'s two walks, `build_result_zip` — so
# a dozen finished runs cost three seconds of re-reading the same YAML
# before touching the volume at all, and an archive that was reused rather
# than rebuilt saved nothing noticeable. Keyed on the file's own stat so an
# edited workflow is re-read on the next call rather than at the next
# restart; nobody mutates the cached dict, `_output_dirs` merges into its
# own.
_SPEC_OUTPUT_DIRS: Dict[Path, Tuple[Tuple[int, int], Dict[str, str]]] = {}


def _spec_output_dirs(path: Path) -> Dict[str, str]:
    """One workflow file's {output name -> `dir:`}, parsed once per edit.

    A file that does not parse contributes nothing, as it always has —
    and that answer is cached against the same signature, so a broken
    workflow is not re-parsed on every call either.
    """
    try:
        stat = path.stat()
    except OSError:
        return {}
    signature = (stat.st_mtime_ns, stat.st_size)
    cached = _SPEC_OUTPUT_DIRS.get(path)
    if cached is not None and cached[0] == signature:
        return cached[1]
    try:
        dirs = WorkflowSpec.from_yaml(path).output_dirs()
    except (OSError, ValueError, KeyError):
        dirs = {}
    _SPEC_OUTPUT_DIRS[path] = (signature, dirs)
    return dirs


def result_dirs(run_dir: Optional[Path], workflow: str = "") -> Dict[str, Path]:
    """The deliverable subdirectories this run actually produced.

    Keyed by the name they take inside the archive, which is the same name
    they have on disk — `colmap/`, `ply/` and the debug exports beside them,
    written there by the workflow's own export steps via `output_root`. The
    names come from the workflow's `outputs:` block, so a workflow that adds
    a deliverable is packaged correctly without touching this module.
    """
    if not run_dir:
        return {}
    root = Path(run_dir)
    found = {}
    for name in result_subdirs(workflow):
        candidate = root / name
        if candidate.is_dir() and any(candidate.rglob("*")):
            found[name] = candidate
    return found


# Run-directory subdirectories that ride into the archive under `debug/`,
# keyed by the name they take there. `debug/` is where the workflows point
# every step's `debug_dir` (refine_cameras' given-vs-refined camera dumps,
# the face splat's stats and depth visualisations) and, since 2026-09-05,
# where the FIRST brush training exports `intermediate_splat.ply` — the
# splat that drives the helical re-render, and so the first thing to look
# at when the re-render comes out wrong. `face/` is where the workflow
# writes the face splat .ply files, the one artefact a face-placement
# question cannot be answered without. `colmap_intermediate/` and
# `colmap_preupscale/` are the two debug COLMAP datasets the workflow's
# export steps write — what the first brush training was fed, and the
# frames as they were before the upscale. None of these is a deliverable,
# so they are carried beside `result_dirs`' rather than declared in a
# workflow's `outputs:` block. Every run writes all of them; whether they
# go into an archive is chosen when it is packaged (the `debug` argument
# below, the Results tab's checkbox, `/result?debug=true`).
#
# They keep their run-directory names and are only remapped on the way
# into the archive, so a path written down in a script or a notebook
# (scripts/skeleton_leak.py reads `colmap_intermediate/images/`) still
# points at the same place on the volume.
#
# Most of it is small — camera dumps, a ~10k-Gaussian face cap — but the
# intermediate splat is not: a 30,000-iteration training is hundreds of MB,
# and it is the reason a result .zip is now noticeably bigger than the
# deliverables alone. The two COLMAP datasets are the other bulky members,
# an image per frame each.
DEBUG_SUBDIRS: Dict[str, str] = {
    "debug": "debug",
    "face": "debug/face",
    "colmap_intermediate": "debug/colmap_intermediate",
    "colmap_preupscale": "debug/colmap_preupscale",
}
_DEBUG_TEXT_SUFFIXES = {".txt", ".json", ".log", ".csv"}


def debug_dirs(run_dir: Optional[Path]) -> Dict[str, Path]:
    """The debug subdirectories this run produced: {archive name -> path}.

    The same shape as `result_dirs`, and the same rule about emptiness — a
    directory a step created and then failed to fill is not offered.
    """
    if not run_dir:
        return {}
    root = Path(run_dir)
    found = {}
    for name, arcname in DEBUG_SUBDIRS.items():
        candidate = root / name
        if candidate.is_dir() and any(p.is_file() for p in candidate.rglob("*")):
            found[arcname] = candidate
    return found


def run_log_path(run_dir: Optional[Path], log_path: Optional[Path] = None) -> Optional[Path]:
    """The log file that produced `run_dir`, if it is still on the volume.

    `log_path` is what the run itself recorded in its `status.json`; the
    fallback reconstructs the name `setup_logging` would have chosen, which
    covers a run whose status file predates that field, was never written,
    or belongs to a CLI run nobody registered with the scheduler.
    """
    if log_path and Path(log_path).is_file():
        return Path(log_path)
    if run_dir:
        guess = log_dir() / f"{Path(run_dir).name}.log"
        if guess.is_file():
            return guess
    return None


# The splat deliverable comes in one of two formats, picked on the Results
# tabs (and `?format=` on the API): the subject file (`scene.glb`, b2cgltf
# SPEC.md: splat, body, skeleton, cameras, images in one file) or the bare
# trained `scene.ply`. Either way nothing rides beside it: the PNGs and the
# trainer's JSON that older runs left in `ply/` are not packaged, and an
# older `scene.ply` whose header carries `b2c.*` records is packaged with
# those lines stripped.
SPLAT_DIR = "ply"
# The COLMAP export is a deliverable on disk but optional in an archive: it is
# packaged only when asked for (the `colmap` argument, the Results tabs'
# checkbox, `/result?colmap=true`). By default an archive is the splat + log;
# a run whose only deliverable is colmap/ still carries it.
COLMAP_DIR = "colmap"
SPLAT_FORMATS: Dict[str, str] = {"gltf": ".glb", "ply": ".ply"}
DEFAULT_SPLAT_FORMAT = "gltf"


def _check_format(fmt: str) -> str:
    if fmt not in SPLAT_FORMATS:
        raise ValueError(f"unknown splat format {fmt!r}; one of {sorted(SPLAT_FORMATS)}")
    return fmt


def splat_formats(run_dir: Optional[Path], workflow: str = "") -> List[str]:
    """The formats this run's splat can be downloaded in (`SPLAT_FORMATS` order). A run from before 2026-09-29, or
    one that ran without the body refit, has no subject file and offers the PLY alone."""
    directory = result_dirs(run_dir, workflow).get(SPLAT_DIR)
    if directory is None:
        return []
    return [fmt for fmt, suffix in SPLAT_FORMATS.items() if any(directory.glob(f"*{suffix}"))]


def packaged_format(run_dir: Optional[Path], workflow: str = "", fmt: str = DEFAULT_SPLAT_FORMAT) -> Optional[str]:
    """The format a request for `fmt` actually packages: `fmt` if the run has it, else the PLY (every run with a
    splat has one). None for a run without a splat."""
    available = splat_formats(run_dir, workflow)
    if _check_format(fmt) in available:
        return fmt
    return "ply" if "ply" in available else None


def _has_b2c_records(path: Path) -> bool:
    from . import ply_meta

    try:
        return any(c.startswith("b2c.") for c in ply_meta.read_comments(path))
    except (OSError, ValueError):
        return False


def _write_bare_ply(bundle: zipfile.ZipFile, path: Path, arcname: str) -> None:
    """`path` into the archive without its `b2c.*` header comments (the records a run before 2026-09-29 embedded),
    streamed: the body is copied as it is."""
    with open(path, "rb") as src, bundle.open(zipfile.ZipInfo.from_file(path, arcname), "w",
                                              force_zip64=True) as dst:
        while True:
            line = src.readline()
            if not line:
                raise ValueError(f"{path}: header has no end_header")
            if not line.startswith(b"comment b2c."):
                dst.write(line)
            if line.rstrip(b"\r\n") == b"end_header":
                break
        shutil.copyfileobj(src, dst, 1 << 20)


def _run_members(
    run_dir: Path,
    workflow: str = "",
    log_path: Optional[Path] = None,
    prefix: str = "",
    debug: bool = True,
    fmt: str = DEFAULT_SPLAT_FORMAT,
    colmap: bool = False,
) -> List["tuple[str, Path, int, bool]"]:
    """Every (arcname, source, compression) one run contributes, in order.

    One list, two readers: `_write_run_members` writes it, and
    `archive_is_current` compares its names against what a cached archive
    actually holds. Deriving both from here is what keeps "is this archive
    still right" honest — a separate reimplementation of the naming would
    drift from the writer and answer for an archive nobody builds.

    Empty for a run with no deliverables, which is what makes "a log alone
    does not make an archive" true of every caller.

    `ply/` contributes the splat in the format `packaged_format` settles on
    and nothing else. The fourth field says the member is a .ply to write
    without its `b2c.*` header records (`_write_bare_ply`).
    """
    directories = result_dirs(run_dir, workflow)
    if not directories:
        return []

    base = Path(prefix)
    splat_suffix = SPLAT_FORMATS.get(packaged_format(run_dir, workflow, fmt) or "", None)
    members: List["tuple[str, Path, int, bool]"] = []
    for name, directory in sorted(directories.items()):
        if name == COLMAP_DIR and not colmap and len(directories) > 1:
            continue  # a run with nothing else keeps it: an archive of only a log is no archive
        for path in sorted(directory.rglob("*")):
            if not path.is_file():
                continue
            strip = False
            if name == SPLAT_DIR:
                if path.parent != directory or path.suffix != splat_suffix:
                    continue
                strip = path.suffix == ".ply" and _has_b2c_records(path)
            members.append((
                str(base / name / path.relative_to(directory)),
                path, zipfile.ZIP_STORED, strip,
            ))
    for name, directory in sorted(debug_dirs(run_dir).items() if debug else {}.items()):
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                # Text (COLMAP models, stats) deflates ~10x; the .ply
                # and .png members are the same story as the deliverables.
                text = path.suffix in _DEBUG_TEXT_SUFFIXES
                members.append((
                    str(base / name / path.relative_to(directory)), path,
                    zipfile.ZIP_DEFLATED if text else zipfile.ZIP_STORED, False,
                ))
    log = run_log_path(run_dir, log_path)
    if log:
        # DEFLATE for this member alone: a log is text, it shrinks by
        # ~10x, and it is small enough for the CPU cost to be nothing.
        members.append((str(base / "log.txt"), log, zipfile.ZIP_DEFLATED, False))
    return members


def _write_run_members(
    bundle: zipfile.ZipFile,
    run_dir: Path,
    workflow: str = "",
    log_path: Optional[Path] = None,
    prefix: str = "",
    debug: bool = True,
    fmt: str = DEFAULT_SPLAT_FORMAT,
    colmap: bool = False,
) -> bool:
    """Write one run's deliverables into an already-open archive.

    Shared by the single-run download and the all-runs bundle, so the two
    can never drift into carrying different things. Returns False, having
    written nothing at all, for a run with no deliverables.
    """
    members = _run_members(run_dir, workflow, log_path, prefix, debug, fmt, colmap)
    for arcname, path, compression, strip in members:
        if strip:
            _write_bare_ply(bundle, path, arcname)
        else:
            bundle.write(path, arcname=arcname, compress_type=compression)
    return bool(members)


# Stamped into every archive this module writes, and checked before one is
# reused. Mtimes answer "have the sources changed since"; they cannot
# answer "was this built by code that packaged the same things" — and that
# has already changed twice (log.txt, then debug/). Without the stamp, a
# run packaged before `debug/` was carried keeps handing back its old
# contents forever, while the docs say `debug/` is in there. **Bump this
# whenever `_write_run_members` changes what it writes.**
ARCHIVE_FORMAT = b"b2c-result-3: outputs (ply/: scene.glb or a bare scene.ply; colmap/ optional) + debug/ + log.txt"


# One run's share of an archive, as `_write_run_members` takes it:
# (run_dir, workflow, log_path, prefix, debug, fmt, colmap). A per-run archive is one
# of these with an empty prefix; the combined bundle is one per run under
# its run name.
_ArchivePart = Tuple[Path, str, Optional[Path], str, bool, str, bool]


def archive_is_current(
    archive: Path,
    run_dir: Path,
    workflow: str = "",
    log_path: Optional[Path] = None,
    debug: bool = True,
    fmt: str = DEFAULT_SPLAT_FORMAT,
    colmap: bool = False,
) -> bool:
    """True when `archive` already holds this run exactly as it stands.

    What makes rescanning a volume full of finished runs cheap: a run that
    has reached a terminal status is not going to write to its directory
    again, and the archive beside it is usually the one the Results tab
    built the first time it was looked at. Without this, the All results
    tab would re-copy every gigabyte on the volume on every press.

    Three checks, cheapest first: the `ARCHIVE_FORMAT` stamp (was this
    built by code that packaged the same things), the member list (does it
    still hold exactly what it would hold now), and modification times
    (has any surviving source changed since). Never contents — the sources
    are hundreds of megabytes of PNG, and the only writer is a run that
    has already finished.
    """
    return _archive_holds(archive, [(Path(run_dir), workflow, log_path, "", debug, fmt, colmap)])


def bundle_is_current(archive: Path, states: List[RunState], debug: bool = True,
                      fmt: str = DEFAULT_SPLAT_FORMAT, colmap: bool = False) -> bool:
    """True when the combined bundle already holds these runs as they stand.

    The same three checks as `archive_is_current`, over every run at
    once. The member list is what catches the changes a per-run check
    cannot see: a run that finished since the last press, or one pruned
    off the volume, is a different list of names.
    """
    return _archive_holds(archive, _bundle_parts(states, debug, fmt, colmap))


def _bundle_parts(states: List[RunState], debug: bool = True,
                  fmt: str = DEFAULT_SPLAT_FORMAT, colmap: bool = False) -> List[_ArchivePart]:
    """What `build_bundle_zip` writes for `states`, run by run."""
    return [
        (Path(state.output_dir), state.workflow, state.log_path, state.name, debug, fmt, colmap)
        for state in states if state.output_dir
    ]


def _archive_holds(archive: Path, parts: List[_ArchivePart]) -> bool:
    """The check behind `archive_is_current` and `bundle_is_current`."""
    if not archive.is_file():
        return False
    expected = [
        name
        for run_dir, workflow, log_path, prefix, debug, fmt, colmap in parts
        for name, _path, _c, _s in _run_members(run_dir, workflow, log_path, prefix, debug, fmt, colmap)
    ]
    try:
        with zipfile.ZipFile(archive) as bundle:
            if bundle.comment != ARCHIVE_FORMAT:
                return False
            # What it holds, against what it would hold now. Mtimes cannot
            # answer this: deleting a file updates its parent's mtime and
            # nothing else, and deleting the last file in a deliverable
            # directory drops that directory out of `result_dirs` so even
            # the parent stops being looked at. Prune `ply/` off a full
            # volume and every later download kept handing back an archive
            # that still contained it.
            if bundle.namelist() != expected:
                return False
    except (OSError, zipfile.BadZipFile):
        return False  # truncated, or not an archive this module wrote
    stamp = archive.stat().st_mtime
    sources: List[Path] = []
    for run_dir, workflow, log_path, _prefix, debug, _fmt, colmap in parts:
        dirs = result_dirs(run_dir, workflow)
        sources += [d for n, d in dirs.items() if colmap or n != COLMAP_DIR or len(dirs) == 1]
        if debug:
            sources += list(debug_dirs(run_dir).values())
        log = run_log_path(run_dir, log_path)
        if log:
            sources.append(log)
    for source in sources:
        # Directories as well as files, and the source root itself:
        # removing a file updates its parent's mtime and nothing else, so
        # a files-only walk cannot see a deletion at all. Prune `debug/`
        # off a full volume and every later download would keep handing
        # back the cached archive that still contains it.
        paths = [source] if source.is_file() else [source, *source.rglob("*")]
        for path in paths:
            try:
                if path.stat().st_mtime > stamp:
                    return False
            except OSError:  # pruned between the walk and the stat
                continue
    return True


# One lock per archive path, so two downloads of *different* runs still
# build in parallel while two of the same one do not. Created under
# `_ARCHIVE_LOCKS_GUARD` because a plain `setdefault` on a dict from two
# threads can still hand out two different locks for one key.
_ARCHIVE_LOCKS: Dict[str, threading.Lock] = {}
_ARCHIVE_LOCKS_GUARD = threading.Lock()


def _archive_lock(archive: Path) -> threading.Lock:
    with _ARCHIVE_LOCKS_GUARD:
        return _ARCHIVE_LOCKS.setdefault(str(archive), threading.Lock())


def result_archive_path(run_dir: Path, fmt: str = DEFAULT_SPLAT_FORMAT) -> Path:
    """Where `build_result_zip` puts this run's archive: one fixed path per run and format (the default format's
    keeps the old name)."""
    tag = "" if _check_format(fmt) == DEFAULT_SPLAT_FORMAT else f"-{fmt}"
    return output_dir() / f"{Path(run_dir).name}-result{tag}.zip"


def existing_result_zip(
    run_dir: Optional[Path],
    workflow: str = "",
    log_path: Optional[Path] = None,
    debug: bool = True,
    fmt: str = DEFAULT_SPLAT_FORMAT,
    colmap: bool = False,
) -> Optional[str]:
    """The run's archive if one is already built and still current, else None.

    The read-only half of `build_result_zip(reuse=True)`: the Results tab
    calls this every time a run is *looked at*, so that looking never
    costs a packaging pass — that is a separate press. No lock is taken:
    `build_result_zip` swaps its archive in with `os.replace`, so a reader
    sees the old whole file or the new one, never a partial.
    """
    if not run_dir:
        return None
    archive = result_archive_path(run_dir, fmt)
    if archive.is_file() and archive_is_current(
        archive, Path(run_dir), workflow, log_path, debug, fmt, colmap
    ):
        return str(archive)
    return None


def build_result_zip(
    run_dir: Optional[Path],
    workflow: str = "",
    log_path: Optional[Path] = None,
    reuse: bool = False,
    debug: bool = True,
    fmt: str = DEFAULT_SPLAT_FORMAT,
    colmap: bool = False,
) -> Optional[str]:
    """One archive holding the deliverables: ply/, and colmap/ only if `colmap`.

    `fmt` picks the splat's format (`SPLAT_FORMATS`); see `_run_members`.

    Not `shutil.make_archive` over the whole run directory, which is what
    this used to be. A run directory also holds the final Dataset's 81
    full-resolution frames and its pointcloud, and — for any brush training
    given an `output_dir` rather than an `export_dir` — a
    `brush/training_<ms>/` of scaffolding. Zipping all of it produced a
    multi-gigabyte download whose top level was a b2c dataset rather than
    anything COLMAP-shaped, and left the person on the other end to work
    out which parts mattered.

    The run's log rides along as `log.txt` at the top level. It is the one
    thing outside the deliverables worth carrying: an archive that comes
    back wrong is debugged from the log that produced it, and that log
    lives under B2C_LOG_DIR — a different directory on the pod, and one
    that dies with the pod, so by the time the .zip is being looked at the
    log is usually already unreachable.

    So does `debug/` — see `debug_dirs`. The face splats and the camera
    dumps in there are small, and they are exactly what a misplaced face
    was diagnosed from on 2026-09-04, when the pod that held them had
    already been released and the diagnosis had to be triangulated back
    out of the exported renders instead. Neither the log nor `debug/`
    makes an archive on its own: a run that produced no deliverable has
    nothing to download.

    Built under a temporary name and moved into place, under a per-run
    lock. The archive path is fixed — one `<run>-result.zip` per run — and
    there are now three callers that can reach the same one at once: the
    Results tab, the All-results scan, and `GET /api/v1/runs/{name}/result`
    (a sync route, so several run in the threadpool together). Two of them
    opening it `"w"` at the same time interleave into a corrupt archive,
    and `FileResponse` streaming a file another thread has just truncated
    hands a client a short .zip with a 200 on it. `os.replace` is atomic,
    so a reader either gets the old whole archive or the new one.
    """
    if not result_dirs(run_dir, workflow):
        return None

    archive = result_archive_path(run_dir, fmt)
    with _archive_lock(archive):
        if reuse and archive_is_current(archive, Path(run_dir), workflow, log_path, debug, fmt, colmap):
            return str(archive)
        # Beside the destination, not in TMPDIR: os.replace is only atomic
        # within one filesystem, and on a pod those are different mounts.
        staging = archive.with_suffix(f".zip.{secrets.token_hex(4)}.part")
        try:
            # ZIP_STORED, not DEFLATE: PNGs and .ply files are already
            # compressed or nearly incompressible, and deflating ~2 GB of
            # them on a pod's CPU buys a couple of percent for minutes of
            # wall clock.
            with zipfile.ZipFile(staging, "w", compression=zipfile.ZIP_STORED) as bundle:
                bundle.comment = ARCHIVE_FORMAT
                _write_run_members(bundle, Path(run_dir), workflow, log_path, debug=debug, fmt=fmt, colmap=colmap)
            os.replace(staging, archive)
        finally:
            staging.unlink(missing_ok=True)
    return str(archive)


# The combined download's name. Fixed, not timestamped: it is a copy of
# every deliverable on the volume, and a new one per press would quietly
# fill the disk the runs themselves need.
BUNDLE_NAME = "all-results.zip"


def bundle_path(fmt: str = DEFAULT_SPLAT_FORMAT) -> Path:
    """The combined download for `fmt`; the default format's keeps `BUNDLE_NAME`."""
    tag = "" if _check_format(fmt) == DEFAULT_SPLAT_FORMAT else f"-{fmt}"
    return output_dir() / BUNDLE_NAME.replace(".zip", f"{tag}.zip")


def build_bundle_zip(
    states: List[RunState], reuse: bool = False, debug: bool = True,
    fmt: str = DEFAULT_SPLAT_FORMAT, colmap: bool = False,
) -> Optional[str]:
    """Every run's deliverables in one archive, each under its own run name.

    Built from the run directories rather than by zipping up the per-run
    archives: a zip of zips would mean a second full copy of deliverables
    the volume is already holding twice.

    With `reuse`, a bundle that `bundle_is_current` says already holds
    exactly these runs is handed back as it is. It is the biggest single
    copy the UI makes — every deliverable on the volume, again — and
    until 2026-09-10 it was made on every press of the button whether or
    not a run had finished since the last one.
    """
    archive = bundle_path(fmt)
    written = 0
    # Staged and moved into place under the same lock as a per-run archive,
    # and for the same reason — this path is fixed, so two presses of the
    # button write the same file. See `build_result_zip`.
    with _archive_lock(archive):
        if reuse and bundle_is_current(archive, states, debug, fmt, colmap):
            return str(archive)
        staging = archive.with_suffix(f".zip.{secrets.token_hex(4)}.part")
        try:
            with zipfile.ZipFile(staging, "w", compression=zipfile.ZIP_STORED) as bundle:
                bundle.comment = ARCHIVE_FORMAT
                for run_dir, workflow, log_path, prefix, p_debug, p_fmt, p_colmap in _bundle_parts(
                        states, debug, fmt, colmap
                ):
                    if _write_run_members(
                        bundle, run_dir, workflow, log_path, prefix=prefix, debug=p_debug, fmt=p_fmt,
                        colmap=p_colmap,
                    ):
                        written += 1
            if not written:
                archive.unlink(missing_ok=True)
                return None
            os.replace(staging, archive)
        finally:
            staging.unlink(missing_ok=True)
    return str(archive)


def run_recency(state: RunState) -> float:
    """When a run last mattered, for ordering the list newest-first."""
    if state.finished or state.started:
        return state.finished or state.started
    try:
        return Path(state.output_dir).stat().st_mtime if state.output_dir else 0.0
    except OSError:
        return 0.0


def discover_runs() -> List[RunState]:
    """Every run on this volume, newest first — not just this session's.

    `GpuScheduler` holds its runs in memory, so the **Active run** picker
    empties every time the UI process restarts while the runs themselves
    are still sitting in the output directory. This reads the volume
    instead, from two sources in descending order of what they know:

      * `run_jobs/<name>.status.json` — what the run itself published as
        it went: status, workflow, timings, step list, log path. The
        worker writes it by atomic replace, and it outlives both the
        worker and the UI process that spawned it.
      * a directory in the output root nobody published a status for — a
        run from before `pipeline.cli` published one, or one whose status
        file has been pruned. Nothing is known about it beyond what is on
        disk, so it is reported as `unknown` and packaged against the
        union of every shipped workflow's deliverables (see
        `result_subdirs`).

    A `pipeline.cli` run that still says queued or running but whose
    process is gone (`RunState.owner`) is reported failed: killed outright,
    it never got to say so itself, and nothing else would.
    """
    states: Dict[str, RunState] = {}
    for path in sorted(run_jobs_dir().glob("*.status.json")):
        try:
            data = json.loads(path.read_text())
            mtime = path.stat().st_mtime
        except (OSError, ValueError):
            continue  # caught a worker mid-write, or a truncated file
        state = RunState.from_dict(data)
        if state.status in ("queued", "running") and state.owner and run_owner_alive(state.owner, mtime) is False:
            state.status = "failed"
            state.finished = state.finished or mtime
            state.message = f"{state.message}: its process is gone".lstrip(": ")
        if state.name:
            states[state.name] = state
    for directory in sorted(p for p in output_dir().iterdir() if p.is_dir()):
        states.setdefault(directory.name, RunState(
            name=directory.name, status="unknown", output_dir=directory,
        ))
    return sorted(states.values(), key=run_recency, reverse=True)


def completed_runs() -> List[RunState]:
    """The runs on the volume that actually produced deliverables.

    "Completed" is judged by what is on disk, not by the status a run
    published: a run cancelled after its COLMAP export still has a COLMAP
    export, and a run whose status file was pruned still has its output.
    A run still in flight is left out — its exports are the last steps,
    and packaging one mid-write hands back half a dataset.
    """
    return [
        state for state in discover_runs()
        if state.status not in ("queued", "running")
        and result_dirs(state.output_dir, state.workflow)
    ]


def run_contents(state: RunState, debug: bool = True,
                 fmt: str = DEFAULT_SPLAT_FORMAT, colmap: bool = False) -> "tuple[str, int]":
    """One run's archive as a summary line and a total size in bytes: what `_run_members` packages for `fmt`
    (the splat by its file name, so a run that falls back from glTF to the PLY says so)."""
    groups: Dict[str, List[Path]] = {}
    for arcname, path, _c, _s in _run_members(Path(state.output_dir), state.workflow, state.log_path,
                                              debug=debug, fmt=fmt, colmap=colmap) if state.output_dir else []:
        top = Path(arcname).parts[0]
        groups.setdefault(arcname if top in (SPLAT_DIR, "log.txt") else top, []).append(path)
    total = 0
    for paths in groups.values():
        for f in paths:
            try:
                total += f.stat().st_size
            except OSError:  # pruned between the walk and the stat
                continue
    parts = [name if name.startswith(f"{SPLAT_DIR}/") or name == "log.txt" else f"{name}/ ({len(paths)})"
             for name, paths in groups.items()]
    return ", ".join(parts), total


def merged_runs(scheduler: GpuScheduler) -> List[RunState]:
    """Every run this box knows about: the scheduler's, then the volume's.

    Neither source is complete on its own. `GpuScheduler` holds its runs in
    memory and so knows things no file records — a job still sitting in the
    queue, and which physical GPU a running one landed on — but forgets
    everything when the server restarts. `discover_runs` reads the volume,
    which outlives the process but has nothing to say about a run that has
    not published a status file yet.

    So: the volume first, the scheduler's own states written over the top.
    A live run is described by the process watching it; everything older is
    described by what it left behind.

    Ordered in flight first, then most recent. `run_recency` alone would
    put a just-queued run *last*: it has no `started`, no `finished` and no
    output directory to take an mtime from, so it scores 0. Which is the
    opposite of what a caller reading the top of this list wants — the run
    it is waiting on.
    """
    states = {state.name: state for state in discover_runs()}
    for state in scheduler.list_runs():
        if state.name:
            states[state.name] = state
    return sorted(
        states.values(),
        key=lambda state: (state.status in ("queued", "running"), run_recency(state)),
        reverse=True,
    )


def _inside(path: Path, root: Path) -> bool:
    """`path` is strictly below `root` — never the root itself."""
    path, root = Path(path).resolve(), Path(root).resolve()
    return path != root and path.is_relative_to(root)


def clear_finished_runs(scheduler: GpuScheduler) -> List[str]:
    """Delete every run that is over, from the list and from the volume.

    "Over" is done, failed, cancelled, or `unknown` (an output directory
    nobody published a status for). A run whose status says queued or
    running is left alone even if no worker here owns it: that is also
    what a `pipeline.cli` run from an SSH shell looks like while it works
    (it publishes its status as a worker does, see `cli.run_workflow`).

    Everything the run left is removed: its output directory, its
    `<run>-result.zip`, its log, and its job/status files — and the
    all-results bundle, which copies them. The upload it
    was made from is not — one zip fans out to several runs. Paths a status
    file names are only deleted inside the directory they belong in, so a
    hand-edited status file cannot point this at anything else.
    """
    cleared = []
    for state in merged_runs(scheduler):
        if state.status in ("queued", "running") or not state.name:
            continue
        run_dir = Path(state.output_dir) if state.output_dir else output_dir() / state.name
        if _inside(run_dir, output_dir()):
            shutil.rmtree(run_dir, ignore_errors=True)
            for fmt in SPLAT_FORMATS:
                archive = result_archive_path(run_dir, fmt)
                with _archive_lock(archive):
                    archive.unlink(missing_ok=True)
        log = run_log_path(run_dir, state.log_path)
        if log is not None and _inside(log, log_dir()):
            log.unlink(missing_ok=True)
        for suffix in (".job.json", ".status.json"):
            (run_jobs_dir() / f"{state.name}{suffix}").unlink(missing_ok=True)
        cleared.append(state.name)
    if cleared:
        # Holds a copy of the cleared runs' deliverables; the next press of
        # All results builds it again from what is left.
        for fmt in SPLAT_FORMATS:
            bundle = bundle_path(fmt)
            with _archive_lock(bundle):
                bundle.unlink(missing_ok=True)
    scheduler.forget(cleared)
    return cleared


def find_run(scheduler: GpuScheduler, name: str) -> Optional[RunState]:
    """One run by name, from whichever source knows about it."""
    live = scheduler.snapshot(name)
    if live.name == name:
        return live
    return next((state for state in discover_runs() if state.name == name), None)
