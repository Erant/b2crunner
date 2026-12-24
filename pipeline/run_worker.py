"""`python -m pipeline.run_worker --job J --status S` — run one workflow to
completion as its own OS process, publishing progress as it goes.

This is `pipeline.cli run_workflow`'s orchestration (load spec -> apply
overrides -> wait on required models -> load dataset -> run -> save),
adapted for a caller that isn't watching stdout: the scheduler in
`pipeline.webui` spawns one of these per submitted run, `CUDA_VISIBLE_DEVICES`
-pinned to one physical GPU in the parent's `Popen` call (see
`GpuScheduler`), and needs to read this run's status back without blocking
on it.

There is deliberately no queue, socket, or request/response protocol: the
whole of the IPC is one small JSON file, atomically replaced after every
`RunEvent`, mirroring the marker-file pattern `pipeline.models` already uses
for prefetch status. A crashed or OOM-killed worker leaves whatever it last
published; the scheduler treats a dead process with a non-terminal status as
failed.

Nothing here sets or reads `CUDA_VISIBLE_DEVICES` — by the time this
interpreter starts, the parent has already put it in the environment, so
every step (`Param("device", "cuda", ...)`), subprocess dispatch, and
resident worker underneath sees the one physical GPU this process was
pinned to as device 0. That's the entire multi-GPU mechanism; nothing in
`pipeline/steps/*` needs to know a second GPU exists.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import signal
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Optional

from . import steps  # noqa: F401  registers every Step; this is an entrypoint
from .dataset import Dataset
from .logging_setup import setup_logging
from .run_state import (
    HEARTBEAT_SECONDS, PREVIEW_DIRNAME, RunJob, RunState, StepRecord, same_previews, write_previews,
)
from .runner import RunCancelled, RunEvent, WorkflowRunner
from .workflow import WorkflowSpec, apply_ui_overrides, load_envs

logger = logging.getLogger(__name__)

# Flipped by the SIGTERM handler; checked at step boundaries only — a step
# is a single opaque call (often a subprocess holding the GPU), and tearing
# one down mid-flight risks leaving the card in a state the next run on this
# slot inherits.
_cancelled = False


def _handle_sigterm(signum, frame) -> None:
    global _cancelled
    _cancelled = True


#: Step types whose preview shows the frames cut out by `dataset.masks` —
#: the ones that measure a matte without applying it (see _capture_previews).
MATTE_PREVIEW_STEPS = frozenset({"rmbg"})


class _StatusWriter:
    """Builds a `RunState` off `RunEvent`s and atomically publishes it."""

    def __init__(self, state: RunState, status_path: Path) -> None:
        self.state = state
        self.status_path = status_path
        # The last sheet kept, for `_capture_previews` to compare the next
        # one against — the latest step's, or an earlier step's when the
        # steps since changed nothing visible.
        self._last_previews: list[str] = []
        self._heartbeat: Optional[threading.Event] = None

    def start_heartbeat(self, interval: float = HEARTBEAT_SECONDS) -> None:
        """Touch the status file every `interval` until `finish`, so a reader
        that cannot see this process (another container) can still tell a
        live run from one whose container is gone (`run_owner_alive`).
        Only `pipeline.cli` runs need it: a scheduler's worker is watched
        by its scheduler."""
        stop = self._heartbeat = threading.Event()

        def beat() -> None:
            while not stop.wait(interval):
                try:
                    os.utime(self.status_path)
                except OSError:
                    pass  # removed or mid-replace: the next publish rewrites it

        threading.Thread(target=beat, name="status-heartbeat", daemon=True).start()

    def publish(self) -> None:
        tmp = self.status_path.with_suffix(self.status_path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.state.to_dict()))
        os.replace(tmp, self.status_path)

    def message(self, text: str) -> None:
        self.state.message = text
        self.publish()

    def _capture_previews(self, event: RunEvent) -> tuple[list[str], bool]:
        """This step's preview paths, and whether they were dropped for
        being identical to the last sheet kept."""
        if event.context is None or not self.state.output_dir:
            return [], False
        try:
            images = event.context.get("dataset.images")
        except (KeyError, AttributeError, TypeError):
            return [], False
        if not images:
            return [], False
        # The mask is composited in only where it is a MATTE the step just
        # measured and has not applied — rmbg's. Everywhere else
        # dataset.masks is either already baked into the pixels or is not a
        # matte at all: after inject_anchor, mask_splat and the denoise it is
        # the VACE control mask, not a matte; while the frozen studio
        # backdrop shipped (dfd67b0, reverted) it was 0.0 over the room, and
        # laying the frame over grey through it painted the room out of
        # every preview of those steps.
        masks = None
        if event.step_name in MATTE_PREVIEW_STEPS:
            try:
                masks = event.context.get("dataset.masks")
            except (KeyError, AttributeError, TypeError):
                masks = None
        try:
            names = event.context.get("dataset.image_names") or []
        except (KeyError, AttributeError, TypeError):
            names = []

        destination = (
            Path(self.state.output_dir) / PREVIEW_DIRNAME
            / f"{event.index:02d}_{event.step_id}"
        )
        try:
            previews = write_previews(images, masks, names, destination)
        except Exception:  # a debugging aid must never take down the run
            logger.warning("could not write previews for step %s", event.step_id, exc_info=True)
            return [], False
        # A step that left the sampled frames as it found them gets no row
        # of its own: the sheet is for spotting the step that changed
        # something, and a repeated row only pushes that one further down.
        if same_previews(previews, self._last_previews):
            shutil.rmtree(destination, ignore_errors=True)
            return [], True
        self._last_previews = previews
        return previews, False

    def __call__(self, event: RunEvent) -> None:
        previews, unchanged = (
            self._capture_previews(event) if event.kind == "step_end" else ([], False)
        )

        if event.kind == "step_start":
            self.state.current = event.index
            self.state.message = f"[{event.index}/{event.total}] {event.step_id}"
            self.state.steps[event.index - 1].status = "running"
        elif event.kind == "step_end":
            record = self.state.steps[event.index - 1]
            record.status = "done"
            record.elapsed = event.elapsed
            record.previews = previews
            record.unchanged = unchanged
        elif event.kind == "step_error":
            record = self.state.steps[event.index - 1]
            record.status = "failed"
            record.elapsed = event.elapsed
        elif event.kind == "step_skipped":
            self.state.current = event.index
            self.state.steps[event.index - 1].status = "skipped"
        self.publish()

        if event.kind == "step_start" and _cancelled:
            raise RunCancelled(f"cancelled before step {event.index} ({event.step_id})")

    def finish(self, status: str, message: str = "", error: str = "") -> None:
        if self._heartbeat is not None:
            self._heartbeat.set()
        self.state.status = status
        self.state.finished = time.time()
        if message:
            self.state.message = message
        if error:
            self.state.error = error
        self.publish()


def _run(job: RunJob, status_path: Path) -> int:
    from .doctor import log_machine_banner
    from .models import is_ready, registry, required_for_steps, wait_until_ready

    log_path = setup_logging(run_name=job.run_name)

    writer = _StatusWriter(
        RunState(
            name=job.run_name, workflow=job.workflow_name, status="running",
            started=time.time(), output_dir=Path(job.output_dir), log_path=log_path,
        ),
        status_path,
    )
    writer.publish()

    try:
        spec = WorkflowSpec.from_yaml(Path(job.workflow_path))
        apply_ui_overrides(spec, job.global_overrides, job.step_overrides)
        # The submitter already applied these — this is the same rule stated
        # where the run actually happens, so a job JSON that reached here by
        # some other route cannot start an export whose `requires:` is off.
        spec.apply_output_requirements()
        spec.validate()

        if "output_root" in spec.globals and "output_root" not in job.global_overrides:
            spec.globals["output_root"] = job.output_dir

        # Published so packaging knows what this run was asked for — see
        # RunState.outputs. Taken after apply_output_requirements, so a
        # `requires:` that forced one off is reflected.
        writer.state.outputs = {
            output.name: output.always or bool(spec.globals.get(output.name))
            for output in spec.outputs
        }
        writer.state.total = len(spec.steps)
        writer.state.steps = [
            StepRecord(i, s.id, s.step, status="pending")
            for i, s in enumerate(spec.steps, start=1)
        ]
        writer.publish()

        logger.info(
            "run '%s' (%s) on CUDA_VISIBLE_DEVICES=%s",
            job.run_name, spec.name, os.environ.get("CUDA_VISIBLE_DEVICES", "(unset)"),
        )
        logger.info("output: %s", job.output_dir)
        # What this run was overridden with, spelled into its own log —
        # which is the log that rides in its result .zip as `log.txt`. A
        # sweep is a dozen archives whose only difference is a knob or
        # two, and without this line the archive does not say which one it
        # was: the run name carries the subject, not the settings.
        if job.global_overrides:
            logger.info("settings: %s", json.dumps(job.global_overrides, sort_keys=True, default=str))
        for step_id, values in sorted(job.step_overrides.items()):
            logger.info("step params: %s: %s", step_id, json.dumps(values, sort_keys=True, default=str))
        log_machine_banner()

        # Scoped to the steps this run will actually execute — a run with
        # export_ply switched off must not block on a checkpoint only the
        # skipped step needs.
        needed = required_for_steps(step.step for step in spec.enabled_steps())
        if needed and not all(is_ready(key) for key in needed):
            def report(missing: list[str]) -> None:
                writer.message(
                    f"waiting for model download: {', '.join(missing)} "
                    f"(~{sum(registry()[k].approx_gb for k in missing):.0f} GB)"
                )

            logger.info("models this workflow needs: %s", ", ".join(needed))
            report(needed)
            wait_until_ready(needed, on_wait=report)
            writer.message("")
            logger.info("all required models present")

        if spec.input == "video":
            WorkflowRunner(spec, envs=load_envs(job.envs_path), on_event=writer).run({}, keep=())
            writer.finish("done", message="complete")
            return 0

        if job.reference_image:
            dataset = Dataset.from_reference_image(job.reference_image, prompt=job.prompt or None)
            logger.info(
                "starting from reference image %s (%dx%d)",
                job.reference_image, *dataset.resolution,
            )
        else:
            dataset = Dataset.from_disk(job.dataset_dir)
            logger.info(
                "loaded %s: %d frames, %d cameras, %d points",
                job.dataset_dir, len(dataset.images), len(dataset.cameras),
                len(dataset.points_3d[0]),
            )
            if job.prompt:
                dataset.prompt = job.prompt

        envs = load_envs(job.envs_path)
        runner = WorkflowRunner(spec, envs=envs, on_event=writer)
        ctx = runner.run({"dataset": dataset}, keep=("dataset",))

        final: Dataset = ctx.get("dataset")
        saved = final.to_disk(Path(job.output_dir))
        logger.info("saved final dataset to %s (%d frames)", saved, len(final.images))

        writer.finish("done", message=f"complete — {len(final.images)} frames in {saved}")
        return 0
    except RunCancelled as exc:
        logger.warning("run cancelled: %s", exc)
        writer.finish("cancelled", message=str(exc))
        return 3
    except Exception as exc:
        logger.error("run failed: %s", exc)
        logger.debug("%s", traceback.format_exc())
        writer.finish(
            "failed", message=f"{type(exc).__name__}: {exc}", error=traceback.format_exc(),
        )
        return 1


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, help="Path to the RunJob JSON")
    parser.add_argument("--status", required=True, help="Path to publish RunState JSON to")
    args = parser.parse_args(argv)

    signal.signal(signal.SIGTERM, _handle_sigterm)

    job = RunJob.from_dict(json.loads(Path(args.job).read_text()))
    return _run(job, Path(args.status))


if __name__ == "__main__":
    sys.exit(main())
