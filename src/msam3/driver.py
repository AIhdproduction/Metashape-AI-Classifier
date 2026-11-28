"""Job manifests, stage orchestration, project locks, resume, and final LAS assembly."""

import json
import logging
import os
import re
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

import laspy
import numpy as np

from msam3 import backends
from msam3.cache import atomic_json, file_hash, json_hash
from msam3.config import Classes, Settings
from msam3.metashape_runner import run_metashape
from msam3.pipeline import process_chunk
from msam3.pointcloud.las_io import describe_output, merge_class_exports
from msam3.validation import validate_package

LOG = logging.getLogger(__name__)


def project_state(project: Path) -> dict:
    paths = [project, project.with_suffix(".files") / "project.zip"]
    return {
        str(path): {"bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
        for path in paths
        if path.is_file()
    }


def export_identity(project: Path, settings: Settings) -> str:
    """Identity of a stage 1 export. The model is deliberately absent: both share one export."""
    return json_hash(
        {
            "schema": 1,
            "project": project_state(project),
            "chunks": settings.metashape.chunks,
            "depth_maps": settings.visibility.mode == "depth_maps",
            "ground_assist": settings.ground_assist.model_dump(),
        }
    )


def check_project(project: Path) -> None:
    if not project.is_file() or project.suffix.lower() not in (".psx", ".psz"):
        raise FileNotFoundError(f"Saved Metashape .psx/.psz project not found: {project}")
    for lock in (project.with_suffix(".files") / "lock", Path(str(project) + ".lock")):
        if lock.exists():
            raise RuntimeError(f"Project is locked ({lock}). Close it in Metashape before running.")


@contextmanager
def job_lock(path: Path):
    """OS lock is released on process exit, including crashes; the file may remain."""
    stream = path.open("a+b")
    stream.seek(0, os.SEEK_END)
    if stream.tell() == 0:
        stream.write(b"0")
        stream.flush()
    stream.seek(0)
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        stream.close()
        raise RuntimeError(
            "Another msam3 process is using this project's work directory"
        ) from error
    try:
        yield
    finally:
        stream.close()


# The held lock and the open run log cannot be deleted on Windows; both are tiny.
KEEP_AFTER_CLEANUP = frozenset({"msam3.lock", "msam3.log"})


def _tree_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def clean_work_directory(work: Path, delivered: list[Path]) -> dict:
    """Delete a project's intermediate data once its final LAS is delivered and verified.

    Only a folder this program created (it holds job.json) is touched, and never when a
    delivered file lies inside it. A file another program still holds stays; the run has
    succeeded either way, so this never raises.
    """
    work = work.resolve()
    if not (work / "job.json").is_file():
        LOG.warning("Work data kept: %s is not a msam3 work folder", work)
        return {"deleted": False, "freed_bytes": 0, "work_dir": str(work)}
    for path in delivered:
        if path.resolve().is_relative_to(work):
            LOG.warning("Work data kept: the delivered file %s lies inside %s", path, work)
            return {"deleted": False, "freed_bytes": 0, "work_dir": str(work)}
    freed = 0
    kept = []
    for item in sorted(work.iterdir()):
        if item.name in KEEP_AFTER_CLEANUP:
            continue
        try:
            size = _tree_size(item)
            if item.is_dir() and not item.is_symlink():
                shutil.rmtree(item)
            else:
                item.unlink()
            freed += size
        except OSError as error:
            kept.append(str(item))
            LOG.warning("Work data could not be deleted completely: %s (%s)", item, error)
    LOG.info("Deleted work data: %.2f GB freed in %s", freed / 1024**3, work)
    return {"deleted": not kept, "freed_bytes": freed, "work_dir": str(work), "kept": kept}


def job_directory(project: Path, settings: Settings) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", project.stem)
    suffix = json_hash(str(project.resolve()).casefold())[:12]
    return settings.paths.work_dir / f"{safe}-{suffix}"


def execute(
    action: str, project: Path, settings: Settings, classes: Classes, voting_only: bool = False
) -> dict:
    # The missing-model instruction takes precedence over starting any external application.
    # Only the selected model is checked. Stage 3 hashes it to rule out a stale import.
    if action in ("run", "stage2", "stage3"):
        segmenter = backends.selected(settings)
        segmenter.require_files(settings)
        if action != "stage3" and not voting_only:
            segmenter.require_runtime()
    project = project.resolve()
    check_project(project)
    if action in ("run", "stage2") and not voting_only:
        # Before the Metashape export, which can take very long, and without loading a model.
        backends.selected(settings).require_gpu(settings)
    work = job_directory(project, settings)
    work.mkdir(parents=True, exist_ok=True)
    output = settings.paths.output_dir / work.name
    handler = logging.FileHandler(work / "msam3.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    logging.getLogger().addHandler(handler)
    try:
        with job_lock(work / "msam3.lock"):
            result = _execute(action, project, work, output, settings, classes, voting_only)
            if action in ("run", "stage3") and not settings.paths.keep_work_data:
                # Still under the lock, so no second process can be using the data.
                result["work_cleanup"] = clean_work_directory(
                    work, [Path(chunk["output"]) for chunk in result["chunks"]]
                )
            return result
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()


def _execute(
    action,
    project,
    work,
    output,
    settings,
    classes,
    voting_only,
    *,
    stage_runner=None,
    force_export=False,
):
    stage_runner = stage_runner or run_metashape
    started = time.perf_counter()
    segmenter = backends.selected(settings)
    identity = export_identity(project, settings)
    job = {
        "schema": 1,
        "project": str(project),
        "work_dir": str(work),
        "output_dir": str(output),
        "settings": segmenter.job_settings(settings),
        "model": segmenter.describe(),
        "classes": classes.model_dump(),
        "stage1_identity": identity,
    }
    job_path = work / "job.json"
    atomic_json(job_path, job)
    stage1_marker = work / "stage1_done.json"
    stage1 = (
        json.loads(stage1_marker.read_text(encoding="utf-8")) if stage1_marker.is_file() else None
    )
    reusable = not force_export and stage1 is not None and stage1.get("stage1_identity") == identity
    if reusable:
        reusable = all(
            all(
                (Path(chunk["directory"]) / name).is_file()
                for name in ("dense.las", "chunk.json", "cameras.json", "validation_samples.json")
            )
            for chunk in stage1["chunks"]
        )
    stage1_seconds = 0.0
    if not reusable:
        if action in ("stage2", "stage3"):
            raise RuntimeError(
                "Stage 1 export is missing or stale. Run msam3 stage1 --project ... first."
            )
        start = time.perf_counter()
        stage1 = stage_runner(1, job_path, work, settings.metashape)
        stage1_seconds = time.perf_counter() - start
    else:
        LOG.info("Reusing verified stage 1 package in %s", work)
    if action == "stage1":
        return stage1
    if action in ("run", "validate", "stage2"):
        # Validate ALL chunks before constructing the model.
        validation = {
            chunk["key"]: validate_package(Path(chunk["directory"]), settings)
            for chunk in stage1["chunks"]
        }
        atomic_json(work / "validation.json", validation)
        if action == "validate":
            return validation
        weights = segmenter.fingerprint(settings)
        model_hash = weights.model_hash
        model_identity = segmenter.run_identity(settings, classes, model_hash)
        LOG.info("%s weights SHA-256: %s", segmenter.title, weights.info["weights_sha256"])
        if weights.info.get("weights", "v1") != "v1":
            LOG.warning("%s: %s", segmenter.title, weights.info["weights"])
        cameras = [
            len(json.loads((Path(chunk["directory"]) / "cameras.json").read_text(encoding="utf-8")))
            for chunk in stage1["chunks"]
        ]
        # The progress display reads this line; keep its wording.
        LOG.info("Segmentation plan: %d chunks, %d cameras", len(cameras), sum(cameras))
        backend = None

        def backend_factory():
            nonlocal backend
            if backend is None:
                backend = segmenter.create(settings)
            return backend

        inputs = []
        for chunk in stage1["chunks"]:
            LOG.info("Workflow progress: classify")
            result = process_chunk(
                Path(chunk["directory"]),
                settings,
                classes,
                model_hash,
                backend_factory,
                voting_only,
                validation[chunk["key"]],
                model=weights.info,
            )
            result["report"]["timing_seconds"]["stage1"] = stage1_seconds
            result["model_identity"] = model_identity
            result["classes_hash"] = json_hash(classes.model_dump())
            result["stage1_identity"] = identity
            LOG.info("Workflow progress: verify")
            result["las_sha256"] = file_hash(Path(result["classified_las"]))
            atomic_json(Path(chunk["directory"]) / "stage2_result.json", result)
            inputs.append(result)
        if action == "stage2":
            return {"chunks": inputs, "model_identity": model_identity}
    else:
        model_hash = segmenter.fingerprint(settings).model_hash
        model_identity = segmenter.run_identity(settings, classes, model_hash)
        inputs = []
        for chunk in stage1["chunks"]:
            path = Path(chunk["directory"]) / "stage2_result.json"
            if not path.is_file():
                raise RuntimeError("Stage 2 result is missing; run msam3 stage2 first")
            inputs.append(json.loads(path.read_text(encoding="utf-8")))
    job["stage3_inputs"] = prepare_stage3_inputs(inputs, identity, classes, model_identity)
    atomic_json(job_path, job)
    start = time.perf_counter()
    stage3 = stage_runner(3, job_path, work, settings.metashape)
    # Persist our own project save before final LAS assembly, so disk-full recovery can resume.
    job["stage1_identity"] = export_identity(project, settings)
    stage1["stage1_identity"] = job["stage1_identity"]
    atomic_json(stage1_marker, stage1)
    for entry in inputs:
        entry["stage1_identity"] = job["stage1_identity"]
        atomic_json(Path(entry["directory"]) / "stage2_result.json", entry)
    atomic_json(job_path, job)
    for result in stage3["chunks"]:
        counts = merge_class_exports(
            result["parts"],
            Path(result["output"]),
            classes,
            result["crs_wkt"],
            settings.voting.batch_points,
            segmenter.title,
        )
        report = next(item["report"] for item in inputs if item["directory"] == result["directory"])
        if int(counts.sum()) != report["point_count"]:
            raise RuntimeError("Final LAS point count differs from classified source")
        delivered = describe_output(Path(result["output"]), result["parts"])
        result["output"] = delivered["path"]
        result["output_file"] = delivered
        report["timing_seconds"]["stage3"] = time.perf_counter() - start
        report["timing_seconds"]["driver_total"] = time.perf_counter() - started
        report["output_las"] = result["output"]
        report["output_file"] = delivered
        report["metashape_asset_key"] = result["asset_key"]
        atomic_json(Path(result["directory"]) / "report.json", report)
        atomic_json(Path(result["output"]).with_suffix(".report.json"), report)
    atomic_json(
        output / "report.json",
        {"chunks": stage3["chunks"], "timing_seconds": time.perf_counter() - started},
    )
    atomic_json(work / "run_done.json", stage3)
    for line in completion_lines(stage3):
        LOG.info("%s", line)
    return stage3


def completion_lines(stage3: dict) -> list[str]:
    """The final message names every delivered file by its full path and verified format."""
    lines = ["Complete. Classified project saved."]
    for result in stage3.get("chunks", []):
        info = result.get("output_file") or {"path": result["output"]}
        details = (
            f" (LAS {info['las_version']}, point format {info['point_format']}, "
            "all class codes preserved)"
            if "las_version" in info
            else ""
        )
        lines.append(f"Final classified LAS{details}: {info['path']}")
    return lines


def prepare_stage3_inputs(
    inputs: list[dict], identity: str, classes: Classes, model_identity: dict | None = None
) -> list[dict]:
    """Verify stage-2 files and add the import contract used by Metashape stage 3."""
    prepared = []
    for source in inputs:
        result = dict(source)
        if result["classes_hash"] != json_hash(classes.model_dump()):
            raise ValueError("Classes changed since stage 2. Rerun stage2 before importing.")
        if result["stage1_identity"] != identity:
            raise ValueError("Stage 2 results belong to an older stage 1 export; rerun stage2.")
        if model_identity is not None and result.get("model_identity") != model_identity:
            raise ValueError(
                "Model, weights or settings changed since stage 2. Rerun stage2 before importing."
            )
        if file_hash(Path(result["classified_las"])) != result["las_sha256"]:
            raise ValueError("Classified LAS changed since stage 2; rerun stage2")
        metadata = json.loads(
            (Path(result["directory"]) / "chunk.json").read_text(encoding="utf-8")
        )
        contract = {"las": result["las_sha256"], "source": metadata["source_signature"]}
        if result.get("model_identity"):
            # Equal labels of another model still become their own, correctly named asset.
            contract["model"] = {
                key: result["model_identity"][key] for key in ("backend", "model_hash")
            }
        result["import_id"] = json_hash(contract)
        with laspy.open(result["classified_las"]) as reader:
            # Explicit millimetre precision prevents Metashape's coarse auto quantization.
            result["precision_m"] = min(0.001, float(np.min(reader.header.scales)))
        prepared.append(result)
    return prepared
