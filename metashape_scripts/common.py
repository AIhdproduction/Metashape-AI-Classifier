"""Shared embedded-Python helpers. Standard library and Metashape only."""

import csv
import hashlib
import json
import logging
import math
import re
import sys
import time
from pathlib import Path

import Metashape

LOG = logging.getLogger("msam3.metashape")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    # The app reads these files every second; Windows refuses a replace during such a read.
    for attempt in range(60):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 59:
                raise
            time.sleep(0.05)


def read_job():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if len(sys.argv) != 2:
        raise RuntimeError("Expected exactly one script argument: the absolute job.json path")
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    check_metashape()
    LOG.info("Metashape %s; job %s", Metashape.app.version, sys.argv[1])
    return job


def check_metashape():
    version = tuple(int(p) for p in Metashape.app.version.split(".")[:2])
    if version < (2, 0):
        raise RuntimeError("Metashape Professional 2.x is required; version 1.x is unsupported")
    if version < (2, 2):
        raise RuntimeError("Metashape 2.2+ is required for verified point-cloud import options")
    if version[0] != 2:
        raise RuntimeError(
            "This adapter supports Metashape 2.x; newer major APIs need verification"
        )
    if not Metashape.app.activated:
        raise RuntimeError(
            "No active Metashape Professional license. Make a floating license "
            "available or activate your installation, then retry. See the log."
        )


def open_document(project):
    path = Path(project)
    locks = [path.with_suffix(".files") / "lock", Path(str(path) + ".lock")]
    if any(lock.exists() for lock in locks):
        raise RuntimeError("Project is locked. Close it in the Metashape GUI before running msam3.")
    document = Metashape.Document()
    try:
        document.open(str(path), read_only=False, ignore_lock=False)
    except RuntimeError as error:
        raise RuntimeError(
            "Cannot open project for writing. Close it in Metashape and check its lock, "
            "permissions and Professional license: " + str(error)
        ) from error
    return document


def matrix_values(matrix):
    return [[float(matrix[row, col]) for col in range(4)] for row in range(4)]


def calibration_values(calibration):
    names = ("f", "cx", "cy", "k1", "k2", "k3", "k4", "p1", "p2", "b1", "b2")
    values = {name: float(getattr(calibration, name)) for name in names}
    for name in ("p3", "p4"):
        values[name] = float(getattr(calibration, name, 0.0))
    return values


def camera_record(camera, project):
    calibration = camera.calibration or camera.sensor.calibration
    if calibration is None:
        raise RuntimeError("Missing adjusted calibration for camera " + camera.label)
    if camera.photo is None or not camera.photo.path:
        raise RuntimeError("Missing source photo for camera " + camera.label)
    path = Path(camera.photo.path)
    if not path.is_absolute():
        path = Path(project).parent / path
    return {
        "key": camera.key,
        "label": camera.label,
        "image_path": str(path.resolve()),
        "width": calibration.width,
        "height": calibration.height,
        "transform": matrix_values(camera.transform),
        "calibration": calibration_values(calibration),
        "orientation": camera.orientation,
    }


def _source_state(chunk, cameras):
    return {
        "point_cloud_key": chunk.point_cloud.key,
        "point_count": chunk.point_cloud.point_count,
        "transform": matrix_values(chunk.transform.matrix),
        "crs": chunk.crs.wkt if chunk.crs else None,
        "cameras": cameras,
    }


def _source_checksum(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def source_signature(chunk, cameras):
    return _source_checksum(_source_state(chunk, cameras))


def source_signature_matches(chunk, metadata, exported_cameras, current_cameras):
    current = _source_state(chunk, current_cameras)
    expected = metadata["source_signature"]
    if _source_checksum(current) == expected:
        return True

    # Separate Metashape processes can reconstruct the same camera matrix
    # with different last bits. Verify the recorded snapshot before comparing it.
    original = {
        "point_cloud_key": metadata["point_cloud_key"],
        "point_count": metadata["point_count"],
        "transform": metadata["transform"],
        "crs": metadata["crs_wkt"],
        "cameras": [
            {k: v for k, v in camera.items() if k != "depth_map"} for camera in exported_cameras
        ],
    }
    if _source_checksum(original) != expected:
        return False
    before, after = original.pop("cameras"), current.pop("cameras")
    if original != current or len(before) != len(after):
        return False
    for saved, active in zip(before, after):
        a = saved.copy()
        b = active.copy()
        saved_matrix, active_matrix = a.pop("transform"), b.pop("transform")
        if a != b or not all(
            math.isclose(
                saved_matrix[row][column], active_matrix[row][column], rel_tol=0, abs_tol=1e-12
            )
            for row in range(4)
            for column in range(4)
        ):
            return False
    return True


def safe_name(label):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", label).strip("._")[:80] or "chunk"


def export_cloud(chunk, path, crs, key, classes=None, progress=None):
    parameters = dict(
        path=str(path),
        format=Metashape.PointCloudFormatLAS,
        source_data=Metashape.PointCloudData,
        point_clouds=[key],
        crs=crs,
        save_point_color=True,
        save_point_classification=True,
        save_point_confidence=True,
        save_point_normal=True,
        colors_rgb_8bit=False,
        binary=True,
        clip_to_boundary=False,
        clip_to_region=False,
    )
    if classes is not None:
        parameters["classes"] = classes
    if progress is not None:
        parameters["progress"] = progress
    chunk.exportPointCloud(**parameters)
    if not Path(path).is_file():
        raise RuntimeError("Metashape did not create the LAS export: " + str(path))


def write_legends(directory, classes, model=None):
    rows = [
        {
            "name": "Unclassified",
            "code": classes["unknown_code"],
            "color": classes.get("unknown_color", "#808080"),
            "prompts": [],
        }
    ]
    rows.extend(classes["classes"])
    named = [dict(row, model=model) for row in rows] if model else rows
    write_json(Path(directory) / "class_legend.json", named)
    with (Path(directory) / "class_legend.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["name", "code", "color", "prompts"], delimiter=";"
        )
        writer.writeheader()
        writer.writerows(
            dict(
                row,
                color=row.get("color", classes.get("unknown_color", "#808080")),
                prompts=" | ".join(row["prompts"]),
            )
            for row in rows
        )


def run_guarded(function):
    try:
        function(read_job())
    except Exception:
        LOG.exception("Metashape stage failed")
        raise SystemExit(1) from None
