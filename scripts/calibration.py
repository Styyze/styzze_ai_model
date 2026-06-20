from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any


DEFAULT_CALIBRATION_PATH = Path("data/calibration.json")
SHIRT_FIELDS = [
    "height",
    "neck",
    "shoulder_width",
    "chest_circumference",
    "waist",
    "hip",
    "arm_length",
    "sleeve_length",
]
TROUSER_FIELDS = [
    "height",
    "waist",
    "hip",
    "inseam",
    "outseam",
    "thigh",
    "calf",
    "ankle",
]


def _calibration_path() -> Path:
    return Path(os.getenv("STYYZE_CALIBRATION_PATH", str(DEFAULT_CALIBRATION_PATH)))


@lru_cache(maxsize=1)
def load_calibration() -> dict[str, Any]:
    path = _calibration_path()
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as file_obj:
        return json.load(file_obj)


def apply_calibration(
    tool: str,
    measurements: dict[str, Any],
    metadata: dict[str, Any],
    warnings: list[str],
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    calibration = load_calibration()
    tool_config = calibration.get("tools", {}).get(tool)
    if not tool_config:
        return measurements, metadata, warnings

    calibrated = dict(measurements)
    raw_measurements: dict[str, float] = {}
    applied_fields: list[str] = []

    for field, spec in tool_config.get("measurements", {}).items():
        value = measurements.get(field)
        if not isinstance(value, int | float):
            continue
        slope = float(spec.get("slope", 1.0))
        intercept = float(spec.get("intercept", 0.0))
        raw_measurements[field] = float(value)
        calibrated[field] = round(slope * float(value) + intercept, 2)
        applied_fields.append(field)

    if applied_fields:
        metadata = dict(metadata)
        metadata["calibration"] = {
            "version": calibration.get("version"),
            "dataset": calibration.get("dataset"),
            "applied_fields": applied_fields,
            "raw_measurements": raw_measurements,
        }

    return calibrated, metadata, warnings


def add_tailor_measurement_sets(
    measurements: dict[str, Any],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    metadata = dict(metadata)
    metadata["tailor_measurement_sets"] = {
        "shirt_required": {
            field: measurements[field]
            for field in SHIRT_FIELDS
            if isinstance(measurements.get(field), int | float)
        },
        "trouser_required": {
            field: measurements[field]
            for field in TROUSER_FIELDS
            if isinstance(measurements.get(field), int | float)
        },
    }
    return metadata
