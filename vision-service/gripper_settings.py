"""Shared, physically measured opening limit for the SO-101 cube gripper."""

import json
import math
from pathlib import Path


CALIBRATION = Path(__file__).resolve().parent / "setup-data/gripper_calibration.json"


def cube_grasp(taught_grasp):
    """Close beyond the taught contact position, on the calibrated 0–100 scale."""
    taught = float(taught_grasp)
    saved = json.loads(CALIBRATION.read_text()) if CALIBRATION.exists() else {}
    margin = float(saved.get("grasp_close_margin", 2.0))
    if not math.isfinite(taught) or not 0 <= taught <= 100:
        raise ValueError("Taught grasp must be within the calibrated 0–100 range.")
    if not math.isfinite(margin) or not 0 <= margin <= 10:
        raise ValueError("grasp_close_margin must be between 0 and 10 calibrated position units.")
    return max(0.0, taught - margin)


def cube_opening(taught_open, grasp):
    """Limit opening on LeRobot's 0–100 scale, without changing grip force."""
    opened, closed = float(taught_open), float(grasp)
    if CALIBRATION.exists():
        saved = json.loads(CALIBRATION.read_text())
        limit = float(saved["open_position"])
        if not math.isfinite(limit) or not 0 < limit <= 100:
            raise ValueError(f"Invalid open_position in {CALIBRATION}.")
        opened = min(opened, limit)
    if not all(map(math.isfinite, (opened, closed))) or not 0 <= closed < opened <= 100:
        raise ValueError("Cube opening must exceed the taught grasp on the 0–100 scale. "
                         "Recalibrate with python vision-service/calibrate_gripper.py.")
    return opened
