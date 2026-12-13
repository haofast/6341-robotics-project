"""Shared, physically measured opening limit for the SO-101 cube gripper."""

import json
import math
from pathlib import Path


# Share one gripper calibration across cells and all supported execution workflows.
CALIBRATION = Path(__file__).resolve().parent / "setup-data/gripper_calibration.json"


def cube_grasp(taught_grasp):
    """Use one shared closing target across cells and jaw orientations (0–100)."""

    # Prefer the shared saved closure over per-cell teaching; this target is a position, not a grip force.
    saved = json.loads(CALIBRATION.read_text()) if CALIBRATION.exists() else {}
    closed = float(saved.get("grasp_position", 12.0))

    if not math.isfinite(closed) or not 0 <= closed <= 100:
        raise ValueError("grasp_position must be within the calibrated 0–100 range.")

    return closed


def cube_opening(taught_open, grasp):
    """Limit opening on LeRobot's 0–100 scale, without changing grip force."""

    # Prefer the measured jaw gap while retaining a valid opening above the closing target.
    opened, closed = float(taught_open), float(grasp)

    if CALIBRATION.exists():
        saved = json.loads(CALIBRATION.read_text())
        limit = float(saved["open_position"])

        if not math.isfinite(limit) or not 0 < limit <= 100:
            raise ValueError(f"Invalid open_position in {CALIBRATION}.")

        opened = min(opened, limit)

    if not all(map(math.isfinite, (opened, closed))) or not 0 <= closed < opened <= 100:
        raise ValueError(
            "Cube opening must exceed the taught grasp on the 0–100 scale. "
            "Recalibrate with python vision-service/calibrate_gripper.py."
        )

    return opened
