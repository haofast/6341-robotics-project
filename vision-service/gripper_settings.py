import json
import math
from pathlib import Path


CALIBRATION = Path(__file__).resolve().parent / "setup-data/gripper_calibration.json"


def cube_grasp(taught_grasp):
    saved = json.loads(CALIBRATION.read_text()) if CALIBRATION.exists() else {}
    closed = float(saved.get("grasp_position", 12.0))

    if not math.isfinite(closed) or not 0 <= closed <= 100:
        raise ValueError("Jaw closing value must be between 0 and 100")

    return closed


def cube_opening(taught_open, grasp):
    opened, closed = float(taught_open), float(grasp)

    if CALIBRATION.exists():
        saved = json.loads(CALIBRATION.read_text())
        limit = float(saved["open_position"])

        if not math.isfinite(limit) or not 0 < limit <= 100:
            raise ValueError("Invalid saved jaw opening")

        opened = min(opened, limit)

    if not all(map(math.isfinite, (opened, closed))) or not 0 <= closed < opened <= 100:
        raise ValueError(
            "Jaw opening must be wider than the grip"
        )

    return opened
