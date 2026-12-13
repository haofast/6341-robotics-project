"""Shared per-cell XY calibration, expressed in board millimeters.

Forward means increasing row (away from row 0); right means decreasing column
(toward column 0). Left is toward column 5 on the current board.
Always apply to the original taught pose, once, before stacking adjustments.
"""

import copy
import json
import math
from pathlib import Path


def load_corrections(setup):
    # Treat absent corrections as zero, but reject malformed saved offsets before motion planning.
    path = Path(setup) / "cell_corrections.json"

    if not path.exists():
        return {}

    cells = json.loads(path.read_text())["cells"]

    if not isinstance(cells, dict):
        raise ValueError(f"{path}: cells must be an object keyed by row,column.")

    for key, correction in cells.items():
        coordinates = key.split(",")

        if len(coordinates) != 2 or any(not v.isdigit() for v in coordinates):
            raise ValueError(f"Invalid cell correction key {key!r}.")

        if not isinstance(correction, dict) or set(correction) - {"forward_mm", "right_mm"}:
            raise ValueError(f"{key}: use forward_mm and right_mm correction fields.")

        for value in correction.values():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{key}: corrections must be finite millimeter values.")

    return cells


def corrected_pose(cell, pose, poses, board, model, limits, corrections):
    import numpy as np
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    from grasp_orientation import board_directions
    from trace_perimeter import JOINTS, joint_vector

    # Apply board-relative offsets to a copy of the taught grasp so corrections never accumulate.
    key = f"{cell[0]},{cell[1]}"
    correction = corrections.get(key, {})
    forward, right = correction.get("forward_mm", 0), correction.get("right_mm", 0)

    if not forward and not right:
        return copy.deepcopy(pose)

    directions = board_directions(poses, board, model)

    # Convert board millimeters into base-frame meters; right is opposite increasing column.
    delta = (forward * directions["rows"] - right * directions["columns"]) / 1000
    seed = joint_vector(pose["grasp"])
    reference = model.forward_kinematics(seed)
    target = reference[:3, 3].copy()
    target[:2] += delta
    lower, upper = limits

    if np.any(seed < lower) or np.any(seed > upper):
        raise ValueError(f"Cell {key}: taught pose is outside joint limits.")

    def errors(q):
        # Preserve the taught orientation while shifting the tool to the corrected cell center.
        transform = model.forward_kinematics(q)
        rotation = Rotation.from_matrix(reference[:3, :3].T @ transform[:3, :3]).as_rotvec()
        return np.r_[(transform[:3, 3] - target) / 0.00025, rotation / math.radians(1.5)]

    # Use the original teaching as the IK seed and constrain the corrected pose to the model bounds.
    solution = least_squares(
        errors, np.clip(seed, lower + 1e-7, upper - 1e-7), bounds=(lower, upper), max_nfev=160, diff_step=1e-4
    )
    actual = model.forward_kinematics(solution.x)
    position_error = np.linalg.norm(actual[:3, 3] - target)
    orientation_error = np.linalg.norm(Rotation.from_matrix(reference[:3, :3].T @ actual[:3, :3]).as_rotvec())

    if not np.isfinite(solution.x).all() or position_error > 0.0005 or orientation_error > math.radians(3):
        raise ValueError(
            f"Cell {key}: cannot apply correction within 0.5 mm and 3 degrees. "
            "Reteach this cell or reduce the correction."
        )

    # Store the result in a copy so a later call starts from the uncorrected teaching again.
    selected = copy.deepcopy(pose)
    selected["grasp"].update({f"{name}.pos": float(q) for name, q in zip(JOINTS, solution.x)})

    if "lift_mm" not in selected:
        hover = model.forward_kinematics(joint_vector(selected["hover"]))
        selected["lift_mm"] = float((hover[2, 3] - reference[2, 3]) * 1000)
        selected["gripper_open"] = selected["hover"]["gripper.pos"]

    print(f"Cell {cell} correction: forward {forward:+g} mm, right {right:+g} mm.", flush=True)
    return selected
