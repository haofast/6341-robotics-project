import copy
import json
import math
from pathlib import Path


def load_corrections(setup):
    path = Path(setup) / "cell_corrections.json"

    if not path.exists():
        return {}

    cells = json.loads(path.read_text())["cells"]

    if not isinstance(cells, dict):
        raise ValueError("Save cell offsets using row,column keys")

    for key, correction in cells.items():
        coordinates = key.split(",")

        if len(coordinates) != 2 or any(not v.isdigit() for v in coordinates):
            raise ValueError(f'Invalid cell key: {key}')

        if not isinstance(correction, dict) or set(correction) - {"forward_mm", "right_mm"}:
            raise ValueError("Use forward_mm and right_mm fields")

        for value in correction.values():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("Use valid numbers for cell offsets")

    return cells


def corrected_pose(cell, pose, poses, board, model, limits, corrections):
    import numpy as np
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    from grasp_orientation import board_directions
    from trace_perimeter import JOINTS, joint_vector

    key = f"{cell[0]},{cell[1]}"
    correction = corrections.get(key, {})
    forward, right = correction.get("forward_mm", 0), correction.get("right_mm", 0)

    if not forward and not right:
        return copy.deepcopy(pose)

    directions = board_directions(poses, board, model)

    delta = (forward * directions["rows"] - right * directions["columns"]) / 1000
    seed = joint_vector(pose["grasp"])
    reference = model.forward_kinematics(seed)
    target = reference[:3, 3].copy()
    target[:2] += delta
    lower, upper = limits

    if np.any(seed < lower) or np.any(seed > upper):
        raise ValueError(f'Cell {key}: saved position exceeds motor limits')

    def errors(q):
        transform = model.forward_kinematics(q)
        rotation = Rotation.from_matrix(reference[:3, :3].T @ transform[:3, :3]).as_rotvec()
        return np.r_[(transform[:3, 3] - target) / 0.00025, rotation / math.radians(1.5)]

    solution = least_squares(
        errors, np.clip(seed, lower + 1e-7, upper - 1e-7), bounds=(lower, upper), max_nfev=160, diff_step=1e-4
    )
    actual = model.forward_kinematics(solution.x)
    position_error = np.linalg.norm(actual[:3, 3] - target)
    orientation_error = np.linalg.norm(Rotation.from_matrix(reference[:3, :3].T @ actual[:3, :3]).as_rotvec())

    if not np.isfinite(solution.x).all() or position_error > 0.0005 or orientation_error > math.radians(3):
        raise ValueError(
            f'Cell {key}: reduce the offset or reteach'
        )

    selected = copy.deepcopy(pose)
    selected["grasp"].update({f"{name}.pos": float(q) for name, q in zip(JOINTS, solution.x)})

    if "lift_mm" not in selected:
        hover = model.forward_kinematics(joint_vector(selected["hover"]))
        selected["lift_mm"] = float((hover[2, 3] - reference[2, 3]) * 1000)
        selected["gripper_open"] = selected["hover"]["gripper.pos"]

    print(f'Cell {cell}: forward {forward:+g}mm, right {right:+g}mm', flush=True)
    return selected
