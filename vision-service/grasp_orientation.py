"""Choose an unblocked board axis and solve a grasp with that jaw direction.

The SO-101 URDF's jaw hinge opens in the tool X/Z plane. At a downward
grasp, tool X is the horizontal jaw opening direction (sign is irrelevant).
Occupancy is (row, column, top_layer); higher neighbors also block descent.
"""

import math
import copy
import hashlib
import json
from pathlib import Path

PLANNED_HEADING_TOLERANCE_DEG = 0.5
# Allow a small interpolation error in transit; keep the final target tighter.
PLANNED_PATH_HEADING_TOLERANCE_DEG = 1.0
MEASURED_HEADING_TOLERANCE_DEG = 2.0


def board_signature(board):
    geometry = {key: value for key, value in board.items() if not key.startswith("_")}
    return hashlib.sha256(json.dumps(geometry, sort_keys=True, allow_nan=False).encode()).hexdigest()


def calibrated_board(board, setup):
    """Attach a physically taught jaw reference without rotating position offsets."""
    path = Path(setup) / "gripper_orientation.json"
    result = copy.deepcopy(board)
    if not path.exists():
        return result
    reference = json.loads(path.read_text())
    if reference["board_signature"] != board_signature(board):
        raise ValueError("Board setup changed since gripper orientation calibration. "
                         "Run python vision-service/calibrate_board_orientation.py again.")
    direction = reference["column_direction_base"]
    if (not isinstance(direction, list) or len(direction) != 2 or
            any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in direction)
            or abs(math.hypot(*direction) - 1) > .001):
        raise ValueError(f"Invalid measured jaw direction in {path}.")
    result["_jaw_reference_column"] = direction
    return result


def placement_center_offset(setup, cell=None):
    """Return a cell override or the default tool-frame centering estimate, in meters."""
    import numpy as np
    path = Path(setup) / "placement_calibration.json"
    if not path.exists():
        return np.zeros(3)
    calibration = json.loads(path.read_text())
    value = calibration.get("gripper_center_offset_mm", [0, 0, 0])
    overrides = calibration.get("gripper_center_offsets_mm", {})
    if not isinstance(overrides, dict):
        raise ValueError(f"Invalid gripper_center_offsets_mm in {path}.")
    if cell is not None:
        value = overrides.get(f"{cell[0]},{cell[1]}", value)
    if (not isinstance(value, list) or len(value) != 3 or
            any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value)):
        raise ValueError(f"Invalid gripper_center_offset_mm in {path}.")
    return np.asarray(value, dtype=float) / 1000


def jaw_directions(poses, board, model):
    """Use a physical alignment reference for wrist yaw, independent of grid XYZ."""
    import numpy as np
    geometry = board_directions(poses, board, model)
    if "_jaw_reference_column" not in board:
        return geometry
    column = np.asarray(board["_jaw_reference_column"], dtype=float)
    column /= np.linalg.norm(column)
    row = np.array([column[1], -column[0]])
    # Keep the board's handedness. Opposed jaw headings are equivalent.
    if np.linalg.det(np.array([geometry["rows"], geometry["columns"]])) < 0:
        row = -row
    return {"rows": row, "columns": column}


def heading_error_degrees(heading, direction):
    """Jaw pairs have the same alignment at 0 and 180 degrees."""
    if math.hypot(*heading) < .2:
        return 90.0
    angle = math.atan2(direction[0] * heading[1] - direction[1] * heading[0],
                       direction[0] * heading[0] + direction[1] * heading[1])
    return abs(math.degrees((angle + math.pi / 2) % math.pi - math.pi / 2))


def compensated_roll(zero_axis, quarter_axis, direction, previous, lower, upper):
    """Find roll in radians giving a fixed world jaw heading for the other joints.

    The tool X axis is u*cos(roll) + v*sin(roll), with u and v obtained
    from FK at roll=0 and roll=90 degrees. This compensates for shoulder
    rotation AND changing wrist flex, rather than interpolating roll alone.
    """
    a = direction[0]*zero_axis[1] - direction[1]*zero_axis[0]
    b = direction[0]*quarter_axis[1] - direction[1]*quarter_axis[0]
    if math.hypot(a, b) < 1e-10:
        candidates = [previous]
    else:
        base = math.atan2(-a, b)
        first = math.ceil((lower-base)/math.pi)
        last = math.floor((upper-base)/math.pi)
        candidates = [base + k*math.pi for k in range(first, last+1)]
    valid = []
    for angle in candidates:
        heading = [zero_axis[i]*math.cos(angle) + quarter_axis[i]*math.sin(angle) for i in (0, 1)]
        if lower <= angle <= upper and heading_error_degrees(heading, direction) <= .01:
            valid.append(angle)
    if not valid:
        raise ValueError("Cannot maintain board-relative jaw heading within wrist-roll limits on this approach.")
    return min(valid, key=lambda angle: abs(angle-previous))


def opening_axis(cell, occupied, layer=0):
    row, column = cell
    neighbors = {(r, c) for r, c, top in occupied if top >= layer}
    along_rows = any((row + d, column) in neighbors for d in (-1, 1))
    along_columns = any((row, column + d) in neighbors for d in (-1, 1))
    if along_rows and along_columns:
        raise ValueError(f"Cell {cell} has neighbors along both axes; move a blocking cube first.")
    if along_rows:
        return "columns"
    if along_columns:
        return "rows"
    return None  # Keep the taught orientation when both axes are clear.


def board_directions(poses, board, model):
    """Fit one board frame in robot base coordinates, independent of arm yaw.

    Cell positions have teaching noise. Use all available taught centers to
    estimate the column direction, then make the row direction perpendicular.
    Two independently estimated directions would allow skewed cube placement.
    """
    import numpy as np
    from trace_perimeter import joint_vector

    coordinates, points = [], []
    for key, pose in poses.items():
        try:
            row, column = map(int, key.split(","))
        except (ValueError, AttributeError):
            continue
        if not (0 <= row < board["rows"] and 0 <= column < board["columns"]):
            continue
        coordinates.append((row, column))
        points.append(model.forward_kinematics(joint_vector(pose["grasp"]))[:2, 3])
    if len(points) < 2:
        raise ValueError("Grid alignment needs at least two taught cells along a row or column.")
    coordinates, points = np.asarray(coordinates), np.asarray(points)
    design = np.column_stack((np.ones(len(points)), coordinates))
    if np.linalg.matrix_rank(design) == 3:
        fit = np.linalg.lstsq(design, points, rcond=None)[0]
        row_vector, column_vector = fit[1], fit[2]
    elif np.ptp(coordinates[:, 0]) == 0:
        column_vector = np.linalg.lstsq(design[:, (0, 2)], points, rcond=None)[0][1]
        row_vector = np.array([column_vector[1], -column_vector[0]])
    elif np.ptp(coordinates[:, 1]) == 0:
        row_vector = np.linalg.lstsq(design[:, (0, 1)], points, rcond=None)[0][1]
        column_vector = np.array([-row_vector[1], row_vector[0]])
    else:
        raise ValueError("Teach cells along both grid axes to determine the board frame.")
    if (not np.isfinite(points).all() or np.linalg.norm(column_vector) < .005 or
            np.linalg.norm(row_vector) < .005):
        raise ValueError("Taught grid spacing is too small or invalid for jaw alignment.")
    column_direction = column_vector / np.linalg.norm(column_vector)
    row_direction = np.array([column_direction[1], -column_direction[0]])
    if np.dot(row_direction, row_vector) < 0:
        row_direction = -row_direction
    return {"rows": row_direction, "columns": column_direction}


def orient_grasp(pose, cell, axis, poses, board, model, limits, *, center_offset_m=None,
                 preferred_joints=None):
    """Solve position plus jaw heading; compensate for the wrist/TCP offset."""
    if axis is None:
        return pose
    import copy
    import numpy as np
    from scipy.optimize import least_squares
    from trace_perimeter import JOINTS, joint_vector

    if axis not in ("rows", "columns"):
        raise ValueError("Jaw opening axis must be rows or columns.")
    direction = jaw_directions(poses, board, model)[axis]
    seed = joint_vector(pose["grasp"])
    reference = model.forward_kinematics(seed)
    center_offset = np.zeros(3) if center_offset_m is None else np.asarray(center_offset_m, dtype=float)
    if center_offset.shape != (3,) or not np.isfinite(center_offset).all():
        raise ValueError("Gripper center offset must be a finite tool-frame XYZ vector.")

    def center(transform):
        result = transform[:3, 3] + transform[:3, :3] @ center_offset
        # This calibration is from an XY placement observation. Preserve the
        # separately calibrated release height rather than inferring a Z bias.
        result[2] = transform[2, 3]
        return result

    reference_center = center(reference)
    lower, upper = limits

    def heading_error(transform):
        heading = transform[:2, 0]
        if np.linalg.norm(heading) < 0.2:
            return math.pi / 2
        heading = heading / np.linalg.norm(heading)
        # The two opposed directions of a jaw pair are equivalent.
        angle = math.atan2(direction[0] * heading[1] - direction[1] * heading[0],
                           float(np.dot(direction, heading)))
        return (angle + math.pi / 2) % math.pi - math.pi / 2

    def errors(q):
        transform = model.forward_kinematics(q)
        return np.r_[(center(transform) - reference_center) / 0.0005,
                     heading_error(transform) / math.radians(.25),
                     (transform[2, 2] - reference[2, 2]) / 0.03]

    candidates = []
    for turn in (0, -90, 90, -180, 180):
        guess = seed.copy()
        guess[-1] += turn
        guess = np.clip(guess, lower + 1e-6, upper - 1e-6)
        result = least_squares(errors, guess, bounds=(lower, upper), max_nfev=160,
                               diff_step=1e-4)
        transform = model.forward_kinematics(result.x)
        position_error = np.linalg.norm(center(transform) - reference_center)
        tilt_error = abs(math.acos(float(np.clip(transform[2, 2], -1, 1))) -
                         math.acos(float(np.clip(reference[2, 2], -1, 1))))
        if (np.isfinite(result.x).all() and position_error <= 0.003 and
                abs(heading_error(transform)) <= math.radians(PLANNED_HEADING_TOLERANCE_DEG)
                and tilt_error <= math.radians(8)):
            candidates.append(result.x)
    if not candidates:
        raise ValueError(f"Cannot align the jaws along {axis} at {cell} within joint/position limits. "
                         "Move the neighboring cube or teach an alternate grasp.")
    preference = seed if preferred_joints is None else np.asarray(preferred_joints, dtype=float)
    target = min(candidates, key=lambda q: np.linalg.norm(q - preference))
    if np.linalg.norm(center_offset) > 0:
        shift = (model.forward_kinematics(target)[:3, 3] - reference[:3, 3]) * 1000
        print(f"Placement-center compensation for {cell}: modeled tool-point shift "
              f"{shift[0]:+.1f}, {shift[1]:+.1f}, {shift[2]:+.1f} mm in base XYZ.", flush=True)
    selected = copy.deepcopy(pose)
    selected["grasp"].update({f"{name}.pos": float(value) for name, value in zip(JOINTS, target)})
    # Hover is recomputed from this grasp, including old hover+grasp records.
    if "lift_mm" not in selected:
        hover = model.forward_kinematics(joint_vector(selected["hover"]))
        selected["lift_mm"] = float((hover[2, 3] - reference[2, 3]) * 1000)
        selected["gripper_open"] = selected["hover"]["gripper.pos"]
    yaw = math.degrees(math.atan2(direction[1], direction[0]))
    print(f"Cell {cell}: jaws align with board {axis} (base-frame heading {yaw:+.1f}°); "
          f"wrist change {target[-1] - seed[-1]:+.1f}°.", flush=True)
    return selected
