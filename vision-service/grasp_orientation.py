import math
import copy
import hashlib
import json
from pathlib import Path


PLANNED_HEADING_TOLERANCE_DEG = 0.5

PLANNED_PATH_HEADING_TOLERANCE_DEG = 1.0
MEASURED_HEADING_TOLERANCE_DEG = 2.0


def select_axis_grasp(pose, axis):
    selected = copy.deepcopy(pose)
    taught = selected.get("axis_grasps", {}).get(axis)

    if taught is not None:
        selected["grasp"] = copy.deepcopy(taught["grasp"])
        selected["gripper_open"] = taught["gripper_open"]
        selected["_taught_opening_axis"] = axis

    return selected


def board_signature(board):
    geometry = {key: value for key, value in board.items() if not key.startswith("_")}
    return hashlib.sha256(json.dumps(geometry, sort_keys=True, allow_nan=False).encode()).hexdigest()


def calibrated_board(board, setup):
    path = Path(setup) / "gripper_orientation.json"
    result = copy.deepcopy(board)

    if not path.exists():
        return result

    reference = json.loads(path.read_text())

    if reference["board_signature"] != board_signature(board):
        raise ValueError(
            "Board changed; redo jaw alignment"
        )

    direction = reference["column_direction_base"]

    if (
        not isinstance(direction, list)
        or len(direction) != 2
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in direction)
        or abs(math.hypot(*direction) - 1) > 0.001
    ):
        raise ValueError("Invalid saved jaw direction")

    result["_jaw_reference_column"] = direction
    return result


def placement_center_offset(setup, cell=None):
    import numpy as np

    path = Path(setup) / "placement_calibration.json"

    if not path.exists():
        return np.zeros(3)

    calibration = json.loads(path.read_text())
    value = calibration.get("gripper_center_offset_mm", [0, 0, 0])
    overrides = calibration.get("gripper_center_offsets_mm", {})

    if not isinstance(overrides, dict):
        raise ValueError("Invalid saved grip offsets")

    if cell is not None:
        value = overrides.get(f"{cell[0]},{cell[1]}", value)

    if (
        not isinstance(value, list)
        or len(value) != 3
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value)
    ):
        raise ValueError("Invalid saved grip offset")

    return np.asarray(value, dtype=float) / 1000


def jaw_directions(poses, board, model):
    import numpy as np

    geometry = board_directions(poses, board, model)

    if "_jaw_reference_column" not in board:
        return geometry

    column = np.asarray(board["_jaw_reference_column"], dtype=float)
    column /= np.linalg.norm(column)
    row = np.array([column[1], -column[0]])

    if np.linalg.det(np.array([geometry["rows"], geometry["columns"]])) < 0:
        row = -row

    return {"rows": row, "columns": column}


def heading_error_degrees(heading, direction):
    if math.hypot(*heading) < 0.2:
        return 90.0

    angle = math.atan2(
        direction[0] * heading[1] - direction[1] * heading[0], direction[0] * heading[0] + direction[1] * heading[1]
    )
    return abs(math.degrees((angle + math.pi / 2) % math.pi - math.pi / 2))


def compensated_roll(zero_axis, quarter_axis, direction, previous, lower, upper):
    a = direction[0] * zero_axis[1] - direction[1] * zero_axis[0]
    b = direction[0] * quarter_axis[1] - direction[1] * quarter_axis[0]

    if math.hypot(a, b) < 1e-10:
        candidates = [previous]
    else:
        base = math.atan2(-a, b)
        first = math.ceil((lower - base) / math.pi)
        last = math.floor((upper - base) / math.pi)
        candidates = [base + k * math.pi for k in range(first, last + 1)]

    valid = []

    for angle in candidates:
        heading = [zero_axis[i] * math.cos(angle) + quarter_axis[i] * math.sin(angle) for i in (0, 1)]

        if lower <= angle <= upper and heading_error_degrees(heading, direction) <= 0.01:
            valid.append(angle)

    if not valid:
        raise ValueError("Cannot keep the jaws aligned on this path")

    return min(valid, key=lambda angle: abs(angle - previous))


def opening_axis(cell, occupied, layer=0):
    row, column = cell
    neighbors = {(r, c) for r, c, top in occupied if top >= layer}
    along_rows = any((row + d, column) in neighbors for d in (-1, 1))
    along_columns = any((row, column + d) in neighbors for d in (-1, 1))

    if along_rows and along_columns:
        raise ValueError(f'Cell {cell} is blocked; move a nearby cube')

    if along_rows:
        return "columns"

    if along_columns:
        return "rows"

    return None


def board_directions(poses, board, model):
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
        raise ValueError("Teach at least two cells along a row or column")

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
        raise ValueError("Teach cells along both board directions")

    if not np.isfinite(points).all() or np.linalg.norm(column_vector) < 0.005 or np.linalg.norm(row_vector) < 0.005:
        raise ValueError("Saved cell spacing is too small or invalid")

    column_direction = column_vector / np.linalg.norm(column_vector)
    row_direction = np.array([column_direction[1], -column_direction[0]])

    if np.dot(row_direction, row_vector) < 0:
        row_direction = -row_direction

    return {"rows": row_direction, "columns": column_direction}


def grasp_flex_adjustment(setup, cell, axis):
    path = Path(setup) / "placement_calibration.json"

    if not path.exists():
        return 0.0

    values = json.loads(path.read_text()).get("grasp_wrist_flex_offsets_deg", {})
    value = values.get(f"{cell[0]},{cell[1]}", {}).get(axis, 0.0)

    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or abs(value) > 10:
        raise ValueError("Wrist adjustment must be within 10 degrees")

    return float(value)


def grasp_shoulder_adjustment(setup, cell, axis):
    path = Path(setup) / "placement_calibration.json"

    if not path.exists():
        return 0.0

    value = (
        json.loads(path.read_text())
        .get("grasp_shoulder_lift_offsets_deg", {})
        .get(f"{cell[0]},{cell[1]}", {})
        .get(axis, 0.0)
    )

    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or abs(value) > 10:
        raise ValueError("Shoulder adjustment must be within 10 degrees")

    return float(value)


def grasp_downward_required(setup, cell, axis):
    path = Path(setup) / "placement_calibration.json"

    if not path.exists():
        return False

    axes = json.loads(path.read_text()).get("downward_grasp_axes", {}).get(f"{cell[0]},{cell[1]}", [])

    if not isinstance(axes, list) or any(a not in ("rows", "columns") for a in axes):
        raise ValueError("Use rows or columns for downward grips")

    return axis in axes


def grasp_position_adjustment(setup, cell, axis, poses, board, model):
    import numpy as np
    from trace_perimeter import joint_vector

    path = Path(setup) / "placement_calibration.json"

    if not path.exists():
        return np.zeros(3)

    calibration = json.loads(path.read_text())
    offsets = calibration.get("grasp_position_offsets_cells", {}).get(f"{cell[0]},{cell[1]}", {}).get(axis, {})

    if not isinstance(offsets, dict) or set(offsets) - {"row", "column"}:
        raise ValueError("Use row and column fields for grip offsets")

    delta = np.zeros(3)

    for dimension, name, count in ((0, "row", board["rows"]), (1, "column", board["columns"])):
        amount = offsets.get(name, 0.0)

        if (
            isinstance(amount, bool)
            or not isinstance(amount, (int, float))
            or not math.isfinite(amount)
            or abs(amount) > 1
        ):
            raise ValueError("Grip offsets must stay within one cell")

        if not amount:
            continue

        before = list(cell)
        after = list(cell)
        before[dimension] = min(before[dimension], count - 2)
        after[dimension] = before[dimension] + 1
        keys = [f"{p[0]},{p[1]}" for p in (before, after)]

        if any(k not in poses for k in keys):
            raise ValueError("Teach neighboring cells before adding offsets")

        points = [model.forward_kinematics(joint_vector(poses[k]["grasp"]))[:3, 3] for k in keys]
        vector = points[1] - points[0]

        if np.linalg.norm(vector[:2]) < 0.001:
            raise ValueError("Saved neighboring cells are too close")

        delta[:2] += float(amount) * vector[:2]

    millimeters = calibration.get("grasp_position_offsets_mm", {}).get(f"{cell[0]},{cell[1]}", {}).get(axis, {})

    if not isinstance(millimeters, dict) or set(millimeters) - {"forward_mm", "right_mm"}:
        raise ValueError("Use forward_mm and right_mm for grip offsets")

    for name, value in millimeters.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or abs(value) > 25
        ):
            raise ValueError("Grip offsets must stay within 25 mm")

    if any(millimeters.values()):
        directions = board_directions(poses, board, model)
        delta[:2] += (
            millimeters.get("forward_mm", 0) * directions["rows"]
            - millimeters.get("right_mm", 0) * directions["columns"]
        ) / 1000

    return delta


def orient_grasp(
    pose,
    cell,
    axis,
    poses,
    board,
    model,
    limits,
    *,
    center_offset_m=None,
    preferred_joints=None,
    wrist_flex_offset_deg=0.0,
    shoulder_lift_offset_deg=0.0,
    point_down=False,
    position_offset_m=None,
):
    if axis is None:
        return pose

    import copy
    import numpy as np
    from scipy.optimize import least_squares
    from trace_perimeter import JOINTS, joint_vector

    if axis not in ("rows", "columns"):
        raise ValueError("Choose rows or columns for jaw alignment")

    if pose.get("_taught_opening_axis") == axis:
        center_offset_m = None
        position_offset_m = None
        wrist_flex_offset_deg = shoulder_lift_offset_deg = 0.0
        point_down = False

    if point_down and (wrist_flex_offset_deg or shoulder_lift_offset_deg):
        raise ValueError("Downward grips cannot use wrist or shoulder adjustments")

    direction = jaw_directions(poses, board, model)[axis]
    seed = joint_vector(pose["grasp"])
    reference = model.forward_kinematics(seed)
    center_offset = np.zeros(3) if center_offset_m is None else np.asarray(center_offset_m, dtype=float)

    if center_offset.shape != (3,) or not np.isfinite(center_offset).all():
        raise ValueError("Grip offset needs three valid numbers")

    def center(transform):
        result = transform[:3, 3] + transform[:3, :3] @ center_offset

        result[2] = transform[2, 3]
        return result

    reference_center = center(reference)
    offset = np.zeros(3) if position_offset_m is None else np.asarray(position_offset_m, dtype=float)

    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError("Grip offset needs three valid numbers")

    reference_center += offset

    if np.linalg.norm(offset) > 0:
        print(
            f'Cell {cell}: offset {offset[0] * 1000:+.1f},{offset[1] * 1000:+.1f},{offset[2] * 1000:+.1f}mm',
            flush=True,
        )

    lower, upper = limits

    def heading_error(transform):
        heading = transform[:2, 0]

        if np.linalg.norm(heading) < 0.2:
            return math.pi / 2

        heading = heading / np.linalg.norm(heading)

        angle = math.atan2(direction[0] * heading[1] - direction[1] * heading[0], float(np.dot(direction, heading)))
        return (angle + math.pi / 2) % math.pi - math.pi / 2

    def errors(q):
        transform = model.forward_kinematics(q)

        if point_down:
            return np.r_[
                (center(transform) - reference_center) / 0.0005,
                heading_error(transform) / math.radians(0.25),
                (transform[:3, 2] - np.array([0.0, 0.0, -1.0])) / math.radians(0.5),
            ]

        return np.r_[
            (center(transform) - reference_center) / 0.0005,
            heading_error(transform) / math.radians(0.25),
            (transform[2, 2] - reference[2, 2]) / 0.03,
        ]

    candidates = []

    for turn in (0, -90, 90, -180, 180):
        guess = seed.copy()
        guess[-1] += turn
        guess = np.clip(guess, lower + 1e-6, upper - 1e-6)
        result = least_squares(errors, guess, bounds=(lower, upper), max_nfev=160, diff_step=1e-4)
        transform = model.forward_kinematics(result.x)
        position_error = np.linalg.norm(center(transform) - reference_center)
        tilt_error = (
            math.acos(float(np.clip(-transform[2, 2], -1, 1)))
            if point_down
            else abs(
                math.acos(float(np.clip(transform[2, 2], -1, 1))) - math.acos(float(np.clip(reference[2, 2], -1, 1)))
            )
        )

        if (
            np.isfinite(result.x).all()
            and position_error <= (0.001 if point_down else 0.003)
            and abs(heading_error(transform)) <= math.radians(PLANNED_HEADING_TOLERANCE_DEG)
            and tilt_error <= math.radians(1 if point_down else 8)
        ):
            candidates.append(result.x)

    if not candidates:
        raise ValueError(
            f'Cannot align jaws at cell {cell}'
        )

    preference = seed if preferred_joints is None else np.asarray(preferred_joints, dtype=float)
    target = min(
        candidates,
        key=lambda q: (
            np.linalg.norm(q - seed) + 0.05 * np.linalg.norm(q - preference)
            if preferred_joints is not None
            else np.linalg.norm(q - seed)
        ),
    )

    if point_down:
        tilt = math.degrees(math.acos(float(np.clip(-model.forward_kinematics(target)[2, 2], -1, 1))))
        print(
            f'Cell {cell}: jaws down, tilt {tilt:.2f} degrees',
            flush=True,
        )

    if wrist_flex_offset_deg:
        flex_index = JOINTS.index("wrist_flex")
        wanted = float(target[flex_index]) + float(wrist_flex_offset_deg)

        if not math.isfinite(wanted) or not lower[flex_index] <= wanted <= upper[flex_index]:
            raise ValueError(f'Cell {cell}: wrist adjustment exceeds motor limits')

        def flex_errors(q):
            transform = model.forward_kinematics(q)
            return np.r_[
                (center(transform) - reference_center) / 0.0005,
                heading_error(transform) / math.radians(0.25),
                (q[flex_index] - wanted) / 0.25,
            ]

        guess = target.copy()
        guess[flex_index] = wanted
        adjusted = least_squares(
            flex_errors,
            np.clip(guess, lower + 1e-6, upper - 1e-6),
            bounds=(lower, upper),
            max_nfev=200,
            diff_step=1e-4,
        )
        transform = model.forward_kinematics(adjusted.x)

        if (
            not np.isfinite(adjusted.x).all()
            or np.linalg.norm(center(transform) - reference_center) > 0.001
            or abs(heading_error(transform)) > math.radians(PLANNED_HEADING_TOLERANCE_DEG)
            or abs(adjusted.x[flex_index] - wanted) > 0.25
        ):
            raise ValueError(
                f'Cell {cell}: cannot adjust wrist while keeping alignment'
            )

        target = adjusted.x
        print(
            f'Cell {cell}: wrist adjusted {wrist_flex_offset_deg:+g} degrees',
            flush=True,
        )

    if shoulder_lift_offset_deg:
        before = model.forward_kinematics(target)[:3, 3].copy()
        target = target.copy()
        target[JOINTS.index("shoulder_lift")] += float(shoulder_lift_offset_deg)

        if not np.isfinite(target).all() or np.any(target < lower) or np.any(target > upper):
            raise ValueError(f'Cell {cell}: shoulder adjustment exceeds motor limits')

        roll_index = JOINTS.index("wrist_roll")
        zero, quarter = target.copy(), target.copy()
        zero[roll_index] = 0.0
        quarter[roll_index] = 90.0
        roll = compensated_roll(
            model.forward_kinematics(zero)[:2, 0],
            model.forward_kinematics(quarter)[:2, 0],
            direction,
            math.radians(target[roll_index]),
            math.radians(lower[roll_index]),
            math.radians(upper[roll_index]),
        )
        target[roll_index] = math.degrees(roll)

        if abs(heading_error(model.forward_kinematics(target))) > math.radians(PLANNED_HEADING_TOLERANCE_DEG):
            raise ValueError(f'Cell {cell}: shoulder adjustment loses jaw alignment')

        shift = (model.forward_kinematics(target)[:3, 3] - before) * 1000
        print(
            f'Cell {cell}: shoulder adjusted {shoulder_lift_offset_deg:+g} degrees',
            flush=True,
        )

    if np.linalg.norm(center_offset) > 0:
        shift = (model.forward_kinematics(target)[:3, 3] - reference[:3, 3]) * 1000
        print(
            f'Cell {cell}: grip center adjusted',
            flush=True,
        )

    selected = copy.deepcopy(pose)
    selected["grasp"].update({f"{name}.pos": float(value) for name, value in zip(JOINTS, target)})

    if "lift_mm" not in selected:
        hover = model.forward_kinematics(joint_vector(selected["hover"]))
        selected["lift_mm"] = float((hover[2, 3] - reference[2, 3]) * 1000)
        selected["gripper_open"] = selected["hover"]["gripper.pos"]

    yaw = math.degrees(math.atan2(direction[1], direction[0]))
    print(
        f'Cell {cell}: jaws aligned with {axis}',
        flush=True,
    )
    return selected
