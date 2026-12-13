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


# Separate tight planning accuracy from the larger encoder-based execution tolerance.
PLANNED_HEADING_TOLERANCE_DEG = 0.5

# Allow a small interpolation error in transit; keep the final target tighter.
PLANNED_PATH_HEADING_TOLERANCE_DEG = 1.0
MEASURED_HEADING_TOLERANCE_DEG = 2.0


def select_axis_grasp(pose, axis):
    """Use the independently taught board-axis grasp, retaining caller lift settings."""

    # Keep the original teaching unchanged while choosing the separately captured jaw direction.
    selected = copy.deepcopy(pose)
    taught = selected.get("axis_grasps", {}).get(axis)

    if taught is not None:
        selected["grasp"] = copy.deepcopy(taught["grasp"])
        selected["gripper_open"] = taught["gripper_open"]
        selected["_taught_opening_axis"] = axis

    return selected


def board_signature(board):
    # Ignore private derived fields when identifying the geometry used by physical calibration.
    geometry = {key: value for key, value in board.items() if not key.startswith("_")}
    return hashlib.sha256(json.dumps(geometry, sort_keys=True, allow_nan=False).encode()).hexdigest()


def calibrated_board(board, setup):
    """Attach a physically taught jaw reference without rotating position offsets."""

    # Reject orientation references from a different board selection instead of silently reusing them.
    path = Path(setup) / "gripper_orientation.json"
    result = copy.deepcopy(board)

    if not path.exists():
        return result

    reference = json.loads(path.read_text())

    if reference["board_signature"] != board_signature(board):
        raise ValueError(
            "Board setup changed since gripper orientation calibration. "
            "Run python vision-service/calibrate_board_orientation.py again."
        )

    direction = reference["column_direction_base"]

    if (
        not isinstance(direction, list)
        or len(direction) != 2
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in direction)
        or abs(math.hypot(*direction) - 1) > 0.001
    ):
        raise ValueError(f"Invalid measured jaw direction in {path}.")

    result["_jaw_reference_column"] = direction
    return result


def placement_center_offset(setup, cell=None):
    """Return a cell override or the default tool-frame centering estimate, in meters."""
    import numpy as np

    # Allow a cell-specific centering correction without changing the shared default.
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

    if (
        not isinstance(value, list)
        or len(value) != 3
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value)
    ):
        raise ValueError(f"Invalid gripper_center_offset_mm in {path}.")

    return np.asarray(value, dtype=float) / 1000


def jaw_directions(poses, board, model):
    """Use a physical alignment reference for wrist yaw, independent of grid XYZ."""
    import numpy as np

    # Separate physical jaw alignment from the geometric frame used for position corrections.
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

    # Treat opposed finger headings as the same alignment when comparing against a board axis.
    if math.hypot(*heading) < 0.2:
        return 90.0

    angle = math.atan2(
        direction[0] * heading[1] - direction[1] * heading[0], direction[0] * heading[0] + direction[1] * heading[1]
    )
    return abs(math.degrees((angle + math.pi / 2) % math.pi - math.pi / 2))


def compensated_roll(zero_axis, quarter_axis, direction, previous, lower, upper):
    """Find roll in radians giving a fixed world jaw heading for the other joints.

    The tool X axis is u*cos(roll) + v*sin(roll), with u and v obtained
    from FK at roll=0 and roll=90 degrees. This compensates for shoulder
    rotation AND changing wrist flex, rather than interpolating roll alone.
    """

    # Choose an equivalent roll near the previous angle to avoid unnecessary full wrist rotations.
    a = direction[0] * zero_axis[1] - direction[1] * zero_axis[0]
    b = direction[0] * quarter_axis[1] - direction[1] * quarter_axis[0]

    if math.hypot(a, b) < 1e-10:
        candidates = [previous]
    else:
        base = math.atan2(-a, b)
        first = math.ceil((lower - base) / math.pi)
        last = math.floor((upper - base) / math.pi)
        candidates = [base + k * math.pi for k in range(first, last + 1)]

    # Filter equivalent half-turn solutions against roll limits and the desired physical heading.
    valid = []

    for angle in candidates:
        heading = [zero_axis[i] * math.cos(angle) + quarter_axis[i] * math.sin(angle) for i in (0, 1)]

        if lower <= angle <= upper and heading_error_degrees(heading, direction) <= 0.01:
            valid.append(angle)

    if not valid:
        raise ValueError("Cannot maintain board-relative jaw heading within wrist-roll limits on this approach.")

    return min(valid, key=lambda angle: abs(angle - previous))


def opening_axis(cell, occupied, layer=0):
    # Choose the clear finger-opening direction using neighbors at or above the working layer.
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

    # Estimate one orthogonal board frame from multiple taught centers to reduce teaching noise.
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

    # Fit row and column contributions jointly when the taught cells span both axes.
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

    if not np.isfinite(points).all() or np.linalg.norm(column_vector) < 0.005 or np.linalg.norm(row_vector) < 0.005:
        raise ValueError("Taught grid spacing is too small or invalid for jaw alignment.")

    # Make the row axis perpendicular while retaining the handedness of the physical teaching.
    column_direction = column_vector / np.linalg.norm(column_vector)
    row_direction = np.array([column_direction[1], -column_direction[0]])

    if np.dot(row_direction, row_vector) < 0:
        row_direction = -row_direction

    return {"rows": row_direction, "columns": column_direction}


def grasp_flex_adjustment(setup, cell, axis):
    """Optional wrist-flex trim for a particular cell and board jaw direction."""

    # Use zero trim unless a bounded correction was saved for this cell and jaw axis.
    path = Path(setup) / "placement_calibration.json"

    if not path.exists():
        return 0.0

    values = json.loads(path.read_text()).get("grasp_wrist_flex_offsets_deg", {})
    value = values.get(f"{cell[0]},{cell[1]}", {}).get(axis, 0.0)

    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or abs(value) > 10:
        raise ValueError("Grasp wrist-flex trim must be a finite number within +/-10 degrees.")

    return float(value)


def grasp_shoulder_adjustment(setup, cell, axis):
    """Direct shoulder-lift trim, applied after solving the wrist/grasp pose."""

    # Keep direct shoulder corrections opt-in and bounded to the recorded calibration.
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
        raise ValueError("Grasp shoulder-lift trim must be a finite number within +/-10 degrees.")

    return float(value)


def grasp_downward_required(setup, cell, axis):
    # Enable the stricter downward orientation only for explicitly calibrated cell/axis pairs.
    path = Path(setup) / "placement_calibration.json"

    if not path.exists():
        return False

    axes = json.loads(path.read_text()).get("downward_grasp_axes", {}).get(f"{cell[0]},{cell[1]}", [])

    if not isinstance(axes, list) or any(a not in ("rows", "columns") for a in axes):
        raise ValueError("downward_grasp_axes must list rows and/or columns for each cell.")

    return axis in axes


def grasp_position_adjustment(setup, cell, axis, poses, board, model):
    """Local rotated-grasp correction, scaled using adjacent taught grid centers."""
    import numpy as np
    from trace_perimeter import joint_vector

    # Translate cell fractions using local taught spacing rather than ideal board dimensions.
    path = Path(setup) / "placement_calibration.json"

    if not path.exists():
        return np.zeros(3)

    calibration = json.loads(path.read_text())
    offsets = calibration.get("grasp_position_offsets_cells", {}).get(f"{cell[0]},{cell[1]}", {}).get(axis, {})

    if not isinstance(offsets, dict) or set(offsets) - {"row", "column"}:
        raise ValueError("Grasp position trim must use row/column cell offsets.")

    delta = np.zeros(3)

    for dimension, name, count in ((0, "row", board["rows"]), (1, "column", board["columns"])):
        amount = offsets.get(name, 0.0)

        if (
            isinstance(amount, bool)
            or not isinstance(amount, (int, float))
            or not math.isfinite(amount)
            or abs(amount) > 1
        ):
            raise ValueError("Grasp position trims must be finite and within +/-1 cell.")

        if not amount:
            continue

        before = list(cell)
        after = list(cell)
        before[dimension] = min(before[dimension], count - 2)
        after[dimension] = before[dimension] + 1
        keys = [f"{p[0]},{p[1]}" for p in (before, after)]

        if any(k not in poses for k in keys):
            raise ValueError("Position trim requires adjacent taught cells.")

        points = [model.forward_kinematics(joint_vector(poses[k]["grasp"]))[:3, 3] for k in keys]
        vector = points[1] - points[0]

        if np.linalg.norm(vector[:2]) < 0.001:
            raise ValueError("Taught adjacent cell centers are too close.")

        delta[:2] += float(amount) * vector[:2]

    # Apply explicit millimeter trims in the same board frame as the cell-fraction correction.
    millimeters = calibration.get("grasp_position_offsets_mm", {}).get(f"{cell[0]},{cell[1]}", {}).get(axis, {})

    if not isinstance(millimeters, dict) or set(millimeters) - {"forward_mm", "right_mm"}:
        raise ValueError("Millimeter grasp trim must use forward_mm/right_mm.")

    for name, value in millimeters.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or abs(value) > 25
        ):
            raise ValueError("Millimeter grasp trims must be finite and within +/-25 mm.")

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
    """Solve position plus jaw heading; compensate for the wrist/TCP offset."""

    # Leave unrequested orientations untouched; otherwise solve around the calibrated grasp center.
    if axis is None:
        return pose

    import copy
    import numpy as np
    from scipy.optimize import least_squares
    from trace_perimeter import JOINTS, joint_vector

    if axis not in ("rows", "columns"):
        raise ValueError("Jaw opening axis must be rows or columns.")

    # A new physical teaching replaces the experimental adjustments for this axis.
    if pose.get("_taught_opening_axis") == axis:
        center_offset_m = None
        position_offset_m = None
        wrist_flex_offset_deg = shoulder_lift_offset_deg = 0.0
        point_down = False

    if point_down and (wrist_flex_offset_deg or shoulder_lift_offset_deg):
        raise ValueError("Downward grasp orientation cannot be combined with manual wrist/shoulder trims.")

    direction = jaw_directions(poses, board, model)[axis]
    seed = joint_vector(pose["grasp"])
    reference = model.forward_kinematics(seed)
    center_offset = np.zeros(3) if center_offset_m is None else np.asarray(center_offset_m, dtype=float)

    if center_offset.shape != (3,) or not np.isfinite(center_offset).all():
        raise ValueError("Gripper center offset must be a finite tool-frame XYZ vector.")

    def center(transform):
        # Track the estimated finger center when wrist rotation moves the modeled tool-frame origin.
        result = transform[:3, 3] + transform[:3, :3] @ center_offset

        # This calibration is from an XY placement observation. Preserve the
        # separately calibrated release height rather than inferring a Z bias.
        result[2] = transform[2, 3]
        return result

    reference_center = center(reference)
    offset = np.zeros(3) if position_offset_m is None else np.asarray(position_offset_m, dtype=float)

    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError("Grasp position offset must be a finite XYZ vector.")

    reference_center += offset

    if np.linalg.norm(offset) > 0:
        print(
            f"Cell {cell}, {axis}: local grasp correction XYZ "
            f"{offset[0]*1000:+.1f}, {offset[1]*1000:+.1f}, {offset[2]*1000:+.1f} mm.",
            flush=True,
        )

    lower, upper = limits

    def heading_error(transform):
        # Wrap the heading error by half a turn because either opposed jaw direction is equivalent.
        heading = transform[:2, 0]

        if np.linalg.norm(heading) < 0.2:
            return math.pi / 2

        heading = heading / np.linalg.norm(heading)

        # The two opposed directions of a jaw pair are equivalent.
        angle = math.atan2(direction[0] * heading[1] - direction[1] * heading[0], float(np.dot(direction, heading)))
        return (angle + math.pi / 2) % math.pi - math.pi / 2

    def errors(q):
        # Balance grasp-center accuracy with the jaw heading and the selected tilt constraint.
        transform = model.forward_kinematics(q)

        if point_down:
            # Tool Z must point along base -Z, perpendicular to the board.
            # Unlike preserving Tzz, the axis vector also constrains pitch and
            # tilt direction, and remains well conditioned near vertical.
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

    # Try several roll seeds because a local solver may otherwise settle on an unusable orientation.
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
            f"Cannot align the jaws along {axis} at {cell} within joint/position limits. "
            "Move the neighboring cube or teach an alternate grasp."
        )

    # Prefer continuity with the taught or staging configuration among feasible solutions.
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
            f"Cell {cell}, {axis}: downward grasp enforced; modeled tilt {tilt:.2f} degrees, calibrated grasp center preserved.",
            flush=True,
        )

    if wrist_flex_offset_deg:
        # Change the requested flex angle without directly shifting the claw's
        # center. Re-solve the remaining joints and board-relative jaw heading.
        flex_index = JOINTS.index("wrist_flex")
        wanted = float(target[flex_index]) + float(wrist_flex_offset_deg)

        if not math.isfinite(wanted) or not lower[flex_index] <= wanted <= upper[flex_index]:
            raise ValueError(f"Cell {cell}: requested wrist-flex trim exceeds joint limits.")

        def flex_errors(q):
            # Re-solve the other joints so a wrist-flex trim does not displace the calibrated grasp center.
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
                f"Cell {cell}: cannot apply wrist-flex trim while preserving grasp center and jaw heading."
            )

        target = adjusted.x
        print(
            f"Cell {cell}, {axis}: wrist-flex trim {wrist_flex_offset_deg:+g} degrees; grasp center preserved.",
            flush=True,
        )

    if shoulder_lift_offset_deg:
        before = model.forward_kinematics(target)[:3, 3].copy()
        target = target.copy()
        target[JOINTS.index("shoulder_lift")] += float(shoulder_lift_offset_deg)

        if not np.isfinite(target).all() or np.any(target < lower) or np.any(target > upper):
            raise ValueError(f"Cell {cell}: shoulder-lift trim exceeds joint limits.")

        # Preserve the working wrist-flex joint and deliberately move the claw
        # forward with the shoulder. Re-centering XYZ here would undo the trim.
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
            raise ValueError(f"Cell {cell}: shoulder trim cannot maintain board jaw alignment.")

        shift = (model.forward_kinematics(target)[:3, 3] - before) * 1000
        print(
            f"Cell {cell}, {axis}: shoulder-lift trim {shoulder_lift_offset_deg:+g} degrees; "
            f"modeled XYZ shift {shift[0]:+.1f}, {shift[1]:+.1f}, {shift[2]:+.1f} mm.",
            flush=True,
        )

    if np.linalg.norm(center_offset) > 0:
        shift = (model.forward_kinematics(target)[:3, 3] - reference[:3, 3]) * 1000
        print(
            f"Placement-center compensation for {cell}: modeled tool-point shift "
            f"{shift[0]:+.1f}, {shift[1]:+.1f}, {shift[2]:+.1f} mm in base XYZ.",
            flush=True,
        )

    # Keep the teaching immutable and let downstream pickup planning recompute its hover.
    selected = copy.deepcopy(pose)
    selected["grasp"].update({f"{name}.pos": float(value) for name, value in zip(JOINTS, target)})

    # Hover is recomputed from this grasp, including old hover+grasp records.
    if "lift_mm" not in selected:
        hover = model.forward_kinematics(joint_vector(selected["hover"]))
        selected["lift_mm"] = float((hover[2, 3] - reference[2, 3]) * 1000)
        selected["gripper_open"] = selected["hover"]["gripper.pos"]

    yaw = math.degrees(math.atan2(direction[1], direction[0]))
    print(
        f"Cell {cell}: jaws align with board {axis} (base-frame heading {yaw:+.1f}°); "
        f"wrist change {target[-1] - seed[-1]:+.1f}°.",
        flush=True,
    )
    return selected
