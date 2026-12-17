#!/usr/bin/env python3
import argparse
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
from gripper_settings import cube_opening, cube_grasp
from grasp_orientation import (
    orient_grasp,
    heading_error_degrees,
    PLANNED_HEADING_TOLERANCE_DEG,
    PLANNED_PATH_HEADING_TOLERANCE_DEG,
    calibrated_board,
    jaw_directions,
    compensated_roll,
    placement_center_offset,
    grasp_flex_adjustment,
    grasp_shoulder_adjustment,
    grasp_downward_required,
    grasp_position_adjustment,
    select_axis_grasp,
)
from cell_corrections import corrected_pose, load_corrections


ROOT = Path(__file__).resolve().parent
SETUP = ROOT / "setup-data/3x6"
URDF = ROOT / "models/so101/so101_wrist_flex_103.urdf"


def refine_transit_knots(knots, max_step_rad=math.radians(0.25)):
    if not math.isfinite(max_step_rad) or max_step_rad <= 0:
        raise ValueError("Use a positive path step size")

    result = [list(knots[0])]

    for start, end in zip(knots, knots[1:]):
        count = max(1, math.ceil(max(abs(a - b) for a, b in zip(start, end)) / max_step_rad))
        result.extend([[a + (b - a) * i / count for a, b in zip(start, end)] for i in range(1, count + 1)])

    return result


def placement_adjustments(args):
    fields = ("drop_row_offset", "drop_column_offset", "drop_raise_mm")
    values = dict.fromkeys(fields, 0.0)
    values["column_shift_mm"] = 0.0
    values["stack_forward_mm"] = 0.0
    path = args.workspace.parent / "placement_calibration.json"

    if path.exists():
        calibration = json.loads(path.read_text())

        if args.drop_layer > 0:
            values["stack_forward_mm"] = float(calibration.get("stack_forward_mm", 0))

        values["column_shift_mm"] = float(
            calibration.get("row_corrections", {}).get(str(args.drop[0]), {}).get("column_shift_mm", 0)
        )

        anchors = calibration.get("layers", {}).get(str(args.drop_layer), [])
        anchors = sorted(anchors, key=lambda anchor: anchor["row"])
        row = args.drop[0]

        if anchors:
            low = max((a for a in anchors if a["row"] <= row), key=lambda a: a["row"], default=anchors[0])
            high = min((a for a in anchors if a["row"] >= row), key=lambda a: a["row"], default=anchors[-1])
            weight = (row - low["row"]) / (high["row"] - low["row"]) if high["row"] != low["row"] else 0

            for field in fields:
                values[field] = float(low[field]) + weight * (float(high[field]) - float(low[field]))

        row_correction = calibration.get("row_corrections", {}).get(str(args.drop[0]), {})

        for field in ("drop_row_offset", "drop_column_offset"):
            if field in row_correction:
                values[field] = float(row_correction[field])

    for field in fields:
        override = getattr(args, field)

        if override is not None:
            values[field] = override

    if args.drop_row_raise_mm is not None:
        values["drop_raise_mm"] += args.drop[0] * args.drop_row_raise_mm

    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError("Saved placement offsets contain invalid numbers")

    return values


def adjusted_placement_pose(args, poses, model, limits):
    import numpy as np
    from trace_perimeter import JOINTS, joint_vector, plan_line
    from pick_block import plan_pick

    destination = f"{args.drop[0]},{args.drop[1]}"
    board = json.loads(args.workspace.read_text())["board"]
    placed = corrected_pose(
        tuple(args.drop),
        select_axis_grasp(poses[destination], args.drop_opening_axis or "columns"),
        poses,
        board,
        model,
        limits,
        load_corrections(args.workspace.parent),
    )

    if args.lift_mm is not None:
        placed["lift_mm"] = args.lift_mm

    adjustments = placement_adjustments(args)
    row_offset = adjustments["drop_row_offset"]
    column_offset = adjustments["drop_column_offset"]

    height_mm = args.drop_layer * 25.4 + adjustments["drop_raise_mm"]
    column_shift_mm = adjustments["column_shift_mm"]
    stack_forward_mm = adjustments["stack_forward_mm"]

    if height_mm or row_offset or column_offset or column_shift_mm or stack_forward_mm:
        clearance = float(placed.get("lift_mm", 40)) - height_mm

        if clearance < 5:
            raise ValueError("Increase --lift-mm to clear the stack by 5 mm")

        placed["lift_mm"] = clearance
        base_joints = joint_vector(placed["grasp"])
        base_pose = model.forward_kinematics(base_joints)

        correction = np.zeros(3)
        board = json.loads(args.workspace.read_text())["board"]

        for axis, offset, count in ((0, row_offset, board["rows"]), (1, column_offset, board["columns"])):
            shift_mm = column_shift_mm if axis == 1 else stack_forward_mm

            if not offset and not shift_mm:
                continue

            before = list(args.drop)
            after = list(args.drop)
            before[axis] = max(0, min(before[axis], count - 2))
            after[axis] = before[axis] + 1
            neighbor_keys = [f"{cell[0]},{cell[1]}" for cell in (before, after)]

            if any(cell not in poses for cell in neighbor_keys):
                raise ValueError("Teach neighboring cells before adding offsets")

            points = [model.forward_kinematics(joint_vector(poses[cell]["grasp"]))[:3, 3] for cell in neighbor_keys]
            direction = (points[1] - points[0])[:2]
            length = np.linalg.norm(direction)

            if length < 0.001:
                raise ValueError("Saved neighboring cells are too close")

            correction[:2] += offset * direction + shift_mm / 1000 * direction / length

        correction[2] = height_mm / 1000
        stack_top = base_pose[:3, 3] + correction
        route = plan_line(
            0,
            "stack placement",
            base_pose[:3, 3],
            stack_top,
            base_joints,
            model,
            limits,
            fixed_rotation=base_pose[:3, :3],
        )
        stacked_joints = route[-1][2]
        stacked_pose = model.forward_kinematics(stacked_joints)
        angle = np.arccos(np.clip((np.trace(base_pose[:3, :3].T @ stacked_pose[:3, :3]) - 1) / 2, -1, 1))

        if angle > np.deg2rad(3):
            raise ValueError("Stack placement tilts the wrist over 3 degrees")

        placed["grasp"] = dict(placed["grasp"])
        placed["grasp"].update({f"{name}.pos": float(value) for name, value in zip(JOINTS, stacked_joints)})
        print(
            f'Destination ({destination}): layer {args.drop_layer}, height {height_mm:g}mm'
        )

    placed = orient_grasp(
        placed,
        tuple(args.drop),
        args.drop_opening_axis or "columns",
        poses,
        calibrated_board(board, args.workspace.parent),
        model,
        limits,
        center_offset_m=placement_center_offset(args.workspace.parent, tuple(args.drop)),
        wrist_flex_offset_deg=grasp_flex_adjustment(
            args.workspace.parent, tuple(args.drop), args.drop_opening_axis or "columns"
        ),
        shoulder_lift_offset_deg=grasp_shoulder_adjustment(
            args.workspace.parent, tuple(args.drop), args.drop_opening_axis or "columns"
        ),
        point_down=grasp_downward_required(
            args.workspace.parent, tuple(args.drop), args.drop_opening_axis or "columns"
        ),
        position_offset_m=grasp_position_adjustment(
            args.workspace.parent, tuple(args.drop), args.drop_opening_axis or "columns", poses, board, model
        ),
    )
    above, _, _, down, _ = plan_pick(placed, model, limits)
    return placed, above


def prepare(args, key, output):
    import numpy as np
    from lerobot.model.kinematics import RobotKinematics
    from pick_block import plan_free_wrist_lift, plan_pick
    from trace_perimeter import JOINTS, joint_limits, joint_vector, plan_line, read_pose
    from cartesian_approach import level_route, turn_route

    poses = json.loads(args.pickup_poses.read_text())

    if key not in poses:
        raise ValueError(f'Teach a grip for cell ({key}) first')

    limits = joint_limits(URDF)
    model = RobotKinematics(str(URDF), target_frame_name="gripper_frame_link", joint_names=list(JOINTS))
    board = calibrated_board(json.loads(args.workspace.read_text())["board"], args.workspace.parent)
    directions = jaw_directions(poses, board, model)
    print(
        "Jaw direction: "
        + (
            "saved alignment"
            if "_jaw_reference_column" in board
            else "estimated from saved cells"
        ),
        flush=True,
    )
    selected = poses[key].copy()

    if not (args.pick_layer or args.pick_from_placement):
        selected = corrected_pose(
            (args.row, args.column),
            selected,
            poses,
            json.loads(args.workspace.read_text())["board"],
            model,
            limits,
            load_corrections(args.workspace.parent),
        )

    pickup_axis = args.pick_opening_axis or min(
        directions,
        key=lambda axis: heading_error_degrees(
            model.forward_kinematics(joint_vector(selected["grasp"]))[:2, 0], directions[axis]
        ),
    )

    if not (args.pick_layer or args.pick_from_placement):
        selected = select_axis_grasp(selected, pickup_axis)

    if args.pick_layer or args.pick_from_placement:
        import copy

        pickup_args = copy.copy(args)
        pickup_args.drop = [args.row, args.column]
        pickup_args.drop_layer = args.pick_layer
        pickup_args.drop_opening_axis = pickup_axis
        selected, _ = adjusted_placement_pose(pickup_args, poses, model, limits)

    if args.lift_mm is not None and not (args.pick_layer or args.pick_from_placement):
        selected["lift_mm"] = args.lift_mm

    if not (args.pick_layer or args.pick_from_placement):
        selected = orient_grasp(
            selected,
            (args.row, args.column),
            pickup_axis,
            poses,
            board,
            model,
            limits,
            wrist_flex_offset_deg=grasp_flex_adjustment(args.workspace.parent, (args.row, args.column), pickup_axis),
            shoulder_lift_offset_deg=grasp_shoulder_adjustment(
                args.workspace.parent, (args.row, args.column), pickup_axis
            ),
            point_down=grasp_downward_required(args.workspace.parent, (args.row, args.column), pickup_axis),
            position_offset_m=grasp_position_adjustment(
                args.workspace.parent, (args.row, args.column), pickup_axis, poses, board, model
            ),
        )

    standoff, _, _, descent, lift = plan_pick(selected, model, limits)
    _, grasp_point, grasp = descent[-1]
    oriented = True
    retreat = lift if oriented else plan_free_wrist_lift(grasp, lift[-1][1][2] - grasp_point[2], model, limits)

    if args.current_start:
        start = joint_vector(read_pose(args.port, args.robot_id))
        print("Using the current arm position")
    else:
        start = joint_vector(json.loads(args.corner_poses.read_text())["origin"])

    output.with_name(output.stem + "-start.json").write_text(
        json.dumps({"origin": {f"{n}.pos": float(q) for n, q in zip(JOINTS, start)}}, indent=2) + "\n"
    )

    joint_targets = {
        "origin": start,
        "standoff": standoff,
        "grasp": grasp,
        "lift": retreat[-1][2],
    }

    def before_translation(joints, cell, axis, preferred):
        turn_pose = {
            "grasp": {f"{n}.pos": float(q) for n, q in zip(JOINTS, joints)},
            "lift_mm": 40,
            "gripper_open": 30,
        }
        turn_pose["grasp"]["gripper.pos"] = 0
        return joint_vector(
            orient_grasp(turn_pose, cell, axis, poses, board, model, limits, preferred_joints=preferred)["grasp"]
        )

    def pickup_path(anchor):
        current_pose = model.forward_kinematics(anchor)
        clearance_point = current_pose[:3, 3].copy()
        clearance_point[2] = model.forward_kinematics(standoff)[2, 3]
        cleared = anchor

        if abs(clearance_point[2] - current_pose[2, 3]) > 0.001:
            cleared = plan_line(
                0,
                "pre-turn clearance",
                current_pose[:3, 3],
                clearance_point,
                anchor,
                model,
                limits,
                fixed_rotation=current_pose[:3, :3],
            )[-1][2]

        turned = before_translation(cleared, (args.row, args.column), pickup_axis, standoff)
        turn = turn_route(cleared, turned, model, limits)
        route = level_route(turned, standoff, directions[pickup_axis], model, limits)
        return cleared, turned, route, turn

    automatic_start = False

    try:
        cleared, turned, route, turn = pickup_path(start)
    except ValueError as direct_error:
        print("Direct approach unavailable; trying another start", flush=True)
        print("Finding a clear starting position", flush=True)
        candidates = []

        if args.corner_poses.exists():
            candidates.append(("saved origin", joint_vector(json.loads(args.corner_poses.read_text())["origin"])))

        candidates.extend(
            (f"taught cell {cell}", joint_vector(pose["grasp"])) for cell, pose in poses.items() if cell != key
        )

        for label, anchor in candidates:
            if (
                np.any(anchor < limits[0])
                or np.any(anchor > limits[1])
                or np.linalg.norm(model.forward_kinematics(anchor)[:2, 3] - grasp_point[:2]) < 0.02
            ):
                continue

            try:
                cleared, turned, route, turn = pickup_path(anchor)
            except ValueError:
                continue

            joint_targets["auto_start"] = cleared
            automatic_start = True
            print("Using another clear starting position", flush=True)
            break
        else:
            raise ValueError(
                "No reachable starting position found"
            ) from direct_error

    joint_targets["clearance"] = cleared
    joint_targets["orient_pickup"] = turned

    transits = {"Standoff": route, "OrientPickup": turn}
    alignment = {label: directions[pickup_axis].tolist() for label in ("OrientPickup", "Standoff", "Descent", "Lift")}
    destination = None

    if args.drop is not None:
        destination = f"{args.drop[0]},{args.drop[1]}"

        if destination not in poses:
            raise ValueError(f'Teach a grip for destination ({destination}) first')

        placed, above = adjusted_placement_pose(args, poses, model, limits)

        above_pose = model.forward_kinematics(above)
        lift_z = model.forward_kinematics(joint_targets["lift"])[2, 3]

        if lift_z - above_pose[2, 3] > 0.001:
            high_point = above_pose[:3, 3].copy()
            high_point[2] = lift_z
            above = plan_line(
                0,
                "destination travel clearance",
                above_pose[:3, 3],
                high_point,
                above,
                model,
                limits,
                fixed_rotation=above_pose[:3, :3],
            )[-1][2]

        joint_targets.update(drop_standoff=above, place=joint_vector(placed["grasp"]))
        drop_axis = args.drop_opening_axis or "columns"
        lifted = joint_targets["lift"]
        lifted_pose = model.forward_kinematics(lifted)
        at_travel_height = lifted_pose[:3, 3].copy()
        at_travel_height[2] = model.forward_kinematics(above)[2, 3]

        if abs(at_travel_height[2] - lifted_pose[2, 3]) > 0.001:
            lifted = plan_line(
                0,
                "placement travel height",
                lifted_pose[:3, 3],
                at_travel_height,
                lifted,
                model,
                limits,
                fixed_rotation=lifted_pose[:3, :3],
            )[-1][2]

        joint_targets["place_clearance"] = lifted
        alignment["ClearancePlace"] = directions[pickup_axis].tolist()
        joint_targets["orient_place"] = before_translation(lifted, tuple(args.drop), drop_axis, above)
        transits["OrientPlace"] = turn_route(lifted, joint_targets["orient_place"], model, limits)
        transits["Transfer"] = level_route(joint_targets["orient_place"], above, directions[drop_axis], model, limits)
        alignment.update(
            {label: directions[drop_axis].tolist() for label in ("OrientPlace", "Transfer", "Place", "Retreat")}
        )

    for name, joints in joint_targets.items():
        if np.any(joints < limits[0]) or np.any(joints > limits[1]):
            raise ValueError(f'{name} exceeds motor limits')

    output.write_text(
        json.dumps(
            {
                "cell": key,
                "taught_gripper": {
                    "open": float(selected["gripper_open"]),
                    "grasp": float(selected["grasp"]["gripper.pos"]),
                },
                "destination": destination,
                "drop_layer": args.drop_layer,
                "neighbor_aware": oriented,
                "pre_rotate": True,
                "automatic_start": automatic_start,
                "jaw_alignment": alignment,
                "level_approach": True,
                "transit_waypoints_rad": {name: np.deg2rad(route).tolist() for name, route in transits.items()},
                "joint_names": JOINTS,
                "targets_rad": {name: np.deg2rad(q).tolist() for name, q in joint_targets.items()},
                "targets_xyz_m": {
                    name: model.forward_kinematics(q)[:3, 3].tolist() for name, q in joint_targets.items()
                },
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print(f'Prepared move for cell ({key})')


def plan(args, key, source):
    import rclpy
    from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes, RobotState
    from moveit_msgs.srv import GetCartesianPath, GetMotionPlan, GetPositionFK
    from moveit_msgs.msg import DisplayTrajectory
    from rclpy.qos import QoSProfile, DurabilityPolicy

    targets = json.loads(source.read_text())

    if targets["cell"] != key:
        raise ValueError("Target file has the wrong cell")

    jaw = None

    if args.export_grasp:
        pose = json.loads(args.pickup_poses.read_text())[key]
        taught_jaw = targets.get("taught_gripper")
        opened = float(
            taught_jaw["open"]
            if taught_jaw
            else (pose["gripper_open"] if "gripper_open" in pose else pose["hover"]["gripper.pos"])
        )
        closed = cube_grasp(taught_jaw["grasp"] if taught_jaw else pose["grasp"]["gripper.pos"])
        opened = cube_opening(opened, closed)

        if not 0 <= closed < opened <= 100:
            raise ValueError("Jaw opening must be wider than the grip")

        jaw = {"open": opened, "close": cube_grasp(closed)}

    names = targets["joint_names"]
    q = targets["targets_rad"]
    root = ET.parse(URDF).getroot()
    expected = {
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
    }

    if len(names) != len(expected) or set(names) != expected:
        raise ValueError("Target file needs all five arm motors")

    bounds = {j.attrib["name"]: j.find("limit").attrib for j in root.findall("joint") if j.attrib["name"] in expected}

    for label in q:
        values = q[label]

        if len(values) != len(names) or any(
            not math.isfinite(v) or not float(bounds[n]["lower"]) <= v <= float(bounds[n]["upper"])
            for n, v in zip(names, values)
        ):
            raise ValueError(f'Invalid motor target for {label}')

    def state(positions, jaw_deg):
        msg = RobotState()
        msg.joint_state.name = names + ["gripper"]
        msg.joint_state.position = list(positions) + [math.radians(jaw_deg)]
        msg.is_diff = True
        return msg

    def endpoint(trajectory, label):
        path = trajectory.joint_trajectory

        if not path.points or len(path.joint_names) != len(names) or set(path.joint_names) != expected:
            raise RuntimeError(f'{label}: empty or invalid arm path')

        if len(path.points[-1].positions) != len(names) or not all(
            math.isfinite(value) for value in path.points[-1].positions
        ):
            raise RuntimeError(f'{label}: invalid end position')

        joints = dict(zip(path.joint_names, path.points[-1].positions))
        print(f'{label}: planned {len(path.points)} points', flush=True)
        return [joints[name] for name in names]

    rclpy.init()
    node = None

    try:
        node = rclpy.create_node("so101_board_pick_preview")

        def client(service_type, name):
            connection = node.create_client(service_type, name)

            if not connection.wait_for_service(timeout_sec=5.0):
                raise RuntimeError(f'{name} unavailable; start MoveIt')

            return connection

        def call(connection, request):
            future = connection.call_async(request)
            rclpy.spin_until_future_complete(node, future, timeout_sec=20.0)

            if not future.done():
                connection.remove_pending_request(future)
                raise RuntimeError(f'{connection.srv_name} timed out')

            return future.result()

        def check(code, label):
            if code.val != MoveItErrorCodes.SUCCESS:
                raise RuntimeError(f'MoveIt {label} failed: code {code.val}')

        from moveit_msgs.msg import CollisionObject, AttachedCollisionObject, PlanningSceneComponents
        from moveit_msgs.srv import GetPlanningScene, ApplyPlanningScene

        scene_reader = client(GetPlanningScene, "/get_planning_scene")
        scene_request = GetPlanningScene.Request()
        scene_request.components.components = (
            PlanningSceneComponents.WORLD_OBJECT_NAMES | PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS
        )
        scene = call(scene_reader, scene_request).scene

        removals = [obj.id for obj in scene.world.collision_objects if obj.id.startswith("board_cube_")]
        attached_removals = [
            obj for obj in scene.robot_state.attached_collision_objects if obj.object.id.startswith("board_cube_")
        ]

        if removals or attached_removals:
            update = ApplyPlanningScene.Request()
            update.scene.is_diff = True
            update.scene.robot_state.is_diff = True

            for object_id in removals:
                obj = CollisionObject()
                obj.id = object_id
                obj.operation = CollisionObject.REMOVE
                update.scene.world.collision_objects.append(obj)

            for old in attached_removals:
                obj = AttachedCollisionObject()
                obj.link_name = old.link_name
                obj.object.id = old.object.id
                obj.object.operation = CollisionObject.REMOVE
                update.scene.robot_state.attached_collision_objects.append(obj)

            if not call(client(ApplyPlanningScene, "/apply_planning_scene"), update).success:
                raise RuntimeError("Cannot clear old virtual cubes")

            print("Cleared old virtual cubes", flush=True)

        motion = client(GetMotionPlan, "/plan_kinematic_path")
        fk = client(GetPositionFK, "/compute_fk")
        cartesian = client(GetCartesianPath, "/compute_cartesian_path")

        def tool_pose(positions, jaw_deg):
            request = GetPositionFK.Request()
            request.header.frame_id = "base_link"
            request.fk_link_names = ["gripper_frame_link"]
            request.robot_state = state(positions, jaw_deg)
            reply = call(fk, request)
            check(reply.error_code, "position check")

            if len(reply.pose_stamped) != 1:
                raise RuntimeError("MoveIt returned no gripper position")

            return reply.pose_stamped[0].pose

        trajectories = []
        alignment = targets.get("jaw_alignment", {})

        def pose_heading_error(pose, direction):
            rotation = pose.orientation
            heading = (
                1 - 2 * (rotation.y**2 + rotation.z**2),
                2 * (rotation.x * rotation.y + rotation.w * rotation.z),
            )
            return heading_error_degrees(heading, direction)

        def check_heading(trajectory, label, jaw_deg):
            direction = alignment.get(label)

            if direction is None:
                return

            for point in trajectory.joint_trajectory.points:
                values = dict(zip(trajectory.joint_trajectory.joint_names, point.positions))
                pose = tool_pose([values[name] for name in names], jaw_deg)
                error = pose_heading_error(pose, direction)

                if error > PLANNED_PATH_HEADING_TOLERANCE_DEG:
                    raise RuntimeError(
                        f'{label}: jaws turn {error:.2f} degrees off target'
                    )

        def check_turn(trajectory, start, jaw_deg):
            center = tool_pose(start, jaw_deg).position

            for point in trajectory.joint_trajectory.points:
                values = dict(zip(trajectory.joint_trajectory.joint_names, point.positions))
                position = tool_pose([values[name] for name in names], jaw_deg).position

                if math.hypot(position.x - center.x, position.y - center.y) > 0.015 or position.z < center.z - 0.004:
                    raise RuntimeError(
                        "Turn leaves the clear area; start above the board"
                    )

        def aligned_transit(label, start, target, jaw_deg):
            direction = alignment[label]
            roll_index = names.index("wrist_roll")
            count = max(2, math.ceil(max(abs(a - b) for a, b in zip(start, target)) / math.radians(0.25)))
            waypoints = []
            previous = list(start)

            stored = targets.get("transit_waypoints_rad", {}).get(label)

            if stored is not None:
                if len(stored) < 2 or any(
                    len(point) != len(names)
                    or any(
                        not math.isfinite(v) or not float(bounds[n]["lower"]) <= v <= float(bounds[n]["upper"])
                        for n, v in zip(names, point)
                    )
                    for point in stored
                ):
                    raise ValueError(f'{label}: invalid approach points')

                if max(abs(a - b) for a, b in zip(stored[0], start)) > math.radians(0.2) or max(
                    abs(a - b) for a, b in zip(stored[-1], target)
                ) > math.radians(0.2):
                    raise ValueError(f'{label}: approach endpoints do not match')

                refined = refine_transit_knots(stored)
                waypoints = [tool_pose(point, jaw_deg) for point in refined[1:]]
                count = 0

            for i in range(1, count + 1):
                fraction = i / count
                positions = [a + (b - a) * fraction for a, b in zip(start, target)]
                zero, quarter = list(positions), list(positions)
                zero[roll_index], quarter[roll_index] = 0.0, math.pi / 2
                axes = []

                for trial in (zero, quarter):
                    r = tool_pose(trial, jaw_deg).orientation
                    axes.append((1 - 2 * (r.y * r.y + r.z * r.z), 2 * (r.x * r.y + r.w * r.z)))

                positions[roll_index] = compensated_roll(
                    axes[0],
                    axes[1],
                    direction,
                    previous[roll_index],
                    float(bounds["wrist_roll"]["lower"]),
                    float(bounds["wrist_roll"]["upper"]),
                )

                if max(abs(a - b) for a, b in zip(positions, previous)) > math.radians(3):
                    raise RuntimeError(f'{label}: wrist turn is too sudden')

                waypoints.append(tool_pose(positions, jaw_deg))
                previous = positions

            waypoints.append(tool_pose(target, jaw_deg))

            spec = GetCartesianPath.Request()
            spec.header.frame_id = "base_link"
            spec.group_name = args.group
            spec.link_name = "gripper_frame_link"
            spec.start_state = state(start, jaw_deg)
            spec.waypoints = waypoints
            spec.max_step = 0.002
            spec.avoid_collisions = True

            if hasattr(spec, "revolute_jump_threshold"):
                spec.revolute_jump_threshold = math.radians(5)
            else:
                spec.jump_threshold = 5.0

            for setting in ("max_velocity_scaling_factor", "max_acceleration_scaling_factor"):
                if hasattr(spec, setting):
                    setattr(spec, setting, 0.1)

            reply = call(cartesian, spec)
            check(reply.error_code, label)

            if not 0.999 <= reply.fraction <= 1:
                raise RuntimeError(
                    f'{label}: path incomplete ({reply.fraction:.1%})'
                )

            check_heading(reply.solution, label, jaw_deg)

            if targets.get("level_approach"):
                height = tool_pose(target, jaw_deg).position.z

                for point in reply.solution.joint_trajectory.points:
                    values = dict(zip(reply.solution.joint_trajectory.joint_names, point.positions))
                    pose = tool_pose([values[name] for name in names], jaw_deg)

                    if abs(pose.position.z - height) > 0.003:
                        raise RuntimeError(f'{label}: arm lowers while crossing the board')

            trajectories.append(reply.solution)
            print(f'{label}: level path ready', flush=True)
            return endpoint(reply.solution, label)

        def move_to_joints(label, start, target, jaw_deg):
            if label in ("Standoff", "Transfer") and label in alignment:
                return aligned_transit(label, start, target, jaw_deg)

            stored = targets.get("transit_waypoints_rad", {}).get(label)

            if label in ("OrientPickup", "OrientPlace") and stored is not None:
                if (
                    len(stored) < 2
                    or any(
                        len(point) != len(names)
                        or any(
                            not math.isfinite(v) or not float(bounds[n]["lower"]) <= v <= float(bounds[n]["upper"])
                            for n, v in zip(names, point)
                        )
                        for point in stored
                    )
                    or max(abs(a - b) for a, b in zip(stored[0], start)) > math.radians(0.2)
                    or max(abs(a - b) for a, b in zip(stored[-1], target)) > math.radians(0.2)
                ):
                    raise ValueError(f'{label}: invalid turn points')

                turn_request = GetCartesianPath.Request()
                turn_request.header.frame_id = "base_link"
                turn_request.group_name = args.group
                turn_request.link_name = "gripper_frame_link"
                turn_request.start_state = state(start, jaw_deg)
                turn_request.waypoints = [tool_pose(point, jaw_deg) for point in refine_transit_knots(stored)[1:]]
                turn_request.max_step = 0.002
                turn_request.avoid_collisions = True

                if hasattr(turn_request, "revolute_jump_threshold"):
                    turn_request.revolute_jump_threshold = math.radians(5)
                else:
                    turn_request.jump_threshold = 5.0

                reply = call(cartesian, turn_request)
                check(reply.error_code, label)

                if not 0.999 <= reply.fraction <= 1:
                    raise RuntimeError(
                        f'{label}: turn incomplete ({reply.fraction:.1%})'
                    )

                check_turn(reply.solution, start, jaw_deg)
                trajectories.append(reply.solution)
                return endpoint(reply.solution, label)

            request = GetMotionPlan.Request()
            spec = request.motion_plan_request
            spec.group_name = args.group
            spec.start_state = state(start, jaw_deg)
            spec.allowed_planning_time = 5.0
            spec.num_planning_attempts = 3
            spec.max_velocity_scaling_factor = 0.1
            spec.max_acceleration_scaling_factor = 0.1
            goal = Constraints()

            for name, position in zip(names, target):
                joint = JointConstraint()
                joint.joint_name = name
                joint.position = position
                joint.tolerance_above = joint.tolerance_below = math.radians(
                    0.05
                    if label
                    in (
                        "AutoStart",
                        "OrientPickup",
                        "OrientPlace",
                        "Standoff",
                        "Descent",
                        "Transfer",
                        "Place",
                        "Retreat",
                    )
                    else 0.5
                )
                joint.weight = 1.0
                goal.joint_constraints.append(joint)

            spec.goal_constraints.append(goal)
            reply = call(motion, request).motion_plan_response
            check(reply.error_code, label)

            if label not in ("OrientPickup", "OrientPlace"):
                check_heading(reply.trajectory, label, jaw_deg)

            trajectories.append(reply.trajectory)
            return endpoint(reply.trajectory, label)

        grasp_pose = tool_pose(q["grasp"], args.mock_open_deg)
        request = GetCartesianPath.Request()
        request.header.frame_id = "base_link"
        request.group_name = args.group
        request.link_name = "gripper_frame_link"
        request.waypoints = [grasp_pose]
        request.max_step = 0.002
        request.avoid_collisions = True

        if hasattr(request, "revolute_jump_threshold"):
            request.revolute_jump_threshold = math.radians(5)
        else:
            request.jump_threshold = 5.0

        for setting in ("max_velocity_scaling_factor", "max_acceleration_scaling_factor"):
            if hasattr(request, setting):
                setattr(request, setting, 0.1)

        def vertical_stage(label, start, target_pose, jaw_deg):
            request.start_state = state(start, jaw_deg)
            request.waypoints = [target_pose]
            reply = call(cartesian, request)
            check(reply.error_code, label)

            if not 0.999 <= reply.fraction <= 1.0:
                raise RuntimeError(
                    f'{label}: path incomplete ({reply.fraction:.1%})'
                )

            path = reply.solution.joint_trajectory

            for point in path.points:
                values = dict(zip(path.joint_names, point.positions))
                actual = tool_pose([values[name] for name in names], jaw_deg)
                line_limit = 0.002 if targets.get("level_approach") else 0.004

                if (
                    math.hypot(actual.position.x - target_pose.position.x, actual.position.y - target_pose.position.y)
                    > line_limit
                ):
                    raise RuntimeError(f'{label}: sideways drift exceeds {line_limit * 1000:g} mm')

                a, b = actual.orientation, target_pose.orientation
                dot = abs(a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w)

                if 2 * math.acos(min(1.0, dot)) > math.radians(5):
                    raise RuntimeError(f'{label}: jaws turn over 5 degrees')

            end = endpoint(reply.solution, label)
            trajectories.append(reply.solution)
            return end

        guarded = targets.get("neighbor_aware", False)
        pre_rotate = targets.get("pre_rotate", False)
        start = q["origin"]
        prefix = []

        if targets.get("automatic_start"):
            initial_pose = tool_pose(start, args.mock_open_deg)
            start = move_to_joints("AutoStart", start, q["auto_start"], args.mock_open_deg)
            floor = min(initial_pose.position.z, tool_pose(start, args.mock_open_deg).position.z) - 0.004

            for point in trajectories[-1].joint_trajectory.points:
                values = dict(zip(trajectories[-1].joint_trajectory.joint_names, point.positions))

                if tool_pose([values[name] for name in names], args.mock_open_deg).position.z < floor:
                    raise RuntimeError("Starting path goes too low")

            prefix.append("AutoStart")
            print("Moving to a clear starting position", flush=True)

        if guarded:
            current_pose = tool_pose(start, args.mock_open_deg)
            clearance_z = tool_pose(q.get("clearance", q["standoff"]), args.mock_open_deg).position.z

            if abs(current_pose.position.z - clearance_z) > (0.001 if targets.get("level_approach") else 0.004):
                current_pose.position.z = clearance_z
                start = vertical_stage("Clearance", start, current_pose, args.mock_open_deg)
                prefix.append("Clearance")
                print("Setting height before crossing the board", flush=True)

        if pre_rotate:
            before_turn = start
            start = move_to_joints("OrientPickup", start, q["orient_pickup"], args.mock_open_deg)
            check_turn(trajectories[-1], before_turn, args.mock_open_deg)

            if (
                pose_heading_error(tool_pose(start, args.mock_open_deg), alignment["OrientPickup"])
                > PLANNED_HEADING_TOLERANCE_DEG
            ):
                raise RuntimeError("Pickup jaws did not reach the right angle")

            prefix.append("OrientPickup")
            print("Pickup turn finishes before approach", flush=True)

        request.waypoints = [grasp_pose]

        for attempt in range(1, 4):
            standoff = move_to_joints("Standoff", start, q["standoff"], args.mock_open_deg)

            if guarded:
                floor = (
                    min(
                        tool_pose(start, args.mock_open_deg).position.z,
                        tool_pose(standoff, args.mock_open_deg).position.z,
                    )
                    - 0.004
                )

                for point in trajectories[-1].joint_trajectory.points:
                    values = dict(zip(trajectories[-1].joint_trajectory.joint_names, point.positions))

                    if tool_pose([values[name] for name in names], args.mock_open_deg).position.z < floor:
                        raise RuntimeError(
                            "Pickup path goes too low"
                        )

            request.start_state = state(standoff, args.mock_open_deg)

            if targets.get("level_approach"):
                above = tool_pose(standoff, args.mock_open_deg).position

                if (
                    math.hypot(above.x - grasp_pose.position.x, above.y - grasp_pose.position.y) > 0.002
                    or above.z - grasp_pose.position.z < 0.005
                ):
                    raise RuntimeError("Move above the cube before lowering")

            reply = call(cartesian, request)
            check(reply.error_code, "descent")

            if 0.999 <= reply.fraction <= 1.0:
                break

            trajectories.pop()
            error = max(abs(actual - target) for actual, target in zip(standoff, q["standoff"]))
            print(
                f'Try {attempt}/3: path {reply.fraction:.1%}, motor error {math.degrees(error):.3f}°',
                flush=True,
            )

        if not 0.999 <= reply.fraction <= 1.0:
            raise RuntimeError(f'Lowering path incomplete ({reply.fraction:.1%})')

        grasp = endpoint(reply.solution, "Descent")

        if targets.get("level_approach"):
            for point in reply.solution.joint_trajectory.points:
                values = dict(zip(reply.solution.joint_trajectory.joint_names, point.positions))
                position = tool_pose([values[name] for name in names], args.mock_open_deg).position

                if math.hypot(position.x - grasp_pose.position.x, position.y - grasp_pose.position.y) > 0.002:
                    raise RuntimeError("Pickup path drifts sideways over 2 mm")

        check_heading(reply.solution, "Descent", args.mock_open_deg)
        trajectories.append(reply.solution)
        lift_jaw = args.mock_open_deg if args.export_empty else args.mock_closed_deg

        if guarded:
            raised = vertical_stage("Lift", grasp, tool_pose(q["lift"], lift_jaw), lift_jaw)
            check_heading(trajectories[-1], "Lift", lift_jaw)
        else:
            raised = move_to_joints("Lift", grasp, q["lift"], lift_jaw)

        reached_grasp = tool_pose(grasp, lift_jaw)
        raised_pose = tool_pose(raised, lift_jaw)
        rise = raised_pose.position.z - reached_grasp.position.z
        requested_rise = targets["targets_xyz_m"]["lift"][2] - targets["targets_xyz_m"]["grasp"][2]

        if not math.isfinite(rise) or rise <= 0 or abs(rise - requested_rise) > 0.006:
            raise RuntimeError(
                f'Lift height differs: {rise * 1000:.1f}mm planned, {requested_rise * 1000:.1f}mm requested'
            )

        labels = prefix + ["Standoff", "Descent", "Lift"]

        if targets.get("destination") is not None:
            if targets.get("level_approach"):
                next_pose = tool_pose(q["place_clearance"], lift_jaw)

                if abs(tool_pose(raised, lift_jaw).position.z - next_pose.position.z) > 0.001:
                    raised = vertical_stage("ClearancePlace", raised, next_pose, lift_jaw)
                    check_heading(trajectories[-1], "ClearancePlace", lift_jaw)
                    labels.append("ClearancePlace")

                raised_pose = tool_pose(raised, lift_jaw)

            if pre_rotate:
                before_turn = raised
                raised = move_to_joints("OrientPlace", raised, q["orient_place"], lift_jaw)
                check_turn(trajectories[-1], before_turn, lift_jaw)

                if (
                    pose_heading_error(tool_pose(raised, lift_jaw), alignment["OrientPlace"])
                    > PLANNED_HEADING_TOLERANCE_DEG
                ):
                    raise RuntimeError("Placement jaws did not reach the right angle")

                labels.append("OrientPlace")
                print("Placement turn finishes before approach", flush=True)

            transferred = move_to_joints("Transfer", raised, q["drop_standoff"], lift_jaw)

            if guarded:
                floor = min(raised_pose.position.z, tool_pose(transferred, lift_jaw).position.z) - 0.004
                path = trajectories[-1].joint_trajectory

                for point in path.points:
                    values = dict(zip(path.joint_names, point.positions))

                    if tool_pose([values[name] for name in names], lift_jaw).position.z < floor:
                        raise RuntimeError(
                            "Transfer path goes too low; increase --lift-mm"
                        )

                placed = vertical_stage("Place", transferred, tool_pose(q["place"], lift_jaw), lift_jaw)
                check_heading(trajectories[-1], "Place", lift_jaw)
            else:
                placed = move_to_joints("Place", transferred, q["place"], lift_jaw)

            joint_error = max(abs(actual - target) for actual, target in zip(placed, q["place"]))

            if joint_error > math.radians(0.2):
                raise RuntimeError("Placement misses the saved destination")

            above_pose = tool_pose(transferred, lift_jaw)
            placed_pose = tool_pose(placed, lift_jaw)
            lower_mm = (above_pose.position.z - placed_pose.position.z) * 1000

            if not math.isfinite(lower_mm) or lower_mm < 5:
                raise RuntimeError("Placement must lower at least 5 mm")

            print(
                f"Lowering {lower_mm:.1f}mm at ({targets['destination']})",
                flush=True,
            )
            retreat_pose = tool_pose(placed, args.mock_open_deg)
            retreat_mm = lower_mm + (10.0 if targets.get("drop_layer", 0) > 0 else 0.0)
            retreat_pose.position.z += retreat_mm / 1000
            request.start_state = state(placed, args.mock_open_deg)
            request.waypoints = [retreat_pose]
            reply = call(cartesian, request)
            check(reply.error_code, "vertical retreat")

            if not 0.999 <= reply.fraction <= 1.0:
                raise RuntimeError(f'Upward path incomplete ({reply.fraction:.1%})')

            endpoint(reply.solution, "Retreat")
            check_heading(reply.solution, "Retreat", args.mock_open_deg)

            path = reply.solution.joint_trajectory

            for point in path.points:
                positions = dict(zip(path.joint_names, point.positions))
                pose = tool_pose([positions[name] for name in names], args.mock_open_deg)
                sideways = math.hypot(
                    pose.position.x - retreat_pose.position.x, pose.position.y - retreat_pose.position.y
                )

                if sideways > 0.004:
                    raise RuntimeError("Upward path drifts sideways over 4 mm")

            trajectories.append(reply.solution)
            print(f'After release, move straight up {retreat_mm:.1f} mm', flush=True)
            labels.extend(["Transfer", "Place", "Retreat"])

        print(f'Planned lift: {rise * 1000:.1f} mm')
        print(f'Plan ready for cell ({key}); no movement sent')
        export_path = args.export_empty or args.export_grasp

        if export_path:
            stages = []

            for label, trajectory in zip(labels, trajectories):
                path = trajectory.joint_trajectory
                stages.append(
                    {
                        "stage": label,
                        "joint_names": list(path.joint_names),
                        "points": [
                            {
                                "seconds": point.time_from_start.sec + point.time_from_start.nanosec / 1e9,
                                "rad": list(point.positions),
                            }
                            for point in path.points
                        ],
                    }
                )

                if len(stages[-1]["points"]) == 1:
                    stages[-1]["points"][0]["seconds"] = 0.0
                    stages[-1]["points"].append({**stages[-1]["points"][0], "seconds": 0.2})

            data = {
                "cell": key,
                "drop_layer": targets.get("drop_layer", 0),
                "destination": targets.get("destination"),
                "empty_gripper": jaw is None,
                "stages": stages,
            }
            data["neighbor_aware"] = guarded
            data["pre_rotate"] = pre_rotate
            data["automatic_start"] = targets.get("automatic_start", False)
            data["jaw_alignment"] = alignment
            data["level_approach"] = targets.get("level_approach", False)

            if jaw is not None:
                data["gripper"] = jaw

            with export_path.open("x") as output:
                json.dump(data, output, allow_nan=False)

            print(f'Saved move plan to {export_path}')

        if args.display:
            publisher = node.create_publisher(
                DisplayTrajectory,
                "/display_planned_path",
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
            )
            message = DisplayTrajectory()
            message.model_id = root.attrib["name"]
            message.trajectory_start = state(q["origin"], args.mock_open_deg)
            message.trajectory = trajectories
            publisher.publish(message)
            print("Preview ready in RViz; Ctrl+C closes it", flush=True)

            timer = node.create_timer(2.0, lambda: publisher.publish(message))

            try:
                rclpy.spin(node)
            finally:
                node.destroy_timer(timer)
    finally:
        if node is not None:
            node.destroy_node()

        rclpy.try_shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("row", type=int)
    parser.add_argument("column", type=int)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare", action="store_true", help="Prepare targets using the robot model")
    modes.add_argument("--plan", action="store_true", help="Plan moves using ROS and MoveIt")
    parser.add_argument("--workspace", type=Path, default=SETUP / "workspace.json")
    parser.add_argument("--pickup-poses", type=Path, default=SETUP / "pickup_poses.json")
    parser.add_argument("--corner-poses", type=Path, default=SETUP / "perimeter_poses.json")
    parser.add_argument("--pick-layer", type=int, default=0, help="source cube layer")
    parser.add_argument(
        "--pick-opening-axis", choices=("rows", "columns"), help="Align pickup jaws with the clear direction"
    )
    parser.add_argument(
        "--drop-opening-axis", choices=("rows", "columns"), help="Align placement jaws with the clear direction"
    )
    parser.add_argument(
        "--pick-from-placement",
        action="store_true",
        help="Pick from a previously placed position",
    )
    parser.add_argument(
        "--drop", nargs=2, type=int, metavar=("ROW", "COLUMN"), help="Place at a saved destination cell"
    )
    parser.add_argument(
        "--drop-row-offset", type=float, default=None, help="Row offset in cells"
    )
    parser.add_argument(
        "--drop-column-offset", type=float, default=None, help="Column offset in cells"
    )
    parser.add_argument(
        "--drop-row-raise-mm",
        type=float,
        default=None,
        help="Extra height per row",
    )
    parser.add_argument(
        "--drop-raise-mm", type=float, default=None, help="Extra release height"
    )
    parser.add_argument(
        "--drop-layer", type=int, default=0, help="Cubes below the destination layer"
    )
    parser.add_argument("--lift-mm", type=float, help="Lift height above pickup and placement")
    parser.add_argument("--targets", type=Path, help="Target file path")
    parser.add_argument(
        "--current-start", action="store_true", help="Read the current arm position during preparation"
    )
    parser.add_argument("--port", default="/dev/tty.usbmodem5B3E0906941")
    parser.add_argument("--robot-id", default="my_awesome_follower_arm")
    parser.add_argument("--group", default="manipulator")
    parser.add_argument("--display", action="store_true", help="Show the planned path in RViz")
    exports = parser.add_mutually_exclusive_group()
    exports.add_argument("--export-grasp", type=Path, help="Save the plan with jaw commands")
    exports.add_argument("--export-empty", type=Path, help="Save the plan with open jaws")
    parser.add_argument("--mock-open-deg", type=float, default=45.0, help="Jaw angle used for planning")
    parser.add_argument("--mock-closed-deg", type=float, default=15.0, help="Jaw angle used for planning")
    args = parser.parse_args()

    if args.prepare and args.drop_opening_axis is not None and args.drop is None:
        parser.error("--drop-opening-axis requires --drop during preparation")

    if not all(
        value is None or math.isfinite(value)
        for value in (args.drop_row_offset, args.drop_column_offset, args.drop_raise_mm, args.drop_row_raise_mm)
    ):
        parser.error("Placement offsets need valid numbers")

    if (
        args.prepare
        and args.drop is None
        and any((args.drop_row_offset, args.drop_column_offset, args.drop_raise_mm, args.drop_row_raise_mm))
    ):
        parser.error("Placement offsets need --drop")

    if args.pick_layer < 0:
        parser.error("--pick-layer must be zero or higher")

    if args.drop_layer < 0 or (args.drop_layer and args.drop is None and args.prepare):
        parser.error("--drop-layer needs --drop and a layer of zero or higher")

    if args.current_start and not args.prepare:
        parser.error("--current-start requires --prepare")

    if (args.display or args.export_empty or args.export_grasp) and not args.plan:
        parser.error("Preview and export need --plan")

    try:
        board = json.loads(args.workspace.read_text())["board"]

        if not (0 <= args.row < board["rows"] and 0 <= args.column < board["columns"]):
            raise ValueError(f'Cell ({args.row},{args.column}) is outside the board')

        if args.drop is not None and not (0 <= args.drop[0] < board["rows"] and 0 <= args.drop[1] < board["columns"]):
            raise ValueError("Destination is outside the board")

        if args.lift_mm is not None and (not math.isfinite(args.lift_mm) or args.lift_mm < 5):
            raise ValueError("--lift-mm must be at least 5")

        key = f"{args.row},{args.column}"
        targets = args.targets or Path(f"/tmp/so101-pick-{args.row}-{args.column}.json")

        if args.prepare:
            prepare(args, key, targets)
        else:
            if not -10 <= args.mock_closed_deg < args.mock_open_deg <= 100:
                raise ValueError("Planning jaw angles must stay between -10 and 100 degrees")

            plan(args, key, targets)
    except KeyboardInterrupt:
        return
    except ImportError as error:
        environment = "the robot setup" if args.prepare else "the robot setup"
        parser.exit(1, "Use the matching Python setup for this step\n")
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"MoveIt pickup preview failed: {' '.join(str(error).split()[:6]).rstrip('.')}\n")


if __name__ == "__main__":
    main()
