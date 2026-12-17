#!/usr/bin/env python3
import argparse
from contextlib import suppress
from datetime import datetime
import shutil
import faulthandler
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from gripper_settings import cube_opening
from grasp_orientation import calibrated_board, jaw_directions, heading_error_degrees

from moveit_pick import SETUP, URDF
from pick_block import plan_free_wrist_lift, plan_pick
from setup import project, save_setup, scan_and_select
from trace_perimeter import JOINTS, follower, joint_limits, joint_vector, read_pose, release_torque, save_poses


def selected_cells(args, poses):
    cells = (
        [tuple(args.cell)]
        if args.cell is not None
        else [(r, c) for r in (range(3) if args.row is None else [args.row]) for c in range(6)]
    )

    if any(not (0 <= r < 3 and 0 <= c < 6) for r, c in cells):
        raise ValueError("Use rows 0-2 and columns 0-5")

    if args.rotated_only and any(f"{r},{c}" not in poses for r, c in cells):
        raise ValueError("Teach normal grips before rotated grips")

    return [
        (r, c)
        for r, c in cells
        if args.reteach
        or f"{r},{c}" not in poses
        or ((args.with_rotation or args.rotated_only) and not poses[f"{r},{c}"].get("axis_grasps"))
    ]


def clear_retaught_correction(output, key):
    path = output / "cell_corrections.json"

    if not path.exists():
        return

    data = json.loads(path.read_text())

    if key not in data.get("cells", {}):
        return

    backup = path.with_name(f"cell_corrections.backup-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}.json")
    shutil.copy2(path, backup)
    del data["cells"][key]
    save_poses(path, data)
    print(f'Cleared old offsets for cell ({key})', flush=True)


def release_after_capture(args):
    if not sys.stdin.isatty():
        print("Motor power stays on; confirm release in a terminal", flush=True)
        return

    answer = (
        input(
            "Support arm and cube: "
        )
        .strip()
        .lower()
    )

    if answer:
        print("Motor power stays on", flush=True)
        return

    robot = follower(args.port, args.robot_id)

    try:
        robot.bus.connect()
        release_torque(robot)
    finally:
        if robot.bus.is_connected:
            robot.bus.disconnect(False)


def draw_cell(frame, corners, reference_size, row, column, phase="normal"):
    height, width = frame.shape[:2]

    if not np.isclose(width / height, reference_size[0] / reference_size[1], rtol=0.005):
        raise ValueError("Camera shape changed")

    scale = min(1, 960 / width, 680 / height)
    size = (round(width * scale), round(height * scale))
    view = cv2.resize(frame, size)
    destination = corners * (np.array(size) / reference_size)

    transform = cv2.getPerspectiveTransform(
        np.float32(
            [
                (0, 0),
                (6, 0),
                (6, 3),
                (0, 3),
            ]
        ),
        destination.astype(np.float32),
    )

    for lines in (
        ([(x, 0), (x, 3)] for x in range(7)),
        ([(0, y), (6, y)] for y in range(4)),
    ):
        for line in lines:
            a, b = project(transform, line).round().astype(int)
            cv2.line(view, tuple(a), tuple(b), (0, 255, 255), 1)

    cell = [
        (column, row),
        (column + 1, row),
        (column + 1, row + 1),
        (column, row + 1),
    ]
    cv2.polylines(view, [project(transform, cell).round().astype(np.int32)], True, (0, 255, 0), 3)
    center = tuple(project(transform, [(column + 0.5, row + 0.5)])[0].round().astype(int))
    cv2.drawMarker(view, center, (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
    view = cv2.copyMakeBorder(view, 0, 36, 0, 0, cv2.BORDER_CONSTANT)
    cv2.putText(
        view,
        f'Cell ({row},{column}): {phase}; Enter saves, Q pauses',
        (8, size[1] + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return view


def teach(output, config, args):
    from lerobot.model.kinematics import RobotKinematics

    board = config["board"]

    if (board["rows"], board["columns"]) != (3, 6):
        raise ValueError("Choose a 3x6 workspace")

    corners = np.asarray(board["top_down_corners_px"], dtype=float)
    reference_size = np.asarray(board["top_down_frame_size_px"], dtype=float)
    path = output / "pickup_poses.json"
    poses = json.loads(path.read_text()) if path.exists() else {}

    pending = selected_cells(args, poses)

    if args.reteach and pending and path.exists():
        backup = path.with_name(f"pickup_poses.backup-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}.json")
        shutil.copy2(path, backup)
        print("Backed up previous positions")

    if not pending:
        return


    model = RobotKinematics(str(URDF), target_frame_name="gripper_frame_link", joint_names=list(JOINTS))
    limits = joint_limits(URDF)
    index = config["cameras"]["top_down"]
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    camera = cv2.VideoCapture(index, backend)
    window = "Teach cube grips"

    try:
        if not camera.isOpened():
            raise RuntimeError(f'Cannot open camera {index}')

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, reference_size[0])
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, reference_size[1])
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        print("Check grid alignment; keep the camera and board fixed")

        phases = ["rotated"] if args.rotated_only else (["normal", "rotated"] if args.with_rotation else ["normal"])
        tasks = [(r, c, phase) for r, c in pending for phase in phases]

        for row, column, phase in tasks:
            rotated_axis = None
            phase_label = "normal grip"

            if phase == "rotated":
                directions = jaw_directions(poses, calibrated_board(board, output), model)
                heading = model.forward_kinematics(joint_vector(poses[f"{row},{column}"]["grasp"]))[:2, 0]
                normal_axis = min(directions, key=lambda axis: heading_error_degrees(heading, directions[axis]))
                rotated_axis = "rows" if normal_axis == "columns" else "columns"
                phase_label = "rotated grip"

            print(
                f'Cell ({row},{column}): {phase_label}; close manual control, Enter saves',
                flush=True,
            )
            missed_frames = 0

            while True:
                ok, frame = camera.read()

                if not ok or frame is None or not frame.size:
                    missed_frames += 1

                    if missed_frames >= 5:
                        raise RuntimeError(f'Camera {index} sent no images')

                    continue

                missed_frames = 0
                cv2.imshow(window, draw_cell(frame, corners, reference_size, row, column, phase_label))
                key = cv2.waitKey(20) & 0xFF

                if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    raise KeyboardInterrupt

                if key not in (10, 13):
                    continue

                try:
                    pose = {
                        "grasp": read_pose(args.port, args.robot_id, include_gripper=True),
                        "lift_mm": 40.0,
                        "gripper_open": 75.0,
                    }
                    pose["gripper_open"] = cube_opening(pose["gripper_open"], pose["grasp"]["gripper.pos"])

                    if rotated_axis:
                        heading = model.forward_kinematics(joint_vector(pose["grasp"]))[:2, 0]
                        error = heading_error_degrees(heading, directions[rotated_axis])

                        if error > 5:
                            raise ValueError(
                                f'Align jaws with {rotated_axis}; angle error {error:.1f}°'
                            )

                    _, _, _, descent, lift = plan_pick(pose, model, limits)
                    _, bottom, grasp = descent[-1]
                    plan_free_wrist_lift(grasp, lift[-1][1][2] - bottom[2], model, limits)
                except (OSError, RuntimeError, ValueError) as error:
                    print(
                        "Grip not saved; check position and close manual control",
                        file=sys.stderr,
                        flush=True,
                    )
                    continue

                if rotated_axis:
                    poses[f"{row},{column}"].setdefault("axis_grasps", {})[rotated_axis] = pose
                else:
                    poses[f"{row},{column}"] = pose

                save_poses(path, poses)

                if not rotated_axis:
                    clear_retaught_correction(output, f"{row},{column}")

                print(f'Saved cell ({row},{column}); restart manual control', flush=True)
                release_after_capture(args)
                break
    finally:
        camera.release()

        with suppress(cv2.error):
            cv2.destroyWindow(window)


def main():
    faulthandler.enable()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=SETUP, help="Setup folder to create or continue")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--row", type=int, choices=(0, 1, 2), help="Teach one row")
    selection.add_argument(
        "--cell", nargs=2, type=int, metavar=("ROW", "COLUMN"), help="Teach one cell: rows 0-2, columns 0-5"
    )
    parser.add_argument(
        "--reteach", action="store_true", help="Replace the selected saved positions"
    )
    orientation = parser.add_mutually_exclusive_group()
    orientation.add_argument(
        "--with-rotation",
        action="store_true",
        help="Teach normal and rotated grips at each cell",
    )
    orientation.add_argument(
        "--rotated-only", action="store_true", help="Teach rotated grips and keep normal grips"
    )
    parser.add_argument("--top-camera", type=int, default=0, help="Camera for a new workspace")
    parser.add_argument("--port", default="/dev/tty.usbmodem5B3E0906941")
    parser.add_argument("--robot-id", default="my_awesome_follower_arm")
    args = parser.parse_args()

    if args.cell is not None and not (0 <= args.cell[0] < 3 and 0 <= args.cell[1] < 6):
        parser.error("--cell needs row 0-2 and column 0-5")

    output = args.output.expanduser().resolve()
    workspace = output / "workspace.json"

    try:
        if not workspace.exists():
            if output.exists():
                raise ValueError("Folder has no workspace file")

            frame, corners = scan_and_select(args.top_camera, 6)
            save_setup(output, args.top_camera, frame, corners, 6)

        teach(output, json.loads(workspace.read_text()), args)
    except KeyboardInterrupt:
        print("Setup paused; use the same output folder to continue")
        return 130
    except (ImportError, OSError, RuntimeError, ValueError, KeyError, cv2.error) as error:
        parser.exit(1, f"Grasp setup failed: {' '.join(str(error).split()[:7]).rstrip('.')}\n")

    print("Saved the selected cell grips")
    return 0


if __name__ == "__main__":
    sys.exit(main())
