#!/usr/bin/env python3
"""Select a 3×6 board and teach a grasp at each cell using the overhead camera."""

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
    # Preserve completed teaching unless a cell or missing rotated grasp was explicitly selected.
    cells = (
        [tuple(args.cell)]
        if args.cell is not None
        else [(r, c) for r in (range(3) if args.row is None else [args.row]) for c in range(6)]
    )

    if any(not (0 <= r < 3 and 0 <= c < 6) for r, c in cells):
        raise ValueError("Cell must be within rows 0–2 and columns 0–5.")

    if args.rotated_only and any(f"{r},{c}" not in poses for r, c in cells):
        raise ValueError("Teach the normal grasps first, or use --with-rotation instead of --rotated-only.")

    return [
        (r, c)
        for r, c in cells
        if args.reteach
        or f"{r},{c}" not in poses
        or ((args.with_rotation or args.rotated_only) and not poses[f"{r},{c}"].get("axis_grasps"))
    ]


def clear_retaught_correction(output, key):
    """The captured pose already contains the user's manual position fix."""

    # A new physical teaching already contains the correction, so retaining it would apply the offset twice.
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
    print(f"Cleared old position offsets for ({key}); backup: {backup}.", flush=True)


def release_after_capture(args):
    # Require an interactive support acknowledgement before disabling the arm motors.
    if not sys.stdin.isatty():
        print("Torque left enabled: run interactively to confirm release.", flush=True)
        return

    answer = (
        input(
            "Cell saved. Support the arm and cube. Press Enter to release motor torque, "
            "or type keep to leave it enabled: "
        )
        .strip()
        .lower()
    )

    if answer:
        print("Torque left enabled.", flush=True)
        return

    robot = follower(args.port, args.robot_id)

    try:
        # Opening only the bus avoids configuring or enabling motors again.
        robot.bus.connect()
        release_torque(robot)
    finally:
        if robot.bus.is_connected:
            robot.bus.disconnect(False)


def draw_cell(frame, corners, reference_size, row, column, phase="normal"):
    # Guide teaching using the physical camera cell rather than a modeled arm position.
    height, width = frame.shape[:2]

    if not np.isclose(width / height, reference_size[0] / reference_size[1], rtol=0.005):
        raise ValueError("Camera aspect ratio changed. Select the board again in a new output directory.")

    scale = min(1, 960 / width, 680 / height)
    size = (round(width * scale), round(height * scale))
    view = cv2.resize(frame, size)
    destination = corners * (np.array(size) / reference_size)

    # Project board coordinates into the resized preview rather than estimating cell centers by eye.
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
        f"Cell ({row},{column}) | {phase} | Enter capture | Q pause",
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

    # Save captures as teaching proceeds so a later cancellation does not discard completed cells.
    board = config["board"]

    if (board["rows"], board["columns"]) != (3, 6):
        raise ValueError("This setup requires a 3×6 workspace.")

    corners = np.asarray(board["top_down_corners_px"], dtype=float)
    reference_size = np.asarray(board["top_down_frame_size_px"], dtype=float)
    path = output / "pickup_poses.json"
    poses = json.loads(path.read_text()) if path.exists() else {}

    # Resume only the requested unfinished cells; existing captures remain the source for other cells.
    pending = selected_cells(args, poses)

    if args.reteach and pending and path.exists():
        backup = path.with_name(f"pickup_poses.backup-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}.json")
        shutil.copy2(path, backup)
        print(f"Previous poses backed up to {backup}.")

    if not pending:
        return


    # Keep kinematic validation separate from the camera overlay used for manual positioning.
    model = RobotKinematics(str(URDF), target_frame_name="gripper_frame_link", joint_names=list(JOINTS))
    limits = joint_limits(URDF)
    index = config["cameras"]["top_down"]
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    camera = cv2.VideoCapture(index, backend)
    window = "Teach board grasps"

    try:
        if not camera.isOpened():
            raise RuntimeError(f"Could not open overhead camera {index}.")

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, reference_size[0])
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, reference_size[1])
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        print("Verify the grid overlay is aligned. Keep the camera and board fixed.")

        # Finish both grasp orientations at a cell before changing cells.
        phases = ["rotated"] if args.rotated_only else (["normal", "rotated"] if args.with_rotation else ["normal"])
        tasks = [(r, c, phase) for r, c in pending for phase in phases]

        for row, column, phase in tasks:
            # Choose a perpendicular board direction from the taught normal grasp, not a fixed wrist-roll angle.
            rotated_axis = None
            phase_label = "normal grasp"

            if phase == "rotated":
                directions = jaw_directions(poses, calibrated_board(board, output), model)
                heading = model.forward_kinematics(joint_vector(poses[f"{row},{column}"]["grasp"]))[:2, 0]
                normal_axis = min(directions, key=lambda axis: heading_error_degrees(heading, directions[axis]))
                rotated_axis = "rows" if normal_axis == "columns" else "columns"
                phase_label = f"90-degree grasp, jaws along {rotated_axis}"

            print(
                f"Cell ({row},{column}), {phase_label}: center a cube on the cross and lightly grip it flat on the board. "
                "For the rotated grasp, lift clear before turning, then reposition over the SAME cube. "
                "Align the jaw opening with the indicated board axis, not a fixed wrist angle. "
                "Close teleop, focus the camera window, and press Enter.",
                flush=True,
            )
            missed_frames = 0

            while True:
                ok, frame = camera.read()

                if not ok or frame is None or not frame.size:
                    missed_frames += 1

                    if missed_frames >= 5:
                        raise RuntimeError(f"No frames from overhead camera {index}.")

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
                                f"Rotated jaws must align with board {rotated_axis}; heading error {error:.1f} degrees."
                            )

                    _, _, _, descent, lift = plan_pick(pose, model, limits)
                    _, bottom, grasp = descent[-1]
                    plan_free_wrist_lift(grasp, lift[-1][1][2] - bottom[2], model, limits)
                except (OSError, RuntimeError, ValueError) as error:
                    print(
                        f"Capture rejected. Check the pose or close teleop and retry Enter. {error}",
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

                print(f"Saved cell ({row},{column}), {phase_label}. Restart teleop for the next capture.", flush=True)
                release_after_capture(args)
                break
    finally:
        camera.release()

        with suppress(cv2.error):
            cv2.destroyWindow(window)


def main():
    # Separate board selection and capture options from the existing saved grasp records.
    faulthandler.enable()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=SETUP, help="setup directory to create or resume")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--row", type=int, choices=(0, 1, 2), help="teach only this zero-based row")
    selection.add_argument(
        "--cell", nargs=2, type=int, metavar=("ROW", "COLUMN"), help="teach just one cell (rows 0–2, columns 0–5)"
    )
    parser.add_argument(
        "--reteach", action="store_true", help="replace selected existing poses after each accepted capture"
    )
    orientation = parser.add_mutually_exclusive_group()
    orientation.add_argument(
        "--with-rotation",
        action="store_true",
        help="teach normal and board-relative 90-degree grasps at each selected cell",
    )
    orientation.add_argument(
        "--rotated-only", action="store_true", help="teach only the perpendicular grasp, keeping the normal grasp"
    )
    parser.add_argument("--top-camera", type=int, default=0, help="camera used for a new workspace")
    parser.add_argument("--port", default="/dev/tty.usbmodem5B3E0906941")
    parser.add_argument("--robot-id", default="my_awesome_follower_arm")
    args = parser.parse_args()

    if args.cell is not None and not (0 <= args.cell[0] < 3 and 0 <= args.cell[1] < 6):
        parser.error("--cell requires a row from 0 to 2 and column from 0 to 5")

    output = args.output.expanduser().resolve()
    workspace = output / "workspace.json"

    try:
        if not workspace.exists():
            if output.exists():
                raise ValueError(f"{output} exists without workspace.json. Choose a new output directory.")

            frame, corners = scan_and_select(args.top_camera, 6)
            save_setup(output, args.top_camera, frame, corners, 6)

        teach(output, json.loads(workspace.read_text()), args)
    except KeyboardInterrupt:
        print(f"Setup paused. Rerun with the same --output to resume from {output}.")
        return 130
    except (ImportError, OSError, RuntimeError, ValueError, KeyError, cv2.error) as error:
        parser.exit(1, f"Grasp setup failed: {error}\n")

    print(f"Selected cells are taught in {output / 'pickup_poses.json'}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
