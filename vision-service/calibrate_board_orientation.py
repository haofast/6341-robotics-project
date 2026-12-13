#!/usr/bin/env python3
"""Teach the actual board-relative jaw direction. Sends no movement commands."""

import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

from grasp_orientation import board_signature, board_directions
from moveit_pick import ROOT, URDF
from trace_perimeter import JOINTS, joint_vector, read_pose


def save_reference(setup, config, measured, axis, model, poses, robot_id):
    # Tie the measured jaw heading to this board geometry so stale references are rejected.
    rotation = model.forward_kinematics(joint_vector(measured))[:3, :3]
    direction = rotation[:2, 0].copy()

    if not np.isfinite(rotation).all() or np.linalg.norm(direction) < 0.5:
        raise ValueError("The jaw opening direction is too vertical. Point the gripper down and retry.")

    direction /= np.linalg.norm(direction)

    if axis == "rows":
        direction = np.array([-direction[1], direction[0]])

    geometry = board_directions(poses, config["board"], model)

    if np.dot(direction, geometry["columns"]) < 0:
        direction = -direction

    data = {
        "board_signature": board_signature(config["board"]),
        "column_direction_base": direction.tolist(),
        "reference_axis": axis,
        "reference_joints": measured,
        "robot_id": robot_id,
        "description": "Physically align jaw opening with the selected board axis. "
        "This calibrates wrist orientation only; taught cell positions stay unchanged.",
    }
    path = setup / "gripper_orientation.json"
    pending = None

    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=setup, suffix=".json", delete=False) as output:
            pending = Path(output.name)
            json.dump(data, output, indent=2, allow_nan=False)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())

        os.replace(pending, path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)

    yaw = math.degrees(math.atan2(direction[1], direction[0]))
    estimated = math.degrees(math.atan2(geometry["columns"][1], geometry["columns"][0]))
    difference = (yaw - estimated + 90) % 180 - 90
    print(f"Saved physical board alignment to {path}.")
    print(
        f"Model jaw heading for board columns: {yaw:+.2f} degrees; "
        f"correction from estimated board heading: {difference:+.2f} degrees."
    )
    print("Pickup, pre-turn, transfer, and placement will use this reference. No hardware movement sent.")
    return data


def main():
    # Record a physically aligned gripper pose rather than assuming a wrist angle matches the board.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", type=Path, default=ROOT / "setup-data/3x6-full")
    parser.add_argument("--axis", choices=("rows", "columns"), default="columns")
    parser.add_argument(
        "--cell",
        type=int,
        nargs=2,
        default=(0, 2),
        metavar=("ROW", "COLUMN"),
        help="cell highlighted as a visual reference; arm movement is manual",
    )
    parser.add_argument("--no-camera", action="store_true")
    parser.add_argument("--port", default="/dev/tty.usbmodem5B3E0906941")
    parser.add_argument("--robot-id", default="my_awesome_follower_arm")
    args = parser.parse_args()
    preview = None

    try:
        from lerobot.model.kinematics import RobotKinematics
        from check_taught_cells import Preview

        config = json.loads((args.setup / "workspace.json").read_text())
        poses = json.loads((args.setup / "pickup_poses.json").read_text())

        if not (0 <= args.cell[0] < config["board"]["rows"] and 0 <= args.cell[1] < config["board"]["columns"]):
            raise ValueError("Reference cell is outside the board.")

        print("Use teleoperation to hold the EMPTY open gripper above the board, pointing down.")

        if args.axis == "columns":
            print(
                "Align the GAP BETWEEN THE JAWS along the columns, toward columns 0 and 5. "
                "The gripping faces should match the cube faces across that direction."
            )
        else:
            print("Align the GAP BETWEEN THE JAWS along the rows, toward rows 0 and 2.")

        print("Judge alignment against the PHYSICAL squares; do not set the wrist motor to 90 degrees.")
        print("Only one board-relative orientation reference is needed, not a pose at every cell.")
        model = RobotKinematics(str(URDF), target_frame_name="gripper_frame_link", joint_names=list(JOINTS))
        preview = Preview(args.setup / "workspace.json", not args.no_camera)
        preview.pause(
            "Close teleoperation, then press Enter in the camera window to record alignment.", tuple(args.cell)
        )
        measured = read_pose(args.port, args.robot_id, include_gripper=True)
        save_reference(args.setup, config, measured, args.axis, model, poses, args.robot_id)
    except (OSError, ImportError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Board orientation calibration stopped: {error}\n")
    except (KeyboardInterrupt, EOFError):
        parser.exit(130, "Board orientation calibration cancelled.\n")
    finally:
        if preview is not None:
            preview.close()


if __name__ == "__main__":
    main()
