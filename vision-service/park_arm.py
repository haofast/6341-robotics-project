"""Teach a supported parking pose, then replay a preplanned park and release torque."""

import argparse
import json
from pathlib import Path
import sys
import time


# Locate the default supported-rest teaching relative to the service installation.
ROOT = Path(__file__).resolve().parent


def load_parking_pose(path, robot_id):
    from trace_perimeter import joint_limits, joint_vector
    from moveit_pick import URDF
    import numpy as np

    # Require matching robot identity, units, support confirmation, and valid joint limits.
    if not path.exists():
        raise ValueError(f"No parking pose at {path}. Teach it first: python vision-service/park_arm.py --teach")

    data = json.loads(path.read_text())

    if (
        data.get("supported_when_torque_off") is not True
        or data.get("robot_id") != robot_id
        or data.get("units") != "degrees"
    ):
        raise ValueError("Parking pose must be taught for this robot and supported with torque off.")

    q = joint_vector(data["joints"])
    lower, upper = joint_limits(URDF)

    if np.any(q < lower) or np.any(q > upper):
        raise ValueError("Parking pose exceeds the URDF joint limits. Teach another supported pose.")

    return data


def teach(path, port, robot_id):
    from trace_perimeter import read_pose, save_poses

    # Read a physically supported rest selected by the operator; never invent parking joint angles.
    print(
        "Using teleoperation, move the EMPTY arm up and to the right to its parking rest.\n"
        "The rest must physically support the arm when torque is off. Close teleoperation before recording.\n"
        "This command only reads joints; it does not move the arm or disable torque.",
        flush=True,
    )

    if input(
        "Type supported (or support) when the arm is resting securely and ready to record: "
    ).strip().lower() not in ("supported", "support"):
        raise ValueError("Parking pose was not recorded.")

    data = {
        "robot_id": robot_id,
        "supported_when_torque_off": True,
        "units": "degrees",
        "joints": read_pose(port, robot_id),
    }

    # Validate before replacing an existing taught pose.
    from trace_perimeter import joint_limits, joint_vector
    from moveit_pick import URDF
    import numpy as np

    low, high = joint_limits(URDF)
    q = joint_vector(data["joints"])

    if np.any(q < low) or np.any(q > high):
        raise ValueError("Pose exceeds joint limits; nothing saved.")

    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        backup = path.with_name(f"{path.stem}.backup-{time.time_ns()}.json")
        backup.write_bytes(path.read_bytes())

    save_poses(path, data)
    print(f"Supported parking pose saved to {path}.", flush=True)


def execute(path, port, robot_id):
    import numpy as np
    from trace_perimeter import JOINTS, joint_limits, joint_vector, follower, release_torque
    from moveit_pick import URDF
    from run_moveit_empty import execute as replay, PERIOD

    # Replay only a validated supported-rest plan and confirm the measured endpoint before releasing torque.
    data = json.loads(path.read_text())

    if data.get("robot_id") != robot_id or data.get("supported_when_torque_off") is not True:
        raise ValueError("Parking plan has no supported-pose confirmation for this robot.")

    names = data["joint_names"]

    if len(names) != len(JOINTS) or set(names) != set(JOINTS):
        raise ValueError("Invalid parking joint names.")

    # Normalize joint order and convert radians before applying the hardware-side validation.
    order = [names.index(n) for n in JOINTS]
    times = np.array([p["seconds"] for p in data["points"]], dtype=float)
    q = np.rad2deg(np.array([p["rad"] for p in data["points"]], dtype=float))[:, order]
    low, high = joint_limits(URDF)

    if (
        len(times) < 2
        or q.shape != (len(times), 5)
        or not np.isfinite(q).all()
        or not np.isfinite(times).all()
        or abs(times[0]) > 1e-6
        or np.any(np.diff(times) <= 0)
        or np.any(q < low)
        or np.any(q > high)
    ):
        raise ValueError("Invalid parking trajectory; no movement commanded.")

    goal = joint_vector(data["target_joints"])

    if np.max(abs(q[-1] - goal)) > 0.1:
        raise ValueError("Parking endpoint does not match taught pose.")

    # Stretch timing when needed so parking respects the execution speed cap.
    cap = 30.0
    peak = np.max(abs(np.diff(q, axis=0)) / np.diff(times)[:, None])
    times *= max(1.0, peak / cap)
    print("Moving automatically to the taught supported parking pose at up to 30 degrees/s.", flush=True)
    replay([("Park", times, q)], port, robot_id, batch=True)

    # Reconnect for a final encoder check before allowing the supported arm to lose torque.
    # Recheck the measured pose immediately before torque release. A failed or
    # interrupted park never reaches this branch and retains torque.
    robot = follower(port, robot_id)

    try:
        robot.bus.connect()
        deadline = time.monotonic() + 2.0

        while True:
            measured = joint_vector(
                {f"{n}.pos": v for n, v in robot.bus.sync_read("Present_Position").items() if n in JOINTS}
            )
            error = float(np.max(abs(measured - goal)))

            if error <= 1.5:
                break

            if time.monotonic() >= deadline:
                raise RuntimeError(f"Parking error {error:.2f} degrees exceeds 1.5; torque left enabled.")

            time.sleep(PERIOD)

        release_torque(robot)
        print("Parked at the supported rest. Motor torque disabled automatically.", flush=True)
    finally:
        if robot.bus.is_connected:
            robot.bus.disconnect(False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--teach", action="store_true")
    mode.add_argument("--execute-plan", type=Path)
    parser.add_argument("--setup", type=Path, default=ROOT / "setup-data/3x6-full")
    parser.add_argument("--pose", type=Path)
    parser.add_argument("--port", default="/dev/tty.usbmodem5B3E0906941")
    parser.add_argument("--robot-id", default="my_awesome_follower_arm")
    args = parser.parse_args()

    try:
        if args.teach:
            teach(args.pose or args.setup / "parking_pose.json", args.port, args.robot_id)
        else:
            execute(args.execute_plan, args.port, args.robot_id)
    except (Exception, KeyboardInterrupt) as error:
        parser.exit(1, f'Parking failed: {str(error) or "interrupted"}. Torque release was not confirmed.\n')
