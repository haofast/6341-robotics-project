"""Validate and optionally replay a MoveIt plan in empty-gripper or taught-grasp mode."""

import argparse
import json
from pathlib import Path
import sys
import time
import subprocess
import os
import tempfile

import numpy as np
from gripper_settings import cube_opening, cube_grasp
from grasp_orientation import heading_error_degrees, MEASURED_HEADING_TOLERANCE_DEG

from moveit_pick import URDF
from trace_perimeter import JOINTS, follower, hold_after_failure, joint_limits, joint_vector, release_torque


# Keep replay timing, tracking tolerances, and release-clearance limits explicit in their named units.
PERIOD = 0.04
SPEED = 5.0
START_TOLERANCE = 3.0
TRACK_TOLERANCE = 4.0
ENDPOINT_TOLERANCE = 3.0
LOADED_ENDPOINT_TOLERANCE = 4.0
LOADED_RAISED_STAGES = ("Lift", "ClearancePlace", "OrientPlace", "Transfer")
RELEASE_CLEARANCE_M = 0.030
RELEASE_SPEED = 2.0
RETREAT_XY_LIMIT_M = 0.010
RETREAT_ADVANCE_XY_M = RETREAT_XY_LIMIT_M


def endpoint_tolerance(label):
    # Allow the configured loaded-stage following error without relaxing every motion stage.
    return LOADED_ENDPOINT_TOLERANCE if label in LOADED_RAISED_STAGES else ENDPOINT_TOLERANCE


def retreat_can_advance(error, sideways, height_error):
    # Advance along retreat only when the measured arm has caught up in joints and tool position.
    # Keep the progress gate consistent with the configured sideways stop limit.
    return np.max(abs(error)) <= 0.5 and sideways <= RETREAT_ADVANCE_XY_M and abs(height_error) <= 0.003


def align_before_descent(robot, route, model, opened, label):
    """Finish horizontal alignment at hover, with a stationary half-second checkpoint."""

    # Finish alignment while raised so descent does not begin with a horizontal correction.
    hover = model.forward_kinematics(route[0])
    bottom = model.forward_kinematics(route[-1])[:3, 3]

    if np.linalg.norm(hover[:2, 3] - bottom[:2]) > 0.002 or hover[2, 3] - bottom[2] < 0.005:
        raise RuntimeError(f"{label}: planned hover is not vertically above the target; replan before descending.")

    low, high = joint_limits(URDF)

    # Keep integral correction bounded while waiting for a stable, aligned hover.
    bias = np.zeros(len(JOINTS))
    command = joint_vector(robot.get_observation())
    target = route[0]
    deadline = time.monotonic() + 6.0
    stable_since = None
    previous = None
    print(f"{label}: aligning ABOVE the cell before vertical descent (2 mm XY, 0.5 s stationary hold).", flush=True)

    while True:
        tick = time.monotonic()
        measured = joint_vector(robot.get_observation())
        actual = model.forward_kinematics(measured)
        xy = float(np.linalg.norm(actual[:2, 3] - bottom[:2]))
        height_error = abs(float(actual[2, 3] - hover[2, 3]))
        angle = float(np.rad2deg(np.arccos(np.clip((np.trace(hover[:3, :3].T @ actual[:3, :3]) - 1) / 2, -1, 1))))
        error = target - measured
        settled = previous is not None and np.max(abs(measured - previous)) <= 0.2
        ready = xy <= 0.002 and height_error <= 0.003 and np.max(abs(error)) <= 1.0 and angle <= 3.0 and settled

        if ready:
            stable_since = tick if stable_since is None else stable_since

            if tick - stable_since >= 0.5:
                print(
                    f"{label}: hover confirmed, XY error {xy*1000:.1f} mm. Starting separate vertical descent.",
                    flush=True,
                )
                return bias, command
        else:
            stable_since = None

        if tick >= deadline:
            raise RuntimeError(
                f"{label}: hover alignment not reached: XY {xy*1000:.1f} mm, "
                f"height error {height_error*1000:.1f} mm, orientation {angle:.1f} degrees. "
                "Descent was not started."
            )

        bias = np.clip(bias + 1.5 * np.where(abs(error) > 0.12, error, 0.0) * PERIOD, -3.0, 3.0)
        wanted = np.clip(target + bias, low, high)
        command += np.clip(wanted - command, -5.0 * PERIOD, 5.0 * PERIOD)
        action = {f"{n}.pos": float(q) for n, q in zip(JOINTS, command)}

        if opened is not None:
            action["gripper.pos"] = opened

        robot.send_action(action)
        previous = measured
        time.sleep(max(0.0, PERIOD - (time.monotonic() - tick)))


def track_vertical_retreat(robot, times, route, model, opened):
    """Follow the validated vertical path using measured progress and bounded servo trim.

    Servo trim compensates position following error, not the desired tool path.
    It is limited to 3 degrees, joint limits, and a bounded command slew rate.
    No trim or relaxed tolerance is applied to other motion stages.
    """

    # Use measured progress rather than elapsed time to avoid outrunning the motors after release.
    lower, upper = joint_limits(URDF)
    origin = model.forward_kinematics(route[0])[:3, 3]

    # Track path progress separately from wall time so lag can pause the requested motion.
    progress = 0.0
    bias = np.zeros(len(JOINTS))
    command = route[0].copy()
    peak = 0.0
    stable_since = None
    began = last_progress = time.monotonic()
    action = None

    while True:
        tick = time.monotonic()
        measured = joint_vector(robot.get_observation())
        xyz = model.forward_kinematics(measured)[:3, 3]
        sideways = float(np.linalg.norm(xyz[:2] - origin[:2]))
        peak = max(peak, sideways)

        if sideways > RETREAT_XY_LIMIT_M:
            raise RuntimeError(
                f"Retreat drifted {sideways*1000:.1f} mm sideways (limit {RETREAT_XY_LIMIT_M*1000:g} mm); "
                "stopped instead of continuing past the placed cube."
            )

        target = np.array([np.interp(progress, times, joint) for joint in route.T])
        error = target - measured
        desired = model.forward_kinematics(target)[:3, 3]
        height_error = float(xyz[2] - desired[2])

        # Advance only after both joint tracking and modeled tool position satisfy the progress gate.
        on_path = retreat_can_advance(error, sideways, height_error)

        if on_path:
            last_progress = tick

            if progress >= times[-1]:
                stable_since = tick if stable_since is None else stable_since

                if tick - stable_since >= 0.3:
                    print(
                        f"Retreat measured sideways deviation: peak {peak*1000:.1f} mm; "
                        f"final {sideways*1000:.1f} mm (encoder-based model estimate).",
                        flush=True,
                    )
                    print(
                        "Retreat servo trim (degrees): "
                        + ", ".join(f"{name} {value:+.2f}" for name, value in zip(JOINTS, bias)),
                        flush=True,
                    )
                    return action
            else:
                progress = min(times[-1], progress + PERIOD)
                target = np.array([np.interp(progress, times, joint) for joint in route.T])
                error = target - measured
        else:
            stable_since = None

        stalled = tick - last_progress > 4

        if stalled or tick - began > max(20.0, times[-1] * 4 + 10):
            reason = "no acceptable progress for 4 seconds" if stalled else "overall retreat time budget exceeded"
            raise RuntimeError(
                f"Retreat stopped: {reason}; sideways {sideways*1000:.1f} mm "
                f"(advance limit {RETREAT_ADVANCE_XY_M*1000:g} mm), height error {height_error*1000:+.1f} mm "
                f"(limit +/-3 mm), largest joint error {np.max(abs(error)):.2f} degrees "
                f"(limit 0.5), largest servo trim {np.max(abs(bias)):.2f} degrees "
                "(cap 3)."
            )

        # Integral correction removes persistent motor following error under gravity.
        correction = np.where(abs(error) > 0.12, error, 0.0)
        bias = np.clip(bias + 1.5 * correction * PERIOD, -3.0, 3.0)

        # Use the slower release speed while the fingers are still close to the placed cube.
        cap = RELEASE_SPEED if xyz[2] - origin[2] < RELEASE_CLEARANCE_M else SPEED
        wanted = np.clip(target + bias, lower, upper)
        command += np.clip(wanted - command, -cap * PERIOD, cap * PERIOD)
        action = {f"{name}.pos": float(value) for name, value in zip(JOINTS, command)}

        if opened is not None:
            action["gripper.pos"] = opened

        robot.send_action(action)
        time.sleep(max(0.0, PERIOD - (time.monotonic() - tick)))


def wait_for_release(robot, action, opened):
    """Hold the release pose until the jaw encoder confirms opening and settles."""

    # Let the jaws and arm settle before measuring the start of the vertical retreat.
    deadline = time.monotonic() + 3.0
    stable_since = None
    previous = None

    while True:
        observation = robot.get_observation()
        actual = float(observation["gripper.pos"])
        measured = joint_vector(observation)

        if not np.isfinite(actual):
            raise RuntimeError("Invalid gripper reading after placement; retreat not started.")

        settled = previous is not None and np.max(abs(measured - previous)) < 0.2

        if actual >= opened - 0.5 and settled:
            stable_since = time.monotonic() if stable_since is None else stable_since

            if time.monotonic() - stable_since >= 0.3:
                print(f"Release confirmed: jaw {actual:.2f}, requested {opened:.2f}.", flush=True)
                return measured
        else:
            stable_since = None

        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"Release did not settle with the jaws open (measured {actual:.2f}, "
                f"requested {opened:.2f}); no retreat started."
            )

        robot.send_action(action)
        previous = measured
        time.sleep(PERIOD)


def retreat_timing(times, route, model):
    """Clear the cube gently, then resume the usual retreat speed."""

    # Slow the initial rise near the placed cube before resuming the normal retreat speed.
    heights = np.array([model.forward_kinematics(q)[2, 3] for q in route])
    peak = np.max(abs(np.diff(route, axis=0)), axis=1) / np.diff(times)
    near_cube = np.minimum(heights[:-1], heights[1:]) < heights[0] + RELEASE_CLEARANCE_M
    caps = np.where(near_cube, RELEASE_SPEED, SPEED)
    durations = np.diff(times) * np.maximum(1.0, peak / caps)
    return np.r_[0.0, np.cumsum(durations)]


def measured_retreat(measured, angles, model):
    """Ask native MoveIt to lift from the actual release location, not a stale target."""

    # Replan from the actual released pose instead of correcting sideways to the old nominal start.
    rise = float(model.forward_kinematics(angles[-1])[2, 3] - model.forward_kinematics(angles[0])[2, 3])
    payload = {"joint_names": list(JOINTS), "start_rad": np.deg2rad(measured).tolist(), "rise_m": rise}
    helper = Path(__file__).with_name("moveit_retreat.py")
    environment = os.environ.copy()
    environment.setdefault("ROS_LOG_DIR", str(Path(tempfile.gettempdir()) / "so101-retreat-ros-logs"))
    result = subprocess.run(
        [
            "/bin/zsh",
            "-c",
            "source /opt/homebrew/opt/ros2-jazzy/setup.zsh && "
            'exec /Library/Frameworks/Python.framework/Versions/3.11/bin/python3 -B "$1"',
            "so101-retreat",
            str(helper),
        ],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=90,
        env=environment,
    )

    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "Measured retreat planning failed.")

    points = json.loads(result.stdout)["points"]
    times = np.array([p["seconds"] for p in points])
    route = np.rad2deg(np.array([p["rad"] for p in points]))
    lower, upper = joint_limits(URDF)

    if (
        len(times) < 2
        or route.shape != (len(times), len(JOINTS))
        or not np.isfinite(times).all()
        or not np.isfinite(route).all()
        or abs(times[0]) > 1e-6
        or np.any(np.diff(times) <= 0)
        or np.any(route < lower)
        or np.any(route > upper)
        or np.max(abs(route[0] - measured)) > 0.1
    ):
        raise RuntimeError("Invalid measured retreat trajectory; no retreat commands sent.")

    times = retreat_timing(times, route, model)
    print(
        f"Retreat replanned from the released position: straight up {rise*1000:.1f} mm, "
        f"holding X/Y and gripper orientation; first 30 mm capped at {RELEASE_SPEED:g} degrees/sec.",
        flush=True,
    )
    return times, route


def load_plan(data, speed=SPEED):
    # Validate stage order, units, timing, limits, and joins before replay can connect to hardware.
    stages = data["stages"]

    # Validate optional prefixes and destination stages against the saved plan metadata.
    expected = ["Standoff", "Descent", "Lift"]

    if data.get("pre_rotate"):
        expected.insert(0, "OrientPickup")

    if data.get("neighbor_aware") and any(stage["stage"] == "Clearance" for stage in stages):
        expected.insert(0, "Clearance")

    if data.get("automatic_start"):
        expected.insert(0, "AutoStart")

    if data.get("destination") is not None:
        if any(stage["stage"] == "ClearancePlace" for stage in stages):
            expected.append("ClearancePlace")

        if data.get("pre_rotate"):
            expected.append("OrientPlace")

        expected += ["Transfer", "Place", "Retreat"]

    if [s["stage"] for s in stages] != expected:
        raise ValueError("Expected Standoff, Descent, and Lift stages.")

    lower, upper = joint_limits(URDF)
    previous = None

    for stage in stages:
        names = stage["joint_names"]

        if len(names) != len(JOINTS) or set(names) != set(JOINTS):
            raise ValueError("Plan joint names do not match the SO-101 arm.")

        points = stage["points"]
        times = np.array([p["seconds"] for p in points], dtype=float)
        radians = np.array([p["rad"] for p in points], dtype=float)

        if (
            len(times) < 2
            or not np.isfinite(times).all()
            or abs(times[0]) > 1e-6
            or np.any(np.diff(times) <= 0)
            or radians.shape != (len(times), len(JOINTS))
            or not np.isfinite(radians).all()
        ):
            raise ValueError(f"Invalid timing or joint positions in {stage['stage']}.")

        # Convert from ROS radians only after verifying the trajectory shape and joint names.
        angles = np.rad2deg(radians[:, [names.index(name) for name in JOINTS]])

        if np.any(angles < lower) or np.any(angles > upper):
            raise ValueError(f"Joint limits exceeded in {stage['stage']}.")

        if previous is not None and np.max(abs(angles[0] - previous)) > 0.1:
            raise ValueError(f"Discontinuous start of {stage['stage']}.")

        previous = angles[-1]

        # Stretch timing to respect the stage speed cap instead of clipping individual target positions.
        peak = np.max(abs(np.diff(angles, axis=0)) / np.diff(times)[:, None])
        cap = SPEED if stage["stage"] in ("Transfer", "Retreat") else speed
        times *= max(SPEED / cap, peak / cap)
        yield stage["stage"], times, angles


def verify_heading(robot, model, direction, action, label):
    """Wait for measured world heading before translating or descending."""

    # Use encoder-derived orientation to confirm jaw alignment at a stage boundary.
    deadline = time.monotonic() + 2.0

    while True:
        actual = model.forward_kinematics(joint_vector(robot.get_observation()))
        error = heading_error_degrees(actual[:2, 0], direction)

        if error <= MEASURED_HEADING_TOLERANCE_DEG:
            print(f"{label}: measured jaw heading error {error:.2f} degrees.", flush=True)
            return

        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"{label}: measured jaw heading error {error:.2f} degrees "
                f"exceeds {MEASURED_HEADING_TOLERANCE_DEG:g}; next movement was not started."
            )

        robot.send_action(action)
        time.sleep(PERIOD)


def execute(stages, port, robot_id, jaw=None, *, batch=False, alignment=None, speed=SPEED):
    # Track the validated trajectory while keeping gripper state and stop behavior consistent across stages.
    model = None

    if alignment or any(stage[0] in ("Retreat", "Descent", "Place") for stage in stages):
        from lerobot.model.kinematics import RobotKinematics

        model = RobotKinematics(str(URDF), target_frame_name="gripper_frame_link", joint_names=list(JOINTS))

    robot = follower(port, robot_id)
    moving = False

    # Track the commanded jaw state so it stays consistent while arm-only targets are streamed.
    jaw_target = None if stages[0][0] in ("AutoStart", "Clearance") else (jaw["open"] if jaw is not None else None)
    holding_cube = False
    completed = False

    try:
        robot.connect(calibrate=False)

        if not robot.is_calibrated:
            raise RuntimeError("Robot calibration does not match the configured ID.")

        for stage_index, (label, times, angles) in enumerate(stages):
            print(f"Starting {label}.", flush=True)

            if not batch:
                if jaw is None:
                    input(f"Clear the workspace and confirm the jaws are empty and open. Enter to start {label}: ")
                elif label == "Standoff":
                    input("Clear the arm's path and press Enter to open the gripper and approach: ")
                elif label == "Clearance":
                    input(
                        "Confirm the gripper is empty. Clear its path and press Enter to set travel height vertically: "
                    )
                elif label == "AutoStart":
                    input(
                        "Confirm the gripper is empty and clear the full arm sweep. Press Enter to move automatically to raised staging: "
                    )
                elif label == "OrientPickup":
                    input("Clear the raised gripper's sweep. Press Enter to turn BEFORE moving toward the block: ")
                elif label == "OrientPlace":
                    input("Keep the held cube clear. Press Enter to turn BEFORE moving toward the destination: ")
                elif label == "ClearancePlace":
                    input(
                        "Clear the space above the held cube. Press Enter to set travel height before moving across the board: "
                    )
                elif label == "Descent":
                    input("Verify the jaws are open and the cube is aligned. Press Enter to descend: ")
                elif label == "Transfer":
                    input("Clear the path to the destination. Press Enter to transfer the cube: ")
                elif label == "Place":
                    input(
                        "Confirm the destination support surface is aligned and clear for this cube. Press Enter to lower the cube: "
                    )
                elif label == "Retreat":
                    input(
                        "Confirm the cube is resting on the board. Press Enter to release it and retreat straight up: "
                    )
                else:
                    input("Confirm the cube is held and the lift is clear. Press Enter to lift: ")

            # Check each stage against its measured start before sending its first command.
            measured = joint_vector(robot.get_observation())
            errors = measured - angles[0]
            tolerance = START_TOLERANCE if stage_index == 0 else endpoint_tolerance(stages[stage_index - 1][0])

            if np.max(abs(errors)) > tolerance:
                details = ", ".join(f"{name}: {error:+.1f}°" for name, error in zip(JOINTS, errors))
                raise RuntimeError(f"{label} start differs from the plan by over {tolerance:g}°: {details}")

            if jaw is not None and label in ("OrientPickup", "Standoff", "Retreat"):
                moving = True
                jaw_target = jaw["open"]

                if label != "Retreat":
                    holding_cube = False

                print("Opening gripper at " + label + ".", flush=True)
                opening = {"gripper.pos": jaw_target}

                if label == "Retreat":
                    # Hold the measured release position while opening, avoiding
                    # a sideways correction back to the nominal Place endpoint.
                    opening.update({f"{name}.pos": float(value) for name, value in zip(JOINTS, measured)})

                robot.send_action(opening)

                if label == "Retreat":
                    wait_for_release(robot, opening, jaw_target)
                    holding_cube = False
                else:
                    time.sleep(0.75)

            if label == "Retreat":
                measured = joint_vector(robot.get_observation())
                times, angles = measured_retreat(measured, angles, model)

            if alignment and label in alignment and label not in ("OrientPickup", "OrientPlace"):
                held = {f"{name}.pos": float(q) for name, q in zip(JOINTS, angles[0])}

                if jaw_target is not None:
                    held["gripper.pos"] = jaw_target

                verify_heading(robot, model, alignment[label], held, f"Before {label}")

            if label == "Retreat":
                moving = True
                print(
                    f"Retreat: measured-progress vertical tracking enabled; sideways stop limit {RETREAT_XY_LIMIT_M*1000:g} mm.",
                    flush=True,
                )
                action = track_vertical_retreat(robot, times, angles, model, jaw_target)

                if alignment and label in alignment:
                    verify_heading(robot, model, alignment[label], action, label)

                print("Retreat complete.", flush=True)
                continue

            # Treat descent and placement separately so horizontal alignment finishes before lowering.
            vertical_descent = label in ("Descent", "Place")

            if vertical_descent:
                moving = True
                descent_bias, descent_command = align_before_descent(robot, angles, model, jaw_target, label)
                low, high = joint_limits(URDF)
                descent_xy = model.forward_kinematics(angles[-1])[:2, 3]

                # Match vertical replay and command slew to the requested speed.
                peak = np.max(abs(np.diff(angles, axis=0)) / np.diff(times)[:, None])
                times = times * max(1.0, peak / speed)

            count = int(np.ceil(times[-1] / PERIOD))

            for index in range(count + 1):
                tick = time.monotonic()
                at = min(index * PERIOD, times[-1])
                target = np.array([np.interp(at, times, joint) for joint in angles.T])
                measured = joint_vector(robot.get_observation())
                error = target - measured
                worst = int(np.argmax(abs(error)))

                if abs(error[worst]) > TRACK_TOLERANCE:
                    raise RuntimeError(f"{label} step {index}: {JOINTS[worst]} error {error[worst]:+.2f}°.")

                moving = True
                commanded = target

                if vertical_descent:
                    xy_error = float(np.linalg.norm(model.forward_kinematics(measured)[:2, 3] - descent_xy))

                    if xy_error > 0.010:
                        raise RuntimeError(
                            f"{label}: measured sideways deviation {xy_error*1000:.1f} mm "
                            "exceeds 10 mm; stopped the vertical descent."
                        )

                    descent_bias = np.clip(
                        descent_bias + 1.5 * np.where(abs(error) > 0.12, error, 0.0) * PERIOD, -3.0, 3.0
                    )
                    wanted = np.clip(target + descent_bias, low, high)
                    descent_command += np.clip(wanted - descent_command, -speed * PERIOD, speed * PERIOD)
                    commanded = descent_command

                action = {f"{name}.pos": float(value) for name, value in zip(JOINTS, commanded)}

                if jaw_target is not None:
                    action["gripper.pos"] = jaw_target

                robot.send_action(action)
                time.sleep(max(0.0, PERIOD - (time.monotonic() - tick)))

            # Wait for the measured endpoint before advancing or changing the gripper state.
            settle_tolerance = endpoint_tolerance(label)
            settle_seconds = 3.0 if label in LOADED_RAISED_STAGES else 2.0
            deadline = time.monotonic() + settle_seconds

            while True:
                errors = joint_vector(robot.get_observation()) - angles[-1]

                if np.max(abs(errors)) <= settle_tolerance:
                    break

                if time.monotonic() >= deadline:
                    details = ", ".join(f"{name}: {error:+.2f}°" for name, error in zip(JOINTS, errors))
                    raise RuntimeError(
                        f"{label} did not settle within {settle_tolerance:g}° "
                        f"after {settle_seconds:g} seconds. Joint errors: {details}"
                    )

                robot.send_action(action)
                time.sleep(PERIOD)

            print(f"{label} complete. Largest endpoint error {np.max(abs(errors)):.2f}°.", flush=True)

            if alignment and label in alignment:
                verify_heading(robot, model, alignment[label], action, label)

            if jaw is not None and label == "Descent":
                holding_cube = True
                jaw_target = jaw["close"]
                robot.send_action({"gripper.pos": jaw_target})
                time.sleep(0.75)

        completed = True
        print("Replay complete.")
    except (Exception, KeyboardInterrupt) as error:
        if robot.is_connected:
            detail = str(error) or type(error).__name__
            status = "Motion stopped" if moving else "Replay stopped before sending any movement commands"
            print(f"{status}: {detail}", file=sys.stderr, flush=True)

        if moving and robot.is_connected:
            hold_after_failure(robot)

        raise
    finally:
        if robot.is_connected:
            try:
                if batch and completed:
                    print("Batch move complete. Keeping torque enabled for the next move.", flush=True)
                elif holding_cube:
                    print(
                        "Cube may still be held above the board. Releasing torque also removes "
                        "the gripper holding force. Support the cube and arm first.",
                        flush=True,
                    )

                if (
                    not (batch and completed)
                    and sys.stdin.isatty()
                    and not input(
                        "Support the arm and any held cube. Press Enter to release motor torque, "
                        "or type keep to leave it enabled: "
                    ).strip()
                ):
                    release_torque(robot)
                elif not (batch and completed):
                    print("Motor torque may still be enabled.", file=sys.stderr)
            except (Exception, KeyboardInterrupt) as error:
                print(f"Torque release could not be confirmed: {error}", file=sys.stderr)
            finally:
                robot.disconnect()


def main():
    # Make trajectory validation available without execution; motor commands require the explicit flag.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--port", default="/dev/tty.usbmodem5B3E0906941")
    parser.add_argument("--robot-id", default="my_awesome_follower_arm")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--grasp", action="store_true", help="use taught jaw commands from a grasp export")
    parser.add_argument(
        "--speed",
        type=float,
        default=SPEED,
        help="Twist, approach, descent and lift joint speed cap in degrees/sec (up to 30)",
    )
    parser.add_argument(
        "--batch", action="store_true", help="execute stages continuously and retain torque on success"
    )
    args = parser.parse_args()

    try:
        if not 0 < args.speed <= 30:
            raise ValueError("--speed must be greater than 0 and at most 30°/s.")

        data = json.loads(args.plan.read_text())
        alignment = data.get("jaw_alignment", {})

        if data.get("pre_rotate"):
            required = {
                "OrientPickup",
                "Standoff",
                "Descent",
                "Lift",
            }

            if data.get("destination") is not None:
                required.update(("OrientPlace", "Transfer", "Place", "Retreat"))

            if not required <= alignment.keys():
                raise ValueError("Pre-turn plan is missing required jaw alignment targets.")

        for direction in alignment.values():
            if (
                np.shape(direction) != (2,)
                or not np.isfinite(direction).all()
                or abs(np.linalg.norm(direction) - 1) > 0.001
            ):
                raise ValueError("Jaw alignment must contain unit XY directions.")

        if data["empty_gripper"] is not (not args.grasp):
            raise ValueError("Use --grasp with --export-grasp plans and omit it with --export-empty plans.")

        jaw = None

        if args.grasp:
            jaw = {key: float(data["gripper"][key]) for key in ("open", "close")}
            jaw["close"] = cube_grasp(jaw["close"])
            jaw["open"] = cube_opening(jaw["open"], jaw["close"])

            if not 0 <= jaw["close"] < jaw["open"] <= 100:
                raise ValueError("Invalid gripper openings in the plan.")

            print(f"Taught gripper positions: open {jaw['open']:g}, grasp {jaw['close']:g}.")

        if data.get("destination") is None:
            print(f"Pickup only at ({data['cell']}). No destination was requested.")
        else:
            print(
                f"Pick ({data['cell']}) -> place ({data['destination']}), "
                f"layer {data.get('drop_layer', 0)}. "
                "Gripper stays closed through Lift, Transfer, and Place."
            )

        stages = list(load_plan(data, args.speed))

        for label, times, angles in stages:
            cap = SPEED if label in ("Transfer", "Retreat") else args.speed
            print(f"{label}: {len(times)} waypoints, {times[-1]:.1f}s at up to {cap:g}°/s.")

        print(
            "Required start (degrees): "
            + ", ".join(f"{name}={value:.2f}" for name, value in zip(JOINTS, stages[0][2][0]))
        )

        if args.execute:
            execute(stages, args.port, args.robot_id, jaw, batch=args.batch, alignment=alignment, speed=args.speed)
        else:
            print("Dry run passed. No hardware commands sent.")
    except (ImportError, OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(1, f"MoveIt replay failed: {error}\n")
    except (KeyboardInterrupt, EOFError):
        parser.exit(1, "MoveIt replay interrupted.\n")


if __name__ == "__main__":
    main()
