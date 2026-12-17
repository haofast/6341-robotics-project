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
    return LOADED_ENDPOINT_TOLERANCE if label in LOADED_RAISED_STAGES else ENDPOINT_TOLERANCE


def retreat_can_advance(error, sideways, height_error):
    return np.max(abs(error)) <= 0.5 and sideways <= RETREAT_ADVANCE_XY_M and abs(height_error) <= 0.003


def align_before_descent(robot, route, model, opened, label):
    hover = model.forward_kinematics(route[0])
    bottom = model.forward_kinematics(route[-1])[:3, 3]

    if np.linalg.norm(hover[:2, 3] - bottom[:2]) > 0.002 or hover[2, 3] - bottom[2] < 0.005:
        raise RuntimeError(f'{label}: hover must be above the cube')

    low, high = joint_limits(URDF)

    bias = np.zeros(len(JOINTS))
    command = joint_vector(robot.get_observation())
    target = route[0]
    deadline = time.monotonic() + 6.0
    stable_since = None
    previous = None
    print(f'{label}: aligning above the cube', flush=True)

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
                    f'{label}: aligned; lowering now',
                    flush=True,
                )
                return bias, command
        else:
            stable_since = None

        if tick >= deadline:
            raise RuntimeError(
                f'{label}: cannot align above the cube'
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
    lower, upper = joint_limits(URDF)
    origin = model.forward_kinematics(route[0])[:3, 3]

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
                f'Upward drift {sideways * 1000:.1f}mm; limit {RETREAT_XY_LIMIT_M * 1000:g}mm'
            )

        target = np.array([np.interp(progress, times, joint) for joint in route.T])
        error = target - measured
        desired = model.forward_kinematics(target)[:3, 3]
        height_error = float(xyz[2] - desired[2])

        on_path = retreat_can_advance(error, sideways, height_error)

        if on_path:
            last_progress = tick

            if progress >= times[-1]:
                stable_since = tick if stable_since is None else stable_since

                if tick - stable_since >= 0.3:
                    print(
                        f'Upward drift: peak {peak * 1000:.1f}mm, final {sideways * 1000:.1f}mm',
                        flush=True,
                    )
                    print(
                        "Motor adjustment: "
                        + ", ".join(f"{name}={value:+.2f}" for name, value in zip(JOINTS, bias)),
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
            reason = "no progress" if stalled else " retreat time exceeded"
            raise RuntimeError(
                f"Upward move stopped: {' '.join(str(reason).split()[:7]).rstrip('.')}"
            )

        correction = np.where(abs(error) > 0.12, error, 0.0)
        bias = np.clip(bias + 1.5 * correction * PERIOD, -3.0, 3.0)

        cap = RELEASE_SPEED if xyz[2] - origin[2] < RELEASE_CLEARANCE_M else SPEED
        wanted = np.clip(target + bias, lower, upper)
        command += np.clip(wanted - command, -cap * PERIOD, cap * PERIOD)
        action = {f"{name}.pos": float(value) for name, value in zip(JOINTS, command)}

        if opened is not None:
            action["gripper.pos"] = opened

        robot.send_action(action)
        time.sleep(max(0.0, PERIOD - (time.monotonic() - tick)))


def wait_for_release(robot, action, opened):
    deadline = time.monotonic() + 3.0
    stable_since = None
    previous = None

    while True:
        observation = robot.get_observation()
        actual = float(observation["gripper.pos"])
        measured = joint_vector(observation)

        if not np.isfinite(actual):
            raise RuntimeError("upward move stopped")

        settled = previous is not None and np.max(abs(measured - previous)) < 0.2

        if actual >= opened - 0.5 and settled:
            stable_since = time.monotonic() if stable_since is None else stable_since

            if time.monotonic() - stable_since >= 0.3:
                print(f'Jaws open: {actual:.2f}; target {opened:.2f}', flush=True)
                return measured
        else:
            stable_since = None

        if time.monotonic() >= deadline:
            raise RuntimeError(
                "upward move stopped"
            )

        robot.send_action(action)
        previous = measured
        time.sleep(PERIOD)


def retreat_timing(times, route, model):
    heights = np.array([model.forward_kinematics(q)[2, 3] for q in route])
    peak = np.max(abs(np.diff(route, axis=0)), axis=1) / np.diff(times)
    near_cube = np.minimum(heights[:-1], heights[1:]) < heights[0] + RELEASE_CLEARANCE_M
    caps = np.where(near_cube, RELEASE_SPEED, SPEED)
    durations = np.diff(times) * np.maximum(1.0, peak / caps)
    return np.r_[0.0, np.cumsum(durations)]


def measured_retreat(measured, angles, model):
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
        raise RuntimeError(" ".join(result.stderr.split()[:10]).rstrip(".") or "Cannot plan upward movement")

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
        raise RuntimeError("Invalid upward path")

    times = retreat_timing(times, route, model)
    print(
        f'Moving up {rise * 1000:.1f}mm from the release position',
        flush=True,
    )
    return times, route


def load_plan(data, speed=SPEED):
    stages = data["stages"]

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
        raise ValueError("Missing approach, lowering, or lift steps")

    lower, upper = joint_limits(URDF)
    previous = None

    for stage in stages:
        names = stage["joint_names"]

        if len(names) != len(JOINTS) or set(names) != set(JOINTS):
            raise ValueError("Plan needs the five arm motors")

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
            raise ValueError(f"Invalid timing or angles in {stage['stage']}")

        angles = np.rad2deg(radians[:, [names.index(name) for name in JOINTS]])

        if np.any(angles < lower) or np.any(angles > upper):
            raise ValueError(f"{stage['stage']}: motor limits exceeded")

        if previous is not None and np.max(abs(angles[0] - previous)) > 0.1:
            raise ValueError(f"{stage['stage']}: starting angles do not match")

        previous = angles[-1]

        peak = np.max(abs(np.diff(angles, axis=0)) / np.diff(times)[:, None])
        cap = SPEED if stage["stage"] in ("Transfer", "Retreat") else speed
        times *= max(SPEED / cap, peak / cap)
        yield stage["stage"], times, angles


def verify_heading(robot, model, direction, action, label):
    deadline = time.monotonic() + 2.0

    while True:
        actual = model.forward_kinematics(joint_vector(robot.get_observation()))
        error = heading_error_degrees(actual[:2, 0], direction)

        if error <= MEASURED_HEADING_TOLERANCE_DEG:
            print(f'{label}: jaw angle error {error:.2f} degrees', flush=True)
            return

        if time.monotonic() >= deadline:
            raise RuntimeError(
                f'{label}: jaw angle error {error:.2f}°; movement stopped'
            )

        robot.send_action(action)
        time.sleep(PERIOD)


def execute(stages, port, robot_id, jaw=None, *, batch=False, alignment=None, speed=SPEED):
    model = None

    if alignment or any(stage[0] in ("Retreat", "Descent", "Place") for stage in stages):
        from lerobot.model.kinematics import RobotKinematics

        model = RobotKinematics(str(URDF), target_frame_name="gripper_frame_link", joint_names=list(JOINTS))

    robot = follower(port, robot_id)
    moving = False

    jaw_target = None if stages[0][0] in ("AutoStart", "Clearance") else (jaw["open"] if jaw is not None else None)
    holding_cube = False
    completed = False

    try:
        robot.connect(calibrate=False)

        if not robot.is_calibrated:
            raise RuntimeError("Robot setup does not match this arm")

        for stage_index, (label, times, angles) in enumerate(stages):
            print(f"Starting {label}", flush=True)

            if not batch:
                if jaw is None:
                    input(f'Jaws empty and path clear? Enter starts {label}: ')
                elif label == "Standoff":
                    input("Clear the path; Enter opens jaws and approaches: ")
                elif label == "Clearance":
                    input(
                        "Jaws empty and path clear? Enter raises the arm: "
                    )
                elif label == "AutoStart":
                    input(
                        "Jaws empty and path clear? Enter starts the arm: "
                    )
                elif label == "OrientPickup":
                    input("Clear the jaws; Enter turns them before approaching: ")
                elif label == "OrientPlace":
                    input("Keep cube clear; Enter turns the jaws: ")
                elif label == "ClearancePlace":
                    input(
                        "Clear above the cube; Enter sets travel height: "
                    )
                elif label == "Descent":
                    input("Jaws open and cube aligned? Enter lowers: ")
                elif label == "Transfer":
                    input("Clear the destination path; Enter moves the cube: ")
                elif label == "Place":
                    input(
                        "Destination clear and supported? Enter lowers the cube: "
                    )
                elif label == "Retreat":
                    input(
                        "Cube resting on board? Enter releases and raises jaws: "
                    )
                else:
                    input("Cube held and path clear? Enter lifts: ")

            measured = joint_vector(robot.get_observation())
            errors = measured - angles[0]
            tolerance = START_TOLERANCE if stage_index == 0 else endpoint_tolerance(stages[stage_index - 1][0])

            if np.max(abs(errors)) > tolerance:
                details = ", ".join(f"{name}: {error:+.1f}°" for name, error in zip(JOINTS, errors))
                raise RuntimeError(f'{label}: starting angles differ by over {tolerance:g}°')

            if jaw is not None and label in ("OrientPickup", "Standoff", "Retreat"):
                moving = True
                jaw_target = jaw["open"]

                if label != "Retreat":
                    holding_cube = False

                print(f'Opening jaws for {label}', flush=True)
                opening = {"gripper.pos": jaw_target}

                if label == "Retreat":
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
                    "Moving straight up after release",
                    flush=True,
                )
                action = track_vertical_retreat(robot, times, angles, model, jaw_target)

                if alignment and label in alignment:
                    verify_heading(robot, model, alignment[label], action, label)

                print("Upward move complete", flush=True)
                continue

            vertical_descent = label in ("Descent", "Place")

            if vertical_descent:
                moving = True
                descent_bias, descent_command = align_before_descent(robot, angles, model, jaw_target, label)
                low, high = joint_limits(URDF)
                descent_xy = model.forward_kinematics(angles[-1])[:2, 3]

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
                    raise RuntimeError(f"{label} step {index}: {JOINTS[worst]} error {error[worst]:+.2f}°")

                moving = True
                commanded = target

                if vertical_descent:
                    xy_error = float(np.linalg.norm(model.forward_kinematics(measured)[:2, 3] - descent_xy))

                    if xy_error > 0.010:
                        raise RuntimeError(
                            f'{label}: sideways drift exceeds 10 mm'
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
                        f'{label}: motors did not settle within {settle_tolerance:g}°'
                    )

                robot.send_action(action)
                time.sleep(PERIOD)

            print(f'{label} complete; motor error {np.max(abs(errors)):.2f}°', flush=True)

            if alignment and label in alignment:
                verify_heading(robot, model, alignment[label], action, label)

            if jaw is not None and label == "Descent":
                holding_cube = True
                jaw_target = jaw["close"]
                robot.send_action({"gripper.pos": jaw_target})
                time.sleep(0.75)

        completed = True
        print("Move complete")
    except (Exception, KeyboardInterrupt) as error:
        if robot.is_connected:
            detail = str(error) or type(error).__name__
            status = "Motion stopped" if moving else "Motion stopped"
            print(f"{status}: {' '.join(str(detail).split()[:8]).rstrip('.')}", file=sys.stderr, flush=True)

        if moving and robot.is_connected:
            hold_after_failure(robot)

        raise
    finally:
        if robot.is_connected:
            try:
                if batch and completed:
                    print("Move complete; motor power stays on", flush=True)
                elif holding_cube:
                    print(
                        "Support the arm and cube before releasing motor power",
                        flush=True,
                    )

                if (
                    not (batch and completed)
                    and sys.stdin.isatty()
                    and not input(
                        "Support arm and cube; Enter releases power, keep cancels: "
                    ).strip()
                ):
                    release_torque(robot)
                elif not (batch and completed):
                    print("Motor power may still be on", file=sys.stderr)
            except (Exception, KeyboardInterrupt) as error:
                print(f"Cannot confirm motor power is off: {' '.join(str(error).split()[:4]).rstrip('.')}", file=sys.stderr)
            finally:
                robot.disconnect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--port", default="/dev/tty.usbmodem5B3E0906941")
    parser.add_argument("--robot-id", default="my_awesome_follower_arm")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--grasp", action="store_true", help="Use the saved jaw commands")
    parser.add_argument(
        "--speed",
        type=float,
        default=SPEED,
        help="Motor speed limit, up to 30 degrees/second",
    )
    parser.add_argument(
        "--batch", action="store_true", help="Run all steps and keep motor power on"
    )
    args = parser.parse_args()

    try:
        if not 0 < args.speed <= 30:
            raise ValueError("Speed must be above zero, up to 30 degrees/second")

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
                raise ValueError("Plan is missing jaw directions")

        for direction in alignment.values():
            if (
                np.shape(direction) != (2,)
                or not np.isfinite(direction).all()
                or abs(np.linalg.norm(direction) - 1) > 0.001
            ):
                raise ValueError("Jaw directions need valid horizontal unit vectors")

        if data["empty_gripper"] is not (not args.grasp):
            raise ValueError("Use --grasp only with --export-grasp plans")

        jaw = None

        if args.grasp:
            jaw = {key: float(data["gripper"][key]) for key in ("open", "close")}
            jaw["close"] = cube_grasp(jaw["close"])
            jaw["open"] = cube_opening(jaw["open"], jaw["close"])

            if not 0 <= jaw["close"] < jaw["open"] <= 100:
                raise ValueError("Invalid jaw openings in the plan")

            print(f"Jaw positions: open {jaw['open']:g}, grip {jaw['close']:g}")

        if data.get("destination") is None:
            print(f"Pickup only at ({data['cell']})")
        else:
            print(
                f"Pick ({data['cell']}), place ({data['destination']}), layer {data.get('drop_layer', 0)}"
            )

        stages = list(load_plan(data, args.speed))

        for label, times, angles in stages:
            cap = SPEED if label in ("Transfer", "Retreat") else args.speed
            print(f'{label}: {len(times)} steps, {times[-1]:.1f}s, up to {cap:g}°/s')

        print(
            "Start angles: "
            + ", ".join(f"{name}={value:.2f}" for name, value in zip(JOINTS, stages[0][2][0]))
        )

        if args.execute:
            execute(stages, args.port, args.robot_id, jaw, batch=args.batch, alignment=alignment, speed=args.speed)
        else:
            print("Plan checked; no movement sent")
    except (ImportError, OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(1, f"MoveIt replay failed: {' '.join(str(error).split()[:7]).rstrip('.')}\n")
    except (KeyboardInterrupt, EOFError):
        parser.exit(1, "Move stopped\n")


if __name__ == "__main__":
    main()
