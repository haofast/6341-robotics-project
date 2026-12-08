#!/usr/bin/env python3
"""Visit taught pickup poses plus saved cell corrections for a visual check.

Also check the perpendicular board-aligned jaw orientation after lifting clear.
Remove cubes for this test. A dry run never opens the camera or USB.
"""

import argparse
import copy
from contextlib import redirect_stdout, suppress
import io
import json
from pathlib import Path
import sys
import time

import numpy as np

from moveit_pick import ROOT, URDF
from pick_block import plan_pick
from cell_corrections import corrected_pose, load_corrections
from gripper_settings import cube_grasp
from grasp_orientation import (calibrated_board, jaw_directions, heading_error_degrees,
                               orient_grasp, placement_center_offset, grasp_flex_adjustment, grasp_shoulder_adjustment,
                               grasp_downward_required, grasp_position_adjustment, select_axis_grasp)
from trace_perimeter import (JOINTS, follower, hold_after_failure, joint_limits,
                             joint_vector, plan_origin_move, release_torque)

PERIOD = .04


def prepare_cells(config, poses, model, limits, row=None, cell=None, clearance=40, corrections=None,
                  check_turn=False, center_offset=None, flex_adjustment=None, shoulder_adjustment=None,
                  downward_required=None, position_adjustment=None):
    board = config["board"]
    cells = [(r, c) for r in range(board["rows"]) for c in range(board["columns"])
             if (row is None or row == r) and (cell is None or tuple(cell) == (r, c))]
    if not cells:
        raise ValueError("The selected row/cell is outside the saved board.")
    plans = []
    for r, c in cells:
        key = f"{r},{c}"
        if key not in poses:
            raise ValueError(f"Cell ({key}) has no taught grasp. Reteach it before checking.")
        selected = corrected_pose((r, c), poses[key], poses, board, model, limits, corrections or {})
        variants = [("taught angle", selected)]
        if check_turn:
            directions = jaw_directions(poses, board, model)
            heading = model.forward_kinematics(joint_vector(selected["grasp"]))[:2, 0]
            closest = min(directions, key=lambda axis: heading_error_degrees(heading, directions[axis]))
            perpendicular = "rows" if closest == "columns" else "columns"
            turned = orient_grasp(select_axis_grasp(selected, perpendicular), (r, c), perpendicular, poses, board, model, limits,
                                  center_offset_m=center_offset((r, c)) if callable(center_offset) else center_offset,
                                  wrist_flex_offset_deg=flex_adjustment((r,c),perpendicular) if flex_adjustment else 0.,
                                  shoulder_lift_offset_deg=shoulder_adjustment((r,c),perpendicular) if shoulder_adjustment else 0.,
                                  point_down=downward_required((r,c),perpendicular) if downward_required else False,
                                  position_offset_m=position_adjustment((r,c),perpendicular) if position_adjustment else None)
            variants.append((f"90-degree check: jaws along board {perpendicular}", turned))
        for description, variant in variants:
            if "gripper_open" not in variant:
                variant["gripper_open"] = variant["hover"]["gripper.pos"]
            variant["lift_mm"] = clearance
            with redirect_stdout(io.StringIO()):
                hover, opened, closed, down, up = plan_pick(variant, model, limits)
            grasp = joint_vector(variant["grasp"])
            if not np.allclose(down[-1][2], grasp, atol=1e-8):
                raise ValueError(f"Descent does not finish at the exact taught joints for ({key}).")
            plans.append({"cell": (r, c), "description": description,
                          "hover": hover, "grasp": grasp, "open": opened, "close": cube_grasp(closed),
                          "down": np.array([hover, *(point[2] for point in down)]),
                          "up": np.array([grasp, *(point[2] for point in up)])})
            if len(plans) > 1:
                # Preflight the raised turn/transfer before connecting to hardware.
                route = plan_origin_move(plans[-2]["hover"], hover, model, limits, label=f"cell ({key}) hover")
                if plans[-2]["cell"] == (r, c):
                    floor = min(model.forward_kinematics(q)[2, 3] for q in (plans[-2]["hover"], hover))-.003
                    samples = smooth_samples([plans[-2]["hover"], *(p[2] for p in route)], 10)
                    if any(model.forward_kinematics(q)[2, 3] < floor for q in samples):
                        raise ValueError(f"Cell ({key}): wrist turn dips below hover. Increase --clearance-mm.")
    return plans


def smooth_samples(knots, speed, period=PERIOD):
    """Resample a whole leg at a steady rate, easing only its two endpoints."""
    knots = np.asarray(knots, dtype=float)
    if knots.ndim != 2 or len(knots) < 1 or knots.shape[1] != len(JOINTS) or not np.isfinite(knots).all():
        raise ValueError("Invalid joint path.")
    if not np.isfinite(speed) or not 0 < speed <= 30:
        raise ValueError("Speed must be in (0, 30] degrees/sec.")
    lengths = np.max(abs(np.diff(knots, axis=0)), axis=1)
    keep = np.r_[True, lengths > 1e-9]
    knots = knots[keep]
    if len(knots) == 1:
        yield knots[0]
        return
    lengths = np.max(abs(np.diff(knots, axis=0)), axis=1)
    distance = np.r_[0., np.cumsum(lengths)]
    duration = max(.9, 1.875 * distance[-1] / speed)
    steps = max(1, int(np.ceil(duration / period)))
    for i in range(steps + 1):
        t = i / steps
        fraction = t*t*t * (10 + t * (-15 + 6*t))
        yield np.array([np.interp(fraction * distance[-1], distance, knots[:, j])
                        for j in range(len(JOINTS))])


class Preview:
    def __init__(self, workspace, enabled):
        self.camera = None
        self.cv2 = None
        self.window = "Check taught cells - Enter continues, Q stops"
        if enabled:
            import cv2
            from check_grid import load_workspace
            self.cv2 = cv2
            self.saved = load_workspace(workspace)
            index = self.saved[4]
            self.camera = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY)
            if not self.camera.isOpened():
                self.close()
                raise RuntimeError(f"Cannot open camera {index}. Close other camera scripts or use --no-camera.")
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.saved[2][0])
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.saved[2][1])
            cv2.namedWindow(self.window, cv2.WINDOW_AUTOSIZE)

    def poll(self):
        if self.camera is not None:
            key = self.cv2.waitKey(1) & 0xFF
            if key in (27, ord('q'), ord('Q')) or self.cv2.getWindowProperty(self.window, self.cv2.WND_PROP_VISIBLE) < 1:
                raise KeyboardInterrupt

    def pause(self, prompt, cell):
        print(prompt, flush=True)
        if self.camera is None:
            if input("Enter continues; Q stops: ").strip().lower() == "q":
                raise KeyboardInterrupt
            return
        from check_grid import render
        cv2 = self.cv2
        while True:
            ok, frame = self.camera.read()
            if not ok or frame is None:
                raise RuntimeError("Camera stopped providing frames.")
            view, _, transform = render(frame, self.saved, True, cv2, np)
            r, c = cell
            polygon = np.float32([[[c, r], [c+1, r], [c+1, r+1], [c, r+1]]])
            polygon = cv2.perspectiveTransform(polygon, transform).round().astype(np.int32)
            cv2.polylines(view, polygon, True, (0, 255, 0), 3)
            view = cv2.copyMakeBorder(view, 0, 40, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(view, f"Cell ({r},{c}) | Enter continues | Q stops", (8, view.shape[0]-14),
                        cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(self.window, view)
            key = cv2.waitKey(25) & 0xFF
            if key in (10, 13):
                return
            if key in (27, ord('q'), ord('Q')) or cv2.getWindowProperty(self.window, cv2.WND_PROP_VISIBLE) < 1:
                raise KeyboardInterrupt

    def close(self):
        if self.camera is not None:
            self.camera.release()
        if self.cv2 is not None:
            with suppress(self.cv2.error):
                self.cv2.destroyWindow(self.window)


def move(robot, knots, opened, args, preview):
    action = None
    for target in smooth_samples(knots, args.speed):
        tick = time.monotonic()
        measured = joint_vector(robot.get_observation())
        error = target - measured
        if np.max(abs(error)) > 8:
            worst = int(np.argmax(abs(error)))
            raise RuntimeError(f"{JOINTS[worst]} is {error[worst]:+.1f} degrees behind the command (limit 8).")
        action = {f"{n}.pos": float(q) for n, q in zip(JOINTS, target)}
        action["gripper.pos"] = opened
        robot.send_action(action)
        preview.poll()
        time.sleep(max(0., PERIOD - (time.monotonic() - tick)))
    deadline = time.monotonic() + 2
    while True:
        measured = joint_vector(robot.get_observation())
        if np.max(abs(measured - target)) <= 4:
            return measured
        if time.monotonic() >= deadline:
            raise RuntimeError("Endpoint did not settle within 4 degrees after 2 seconds.")
        robot.send_action(action)
        preview.poll()
        time.sleep(PERIOD)


def execute(plans, args, model, limits):
    robot, preview = None, None
    grasp_test=getattr(args,'grasp_test',False)
    holding_cube=False
    try:
        preview = Preview(args.setup / "workspace.json", not args.no_camera)
        instruction=(f"Place ONE 1-inch cube centered in cell {plans[0]['cell']}; remove all other cubes. "
                     if grasp_test else "Remove all cubes. ")
        preview.pause(instruction+"Close teleop and clear the unloaded arm's full sweep. Press Enter to start.",
                      plans[0]["cell"])
        robot = follower(args.port, args.robot_id)
        robot.connect(calibrate=False)
        if not robot.is_calibrated:
            raise ValueError("Robot calibration does not match the configured ID.")
        for index, plan in enumerate(plans):
            cell = plan["cell"]
            print(f"Cell {cell}: {plan.get('description', 'taught angle')}.", flush=True)
            current = joint_vector(robot.get_observation())
            route = plan_origin_move(current, plan["hover"], model, limits, label=f"cell {cell} hover")
            move(robot, [current, *(point[2] for point in route)], plan["open"], args, preview)
            preview.pause(f"{index+1}/{len(plans)}: at hover for cell {cell}, "
                          f"{plan.get('description', 'taught angle')}. Press Enter to lower.", cell)
            # Start from the measured hover to avoid a tracking jump after settling.
            current = joint_vector(robot.get_observation())
            measured = move(robot, [current, *plan["down"][1:]], plan["open"], args, preview)
            print(f"Commanded taught pickup pose for {cell}. Measured joint differences:", flush=True)
            for name, difference in zip(JOINTS, measured - plan["grasp"]):
                print(f"  {name}: {difference:+.2f} degrees")
            actual=model.forward_kinematics(measured)
            tilt=float(np.rad2deg(np.arccos(np.clip(-actual[2,2],-1,1))))
            print(f"Encoder-based tool tilt from straight down: {tilt:.2f} degrees.",flush=True)
            if grasp_test:
                preview.pause(f"Inspect the rotated gripper around the cube at {cell}. "
                              "Press Enter to close the gripper; Q cancels.",cell)
                hold={f'{n}.pos':float(v) for n,v in zip(JOINTS,joint_vector(robot.get_observation()))}
                hold['gripper.pos']=plan['close']
                holding_cube=True
                robot.send_action(hold)
                time.sleep(.75)
                print(f"Grasp target: {plan['close']:.2f} calibrated units (same tightening as production).",flush=True)
                preview.pause("Visually confirm the cube is held and clear to lift. Press Enter to lift.",cell)
                loaded=copy.copy(args);loaded.speed=min(args.speed,5.)
                current=joint_vector(robot.get_observation())
                move(robot,[current,*plan['up'][1:]],plan['close'],loaded,preview)
                preview.pause("Inspect the lifted cube. Press Enter to lower it back into the SAME cell.",cell)
                current=joint_vector(robot.get_observation())
                move(robot,[current,*plan['down'][1:]],plan['close'],loaded,preview)
                preview.pause("Confirm the cube is resting on the board. Press Enter to open the gripper.",cell)
                hold={f'{n}.pos':float(v) for n,v in zip(JOINTS,joint_vector(robot.get_observation()))}
                hold['gripper.pos']=plan['open']
                robot.send_action(hold)
                from run_moveit_empty import wait_for_release
                wait_for_release(robot,hold,plan['open'])
                holding_cube=False
                preview.pause("Cube released. Press Enter to lift the empty gripper away.",cell)
                current=joint_vector(robot.get_observation())
                move(robot,[current,*plan['up'][1:]],plan['open'],loaded,preview)
                continue
            preview.pause(f"Inspect cell {cell}: compare the gripper with the highlighted center. "
                          "Press Enter to lift and continue.", cell)
            current = joint_vector(robot.get_observation())
            move(robot, [current, *plan["up"][1:]], plan["open"], args, preview)
        print("All selected taught cells checked. Arm is at the last cell's hover.")
    except (Exception, KeyboardInterrupt):
        if robot is not None and robot.is_connected:
            hold_after_failure(robot)
        raise
    finally:
        if preview is not None:
            preview.close()
        if robot is not None and robot.is_connected:
            try:
                if sys.stdin.isatty() and not input(
                        ("Support the arm AND any held cube. " if holding_cube else "Support the arm. ")+
                        "Press Enter to release torque, or type keep to leave it enabled: ").strip():
                    release_torque(robot)
                else:
                    print("Torque left enabled.", flush=True)
            finally:
                robot.disconnect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", type=Path, default=ROOT / "setup-data/3x6-full")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--row", type=int, help="check only one zero-based row")
    selection.add_argument("--cell", nargs=2, type=int, metavar=("ROW", "COLUMN"))
    parser.add_argument("--speed", type=float, default=15, help="joint speed cap in degrees/sec (maximum 30)")
    parser.add_argument("--clearance-mm", type=float, default=40)
    parser.add_argument("--no-camera", action="store_true", help="use terminal prompts without the camera overlay")
    parser.add_argument("--raw-poses", action="store_true", help="ignore cell corrections and check original taught poses")
    parser.add_argument("--taught-angle-only", action="store_true", help="skip the additional 90-degree board-aligned check")
    parser.add_argument("--placement-center-check", action="store_true",
                        help="also apply the estimated placement-only center offset during the rotated check")
    parser.add_argument("--grasp-test",action="store_true",
                        help="test only the rotated angle: grip one cube, lift, lower and release in the same cell; requires --cell")
    parser.add_argument("--execute", action="store_true", help="move the arm; otherwise only validate saved poses")
    parser.add_argument("--port", default="/dev/tty.usbmodem5B3E0906941")
    parser.add_argument("--robot-id", default="my_awesome_follower_arm")
    args = parser.parse_args()
    if args.grasp_test and (args.cell is None or args.taught_angle_only):
        parser.error('--grasp-test requires --cell ROW COLUMN and the rotated angle check')
    try:
        if not np.isfinite(args.speed) or not 0 < args.speed <= 30:
            raise ValueError("--speed must be in (0, 30] degrees/sec.")
        if not np.isfinite(args.clearance_mm) or args.clearance_mm < 5:
            raise ValueError("--clearance-mm must be finite and at least 5.")
        from lerobot.model.kinematics import RobotKinematics
        config = json.loads((args.setup / "workspace.json").read_text())
        config["board"] = calibrated_board(config["board"], args.setup)
        poses = json.loads((args.setup / "pickup_poses.json").read_text())
        limits = joint_limits(URDF)
        model = RobotKinematics(str(URDF), target_frame_name="gripper_frame_link", joint_names=list(JOINTS))
        corrections = {} if args.raw_poses else load_corrections(args.setup)
        plans = prepare_cells(config, poses, model, limits, args.row, args.cell, args.clearance_mm, corrections,
                              check_turn=not args.taught_angle_only,
                              center_offset=(lambda cell: placement_center_offset(args.setup, cell))
                              if args.placement_center_check else None,
                              flex_adjustment=lambda cell,axis:grasp_flex_adjustment(args.setup,cell,axis),
                              shoulder_adjustment=lambda cell,axis:grasp_shoulder_adjustment(args.setup,cell,axis),
                              downward_required=lambda cell,axis:grasp_downward_required(args.setup,cell,axis),
                              position_adjustment=lambda cell,axis:grasp_position_adjustment(args.setup,cell,axis,
                                                                                             poses,config['board'],model))
        if args.grasp_test:
            plans=[plan for plan in plans if plan['description'].startswith('90-degree check:')]
        print(f"Validated {len(plans)} angle checks in row order, at up to {args.speed:g} degrees/sec.")
        print("Visit order: " + " -> ".join(str(p["cell"]) for p in plans))
        print(("Grasp test: close, lift, lower, release in the same cell. " if args.grasp_test else
               "The gripper stays open. ")+"Turns finish at hover before descent. Stacking offsets are excluded.")
        has_shoulder_trim=not args.taught_angle_only and any(
            grasp_shoulder_adjustment(args.setup,plan['cell'],axis)
            for plan in plans for axis in ('rows','columns'))
        print("Rotated check: " + ("direct shoulder trim intentionally repositions the grasp." if has_shoulder_trim else
                                  "estimated placement-center compensation enabled." if args.placement_center_check else
                                  "orientation-specific grasp calibration applied; placement-only compensation excluded."))
        if args.execute:
            execute(plans, args, model, limits)
        else:
            print("Dry run passed. No camera or hardware accessed. Add --execute to visit the cells.")
    except (OSError, ImportError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.exit(1, f"Taught-cell check stopped: {error}\n")
    except (KeyboardInterrupt, EOFError):
        parser.exit(130, "Taught-cell check cancelled.\n")


if __name__ == "__main__":
    main()
