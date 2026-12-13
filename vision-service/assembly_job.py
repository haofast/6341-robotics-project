"""Headless camera -> ordering -> MoveIt -> replay worker for the local service.

The existing interactive robot commands remain available independently.
Wire coordinates are X=column, Y=row, Z=layer; planner coordinates are X,Y=layer,Z=row.
"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

from block_planning import plan_blocks, read_blocks, position_object, save_checkpoint
from grasp_orientation import opening_axis


# Resolve worker scripts relative to this file so launching from another directory uses the same code.
ROOT = Path(__file__).resolve().parent


def planner_blocks(wire):
    # Convert the UI row/layer convention once, before any ordering or motion calculations.
    return {
        "blocks": [
            dict(
                color=b["color"],
                posX=b["posX"],
                posY=b["posZ"],
                posZ=b["posY"],
            )
            for b in wire["blocks"]
        ]
    }


def scan(setup, output, image=None):
    import cv2
    from view_cubes import board_view, detect_cubes, annotate
    from cube_colors import load_color_profiles

    # Use saved camera geometry and color samples so planning and the execution rescan agree.
    config = json.loads((setup / "workspace.json").read_text())

    if image:
        frame = cv2.imread(str(image))

        if frame is None:
            raise ValueError(f"Cannot read camera image {image}.")
    else:
        camera = cv2.VideoCapture(
            config["cameras"]["top_down"], cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
        )

        try:
            if not camera.isOpened():
                raise RuntimeError("Cannot open overhead camera. Close other camera scripts.")

            width, height = config["board"]["top_down_frame_size_px"]
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            frame = None

            # Warm up the exposure, then detect from a single snapshot.
            for _ in range(12):
                ok, current = camera.read()

                if ok and current is not None:
                    frame = current

            if frame is None:
                raise RuntimeError("Overhead camera returned no frames.")
        finally:
            camera.release()

    output.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output / "camera.jpg"), frame)

    # Rectify and save the same snapshot used to decide the starting cube cells.
    view = board_view(frame, config)
    profile = setup / "blue_calibration.json"
    detections = detect_cubes(
        view,
        config,
        blue_profile=json.loads(profile.read_text()) if profile.exists() else None,
        color_profiles=load_color_profiles(setup),
    )
    cv2.imwrite(str(output / "detections.jpg"), annotate(view, detections, config))

    # Reject duplicate or boundary detections before committing a discrete starting configuration.
    occupied = set()
    blocks = []

    for d in detections:
        key = (d["row"], d["column"])

        if key in occupied or d["near_cell_boundary"] or d["large_region"]:
            raise ValueError(f"Ambiguous cube detection at {key}; center/separate cubes and resubmit.")

        if not (0 <= key[0] < config["board"]["rows"] and 0 <= key[1] < config["board"]["columns"]):
            raise ValueError("Detected cube is outside the calibrated board.")

        occupied.add(key)
        blocks.append(
            dict(
                color=d["color"],
                posX=key[1],
                posY=0,
                posZ=key[0],
            )
        )

    save_checkpoint(output / "detections.json", {"detections": detections})
    return {"blocks": blocks}


def visible(blocks):
    # Compare only the uppermost cube in each cell; the overhead camera cannot see hidden layers.
    top = {}

    for b in blocks["blocks"]:
        key = (b["posX"], b["posZ"])

        if key not in top or b["posY"] > top[key]["posY"]:
            top[key] = b

    return {(x, z, b["color"]) for (x, z), b in top.items()}


def run(command, log=None, env=None):
    # Keep child workers in the service process group so a stop reaches nested robot commands.
    print("Running: " + " ".join(map(str, command)), flush=True)
    process = subprocess.Popen(list(map(str, command)), stdin=subprocess.DEVNULL, env=env)

    try:
        code = process.wait()
    except BaseException:
        # The service signals the whole process group, including the replay.
        # Wait for its measured-pose hold and serial cleanup before exiting.
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            raise RuntimeError("Robot worker has not confirmed shutdown; keep the workspace clear.")

        raise

    if code:
        raise RuntimeError(f"{Path(str(command[-1])).name}: worker exited with code {code}; see job.log.")


def ros_plan(row, column, setup, targets, export):
    # Run ROS planning in its own Python environment while keeping LeRobot in the caller environment.
    command = [
        "/bin/zsh",
        "-c",
        "source /opt/homebrew/opt/ros2-jazzy/setup.zsh && exec "
        '/Library/Frameworks/Python.framework/Versions/3.11/bin/python3 -B "$@"',
        "so101-plan",
        str(ROOT / "moveit_pick.py"),
        str(row),
        str(column),
        "--plan",
        "--workspace",
        str(setup / "workspace.json"),
        "--pickup-poses",
        str(setup / "pickup_poses.json"),
        "--targets",
        str(targets),
        "--export-grasp",
        str(export),
    ]

    # Keep ROS diagnostics alongside this job rather than mixing different planning runs.
    environment = os.environ.copy()
    environment.setdefault("ROS_LOG_DIR", str(export.parent / "ros-logs"))
    run(command, env=environment)


def plan_job(job, settings):
    # Prepare every move and the final park before allowing the first physical movement.
    setup = Path(settings["setup"])

    if not settings["simulate"]:
        from park_arm import load_parking_pose

        parking = load_parking_pose(Path(settings.get("park_pose", setup / "parking_pose.json")), settings["robot_id"])
        save_checkpoint(job / "parking-pose.json", parking)

    target = planner_blocks(json.loads((job / "target.json").read_text()))
    initial = scan(setup, job, settings.get("image"))

    # Reuse hidden stack layers only when the visible top cubes still match the saved ledger.
    ledger = Path(settings["ledger"])

    if ledger.exists():
        known = json.loads(ledger.read_text())

        if known.get("status") == "confirmed" and visible(known["blocks"]) == visible(initial):
            initial = known["blocks"]
            print("Using previously confirmed hidden stack layers; visible top cubes match the new scan.", flush=True)
        elif any(b["posY"] for b in known.get("blocks", {}).get("blocks", [])):
            raise ValueError(
                "Visible board no longer matches the known stacks. Unstack cubes on the board and reset the board state before resubmitting."
            )

    board = json.loads((setup / "workspace.json").read_text())["board"]
    layers = settings["layers"]
    initial_state = read_blocks(initial, board["columns"], board["rows"], layers)
    read_blocks(target, board["columns"], board["rows"], layers)
    save_checkpoint(job / "initial.json", initial)
    save_checkpoint(job / "planner-target.json", target)
    moves = plan_blocks(initial, target, board["columns"], board["rows"], layers)

    # Persist planning progress separately from the physical board-state ledger.
    manifest = {
        "initial": initial,
        "target": target,
        "moves": moves,
        "plans": [],
        "simulation": settings["simulate"],
        "status": "planning",
    }
    save_checkpoint(job / "manifest.json", manifest)

    if settings["simulate"]:
        time.sleep(0.3)
        manifest["status"] = "ready"
        save_checkpoint(job / "manifest.json", manifest)
        print(
            f"SIMULATION: camera scan and ordering complete ({len(moves)} moves); no MoveIt or motors accessed.",
            flush=True,
        )
        return

    if moves:
        from moveit_pick import prepare
        from trace_perimeter import read_pose, JOINTS

        start = {"origin": read_pose(settings["port"], settings["robot_id"])}
        save_checkpoint(job / "start.json", start)
        state = list(initial_state)
        placed = set()

        for index, move in enumerate(moves):
            source = tuple(move["from"][k] for k in ("posX", "posY", "posZ"))
            dest = tuple(move["to"][k] for k in ("posX", "posY", "posZ"))
            occupied = {(z, x, y) for _, x, y, z in state}
            rest = occupied - {(source[2], source[0], source[1])}

            # Translate one discrete relocation into the pickup, placement, and jaw-access inputs.
            args = SimpleNamespace(
                workspace=setup / "workspace.json",
                pickup_poses=setup / "pickup_poses.json",
                corner_poses=job / "start.json",
                row=source[2],
                column=source[0],
                pick_layer=source[1],
                pick_from_placement=source in placed,
                pick_opening_axis=opening_axis((source[2], source[0]), occupied, source[1]),
                drop=[dest[2], dest[0]],
                drop_layer=dest[1],
                drop_opening_axis=opening_axis((dest[2], dest[0]), rest, dest[1]),
                drop_row_offset=None,
                drop_column_offset=None,
                drop_raise_mm=None,
                drop_row_raise_mm=None,
                lift_mm=settings.get("lift_mm", 45),
                current_start=False,
                port=settings["port"],
                robot_id=settings["robot_id"],
            )
            targets = job / f"targets-{index}.json"
            export = job / f"grasp-{index}.json"
            prepare(args, f"{source[2]},{source[0]}", targets)
            ros_plan(source[2], source[0], setup, targets, export)
            data = json.loads(export.read_text())
            last = data["stages"][-1]

            # Chain the next plan from the preceding planned endpoint without moving the arm.
            values = dict(zip(last["joint_names"], last["points"][-1]["rad"]))
            import math

            save_checkpoint(job / "start.json", {"origin": {f"{n}.pos": math.degrees(values[n]) for n in JOINTS}})
            manifest["plans"].append(export.name)
            state.remove((move["color"], *source))
            state.append((move["color"], *dest))
            placed.discard(source)
            placed.add(dest)
            save_checkpoint(job / "manifest.json", manifest)

    # Plan the final park now, so an unreachable rest cannot surprise the arm
    # after all block moves have already executed.
    if not moves:
        from trace_perimeter import read_pose

        save_checkpoint(job / "start.json", {"origin": read_pose(settings["port"], settings["robot_id"])})

    environment = os.environ.copy()
    environment.setdefault("ROS_LOG_DIR", str(job / "ros-logs"))
    run(
        [
            "/bin/zsh",
            "-c",
            "source /opt/homebrew/opt/ros2-jazzy/setup.zsh && exec "
            '/Library/Frameworks/Python.framework/Versions/3.11/bin/python3 -B "$@"',
            "so101-park-plan",
            ROOT / "moveit_park.py",
            "--start",
            job / "start.json",
            "--pose",
            job / "parking-pose.json",
            "--output",
            job / "park.json",
            "--robot-id",
            settings["robot_id"],
        ],
        env=environment,
    )
    manifest["park_plan"] = "park.json"
    manifest["status"] = "ready"
    save_checkpoint(job / "manifest.json", manifest)
    print(f"All {len(moves)} MoveIt trajectories planned. No hardware commands sent.", flush=True)


def execute_job(job, settings):
    # Consume only a ready plan whose visible starting board still matches a fresh scan.
    manifest = json.loads((job / "manifest.json").read_text())

    if manifest["status"] != "ready":
        raise ValueError("This plan is not ready or has already been consumed.")

    # Recheck the board immediately before the first motor command.
    current = scan(Path(settings["setup"]), job / "execution-scan", settings.get("image"))

    if visible(current) != visible(manifest["initial"]):
        raise ValueError("The visible board changed after planning. Resubmit the target to scan and replan.")

    ledger = Path(settings["ledger"])

    # A failed/interrupted move may have picked up a cube. Never invent a new
    # ground-layer configuration from a top view after such an interruption.
    save_checkpoint(ledger, {"status": "uncertain", "blocks": manifest["initial"], "job": str(job)})
    manifest["status"] = "executing"
    save_checkpoint(job / "manifest.json", manifest)

    # Update confirmed block positions only after the corresponding replay succeeds.
    state = list(read_blocks(manifest["initial"], layers=settings["layers"]))

    for index, move in enumerate(manifest["moves"]):
        if (job / "stop").exists():
            raise KeyboardInterrupt

        if settings["simulate"]:
            time.sleep(0.8)
        else:
            run(
                [
                    sys.executable,
                    "-B",
                    ROOT / "run_moveit_empty.py",
                    job / manifest["plans"][index],
                    "--grasp",
                    "--batch",
                    "--speed",
                    str(settings["speed"]),
                    "--port",
                    settings["port"],
                    "--robot-id",
                    settings["robot_id"],
                    "--execute",
                ]
            )

        source = tuple(move["from"][k] for k in ("posX", "posY", "posZ"))
        dest = tuple(move["to"][k] for k in ("posX", "posY", "posZ"))
        state.remove((move["color"], *source))
        state.append((move["color"], *dest))
        save_checkpoint(
            job / "execution.json",
            {
                "status": "running",
                "completed_moves": index + 1,
                "blocks": {"blocks": [dict(color=b[0], **position_object(b[1:])) for b in state]},
            },
        )

    save_checkpoint(ledger, {"status": "confirmed", "blocks": manifest["target"], "job": str(job)})

    if not settings["simulate"]:
        if (job / "stop").exists():
            raise KeyboardInterrupt

        if not manifest.get("park_plan"):
            raise ValueError("This saved job has no supported parking plan. Resubmit the target to replan.")

        manifest["status"] = "parking"
        save_checkpoint(job / "manifest.json", manifest)
        print("All blocks placed. Parking the empty arm before automatic torque release.", flush=True)
        run(
            [
                sys.executable,
                "-B",
                ROOT / "park_arm.py",
                "--execute-plan",
                job / manifest["park_plan"],
                "--port",
                settings["port"],
                "--robot-id",
                settings["robot_id"],
            ]
        )

    manifest["status"] = "completed"
    save_checkpoint(job / "manifest.json", manifest)
    print(
        (
            "SIMULATION completed; no motors accessed."
            if settings["simulate"]
            else "All moves completed. Arm parked at the supported rest and motor torque disabled."
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "execute"))
    parser.add_argument("job", type=Path)
    args = parser.parse_args()

    try:
        settings = json.loads((args.job / "settings.json").read_text())

        if args.mode == "plan":
            ledger = Path(settings["ledger"])

            if ledger.exists() and json.loads(ledger.read_text()).get("status") == "uncertain":
                raise ValueError(
                    "Board state is uncertain after a stopped/failed move. Reconcile and reset the physical board before scanning again."
                )

            plan_job(args.job, settings)
        else:
            execute_job(args.job, settings)
    except (Exception, KeyboardInterrupt) as error:
        print(f'Assembly {args.mode} stopped: {str(error) or "stop requested"}', file=sys.stderr, flush=True)
        sys.exit(1)
