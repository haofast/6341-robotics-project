#!/usr/bin/env python3
import argparse
from contextlib import suppress
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import cv2

from view_cubes import ROOT, annotate, board_view, detect_cubes
from grasp_orientation import opening_axis


def destination_layer(detections, row, column, requested=None):
    occupants = [d for d in detections if (d["row"], d["column"]) == (row, column)]

    if len(occupants) > 1 or any(d["near_cell_boundary"] or d["large_region"] for d in occupants):
        raise ValueError("Center the support cube and check the camera")

    occupied = bool(occupants)

    if requested == 0 and occupied:
        raise ValueError("Destination occupied; choose another cell or stack layer")

    if requested and not occupied:
        raise ValueError("No support cube at the destination")

    return int(occupied) if requested is None else requested


def locate(args, config):
    from cube_colors import load_color_profiles

    color_profiles = load_color_profiles(args.setup)
    profile_path = args.setup / "blue_calibration.json"
    profile = json.loads(profile_path.read_text()) if profile_path.exists() else None
    camera_index = config["cameras"]["top_down"]
    camera = cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY)
    window = "Confirm the cube"

    pending = None
    since = time.monotonic()

    try:
        if not camera.isOpened():
            raise RuntimeError(f'Cannot open camera {camera_index}')

        width, height = config["board"]["top_down_frame_size_px"]
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        print(
            "Move arm aside; Enter confirms the cube, Q cancels",
            flush=True,
        )
        status = None

        while True:
            ok, frame = camera.read()

            if not ok or frame is None:
                raise RuntimeError("Camera stopped sending images")

            view = board_view(frame, config)
            detections = detect_cubes(view, config, blue_profile=profile, color_profiles=color_profiles)
            matches = [d for d in detections if d["color"] == args.color]
            candidate = matches[0] if len(matches) == 1 else None
            reason = f'Expected one {args.color} cube; found {len(matches)}'
            signature = None

            if candidate is not None:
                source = (candidate["row"], candidate["column"])
                others = [d for d in detections if d is not candidate and (d["row"], d["column"]) == source]

                if candidate["near_cell_boundary"] or candidate["large_region"] or others:
                    reason = "Center and separate the source cube"
                else:
                    try:
                        layer = destination_layer(detections, args.row, args.column, args.drop_layer)

                        occupied = {(d["row"], d["column"], max(0, layer)) for d in detections}
                        pick_axis = opening_axis(source, occupied)
                        rest = {p for p in occupied if p[:2] != source}
                        drop_axis = opening_axis((args.row, args.column), rest, layer)
                        target_colors = tuple(
                            d["color"] for d in detections if (d["row"], d["column"]) == (args.row, args.column)
                        )
                        signature = (source, layer, target_colors, pick_axis, drop_axis, tuple(sorted(occupied)))
                        action = "stack on the visible cube" if layer else "place on the board"
                        reason = f"{args.color}: {source} -> ({args.row},{args.column}), layer {layer}"
                    except ValueError as error:
                        reason = str(error)

            if signature != pending:
                pending, since = signature, time.monotonic()

            if reason != status:
                print(reason, flush=True)
                status = reason

            cv2.imshow(window, annotate(view, detections, config))
            key = cv2.waitKey(20) & 0xFF

            if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                raise KeyboardInterrupt

            if key not in (10, 13):
                continue

            if pending is None or time.monotonic() - since < 0.7:
                print("Wait for a clear cube reading, then press Enter", flush=True)
                continue

            destination = (args.row, args.column)

            if pending[0] == destination:
                raise ValueError("Cube is already at the destination")

            args.drop_layer = pending[1]
            args.pick_opening_axis, args.drop_opening_axis = pending[3:5]
            print(
                f"Jaw direction: pickup {args.pick_opening_axis or 'saved'}, placement {args.drop_opening_axis or 'columns'}",
                flush=True,
            )

            if args.drop_layer:
                print(
                    f'Placing on layer {args.drop_layer}',
                    flush=True,
                )

            return pending[0]
    finally:
        camera.release()

        with suppress(cv2.error):
            cv2.destroyWindow(window)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("color", type=str.lower, choices=("red", "green", "blue"))
    parser.add_argument("row", type=int)
    parser.add_argument("column", type=int)
    parser.add_argument("--setup", type=Path, default=ROOT / "setup-data/3x6-full")
    parser.add_argument(
        "--drop-layer",
        type=int,
        default=None,
        help="Set the destination stack layer",
    )
    parser.add_argument("--speed", type=float, default=15)
    parser.add_argument("--preview", action="store_true", help="Show the move without moving")
    parser.add_argument("--plan-only", action="store_true", help="Plan the move without moving")
    args = parser.parse_args()
    args.setup = args.setup.expanduser().resolve()

    try:
        config = json.loads((args.setup / "workspace.json").read_text())
        board = config["board"]

        if not (0 <= args.row < board["rows"] and 0 <= args.column < board["columns"]):
            raise ValueError("Destination is outside the board")

        if (args.drop_layer is not None and args.drop_layer < 0) or not 0 < args.speed <= 30:
            raise ValueError("Use a valid layer and speed from 1-30")

        source = locate(args, config)
        poses = json.loads((args.setup / "pickup_poses.json").read_text())

        for row, column in (source, (args.row, args.column)):
            if f"{row},{column}" not in poses:
                raise ValueError(f'Teach a grip for cell ({row},{column}) first')

        print(f'Moving {args.color}: {source} -> ({args.row},{args.column})', flush=True)

        if args.preview:
            print("Preview complete")
            return 0

        environment = os.environ.copy()
        environment["SO101_SETUP_DIR"] = str(args.setup)

        if args.plan_only:
            environment["SO101_PLAN_ONLY"] = "1"

        command = [
            "zsh",
            str(ROOT / "run_moveit_grasp.zsh"),
            str(source[0]),
            str(source[1]),
            str(args.speed),
            "--drop",
            str(args.row),
            str(args.column),
            "--drop-layer",
            str(args.drop_layer),
        ]

        for flag, axis in (
            ("--pick-opening-axis", args.pick_opening_axis),
            ("--drop-opening-axis", args.drop_opening_axis),
        ):
            if axis is not None:
                command.extend([flag, axis])

        return subprocess.run(command, env=environment, check=False).returncode
    except KeyboardInterrupt:
        print("Move cancelled")
        return 130
    except (OSError, ValueError, KeyError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"Color move failed: {' '.join(str(error).split()[:7]).rstrip('.')}\n")


if __name__ == "__main__":
    sys.exit(main())
