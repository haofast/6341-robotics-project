#!/usr/bin/env python3
"""Preview visible red, green, and blue cubes in calibrated board cells."""

import argparse
from contextlib import suppress
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from cube_colors import load_color_profiles, save_color_profiles, sample_color, hue_distance


# Use a common rectified cell resolution and display palette across preview and production scans.
ROOT = Path(__file__).resolve().parent
COLORS = {"red": (40, 40, 255), "green": (40, 220, 40), "blue": (255, 130, 40)}
PIXELS_PER_CELL = 120


def board_view(frame, config):
    # Rectify the selected board to fixed-size cells so detection maps consistently to grid coordinates.
    board = config["board"]
    size = np.asarray(board["top_down_frame_size_px"], dtype=float)
    corners = np.asarray(board["top_down_corners_px"], dtype=float)

    if size.shape != (2,) or np.any(size <= 0) or corners.shape != (4, 2) or not np.isfinite(corners).all():
        raise ValueError("Invalid saved board geometry.")

    height, width = frame.shape[:2]

    if not math.isclose(width / height, size[0] / size[1], rel_tol=0.005):
        raise ValueError("Camera aspect ratio changed. Redo board setup or use the original camera resolution.")

    corners = np.float32(corners * (np.array([width, height]) / size))
    rows, columns = int(board["rows"]), int(board["columns"])
    w, h = columns * PIXELS_PER_CELL, rows * PIXELS_PER_CELL

    # Map the outer board corners to fixed-size cells so scan coordinates are independent of perspective.
    transform = cv2.getPerspectiveTransform(
        corners,
        np.float32(
            [
                (0, 0),
                (w, 0),
                (w, h),
                (0, h),
            ]
        ),
    )
    return cv2.warpPerspective(frame, transform, (w, h))


def detect_cubes(
    view, config, min_saturation=80, min_value=50, blue_min_value=25, blue_profile=None, color_profiles=None
):
    # Combine calibrated color evidence with region geometry before assigning a cube to a cell.
    hsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)

    # Enhance brightness locally without changing hue or saturation.
    enhanced_value = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(value)
    channels = view.astype(np.int16)
    chroma = channels.max(axis=2) - channels.min(axis=2)
    bands = {
        "red": (hue <= 10) | (hue >= 170),

        # The green cube can appear teal under the overhead camera (H=88–89).
        # Include that range while keeping blue's existing H>=90 boundary.
        "green": (hue >= 35) & (hue <= 89),
        "blue": (hue >= 90) & (hue <= 135),
    }

    if blue_profile is not None:
        distance = np.abs(hue.astype(float) - blue_profile["hue"])
        bands["blue"] = np.minimum(distance, 180 - distance) <= blue_profile["hue_tolerance"]

    profiles = color_profiles or {}
    scores = []

    for color, centers in (("red", [0]), ("green", [62]), ("blue", [112])):
        tolerance = 28.0 if color == "green" else 23.0 if color == "blue" else 10.0

        if color == "blue" and blue_profile is not None:
            centers, tolerance = [blue_profile["hue"]], blue_profile["hue_tolerance"]

        if color in profiles:
            centers = [s["hue"] for s in profiles[color]]

            # Keep red narrow enough to exclude the brown chessboard; multiple
            # lighting samples expand coverage without swallowing orange wood.
            tolerance = {"red": 8.0, "green": 10.0, "blue": 12.0}[color]
            bands[color] = hue_distance(hue, centers) <= tolerance

        scores.append(np.where(bands[color], hue_distance(hue, centers) / tolerance, np.inf))

    scores = np.stack(scores)
    winner = np.argmin(scores, axis=0)

    # A learned teal/blue range can overlap. Assign reliable pixels once only;
    # leave very similar competing scores unknown instead of inventing a color.
    ordered = np.sort(scores, axis=0)
    margin = np.zeros_like(ordered[0])
    np.subtract(ordered[1], ordered[0], out=margin, where=np.isfinite(ordered[0]))

    for index, color in enumerate(bands):
        bands[color] &= (winner == index) & (margin >= 0.12)

    square = float(config["board"]["square_size_mm"])
    cube = float(config["cube_size_mm"])

    # Use the physical cube-to-square ratio to reject regions that are too small or too large to be plausible cubes.
    expected_area = (PIXELS_PER_CELL * cube / square) ** 2

    # Keep ambiguity information with each region so production scans can reject uncertain cells.
    detections = []
    kernel = np.ones((3, 3), np.uint8)

    for color, band in bands.items():
        brightness = blue_min_value if color == "blue" else min_value
        saturation_floor = min_saturation

        if color == "blue" and blue_profile is not None:
            brightness = blue_profile["min_value"]
            saturation_floor = blue_profile["min_saturation"]

        if color in profiles:
            saturation_floor = max(35, int(min(s["saturation"] for s in profiles[color]) * 0.5))
            brightness = max(15, int(min(s["value"] for s in profiles[color]) * 0.2))

        chroma_floor = 6 if color == "blue" and blue_profile is not None else 12
        strong = (
            band
            & (saturation >= saturation_floor)
            & (chroma >= chroma_floor)
            & (value >= 15)
            & (enhanced_value >= brightness)
        )

        # Grow only matching-color regions that contain reliable color evidence.
        weak_saturation = max(35, saturation_floor * 0.8) if color in profiles else saturation_floor
        weak = band & (saturation >= weak_saturation) & (chroma >= 8) & (value >= max(12, brightness * 0.35))
        mask = np.uint8(weak) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        supported = np.zeros_like(mask)

        for component in range(1, count):
            region = labels == component

            if np.count_nonzero(strong & region) >= expected_area * 0.04:
                supported[region] = 255

        mask = supported
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)

            if not expected_area * 0.12 <= area <= expected_area * 3:
                continue

            _, _, width, height = cv2.boundingRect(contour)
            hull_area = cv2.contourArea(cv2.convexHull(contour))

            if not 0.35 <= width / height <= 2.8 or area / max(hull_area, 1) < 0.6:
                continue

            moments = cv2.moments(contour)

            if moments["m00"] <= 0:
                continue

            x, y = moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]
            row, column = int(y / PIXELS_PER_CELL), int(x / PIXELS_PER_CELL)
            dx, dy = x / PIXELS_PER_CELL, y / PIXELS_PER_CELL

            # Flag uncertain cell assignment rather than sending a boundary-centered region directly to the robot.
            near_boundary = min(dx % 1, 1 - dx % 1, dy % 1, 1 - dy % 1) < 0.15
            detections.append(
                {
                    "color": color,
                    "row": row,
                    "column": column,
                    "center_px": [round(x, 1), round(y, 1)],
                    "near_cell_boundary": bool(near_boundary),
                    "large_region": bool(area > expected_area * 1.6),
                }
            )

    return sorted(detections, key=lambda d: (d["row"], d["column"], d["color"]))


def annotate(view, detections, config):
    # Expose ambiguous detections in the preview rather than hiding them behind a confident cell label.
    result = view.copy()
    rows, columns = config["board"]["rows"], config["board"]["columns"]

    for column in range(columns + 1):
        cv2.line(
            result, (column * PIXELS_PER_CELL, 0), (column * PIXELS_PER_CELL, result.shape[0]), (180, 180, 180), 1
        )

    for row in range(rows + 1):
        cv2.line(result, (0, row * PIXELS_PER_CELL), (result.shape[1], row * PIXELS_PER_CELL), (180, 180, 180), 1)

    for row in range(rows):
        for column in range(columns):
            cv2.putText(
                result,
                f"({row},{column})",
                (column * PIXELS_PER_CELL + 5, row * PIXELS_PER_CELL + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (160, 160, 160),
                1,
                cv2.LINE_AA,
            )

    for item in detections:
        center = tuple(round(v) for v in item["center_px"])
        color = COLORS[item["color"]]
        cv2.circle(result, center, 8, color, 2)
        label = f"{item['color']} ({item['row']},{item['column']})"

        if item["near_cell_boundary"] or item["large_region"]:
            label += " ?"

        at = (max(2, min(center[0] - 35, result.shape[1] - 150)), max(35, center[1] - 12))
        cv2.putText(result, label, at, cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(result, label, at, cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)

    return result


def report(detections):
    # Make the selected color, cell, and ambiguity flags inspectable outside the image overlay.
    if not detections:
        print("No colored cubes detected.", flush=True)

    for item in detections:
        note = " — verify boundary/merged region" if item["near_cell_boundary"] or item["large_region"] else ""
        print(f"{item['color']}: ({item['row']}, {item['column']}){note}", flush=True)


def main():
    # Share production detection with the interactive preview and color-sampling workflow.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=ROOT / "setup-data/3x6-full/workspace.json")
    parser.add_argument("--camera", type=int, help="override saved overhead camera index")
    parser.add_argument("--image", type=Path, help="inspect an image taken with the calibrated camera")
    parser.add_argument("--json", type=Path, help="save current detections when S is pressed or on exit")
    parser.add_argument("--min-saturation", type=int, default=80)
    parser.add_argument("--min-value", type=int, default=50)
    parser.add_argument("--blue-min-value", type=int, default=25, help="brightness cutoff for dark blue (default 25)")
    args = parser.parse_args()

    if not (0 <= args.min_saturation <= 255 and 0 <= args.min_value <= 255 and 0 <= args.blue_min_value <= 255):
        parser.error("HSV thresholds must be in 0–255.")

    camera = None
    detections = []
    received = False

    try:
        config = json.loads(args.workspace.read_text())

        # Load the same saved color calibration used by headless assembly scans.
        profile_path = args.workspace.parent / "blue_calibration.json"
        blue_profile = json.loads(profile_path.read_text()) if profile_path.exists() else None
        color_profiles = load_color_profiles(args.workspace.parent)

        if color_profiles:
            print("Using multi-lighting calibration for: " + ", ".join(color_profiles))

        if blue_profile is not None:
            print(f"Using legacy blue calibration from {profile_path} unless blue has new samples.")

        if args.image:
            frame = cv2.imread(str(args.image))

            if frame is None:
                raise ValueError(f"Could not read {args.image}.")
        else:
            index = config["cameras"]["top_down"] if args.camera is None else args.camera
            camera = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY)

            if not camera.isOpened():
                raise RuntimeError(f"Could not open camera {index}.")

            width, height = config["board"]["top_down_frame_size_px"]
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        print("Check grid alignment. Move the arm out of view. P prints, S saves JSON, Q quits.")
        window = "Cube positions — rectified overhead board"
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        calibration = {"color": None, "view": None}

        def sample_selected(event, x, y, flags, parameter):
            # Accumulate lighting samples for the selected color while keeping previous useful examples.
            if event != cv2.EVENT_LBUTTONDOWN or calibration["color"] is None or calibration["view"] is None:
                return

            color = calibration["color"]

            try:
                sample = sample_color(calibration["view"], x, y)
                samples = color_profiles.setdefault(color, [])
                samples.append(sample)
                del samples[:-24]
                save_color_profiles(args.workspace.parent, color_profiles)
                calibration["color"] = None
                print(
                    f"Saved {color} sample #{len(samples)}: hue {sample['hue']:.1f}, "
                    f"saturation {sample['saturation']:.0f}, brightness {sample['value']:.0f}. "
                    "Sample this cube again in a differently lit cell.",
                    flush=True,
                )
            except (OSError, ValueError) as error:
                print(f"Color sample rejected: {error}", flush=True)

        cv2.setMouseCallback(window, sample_selected)
        print(
            "R/G/B then click the matching cube to add a sample. Repeat in bright/shaded cells. "
            "C resets all color calibration. No robot movement is commanded."
        )
        last_report = None
        pending = None
        since = time.monotonic()

        while True:
            if camera is not None:
                ok, frame = camera.read()

                if not ok or frame is None:
                    raise RuntimeError("Overhead camera stopped providing frames.")

            view = board_view(frame, config)
            calibration["view"] = view
            detections = detect_cubes(
                view, config, args.min_saturation, args.min_value, args.blue_min_value, blue_profile, color_profiles
            )
            received = True
            signature = tuple(
                (d["color"], d["row"], d["column"], d["near_cell_boundary"], d["large_region"]) for d in detections
            )

            if signature != pending:
                pending, since = signature, time.monotonic()

            if signature != last_report and (args.image or time.monotonic() - since >= 0.7):
                report(detections)
                last_report = signature

            cv2.imshow(window, annotate(view, detections, config))
            key = cv2.waitKey(20) & 0xFF

            if key in (ord("r"), ord("g"), ord("b")):
                calibration["color"] = {ord("r"): "red", ord("g"): "green", ord("b"): "blue"}[key]
                print(
                    f"Click the colored top face of the {calibration['color']} cube, avoiding glare/edges.", flush=True
                )

            if key == ord("c"):
                blue_profile = None
                color_profiles.clear()
                calibration["color"] = None
                profile_path.unlink(missing_ok=True)
                (args.workspace.parent / "color_calibration.json").unlink(missing_ok=True)
                print("All color calibration reset.", flush=True)

            if key == ord("p"):
                report(detections)

            if key == ord("s") and args.json:
                args.json.write_text(json.dumps({"detections": detections}, indent=2) + "\n")
                print(f"Saved {args.json}", flush=True)

            if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, KeyError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"Cube preview failed: {error}\n")
    finally:
        if camera is not None:
            camera.release()

        with suppress(cv2.error):
            cv2.destroyAllWindows()

    if args.json and received:
        args.json.write_text(json.dumps({"detections": detections}, indent=2) + "\n")


if __name__ == "__main__":
    main()
