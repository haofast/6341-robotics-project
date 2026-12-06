#!/usr/bin/env python3
"""Overlay the saved board grid on a camera image. Does not control the arm.

Run from the project root: python vision-service/check_grid.py
Compare grid lines with physical square edges and crosses with square centers.
This checks the camera mapping, not the robot's taught grasp positions.
"""

import argparse
from contextlib import suppress
import json
import math
from pathlib import Path
import sys
from datetime import datetime


ROOT = Path(__file__).resolve().parent


def quad(value):
    if isinstance(value, dict):
        for keys in (("origin", "positive_x", "opposite", "positive_y"),
                     ("top_left", "top_right", "bottom_right", "bottom_left")):
            if all(key in value for key in keys):
                value = [value[key] for key in keys]
                break
    if not isinstance(value, list) or len(value) != 4:
        return None
    points = []
    for point in value:
        if isinstance(point, dict) and "x" in point and "y" in point:
            point = [point["x"], point["y"]]
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            return None
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
               for v in point):
            return None
        points.append(tuple(float(v) for v in point))
    return points


def corner_sets(value, path=""):
    if not isinstance(value, dict):
        return []
    found = []
    for key, item in value.items():
        name = f"{path}.{key}" if path else key
        points = quad(item)
        if points is not None and "corner" in key.lower():
            found.append((name, points))
        else:
            found.extend(corner_sets(item, name))
    return found


def load_workspace(path, key=None):
    config = json.loads(path.read_text())
    board = config["board"]
    rows, columns = board["rows"], board["columns"]
    if any(type(n) is not int or n < 1 for n in (rows, columns)):
        raise ValueError("board.rows and board.columns must be positive integers.")
    width, height = board["top_down_frame_size_px"]
    if any(type(n) is not int or n < 1 for n in (width, height)):
        raise ValueError("Invalid board.top_down_frame_size_px [width, height].")
    if key:
        value = config
        for part in key.split("."):
            value = value[part]
        points = quad(value)
        if points is None:
            raise ValueError(f"{key} must contain four image corners in saved order.")
    else:
        candidates = corner_sets(config)
        distinct = {tuple(points): name for name, points in candidates}
        if len(distinct) != 1:
            names = ", ".join(name for name, _ in candidates) or "none found"
            raise ValueError("Cannot uniquely identify the saved grid corners. "
                             f"Candidate JSON paths: {names}. Use --corners-key PATH.")
        points, key = next(iter(distinct.items()))
        points = list(points)
    turns = []
    for i in range(4):
        a, b, c = points[i], points[(i + 1) % 4], points[(i + 2) % 4]
        turns.append((b[0]-a[0])*(c[1]-b[1]) - (b[1]-a[1])*(c[0]-b[0]))
    if not (all(t > 0 for t in turns) or all(t < 0 for t in turns)):
        raise ValueError("Saved corners must form a convex quadrilateral in perimeter order.")
    camera = config.get("cameras", {}).get("top_down", 0)
    return rows, columns, (width, height), points, camera, key


def draw_grid(image, transform, rows, columns, cv2, np, show):
    def point(column, row):
        source = np.float32([[[column, row]]])
        projected = cv2.perspectiveTransform(source, transform)[0, 0]
        return tuple(int(round(v)) for v in projected)

    def text(label, at, color=(255, 255, 255)):
        cv2.putText(image, label, at, cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, label, at, cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1, cv2.LINE_AA)

    if not show:
        return image
    for column in range(columns + 1):
        cv2.line(image, point(column, 0), point(column, rows), (0, 255, 255), 1, cv2.LINE_AA)
    for row in range(rows + 1):
        cv2.line(image, point(0, row), point(columns, row), (0, 255, 255), 1, cv2.LINE_AA)
    for row in range(rows):
        for column in range(columns):
            center = point(column + .5, row + .5)
            cv2.drawMarker(image, center, (0, 255, 0), cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)
            text(f"({row},{column})", (center[0] + 7, center[1] - 7))
    cv2.circle(image, point(0, 0), 7, (255, 0, 255), -1, cv2.LINE_AA)
    text("origin", point(.1, .2), (255, 0, 255))
    cv2.arrowedLine(image, point(.15, .15), point(.85, .15), (255, 180, 0), 2, cv2.LINE_AA)
    cv2.arrowedLine(image, point(.15, .15), point(.15, .85), (255, 180, 0), 2, cv2.LINE_AA)
    return image


def render(frame, saved, show, cv2, np):
    rows, columns, reference_size, corners, _, _ = saved
    height, width = frame.shape[:2]
    reference_width, reference_height = reference_size
    if not math.isclose(width / height, reference_width / reference_height, rel_tol=.005):
        raise ValueError(f"Camera aspect ratio changed: calibration {reference_size}, "
                         f"current {(width, height)}. Use the original camera mode or rescan the board.")
    scale = min(1., 1200 / width, 800 / height)
    display_size = (round(width * scale), round(height * scale))
    view = cv2.resize(frame, display_size)
    image_corners = np.float32(corners) * np.float32(display_size) / np.float32(reference_size)
    grid_corners = np.float32([(0, 0), (columns, 0), (columns, rows), (0, rows)])
    transform = cv2.getPerspectiveTransform(grid_corners, image_corners)
    view = draw_grid(view, transform, rows, columns, cv2, np, show)
    # An independent, rectified view makes square-edge offsets easier to see.
    size = (columns * 120, rows * 120)
    rect_corners = grid_corners * 120
    raw_corners = np.float32(corners) * np.float32([width / reference_width, height / reference_height])
    warp = cv2.getPerspectiveTransform(raw_corners, rect_corners)
    rectified = cv2.warpPerspective(frame, warp, size)
    rectified = draw_grid(rectified, np.diag([120., 120., 1.]), rows, columns, cv2, np, show)
    return view, rectified, transform


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=ROOT / "setup-data/3x6-full/workspace.json")
    parser.add_argument("--camera", type=int, help="override the saved overhead camera index")
    parser.add_argument("--corners-key", help="dotted JSON path to the selected grid's four image corners")
    parser.add_argument("--image", type=Path, help="check a saved image instead of the camera")
    parser.add_argument("--output", type=Path, help="with --image, save an annotated image without opening windows")
    args = parser.parse_args()
    if args.output and not args.image:
        parser.error("--output requires --image")
    camera = None
    cv2 = None
    try:
        saved = load_workspace(args.workspace, args.corners_key)
        import cv2
        import numpy as np

        print(f"Showing saved {saved[0]}x{saved[1]} grid, corners from {saved[5]}.")
        print("Yellow lines should follow square edges; green crosses should mark square centers.")
        print("G toggles the overlay; Space freezes; P saves both views; Q quits.")
        print("This checks the saved camera mapping. It does not verify robot grasp calibration.")
        if args.image:
            frame = cv2.imread(str(args.image))
            if frame is None:
                raise ValueError(f"Could not read {args.image}.")
        else:
            index = saved[4] if args.camera is None else args.camera
            backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
            camera = cv2.VideoCapture(index, backend)
            if not camera.isOpened():
                raise RuntimeError(f"Could not open camera {index}. Close other camera scripts first.")
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, saved[2][0])
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, saved[2][1])
            ok, frame = camera.read()
            if not ok or frame is None:
                raise RuntimeError("Camera opened but did not provide a frame.")
        show, frozen = True, bool(args.image)
        if args.output:
            view, rectified, _ = render(frame, saved, show, cv2, np)
            for path, image in ((args.output, view),
                                (args.output.with_name(args.output.stem + "-rectified" + args.output.suffix), rectified)):
                path.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(path), image):
                    raise RuntimeError(f"Could not write {path}.")
                print(f"Saved {path}")
            return 0
        windows = ("Grid alignment - camera", "Grid alignment - rectified board")
        for window in windows:
            cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        while True:
            view, rectified, _ = render(frame, saved, show, cv2, np)
            cv2.imshow(windows[0], view)
            cv2.imshow(windows[1], rectified)
            key = cv2.waitKey(25) & 0xFF
            if key in (27, ord("q"), ord("Q")) or any(
                    cv2.getWindowProperty(w, cv2.WND_PROP_VISIBLE) < 1 for w in windows):
                break
            if key in (ord("g"), ord("G")):
                show = not show
            elif key == 32 and camera is not None:
                frozen = not frozen
                print("Frozen" if frozen else "Live")
            elif key in (ord("p"), ord("P")):
                directory = args.workspace.parent / "alignment-checks"
                directory.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                for label, image in (("camera", view), ("rectified", rectified)):
                    path = directory / f"{stamp}-{label}.png"
                    if not cv2.imwrite(str(path), image):
                        raise RuntimeError(f"Could not write {path}.")
                    print(f"Saved {path}")
            if camera is not None and not frozen:
                ok, frame = camera.read()
                if not ok or frame is None:
                    raise RuntimeError("Camera stopped providing frames.")
        return 0
    except (ImportError, OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.exit(1, f"Grid check failed: {error}\n")
    except KeyboardInterrupt:
        return 130
    finally:
        if camera is not None:
            camera.release()
        if cv2 is not None:
            with suppress(cv2.error):
                cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())
