"""Shared multi-lighting color samples for preview and production scans."""

import json
from pathlib import Path

import cv2
import numpy as np


# Keep the saved profile names consistent between interactive sampling and production detection.
COLOR_NAMES = ("red", "green", "blue")


def load_color_profiles(setup):
    # Share validated lighting samples between the preview and production detector.
    path = Path(setup) / "color_calibration.json"

    if not path.exists():
        return {}

    data = json.loads(path.read_text())

    if data.get("version") != 1 or not isinstance(data.get("colors"), dict):
        raise ValueError(f"Invalid color calibration: {path}")

    profiles = data["colors"]

    for color, samples in profiles.items():
        if color not in COLOR_NAMES or not isinstance(samples, list) or not samples:
            raise ValueError(f"Invalid samples for {color} in {path}")

        for sample in samples:
            values = [sample[k] for k in ("hue", "saturation", "value")]

            if not np.isfinite(values).all() or not 0 <= values[0] < 180 or not all(0 <= v <= 255 for v in values[1:]):
                raise ValueError(f"Invalid HSV sample for {color} in {path}")

    return profiles


def sample_color(view, x, y):
    # Use a local colored patch and reject weak evidence so board pixels and glare do not dominate.
    patch = view[max(0, y - 7) : y + 8, max(0, x - 7) : x + 8]

    if not patch.size:
        raise ValueError("Click inside the colored top face of the cube.")

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    hsv = hsv[(hsv[:, 1] >= 35) & (hsv[:, 2] >= 15)]

    if len(hsv) < 20:
        raise ValueError("Too little color evidence; avoid glare, black shadows and the board.")

    # Circular statistics keep red samples around H=179 and H=0 together.
    angles = hsv[:, 0].astype(float) * 2 * np.pi / 180
    center = np.arctan2(np.sin(angles).mean(), np.cos(angles).mean()) * 180 / (2 * np.pi) % 180
    distance = abs(hsv[:, 0].astype(float) - center)
    hsv = hsv[np.minimum(distance, 180 - distance) <= 12]

    if len(hsv) < 20:
        raise ValueError("Mixed colors in this patch; click closer to the cube's center.")


    # Use median saturation and brightness after removing pixels inconsistent with the sampled hue.
    s, v = np.median(hsv[:, 1:], axis=0)
    return {"hue": float(center), "saturation": float(s), "value": float(v)}


def save_color_profiles(setup, profiles):
    # Replace the saved profiles atomically so a scan cannot read partially written calibration.
    path = Path(setup) / "color_calibration.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps({"version": 1, "colors": profiles}, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def hue_distance(hue, centers):
    # Compare hue on a circle because red lies on both sides of the OpenCV hue boundary.
    distances = np.abs(hue.astype(float)[..., None] - np.asarray(centers))
    return np.minimum(distances, 180 - distances).min(axis=-1)
