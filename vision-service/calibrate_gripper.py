"""Record a measured jaw gap for 1-inch cubes; sends no movement commands."""

import argparse
import json
import math
import os
from pathlib import Path
import tempfile

from gripper_settings import CALIBRATION


def main():
    # Read a manually measured opening; calibration must not move the arm or guess the jaw gap.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="/dev/tty.usbmodem5B3E0906941")
    parser.add_argument("--robot-id", default="my_awesome_follower_arm")
    args = parser.parse_args()

    try:
        print("Using teleoperation, set the jaw gap to about 28 mm (a 25.4 mm cube plus clearance).")
        print("Measure between the gripping faces where the cube will sit. Keep the arm supported.")
        input("Close teleoperation and press Enter to read and save this opening: ")
        from trace_perimeter import read_pose


        # Save the encoder opening only after the operator has physically measured the clearance around a cube.
        opened = float(read_pose(args.port, args.robot_id, include_gripper=True)["gripper.pos"])

        if not math.isfinite(opened) or not 0 < opened <= 100:
            raise ValueError("Opening must be within the calibrated 0–100 range.")

        CALIBRATION.parent.mkdir(parents=True, exist_ok=True)
        pending = None

        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=CALIBRATION.parent, suffix=".json", delete=False) as output:
                pending = Path(output.name)
                json.dump(
                    {
                        "open_position": opened,
                        "cube_width_mm": 25.4,
                        "manually_set_gap_mm": 28.0,
                        "robot_id": args.robot_id,
                    },
                    output,
                    indent=2,
                )
                output.write("\n")
                output.flush()
                os.fsync(output.fileno())

            os.replace(pending, CALIBRATION)
        finally:
            if pending is not None:
                pending.unlink(missing_ok=True)

        print(f"Saved cube opening {opened:g}/100 to {CALIBRATION}.")
        print("Pickup and release will use this opening limit. Grasp targets are unchanged.")
        print("No movement commands sent.")
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as error:
        parser.exit(1, f"Gripper calibration failed: {error}\n")
    except (KeyboardInterrupt, EOFError):
        parser.exit(1, "Gripper calibration cancelled.\n")


if __name__ == "__main__":
    main()
