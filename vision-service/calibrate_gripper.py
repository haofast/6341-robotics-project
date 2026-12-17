import argparse
import json
import math
import os
from pathlib import Path
import tempfile

from gripper_settings import CALIBRATION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="/dev/tty.usbmodem5B3E0906941")
    parser.add_argument("--robot-id", default="my_awesome_follower_arm")
    args = parser.parse_args()

    try:
        input("Close manual control; Enter saves the jaw opening: ")
        from trace_perimeter import read_pose


        opened = float(read_pose(args.port, args.robot_id, include_gripper=True)["gripper.pos"])

        if not math.isfinite(opened) or not 0 < opened <= 100:
            raise ValueError("Opening must be between 0 and 100")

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

        print(f'Saved jaw opening: {opened:g}/100')
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as error:
        parser.exit(1, f"Jaw setup failed: {' '.join(str(error).split()[:7]).rstrip('.')}\n")


if __name__ == "__main__":
    main()
