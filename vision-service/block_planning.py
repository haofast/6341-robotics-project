#!/usr/bin/env python3
"""Plan layer-ordered block rearrangements and optionally execute through MoveIt."""

import argparse
from collections import Counter
import heapq
import itertools
import json
import os
from pathlib import Path
import subprocess
from grasp_orientation import opening_axis
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parent


def read_blocks(data, columns=6, rows=3, layers=2):
    blocks = []
    for block in data["blocks"]:
        color = block["color"]
        if color not in ("red", "green", "blue", "pink"):
            raise ValueError(f"Unsupported color {color!r}.")
        coordinates = tuple(block[k] for k in ("posX", "posY", "posZ"))
        if any(type(v) is not int for v in coordinates):
            raise ValueError("Grid coordinates must be integers.")
        x, y, z = coordinates
        if not (0 <= x < columns and 0 <= y < layers and 0 <= z < rows):
            raise ValueError(f"Position {coordinates} is outside the workspace.")
        blocks.append((color, x, y, z))
    occupied = {b[1:] for b in blocks}
    if len(occupied) != len(blocks):
        raise ValueError("Two blocks occupy the same position.")
    for _, x, y, z in blocks:
        if y and (x, y - 1, z) not in occupied:
            raise ValueError(f"Block at {(x,y,z)} has no support.")
    return tuple(sorted(blocks))


def accessible(position, occupied):
    x, y, z = position
    x_neighbor = any(yy >= y and zz == z and abs(xx - x) == 1 for xx, yy, zz in occupied)
    z_neighbor = any(yy >= y and xx == x and abs(zz - z) == 1 for xx, yy, zz in occupied)
    covered = any(xx == x and zz == z and yy > y for xx, yy, zz in occupied)
    return not covered and not (x_neighbor and z_neighbor)


def position_object(position):
    return dict(zip(("posX", "posY", "posZ"), position))


def plan_blocks(initial, target, columns=6, rows=3, layers=2, max_states=200000):
    """A* search with unit move costs and a misplaced-block lower bound."""
    start = read_blocks(initial, columns, rows, layers)
    goal = read_blocks(target, columns, rows, layers)
    if Counter(b[0] for b in start) != Counter(b[0] for b in goal):
        raise ValueError("Initial and target color counts must match.")
    target_set = set(goal)
    footprint = {(x, z) for _, x, _, z in goal}
    buffers = [(x, 0, z) for z in range(rows) for x in range(columns) if (x, z) not in footprint]

    def remaining(state):
        return len(target_set - set(state))

    serial = itertools.count()
    first = (start, -1)
    queue = [(remaining(start), remaining(start), next(serial), 0, first)]
    costs = {first: 0}
    parents = {}
    expanded = 0
    while queue:
        _, _, _, cost, key = heapq.heappop(queue)
        if cost != costs[key]:
            continue
        state, frontier = key
        missing = target_set - set(state)
        if not missing:
            moves = []
            while key in parents:
                key, move = parents[key]
                moves.append(move)
            return list(reversed(moves))
        expanded += 1
        if expanded > max_states:
            raise RuntimeError(f"Search limit reached ({max_states} expanded states). Increase --max-states.")
        active_layer = min(b[2] for b in missing)
        occupied = {b[1:] for b in state}
        for block in state:
            color, x, y, z = block
            source = (x, y, z)
            if block in target_set and y < frontier:
                continue
            if not accessible(source, occupied):
                continue
            destinations = [(b[1:], "final") for b in sorted(missing)
                            if b[0] == color and b[2] == active_layer and b[2] >= frontier]
            destinations += [(p, "temporary") for p in buffers]
            rest = occupied - {source}
            for destination, kind in destinations:
                if destination == source or destination in rest:
                    continue
                xx, yy, zz = destination
                if yy and (xx, yy - 1, zz) not in rest:
                    continue
                if not accessible(destination, rest):
                    continue
                changed = tuple(sorted([b for b in state if b != block] + [(color, *destination)]))
                next_frontier = yy if kind == "final" else frontier
                next_key = (changed, next_frontier)
                if cost + 1 >= costs.get(next_key, float("inf")):
                    continue
                move = {"color": color, "from": position_object(source),
                        "to": position_object(destination), "placement": kind}
                costs[next_key] = cost + 1
                parents[next_key] = (key, move)
                h = remaining(changed)
                heapq.heappush(queue, (cost + 1 + h, h, next(serial), cost + 1, next_key))
    raise ValueError("No legal sequence exists under the pickup, placement, support, and layer rules.")



def save_checkpoint(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as staged:
        staged_path = Path(staged.name)
        try:
            json.dump(data, staged, indent=2, allow_nan=False)
            staged.write("\n")
            staged.flush()
            os.fsync(staged.fileno())
        except BaseException:
            staged_path.unlink(missing_ok=True)
            raise
    try:
        staged_path.replace(path)
    finally:
        staged_path.unlink(missing_ok=True)


def execute_plan(moves, initial, target, args):
    poses = json.loads((args.setup / "pickup_poses.json").read_text())
    for move in moves:
        for position in (move["from"], move["to"]):
            cell = f"{position['posZ']},{position['posX']}"
            if cell not in poses:
                raise ValueError(f"Cell ({cell}) needs a taught grasp before executing this plan.")
    state = list(read_blocks(initial, args.columns, args.rows, args.layers))
    placed_positions = set()
    environment = os.environ.copy()
    environment["SO101_SETUP_DIR"] = str(args.setup.resolve())
    environment.pop("SO101_PLAN_ONLY", None)
    environment["SO101_BATCH"] = "1"
    checkpoint = args.checkpoint
    save_checkpoint(checkpoint, {"status": "ready", "completed_moves": 0,
                                 "initial": initial, "target": target, "moves": moves})
    input("Verify the initial board and clear the full arm path. Press Enter to execute ALL planned moves: ")
    for index, move in enumerate(moves):
        source = tuple(move["from"][k] for k in ("posX", "posY", "posZ"))
        destination = tuple(move["to"][k] for k in ("posX", "posY", "posZ"))
        print(f"Move {index + 1}/{len(moves)}: {move['color']} {source} -> {destination} ({move['placement']}).",
              flush=True)
        save_checkpoint(checkpoint, {"status": "in_progress", "move_index": index,
                                     "move": move,
                                     "last_confirmed_blocks": [dict(color=b[0], **position_object(b[1:]))
                                                               for b in state],
                                     "moves": moves})
        command = ["zsh", str(ROOT / "run_moveit_grasp.zsh"), str(source[2]), str(source[0]),
                   str(args.speed), "--drop", str(destination[2]), str(destination[0]),
                   "--drop-layer", str(destination[1]), "--pick-layer", str(source[1])]
        if source in placed_positions:
            command.append("--pick-from-placement")
        occupied = {(z, x, y) for _, x, y, z in state}
        rest = occupied - {(source[2], source[0], source[1])}
        for flag, cell, cubes, layer in (
                ("--pick-opening-axis", (source[2], source[0]), occupied, source[1]),
                ("--drop-opening-axis", (destination[2], destination[0]), rest, destination[1])):
            axis = opening_axis(cell, cubes, layer)
            if axis is not None:
                command.extend([flag, axis])
        result = subprocess.run(command, env=environment, check=False)
        if result.returncode:
            raise RuntimeError(f"Move {index + 1} failed. Check {checkpoint} and reconcile the physical board "
                               "before creating a new plan.")
        state.remove((move["color"], *source))
        state.append((move["color"], *destination))
        placed_positions.discard(source)
        placed_positions.add(destination)
        save_checkpoint(checkpoint, {"status": "executed", "completed_moves": index + 1,
                                     "blocks": [dict(color=b[0], **position_object(b[1:])) for b in state],
                                     "moves": moves})
    print("All planned block moves executed.")
    from trace_perimeter import follower, release_torque
    robot = follower("/dev/tty.usbmodem5B3E0906941", "my_awesome_follower_arm")
    input("Support the arm. Press Enter to release torque after the full sequence: ")
    try:
        robot.bus.connect()
        release_torque(robot)
    finally:
        if robot.bus.is_connected:
            robot.bus.disconnect(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path, help='initial JSON with a "blocks" array')
    parser.add_argument("target", type=Path, help='target JSON with a "blocks" array')
    parser.add_argument("--setup", type=Path, default=ROOT / "setup-data/3x6-full")
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--max-states", type=int, default=200000)
    parser.add_argument("--output", type=Path, help="save the planned moves as JSON")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--speed", type=float, default=15)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "setup-data/block_execution.json")
    args = parser.parse_args()
    try:
        board = json.loads((args.setup / "workspace.json").read_text())["board"]
        args.rows, args.columns = board["rows"], board["columns"]
        if args.layers < 1 or args.max_states < 1 or not 0 < args.speed <= 30:
            raise ValueError("Use positive layers/state limit and speed in (0,30].")
        initial, target = (json.loads(p.read_text()) for p in (args.initial, args.target))
        moves = plan_blocks(initial, target, args.columns, args.rows, args.layers, args.max_states)
        for i, move in enumerate(moves, 1):
            print(f"{i}. {move['color']}: {move['from']} -> {move['to']} [{move['placement']}]")
        if args.output:
            args.output.write_text(json.dumps({"moves": moves}, indent=2) + "\n")
        if args.execute and moves:
            execute_plan(moves, initial, target, args)
        else:
            print(f"Planned {len(moves)} moves. Hardware execution requires --execute.")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.exit(1, f"Block planning failed: {error}\n")
    except (KeyboardInterrupt, EOFError):
        parser.exit(130, "Block planning interrupted. Check the physical board before replanning.\n")


if __name__ == "__main__":
    main()
