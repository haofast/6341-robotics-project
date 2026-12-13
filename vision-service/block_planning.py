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
    """Validate and convert JSON block data to a tuple of (color, x, y, z) tuples."""
    blocks = []

    # Validate the input data and convert to sorted tuples of (color, x, y, z) for planning.
    for block in data["blocks"]:
        color = block["color"]

        # Block has to be supported color
        if color not in ("red", "green", "blue", "pink"):
            raise ValueError(f"Unsupported color {color!r}.")

        # Block needs to have integer coordinates
        coordinates = tuple(block[k] for k in ("posX", "posY", "posZ"))
        if any(type(v) is not int for v in coordinates):
            raise ValueError("Grid coordinates must be integers.")

        # Destructure coordinates
        x, y, z = coordinates

        # Ensure coordinates are within workspace bounds
        if not (0 <= x < columns and 0 <= y < layers and 0 <= z < rows):
            raise ValueError(f"Position {coordinates} is outside the workspace.")

        # Store block data as tuple
        blocks.append((color, x, y, z))

    # Get coordinate part of tuple of all blocks as a literal set
    occupied = {b[1:] for b in blocks}

    # Ensure no two blocks occupy the same position
    if len(occupied) != len(blocks):
        raise ValueError("Two blocks occupy the same position.")

    # Ensure that all blocks are supported by workspace floor or by another block
    for _, x, y, z in blocks:
        if y and (x, y - 1, z) not in occupied:
            raise ValueError(f"Block at {(x,y,z)} has no support.")

    return tuple(sorted(blocks))


def accessible(position, occupied):
    """Check if a block at position can be picked up or placed down."""
    x, y, z = position

    # Check if there is a neighbor block in the x direction
    x_neighbor = any(yy >= y and zz == z and abs(xx - x) == 1 for xx, yy, zz in occupied)

    # Check if there is a neighbor block in the z direction
    z_neighbor = any(yy >= y and xx == x and abs(zz - z) == 1 for xx, yy, zz in occupied)

    # Check if there is a block directly above the position
    covered = any(xx == x and zz == z and yy > y for xx, yy, zz in occupied)

    # A block is accessible if not covered and does not have neighbors in both x and z directions
    return not covered and not (x_neighbor and z_neighbor)


def position_object(position):
    """Convert a tuple of (x, y, z) coordinates to a dictionary with keys posX, posY, posZ."""
    return dict(zip(("posX", "posY", "posZ"), position))


def plan_blocks(initial, target, columns=6, rows=3, layers=2, max_states=200000):
    """A* search with unit move costs and a misplaced-block lower bound."""

    # Validate and convert initial and target block configurations
    start = read_blocks(initial, columns, rows, layers)
    goal = read_blocks(target, columns, rows, layers)

    # Block color counts must match between initial and target configuration
    if Counter(b[0] for b in start) != Counter(b[0] for b in goal):
        raise ValueError("Initial and target color counts must match.")

    # Create a set of target blocks for quick lookup and a footprint of their positions
    target_set = set(goal)
    footprint = {(x, z) for _, x, _, z in goal}
    buffers = [(x, 0, z) for z in range(rows) for x in range(columns) if (x, z) not in footprint]

    # Heuristic function to estimate the number of misplaced blocks remaining
    def remaining(state):
        return len(target_set - set(state))

    # Initialize the search state with starting configuration
    serial = itertools.count() # Unique serial number generator for tie-breaking in the priority queue
    first = (start, -1)        # The initial state consists of the starting block configuration and a frontier value of -1 (indicating no layers have been completed yet)
    costs = {first: 0}         # A dictionary to track the cost of reaching each state, initialized with the starting state having a cost of 0
    parents = {}               # A dictionary to track the parent state and the move that led to each state, used for reconstructing the path once the goal is reached
    expanded = 0               # A counter to keep track of how many states have been expanded during the search, used to enforce the maximum state expansion limit

    # Initialize the priority queue with the starting state, its heuristic value, and a unique serial number for tie-breaking
    queue = [(remaining(start), remaining(start), next(serial), 0, first)]

    while queue:
        _, _, _, cost, key = heapq.heappop(queue)

        # Cost cannot be different from the recorded cost for this state
        if cost != costs[key]: continue

        # Destructure the current state and frontier from the key
        state, frontier = key

        # Determine which blocks are still missing from target configuration
        missing = target_set - set(state)

        # If not missing blocks, goal state has been reached, reconstruct the path of moves taken to reach this state
        if not missing:
            moves = []

            while key in parents:
                key, move = parents[key]
                moves.append(move)

            return list(reversed(moves))

        # Enforce the maximum state expansion limit to prevent excessive computation
        expanded += 1
        if expanded > max_states:
            raise RuntimeError(f"Search limit reached ({max_states} expanded states). Increase --max-states.")

        # Determine active layer to focus on, which is lowest layer among missing blocks
        active_layer = min(b[2] for b in missing)
        occupied = {b[1:] for b in state}

        # Iterate through each block in the current state to explore potential moves
        for block in state:
            color, x, y, z = block
            source = (x, y, z)

            # Skip blocks that are already in their target position or are below current active layer
            if block in target_set and y < frontier: continue

            # Skip blocks that are not accessible for pickup due to being covered or having neighbors in both x and z directions
            if not accessible(source, occupied): continue

            # Determine potential destinations for the block, including final target positions and temporary buffer positions
            destinations = [(b[1:], "final") for b in sorted(missing) if b[0] == color and b[2] == active_layer and b[2] >= frontier]

            # Add temporary buffer positions to the list of potential destinations for the block
            destinations += [(p, "temporary") for p in buffers]

            # Remove the source position from the set of occupied positions to allow for potential moves to that position
            rest = occupied - {source}

            # Iterate through each potential destination for the block to explore possible moves
            for destination, kind in destinations:
                xx, yy, zz = destination

                # Skip moves that would result in the block being placed back in its original position or into an occupied position
                if destination == source or destination in rest: continue

                # Skip moves that would result in the block being placed in an unsupported position (i.e., not on the floor or on top of another block)
                if yy and (xx, yy - 1, zz) not in rest: continue

                # Skip moves that would result in the block being placed in an inaccessible position (i.e., covered or having neighbors in both x and z directions)
                if not accessible(destination, rest): continue

                # Create a new state by moving the block to the destination position and updating the frontier if necessary
                changed = tuple(sorted([b for b in state if b != block] + [(color, *destination)]))
                next_frontier = yy if kind == "final" else frontier
                next_key = (changed, next_frontier)

                # Skip adding this new state to the queue if it has already been reached with a lower or equal cost
                if cost + 1 >= costs.get(next_key, float("inf")): continue

                # Record the move that led to this new state and update dictionaries
                move = {"color": color, "from": position_object(source), "to": position_object(destination), "placement": kind}
                costs[next_key] = cost + 1
                parents[next_key] = (key, move)
                heuristic = remaining(changed)
                estimated_total_cost = cost + 1 + heuristic

                # Add the new state to the priority queue with its total estimated cost and a unique serial number for tie-breaking
                heapq.heappush(queue, (estimated_total_cost, heuristic, next(serial), cost + 1, next_key))

    raise ValueError("No legal sequence exists under the pickup, placement, support, and layer rules.")


def save_checkpoint(path, data):
    """Save a JSON checkpoint file atomically, creating parent directories if needed."""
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
    """Execute a planned block rearrangement through MoveIt."""
    poses = json.loads((args.setup / "pickup_poses.json").read_text())
    for move in moves:
        for position in (move["from"], move["to"]):
            cell = f"{position['posZ']},{position['posX']}"
            if cell not in poses:
                raise ValueError(f"Cell ({cell}) needs a taught grasp before executing this plan.")

    # Read the initial block configuration and prepare for execution
    state = list(read_blocks(initial, args.columns, args.rows, args.layers))
    placed_positions = set()
    environment = os.environ.copy()
    environment["SO101_SETUP_DIR"] = str(args.setup.resolve())
    environment.pop("SO101_PLAN_ONLY", None)
    environment["SO101_BATCH"] = "1"
    checkpoint = args.checkpoint

    # Save the initial checkpoint with the planned moves and initial/target configurations
    save_checkpoint(checkpoint, {
        "status": "ready",
        "completed_moves": 0,
        "initial": initial,
        "target": target,
        "moves": moves})

    # Prompt the user to verify the initial board state and clear the arm path before executing the planned moves
    input("Verify the initial board and clear the full arm path. Press Enter to execute ALL planned moves: ")

    # Execute each planned move in sequence, updating the state and checkpoint after each move
    for index, move in enumerate(moves):
        source = tuple(move["from"][k] for k in ("posX", "posY", "posZ"))
        destination = tuple(move["to"][k] for k in ("posX", "posY", "posZ"))

        print(f"Move {index + 1}/{len(moves)}: {move['color']} {source} -> {destination} ({move['placement']}).", flush=True)

        save_checkpoint(checkpoint, {
            "status": "in_progress",
            "move_index": index,
            "move": move,
            "last_confirmed_blocks": [dict(color=b[0], **position_object(b[1:])) for b in state],
            "moves": moves})

        # Construct command to execute the move using MoveIt
        command = ["zsh", str(ROOT / "run_moveit_grasp.zsh"),
            str(source[2]), str(source[0]), str(args.speed),
            "--drop", str(destination[2]), str(destination[0]),
            "--drop-layer", str(destination[1]),
            "--pick-layer", str(source[1])]

        # Add flag to indicate if the source position is from a previously placed block
        if source in placed_positions:
            command.append("--pick-from-placement")

        # Remove the source position from the occupied set to determine the remaining occupied positions for drop calculations
        occupied = {(z, x, y) for _, x, y, z in state}
        rest = occupied - {(source[2], source[0], source[1])}

        # Iterate through flags for pick and drop opening axes, determining the appropriate axis for each move
        for flag, cell, cubes, layer in (
                ("--pick-opening-axis", (source[2], source[0]), occupied, source[1]),
                ("--drop-opening-axis", (destination[2], destination[0]), rest, destination[1])):

            # Determine the opening axis for the given cell, occupied positions, and layer
            axis = opening_axis(cell, cubes, layer)

            # If an opening axis is determined, add the corresponding flag and axis to the command for execution
            if axis is not None:
                command.extend([flag, axis])

        # Execute the command
        result = subprocess.run(command, env=environment, check=False)

        if result.returncode:
            raise RuntimeError(f"Move {index + 1} failed. Check {checkpoint} and reconcile the physical board before creating a new plan.")

        # Update the state to reflect the executed move, removing the block from its source position and adding it to its destination position
        state.remove((move["color"], *source))
        state.append((move["color"], *destination))
        placed_positions.discard(source)
        placed_positions.add(destination)

        save_checkpoint(checkpoint, {
            "status": "executed",
            "completed_moves": index + 1,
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
    """Entry point for command-line execution of the block planning and optional execution."""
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
        # Load workspace configuration from JSON file to determine the number of rows and columns
        board = json.loads((args.setup / "workspace.json").read_text())["board"]
        args.rows, args.columns = board["rows"], board["columns"]

        # Validate command-line arguments for layers, max states, and speed
        if args.layers < 1 or args.max_states < 1 or not 0 < args.speed <= 30:
            raise ValueError("Use positive layers/state limit and speed in (0,30].")

        # Load initial and target block configurations from JSON files and plan the moves required to rearrange the blocks
        initial, target = (json.loads(p.read_text()) for p in (args.initial, args.target))
        moves = plan_blocks(initial, target, args.columns, args.rows, args.layers, args.max_states)

        # Print the planned moves in a human-readable format
        for i, move in enumerate(moves, 1):
            print(f"{i}. {move['color']}: {move['from']} -> {move['to']} [{move['placement']}]")

        # Save the planned moves to a JSON file if the --output argument is provided
        if args.output:
            args.output.write_text(json.dumps({"moves": moves}, indent=2) + "\n")

        # Execute the planned moves through MoveIt if the --execute flag is provided
        if args.execute and moves:
            execute_plan(moves, initial, target, args)

        # Print a message indicating the number of planned moves and whether hardware execution is required
        else:
            print(f"Planned {len(moves)} moves. Hardware execution requires --execute.")

    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.exit(1, f"Block planning failed: {error}\n")

    except (KeyboardInterrupt, EOFError):
        parser.exit(130, "Block planning interrupted. Check the physical board before replanning.\n")


if __name__ == "__main__":
    main()
