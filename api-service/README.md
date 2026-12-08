# Run Assembler Arm locally

Run these commands from the repository root. The UI, API and vision service bind to localhost only.

Install the HTTP dependencies into the existing LeRobot environment once:

```bash
conda activate lerobot
python -m pip install -r vision-service/requirements-service.txt
```

Start these four terminals and leave them running:

**1. Native MoveIt planner**

```bash
source /opt/homebrew/opt/ros2-jazzy/setup.zsh
ros2 launch ./vision-service/moveit/so101_planning.launch.py
```

**2. Vision, ordering and execution service**

First teach the final parking pose once. Use teleoperation to position the empty arm up and to the right at a rest that physically supports it without motor torque. Close teleoperation, then record it:

```bash
conda activate lerobot
python vision-service/park_arm.py --teach --setup vision-service/setup-data/3x6-full
```

Type `supported` to confirm that the recorded pose rests securely when torque is off. Recording only reads the joints; it does not move the arm or disable torque. Do not record an unsupported upright pose. No parking angles are guessed automatically.

```bash
conda activate lerobot
python vision-service/service.py --setup vision-service/setup-data/3x6-full
```

Use `--port /dev/cu.usbmodem...` if the follower's serial port has changed. `--robot-id` and `--speed` can also be set. The default speed is 30 degrees/s; the existing slower loaded-motion and retreat limits still apply. Close teleoperation and camera preview scripts before starting a job.

Lift clearance defaults to 45 mm. The earlier service default of 60 mm was unreachable at some cells while preserving the taught wrist orientation. Use `--lift-mm` to explicitly override the default when needed. The full sequence is still planned before movement; reducing clearance does not disable joint limits or path checks. Ensure the chosen height clears the physical cubes/stacks on the travel path. Restart the vision service after changing this setting; existing saved jobs keep their original settings.

For uneven lighting, calibrate all cube colors with the arm out of view and no assembly job running:

```bash
conda activate lerobot
python vision-service/view_cubes.py --workspace vision-service/setup-data/3x6-full/workspace.json
```

Press R, G or B, then click the matching cube's colored top face. Repeat for each color in bright and shaded board areas (each click adds a sample). Avoid glare and cube edges. Calibration is saved automatically in `color_calibration.json` beside the workspace. Preview, `move_color.py` and UI scans use the same samples. C clears the color samples and the legacy blue calibration; Q closes the camera. Close the preview before submitting a fresh UI job. Severe glare or very dark regions still need better physical lighting; diffuse light over the board is preferable to simply loosening all thresholds.

**3. API service**

```bash
conda activate lerobot
python -m uvicorn api-service:app --app-dir api-service --host 127.0.0.1 --port 8000
```

The API forwards to `http://127.0.0.1:8001`. Override it with `VISION_SERVICE_URL` if needed. The existing independent API environment also works: `cd api-service && uv run uvicorn api-service:app --host 127.0.0.1 --port 8000`.

**4. Frontend**

```bash
cd web-ui
npm ci
npm run dev
```

Open the localhost URL printed by Vite. Both Vite dev and preview proxy `/api` to port 8000; no remote hosting or browser CORS setup is required.

## Use the UI

1. Keep the calibrated camera, board and arm base fixed. Initially put all cubes separately on the board, at ground level, with the arm out of the camera view. Include every available cube in the target layout, including cubes that should remain where they are. Colors/counts must match the camera scan.
2. Design the layout in the 6-column × 3-row × 2-layer workspace.
3. Clear the full arm path, then click **Submit and build**. The service takes an overhead snapshot, detects cube colors/cells, converts coordinates, computes the ordering (including temporary placements), and preplans **every** MoveIt trajectory without moving motors.
4. If all planning succeeds, the UI automatically calls Start. All moves run without terminal Enter prompts. Errors appear in the UI instead of silently reporting success.
5. **Stop** interrupts the complete worker process group, including nested replay/ROS helpers. The replay attempts a hold at the measured pose and closes serial communication. The stop endpoint acknowledges only after the worker exits. This software stop is not a hardware emergency stop. Torque stays enabled to support the arm and any held cube.
6. After a failed or stopped move, reconcile the physical board and put **all cubes separately on the board** before pressing **Reset physical board state**. Resubmit to scan and plan again. A consumed plan cannot be started again.

New target submissions are rejected with 409 while planning or motion is active. Layout editing is also locked in the UI. Starting/stopping is rejected while planning is incomplete. The server remains the authority if multiple browser tabs are open.

## Coordinate mapping

The UI/API contract and the existing robot planner use different Y/Z conventions. The service converts once, at the boundary:

| Meaning | UI/API | Robot ordering JSON |
|---|---|---|
| Column (0–5) | `posX` | `posX` |
| Row (0–2) | `posY` | `posZ` |
| Stack layer (0–1) | `posZ` | `posY` |

Existing `initial.json`, `target.json` and `block_planning.py` commands keep their original robot-coordinate convention. UI submissions do not edit these example files. Each job gets its own target, detected initial state, ordering, trajectories, images and `job.log` under `vision-service/setup-data/service-jobs/<job-id>/`.

## Camera and stacking limits

The top-down camera identifies visible top cubes, not hidden stack layers. A completed job's stack layout is remembered and reused only if its visible top cubes match the next scan. Unknown initial stacks cannot be reconstructed; spread cubes on the board first. A failed/interrupted execution marks the board uncertain and requires reset rather than inventing hidden cube positions. The camera scans again before execution and rejects a visibly changed board. Joint tracking/start-state checks remain enabled.

Execution completion is based on the existing robot replay, not a guarantee that the physical cubes match the layout. The next scan checks visible top colors/cells; it cannot verify hidden cubes or grasp force. Existing calibration offsets, board-relative jaw rotations, grip tightening and measured vertical retreat are retained.

After a successful full run, the arm automatically moves to the taught supported parking pose, verifies it is within 1.5 degrees of the recorded joints, then disables torque. There is no end-of-run Enter prompt. The parking trajectory is collision-checked by MoveIt during the planning phase, before any block moves execute. It runs at up to 5 degrees/s and rejects a modeled dip below both endpoint heights. Keep the complete parking sweep clear; the current planner does not model the physical board/cubes as collision objects. Missing/unreachable parking poses prevent planning from succeeding. A failed or interrupted park retains torque; no automatic release occurs after a failed/stopped block move. Simulation never accesses motors. Use `--park-pose PATH` to select another taught rest. After stopping all motion, support the arm and use the existing release command if needed:

```bash
python vision-service/trace_perimeter.py \
  vision-service/setup-data/3x6-full/workspace.json --release-torque
```

## Exercise the complete HTTP workflow without motors

Start the vision service with `--simulate` (a separate job/state directory is used). It runs the real camera detector and block-ordering algorithm, then simulates execution; MoveIt, serial reads and motor commands are disabled:

```bash
python vision-service/service.py --simulate
```

For a saved image taken at the calibrated overhead resolution:

```bash
python vision-service/service.py --simulate --image /absolute/path/to/camera.jpg
```

Run the API and UI normally. Status messages explicitly say SIMULATION. `--image` is accepted only in simulation, preventing stale saved images from guiding real execution.

## Error behavior

See [`api-contracts.md`](../@docs/planning/api-contracts.md). Invalid JSON, coordinates, colors, duplicate cells and unsupported stacks return 400. Accepted requests return an empty 204 immediately; planning failures are reported by the planning-status endpoint. Planning/motion conflicts return 409. A missing vision service or unconfirmed stop returns 503. Every job retains a log and snapshots for diagnosis. Run only one vision-service instance for the physical arm.
