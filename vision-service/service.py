"""Local vision/planning/execution service. Run with the LeRobot Python."""

import argparse
import asyncio
from contextlib import asynccontextmanager, suppress
import json
import math
import os
from pathlib import Path
import signal
import sys
import uuid

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator
from typing import Literal
from block_planning import read_blocks, save_checkpoint
from assembly_job import planner_blocks


# Locate assembly workers and default job storage independently of the shell working directory.
ROOT = Path(__file__).resolve().parent


class Block(BaseModel):
    # Bound the UI layout before the worker converts it into physical planning coordinates.
    model_config = ConfigDict(extra="forbid")
    color: Literal["red", "green", "blue"]
    posX: StrictInt = Field(ge=0, le=5)
    posY: StrictInt = Field(ge=0, le=2)
    posZ: StrictInt = Field(ge=0, le=1)


class Layout(BaseModel):
    # Validate the whole arrangement before reserving a robot job.
    model_config = ConfigDict(extra="forbid")
    blocks: list[Block] = Field(min_length=1, max_length=36)

    @model_validator(mode="after")
    def supported(self):
        # Reuse planner support rules after converting the UI row/layer convention.
        read_blocks(planner_blocks(self.model_dump()), layers=2)
        return self


class Confirmation(BaseModel):
    # Require an explicit physical-board acknowledgement before resetting remembered stack state.
    confirmed: Literal[True]


class Controller:
    # Keep one owner for planning, execution, and stop state across concurrent HTTP requests.
    def __init__(self, settings):
        # Group the worker handles and status flags used to serialize access to the physical robot.
        self.settings = settings
        self.root = Path(settings["jobs"])
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = asyncio.Lock()
        self.process = None
        self.task = None
        self.job = None

        # Keep planning and motion results separate so the UI can show each phase independently.
        self.position = {"status": "pending", "message": "Submit a target layout to scan and plan."}
        self.motion = {"status": "pending", "message": "No motion requested."}
        self.consumed = False
        self.stopping = False
        self.shutting_down = False

    def active(self):
        # Treat planning and replay alike as active work so a second request cannot take control.
        return self.task is not None and not self.task.done()

    async def worker(self, mode):
        # Run blocking camera and robot work outside the HTTP event loop and retain its diagnostic log.
        log = self.job / "job.log"

        try:
            with log.open("a") as stream:
                self.process = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-u",
                    "-B",
                    str(ROOT / "assembly_job.py"),
                    mode,
                    str(self.job),
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=stream,
                    stderr=stream,
                    start_new_session=True,
                )
                code = await self.process.wait()

            # Extract the worker result from its retained log for the polling endpoints.
            lines = log.read_text(errors="replace").strip().splitlines()
            detail = lines[-1] if lines else f"Worker exited with code {code}."

            if code:
                # Nested replay failures carry more useful detail than the
                # assembly worker's final generic exit-code message.
                failures = [
                    line
                    for line in lines
                    if line.startswith(
                        (
                            "MoveIt replay failed:",
                            "Motion stopped:",
                            "MoveIt pickup preview failed:",
                            "Parking failed:",
                        )
                    )
                ]

                if failures:
                    detail = failures[-1]

            async with self.lock:
                simulation = "SIMULATION: " if self.settings["simulate"] else ""

                if mode == "plan":
                    self.position = {
                        "status": "succeeded" if code == 0 else "failed",
                        "message": simulation
                        + ("Camera scan and all motion plans are ready." if code == 0 else f"{detail} Log: {log}"),
                    }
                else:
                    self.motion = {
                        "status": "succeeded" if code == 0 and not self.stopping else "failed",
                        "message": simulation
                        + (
                            (
                                "Simulation complete; no motors accessed."
                                if self.settings["simulate"]
                                else "All block moves completed. Arm parked at the supported rest; motor torque disabled."
                            )
                            if code == 0 and not self.stopping
                            else (
                                "Motion stopped. Reconcile the board before resetting and replanning."
                                if self.stopping
                                else f"{detail} Log: {log}"
                            )
                        ),
                    }
        except Exception as error:
            async with self.lock:
                result = {"status": "failed", "message": str(error)}

                if mode == "plan":
                    self.position = result
                else:
                    self.motion = result
        finally:
            self.process = None

    async def stop(self):
        # Signal the entire worker group and acknowledge only after nested robot work has stopped.
        async with self.lock:
            if (
                self.motion["status"] not in ("pending", "running")
                or not self.active()
                or self.position["status"] != "succeeded"
            ):
                raise HTTPException(409, "No robot motion is active.")

            self.stopping = True
            (self.job / "stop").touch()
            process = self.process

            # Signal the entire worker group so nested replay/ROS helpers receive
            # the stop too. Replay catches SIGINT, holds its measured pose, and disconnects.
            if process is not None and process.returncode is None:
                try:
                    os.killpg(process.pid, signal.SIGINT)
                except ProcessLookupError:
                    pass

        if process is not None:
            try:
                await asyncio.wait_for(asyncio.shield(process.wait()), timeout=10)
            except asyncio.TimeoutError:
                raise HTTPException(
                    503, "Stop requested, but robot worker has not confirmed shutdown. Motion remains locked."
                )

        if self.task is not None:
            await self.task

        return Response(status_code=204)


def create_app(settings):
    # Share one controller across endpoints so multiple browser tabs cannot submit competing moves.
    controller = Controller(settings)

    @asynccontextmanager
    async def lifespan(app):
        # Shut down the worker before the HTTP service exits, including nested replay processes.
        yield
        controller.shutting_down = True

        if controller.process is not None and controller.process.returncode is None:
            if controller.job is not None:
                (controller.job / "stop").touch()

            try:
                os.killpg(controller.process.pid, signal.SIGINT)
            except ProcessLookupError:
                pass

            await controller.process.wait()

        if controller.task is not None and not controller.task.done():
            controller.task.cancel()

            with suppress(asyncio.CancelledError):
                await controller.task

    app = FastAPI(title="Assembler Arm local vision service", lifespan=lifespan)
    app.state.controller = controller

    @app.post("/api/v1/position", status_code=204)
    async def position(payload: Layout):
        # Create an isolated job and start planning only while the robot controller is idle.
        async with controller.lock:
            if controller.active() or controller.motion["status"] == "running":
                raise HTTPException(409, "Planning or motion is active. Stop motion before submitting a new layout.")

            # Give every submission its own files so target layouts and trajectories cannot overwrite one another.
            controller.job = controller.root / uuid.uuid4().hex
            controller.job.mkdir()
            save_checkpoint(controller.job / "target.json", payload.model_dump())
            save_checkpoint(controller.job / "settings.json", settings)
            controller.position = {
                "status": "running",
                "message": "Scanning the board, ordering blocks, and planning every motion.",
            }
            controller.motion = {"status": "pending", "message": "Waiting for the complete motion plan."}
            controller.consumed = False
            controller.stopping = False
            controller.task = asyncio.create_task(controller.worker("plan"))

        return Response(status_code=204)

    @app.get("/api/v1/position/status")
    async def position_status():
        # Return a snapshot so callers cannot mutate the controller status dictionary.
        return controller.position.copy()

    @app.get("/api/v1/motion/status")
    async def motion_status():
        # Keep execution status independent of whether an earlier plan succeeded.
        return controller.motion.copy()

    @app.post("/api/v1/motion/start", status_code=204)
    async def start():
        # Consume a ready plan exactly once to prevent replaying moves against an already changed board.
        async with controller.lock:
            if controller.position["status"] != "succeeded" or controller.active() or controller.consumed:
                raise HTTPException(409, "No unused, fully completed motion plan is ready.")

            controller.consumed = True
            controller.motion = {"status": "running", "message": "Executing the planned block sequence."}
            controller.task = asyncio.create_task(controller.worker("execute"))

        return Response(status_code=204)

    app.post("/api/v1/motion/stop", status_code=204)(controller.stop)

    @app.post("/api/v1/board/reset", status_code=204)
    async def reset(payload: Confirmation):
        # Archive the ledger only after the operator acknowledges reconciling the physical cubes.
        async with controller.lock:
            if controller.active():
                raise HTTPException(409, "Cannot reset board state during planning or motion.")

            # Archive the old ledger for diagnosis rather than silently erasing its interrupted state.
            ledger = Path(settings["ledger"])

            if ledger.exists():
                ledger.rename(ledger.with_name(f"board-state.backup-{uuid.uuid4().hex}.json"))

            controller.position = {
                "status": "pending",
                "message": "Board reset. Place all cubes individually on the board and submit a target.",
            }
            controller.motion = {"status": "pending", "message": "No motion requested."}
            controller.consumed = True

        return Response(status_code=204)

    @app.get("/health")
    async def health():
        # Report the selected setup and simulation mode without accessing cameras or motors.
        return {"status": "ok", "simulation": settings["simulate"], "setup": settings["setup"]}

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", type=Path, default=ROOT / "setup-data/3x6-full")
    parser.add_argument("--jobs", type=Path, help="job files directory (simulation uses a separate default)")
    parser.add_argument("--port", default="/dev/tty.usbmodem5B3E0906941")
    parser.add_argument("--robot-id", default="my_awesome_follower_arm")
    parser.add_argument("--speed", type=float, default=30)
    parser.add_argument(
        "--lift-mm", type=float, default=45, help="requested pickup/transfer clearance in mm (default 45)"
    )
    parser.add_argument(
        "--park-pose", type=Path, help="taught supported parking pose; defaults to SETUP/parking_pose.json"
    )
    parser.add_argument("--http-port", type=int, default=8001)
    parser.add_argument(
        "--simulate", action="store_true", help="camera + ordering only; simulate execution without ROS or motors"
    )
    parser.add_argument("--image", type=Path, help="use a calibrated overhead image instead of the live camera")
    args = parser.parse_args()

    if not 0 < args.speed <= 30:
        parser.error("--speed must be in (0,30]")

    if not math.isfinite(args.lift_mm) or args.lift_mm < 5:
        parser.error("--lift-mm must be finite and at least 5")

    if args.image and not args.simulate:
        parser.error("--image is for --simulate only; real execution uses a fresh camera scan")

    if args.jobs is None:
        args.jobs = ROOT / ("setup-data/service-jobs-simulation" if args.simulate else "setup-data/service-jobs")

    settings = {
        "setup": str(args.setup.resolve()),
        "jobs": str(args.jobs.resolve()),
        "ledger": str(args.jobs.resolve() / "board-state.json"),
        "port": args.port,
        "robot_id": args.robot_id,
        "speed": args.speed,
        "lift_mm": args.lift_mm,
        "layers": 2,
        "simulate": args.simulate,
        "park_pose": str((args.park_pose or args.setup / "parking_pose.json").resolve()),
        "image": str(args.image.resolve()) if args.image else None,
    }
    import uvicorn

    uvicorn.run(create_app(settings), host="127.0.0.1", port=args.http_port)
