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


ROOT = Path(__file__).resolve().parent


class Block(BaseModel):
    model_config = ConfigDict(extra="forbid")
    color: Literal["red", "green", "blue"]
    posX: StrictInt = Field(ge=0, le=5)
    posY: StrictInt = Field(ge=0, le=2)
    posZ: StrictInt = Field(ge=0, le=1)


class Layout(BaseModel):
    model_config = ConfigDict(extra="forbid")
    blocks: list[Block] = Field(min_length=1, max_length=36)

    @model_validator(mode="after")
    def supported(self):
        read_blocks(planner_blocks(self.model_dump()), layers=2)
        return self


class Confirmation(BaseModel):
    confirmed: Literal[True]


class Controller:
    def __init__(self, settings):
        self.settings = settings
        self.root = Path(settings["jobs"])
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = asyncio.Lock()
        self.process = None
        self.task = None
        self.job = None

        self.position = {"status": "pending", "message": "Submit a layout to begin"}
        self.motion = {"status": "pending", "message": "No movement requested"}
        self.consumed = False
        self.stopping = False
        self.shutting_down = False

    def active(self):
        return self.task is not None and not self.task.done()

    async def worker(self, mode):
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

            lines = log.read_text(errors="replace").strip().splitlines()
            detail = lines[-1] if lines else f'Worker stopped with code {code}'

            if code:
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
                        + ("Board checked; all moves planned" if code == 0 else f"{' '.join(detail.split()[:7]).rstrip('.')} Log: {log}"),
                    }
                else:
                    self.motion = {
                        "status": "succeeded" if code == 0 and not self.stopping else "failed",
                        "message": simulation
                        + (
                            (
                                "Simulation complete"
                                if self.settings["simulate"]
                                else "Cubes placed"
                            )
                            if code == 0 and not self.stopping
                            else (
                                "Motion stopped; check the board and reset"
                                if self.stopping
                                else f"{' '.join(detail.split()[:7]).rstrip('.')} Log: {log}"
                            )
                        ),
                    }
        except Exception as error:
            async with self.lock:
                result = {"status": "failed", "message": " ".join(str(error).split()[:10]).rstrip(".")}

                if mode == "plan":
                    self.position = result
                else:
                    self.motion = result
        finally:
            self.process = None

    async def stop(self):
        async with self.lock:
            if (
                self.motion["status"] not in ("pending", "running")
                or not self.active()
                or self.position["status"] != "succeeded"
            ):
                raise HTTPException(409, "Robot is not moving")

            self.stopping = True
            (self.job / "stop").touch()
            process = self.process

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
                    503, "Waiting for robot stop; controls stay locked"
                )

        if self.task is not None:
            await self.task

        return Response(status_code=204)


def create_app(settings):
    controller = Controller(settings)

    @asynccontextmanager
    async def lifespan(app):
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

    app = FastAPI(title="Assembler Arm robot service", lifespan=lifespan)
    app.state.controller = controller

    @app.post("/api/v1/position", status_code=204)
    async def position(payload: Layout):
        async with controller.lock:
            if controller.active() or controller.motion["status"] == "running":
                raise HTTPException(409, "Robot busy")

            controller.job = controller.root / uuid.uuid4().hex
            controller.job.mkdir()
            save_checkpoint(controller.job / "target.json", payload.model_dump())
            save_checkpoint(controller.job / "settings.json", settings)
            controller.position = {
                "status": "running",
                "message": "Checking the board and planning moves",
            }
            controller.motion = {"status": "pending", "message": "Waiting for planning to finish"}
            controller.consumed = False
            controller.stopping = False
            controller.task = asyncio.create_task(controller.worker("plan"))

        return Response(status_code=204)

    @app.get("/api/v1/position/status")
    async def position_status():
        return controller.position.copy()

    @app.get("/api/v1/motion/status")
    async def motion_status():
        return controller.motion.copy()

    @app.post("/api/v1/motion/start", status_code=204)
    async def start():
        async with controller.lock:
            if controller.position["status"] != "succeeded" or controller.active() or controller.consumed:
                raise HTTPException(409, "submit a layout first")

            controller.consumed = True
            controller.motion = {"status": "running", "message": "Running the planned moves"}
            controller.task = asyncio.create_task(controller.worker("execute"))

        return Response(status_code=204)

    app.post("/api/v1/motion/stop", status_code=204)(controller.stop)

    @app.post("/api/v1/board/reset", status_code=204)
    async def reset(payload: Confirmation):
        async with controller.lock:
            if controller.active():
                raise HTTPException(409, "Wait for the robot before resetting")

            ledger = Path(settings["ledger"])

            if ledger.exists():
                ledger.rename(ledger.with_name(f"board-state.backup-{uuid.uuid4().hex}.json"))

            controller.position = {
                "status": "pending",
                "message": "Spread cubes out and submit again",
            }
            controller.motion = {"status": "pending", "message": "No movement requested"}
            controller.consumed = True

        return Response(status_code=204)

    @app.get("/health")
    async def health():
        return {"status": "ok", "simulation": settings["simulate"], "setup": settings["setup"]}

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", type=Path, default=ROOT / "setup-data/3x6-full")
    parser.add_argument("--jobs", type=Path, help="Folder for saved jobs")
    parser.add_argument("--port", default="/dev/tty.usbmodem5B3E0906941")
    parser.add_argument("--robot-id", default="my_awesome_follower_arm")
    parser.add_argument("--speed", type=float, default=30)
    parser.add_argument(
        "--lift-mm", type=float, default=45, help="Lift height in mm; default 45"
    )
    parser.add_argument(
        "--park-pose", type=Path, help="Saved parking rest file"
    )
    parser.add_argument("--http-port", type=int, default=8001)
    parser.add_argument(
        "--simulate", action="store_true", help="Test camera and planning without moving the robot"
    )
    parser.add_argument("--image", type=Path, help="Use a saved image for simulation")
    args = parser.parse_args()

    if not 0 < args.speed <= 30:
        parser.error("Speed must be above zero, up to 30")

    if not math.isfinite(args.lift_mm) or args.lift_mm < 5:
        parser.error("Lift height must be at least 5 mm")

    if args.image and not args.simulate:
        parser.error("--image needs --simulate; real runs use the camera")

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
