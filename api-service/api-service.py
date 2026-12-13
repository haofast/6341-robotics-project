"""Local HTTP gateway for the frontend and the vision/motion service."""

import os
from typing import Literal
import httpx
from fastapi import FastAPI, HTTPException, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator


# Keep the local gateway configuration separate from robot job ownership.
app = FastAPI(title="Assembler Arm API", version="2.0.0")
VISION_SERVICE_URL = os.environ.get("VISION_SERVICE_URL", "http://127.0.0.1:8001").rstrip("/")


class Block(BaseModel):
    # Keep UI coordinates bounded before they reach the physical planning service.
    model_config = ConfigDict(extra="forbid")
    color: Literal["red", "green", "blue"]
    posX: StrictInt = Field(ge=0, le=5, description="Board column")
    posY: StrictInt = Field(ge=0, le=2, description="Board row")
    posZ: StrictInt = Field(ge=0, le=1, description="Stack layer")


class PositionRequest(BaseModel):
    # Validate the complete arrangement, including support between stack layers.
    model_config = ConfigDict(extra="forbid")
    blocks: list[Block] = Field(min_length=1, max_length=36)

    @model_validator(mode="after")
    def valid(self):
        # Reject ambiguous occupancy and floating cubes before forwarding a layout.
        positions = {(b.posX, b.posY, b.posZ) for b in self.blocks}

        if len(positions) != len(self.blocks):
            raise ValueError("Two blocks cannot occupy the same cell and layer.")

        for x, y, z in positions:
            if z > 0 and (x, y, z - 1) not in positions:
                raise ValueError(f"Block at ({x},{y},layer {z}) has no support.")

        return self


class StatusResponse(BaseModel):
    # Expose one status vocabulary for both planning and physical execution.
    status: Literal["pending", "running", "succeeded", "failed"]
    message: str


class Confirmation(BaseModel):
    # Require an explicit acknowledgement before discarding the remembered board state.
    confirmed: Literal[True]


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    # Keep validation failures consistent with the frontend HTTP error contract.
    return JSONResponse(
        status_code=400,
        content={
            "error": "Bad Request",
            "message": "The request payload is malformed or invalid.",
            "details": [{"location": list(e["loc"]), "message": e["msg"]} for e in exc.errors()],
        },
    )


async def forward(method, path, payload=None):
    # Leave job ownership and motor access in the vision service; this layer only forwards requests.
    try:
        async with httpx.AsyncClient(timeout=15, trust_env=False) as client:
            result = await client.request(method, VISION_SERVICE_URL + path, json=payload)
    except httpx.HTTPError as error:
        raise HTTPException(
            503, "Vision service unavailable. Start vision-service/service.py in the LeRobot environment."
        ) from error

    if result.status_code == 204:
        return Response(status_code=204)

    if not result.is_success:
        try:
            detail = result.json().get("detail", result.text)
        except ValueError:
            detail = result.text

        raise HTTPException(400 if result.status_code == 422 else result.status_code, detail)

    return result.json()


@app.post("/api/v1/position", status_code=204)
async def position(payload: PositionRequest):
    # Forward the validated layout so the vision service can scan and plan it.
    return await forward("POST", "/api/v1/position", payload.model_dump())


@app.get("/api/v1/position/status", response_model=StatusResponse)
async def position_status():
    # Report planning progress without creating or changing a robot job.
    return await forward("GET", "/api/v1/position/status")


@app.post("/api/v1/motion/start", status_code=204)
async def start():
    # Let the vision service enforce whether a complete, unused plan can start.
    return await forward("POST", "/api/v1/motion/start")


@app.post("/api/v1/motion/stop", status_code=204)
async def stop():
    # Wait for the vision service to acknowledge the worker shutdown.
    return await forward("POST", "/api/v1/motion/stop")


@app.get("/api/v1/motion/status", response_model=StatusResponse)
async def motion_status():
    # Keep execution progress separate from the earlier planning result.
    return await forward("GET", "/api/v1/motion/status")


@app.post("/api/v1/board/reset", status_code=204)
async def reset(payload: Confirmation):
    # Forward the physical-board acknowledgement before resetting the saved state.
    return await forward("POST", "/api/v1/board/reset", payload.model_dump())
