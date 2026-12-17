import os
from typing import Literal
import httpx
from fastapi import FastAPI, HTTPException, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator


app = FastAPI(title="Assembler Arm API", version="2.0.0")
VISION_SERVICE_URL = os.environ.get("VISION_SERVICE_URL", "http://127.0.0.1:8001").rstrip("/")


class Block(BaseModel):
    model_config = ConfigDict(extra="forbid")
    color: Literal["red", "green", "blue"]
    posX: StrictInt = Field(ge=0, le=5, description="Board column")
    posY: StrictInt = Field(ge=0, le=2, description="Board row")
    posZ: StrictInt = Field(ge=0, le=1, description="Stack layer")


class PositionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    blocks: list[Block] = Field(min_length=1, max_length=36)

    @model_validator(mode="after")
    def valid(self):
        positions = {(b.posX, b.posY, b.posZ) for b in self.blocks}

        if len(positions) != len(self.blocks):
            raise ValueError("Two cubes share a spot")

        for x, y, z in positions:
            if z > 0 and (x, y, z - 1) not in positions:
                raise ValueError(f'Cube ({x},{y},{z}) needs support')

        return self


class StatusResponse(BaseModel):
    status: Literal["pending", "running", "succeeded", "failed"]
    message: str


class Confirmation(BaseModel):
    confirmed: Literal[True]


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    return JSONResponse(
        status_code=400,
        content={
            "error": "Bad Request",
            "message": "Check the layout",
            "details": [{"location": list(e["loc"]), "message": " ".join(e["msg"].split()[:10]).rstrip(".")} for e in exc.errors()],
        },
    )


async def forward(method, path, payload=None):
    try:
        async with httpx.AsyncClient(timeout=15, trust_env=False) as client:
            result = await client.request(method, VISION_SERVICE_URL + path, json=payload)
    except httpx.HTTPError as error:
        raise HTTPException(
            503, "Robot service offline; start it first"
        ) from error

    if result.status_code == 204:
        return Response(status_code=204)

    if not result.is_success:
        try:
            detail = result.json().get("detail", result.text)
        except ValueError:
            detail = result.text

        raise HTTPException(
            400 if result.status_code == 422 else result.status_code,
            " ".join(str(detail).split()[:10]).rstrip("."),
        )

    return result.json()


@app.post("/api/v1/position", status_code=204)
async def position(payload: PositionRequest):
    return await forward("POST", "/api/v1/position", payload.model_dump())


@app.get("/api/v1/position/status", response_model=StatusResponse)
async def position_status():
    return await forward("GET", "/api/v1/position/status")


@app.post("/api/v1/motion/start", status_code=204)
async def start():
    return await forward("POST", "/api/v1/motion/start")


@app.post("/api/v1/motion/stop", status_code=204)
async def stop():
    return await forward("POST", "/api/v1/motion/stop")


@app.get("/api/v1/motion/status", response_model=StatusResponse)
async def motion_status():
    return await forward("GET", "/api/v1/motion/status")


@app.post("/api/v1/board/reset", status_code=204)
async def reset(payload: Confirmation):
    return await forward("POST", "/api/v1/board/reset", payload.model_dump())
