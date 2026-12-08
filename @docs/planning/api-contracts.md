# API Contracts

## Position

`POST /api/v1/position`

### Description

Sends the target positions of the blocks to the API service. Upon receiving the payload, the API service initiates motion planning by invoking the vision service. The API service returns a response immediately upon recording the positions without waiting for motion planning to complete.

### Trigger Behavior & Status Codes

* **`204 No Content`**: Returned when the target block positions are successfully recorded and motion planning has been initiated.
* **`400 Bad Request`**: Returned when the request payload is malformed or invalid.
* **`409 Conflict`**: Returned when a position request is received while a motion planning process is actively in progress.

### Request Payload

```typescript
{
  "blocks": Array<{
    "color": "red" | "green" | "blue"; // Lowercase string
    "posX": number;                    // Left-to-right grid coordinate; 0-indexed from leftmost
    "posY": number;                    // Top-to-bottom grid coordinate; 0-indexed from topmost
    "posZ": number;                    // Layer height coordinate; 0-indexed from lowest layer
  }>
}
```

---

## Position Status

`GET /api/v1/position/status`

### Description

Retrieves the processing status of the most recent motion planning request. Note that a motion planning request is not the same thing as the motion execution

### Trigger Behavior & Status Codes

* **`200 OK`**: Returned when the status query completes successfully, regardless of whether processing is pending, succeeded, or failed.

### Response Payload

```typescript
{
  "status": "pending" | "running" | "succeeded" | "failed";
  "message": string;
}
```

---

## Motion Start

`POST /api/v1/motion/start`

### Description

Commands the API service to execute robot motion based on the completed motion plan.

### Trigger Behavior & Status Codes

* **`204 No Content`**: Returned when the motion execution is successfully initiated.
* **`409 Conflict`**: Returned when motion execution cannot be started because motion planning is incomplete, failed, or no position request has been submitted.

---

## Motion Stop

`POST /api/v1/motion/stop`

### Description

Commands the API service to immediately halt active robot motion.

### Trigger Behavior & Status Codes

* **`204 No Content`**: Returned when the stop command is successfully received and motion is halted.
* **`409 Conflict`**: Returned when a stop command is received but no robot motion is currently active.

---

## Motion Status

`GET /api/v1/motion/status`

### Description

Retrieves the execution status of the active or most recent robot motion.

### Trigger Behavior & Status Codes

* **`200 OK`**: Returned when the status query completes successfully.

### Response Payload

```typescript
{
  "status": "pending" | "running" | "succeeded" | "failed";
  "message": string;
}
```

---

## Local integration behavior

The calibrated workspace is 6 columns × 3 rows × 2 layers. Coordinates must be integers: `posX` 0–5 (column), `posY` 0–2 (row), `posZ` 0–1 (layer). Duplicate positions, unsupported upper cubes, unknown colors, and empty layouts return 400. All cubes seen on the board must be represented in the target with matching color counts; detection/count/planning failures are asynchronous and appear as `failed` in position status.

The existing robot scripts use `posY` for layer and `posZ` for row; the vision HTTP worker translates the wire payload once. Do not submit the robot scripts' example JSON directly as UI/API coordinates.

The frontend's **Submit and build** sequence is `POST position` → poll position status → on success `POST motion/start` → poll motion status. Position upload itself never commands movement. Planning precomputes all ordered moves and MoveIt trajectories; it does not just plan the first block. Any failed stage prevents execution.

Position submissions return 409 during **motion execution as well as planning**. Start returns 409 for missing, incomplete, failed, active, or already-consumed plans. Stop returns 409 during planning or when no execution is active. A stopped execution uses `failed` status with an explanatory message because the status union has no `stopped` member. A stopped/failed sequence requires board reconciliation and a fresh plan; it cannot be resumed by calling Start again.

204 responses have no JSON body. Backend communication failure returns 503. Stop requests interrupt the full execution process group and return 204 only after the worker has exited; an unconfirmed stop returns 503 and keeps the job locked. Torque remains enabled to support the arm after a stop or completion.

### Board-state reset

`POST /api/v1/board/reset`

Payload: `{ "confirmed": true }`. Returns 204 after clearing remembered stack state and invalidating the previous plan; 409 if a job is active; 400 without confirmation. Use only after reconciling the physical board and putting every cube separately at ground level. It sends no arm commands. The UI requests explicit confirmation.

### Services

API: `http://127.0.0.1:8000`. Vision: `http://127.0.0.1:8001`. Vite proxies `/api` to the API. The authoritative job lock lives in the vision service, so direct or concurrent API calls enforce the same rules as the frontend. Run one instance for the physical arm. Startup commands and camera/stack limitations are documented in `api-service/README.md`.
