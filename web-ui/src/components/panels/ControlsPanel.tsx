import { useSnapshot } from "valtio";
import { useEffect, useRef, useState } from "react";
import { Console } from "../common/Console";
import { Button } from "../ui/button";
import { Card } from "../ui/card";
import { workspaceState } from "@/state/workspace";
import { getMotionStatus, getPositionStatus, postMotionStart, postMotionStop, postPosition,
  resetBoard, type GetPositionStatusResponse } from "@/utilities/api";
import { BlockUtil } from "@/utilities/block";

type Log = { type: "info" | "warning" | "error"; timestamp: Date; text: string };

export function ControlsPanel() {
  const workspace = useSnapshot(workspaceState);
  const [planning, setPlanning] = useState<GetPositionStatusResponse>();
  const [motion, setMotion] = useState<GetPositionStatusResponse>();
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [connected, setConnected] = useState(false);
  const [logs, setLogs] = useState<Log[]>([]);
  const autoStart = useRef(false);
  const requestPending = useRef(false);
  const generation = useRef(0);
  const previous = useRef("");

  function report(message: string, type: Log["type"] = "info") {
    setLogs((items) => [...items.slice(-59), { type, timestamp: new Date(), text: message }]);
  }

  useEffect(() => {
    let active = true;
    let polling = false;
    async function poll() {
      if (polling) return;
      polling = true;
      const version = generation.current;
      try {
        const [p, m] = await Promise.all([getPositionStatus(), getMotionStatus()]);
        if (!active || version !== generation.current) return;
        setConnected(true);
        setPlanning(p); setMotion(m);
        workspaceState.locked = p.status === "running" || m.status === "running" || autoStart.current || requestPending.current;
        const signature = JSON.stringify([p, m]);
        if (signature !== previous.current) {
          previous.current = signature;
          report(`${p.message} ${m.message}`, p.status === "failed" || m.status === "failed" ? "error" : "info");
        }
        if (p.status === "failed") autoStart.current = false;
        if (autoStart.current && p.status === "succeeded") {
          autoStart.current = false;
          requestPending.current = true;
          setBusy(true);
          try {
            await postMotionStart();
            generation.current += 1;
            setMotion({ status: "running", message: "Executing all planned moves." });
            workspaceState.locked = true;
            report("Planning complete. Starting the block sequence.");
          } catch (failure) {
            workspaceState.locked = false;
            setError(String(failure));
          } finally { requestPending.current = false; setBusy(false); }
        }
      } catch (failure) {
        if (active) { setConnected(false); setError(String(failure)); }
        // Keep the layout locked on disconnect if the robot may still be moving.
      } finally { polling = false; }
    }
    void poll();
    const timer = setInterval(() => void poll(), 750);
    return () => { active = false; clearInterval(timer); };
  }, []);

  async function submit() {
    requestPending.current = true;
    setBusy(true); setError(""); workspaceState.locked = true;
    try {
      await postPosition({ blocks: workspace.placedBlocks.map((block) => ({
        color: BlockUtil.getColorString(block), posX: block.position.x,
        posY: block.position.y, posZ: block.position.z,
      })) });
      generation.current += 1;
      autoStart.current = true;
      setPlanning({ status: "running", message: "Scanning the physical board and planning all moves." });
      setMotion({ status: "pending", message: "Will start automatically when planning completes." });
      report("Target submitted. Keep the arm path clear; motion starts after planning.");
    } catch (failure) {
      autoStart.current = false; workspaceState.locked = false; setError(String(failure));
    } finally { requestPending.current = false; setBusy(false); }
  }

  async function start() {
    requestPending.current = true;
    setBusy(true); setError("");
    try {
      await postMotionStart();
      generation.current += 1;
      workspaceState.locked = true;
      setMotion({ status: "running", message: "Executing all planned moves." });
    } catch (failure) { setError(String(failure)); }
    finally { requestPending.current = false; setBusy(false); }
  }

  async function stop() {
    autoStart.current = false; setBusy(true); setError("");
    try {
      await postMotionStop();
      generation.current += 1;
      setMotion(await getMotionStatus());
      workspaceState.locked = false;
      report("Motion halted. Motor torque remains enabled to support the arm.", "warning");
    } catch (failure) { setError(String(failure)); }
    finally { setBusy(false); }
  }

  async function reset() {
    if (!window.confirm("Have you reconciled the physical board and placed ALL cubes separately on the board, with no stacks? This forgets the previous stack state.")) return;
    setBusy(true); setError("");
    try {
      await resetBoard(); autoStart.current = false; generation.current += 1;
      setPlanning(undefined); setMotion(undefined); workspaceState.locked = false;
      report("Physical board state reset. Submit a layout to scan again.");
    } catch (failure) { setError(String(failure)); }
    finally { setBusy(false); }
  }

  return (
    <Card className="fixed top-6 right-6 bottom-6 w-80 p-4 overflow-y-auto bg-background/75 backdrop-blur">
      <div className="space-y-2">
        <div className="text-[10px] tracking-widest">PLANNING: {planning?.status ?? "idle"}</div>
        <p className="text-sm">{planning?.message ?? "Design your target layout, then submit it."}</p>
        <div className="text-[10px] tracking-widest">MOTION: {motion?.status ?? "idle"}</div>
        <p className="text-sm">{motion?.message ?? "No motion requested."}</p>
      </div>
      <hr />
      <Console logs={logs} />
      {error && <p role="alert" className="text-sm text-red-600">{error}</p>}
      <p className="text-xs">Submitting scans the board, plans every move, then starts automatically. Keep the arm path clear.</p>
      <Button onClick={submit} disabled={!connected || busy || workspace.locked || !workspace.placedBlocks.length}>
        Submit and build
      </Button>
      <div className="flex gap-2">
        <Button onClick={start} disabled={!connected || busy || planning?.status !== "succeeded" || motion?.status !== "pending"}>Start</Button>
        <Button variant="outline" onClick={stop} disabled={!connected || busy || motion?.status !== "running"}>Stop</Button>
      </div>
      <Button variant="outline" onClick={reset} disabled={!connected || busy || workspace.locked}>Reset physical board state</Button>
    </Card>
  );
}
