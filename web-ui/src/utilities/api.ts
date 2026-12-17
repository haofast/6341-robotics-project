export interface PostPositionRequest {
  blocks: {
    color: string;
    posX: number; // board column, 0-5
    posY: number; // board row, 0-2
    posZ: number; // stack layer, 0-1
  }[];
}
export interface GetPositionStatusResponse {
  status: "pending" | "running" | "succeeded" | "failed";
  message: string;
}
export type GetMotionStatusResponse = GetPositionStatusResponse;

export const postPosition = (payload: PostPositionRequest) => request<void>("/api/v1/position", "POST", payload);
export const getPositionStatus = () => request<GetPositionStatusResponse>("/api/v1/position/status");
export const postMotionStart = () => request<void>("/api/v1/motion/start", "POST");
export const postMotionStop = () => request<void>("/api/v1/motion/stop", "POST");
export const getMotionStatus = () => request<GetMotionStatusResponse>("/api/v1/motion/status");
export const resetBoard = () => request<void>("/api/v1/board/reset", "POST", { confirmed: true });

export function shortMessage(message: unknown): string {
  const text = message instanceof Error ? message.message : String(message);
  return text.trim().split(/\s+/).slice(0, 10).join(" ").replace(/\.+$/, "");
}

async function request<T>(url: string, method = "GET", payload?: unknown): Promise<T> {
  const response = await fetch(url, {
    method,
    headers: payload === undefined ? undefined : { "Content-Type": "application/json" },
    body: payload === undefined ? undefined : JSON.stringify(payload),
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    const detail = error.detail ?? error.message ?? response.statusText;
    throw new Error(shortMessage(typeof detail === "string" ? detail : JSON.stringify(detail)));
  }
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}
