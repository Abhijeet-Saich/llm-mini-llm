// Typed client for every endpoint in server/app.py.

import type {
  Conversation,
  ConversationPatch,
  ConversationWithMessages,
  ModelInfo,
  NewConversation,
  Persona,
  TokenPiece,
} from "./types";

/** "" = same origin (Vite proxy in development, the same server in Docker). */
export const API_BASE: string = import.meta.env.VITE_API_BASE ?? "";

/** The server answered, but with an error status. */
export class ApiError extends Error {
  readonly status: number;
  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

/** The server could not be reached at all (down, wrong address, offline). */
export class NetworkError extends Error {
  constructor(message = "Can't reach the server") {
    super(message);
    this.name = "NetworkError";
  }
}

/** A proxy in front of the API (Vite in development, or a reverse proxy) answers
 * 502/503/504 when the API behind it is down: that means "unreachable" too. */
export function isGatewayError(status: number): boolean {
  return status === 502 || status === 503 || status === 504;
}

export function url(path: string): string {
  return `${API_BASE}${path}`;
}

/** Turn a FastAPI error body ({detail: "..."} or a validation list) into text. */
export async function errorMessage(res: Response): Promise<string> {
  try {
    const body: unknown = await res.json();
    if (body && typeof body === "object" && "detail" in body) {
      const detail = (body as { detail: unknown }).detail;
      if (typeof detail === "string") return detail;
      if (Array.isArray(detail)) {
        return detail
          .map((d) => (d && typeof d === "object" && "msg" in d ? String(d.msg) : String(d)))
          .join("; ");
      }
    }
  } catch {
    // not JSON
  }
  return `${res.status} ${res.statusText}`;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(url(path), {
      ...init,
      headers: init?.body ? { "Content-Type": "application/json", ...init.headers } : init?.headers,
    });
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") throw e;
    throw new NetworkError();
  }
  if (isGatewayError(res.status)) throw new NetworkError();
  if (!res.ok) throw new ApiError(res.status, await errorMessage(res));
  return (await res.json()) as T;
}

const json = (body: unknown): RequestInit => ({ body: JSON.stringify(body) });

export const api = {
  health: () => request<{ ok: boolean }>("/api/health"),
  info: () => request<ModelInfo>("/api/info"),
  personas: () => request<Persona[]>("/api/personas"),
  tokenize: (text: string, signal?: AbortSignal) =>
    request<TokenPiece[]>("/api/tokenize", { method: "POST", signal, ...json({ text }) }),

  listConversations: () => request<Conversation[]>("/api/conversations"),
  createConversation: (body: NewConversation) =>
    request<Conversation>("/api/conversations", { method: "POST", ...json(body) }),
  getConversation: (id: string) =>
    request<ConversationWithMessages>(`/api/conversations/${encodeURIComponent(id)}`),
  updateConversation: (id: string, patch: ConversationPatch) =>
    request<Conversation>(`/api/conversations/${encodeURIComponent(id)}`, {
      method: "PATCH",
      ...json(patch),
    }),
  deleteConversation: (id: string) =>
    request<{ ok: boolean }>(`/api/conversations/${encodeURIComponent(id)}`, { method: "DELETE" }),
};
