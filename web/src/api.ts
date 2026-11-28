// Typed client for every endpoint in server/app.py.

import type {
  Conversation,
  ConversationPatch,
  ConversationWithMessages,
  Health,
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
  /** Set when the API refused because the model isn't ready yet (503). */
  readonly modelStatus: string | null;
  constructor(status: number, message: string, modelStatus: string | null = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.modelStatus = modelStatus;
  }
}

/** The server could not be reached at all (down, wrong address, offline). */
export class NetworkError extends Error {
  constructor(message = "Can't reach the server") {
    super(message);
    this.name = "NetworkError";
  }
}

/** A proxy in front of the API (Vite in development, nginx in Docker) answers
 * 502/503/504 when the API behind it is down: that means "unreachable" too.
 * The API's OWN 503 ("model not ready") carries an X-Model-Status header. */
export function isUnreachable(res: Response): boolean {
  return [502, 503, 504].includes(res.status) && !res.headers.has("X-Model-Status");
}

/** Turn an error response into an ApiError. */
export async function apiError(res: Response): Promise<ApiError> {
  return new ApiError(res.status, await errorMessage(res), res.headers.get("X-Model-Status"));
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
  if (isUnreachable(res)) throw new NetworkError();
  if (!res.ok) throw await apiError(res);
  return (await res.json()) as T;
}

const json = (body: unknown): RequestInit => ({ body: JSON.stringify(body) });

export const api = {
  health: () => request<Health>("/api/health"),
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
