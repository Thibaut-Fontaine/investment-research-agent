import type {
  Answer,
  DemoUser,
  DocumentRecord,
  EvalReport,
  EvalRun,
  Facets,
  HistoryResponse,
  ResearchQuery,
  User,
} from "./types";

const API_URL = (import.meta.env.VITE_API_URL as string | undefined) || "http://localhost:8000";

export class ApiError extends Error {
  status: number;
  code?: string;
  details?: unknown;

  constructor(message: string, status: number, code?: string, details?: unknown) {
    super(message);
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

async function request<T>(
  path: string,
  options: RequestInit = {},
  apiKey?: string | null,
): Promise<T> {
  const headers = new Headers(options.headers || {});
  if (apiKey) headers.set("X-API-Key", apiKey);
  if (options.body && !(options.body instanceof FormData)) {
    headers.set("Content-Type", "application/json");
  }
  const response = await fetch(`${API_URL}${path}`, { ...options, headers });
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    let code: string | undefined;
    let details: unknown;
    try {
      const body = await response.json();
      message = body?.error?.message || message;
      code = body?.error?.code;
      details = body?.error?.details;
    } catch {
      // Non-JSON error (proxy etc.)
    }
    throw new ApiError(message, response.status, code, details);
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export const api = {
  baseUrl: API_URL,

  me: (key: string) => request<User>("/auth/me", {}, key),

  demoUsers: () => request<{ users: DemoUser[] }>("/auth/demo-users"),

  facets: (key: string) => request<Facets>("/documents/facets", {}, key),

  documents: (
    key: string,
    params: { company?: string; doc_type?: string; fiscal_year?: string } = {},
  ) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v) qs.set(k, v);
    });
    const suffix = qs.toString() ? `?${qs}` : "";
    return request<{ items: DocumentRecord[]; total: number }>(`/documents${suffix}`, {}, key);
  },

  document: (key: string, id: string) =>
    request<DocumentRecord>(`/documents/${id}`, {}, key),

  page: (key: string, id: string, page: number) =>
    request<{ document_id: string; page_number: number; text: string; tables: unknown[] }>(
      `/documents/${id}/pages/${page}`,
      {},
      key,
    ),

  upload: (key: string, form: FormData) =>
    request<{ document: DocumentRecord; message: string }>(
      "/documents/upload",
      { method: "POST", body: form },
      key,
    ),

  ask: (key: string, question: string, filters: Record<string, unknown>) =>
    request<ResearchQuery>(
      "/research/query",
      { method: "POST", body: JSON.stringify({ question, filters }) },
      key,
    ),

  history: (key: string, limit = 50) =>
    request<HistoryResponse>(`/research/history?limit=${limit}`, {}, key),

  query: (key: string, id: string) => request<ResearchQuery>(`/research/${id}`, {}, key),

  startEvaluation: (key: string, limit: number | null, judge: boolean) =>
    request<EvalRun>(
      "/evaluation/run",
      { method: "POST", body: JSON.stringify({ limit, judge }) },
      key,
    ),

  evaluationRun: (key: string, id: string) =>
    request<EvalReport>(`/evaluation/runs/${id}`, {}, key),

  evaluationRuns: (key: string) =>
    request<{ items: EvalRun[]; total: number }>("/evaluation/runs", {}, key),
};

export function citationMap(answer: Answer | null) {
  const map = new Map<string, Answer["citations"][number]>();
  answer?.citations.forEach((c) => map.set(c.evidence_id, c));
  return map;
}

export function formatNumber(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return new Intl.NumberFormat("en-US", { maximumFractionDigits: digits }).format(value);
}

export function formatPercent(value: number | null | undefined): string {
  if (value === null || value === undefined) return "n/a";
  return `${value > 0 ? "+" : ""}${value.toFixed(2)}%`;
}

export function roleLabel(role: string): string {
  return role
    .split("_")
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");
}
