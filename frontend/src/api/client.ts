import type {
  ClassificationResponse,
  ClusteringResponse,
  DocumentItem,
  DuplicateResponse,
  RAGResponse,
  SearchResponse,
  SimilarDocument,
} from "../types";

const API_KEY_STORAGE = "eks_api_key";

export function getStoredApiKey(): string {
  return localStorage.getItem(API_KEY_STORAGE) ?? "";
}

export function setStoredApiKey(key: string): void {
  if (key.trim()) {
    localStorage.setItem(API_KEY_STORAGE, key.trim());
  } else {
    localStorage.removeItem(API_KEY_STORAGE);
  }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  const apiKey = getStoredApiKey();
  if (apiKey) {
    headers.set("X-API-Key", apiKey);
  }
  if (!(init.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const res = await fetch(path, { ...init, headers });
  if (!res.ok) {
    const text = await res.text();
    let detail = text;
    try {
      const parsed = JSON.parse(text);
      detail = parsed.detail || text;
    } catch {
      // keep raw text
    }
    throw new Error(`${res.status}: ${detail}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => request<{ status: string; app: string; env: string }>("/health"),

  listDocuments: (params?: { author?: string; category?: string; source?: string }) => {
    const sp = new URLSearchParams();
    if (params?.author) sp.set("author", params.author);
    if (params?.category) sp.set("category", params.category);
    if (params?.source) sp.set("source", params.source);
    const qs = sp.toString();
    return request<DocumentItem[]>(`/api/v1/documents${qs ? `?${qs}` : ""}`);
  },

  uploadDocument: (formData: FormData) =>
    request<{ document: DocumentItem; is_exact_duplicate: boolean; duplicate_of_id?: string | null }>(
      "/api/v1/documents/upload",
      { method: "POST", body: formData }
    ),

  deleteDocument: (documentId: string) =>
    request<{ deleted: boolean; document_id: string }>(`/api/v1/documents/${documentId}`, {
      method: "DELETE",
    }),

  search: (payload: {
    query: string;
    top_k?: number;
    mode?: "hybrid" | "semantic" | "keyword";
    author?: string;
    category?: string;
    source?: string;
  }) =>
    request<SearchResponse>("/api/v1/search", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  askRag: (payload: {
    query: string;
    top_k?: number;
    author?: string;
    category?: string;
    source?: string;
  }) =>
    request<RAGResponse>("/api/v1/rag/ask", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  similarDocuments: (documentId: string, topK = 5) =>
    request<SimilarDocument[]>(`/api/v1/documents/${documentId}/similar?top_k=${topK}`),

  detectDuplicates: (threshold = 0.92) =>
    request<DuplicateResponse>(`/api/v1/nlp/duplicates?threshold=${threshold}`, {
      method: "POST",
    }),

  clusterDocuments: (minClusterSize = 2) =>
    request<ClusteringResponse>("/api/v1/nlp/cluster", {
      method: "POST",
      body: JSON.stringify({ min_cluster_size: minClusterSize }),
    }),

  classify: (payload: { document_id?: string; text?: string; update_document?: boolean }) =>
    request<ClassificationResponse>("/api/v1/nlp/classify", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  runEvaluation: (topK = 5) =>
    request<Record<string, unknown>>(`/api/v1/evaluate/run?top_k=${topK}`, {
      method: "POST",
    }),

  getDashboard: () => request<Record<string, unknown>>("/api/v1/evaluate/dashboard"),
};
