// Typed wrappers for the backend's /api endpoints. Field names mirror the JSON exactly.

export type DocumentStatus =
  | "kuyrukta"
  | "isleniyor"
  | "hazir"
  | "kismi"
  | "okunamadi"
  | "sifreli"
  | "bozuk"
  | "hata";

export interface DocumentInfo {
  id: number;
  file_name: string;
  sha256: string;
  status: DocumentStatus;
  page_count: number;
  unreadable_pages: number[];
  blank_pages: number[];
  chunk_count: number;
  error: string | null;
  created_at: string;
  updated_at: string;
  searchable: boolean;
}

export interface Health {
  status: "ok" | "degraded";
  ollama: {
    // "ollama" (local) or "openai_compat" (hosted provider such as Groq).
    provider?: string;
    reachable: boolean;
    model: string;
    model_available: boolean;
    error: string | null;
  };
  embedding: { loaded: boolean };
  tokenizer: { loaded: boolean };
  index: { reindex_required: boolean; searchable_documents: number };
  documents: { max_upload_mb: number };
}

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch {
    throw new ApiError(0, "Sunucuya ulaşılamıyor. Uygulama açık mı?");
  }
  if (!response.ok) {
    let detail = `İstek başarısız (${response.status})`;
    try {
      const body = await response.json();
      if (typeof body?.detail === "string") detail = body.detail;
    } catch {
      // Body is not JSON; keep the generic message.
    }
    throw new ApiError(response.status, detail);
  }
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}

export const getHealth = () => request<Health>("/api/health");

// Multi-user (public) mode only; a local install answers {mod: "single"}.
export type SessionInfo =
  | { mod: "single" }
  | {
      mod: "multi";
      belge_sayisi: number;
      belge_siniri: number;
      kalan_soru: number;
      soru_siniri: number;
      max_upload_mb: number;
      max_sayfa: number;
      silinme_saat: number;
      site_kotasi_doldu: boolean;
    };

export const getSession = () => request<SessionInfo>("/api/oturum");

// Deletes every document and conversation of this visitor now and ends the session.
export const deleteSession = () => request<void>("/api/oturum", { method: "DELETE" });

export const listDocuments = () => request<DocumentInfo[]>("/api/documents");

export const deleteDocument = (id: number) =>
  request<void>(`/api/documents/${id}`, { method: "DELETE" });

export const documentFileUrl = (id: number) => `/api/documents/${id}/file`;

export interface UploadResult {
  document: DocumentInfo;
  created: boolean;
}

// The backend takes the raw PDF as the request body (no multipart).
export const uploadDocument = (file: File) =>
  request<UploadResult>(`/api/documents?file_name=${encodeURIComponent(file.name)}`, {
    method: "POST",
    headers: { "content-type": "application/pdf" },
    body: file,
  });

export type ModelStatus = "cevaplandi" | "bilgi_yok" | "aciklama_iste";
export type SystemStatus =
  | "belge_yok"
  | "belge_okunamadi"
  | "model_hatasi"
  | "sure_asimi"
  | "durduruldu"
  | "soru_siniri"
  | "kota_doldu"
  | "yogun";
export type AnswerStatus = ModelStatus | SystemStatus;

export interface Source {
  kimlik: string;
  parca_id: number;
  belge_id: number;
  belge: string;
  sayfa: number;
  sayfa_etiketi: string | null;
  metin: string;
  komsu: boolean;
}

export interface Conversation {
  id: number;
  title: string;
  created_at: string;
  updated_at: string;
}

export interface MessagePayload {
  kaynaklar?: Source[];
  kaynaksiz?: boolean;
  not?: string | null;
}

export interface StoredMessage {
  id: number;
  conversation_id: number;
  role: "user" | "assistant";
  content: string;
  status: AnswerStatus | null;
  payload: MessagePayload;
  created_at: string;
}

export const listConversations = () => request<Conversation[]>("/api/conversations");

export const getConversation = (id: number) =>
  request<Conversation & { mesajlar: StoredMessage[] }>(`/api/conversations/${id}`);

export const deleteConversation = (id: number) =>
  request<void>(`/api/conversations/${id}`, { method: "DELETE" });
