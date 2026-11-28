import type { AnswerStatus, Source, StoredMessage } from "./api.ts";
import type { AnswerResult } from "./sse.ts";

// "baglanti" exists only in the browser: the request never reached the backend.
export type UiStatus = AnswerStatus | "baglanti";

export interface UserMessage {
  key: string;
  role: "user";
  content: string;
}

export interface AssistantMessage {
  key: string;
  role: "assistant";
  content: string;
  status: UiStatus | null;
  sources: Source[];
  sourceless: boolean;
  note: string | null;
  streaming: boolean;
}

export type ChatMessage = UserMessage | AssistantMessage;

let keySeq = 0;
export const newKey = () => `m${++keySeq}`;

export function fromStored(message: StoredMessage): ChatMessage {
  if (message.role === "user") {
    return { key: `s${message.id}`, role: "user", content: message.content };
  }
  return {
    key: `s${message.id}`,
    role: "assistant",
    content: message.content,
    status: message.status,
    sources: message.payload.kaynaklar ?? [],
    sourceless: message.payload.kaynaksiz ?? false,
    note: message.payload.not ?? null,
    streaming: false,
  };
}

export function fromResult(key: string, result: AnswerResult): AssistantMessage {
  return {
    key,
    role: "assistant",
    content: result.cevap,
    status: result.durum,
    sources: result.kaynaklar,
    sourceless: result.kaynaksiz,
    note: result.not,
    streaming: false,
  };
}

export const SYSTEM_STATUSES: UiStatus[] = [
  "belge_yok",
  "belge_okunamadi",
  "model_hatasi",
  "sure_asimi",
  "durduruldu",
  "soru_siniri",
  "kota_doldu",
  "yogun",
  "baglanti",
];
