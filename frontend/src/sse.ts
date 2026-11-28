import type { AnswerStatus, Source } from "./api.ts";

// EventSource cannot POST, so the stream is read from fetch's body.

export interface AnswerResult {
  konusma_id: number;
  mesaj_id: number | null;
  durum: AnswerStatus;
  cevap: string;
  kaynaklar: Source[];
  kaynaksiz: boolean;
  not: string | null;
}

export type ChatEvent =
  | { tip: "baslangic"; konusma_id: number }
  | { tip: "durum"; durum: AnswerStatus }
  | { tip: "parca"; metin: string }
  | { tip: "son"; sonuc: AnswerResult };

export interface ChatRequest {
  soru: string;
  konusma_id: number | null;
  belge_idleri: number[] | null;
}

export class StreamError extends Error {}

function parseBlock(block: string): ChatEvent | null {
  const data = block
    .split("\n")
    .filter((line) => line.startsWith("data:"))
    .map((line) => line.slice(5).trimStart())
    .join("\n");
  return data ? (JSON.parse(data) as ChatEvent) : null;
}

export async function streamChat(
  request: ChatRequest,
  signal: AbortSignal,
  onEvent: (event: ChatEvent) => void,
): Promise<void> {
  let response: Response;
  try {
    response = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(request),
      signal,
    });
  } catch (err) {
    if (signal.aborted) throw err;
    throw new StreamError("Sunucuya ulaşılamıyor. Uygulama açık mı?");
  }
  if (!response.ok || !response.body) {
    let detail = `Soru gönderilemedi (${response.status}).`;
    try {
      const body = await response.json();
      if (typeof body?.detail === "string") detail = body.detail;
    } catch {
      // Keep the generic message.
    }
    throw new StreamError(detail);
  }

  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value.replace(/\r\n/g, "\n");
    let boundary: number;
    while ((boundary = buffer.indexOf("\n\n")) >= 0) {
      const event = parseBlock(buffer.slice(0, boundary));
      buffer = buffer.slice(boundary + 2);
      if (event) onEvent(event);
    }
  }
  const tail = parseBlock(buffer.trim());
  if (tail) onEvent(tail);
}
