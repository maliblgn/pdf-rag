import type { DocumentInfo, DocumentStatus } from "./api.ts";

export const STATUS_LABELS: Record<DocumentStatus, string> = {
  kuyrukta: "Sırada",
  isleniyor: "Hazırlanıyor",
  hazir: "Hazır",
  kismi: "Kısmen okundu",
  okunamadi: "Okunamadı",
  sifreli: "Parola korumalı",
  bozuk: "Bozuk dosya",
  hata: "Hazırlanamadı",
};

export const PENDING_STATUSES: DocumentStatus[] = ["kuyrukta", "isleniyor"];

export const isPending = (d: DocumentInfo) => PENDING_STATUSES.includes(d.status);

// Compresses [3,4,5,9] to "3–5, 9" so long page lists stay readable.
export function pageRanges(pages: number[]): string {
  const sorted = [...pages].sort((a, b) => a - b);
  const parts: string[] = [];
  let start = sorted[0];
  let prev = sorted[0];
  for (const page of sorted.slice(1).concat([NaN])) {
    if (page === prev + 1) {
      prev = page;
      continue;
    }
    parts.push(start === prev ? `${start}` : `${start}–${prev}`);
    start = prev = page;
  }
  return pages.length ? parts.join(", ") : "";
}
