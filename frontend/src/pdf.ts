import { GlobalWorkerOptions, getDocument, type PDFDocumentLoadingTask, type PDFDocumentProxy } from "pdfjs-dist";
import workerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import { documentFileUrl } from "./api.ts";

// The worker and every data file are served from this app (see scripts/copy-pdfjs-assets.mjs);
// PDF.js must never reach for a CDN.
GlobalWorkerOptions.workerSrc = workerUrl;

const cache = new Map<number, PDFDocumentLoadingTask>();

export function loadPdf(documentId: number): Promise<PDFDocumentProxy> {
  let task = cache.get(documentId);
  if (!task) {
    task = getDocument({
      url: documentFileUrl(documentId),
      cMapUrl: "/pdfjs/cmaps/",
      cMapPacked: true,
      standardFontDataUrl: "/pdfjs/standard_fonts/",
      iccUrl: "/pdfjs/iccs/",
      wasmUrl: "/pdfjs/wasm/",
    });
    task.promise.catch(() => cache.delete(documentId));
    cache.set(documentId, task);
  }
  return task.promise;
}

// A deleted document's file is gone; drop it so a re-upload with a reused id is not confused.
export function forgetPdf(documentId: number) {
  const task = cache.get(documentId);
  cache.delete(documentId);
  task?.destroy().catch(() => undefined);
}
