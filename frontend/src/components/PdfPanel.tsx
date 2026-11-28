import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { TextLayer, type PDFDocumentProxy, type RenderTask } from "pdfjs-dist";
import { loadPdf } from "../pdf.ts";
import { usePhone } from "../usePhone.ts";
import Icon from "./Icon.tsx";
import type { OpenSource } from "./SourceCards.tsx";

const LONG_QUOTE_CHARS = 420;
// Phone zoom steps: 1 fits the page to the screen width; the page then scrolls inside the sheet.
const ZOOMS = [1, 1.5, 2, 3];

// Phone: a few lines of the quote, faded at the bottom edge while more text follows, and a button
// to read all of it inside a taller scrolling box.
function CompactQuote({ text, page }: { text: string; page: number }) {
  const [expanded, setExpanded] = useState(false);
  const [overflow, setOverflow] = useState(false);
  const [atEnd, setAtEnd] = useState(false);
  const box = useRef<HTMLQuoteElement>(null);

  const measure = useCallback(() => {
    const el = box.current;
    if (!el) return;
    setOverflow(el.scrollHeight > el.clientHeight + 1);
    setAtEnd(el.scrollTop + el.clientHeight >= el.scrollHeight - 2);
  }, []);
  useLayoutEffect(measure, [text, expanded, measure]);

  const more = expanded || overflow;
  return (
    <section
      aria-label="Özgün metin"
      data-testid="source-quote"
      data-expanded={expanded}
      data-overflow={overflow}
      className="border-b border-rule bg-quote px-4 pt-3 pb-1"
    >
      <p className="mb-1.5 text-xs text-muted">Cevabın dayandığı metin, sayfa {page}</p>
      <div className="relative">
        <blockquote
          ref={box}
          onScroll={measure}
          tabIndex={expanded ? 0 : undefined}
          className={`border-l-2 border-accent pl-3 font-serif text-[14px] leading-relaxed whitespace-pre-line ${
            expanded ? "max-h-[45dvh] overflow-y-auto overscroll-contain" : "max-h-24 overflow-hidden"
          }`}
        >
          {text}
        </blockquote>
        {overflow && !atEnd && (
          <div
            aria-hidden="true"
            data-testid="quote-fade"
            className="pointer-events-none absolute inset-x-0 bottom-0 h-10 bg-linear-to-t from-quote to-transparent"
          />
        )}
      </div>
      {more ? (
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          aria-expanded={expanded}
          className="min-h-11 text-xs font-medium text-accent underline-offset-2 hover:underline"
        >
          {expanded ? "Kısalt" : "Tamamını göster"}
        </button>
      ) : (
        <div className="h-2" />
      )}
    </section>
  );
}

// The original text the answer relied on, above the page it came from.
function Quote({ text, page }: { text: string; page: number }) {
  const [expanded, setExpanded] = useState(false);
  const long = text.length > LONG_QUOTE_CHARS;
  return (
    <section aria-label="Özgün metin" data-testid="source-quote" className="border-b border-rule bg-quote px-4 py-3">
      <p className="mb-1.5 text-xs text-muted">Cevabın dayandığı metin, sayfa {page}</p>
      <blockquote
        className={`border-l-2 border-accent pl-3 font-serif text-[14px] leading-relaxed whitespace-pre-line ${
          long && !expanded ? "line-clamp-6" : "max-h-72 overflow-y-auto"
        }`}
      >
        {text}
      </blockquote>
      {long && (
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          aria-expanded={expanded}
          className="mt-1.5 text-xs text-accent underline-offset-2 hover:underline"
        >
          {expanded ? "Kısalt" : "Tamamını göster"}
        </button>
      )}
    </section>
  );
}

interface Props {
  source: OpenSource;
  onClose: () => void;
}

export default function PdfPanel({ source, onClose }: Props) {
  const phone = usePhone();
  const [zoom, setZoom] = useState(0);
  const [pdf, setPdf] = useState<PDFDocumentProxy | null>(null);
  const [page, setPage] = useState(source.page);
  const [error, setError] = useState<string | null>(null);
  const [rendered, setRendered] = useState<number | null>(null);
  const [width, setWidth] = useState(0);
  const frame = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const sheet = useRef<HTMLDivElement>(null);
  const textLayer = useRef<HTMLDivElement>(null);

  // A click on another card (or the same card again) jumps to that page.
  useEffect(() => setPage(source.page), [source]);

  useEffect(() => {
    let cancelled = false;
    setPdf(null);
    setError(null);
    loadPdf(source.documentId).then(
      (doc) => !cancelled && setPdf(doc),
      () => !cancelled && setError("PDF açılamadı. Belge silinmiş olabilir."),
    );
    return () => {
      cancelled = true;
    };
  }, [source.documentId]);

  useEffect(() => {
    const el = frame.current;
    if (!el) return;
    const observer = new ResizeObserver(([entry]) => setWidth(Math.floor(entry.contentRect.width)));
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (!pdf || !canvas.current || !textLayer.current || width === 0) return;
    const target = Math.min(Math.max(page, 1), pdf.numPages);
    let task: RenderTask | null = null;
    let text: TextLayer | null = null;
    let cancelled = false;
    setRendered(null);
    textLayer.current.replaceChildren();
    pdf.getPage(target).then((p) => {
      if (cancelled || !canvas.current || !textLayer.current) return;
      const base = p.getViewport({ scale: 1 });
      const viewport = p.getViewport({ scale: (width * (phone ? ZOOMS[zoom] : 1)) / base.width });
      const ratio = window.devicePixelRatio || 1;
      const el = canvas.current;
      el.width = Math.floor(viewport.width * ratio);
      el.height = Math.floor(viewport.height * ratio);
      el.style.width = `${Math.floor(viewport.width)}px`;
      el.style.height = `${Math.floor(viewport.height)}px`;
      // The text layer sizes and places its spans from this variable (see .textLayer in index.css).
      sheet.current?.style.setProperty("--total-scale-factor", String(viewport.scale));
      task = p.render({
        canvas: el,
        viewport,
        transform: ratio !== 1 ? [ratio, 0, 0, ratio, 0, 0] : undefined,
      });
      text = new TextLayer({ textContentSource: p.streamTextContent(), container: textLayer.current, viewport });
      task.promise.then(
        () => !cancelled && setRendered(target),
        () => undefined, // Cancelled by a newer render.
      );
      // Selectable text is a convenience; a page whose text cannot be laid out still shows.
      text.render().catch(() => undefined);
    });
    return () => {
      cancelled = true;
      task?.cancel();
      text?.cancel();
    };
  }, [pdf, page, width, zoom, phone]);

  // On a phone the sheet covers the page, so the browser's back button closes it: opening adds a
  // history entry, and closing from the sheet goes back over it.
  const pushed = useRef(false);
  useEffect(() => {
    if (!phone) return;
    history.pushState({ kaynak: true }, "");
    pushed.current = true;
    const onPop = () => {
      pushed.current = false;
      onClose();
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, [phone, onClose]);
  const close = useCallback(() => {
    if (pushed.current) history.back();
    else onClose();
  }, [onClose]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && close();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [close]);

  // Focus moves into the window while it is open and goes back to the citation that opened it.
  const dialog = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const opener = document.activeElement as HTMLElement | null;
    dialog.current?.focus({ preventScroll: true });
    return () => opener?.focus({ preventScroll: true });
  }, []);

  const total = pdf?.numPages ?? null;

  const page_ = (
    <div ref={frame} className="mx-auto w-full">
      {error ? (
        <p className="flex items-center gap-2 text-sm text-error">
          <Icon name="alert" />
          {error}
        </p>
      ) : (
        <div
          ref={sheet}
          className={`relative w-fit bg-white shadow-[0_1px_4px_rgba(0,0,0,0.14)] [--scale-round-x:1px] [--scale-round-y:1px] ${
            rendered === null ? "opacity-40" : ""
          }`}
        >
          <canvas ref={canvas} className="block" />
          <div ref={textLayer} className="textLayer" />
        </div>
      )}
      {!error && page !== source.page && (
        <button
          type="button"
          onClick={() => setPage(source.page)}
          className="mt-3 text-xs text-accent underline-offset-2 hover:underline max-md:min-h-11"
        >
          Kaynak sayfasına dön ({source.page})
        </button>
      )}
    </div>
  );

  if (phone) {
    const tool = "grid size-11 place-items-center rounded-lg hover:bg-raised disabled:opacity-30";
    return (
      <div
        ref={dialog}
        role="dialog"
        aria-modal="true"
        aria-label={`Kaynak: ${source.fileName}, sayfa ${source.page}`}
        tabIndex={-1}
        data-testid="pdf-panel"
        data-layout="sheet"
        data-document-id={source.documentId}
        data-page={rendered ?? ""}
        className="source-sheet fixed inset-0 z-40 flex flex-col bg-sheet outline-none"
      >
        <header className="flex shrink-0 items-center gap-1 border-b border-rule py-1 pr-3 pl-1">
          <button
            type="button"
            onClick={close}
            aria-label="PDF panelini kapat"
            className="flex min-h-11 items-center gap-1 rounded-lg pr-3 pl-2 text-sm font-medium text-accent hover:bg-raised"
          >
            <Icon name="left" className="size-5" />
            Geri
          </button>
          {source.number ? (
            <span
              className="grid size-6 shrink-0 place-items-center rounded-full bg-accent text-xs font-semibold text-on-accent tabular-nums"
              aria-label={`${source.number}. kaynak`}
            >
              {source.number}
            </span>
          ) : null}
          <p className="min-w-0 flex-1 truncate text-sm font-semibold" title={source.fileName}>{source.fileName}</p>
        </header>
        {source.quote && (
          <CompactQuote key={`${source.documentId}-${source.page}-${source.number}`} text={source.quote} page={source.page} />
        )}
        <div className="min-h-0 flex-1 overflow-auto overscroll-contain bg-raised p-2">{page_}</div>
        <nav
          aria-label="Sayfa ve yakınlaştırma"
          className="flex shrink-0 items-center justify-between border-t border-rule px-1 pt-1 pb-[max(0.25rem,env(safe-area-inset-bottom))] text-sm"
        >
          <div className="flex items-center">
            <button type="button" aria-label="Önceki sayfa" disabled={page <= 1} onClick={() => setPage((p) => p - 1)} className={tool}>
              <Icon name="left" className="size-5" />
            </button>
            <span className="min-w-[3.75rem] text-center tabular-nums text-muted">
              {page}
              {total !== null && ` / ${total}`}
            </span>
            <button
              type="button"
              aria-label="Sonraki sayfa"
              disabled={total === null || page >= total}
              onClick={() => setPage((p) => p + 1)}
              className={tool}
            >
              <Icon name="chevron" className="size-5" />
            </button>
          </div>
          <div className="flex items-center" data-testid="zoom" data-zoom={ZOOMS[zoom]}>
            <button type="button" aria-label="Uzaklaştır" disabled={zoom === 0} onClick={() => setZoom((z) => z - 1)} className={tool}>
              <Icon name="minus" className="size-5" />
            </button>
            <button
              type="button"
              aria-label="Genişliğe sığdır"
              disabled={zoom === 0}
              onClick={() => setZoom(0)}
              className="flex min-h-11 items-center gap-1 rounded-lg px-2 tabular-nums text-muted hover:bg-raised disabled:opacity-60"
            >
              <Icon name="fit" className="size-4" />
              %{Math.round(ZOOMS[zoom] * 100)}
            </button>
            <button
              type="button"
              aria-label="Yakınlaştır"
              disabled={zoom === ZOOMS.length - 1}
              onClick={() => setZoom((z) => z + 1)}
              className={tool}
            >
              <Icon name="plus" className="size-5" />
            </button>
          </div>
        </nav>
      </div>
    );
  }

  return (
    // A centered window over a dimmed chat: the conversation stays in view behind it.
    <div className="source-backdrop fixed inset-0 z-40 grid place-items-center bg-black/45 p-4" onClick={close}>
    <div
      ref={dialog}
      role="dialog"
      aria-modal="true"
      aria-label={`Kaynak: ${source.fileName}, sayfa ${source.page}`}
      tabIndex={-1}
      onClick={(e) => e.stopPropagation()}
      data-testid="pdf-panel"
      data-document-id={source.documentId}
      data-page={rendered ?? ""}
      className="source-window flex max-h-[min(48rem,calc(100dvh-3rem))] w-[min(46rem,100%)] flex-col overflow-hidden rounded-2xl border border-rule bg-sheet shadow-2xl outline-none"
    >
      <header className="flex items-center gap-2 border-b border-rule px-4 py-2.5">
        {source.number ? (
          <span
            className="grid size-6 shrink-0 place-items-center rounded-full bg-accent text-xs font-semibold text-on-accent tabular-nums"
            aria-label={`${source.number}. kaynak`}
          >
            {source.number}
          </span>
        ) : (
          <Icon name="file" className="size-4 text-muted" />
        )}
        <div className="min-w-0 flex-1">
          <p className="truncate text-sm font-semibold" title={source.fileName}>{source.fileName}</p>
        </div>
        <nav className="flex items-center gap-0.5 text-sm" aria-label="Sayfa">
          <button
            type="button"
            aria-label="Önceki sayfa"
            disabled={page <= 1}
            onClick={() => setPage((p) => p - 1)}
            className="rounded-lg p-1 hover:bg-raised disabled:opacity-30"
          >
            <Icon name="left" />
          </button>
          <span className="min-w-[4.5rem] text-center tabular-nums text-muted">
            {page}
            {total !== null && ` / ${total}`}
          </span>
          <button
            type="button"
            aria-label="Sonraki sayfa"
            disabled={total === null || page >= total}
            onClick={() => setPage((p) => p + 1)}
            className="rounded-lg p-1 hover:bg-raised disabled:opacity-30"
          >
            <Icon name="chevron" />
          </button>
        </nav>
        <button
          type="button"
          onClick={close}
          aria-label="PDF panelini kapat"
          title="Kapat (Esc)"
          className="rounded-lg p-1 text-muted hover:bg-raised hover:text-ink"
        >
          <Icon name="x" />
        </button>
      </header>
      {source.quote && <Quote key={`${source.documentId}-${source.page}-${source.number}`} text={source.quote} page={source.page} />}
      <div className="min-h-0 shrink overflow-auto bg-raised p-3 sm:p-4">{page_}</div>
    </div>
    </div>
  );
}
