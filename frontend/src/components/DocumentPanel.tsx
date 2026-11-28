import { useRef, useState, type DragEvent } from "react";
import { ApiError, deleteDocument, uploadDocument, type DocumentInfo, type DocumentStatus } from "../api.ts";
import { STATUS_LABELS, isPending, pageRanges } from "../documents.ts";
import { useVoice } from "../voice.ts";
import Icon, { type IconName } from "./Icon.tsx";

interface Notice {
  id: number;
  tone: "info" | "error";
  text: string;
}

interface Props {
  documents: DocumentInfo[];
  selected: Set<number>;
  maxUploadMb: number | null;
  onToggle: (id: number) => void;
  onClear: () => void;
  onChanged: () => void;
}

// Every status carries an icon as well as a color, so it never depends on color alone.
const STATUS_LOOK: Partial<Record<DocumentStatus, { icon: IconName; tone: string }>> = {
  hazir: { icon: "check", tone: "text-ok" },
  kismi: { icon: "alert", tone: "text-warn" },
  kuyrukta: { icon: "clock", tone: "text-muted" },
  isleniyor: { icon: "spinner", tone: "text-accent" },
};
const FAILED_LOOK = { icon: "x" as IconName, tone: "text-error" };

let noticeSeq = 0;

export default function DocumentPanel({
  documents,
  selected,
  maxUploadMb,
  onToggle,
  onClear,
  onChanged,
}: Props) {
  const input = useRef<HTMLInputElement>(null);
  const { pick } = useVoice();
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(0);
  const [notices, setNotices] = useState<Notice[]>([]);
  const [confirming, setConfirming] = useState<number | null>(null);

  const notify = (tone: Notice["tone"], text: string) =>
    setNotices((list) => [...list.slice(-3), { id: ++noticeSeq, tone, text }]);

  async function upload(files: File[]) {
    for (const file of files) {
      if (!file.name.toLowerCase().endsWith(".pdf") && file.type !== "application/pdf") {
        notify("error", `${file.name}: yalnızca PDF yüklenebilir.`);
        continue;
      }
      if (maxUploadMb && file.size > maxUploadMb * 1024 * 1024) {
        notify("error", `${file.name}: dosya ${maxUploadMb} MB sınırını aşıyor.`);
        continue;
      }
      setUploading((n) => n + 1);
      try {
        const result = await uploadDocument(file);
        if (!result.created && result.document.status !== "hata") {
          const same = result.document.file_name;
          notify("info", same === file.name
            ? `${file.name} zaten yüklü.`
            : `${file.name} zaten yüklü (aynı içerik: ${same}).`);
        }
      } catch (err) {
        // Size, page, document-count and daily limits come with the backend's own Turkish wording.
        const limit = err instanceof ApiError && [409, 413, 429].includes(err.status);
        const message = limit
          ? err.message
          : err instanceof ApiError && err.status === 415
            ? "dosya PDF değil."
            : err instanceof Error ? err.message : "yüklenemedi.";
        notify("error", `${file.name}: ${message}`);
      } finally {
        setUploading((n) => n - 1);
        onChanged();
      }
    }
  }

  async function remove(doc: DocumentInfo) {
    setConfirming(null);
    try {
      await deleteDocument(doc.id);
    } catch (err) {
      notify("error", `${doc.file_name}: ${err instanceof Error ? err.message : "silinemedi."}`);
    }
    onChanged();
  }

  function onDrop(event: DragEvent) {
    event.preventDefault();
    setDragging(false);
    upload(Array.from(event.dataTransfer.files));
  }

  return (
    <section
      aria-labelledby="docs-heading"
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDragging(false);
      }}
      onDrop={onDrop}
      className={`relative flex min-h-0 flex-1 basis-0 flex-col ${dragging ? "bg-accent-soft/60" : ""}`}
    >
      {dragging && (
        <div className="pointer-events-none absolute inset-2 z-10 grid place-items-center rounded-xl border-2 border-dashed border-accent text-sm font-medium text-accent">
          {pick("PDF'leri buraya bırakın", "PDF'leri buraya bırak")}
        </div>
      )}

      <div className="flex items-center gap-1.5 border-t border-rule pt-3 pr-2 pb-2 pl-4">
        <h2 id="docs-heading" className="font-semibold">Belgeler</h2>
        <span className="text-sm text-muted tabular-nums">{documents.length}</span>
        {selected.size > 0 && (
          <button
            type="button"
            onClick={onClear}
            aria-label={`${selected.size} belge seçili. Seçimi temizle, hepsinde ara`}
            title="Seçimi temizle, hepsinde ara"
            className="ml-1 flex items-center gap-1 rounded-full bg-accent-soft py-0.5 pr-1.5 pl-2 text-xs font-medium text-accent hover:bg-accent hover:text-on-accent"
          >
            {selected.size} seçili
            <Icon name="x" className="size-3" />
          </button>
        )}
        <button
          type="button"
          onClick={() => input.current?.click()}
          aria-label={uploading > 0 ? "Yükleniyor. PDF ekle" : "PDF ekle"}
          title={pick("PDF ekle (ya da dosyayı panele sürükleyin)", "PDF ekle (ya da dosyayı panele sürükle)")}
          className="ml-auto flex items-center gap-1 rounded-lg px-2 py-1 text-sm font-medium text-accent hover:bg-accent-soft max-md:min-h-11 max-md:px-3"
        >
          <Icon name={uploading > 0 ? "spinner" : "plus"} className="size-3.5" />
          Ekle
        </button>
      </div>

      <div>
        <input
          ref={input}
          type="file"
          accept="application/pdf,.pdf"
          multiple
          hidden
          data-testid="upload-input"
          onChange={(e) => {
            upload(Array.from(e.target.files ?? []));
            e.target.value = "";
          }}
        />
      </div>

      {notices.length > 0 && (
        <ul className="mx-3 mb-2 space-y-1" aria-live="polite">
          {notices.map((n) => (
            <li
              key={n.id}
              data-testid="upload-notice"
              className={`flex items-start gap-2 rounded-lg px-2.5 py-1.5 text-xs ${
                n.tone === "error" ? "bg-error-soft text-error" : "bg-accent-soft text-accent"
              }`}
            >
              <Icon name={n.tone === "error" ? "alert" : "check"} className="mt-px size-3.5" />
              <span className="flex-1">{n.text}</span>
              <button
                type="button"
                aria-label="Bildirimi kapat"
                className="shrink-0 opacity-70 hover:opacity-100 max-md:-my-2 max-md:grid max-md:size-11 max-md:place-items-center"
                onClick={() => setNotices((list) => list.filter((x) => x.id !== n.id))}
              >
                <Icon name="x" className="size-3.5" />
              </button>
            </li>
          ))}
        </ul>
      )}

      <ul className="min-h-0 flex-1 overflow-y-auto px-2 pb-3" data-testid="document-list">
        {documents.length === 0 && (
          <li className="px-2 py-2 text-sm text-muted">Henüz belge yok.</li>
        )}
        {documents.map((doc) => {
          const look = STATUS_LOOK[doc.status] ?? FAILED_LOOK;
          const checked = selected.has(doc.id);
          return (
            <li
              key={doc.id}
              data-testid="document-row"
              data-status={doc.status}
              className={`group relative rounded-lg ${checked ? "bg-raised" : "hover:bg-raised"}`}
            >
              {checked && <span className="absolute inset-y-2 left-0 w-0.5 rounded-full bg-accent" aria-hidden="true" />}
              <div className="flex items-start gap-1 py-2 pr-2 pl-2.5">
                <label
                  htmlFor={`doc-${doc.id}`}
                  className={`flex min-w-0 flex-1 items-start gap-2.5 ${doc.searchable ? "cursor-pointer" : ""}`}
                >
                  <Icon name="file" className={`mt-0.5 size-4 ${checked ? "text-accent" : "text-muted"}`} />
                  <div className="min-w-0 flex-1">
                    <div className={`truncate text-sm ${checked ? "font-medium" : ""}`} title={doc.file_name}>
                      {doc.file_name}
                    </div>
                    <div className="mt-0.5 flex items-center text-xs text-muted">
                      <span className={`flex items-center gap-1 ${look.tone}`}>
                        <Icon name={look.icon} className="size-3" />
                        {STATUS_LABELS[doc.status]}
                      </span>
                      {doc.page_count > 0 && <>, {doc.page_count} sayfa</>}
                    </div>
                    {doc.unreadable_pages.length > 0 && (
                      <div className="mt-1 text-xs text-warn">
                        Okunamayan sayfalar: {pageRanges(doc.unreadable_pages)}
                      </div>
                    )}
                    {doc.error && !doc.searchable && !isPending(doc) && (
                      <div className="mt-1 text-xs text-error">{doc.error}</div>
                    )}
                  </div>
                </label>
                {confirming === doc.id ? (
                  <div className="flex shrink-0 gap-1 text-xs">
                    <button
                      type="button"
                      className="rounded-md bg-error px-2 py-0.5 font-medium text-sheet max-md:min-h-11 max-md:px-3"
                      onClick={() => remove(doc)}
                    >
                      Sil
                    </button>
                    <button type="button" className="px-1 text-muted hover:text-ink max-md:min-h-11 max-md:px-2" onClick={() => setConfirming(null)}>
                      Vazgeç
                    </button>
                  </div>
                ) : (
                  <button
                    type="button"
                    aria-label={`${doc.file_name} belgesini sil`}
                    disabled={doc.status === "isleniyor"}
                    title={doc.status === "isleniyor" ? "Hazırlık bitince silinebilir" : "Sil"}
                    className="mt-0.5 shrink-0 rounded p-0.5 text-muted opacity-0 group-hover:opacity-100 hover:text-error focus:opacity-100 disabled:cursor-not-allowed [@media(hover:none)]:opacity-100 max-md:-my-2 max-md:grid max-md:size-11 max-md:place-items-center"
                    onClick={() => setConfirming(doc.id)}
                  >
                    <Icon name="trash" className="size-3.5" />
                  </button>
                )}
                <label className={`shrink-0 p-0.5 max-md:-my-2 max-md:grid max-md:size-11 max-md:place-items-center ${doc.searchable ? "cursor-pointer" : ""}`}>
                  <input
                    id={`doc-${doc.id}`}
                    type="checkbox"
                    className="peer sr-only"
                    aria-label={`${doc.file_name} kapsama dahil`}
                    disabled={!doc.searchable}
                    checked={checked}
                    onChange={() => onToggle(doc.id)}
                  />
                  <span
                    aria-hidden="true"
                    className="grid size-[18px] place-items-center rounded-md border-[1.5px] border-muted/50 text-on-accent peer-checked:border-accent peer-checked:bg-accent peer-focus-visible:outline-2 peer-focus-visible:outline-offset-2 peer-focus-visible:outline-accent peer-disabled:border-dashed peer-disabled:opacity-50"
                  >
                    {checked && <Icon name="check" className="size-3" />}
                  </span>
                </label>
              </div>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
