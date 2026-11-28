import { useState } from "react";
import type { SessionInfo } from "../api.ts";
import { resetPhrase } from "../resetTime.ts";
import Icon from "./Icon.tsx";

type Multi = Extract<SessionInfo, { mod: "multi" }>;

// One quiet line above the question box: what is left today and how many documents are in use.
export function SessionBar({ session }: { session: Multi }) {
  const documents = `${session.belge_sayisi}/${session.belge_siniri} belge`;
  const text = session.site_kotasi_doldu
    ? `Sitenin bugünkü kotası doldu; ${resetPhrase()} yenilenir`
    : session.kalan_soru > 0
      ? `Bugün ${session.kalan_soru} soru hakkın kaldı`
      : `Bugünkü soru hakkın doldu; ${resetPhrase()} yenilenir`;
  const empty = session.site_kotasi_doldu || session.kalan_soru === 0;
  return (
    <p
      data-testid="session-bar"
      className={`mb-1.5 flex items-center gap-1.5 px-2 text-xs ${empty ? "text-warn" : "text-muted"}`}
    >
      <Icon name={empty ? "clock" : "chat"} className="size-3.5" />
      <span>
        {text} · {documents}
      </span>
    </p>
  );
}

interface FooterProps {
  session: Multi;
  onDelete: () => Promise<void>;
  onPrivacy: () => void;
}

// Under the library: when everything is deleted, and a way to delete it now.
export function SessionFooter({ session, onDelete, onPrivacy }: FooterProps) {
  const [confirming, setConfirming] = useState(false);
  const [state, setState] = useState<"idle" | "deleting" | "done" | "error">("idle");

  async function remove() {
    setConfirming(false);
    setState("deleting");
    try {
      await onDelete();
      setState("done");
    } catch {
      setState("error");
    }
  }

  return (
    <section aria-label="Verilerin" data-testid="session-footer" className="shrink-0 border-t border-rule px-4 pt-2.5 pb-3 text-xs">
      <p className="flex items-start gap-1.5 text-muted">
        <Icon name="clock" className="mt-px size-3.5" />
        <span>
          Belgelerin {session.silinme_saat} saat sonra otomatik silinir.{" "}
          <button type="button" onClick={onPrivacy} className="text-accent underline-offset-2 hover:underline max-md:py-2">
            Gizlilik
          </button>
        </span>
      </p>
      {confirming ? (
        <div className="mt-2 rounded-lg bg-error-soft p-2.5 text-error" role="group" aria-label="Silmeyi onayla">
          <p className="font-medium">Bütün belgelerin ve konuşmaların silinsin mi?</p>
          <p className="mt-0.5 opacity-80">Bu işlem geri alınamaz.</p>
          <div className="mt-2 flex gap-2">
            <button
              type="button"
              onClick={remove}
              className="rounded-md bg-error px-3 py-1 font-medium text-sheet max-md:min-h-11"
            >
              Hepsini sil
            </button>
            <button
              type="button"
              onClick={() => setConfirming(false)}
              className="rounded-md px-2 py-1 text-ink hover:bg-sheet/60 max-md:min-h-11"
            >
              Vazgeç
            </button>
          </div>
        </div>
      ) : (
        <button
          type="button"
          onClick={() => setConfirming(true)}
          disabled={state === "deleting"}
          className="mt-1.5 flex items-center gap-1.5 rounded-md py-1 text-muted hover:text-error disabled:opacity-60 max-md:min-h-11"
        >
          <Icon name={state === "deleting" ? "spinner" : "trash"} className="size-3.5" />
          Belgelerimi şimdi sil
        </button>
      )}
      {state === "done" && (
        <p role="status" className="mt-1 flex items-center gap-1.5 text-ok">
          <Icon name="check" className="size-3.5" />
          Belgelerin ve konuşmaların silindi.
        </p>
      )}
      {state === "error" && (
        <p role="alert" className="mt-1 text-error">Silinemedi. Bağlantını kontrol edip yeniden dene.</p>
      )}
    </section>
  );
}
