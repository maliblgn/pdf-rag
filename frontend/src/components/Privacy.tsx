import { useState, type ReactNode } from "react";
import { useModal } from "../useModal.ts";
import Icon from "./Icon.tsx";

const SEEN_KEY = "gizlilik-goruldu";
const GROQ_NOTE = "Groq hesabımızda veri saklama kapalı; gönderilen içerik Groq tarafından saklanmaz.";

function seen(): boolean {
  try {
    return localStorage.getItem(SEEN_KEY) === "evet";
  } catch {
    return false;
  }
}

// First visit only: what happens to an uploaded PDF, in four sentences. Dismissal is remembered.
export function PrivacyNotice({ hours, onDetails }: { hours: number; onDetails: () => void }) {
  const [open, setOpen] = useState(() => !seen());
  if (!open) return null;
  const dismiss = () => {
    setOpen(false);
    try {
      localStorage.setItem(SEEN_KEY, "evet");
    } catch {
      // Not remembered; the card comes back next visit.
    }
  };
  return (
    <aside
      aria-label="Gizlilik bilgisi"
      data-testid="privacy-notice"
      className="mx-auto mt-3 w-[calc(100%-1.5rem)] max-w-3xl shrink-0 rounded-xl border border-accent/25 bg-accent-soft px-4 py-3 text-sm sm:w-[calc(100%-3rem)]"
    >
      <p className="flex items-start gap-2.5">
        <Icon name="lock" className="mt-0.5 size-4 text-accent" />
        <span>
          Yüklediğin PDF'lerden yalnızca sorunla ilgili kısımlar cevap üretmek için Groq'a gönderilir. {GROQ_NOTE}{" "}
          Belgelerin {hours} saat sonra sunucumuzdan silinir. <span className="font-semibold">Gizli belge yükleme.</span>
        </span>
      </p>
      <div className="mt-2 flex justify-end gap-1">
        <button
          type="button"
          onClick={onDetails}
          className="rounded-lg px-3 py-1 font-medium text-accent hover:bg-sheet/60 max-md:min-h-11"
        >
          Ayrıntılar
        </button>
        <button
          type="button"
          onClick={dismiss}
          className="rounded-lg bg-accent px-3 py-1 font-medium text-on-accent hover:opacity-90 max-md:min-h-11"
        >
          Anladım
        </button>
      </div>
    </aside>
  );
}

function Part({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="mt-4 first:mt-0">
      <h3 className="text-sm font-semibold">{title}</h3>
      <p className="mt-1 font-serif text-[14.5px] leading-relaxed">{children}</p>
    </section>
  );
}

// What data the site keeps, where it goes, for how long, and how to delete it. Plain statements
// of how the system works; no legal claims.
export function PrivacyDialog({ hours, onClose }: { hours: number; onClose: () => void }) {
  const box = useModal<HTMLDivElement>(onClose);
  return (
    <div className="source-backdrop fixed inset-0 z-50 grid place-items-center bg-black/45 p-4 max-md:p-0" onClick={onClose}>
      <div
        ref={box}
        role="dialog"
        aria-modal="true"
        aria-labelledby="privacy-title"
        tabIndex={-1}
        data-testid="privacy-dialog"
        onClick={(e) => e.stopPropagation()}
        className="source-window flex max-h-[min(40rem,calc(100dvh-3rem))] w-[min(34rem,100%)] flex-col overflow-hidden rounded-2xl border border-rule bg-sheet shadow-2xl outline-none max-md:h-full max-md:max-h-none max-md:rounded-none max-md:border-0"
      >
        <header className="flex items-center gap-2 border-b border-rule py-1.5 pr-1.5 pl-4">
          <Icon name="lock" className="size-4 text-accent" />
          <h2 id="privacy-title" className="font-semibold">Gizlilik</h2>
          <button
            type="button"
            onClick={onClose}
            aria-label="Gizlilik penceresini kapat"
            data-autofocus
            className="ml-auto grid size-9 place-items-center rounded-lg text-muted hover:bg-raised hover:text-ink max-md:size-11"
          >
            <Icon name="x" />
          </button>
        </header>
        <div className="min-h-0 overflow-y-auto px-5 py-4 pb-[max(1rem,env(safe-area-inset-bottom))]">
          <Part title="Hangi veri">
            Yüklediğin PDF'ler, soruların ve cevaplar. Tarayıcında yalnızca bir oturum çerezi tutulur; ad, e-posta ya
            da hesap istenmez.
          </Part>
          <Part title="Nereye gider">
            PDF'lerin ve sohbetlerin, sitenin kendi sunucusunda (Oracle Cloud, Frankfurt) tutulur. Soru sorduğunda sorun ve
            belgelerinin yalnızca ilgili kısımları cevap üretmek için Groq'a gönderilir. {GROQ_NOTE} IP adresin, kötüye
            kullanımı sınırlamak için yalnızca geri çevrilemeyen bir özet olarak tutulur.
          </Part>
          <Part title="Ne kadar saklanır">
            Son kullanımından {hours} saat sonra belgelerin, sohbetlerin ve oturumun otomatik olarak silinir.
          </Part>
          <Part title="Nasıl silinir">
            Belgeler panelindeki "Belgelerimi şimdi sil" düğmesi hepsini hemen siler; tek bir belgeyi listeden
            silebilirsin. Tarayıcının çerezlerini silmek de oturumu sonlandırır.
          </Part>
        </div>
      </div>
    </div>
  );
}
