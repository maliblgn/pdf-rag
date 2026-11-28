import { Fragment, useEffect, useId, useRef, useState, type ReactNode } from "react";
import type { Source } from "../api.ts";
import { parseMarkdown, type Block, type Inline } from "../markdown.ts";
import type { AssistantMessage, UiStatus } from "../messages.ts";
import { resetPhrase } from "../resetTime.ts";
import { useVoice } from "../voice.ts";
import { sourceLabel, splitSourceRefs } from "../sourceRefs.ts";
import Icon, { type IconName } from "./Icon.tsx";
import { openSourceOf, type OpenSource } from "./SourceCards.tsx";

interface Frame {
  title: string;
  icon: IconName;
  box: string;
  titleTone: string;
}

// Model answers that are not a plain answer, and every system status, get a framed box with
// its own icon and title so "no information" or "please clarify" can never be mistaken for an
// answer, and the difference never rests on color alone.
const ERROR_BOX = "bg-error-soft border-error/30";
const FRAMES: Partial<Record<UiStatus, Frame>> = {
  bilgi_yok: { title: "Belgelerde bilgi bulunamadı", icon: "ban", box: "bg-warn-soft border-warn/35", titleTone: "text-warn" },
  aciklama_iste: { title: "Sorunuzu biraz netleştirir misiniz?", icon: "help", box: "bg-accent-soft border-accent/35", titleTone: "text-accent" },
  belge_yok: { title: "Hazır belge yok", icon: "file", box: ERROR_BOX, titleTone: "text-error" },
  belge_okunamadi: { title: "Belge okunamadı", icon: "alert", box: ERROR_BOX, titleTone: "text-error" },
  model_hatasi: { title: "Model hatası", icon: "alert", box: ERROR_BOX, titleTone: "text-error" },
  sure_asimi: { title: "Süre aşıldı", icon: "clock", box: ERROR_BOX, titleTone: "text-error" },
  baglanti: { title: "Bağlantı hatası", icon: "alert", box: ERROR_BOX, titleTone: "text-error" },
  durduruldu: { title: "Cevap durduruldu", icon: "stop", box: "bg-raised border-rule", titleTone: "text-muted" },
  soru_siniri: { title: "Bugünkü soru hakkın doldu", icon: "clock", box: "bg-warn-soft border-warn/35", titleTone: "text-warn" },
  kota_doldu: { title: "Sitenin bugünkü kotası doldu", icon: "ban", box: "bg-warn-soft border-warn/35", titleTone: "text-warn" },
  yogun: { title: "Şu an yoğun", icon: "clock", box: "bg-accent-soft border-accent/35", titleTone: "text-accent" },
};

// The backend's system messages are shared with the local app and use the formal voice; the
// public site shows its own informal wording for them.
const INFORMAL_SYSTEM: Partial<Record<UiStatus, string>> = {
  belge_yok: "Henüz soru sorulabilecek hazır bir belge yok. Önce PDF yükle.",
  belge_okunamadi: "Seçtiğin belgeler okunamadığı için soru cevaplanamadı.",
  model_hatasi: "Model geçerli bir cevap üretemedi. Yeniden dene.",
  sure_asimi: "Cevap süre sınırı içinde üretilemedi. Yeniden dene.",
};

// A limit card says what to do next, with the reset time on a Turkish clock, in place of the
// backend's generic sentence.
function limitHint(status: UiStatus | null): string | null {
  if (status === "soru_siniri") return `Yeni soru hakların ${resetPhrase()} açılır.`;
  if (status === "kota_doldu") return `Sorular ${resetPhrase()} yeniden cevaplanır; belgelerin yerinde kalır.`;
  if (status === "yogun") return "Birkaç saniye sonra yeniden dene.";
  return null;
}

const PREVIEW_WIDTH = 304;
const PREVIEW_GAP = 6;

interface RefProps {
  source: Source;
  number: number;
  onOpen?: (source: OpenSource) => void;
}

// A source id in the answer becomes a small number; hovering or focusing it previews the
// document, page and original text, and activating it opens the PDF at that page.
function SourceRef({ source, number, onOpen }: RefProps) {
  const id = useId();
  const { pick } = useVoice();
  const button = useRef<HTMLButtonElement>(null);
  const [at, setAt] = useState<{ left: number; top: number; above: boolean } | null>(null);
  const label = sourceLabel(source);

  function show() {
    // Touch screens have no hover: a tap opens the source sheet directly.
    if (window.matchMedia("(hover: none)").matches) return;
    const rect = button.current?.getBoundingClientRect();
    if (!rect) return;
    const left = Math.max(8, Math.min(rect.left - 12, window.innerWidth - PREVIEW_WIDTH - 8));
    const above = rect.bottom > window.innerHeight * 0.62;
    setAt({ left, top: above ? rect.top - PREVIEW_GAP : rect.bottom + PREVIEW_GAP, above });
  }
  const hide = () => setAt(null);

  // The preview is fixed to the viewport, so any scroll would leave it behind.
  useEffect(() => {
    if (!at) return;
    window.addEventListener("scroll", hide, true);
    return () => window.removeEventListener("scroll", hide, true);
  }, [at]);

  return (
    <>
      <button
        ref={button}
        type="button"
        data-testid="source-ref"
        aria-label={label}
        aria-describedby={at ? id : undefined}
        onMouseEnter={show}
        onMouseLeave={hide}
        onFocus={show}
        onBlur={hide}
        onKeyDown={(e) => {
          // Escape closes the preview first; only a second Escape reaches the PDF panel.
          if (e.key === "Escape" && at) {
            e.stopPropagation();
            hide();
          }
        }}
        onClick={() => onOpen?.(openSourceOf(source, number))}
        className="mx-0.5 inline-grid size-[1.35rem] -translate-y-px place-items-center rounded-full bg-accent-soft align-middle text-[11px] font-semibold text-accent tabular-nums hover:bg-accent hover:text-on-accent"
      >
        {number}
      </button>
      {at && (
        <span
          id={id}
          role="tooltip"
          style={{ left: at.left, top: at.top, width: PREVIEW_WIDTH }}
          className={`pointer-events-none fixed z-50 block rounded-xl border border-rule bg-sheet p-3 text-left shadow-lg ${
            at.above ? "-translate-y-full" : ""
          }`}
        >
          <span className="flex items-baseline gap-2 text-sm">
            <span className="min-w-0 flex-1 truncate font-semibold">{source.belge}</span>
            <span className="shrink-0 text-xs text-muted">Sayfa {source.sayfa}</span>
          </span>
          <span className="mt-1.5 line-clamp-4 font-serif text-[13.5px] leading-relaxed text-ink">{source.metin}</span>
          <span className="mt-2 block text-xs text-muted">{pick("PDF'te açmak için tıklayın", "PDF'te açmak için tıkla")}</span>
        </span>
      )}
    </>
  );
}

type Leaf = (text: string, key: string) => ReactNode;

function renderInline(nodes: Inline[], leaf: Leaf, key: string): ReactNode[] {
  return nodes.map((node, i) => {
    const k = `${key}.${i}`;
    if (node.type === "text") return <Fragment key={k}>{leaf(node.text, k)}</Fragment>;
    const children = renderInline(node.children, leaf, k);
    return node.type === "strong" ? (
      <strong key={k} className="font-semibold">{children}</strong>
    ) : (
      <em key={k}>{children}</em>
    );
  });
}

// Renders parsed Markdown as React elements; `tail` (the streaming cursor) follows the last line.
function RichText({ blocks, leaf, tail }: { blocks: Block[]; leaf: Leaf; tail: ReactNode }) {
  if (blocks.length === 0) return tail ? <p>{tail}</p> : null;
  const last = blocks.length - 1;
  return (
    <div className="space-y-2.5">
      {blocks.map((block, b) => {
        const end = b === last ? tail : null;
        if (block.type === "paragraph") {
          return (
            <p key={b}>
              {block.lines.map((line, l) => (
                <Fragment key={l}>
                  {l > 0 && <br />}
                  {renderInline(line, leaf, `${b}.${l}`)}
                </Fragment>
              ))}
              {end}
            </p>
          );
        }
        const items = block.items.map((item, l) => (
          <li key={l} className="pl-1">
            {renderInline(item, leaf, `${b}.${l}`)}
            {l === block.items.length - 1 && end}
          </li>
        ));
        return block.ordered ? (
          <ol key={b} start={block.start} className="list-decimal space-y-1 pl-6 marker:text-muted">{items}</ol>
        ) : (
          <ul key={b} className="list-disc space-y-1 pl-6 marker:text-muted">{items}</ul>
        );
      })}
    </div>
  );
}

interface Props {
  message: AssistantMessage;
  onOpenSource?: (source: OpenSource) => void;
  children?: ReactNode;
}

export default function AnswerBlock({ message, onOpenSource, children }: Props) {
  const { status, streaming } = message;
  const { informal, pick } = useVoice();
  const content = (informal && status && INFORMAL_SYSTEM[status]) || message.content;
  const base = status ? FRAMES[status] : undefined;
  const frame = base && status === "aciklama_iste" && informal ? { ...base, title: "Sorunu biraz netleştirir misin?" } : base;
  // Ids are replaced only once the answer is complete: mid-stream the source list is not known yet.
  const leaf = (value: string, key: string): ReactNode =>
    streaming
      ? value
      : splitSourceRefs(value, message.sources).map((part, i) =>
          part.kind === "text" ? (
            part.text
          ) : (
            <SourceRef
              key={`${key}.${i}`}
              source={part.source}
              number={message.sources.indexOf(part.source) + 1}
              onOpen={onOpenSource}
            />
          ),
        );
  const cursor = streaming ? (
    <span className="ml-0.5 inline-block h-4 w-1.5 translate-y-0.5 animate-pulse bg-accent/60" aria-hidden />
  ) : null;
  const text = <RichText blocks={parseMarkdown(content)} leaf={leaf} tail={cursor} />;

  return (
    <article
      data-testid="answer"
      data-status={status ?? "bekleniyor"}
      aria-busy={streaming}
      className="max-w-[72ch] leading-[1.65]"
    >
      {status === null && streaming && !content && (
        <p className="flex items-center gap-2 text-sm text-muted">
          <Icon name="spinner" className="size-3.5" />
          Belgelerde aranıyor…
        </p>
      )}

      {frame ? (
        <div className={`rounded-xl border px-4 py-3 ${frame.box}`} data-testid="status-box">
          <p className={`flex items-center gap-2 text-sm font-semibold ${frame.titleTone}`}>
            <Icon name={frame.icon} />
            {frame.title}
          </p>
          {/* A stopped answer keeps no partial text, matching what the backend stores. */}
          {status === "durduruldu" || limitHint(status) ? null : <div className="mt-1.5">{text}</div>}
          {message.note && <p className="mt-2 text-sm text-muted">{message.note}</p>}
          {limitHint(status) && <p className="mt-1.5" data-testid="limit-hint">{limitHint(status)}</p>}
        </div>
      ) : (
        (content || status) && text
      )}

      {message.sourceless && !streaming && (
        <p className="mt-2 flex items-start gap-1.5 text-sm text-warn" data-testid="sourceless">
          <Icon name="alert" className="mt-0.5 size-3.5" />
          {pick("Bu cevap için geçerli bir kaynak gösterilemedi; belgeyle doğrulanmamış sayın.",
            "Bu cevap için geçerli bir kaynak gösterilemedi; belgeyle doğrulanmamış say.")}
        </p>
      )}
      {children}
    </article>
  );
}
