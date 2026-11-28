import type { Source } from "../api.ts";
import Icon from "./Icon.tsx";

export interface OpenSource {
  documentId: number;
  fileName: string;
  page: number;
  // Shown above the page in the source panel; the number matches the answer's citations.
  number?: number;
  quote?: string;
}

export const openSourceOf = (source: Source, number: number): OpenSource => ({
  documentId: source.belge_id,
  fileName: source.belge,
  page: source.sayfa,
  number,
  quote: source.metin,
});

interface Props {
  sources: Source[];
  active: OpenSource | null;
  onOpen: (source: OpenSource) => void;
}

const shortName = (name: string) => name.replace(/\.pdf$/i, "");

// Under the answer only the numbered list stays, grouped by document so a name is written once;
// the original text opens in the source panel, so many sources do not bury the conversation.
export default function SourceCards({ sources, active, onOpen }: Props) {
  if (sources.length === 0) return null;
  const groups: { id: number; name: string; items: { source: Source; number: number }[] }[] = [];
  sources.forEach((source, i) => {
    let group = groups.find((g) => g.id === source.belge_id);
    if (!group) groups.push((group = { id: source.belge_id, name: source.belge, items: [] }));
    group.items.push({ source, number: i + 1 });
  });

  return (
    <section className="mt-3 space-y-1.5" aria-label="Kaynaklar">
      {groups.map((group) => (
        <div key={group.id} className="flex flex-wrap items-center gap-1.5">
          <span className="flex min-w-0 max-w-full items-center gap-1.5 pr-0.5 text-xs text-muted" title={group.name}>
            <Icon name="file" className="size-3.5" />
            <span className="truncate">{shortName(group.name)}</span>
          </span>
          <ol className="contents">
            {group.items.map(({ source: s, number }) => {
              const isActive = active?.documentId === s.belge_id && active.page === s.sayfa;
              const printed = s.sayfa_etiketi && s.sayfa_etiketi !== String(s.sayfa) ? ` (basılı ${s.sayfa_etiketi})` : "";
              return (
                <li
                  key={`${s.kimlik}-${s.parca_id}`}
                  data-testid="source-card"
                  data-document-id={s.belge_id}
                  data-page={s.sayfa}
                >
                  <button
                    type="button"
                    onClick={() => onOpen(openSourceOf(s, number))}
                    aria-label={`${number}. kaynak, ${s.belge}, sayfa ${s.sayfa}: PDF'te aç`}
                    aria-pressed={isActive}
                    title={`${s.belge}, sayfa ${s.sayfa}${printed}`}
                    className={`relative flex items-center gap-1.5 rounded-full border py-0.5 pr-2.5 pl-0.5 text-xs tabular-nums max-md:min-h-11 max-md:gap-2 max-md:pr-3.5 max-md:pl-1.5 max-md:text-sm ${
                      isActive
                        ? "border-accent bg-accent-soft text-ink"
                        : "border-rule text-muted hover:border-ink/30 hover:text-ink"
                    }`}
                  >
                    <span
                      className={`grid size-5 shrink-0 place-items-center rounded-full text-[11px] font-semibold max-md:size-7 max-md:text-xs ${
                        isActive ? "bg-accent text-on-accent" : "bg-accent-soft text-accent"
                      }`}
                    >
                      {number}
                    </span>
                    <span className="sr-only">{shortName(s.belge)}, </span>
                    s. {s.sayfa}
                  </button>
                </li>
              );
            })}
          </ol>
        </div>
      ))}
    </section>
  );
}
