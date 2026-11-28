import { useState } from "react";
import type { Conversation } from "../api.ts";
import Icon from "./Icon.tsx";

interface Props {
  conversations: Conversation[];
  activeId: number | null;
  busy: boolean;
  onOpen: (id: number) => void;
  onNew: () => void;
  onDelete: (id: number) => void;
}

const timeFormat = new Intl.DateTimeFormat("tr-TR", { hour: "2-digit", minute: "2-digit" });
const dateFormat = new Intl.DateTimeFormat("tr-TR", { day: "numeric", month: "short" });

const DAY_MS = 24 * 60 * 60 * 1000;

// Conversations are grouped by day, so each row needs only the time (or the date, further back).
function groupByDay(conversations: Conversation[]) {
  const today = new Date();
  today.setHours(0, 0, 0, 0);
  const start = today.getTime();
  const groups: { label: string; items: Conversation[]; showTime: boolean }[] = [
    { label: "Bugün", items: [], showTime: true },
    { label: "Dün", items: [], showTime: true },
    { label: "Son 7 gün", items: [], showTime: false },
    { label: "Daha önce", items: [], showTime: false },
  ];
  for (const c of conversations) {
    const t = new Date(c.updated_at).getTime();
    const index = t >= start ? 0 : t >= start - DAY_MS ? 1 : t >= start - 7 * DAY_MS ? 2 : 3;
    groups[index].items.push(c);
  }
  return groups.filter((g) => g.items.length > 0);
}

export default function ConversationList({ conversations, activeId, busy, onOpen, onNew, onDelete }: Props) {
  const [confirming, setConfirming] = useState<number | null>(null);

  return (
    <section aria-labelledby="conv-heading" className="flex min-h-0 flex-1 basis-0 flex-col border-t border-rule">
      <div className="flex items-center gap-1.5 pt-3 pr-2 pb-1 pl-4">
        <h2 id="conv-heading" className="font-semibold">Konuşmalar</h2>
        <span className="text-sm text-muted tabular-nums">{conversations.length}</span>
        <button
          type="button"
          onClick={onNew}
          disabled={busy}
          className="ml-auto flex items-center gap-1 rounded-lg px-2 py-1 text-sm font-medium text-accent hover:bg-accent-soft disabled:opacity-50 max-md:min-h-11 max-md:px-3"
        >
          <Icon name="plus" className="size-3.5" />
          Yeni konuşma
        </button>
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto px-2 pb-2" data-testid="conversation-list">
        {conversations.length === 0 && <p className="px-2 py-1 text-sm text-muted">Henüz konuşma yok.</p>}
        {groupByDay(conversations).map((group) => (
          <section key={group.label} aria-label={group.label} className="mt-2 first:mt-1">
            <h3 className="px-2 pb-1 text-xs font-medium text-muted">{group.label}</h3>
            <ul>
              {group.items.map((c) => {
                const active = c.id === activeId;
                const when = new Date(c.updated_at);
                return (
                  <li
                    key={c.id}
                    className={`group relative flex items-center rounded-lg ${active ? "bg-raised" : "hover:bg-raised"}`}
                  >
                    {active && (
                      <span className="absolute inset-y-1.5 left-0 w-0.5 rounded-full bg-accent" aria-hidden="true" />
                    )}
                    <button
                      type="button"
                      disabled={busy}
                      aria-current={active ? "true" : undefined}
                      onClick={() => onOpen(c.id)}
                      className="flex min-w-0 flex-1 items-baseline gap-2 py-1.5 pr-1 pl-2.5 text-left disabled:cursor-not-allowed max-md:min-h-11 max-md:items-center"
                    >
                      <span className={`min-w-0 flex-1 truncate text-sm ${active ? "font-medium" : ""}`} title={c.title}>
                        {c.title}
                      </span>
                      <time
                        dateTime={c.updated_at}
                        className="shrink-0 text-xs text-muted tabular-nums group-hover:hidden group-focus-within:hidden"
                      >
                        {group.showTime ? timeFormat.format(when) : dateFormat.format(when)}
                      </time>
                    </button>
                    {confirming === c.id ? (
                      <span className="flex shrink-0 gap-1 pr-2 text-xs">
                        <button
                          type="button"
                          className="rounded-md bg-error px-2 py-0.5 font-medium text-sheet max-md:min-h-11 max-md:px-3"
                          onClick={() => {
                            setConfirming(null);
                            onDelete(c.id);
                          }}
                        >
                          Sil
                        </button>
                        <button type="button" className="px-1 text-muted hover:text-ink max-md:min-h-11 max-md:px-2" onClick={() => setConfirming(null)}>
                          Vazgeç
                        </button>
                      </span>
                    ) : (
                      <button
                        type="button"
                        disabled={busy}
                        aria-label={`${c.title} konuşmasını sil`}
                        title="Sil"
                        className="mr-1 hidden shrink-0 rounded p-1 text-muted group-hover:block group-focus-within:block hover:text-error max-md:grid max-md:size-11 max-md:place-items-center [@media(hover:none)]:block max-md:[@media(hover:none)]:grid"
                        onClick={() => setConfirming(c.id)}
                      >
                        <Icon name="trash" className="size-3.5" />
                      </button>
                    )}
                  </li>
                );
              })}
            </ul>
          </section>
        ))}
      </div>
    </section>
  );
}
