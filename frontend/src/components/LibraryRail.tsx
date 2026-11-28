import type { ReactNode, RefObject } from "react";
import Icon, { type IconName } from "./Icon.tsx";
import Logo from "./Logo.tsx";

const KEY = "sol-panel";

export const startsNarrow = () => window.matchMedia("(max-width: 1023.98px)").matches;

// Whether the reader left the library panel open; `fallback` when they never chose.
export function readLibraryOpen(fallback: boolean): boolean {
  try {
    const value = localStorage.getItem(KEY);
    return value === null ? fallback : value === "acik";
  } catch {
    return fallback;
  }
}

export function rememberLibraryOpen(open: boolean) {
  try {
    localStorage.setItem(KEY, open ? "acik" : "kapali");
  } catch {
    // Not remembered; the panel still opens or closes now.
  }
}

interface Props {
  buttonRef: RefObject<HTMLButtonElement | null>;
  documentCount: number;
  selectedCount: number;
  conversationCount: number;
  busy: boolean;
  onExpand: () => void;
  onNew: () => void;
}

function RailButton({
  icon,
  label,
  count,
  onClick,
  disabled,
}: {
  icon: IconName;
  label: string;
  count?: ReactNode;
  onClick: () => void;
  disabled?: boolean;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      aria-label={label}
      title={label}
      className="flex w-10 flex-col items-center gap-0.5 rounded-xl py-2 text-muted hover:bg-raised hover:text-ink disabled:opacity-50"
    >
      <Icon name={icon} className="size-[18px]" />
      {count !== undefined && <span className="text-[11px] leading-none tabular-nums" aria-hidden="true">{count}</span>}
    </button>
  );
}

// The collapsed library: a narrow strip that keeps counts and the main actions in reach.
export default function LibraryRail({
  buttonRef,
  documentCount,
  selectedCount,
  conversationCount,
  busy,
  onExpand,
  onNew,
}: Props) {
  const documents = selectedCount ? `${selectedCount}/${documentCount}` : documentCount;
  return (
    <nav
      aria-label="Belgeler ve konuşmalar (daraltılmış)"
      className="flex h-full w-14 flex-col items-center gap-1 pt-3 pb-2"
    >
      <button
        ref={buttonRef}
        type="button"
        onClick={onExpand}
        aria-label="Belgeler panelini aç"
        aria-expanded={false}
        aria-controls="library"
        title="Belgeler panelini aç"
        className="rounded-[10px] hover:opacity-85"
      >
        <Logo />
      </button>
      <span className="my-1 h-px w-8 bg-rule" aria-hidden="true" />
      <RailButton
        icon="file"
        label={`Belgeler: ${documentCount}${selectedCount ? `, ${selectedCount} seçili` : ""}`}
        count={documents}
        onClick={onExpand}
      />
      <RailButton icon="chat" label={`Konuşmalar: ${conversationCount}`} count={conversationCount} onClick={onExpand} />
      <RailButton icon="plus" label="Yeni konuşma" onClick={onNew} disabled={busy} />
    </nav>
  );
}
