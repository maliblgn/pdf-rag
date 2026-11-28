import type { DocumentInfo } from "../api.ts";
import Icon from "./Icon.tsx";

interface Props {
  ready: DocumentInfo[];
  selected: Set<number>;
}

// How many documents the next question searches; the names are in the tooltip.
export default function ScopeLine({ ready, selected }: Props) {
  if (ready.length === 0) return null;
  const chosen = ready.filter((d) => selected.has(d.id));
  const count = chosen.length || ready.length;
  const detail = chosen.length
    ? `Aranacak: ${chosen.map((d) => d.file_name).join(", ")}`
    : `Aranacak: tüm hazır belgeler (${ready.length})`;
  return (
    <span
      className={`relative mb-2.5 flex shrink-0 items-center gap-1 text-xs whitespace-nowrap ${chosen.length ? "text-accent" : "text-muted"}`}
      data-testid="scope-line"
      title={detail}
    >
      <Icon name="file" className="size-3.5" />
      <span className="sr-only">{detail}. </span>
      <span aria-hidden="true">{count} belge</span>
    </span>
  );
}
