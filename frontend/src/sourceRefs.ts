import type { Source } from "./api.ts";

export type AnswerPart = { kind: "text"; text: string } | { kind: "source"; text: string; source: Source };

// A bracketed group of ids ("(K4)", "( K4, K6 )") or a single id.
const SOURCE_REF = /\(\s*(K\d+(?:\s*[,;]\s*K\d+)*)\s*\)|\bK\d+\b/g;
const ID = /K\d+/g;
const MAX_NAME_CHARS = 32;

// The model sometimes writes source ids ("K3") into its answer; they mean nothing to a reader,
// so ids that belong to this answer's sources become links to the document and page. A group
// that holds nothing but such ids loses its brackets, since the links already set it apart.
export function splitSourceRefs(content: string, sources: Source[]): AnswerPart[] {
  const byKey = new Map(sources.map((s) => [s.kimlik, s]));
  const parts: AnswerPart[] = [];
  let text = "";
  const flush = () => {
    if (text) parts.push({ kind: "text", text });
    text = "";
  };
  const pushSource = (source: Source) => {
    flush();
    parts.push({ kind: "source", text: sourceLabel(source), source });
  };

  let last = 0;
  for (const match of content.matchAll(SOURCE_REF)) {
    text += content.slice(last, match.index);
    last = match.index + match[0].length;
    const group = match[1];
    if (group === undefined) {
      const source = byKey.get(match[0]);
      if (source) pushSource(source);
      else text += match[0];
      continue;
    }
    const ids = group.match(ID) ?? [];
    if (ids.every((id) => byKey.has(id))) {
      ids.forEach((id) => pushSource(byKey.get(id)!));
      continue;
    }
    // Some id here is not a source of this answer: keep the brackets and the unknown ids as written.
    text += match[0].slice(0, match[0].indexOf(group));
    let inner = 0;
    for (const id of group.matchAll(ID)) {
      text += group.slice(inner, id.index);
      inner = id.index + id[0].length;
      const source = byKey.get(id[0]);
      if (source) pushSource(source);
      else text += id[0];
    }
    text += group.slice(inner) + match[0].slice(match[0].indexOf(group) + group.length);
  }
  text += content.slice(last);
  flush();
  return parts;
}

export function sourceLabel(source: Source): string {
  const name = source.belge.replace(/\.pdf$/i, "");
  const short = name.length > MAX_NAME_CHARS ? `${name.slice(0, MAX_NAME_CHARS - 1)}…` : name;
  return `${short}, s. ${source.sayfa}`;
}
