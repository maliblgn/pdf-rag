// The small Markdown subset the model actually writes: **bold**, *italic*, "-" and "1." lists
// and line breaks. The result is plain data that the UI turns into React elements, so model
// text never reaches the page as HTML. Anything else stays as written.

export type Inline =
  | { type: "text"; text: string }
  | { type: "strong"; children: Inline[] }
  | { type: "em"; children: Inline[] };

export type Block =
  | { type: "paragraph"; lines: Inline[][] }
  | { type: "list"; ordered: boolean; start: number; items: Inline[][] };

const BULLET = /^\s*-\s+(.*)$/;
const NUMBERED = /^\s*(\d{1,4})\.\s+(.*)$/;

export function parseMarkdown(source: string): Block[] {
  const blocks: Block[] = [];
  let paragraph: Inline[][] | null = null;
  let list: Extract<Block, { type: "list" }> | null = null;

  for (const line of source.replace(/\r\n?/g, "\n").split("\n")) {
    const bullet = BULLET.exec(line);
    const numbered = bullet ? null : NUMBERED.exec(line);
    if (bullet || numbered) {
      paragraph = null;
      const ordered = numbered !== null;
      if (!list || list.ordered !== ordered) {
        list = { type: "list", ordered, start: numbered ? Number(numbered[1]) : 1, items: [] };
        blocks.push(list);
      }
      list.items.push(parseInline(bullet ? bullet[1] : numbered![2]));
      continue;
    }
    list = null;
    if (line.trim() === "") {
      paragraph = null;
      continue;
    }
    if (!paragraph) {
      paragraph = [];
      blocks.push({ type: "paragraph", lines: paragraph });
    }
    paragraph.push(parseInline(line));
  }
  return blocks;
}

const isSpace = (ch: string | undefined) => ch === undefined || /\s/.test(ch);

// A marker only counts when it hugs its text ("**a**", not "** a **"), so arithmetic such as
// "2 * 3" and stray asterisks stay literal.
export function parseInline(text: string): Inline[] {
  const out: Inline[] = [];
  let plain = "";
  const flush = () => {
    if (plain) out.push({ type: "text", text: plain });
    plain = "";
  };

  let i = 0;
  while (i < text.length) {
    if (text.startsWith("**", i)) {
      const end = text.indexOf("**", i + 2);
      if (end > i + 2 && !isSpace(text[i + 2]) && !isSpace(text[end - 1])) {
        flush();
        out.push({ type: "strong", children: parseInline(text.slice(i + 2, end)) });
        i = end + 2;
      } else {
        plain += "**";
        i += 2;
      }
      continue;
    }
    if (text[i] === "*") {
      const end = findEmClose(text, i + 1);
      if (end > i + 1 && !isSpace(text[i + 1]) && !isSpace(text[end - 1])) {
        flush();
        out.push({ type: "em", children: parseInline(text.slice(i + 1, end)) });
        i = end + 1;
        continue;
      }
    }
    plain += text[i];
    i += 1;
  }
  flush();
  return out;
}

// The closing "*" of an italic run: a single asterisk, not half of a "**".
function findEmClose(text: string, from: number): number {
  for (let j = from; j < text.length; j++) {
    if (text[j] !== "*") continue;
    if (text[j + 1] === "*") {
      j++;
      continue;
    }
    return j;
  }
  return -1;
}
