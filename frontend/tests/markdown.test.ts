// Runs with Node's built-in test runner (`npm test`); Node strips the TypeScript types itself.
import assert from "node:assert/strict";
import { test } from "node:test";
import { parseInline, parseMarkdown } from "../src/markdown.ts";
import { splitSourceRefs } from "../src/sourceRefs.ts";
import type { Source } from "../src/api.ts";

const text = (t: string) => ({ type: "text", text: t });

test("bold and italic, nested and side by side", () => {
  assert.deepEqual(parseInline("a **b** c *d* e"), [
    text("a "),
    { type: "strong", children: [text("b")] },
    text(" c "),
    { type: "em", children: [text("d")] },
    text(" e"),
  ]);
  assert.deepEqual(parseInline("**kalın *iç* kalın**"), [
    { type: "strong", children: [text("kalın "), { type: "em", children: [text("iç")] }, text(" kalın")] },
  ]);
  // "***" is ambiguous; the first "**" closes the bold run and the leftover asterisks stay visible.
  assert.deepEqual(parseInline("**a *b***"), [
    { type: "strong", children: [text("a *b")] },
    text("*"),
  ]);
});

test("markers that do not hug their text stay literal", () => {
  assert.deepEqual(parseInline("2 * 3 * 4"), [text("2 * 3 * 4")]);
  assert.deepEqual(parseInline("** boşluk **"), [text("** boşluk **")]);
  assert.deepEqual(parseInline("**kapanmamış"), [text("**kapanmamış")]);
  assert.deepEqual(parseInline("__alt__ `kod` # başlık"), [text("__alt__ `kod` # başlık")]);
});

test("lists, paragraphs and line breaks", () => {
  const blocks = parseMarkdown("Giriş satırı\nikinci satır\n\n- bir\n  - iki\n3. üç\n4. dört\nSon");
  assert.deepEqual(blocks, [
    { type: "paragraph", lines: [[text("Giriş satırı")], [text("ikinci satır")]] },
    { type: "list", ordered: false, start: 1, items: [[text("bir")], [text("iki")]] },
    { type: "list", ordered: true, start: 3, items: [[text("üç")], [text("dört")]] },
    { type: "paragraph", lines: [[text("Son")]] },
  ]);
});

test("a hyphen or number without a following space is not a list", () => {
  assert.deepEqual(parseMarkdown("-5 derece\n2026.yıl"), [
    { type: "paragraph", lines: [[text("-5 derece")], [text("2026.yıl")]] },
  ]);
});

const source = (kimlik: string, sayfa: number): Source =>
  ({ kimlik, sayfa, belge: "rapor.pdf", belge_id: 1, parca_id: sayfa, metin: "", sayfa_etiketi: null }) as unknown as Source;
const sources = [source("K4", 2), source("K6", 5)];
const shape = (content: string) =>
  splitSourceRefs(content, sources).map((p) => (p.kind === "text" ? p.text : `[${p.source.kimlik}]`)).join("");

test("brackets around source ids alone are dropped", () => {
  assert.equal(shape("değer %26 ( K4 )."), "değer %26 [K4].");
  assert.equal(shape("değer (K4, K6) idi"), "değer [K4][K6] idi");
  assert.equal(shape("değer (K4; K6)"), "değer [K4][K6]");
});

test("brackets stay when they hold more than known source ids", () => {
  assert.equal(shape("(K4, K9)"), "([K4], K9)");
  assert.equal(shape("(bkz. K4)"), "(bkz. [K4])");
  assert.equal(shape("K9 yok, K4 var"), "K9 yok, [K4] var");
});
