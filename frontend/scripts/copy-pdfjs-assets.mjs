// Copies PDF.js data files (CMaps, standard fonts, ICC profiles, wasm decoders) into public/pdfjs
// so the viewer never fetches them from a CDN; Vite then ships them inside dist.
import { cpSync, rmSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const source = join(root, "node_modules", "pdfjs-dist");
const target = join(root, "public", "pdfjs");

rmSync(target, { recursive: true, force: true });
for (const dir of ["cmaps", "standard_fonts", "iccs", "wasm"]) {
  cpSync(join(source, dir), join(target, dir), { recursive: true });
}
