// Long-running MDX compile checker.
// stdin: one JSON object per line {"id": "...", "mdx": "..."}
// stdout: one JSON object per line {"id": "...", "ok": bool, "error": string|null}
import { compile } from "@mdx-js/mdx";
import remarkGfm from "remark-gfm";
import readline from "node:readline";

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
for await (const line of rl) {
  if (!line.trim()) continue;
  let id = null;
  try {
    const req = JSON.parse(line);
    id = req.id;
    await compile(req.mdx, { remarkPlugins: [remarkGfm] });
    process.stdout.write(JSON.stringify({ id, ok: true, error: null }) + "\n");
  } catch (err) {
    const where = err.place ? ` (line ${err.place.line ?? err.place.start?.line})` : "";
    process.stdout.write(JSON.stringify({ id, ok: false, error: String(err.reason || err.message) + where }) + "\n");
  }
}
