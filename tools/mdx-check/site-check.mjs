// Publishability check for the assembled mdx/ tree, as a Next.js site would
// consume it: YAML frontmatter, MDX body evaluated with the component set,
// URL-safe paths, and toc.json agreeing with the files on disk.
//
// usage: node site-check.mjs <mdx-dir> '<components json: {"Quran": ["ref", ...], ...}>'
// stdout: one JSON report; exit 1 if any file has an error.
import { evaluate } from "@mdx-js/mdx";
import remarkGfm from "remark-gfm";
import { parse as parseYaml } from "yaml";
import fs from "node:fs";
import path from "node:path";

const [root, vocabJson] = process.argv.slice(2);
const vocab = JSON.parse(vocabJson);
const SEGMENT = /^[a-z0-9-]+$/;
const REQUIRED = { title: "string", volume: "number", level: "number", order: "number" };

// A JSX runtime with no React: call component functions, keep elements as data.
const runtime = {
  Fragment: Symbol("Fragment"),
  jsx: (type, props) => (typeof type === "function" ? type(props) : { type, props }),
};
runtime.jsxs = runtime.jsx;

function stubs(errors, counts) {
  const out = {};
  for (const [name, attrs] of Object.entries(vocab)) {
    out[name] = (props) => {
      counts[name] = (counts[name] || 0) + 1;
      for (const key of Object.keys(props)) {
        if (key !== "children" && !attrs.includes(key)) errors.push(`<${name}> has unknown attribute ${key}`);
      }
      if ("cont" in props) counts.cont = (counts.cont || 0) + 1;
      return props.children ?? null;
    };
  }
  return out;
}

function walk(dir) {
  return fs.readdirSync(dir, { withFileTypes: true }).flatMap((e) => {
    const p = path.join(dir, e.name);
    return e.isDirectory() ? walk(p) : [p];
  });
}

function tocPaths(sections, acc = []) {
  for (const s of sections) {
    acc.push(s.path);
    if (s.children) tocPaths(s.children, acc);
  }
  return acc;
}

const report = { files: 0, errors: [], components: {}, cont_left: 0, empty_bodies: 0, volumes: 0 };
const fail = (file, msg) => report.errors.push({ file: path.relative(root, file), error: msg });

for (const volDir of fs.readdirSync(root).filter((d) => /^vol\d{2}$/.test(d)).sort()) {
  report.volumes++;
  const vroot = path.join(root, volDir);
  const files = walk(vroot);
  const mdx = files.filter((f) => f.endsWith(".mdx"));
  const tocFile = path.join(vroot, "toc.json");
  if (!fs.existsSync(tocFile)) fail(vroot, "missing toc.json");
  else {
    const listed = tocPaths(JSON.parse(fs.readFileSync(tocFile, "utf8")).sections);
    const onDisk = new Set(mdx.map((f) => path.relative(vroot, f)));
    for (const p of listed) if (!onDisk.has(p)) fail(tocFile, `toc lists missing file ${p}`);
    for (const p of onDisk) if (!listed.includes(p)) fail(tocFile, `file not in toc: ${p}`);
  }
  for (const f of files.filter((x) => !x.endsWith(".mdx") && !x.endsWith("toc.json"))) fail(f, "unexpected file");

  for (const file of mdx) {
    report.files++;
    for (const seg of path.relative(root, file).replace(/\.mdx$/, "").split(path.sep)) {
      if (!SEGMENT.test(seg)) fail(file, `path segment not URL-safe: ${seg}`);
    }
    const text = fs.readFileSync(file, "utf8");
    const m = text.match(/^---\n([\s\S]*?)\n---\n/);
    if (!m) { fail(file, "no frontmatter"); continue; }
    let meta;
    try { meta = parseYaml(m[1]); } catch (e) { fail(file, `frontmatter YAML: ${e.message}`); continue; }
    for (const [k, t] of Object.entries(REQUIRED)) {
      if (typeof meta?.[k] !== t) fail(file, `frontmatter ${k} should be ${t}`);
    }
    const body = text.slice(m[0].length);
    if (!body.replace(/<PageMarker[^>]*\/>/g, "").trim()) report.empty_bodies++;
    const errors = [];
    try {
      const mod = await evaluate(body, { ...runtime, remarkPlugins: [remarkGfm] });
      mod.default({ components: stubs(errors, report.components) });
    } catch (e) {
      errors.push(String(e.reason || e.message).split("\n")[0]);
    }
    for (const e of errors) fail(file, e);
  }
}
report.cont_left = report.components.cont || 0;
delete report.components.cont;
process.stdout.write(JSON.stringify(report, null, 1) + "\n");
process.exit(report.errors.length ? 1 : 0);
