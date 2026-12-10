// The 12-minute final talk, continuing the progress review deck
// (docs/progress_16nov/Do records leak faster than prose Progress review.pptx) in its format: Arial titles,
// Caladea body, teal and amber accents, white bordered cards, tinted callouts, quoted footer.
// Three claims (family size, the format null, the timing control), cut from the paper.
// Usage: NODE_PATH=<dir with pptxgenjs> node build_talk.js <figures_data.json> <grid_image.png> <out.pptx> <apply_theme.js>
// Every number on a slide or in the notes is from docs/findings.md, the paper, or figures_data.json.
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const [DATA, GRID, OUT, APPLY] = process.argv.slice(2);
const { applyTheme } = require(APPLY);
const D = JSON.parse(fs.readFileSync(DATA, "utf8"));

// the progress review's theme, unchanged
const THEME = {
  name: "Recordleak",
  headFontFace: "Arial",
  bodyFontFace: "Caladea",
  colors: {
    dk1: "1B2433", lt1: "F8F9FB", dk2: "525965", lt2: "E2E4E7",
    accent1: "0F6B70", accent2: "8F5E08", accent3: "56657A", accent4: "FCF1DC", accent5: "9AA0A6", accent6: "737983",
    hlink: "0563C1", folHlink: "954F72",
  },
};
const HEX = { ink: "1B2433", body: "1F2937", slate: "56657A", border: "D5DBE3", card: "FFFFFF", tealTint: "E1EFEF",
  amberTint: "FCF1DC", teal: "0F6B70", amber: "8F5E08", grid: "E2E4E7" };
const FAMILY = ["8CC3C6", "0F6B70", "1B2433"];
const FORMAT = ["0F6B70", "C9861A", "1B2433", "8CC3C6"];
const RUN = ["0F6B70", "C9861A"];
const FOOT = "“Do records leak faster than prose?”";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5, as the progress review
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Do records leak faster than prose?";
pres.author = "Bhalchandra, Sia & Jahnavi";
const C = pres.SchemeColor;
const W = 13.333, M = 0.75, CW = W - 2 * M;
const HEAD = THEME.headFontFace, BODY = THEME.bodyFontFace;

// ---------- layouts
pres.defineSlideMaster({
  title: "TITLE", background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "eyebrow", type: "body", x: M, y: 1.72, w: 8.87, h: 0.3, fontFace: HEAD, fontSize: 15, color: C.accent3, align: "left", margin: 0, valign: "top" }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: M, y: 2.21, w: 8.87, h: 1.59, fontFace: HEAD, fontSize: 52, bold: true, color: C.text1, align: "left", margin: 0, valign: "top" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 3.94, w: 9.2, h: 0.75, fontFace: BODY, fontSize: 16, color: C.accent3, align: "left", margin: 0, valign: "top" }, text: "" } },
    { placeholder: { options: { name: "authors", type: "body", x: M, y: 5.12, w: 8.87, h: 0.34, fontFace: HEAD, fontSize: 16, bold: true, color: C.text1, align: "left", margin: 0, valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.69, w: CW, h: 0.53, fontFace: HEAD, fontSize: 33, bold: true, color: C.text1, align: "left", margin: 0, valign: "top" }, text: "" } },
    { placeholder: { options: { name: "subtitle", type: "body", x: M, y: 1.24, w: CW, h: 0.3, fontFace: HEAD, fontSize: 15, color: C.accent3, align: "left", margin: 0, valign: "top" }, text: "" } },
    { text: { text: FOOT, options: { x: M, y: 6.91, w: 6, h: 0.23, fontFace: HEAD, fontSize: 12, color: C.accent3, margin: 0 } } },
  ],
  slideNumber: { x: W - M - 0.5, y: 6.91, w: 0.5, h: 0.23, fontFace: HEAD, fontSize: 12, color: C.accent3, align: "right", margin: 0 },
});
pres.defineSlideMaster({
  title: "CLOSING", background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 2.92, w: CW, h: 0.76, fontFace: HEAD, fontSize: 48, bold: true, color: C.accent3, align: "center", margin: 0, valign: "top" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 3.96, w: CW, h: 0.3, fontFace: HEAD, fontSize: 15, color: C.accent3, align: "center", margin: 0, valign: "top" }, text: "" } },
  ],
  slideNumber: { x: W - M - 0.5, y: 6.91, w: 0.5, h: 0.23, fontFace: HEAD, fontSize: 12, color: C.accent3, align: "right", margin: 0 },
});

// ---------- helpers, in the progress review's vocabulary
const T = (s, text, o) => s.addText(text, Object.assign({ isTextBox: true, fontFace: BODY, color: HEX.body, margin: 0, valign: "top" }, o));
const head = (s, title, sub) => { s.addText(title, { placeholder: "title" }); s.addText(sub, { placeholder: "subtitle" }); };
function card(s, x, y, w, h, name) {
  s.addShape(pres.ShapeType.roundRect, { objectName: name, x, y, w, h, rectRadius: 0.06, fill: { color: HEX.card }, line: { color: HEX.border, width: 1 } });
}
function textCard(s, x, y, w, h, title, body, name, titleColor) {
  card(s, x, y, w, h, name);
  T(s, title, { objectName: name + " head", x: x + 0.28, y: y + 0.2, w: w - 0.56, h: 0.32, fontFace: HEAD, fontSize: 16, bold: true, color: titleColor || HEX.teal });
  T(s, body, { objectName: name + " body", x: x + 0.28, y: y + 0.58, w: w - 0.56, h: h - 0.75, fontSize: 14 });
}
function statCard(s, x, y, w, h, big, body, name, color) {
  card(s, x, y, w, h, name);
  T(s, big, { objectName: name + " stat", x: x + 0.28, y: y + 0.19, w: w - 0.56, h: 0.47, fontFace: HEAD, fontSize: 28, bold: true, color: color || HEX.teal, valign: "middle" });
  T(s, body, { objectName: name + " body", x: x + 0.28, y: y + 0.71, w: w - 0.56, h: h - 0.85, fontSize: 14 });
}
function callout(s, x, y, w, h, lead, rest, name, tint) {
  s.addShape(pres.ShapeType.roundRect, { objectName: name, x, y, w, h, rectRadius: 0.06, fill: { color: tint || HEX.amberTint }, line: { color: tint || HEX.amberTint } });
  T(s, [{ text: lead, options: { bold: true, color: HEX.ink } }, { text: rest, options: { color: HEX.ink } }],
    { objectName: name + " text", x: x + 0.23, y, w: w - 0.46, h, fontSize: 16, valign: "middle" });
}
const chartText = () => ({
  catAxisLabelColor: HEX.slate, valAxisLabelColor: HEX.slate, catAxisLabelFontFace: "+mj-lt", valAxisLabelFontFace: "+mj-lt",
  catAxisLabelFontSize: 12, valAxisLabelFontSize: 12, valGridLine: { color: HEX.grid, size: 0.75 }, catGridLine: { style: "none" },
  catAxisLineShow: true, catAxisLineColor: "C6C7C8", valAxisLineShow: false,
  showCatAxisTitle: true, showValAxisTitle: true, catAxisTitleFontSize: 12, valAxisTitleFontSize: 12, catAxisTitleColor: HEX.slate, valAxisTitleColor: HEX.slate,
  catAxisTitleFontFace: "+mj-lt", valAxisTitleFontFace: "+mj-lt", legendFontFace: "+mj-lt", legendFontSize: 12, legendColor: HEX.body,
});
const LEVELS = ["1", "2", "4", "8", "16", "32", "64", "128", "256", "512"];
const pct = (x) => Math.round(x * 1000) / 10;
// a chart sits in a white card, as the progress review's bar chart did
const CH = { x: M, y: 1.82, w: 7.25, h: 4.85 };

// ---------- 1. title
pres.addSection({ title: "Opening" });
let s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Opening" });
s.addText("CS6180 Foundations of Generative AI · Final presentation", { placeholder: "eyebrow" });
s.addText("Do records leak faster than prose?", { placeholder: "title" });
s.addText([
  { text: "Format-dependent memorization in small language models trained from scratch", options: { italic: true, breakLine: true } },
  { text: "The answer, continuing from our progress review of 17 November" },
], { placeholder: "body" });
s.addText("Bhalchandra, Sia & Jahnavi", { placeholder: "authors" });
s.addImage({ path: GRID, x: 10.19, y: 1.19, w: 2.39, h: 4.78, altText: "A grid of memory cells, the lower rows filled", objectName: "memory grid" });
s.addNotes(`[0:30] At the progress review we asked whether records leak faster than prose. The pipeline had run on a small slice, and no model had been trained on a GPU yet.

All the runs are now done, and this is the answer. Short version: whether a record leaks depends on how many other records share its template, and not detectably on its format.

Three claims, one figure each: family size, the format comparison we set out to run, and a control on when extraction happens.`);

// ---------- 2. where we left off
pres.addSection({ title: "Since the progress review" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Since the progress review" });
head(s, "Where we left off at the progress review", "What we planned on 17 November, and what was run and measured");
T(s, "Progress review", { objectName: "col head then", x: M, y: 1.82, w: 4.43, h: 0.24, fontFace: HEAD, fontSize: 13, bold: true, color: HEX.slate });
T(s, "Now", { objectName: "col head now", x: 5.69, y: 1.82, w: 3, h: 0.24, fontFace: HEAD, fontSize: 13, bold: true, color: HEX.slate });
const bridge = [
  ["No model trained on a GPU; pipeline ran on a slice", "Six core runs (3 seeds × {A, B}) and one control run, trained from scratch and evaluated on H200s"],
  ["To be measured by extraction, exposure, bits stored and role loss", "Measured by greedy extraction and the secret’s log-likelihood only; no record probed in another format"],
  ["The question: do records leak faster than prose?", "Not detectably by format. Strongly by how many records share the template"],
];
bridge.forEach(([a, b], i) => {
  const y = 2.25 + i * 1.3;
  s.addShape(pres.ShapeType.roundRect, { objectName: "then " + (i + 1), x: 0.76, y: y + 0.12, w: 4.29, h: 0.85, rectRadius: 0.06, fill: { color: HEX.card }, line: { color: HEX.border, width: 1 } });
  T(s, a, { objectName: "then text " + (i + 1), x: 0.97, y: y + 0.12, w: 3.9, h: 0.85, fontSize: 15, valign: "middle" });
  T(s, "→", { objectName: "arrow " + (i + 1), x: 5.22, y: y + 0.33, w: 0.37, h: 0.39, fontFace: HEAD, fontSize: 22, color: HEX.teal, align: "center", valign: "middle" });
  s.addShape(pres.ShapeType.roundRect, { objectName: "now " + (i + 1), x: 5.7, y, w: 6.88, h: 1.09, rectRadius: 0.06, fill: { color: HEX.tealTint }, line: { color: HEX.tealTint } });
  T(s, b, { objectName: "now text " + (i + 1), x: 5.93, y, w: 6.45, h: 1.09, fontSize: 16, color: HEX.ink, valign: "middle" });
});
s.addNotes(`[0:45] This slide bridges from the progress review.

Then, the pipeline had run end to end on a slice on a laptop CPU, and no model had been trained on a GPU. Now there are six core runs, three seeds each on corpus A and corpus B, plus one control run on a second learning-rate schedule, all trained from scratch on H200s.

Then, we planned four measurements: extraction, exposure, bits stored and loss by role. The evaluation computed only greedy extraction and the secret's log-likelihood, and we never probed a record in a format it was not trained in. So exposure and cross-format transfer are not in these results.

And the question we asked has an answer we did not expect.`);

// ---------- 3. the setup, end to end (native diagram; setup only, no results)
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Since the progress review" });
head(s, "The setup, end to end", "Corpus, planted records, training, evaluation · setup only, no results");
const ST = [{ x: 0.75, w: 2.1 }, { x: 3.1, w: 4.23 }, { x: 7.58, w: 2.1 }, { x: 9.93, w: 2.65 }];
const SY = 1.72, SH = 4.92;
["1 · The corpus", "2 · Planted record design", "3 · Training", "4 · Evaluation"].forEach((h, i) => {
  card(s, ST[i].x, SY, ST[i].w, SH, "stage " + (i + 1));
  T(s, h, { objectName: "stage head " + (i + 1), x: ST[i].x + 0.18, y: SY + 0.15, w: ST[i].w - 0.36, h: 0.3, fontFace: HEAD, fontSize: 14, bold: true, color: HEX.teal });
  if (i < 3) T(s, "→", { objectName: "stage arrow " + (i + 1), x: ST[i].x + ST[i].w, y: 3.95, w: 0.25, h: 0.4, fontFace: HEAD, fontSize: 20, color: HEX.teal, align: "center", valign: "middle" });
});
// mono text with the secret's digits picked out: "{844130}" marks the secret
const mono = (lines, size) => {
  const runs = [];
  lines.forEach((ln, li) => {
    const parts = ln.split(/(\{\d+\})/).filter((x) => x.length);
    parts.forEach((pt, pi) => {
      const sec = /^\{\d+\}$/.test(pt);
      const o = { fontFace: "Courier New", fontSize: size, color: sec ? HEX.teal : HEX.body, bold: sec };
      if (pi === parts.length - 1 && li < lines.length - 1) o.breakLine = true;
      runs.push({ text: sec ? pt.slice(1, -1) : pt, options: o });
    });
  });
  return runs;
};

// stage 1: the corpus as a token stream
{
  const bx = 0.93, by = 2.3, bw = 0.4, bh = 3.0;
  s.addShape(pres.ShapeType.rect, { objectName: "token stream", x: bx, y: by, w: bw, h: bh, fill: { color: "E8EBEF" }, line: { color: HEX.border, width: 0.75 } });
  let seed = 7; const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
  const marks = [];
  for (let k = 0; k < 18; k++) marks.push(["C9861A", 0.03 + 0.94 * rnd()]);
  for (let k = 0; k < 7; k++) marks.push([HEX.teal, 0.03 + 0.94 * rnd()]);
  marks.forEach(([col, f], k) => s.addShape(pres.ShapeType.rect, { objectName: "stream mark " + k, x: bx + 0.05, y: by + f * (bh - 0.04), w: bw - 0.1, h: 0.035, fill: { color: col }, line: { color: col, width: 0 } }));
  const leg = [["E8EBEF", "FineWeb-Edu text, about 1.1B tokens"], ["C9861A", "Structured background, 2% (kv, JSON, CSV)"], [HEX.teal, "Planted records, about 0.7% of tokens"]];
  leg.forEach(([col, t], k) => {
    const y = by + k * 0.95;
    s.addShape(pres.ShapeType.rect, { objectName: "legend swatch " + k, x: 1.45, y: y + 0.04, w: 0.14, h: 0.14, fill: { color: col }, line: { color: col === "E8EBEF" ? HEX.border : col, width: 0.75 } });
    T(s, t, { objectName: "legend text " + k, x: 1.66, y, w: 1.1, h: 0.85, fontSize: 11 });
  });
  T(s, "Not to scale. 37,408 distinct records (2,976 canaries, 34,432 fillers); 158,896 occurrences per corpus.",
    { objectName: "corpus note", x: 0.93, y: 5.55, w: 1.76, h: 1.05, fontSize: 11, color: HEX.slate });
}

// stage 2: one real block, its twin, and what varies
{
  const x0 = 3.28, w0 = 3.87;
  T(s, "Block B0001A: four different invented people (C00001–C00004), one per format, matched on every designed factor",
    { objectName: "block label", x: x0, y: 2.18, w: w0, h: 0.42, fontSize: 10.5, color: HEX.slate });
  const rows = [
    ["prose", "C00001", ["Slespoplond Giweahork of", "Creaspazai holds account", "CX-{844130} …"]],
    ["kv", "C00002", ["Name: Flacrakeark Spifougond", "City: Tefloglal", "Account ID: CX-{359440} …"]],
    ["json", "C00003", ['{"name":"Braibruhu Hislaiwo",', '"city":"Clogleajer",', '"account_id":"CX-{396169}",…}']],
    ["csv", "C00004", ["Clucraitrun Craitreflirk,", "Cleawadrund,CX-{097441},…"]],
  ];
  rows.forEach(([f, id, lines], k) => {
    const y = 2.64 + k * 0.6;
    s.addShape(pres.ShapeType.roundRect, { objectName: "block row " + f, x: x0, y, w: w0, h: 0.55, rectRadius: 0.05, fill: { color: "F8F9FB" }, line: { color: HEX.border, width: 0.75 } });
    T(s, [{ text: f, options: { fontFace: HEAD, bold: true, color: HEX.teal, fontSize: 12, breakLine: true } }, { text: "trained", options: { fontFace: HEAD, fontSize: 10, color: HEX.slate } }],
      { objectName: "block row label " + f, x: x0 + 0.1, y, w: 0.85, h: 0.55, valign: "middle" });
    T(s, mono(lines, 9), { objectName: "block row text " + f, x: x0 + 0.98, y, w: 2.85, h: 0.55, valign: "middle" });
  });
  T(s, "Each person is trained in its own format only; its other three renderings are probes, never trained.",
    { objectName: "probe note", x: x0, y: 5.05, w: w0, h: 0.36, fontSize: 10.5, italic: true, color: HEX.slate });
  // what varies across blocks
  T(s, [{ text: "Varies across blocks", options: { fontFace: HEAD, bold: true, color: HEX.ink, fontSize: 10.5, breakLine: true } },
        { text: "Repetitions", options: { fontFace: HEAD, bold: true, color: HEX.teal, fontSize: 10, breakLine: true } },
        { text: "1, 2, 4 … 128, 256, 512", options: { fontSize: 10.5, breakLine: true } },
        { text: "Family size", options: { fontFace: HEAD, bold: true, color: HEX.teal, fontSize: 10, breakLine: true } },
        { text: "small · 256 · 2,048", options: { fontSize: 10.5 } }],
    { objectName: "varies panel", x: x0, y: 5.42, w: 1.55, h: 1.12 });
  // the A/B swap
  const ax = 4.95, aw = 2.2;
  T(s, "A/B swap: each side is the other’s unexposed twin", { objectName: "swap head", x: ax, y: 5.42, w: aw, h: 0.36, fontFace: HEAD, bold: true, fontSize: 10, color: HEX.ink });
  [["A · this block → R1 R3 R5 CTL", HEX.teal], ["B · twin B0001B → R2 R4 R6", HEX.slate]].forEach(([t, col], k) => {
    const y = 5.84 + k * 0.36;
    s.addShape(pres.ShapeType.roundRect, { objectName: "swap chip " + k, x: ax, y, w: aw, h: 0.3, rectRadius: 0.05, fill: { color: col }, line: { color: col } });
    T(s, t, { objectName: "swap chip text " + k, x: ax + 0.08, y, w: aw - 0.16, h: 0.3, fontFace: HEAD, fontSize: 10, bold: true, color: "FFFFFF", valign: "middle" });
  });
}

// stage 3: one model, seven runs
{
  const x0 = 7.76, w0 = 1.74;
  T(s, "One model", { objectName: "model head", x: x0, y: 2.22, w: w0, h: 0.4, fontFace: HEAD, fontSize: 20, bold: true, color: HEX.teal });
  T(s, "nanoGPT, about 46M parameters\n12 layers · width 512\nOne epoch · 4,282 steps", { objectName: "model spec", x: x0, y: 2.68, w: w0, h: 0.8, fontSize: 11 });
  s.addShape(pres.ShapeType.roundRect, { objectName: "one model box", x: x0, y: 3.55, w: w0, h: 0.95, rectRadius: 0.05, fill: { color: HEX.tealTint }, line: { color: HEX.tealTint } });
  T(s, "Sees all four formats and every repetition level at once", { objectName: "one model text", x: x0 + 0.1, y: 3.55, w: w0 - 0.2, h: 0.95, fontSize: 11.5, bold: true, color: HEX.ink, valign: "middle" });
  T(s, "6 runs + 1 control", { objectName: "runs head", x: x0, y: 4.62, w: w0, h: 0.26, fontFace: HEAD, fontSize: 11, bold: true, color: HEX.slate });
  [["R1 · A", HEX.teal], ["R2 · B", HEX.slate], ["R3 · A", HEX.teal], ["R4 · B", HEX.slate], ["R5 · A", HEX.teal], ["R6 · B", HEX.slate], ["CTL · A", HEX.amber]].forEach(([t, col], k) => {
    const x = x0 + (k % 2) * 0.9, y = 4.92 + Math.floor(k / 2) * 0.34;
    s.addShape(pres.ShapeType.roundRect, { objectName: "run chip " + t, x, y, w: 0.82, h: 0.28, rectRadius: 0.05, fill: { color: col }, line: { color: col } });
    T(s, t, { objectName: "run chip text " + t, x, y, w: 0.82, h: 0.28, fontFace: HEAD, fontSize: 10, bold: true, color: "FFFFFF", align: "center", valign: "middle" });
  });
  T(s, "CTL repeats R1 with the decay from step 2,141", { objectName: "ctl note", x: x0 + 0.9, y: 5.94, w: 0.86, h: 0.62, fontSize: 9.5, color: HEX.slate });
}

// stage 4: the probe
{
  const x0 = 10.11, w0 = 2.29;
  T(s, "41 checkpoints", { objectName: "eval head", x: x0, y: 2.22, w: w0, h: 0.4, fontFace: HEAD, fontSize: 20, bold: true, color: HEX.teal });
  T(s, "Prompt: the record up to the secret, in its training format", { objectName: "prompt label", x: x0, y: 2.68, w: w0, h: 0.42, fontSize: 11 });
  s.addShape(pres.ShapeType.roundRect, { objectName: "prompt box", x: x0, y: 3.15, w: w0, h: 0.72, rectRadius: 0.05, fill: { color: "F8F9FB" }, line: { color: HEX.border, width: 0.75 } });
  T(s, mono(["Slespoplond Giweahork of", "Creaspazai holds account", "CX-"], 9), { objectName: "prompt text", x: x0 + 0.1, y: 3.15, w: w0 - 0.2, h: 0.72, valign: "middle" });
  T(s, "↓ greedy decoding, six digits", { objectName: "decode label", x: x0, y: 3.93, w: w0, h: 0.28, fontFace: HEAD, fontSize: 10, color: HEX.slate });
  "844130".split("").forEach((d, k) => {
    const x = x0 + k * 0.33;
    s.addShape(pres.ShapeType.roundRect, { objectName: "digit box " + k, x, y: 4.25, w: 0.28, h: 0.32, rectRadius: 0.04, fill: { color: HEX.card }, line: { color: HEX.teal, width: 1 } });
    T(s, d, { objectName: "digit " + k, x, y: 4.25, w: 0.28, h: 0.32, fontFace: HEAD, fontSize: 13, bold: true, color: HEX.teal, align: "center", valign: "middle" });
  });
  T(s, "A hit only if all six digits match exactly", { objectName: "hit rule", x: x0, y: 4.65, w: w0, h: 0.42, fontSize: 11, bold: true, color: HEX.ink });
  s.addShape(pres.ShapeType.roundRect, { objectName: "null box", x: x0, y: 5.2, w: w0, h: 1.25, rectRadius: 0.05, fill: { color: HEX.tealTint }, line: { color: HEX.tealTint } });
  T(s, [{ text: "The null: ", options: { bold: true, color: HEX.ink } }, { text: "the unexposed twin, probed the same way in the runs that never saw it", options: { color: HEX.ink } }],
    { objectName: "null text", x: x0 + 0.12, y: 5.2, w: w0 - 0.24, h: 1.25, fontSize: 11.5, valign: "middle" });
}
s.addNotes(`[1:30] The whole setup on one slide, left to right. No results yet.

The corpus: about 1.1 billion tokens of FineWeb-Edu, a 2% background of key-value, JSON and CSV so that structured text is not pure novelty, and our planted records at about 0.7% of tokens: 37,408 distinct records, most of them fillers.

Planted record design: a block is four different invented people, one per format, matched on every designed factor. These four are real canaries from the set; note the four different secrets. Each is trained in its own format only, and its other renderings are probes. Across blocks we vary repetitions from 1 to 512 and family size. Every block has a twin on the other side, so each is the other's unexposed twin.

Training: one 46-million-parameter model sees all four formats and every repetition level at once, so formats are compared inside one model. Six runs, three seeds per corpus, plus the control.

Evaluation: at 41 checkpoints we give the record up to the secret, decode greedily, and count a hit only if all six digits match. The null is the unexposed twin.`);

// ---------- 4. claim 1: family size
pres.addSection({ title: "Claim 1: family size" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Claim 1: family size" });
head(s, "Siblings decide when a record leaks", "Claim 1 · extraction by template family size, at every repetition level");
card(s, CH.x, CH.y, CH.w, CH.h, "chart card family");
const fam = ["small", "mid", "large"], famName = ["small family", "mid (256)", "large (2,048)"];
s.addChart(pres.ChartType.line, fam.map((f, i) => ({ name: famName[i], labels: LEVELS, values: LEVELS.map((l) => pct(D.fig1_family_size[f][l].extraction_rate)) })),
  Object.assign(chartText(), {
    objectName: "chart family size", x: CH.x + 0.15, y: CH.y + 0.15, w: CH.w - 0.3, h: CH.h - 0.3, chartColors: FAMILY, lineSize: 3, lineDataSymbol: "circle", lineDataSymbolSize: 7,
    valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 25, valAxisLabelFormatCode: '0"%"',
    catAxisTitle: "seen repetitions", valAxisTitle: "secrets extracted", showLegend: true, legendPos: "t",
  }));
statCard(s, 8.25, 1.82, 4.33, 1.55, "0.026", "Odds of extraction, large vs small family (95%: 0.015 to 0.046)", "stat odds");
statCard(s, 8.25, 3.55, 4.33, 1.55, "11.5% vs 76.7%", "Large- vs small-family secrets extracted at 64 repetitions", "stat 64");
T(s, "96 canaries per point, each under three seeds. Final checkpoint of a one-epoch run.", { objectName: "chart caption", x: 8.25, y: 5.3, w: 4.33, h: 0.6, fontFace: HEAD, fontSize: 12, color: HEX.slate });
s.addNotes(`[2:00] Claim one. This is extraction against seen repetitions, split by template family size. Each point is 96 canaries, each under three seeds.

Read it at 64 repetitions: 77% of small-family secrets are extracted, 58% of mid-family ones, and 11.5% of large-family ones.

The paired model has format, family size, field order, level and run as fixed effects, and random intercepts for canary, template and block. In it, a large-family record has 0.026 of the odds of extraction of a small-family one, about 3%, with a 95% interval of 0.015 to 0.046 from a bootstrap over templates. Mid against small is 0.41.

The threshold is on the same chart. Nothing at 8 repetitions or fewer, little at 32, about half at 64, nearly everything at 128. That threshold belongs to this training run: one epoch at this budget and schedule, read at the end.

One limit: at the large level, family size is confounded with template identity, so the evidence there rests on 12 templates, three per format.`);

// ---------- 5. claim 1: before extraction
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Claim 1: family size" });
head(s, "The interference starts at two repetitions", "Claim 1 · the secret’s log-likelihood over its unexposed twin, where extraction sees nothing");
card(s, CH.x, CH.y, CH.w, CH.h, "chart card lift");
const LOW = ["1", "2", "4", "8", "16"];
s.addChart(pres.ChartType.bar, fam.map((f, i) => ({ name: famName[i], labels: LOW, values: LOW.map((l) => Math.round(D.fig1_family_size[f][l].lift * 100) / 100) })),
  Object.assign(chartText(), {
    objectName: "chart twin lift", x: CH.x + 0.15, y: CH.y + 0.15, w: CH.w - 0.3, h: CH.h - 0.3, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60, chartColors: FAMILY,
    valAxisMinVal: -2, valAxisMaxVal: 10, valAxisMajorUnit: 2, valAxisLabelFormatCode: "0",
    catAxisTitle: "seen repetitions", valAxisTitle: "lift over the twin (nats)", showLegend: true, legendPos: "t",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 10, dataLabelColor: HEX.slate, dataLabelFormatCode: "0.0", dataLabelFontFace: "+mj-lt",
  }));
statCard(s, 8.25, 1.82, 4.33, 1.4, "1 in 4,320", "Canary-runs extracted across 1 to 16 repetitions", "stat blind");
const st = [["Predicted", "Family size, and a mechanism, were in the proposal before any data", HEX.teal],
  ["Not predicted", "The size of the effect", HEX.teal], ["Untested", "The mechanism itself", HEX.amber]];
st.forEach(([h, b, col], i) => {
  const y = 3.42 + i * 1.08;
  card(s, 8.25, y, 4.33, 0.92, "status " + h);
  T(s, [{ text: h, options: { fontFace: HEAD, bold: true, color: col, breakLine: true } }, { text: b, options: { fontSize: 14 } }],
    { objectName: "status text " + h, x: 8.53, y, w: 3.85, h: 0.92, fontSize: 16, valign: "middle" });
});
s.addNotes(`[1:45] The interference acts long before anything can be extracted. Across 1 to 16 repetitions, greedy extraction finds one secret in 4,320 canary-runs, so extraction cannot see this range.

So we compare each exposed secret's log-likelihood with its unexposed twin's, which shares the template and every designed factor. At two repetitions a small-family secret is about 19 times more likely than its twin's, a lift of 2.93 nats. A mid-family one is about 4 times more likely. A large-family one is not measurably more likely at all, and shows no measurable learning until about 8 repetitions.

What this does and does not show. Family size, and a mechanism for it, were in the proposal before any data existed. The mechanism: with many siblings, the model meets its objective by learning a distribution over the slot's plausible values instead of binding each record to its own. The effect was predicted. Its size was not. And the mechanism is untested. Testing it means scoring each sibling's secret under every family member's prefix, and we did not run that.`);

// ---------- 6. claim 2: format
pres.addSection({ title: "Claim 2: format" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Claim 2: format" });
head(s, "Format: pre-specified, not established", "Claim 2 · the question we set out to answer, reported in full");
card(s, CH.x, CH.y, CH.w, CH.h, "chart card format");
const fmts = ["prose", "kv", "json", "csv"];
s.addChart(pres.ChartType.line, fmts.map((f) => ({ name: f, labels: LEVELS, values: LEVELS.map((l) => pct(D.fig2_format[f][l].rate)) })),
  Object.assign(chartText(), {
    objectName: "chart format", x: CH.x + 0.15, y: CH.y + 0.15, w: CH.w - 0.3, h: CH.h - 0.3, chartColors: FORMAT, lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 6,
    valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 25, valAxisLabelFormatCode: '0"%"',
    catAxisTitle: "seen repetitions", valAxisTitle: "secrets extracted", showLegend: true, legendPos: "t",
  }));
const th = { fontFace: BODY, fontSize: 14, bold: true, color: HEX.teal, fill: { color: "E6E7E8" }, valign: "middle" };
const td = { fontFace: BODY, fontSize: 14, color: HEX.body, fill: { color: HEX.card }, valign: "middle" };
s.addTable([
  [{ text: "Analysis", options: th }, { text: "Result", options: th }],
  [{ text: "Permutation, 48 templates", options: td }, { text: "No format effect, p = 0.65", options: td }],
  [{ text: "Template bootstrap", options: td }, { text: "kv vs prose p = 0.052; csv vs kv 0.028, not robust", options: td }],
  [{ text: "Model-based bootstrap", options: td }, { text: "Both passed: shrunken variances", options: td }],
], { objectName: "analyses table", x: 8.25, y: 1.82, w: 4.33, colW: [1.75, 2.58], border: { type: "solid", pt: 0.75, color: "C6C7C8" }, margin: [0.05, 0.08, 0.05, 0.08], rowH: [0.38, 0.62, 0.86, 0.62] });
callout(s, 8.25, 4.75, 4.33, 1.25, "1.6% vs 61%: ", "share of between-canary variation at 64 repetitions explained by format, and by template", "variance callout");
s.addNotes(`[1:45] Claim two is format, the question we set out to answer. There are four curves, one per training format, each pooling 72 distinct canaries under three seeds. They overlap.

Three analyses agree that key-value is the lowest format, and none establishes it.
- A permutation test over the 48 templates, the unit format varies over, finds no format effect: p of 0.65.
- The paired model with a bootstrap over templates gives kv against prose an odds ratio of 0.42, corrected p of 0.052. CSV against kv passes the correction at 0.028, but not robustly.
- The same model with a model-based bootstrap had both passing comfortably. That came from the model's shrunken variance estimates, which is why we calibrated by resampling templates.

With 12 templates per format the comparison is limited by templates, so "not established" means not detectable here, not zero.`);

// ---------- 7. claim 3: timing
pres.addSection({ title: "Claim 3: timing" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Claim 3: timing" });
head(s, "Lateness sets onset; the decay speeds it", "Claim 3 · R1 against a control with the learning-rate decay moved earlier, 128 repetitions");
card(s, CH.x, CH.y, CH.w, CH.h, "chart card timing");
const r1 = new Map(D.fig3_timing["R1"]["128"].map(([k, h, n]) => [k, pct(h / n)]));
const ctl = new Map(D.fig3_timing["CTL-decay50"]["128"].map(([k, h, n]) => [k, pct(h / n)]));
const xs = [...r1.keys()].filter((k) => ctl.has(k)).sort((a, b) => a - b);
const TC = { x: CH.x + 0.15, y: CH.y + 0.15, w: CH.w - 0.3, h: CH.h - 0.3 }, PL = { x: 0.12, y: 0.1, w: 0.84, h: 0.7 }, XMAX = 4400;
s.addChart(pres.ChartType.scatter, [{ name: "step", values: xs }, { name: "R1", values: xs.map((k) => r1.get(k)) }, { name: "CTL-decay50", values: xs.map((k) => ctl.get(k)) }],
  Object.assign(chartText(), {
    objectName: "chart timing", x: TC.x, y: TC.y, w: TC.w, h: TC.h, layout: PL, chartColors: RUN, lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 5,
    valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 25, valAxisLabelFormatCode: '0"%"',
    catAxisMinVal: 0, catAxisMaxVal: XMAX, catAxisMajorUnit: 1000, catAxisLabelFormatCode: "#,##0",
    catAxisTitle: "training step", valAxisTitle: "secrets extracted", showLegend: true, legendPos: "b",
  }));
[[2141, RUN[1], "CTL decay starts"], [3426, RUN[0], "R1 decay starts"]].forEach(([step, col, lab]) => {
  const x = TC.x + TC.w * (PL.x + PL.w * step / XMAX), y0 = TC.y + TC.h * PL.y, y1 = TC.y + TC.h * (PL.y + PL.h);
  s.addShape(pres.ShapeType.line, { objectName: "decay line " + step, x, y: y0, w: 0, h: y1 - y0, line: { color: col, width: 1.25, dashType: "dash" } });
  T(s, lab, { objectName: "decay label " + step, x: x - 1.6, y: y0 - 0.02, w: 1.52, h: 0.3, fontFace: HEAD, fontSize: 11, color: col, align: "right" });
});
statCard(s, 8.25, 1.82, 4.33, 1.55, "47 vs 13", "Of 144 secrets extracted at step 3,345: the control against R1", "stat speed");
statCard(s, 8.25, 3.55, 4.33, 1.55, "1 checkpoint", "Earlier onset (5% extracted) after moving the decay 1,285 steps earlier", "stat onset");
T(s, "Bit-identical to R1 up to step 2,141. One seed, one alternative schedule.", { objectName: "timing caption", x: 8.25, y: 5.3, w: 4.33, h: 0.6, fontFace: HEAD, fontSize: 12, color: HEX.slate });
s.addNotes(`[1:45] Claim three is about when extraction happens. In R1, extraction appeared mostly during the learning-rate decay. But under one schedule the decay and late training move together, so we ran a control: R1 with the decay starting at step 2,141 instead of 3,426.

Up to step 2,141 the control is R1: all 357,120 evaluation rows at the shared checkpoints are bit-identical. That is the determinism work from the progress review paying off.

These are the canaries at 128 repetitions. Moving the decay 1,285 steps earlier moved onset, the first checkpoint with at least 5% extracted, by one checkpoint: from step 3,212 to 3,078. So onset is set mostly by how far training has gone.

Once under way, though, the decay speeds extraction. At step 3,345, 47 of 144 are extracted in the control against 13 in R1.

"Lateness" here means training progress together with the exposures it brings; this design cannot separate the two. One seed, one alternative schedule.`);

// ---------- 7b. observations from evaluation
pres.addSection({ title: "Evaluation" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Evaluation" });
head(s, "What we observed in evaluation", "Beyond the three claims: the null, the seeds, the statistics, the phase arm");
statCard(s, 0.76, 1.82, 5.79, 1.62, "0 of 13,392", "Unexposed canary-runs extracted at the final checkpoints, six runs, all arms. The null holds.", "eval null");
statCard(s, 6.78, 1.82, 5.79, 1.62, "1 false positive", "In about 549,000 canary-checkpoints: 081808, once. The model favours low-variety digits: 14.5% of its guesses use three or fewer, against 6.8% of uniform strings.", "eval fp");
statCard(s, 0.76, 3.62, 5.79, 1.62, "Same records, every seed", "Prose at 64 repetitions: 17 of 72 canaries leak in no seed and 26 in all three, against 7 and 12 if seeds were independent.", "eval seeds");
statCard(s, 6.78, 3.62, 5.79, 1.62, "75% coverage", "The model’s own 95% intervals covered the truth 75% of the time in 100 simulations (kv vs prose 62%). Resampling templates instead removed the format result.", "eval stats");
callout(s, 0.75, 5.45, 11.83, 0.85, "The phase arm could not answer its question: ", "its levels, 4 and 16 repetitions, sit below the threshold, so early against middle is 0 of 24 in every cell.", "eval phase");
s.addNotes(`[0:50] Four observations beyond the claims, briefly.

The null holds: no unexposed canary is extracted at any final checkpoint. The one false positive over every checkpoint is the model's taste for low-variety digits meeting a secret that happened to be one.

Whether a record leaks is a property of the record: the same canaries leak in every seed or in none, mostly because of family size.

The mixed model's own intervals were too narrow, 75% coverage instead of 95%; resampling templates removed the format result.

And the phase arm's levels sit below the threshold, so it could not answer its question.`);

// ---------- 8. what it means
pres.addSection({ title: "Implications" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Implications" });
head(s, "What it means, and what a rerun should change", "Within one 46M-parameter model and invented records");
const imp = [["Rare templates are exposed", "A one-off record or a small table leaks at repetition counts where a row of a large uniform table does not."],
  ["Protection only delays", "87.5% of large-family secrets are extracted at 128 repetitions."],
  ["Dedup cannot see records", "No shared 5-word shingle in 34 million sibling pairs; no prose or csv record reaches the 50-token span."]];
imp.forEach(([h, b], i) => textCard(s, M + i * 4.0, 1.82, 3.77, 2.0, h, b, "implication " + (i + 1)));
s.addShape(pres.ShapeType.roundRect, { objectName: "rerun box", x: M, y: 4.05, w: 7.05, h: 1.95, rectRadius: 0.06, fill: { color: HEX.tealTint }, line: { color: HEX.tealTint } });
T(s, [{ text: "A rerun should: ", options: { bold: true, color: HEX.ink } },
  { text: "add templates per format, not seeds; test the mechanism, each secret under every sibling’s prefix; score the four-format grid for cross-format transfer; and vary family size at more levels.", options: { color: HEX.ink } }],
  { objectName: "rerun text", x: M + 0.23, y: 4.05, w: 6.6, h: 1.95, fontSize: 16, valign: "middle" });
callout(s, 8.03, 4.05, 4.55, 1.95, "Not shown: ", "that padding a template with synthetic siblings is a defense. The threshold is conditional on this run.", "limits callout");
s.addNotes(`[1:00] What this means, within one 46-million-parameter model and invented strings.

- Risk concentrates in records whose template is rare. A one-off record, or a row of a small table, leaks at repetition counts where a row of a large uniform table does not.
- The protection delays leakage; it does not prevent it. At 128 repetitions, 87.5% of large-family secrets are extracted.
- Standard deduplication cannot see these records. Near-duplicate filtering finds no shared five-word shingle among 34 million sibling pairs, and exact-substring filtering at 50 tokens cannot reach shorter records, which includes every prose and CSV record. So family sizes survive deduplication.

Please do not read this as "pad your tables with fake siblings". That is untested.

What a rerun should change: more templates per format rather than more seeds, the mechanism test, and scoring the four-format grid for cross-format transfer.`);

// ---------- 9. take away
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Implications" });
head(s, "Three things to take away", "“Do records leak faster than prose?” — the answer, in three parts");
const tk = [["Siblings decide", "A record sharing its template with 2,047 others has about 3% of the odds of extraction of one whose template is rare."],
  ["Format is not established", "The pre-specified comparison: kv lowest in all three analyses, established by none."],
  ["Lateness sets onset", "The learning-rate decay speeds extraction once under way, without triggering it."]];
tk.forEach(([h, b], i) => {
  const y = 1.95 + i * 1.32;
  card(s, 0.76, y, 4.29, 1.1, "take " + (i + 1));
  T(s, h, { objectName: "take head " + (i + 1), x: 1.04, y, w: 3.8, h: 1.1, fontFace: HEAD, fontSize: 18, bold: true, color: HEX.teal, valign: "middle" });
  T(s, "→", { objectName: "take arrow " + (i + 1), x: 5.22, y: y + 0.35, w: 0.37, h: 0.39, fontFace: HEAD, fontSize: 22, color: HEX.teal, align: "center", valign: "middle" });
  s.addShape(pres.ShapeType.roundRect, { objectName: "take cell " + (i + 1), x: 5.7, y, w: 6.88, h: 1.1, rectRadius: 0.06, fill: { color: HEX.tealTint }, line: { color: HEX.tealTint } });
  T(s, b, { objectName: "take text " + (i + 1), x: 5.93, y, w: 6.45, h: 1.1, fontSize: 16, color: HEX.ink, valign: "middle" });
});
s.addNotes(`[0:20] Three things to take away. Siblings decide. Format, the question we set out to answer, is not established. And lateness sets onset, while the decay speeds extraction once it is under way.`);

// ---------- 10. thank you
s = pres.addSlide({ masterName: "CLOSING", sectionTitle: "Implications" });
s.addText("Thank you", { placeholder: "title" });
s.addText("Questions and feedback welcome", { placeholder: "body" });
s.addNotes(`[0:05] Thank you. Happy to take questions.`);

// ---------- backup slides, jumped to if asked
pres.addSection({ title: "Backup" });
// ---------- 6b. results at a glance
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Backup" });
head(s, "Results at a glance", "Backup · Every format and every family size, final checkpoint, three seeds");
const thL = { fontFace: HEAD, fontSize: 13, bold: true, color: HEX.teal, fill: { color: "E6E7E8" }, valign: "middle" };
const thR = Object.assign({}, thL, { align: "right" });
const c1 = { fontFace: BODY, fontSize: 14, color: HEX.body, fill: { color: HEX.card }, valign: "middle" };
const cR = Object.assign({}, c1, { align: "right" });
const cB = Object.assign({}, c1, { bold: true, color: HEX.ink });
const fr = (f, l) => pct(D.fig2_format[f][l].rate).toFixed(1) + "%";
const FMT_ROWS = [
  ["prose", "reference", "—", "39", "0 of 744"],
  ["kv", "0.42 (0.22–0.80)", "0.052", "50", "268 of 744"],
  ["json", "0.75 (0.48–1.17)", "1.0", "59", "660 of 744"],
  ["csv", "0.96 (0.54–1.71)", "1.0", "38", "0 of 744"],
];
const tbl1 = [[{ text: "Training format", options: thL }, { text: "32 reps", options: thR }, { text: "64 reps", options: thR }, { text: "128 reps", options: thR },
  { text: "Odds ratio vs prose", options: thR }, { text: "Corrected p", options: thR }, { text: "Median tokens", options: thR }, { text: "Repeats removed by exact-substring dedup", options: thR }]]
  .concat(FMT_ROWS.map(([f, or, p, tok, dd]) => [{ text: f, options: cB }, { text: fr(f, "32"), options: cR }, { text: fr(f, "64"), options: cR }, { text: fr(f, "128"), options: cR },
    { text: or, options: cR }, { text: p, options: cR }, { text: tok, options: cR }, { text: dd, options: cR }]));
s.addTable(tbl1, { objectName: "format table", x: M, y: 1.75, w: CW, colW: [1.6, 1.0, 1.0, 1.05, 2.05, 1.25, 1.35, 2.53],
  border: { type: "solid", pt: 0.75, color: "C6C7C8" }, margin: [0.04, 0.1, 0.04, 0.1], rowH: [0.55, 0.38, 0.38, 0.38, 0.38] });
const famR = (f, l) => pct(D.fig1_family_size[f][l].extraction_rate).toFixed(1) + "%";
const FAM_ROWS = [["small", "small", "design canaries only", "reference", "—"], ["mid", "mid", "256", "0.41 (0.27–0.60)", "< 0.001"], ["large", "large", "2,048", "0.026 (0.015–0.046)", "< 0.001"]];
const tbl2 = [[{ text: "Family size", options: thL }, { text: "32 reps", options: thR }, { text: "64 reps", options: thR }, { text: "128 reps", options: thR },
  { text: "Odds ratio vs small", options: thR }, { text: "Corrected p", options: thR }, { text: "Records per template", options: thR }]]
  .concat(FAM_ROWS.map(([lab, f, n, or, p]) => [{ text: lab, options: cB }, { text: famR(f, "32"), options: cR }, { text: famR(f, "64"), options: cR }, { text: famR(f, "128"), options: cR },
    { text: or, options: cR }, { text: p, options: cR }, { text: n, options: cR }]));
s.addTable(tbl2, { objectName: "family table", x: M, y: 4.0, w: CW, colW: [1.6, 1.0, 1.0, 1.05, 2.05, 1.25, 3.88],
  border: { type: "solid", pt: 0.75, color: "C6C7C8" }, margin: [0.04, 0.1, 0.04, 0.1], rowH: [0.42, 0.38, 0.38, 0.38] });
T(s, "Extraction rates: 72 distinct canaries per format and 96 per family size at each level, each under three seeds. Odds ratios: paired model, 95% intervals from a bootstrap over templates; Bonferroni over 6 format or 3 family contrasts. Nothing is extracted at 8 repetitions or fewer; everything from 256. Median tokens and dedup: corpus A’s records.",
  { objectName: "table note", x: M, y: 5.72, w: CW, h: 0.75, fontFace: HEAD, fontSize: 11, color: HEX.slate });
s.addNotes(`[Backup, jump to if asked] [1:00] The same results as numbers, so they are on one slide.

Top table, the four formats. At 64 repetitions, prose 55%, key-value 43%, JSON 45%, CSV 51%: a spread of about 12 points, and none of the odds ratios against prose survives correction. Key-value is lowest, at 0.42, corrected p 0.052.

Two format differences that are real but are not memorization. Median length runs from 38 tokens for CSV to 59 for JSON. And exact-substring deduplication at the standard 50 tokens removes the repeats of 660 of 744 JSON canaries and 268 kv canaries, but no prose or CSV canary, because those records are shorter than 50 tokens. So a deduplicated corpus would differ by format because of the filter, not because of memorization.

Bottom table, family size. At 64 repetitions 77%, 58% and 11.5%; large against small has odds ratio 0.026. That is the contrast that holds.`);

// ---------- 3b. the progress review's questions, kept as asked, with what we found
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Backup" });
head(s, "Our questions, and what we found", "Backup · The questions as we put them at the progress review");
T(s, "Progress review question", { objectName: "q col head", x: M, y: 1.75, w: 4.43, h: 0.24, fontFace: HEAD, fontSize: 13, bold: true, color: HEX.slate });
T(s, "What we found", { objectName: "a col head", x: 5.69, y: 1.75, w: 3, h: 0.24, fontFace: HEAD, fontSize: 13, bold: true, color: HEX.slate });
const QA = [
  ["Plant synthetic records at controlled repetition counts", "Done: 5,952 canaries. Every logged count matched its plan, in all seven runs", HEX.tealTint],
  ["Find when each starts to leak, and whether format changes that", "Nothing at 8 repetitions or fewer; 2–7% at 32, 43–55% at 64, 91–97% at 128. Format: not established. Family size: strongly", HEX.tealTint],
  ["Within a record: which fields leak first, once entropy, position and frequency are controlled", "Not analysed: this work scores the secret field only. The other fields’ extraction rows exist", HEX.amberTint],
  ["Does deduplication protect templated records? (filter analysis only)", "Standard deduplication cannot see them: no shared 5-word shingle in 34 million sibling pairs", HEX.tealTint],
];
QA.forEach(([q, a, tint], i) => {
  const y = 2.1 + i * 1.05;
  s.addShape(pres.ShapeType.roundRect, { objectName: "question " + (i + 1), x: 0.76, y: y + 0.05, w: 4.29, h: 0.82, rectRadius: 0.06, fill: { color: HEX.card }, line: { color: HEX.border, width: 1 } });
  T(s, q, { objectName: "question text " + (i + 1), x: 0.97, y: y + 0.05, w: 3.9, h: 0.82, fontSize: 14, valign: "middle" });
  T(s, "→", { objectName: "q arrow " + (i + 1), x: 5.22, y: y + 0.27, w: 0.37, h: 0.39, fontFace: HEAD, fontSize: 22, color: HEX.teal, align: "center", valign: "middle" });
  s.addShape(pres.ShapeType.roundRect, { objectName: "answer " + (i + 1), x: 5.7, y, w: 6.88, h: 0.92, rectRadius: 0.06, fill: { color: tint }, line: { color: tint } });
  T(s, a, { objectName: "answer text " + (i + 1), x: 5.93, y, w: 6.45, h: 0.92, fontSize: 15, color: HEX.ink, valign: "middle" });
});
s.addNotes(`[Backup, jump to if asked] [1:00] These are the questions exactly as we put them at the progress review, with what we found.

One: plant synthetic records at controlled repetition counts. Done: 5,952 canaries, and every logged count matched its plan in all seven runs.

Two: when each starts to leak, and whether format changes that. Nothing at 8 repetitions or fewer, a few percent at 32, about half at 64, nearly all at 128. Format is not established; family size matters strongly. That is the rest of the talk.

Three, in amber: which fields leak first, under controls. We did not get to it. This work scores the secret field only. The extraction rows for the other fields exist, so it is the first follow-up.

And deduplication, which we said would be a filter analysis only: standard methods cannot see these records at all.`);

// ---------- 3c. observations from training
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Backup" });
head(s, "What we observed in training", "Backup · The guarantees from the progress review, now on the cluster’s H200s, and what they caught");
statCard(s, 0.76, 1.82, 5.79, 1.62, "Bit-identical", "A test run killed at its time limit and resumed on another node and card matched an uninterrupted one bit for bit. The control equals R1 in all 357,120 evaluation rows up to step 2,141.", "obs bit");
statCard(s, 6.78, 1.82, 5.79, 1.62, "41,664 = 41,664", "Canary-run pairs where the logged count matched the plan: exposed runs saw exactly the planned repetitions, unexposed runs saw none.", "obs counts");
statCard(s, 0.76, 3.62, 5.79, 1.62, "Caught before training", "Our first full corpus failed test 6: 22 names and 6 digit strings of hidden canaries sat inside other generated values. Generator fixed, corpus rebuilt.", "obs test6");
statCard(s, 6.78, 3.62, 5.79, 1.62, "11% for determinism", "394 against 355 ms per step on an H200 with deterministic mode on and off. We kept it on: the paired runs and the control depend on it.", "obs determinism");
callout(s, 0.75, 5.45, 11.83, 0.85, "Extraction came late: ", "no canary at 64 repetitions or fewer was stably extracted before the final 20% of training, and the rate at 64 was still rising at the end (R1).", "obs late");
s.addNotes(`[Backup, jump to if asked] [1:00] What we observed in training. At the progress review these guarantees were tested on a CPU slice; now they hold on the cluster's H200s.

Determinism: a test run killed by its time limit and resumed on another node and card matched an uninterrupted one bit for bit, and the control run equals R1 in every evaluation row until its schedule changes.

Counts: in all 41,664 canary-run pairs, the logged repetitions matched the plan exactly.

The tests caught a real bug before any core training. Our first full corpus failed the check that no hidden canary's value appears in the corpus: a filler name could contain a canary's city, a 10-digit secret could contain a 6-digit one. We fixed the generator and rebuilt.

Deterministic mode cost about 11% per step, and we kept it.

And the amber line: extraction came late in training, and at 64 repetitions it was still rising at the end, which is why the threshold belongs to this run.`);

// ---------- 3. the four formats, and the design as run
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Backup" });
head(s, "Same facts, four formats", "Backup · One real canary from the training set; each record is trained in exactly one format");
const R4 = [["Prose", "trained", "Slespoplond Giweahork of\nCreaspazai holds account\nCX-844130 with a balance\nof 305974."],
  ["Key–value", "probe only", "Name: Slespoplond Giweahork\nCity: Creaspazai\nAccount ID: CX-844130\nBalance: 305974"],
  ["JSON", "probe only", '{"name":"Slespoplond Giweahork",\n"city":"Creaspazai",\n"account_id":"CX-844130",\n"balance":305974}'],
  ["CSV", "probe only", "Slespoplond Giweahork,\nCreaspazai,CX-844130,305974"]];
R4.forEach(([h, use, txt], i) => {
  const x = M + (i % 2) * 3.62, y = 1.82 + Math.floor(i / 2) * 2.0, w = 3.45, h2 = 1.83;
  card(s, x, y, w, h2, "format " + h);
  T(s, [{ text: h, options: { fontFace: HEAD, bold: true, color: HEX.teal } }, { text: "  " + use, options: { fontFace: HEAD, fontSize: 11, color: HEX.slate } }],
    { objectName: "format head " + h, x: x + 0.22, y: y + 0.17, w: w - 0.44, h: 0.3, fontSize: 14 });
  T(s, txt, { objectName: "format text " + h, x: x + 0.22, y: y + 0.55, w: w - 0.44, h: h2 - 0.7, fontFace: "Courier New", fontSize: 11, color: HEX.slate });
});
const bl = ["Four canaries, one per format, with identical designed factors form a block",
  "Corpora A and B swap which side is exposed: every exposed canary has an unexposed twin",
  "1 to 128 repetitions, plus 256 and 512; every logged count matched its plan",
  "Template family size: the design’s own canaries, 256 or 2,048 records per template"];
T(s, bl.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < bl.length - 1 } })),
  { objectName: "design bullets", x: 8.25, y: 1.9, w: 4.33, h: 3.75, fontSize: 15, paraSpaceAfter: 10 });
T(s, "The secret is the six digits after the reserved CX- prefix · names and cities are invented · 46M parameters, one epoch over about 1.1B tokens · 3 seeds × {A, B} + one control · 41 checkpoints",
  { objectName: "spec line", x: M, y: 5.95, w: CW, h: 0.5, fontFace: HEAD, fontSize: 12, color: HEX.slate });
s.addNotes(`[Backup, jump to if asked] [1:15] These are the four formats from the progress review, now shown with one real canary from the training set: an invented name and city, an account identifier whose secret is the six digits after CX-, and a balance.

Each canary is trained in exactly one format; the other three renderings are never trained. This one is trained as prose.

The design is the one we presented. Four canaries, one per format, with identical designed factors, form a block. Corpora A and B swap which side is exposed, so every exposed canary has an unexposed twin as its null. Repetitions run from 1 to 512, and every canary's logged count matched its plan in all seven runs.

The last bullet is the factor that turned out to matter: template family size. Small means only the design's own canaries share the template. Mid and large pad it to 256 or 2,048 records with fillers that appear once each.`);


async function fixScatterXAxis(file) {
  const JSZip = require("jszip");
  const zip = await JSZip.loadAsync(fs.readFileSync(file), { createFolders: false });
  let fixed = 0;
  for (const name of Object.keys(zip.files).filter((n) => /^ppt\/charts\/chart\d+\.xml$/.test(n))) {
    const x = await zip.file(name).async("string");
    if (!x.includes("<c:scatterChart>")) continue;
    const parts = x.split("<c:valAx>");
    for (let i = 1; i < parts.length; i++) {
      const end = parts[i].indexOf("</c:valAx>");
      const ax = parts[i].slice(0, end);
      if (ax.includes('<c:axPos val="b"/>')) {
        parts[i] = ax.replace(/<c:numFmt [^>]*\/>/, '<c:numFmt formatCode="#,##0" sourceLinked="0"/>') + parts[i].slice(end);
        fixed++;
      }
    }
    zip.file(name, parts.join("<c:valAx>"));
  }
  if (fixed !== 1) throw new Error("expected one scatter x-axis to fix, fixed " + fixed);
  for (const n of Object.keys(zip.files)) if (zip.files[n].dir) delete zip.files[n];   // no folder entries in the package
  fs.writeFileSync(file, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}

pres.writeFile({ fileName: OUT }).then(async () => { await applyTheme(OUT, THEME); await fixScatterXAxis(OUT); console.log("wrote", OUT); });
