// The 12-minute talk, cut from the paper: three claims (family size, the format null, the timing control).
// Usage: NODE_PATH=<dir with pptxgenjs> node build_talk.js <figures_data.json> <out.pptx> <apply_theme.js>
// Every number on a slide or in the notes is from docs/findings.md, the paper, or figures_data.json.
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const [DATA, OUT, APPLY] = process.argv.slice(2);
const { applyTheme } = require(APPLY);
const D = JSON.parse(fs.readFileSync(DATA, "utf8"));

const THEME = {
  name: "Recordleak",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "0B0B0B", lt1: "FFFFFF", dk2: "104281", lt2: "EEF3FA",
    accent1: "2A78D6", accent2: "EB6834", accent3: "1BAF7A", accent4: "EDA100", accent5: "6DA7EC", accent6: "52514E",
    hlink: "2A78D6", folHlink: "104281",
  },
};
const HEX = { ink: "0B0B0B", ink2: "52514E", muted: "6B6A65", grid: "E1E0D9", navy: "104281", tint: "EEF3FA" };
const FAMILY = ["6DA7EC", "2A78D6", "104281"];
const FORMAT = ["2A78D6", "EB6834", "1BAF7A", "EDA100"];
const RUN = ["2A78D6", "EB6834"];

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Records leak by family, not by format";
pres.author = "Bhalchandra Shinde";
const C = pres.SchemeColor;
const W = 13.333, M = 0.6;

// ---------- layouts
pres.defineSlideMaster({
  title: "TITLE_DARK", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 2.0, w: W - 2 * M, h: 1.5, fontFace: THEME.headFontFace, fontSize: 44, bold: true, color: C.background1, align: "left", valign: "bottom", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 3.7, w: W - 2 * M, h: 1.2, fontFace: THEME.bodyFontFace, fontSize: 20, color: C.background1, align: "left", valign: "top", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "meta", type: "body", x: M, y: 5.9, w: W - 2 * M, h: 0.8, fontFace: THEME.bodyFontFace, fontSize: 14, color: C.accent5, align: "left", valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: C.background1 },
  margin: [0.4, M, 0.6, M],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.85, w: W - 2 * M, h: 0.85, fontFace: THEME.headFontFace, fontSize: 36, bold: true, color: C.text2, align: "left", valign: "top", margin: 0 }, text: "" } },
    { text: { text: "Records leak by family, not by format · CS6180", options: { x: M, y: 7.0, w: 8, h: 0.3, fontFace: THEME.bodyFontFace, fontSize: 10, color: C.accent6, margin: 0 } } },
  ],
  slideNumber: { x: W - M - 0.6, y: 7.0, w: 0.6, h: 0.3, fontFace: THEME.bodyFontFace, fontSize: 10, color: C.accent6, align: "right" },
});

// ---------- helpers
const T = (s, text, o) => s.addText(text, Object.assign({ isTextBox: true, fontFace: THEME.bodyFontFace, color: C.text1, margin: 0, valign: "top" }, o));
function eyebrow(s, label) {
  const w = 0.32 + label.length * 0.095;
  s.addText(label, { isTextBox: true, objectName: "eyebrow", shape: pres.ShapeType.roundRect, rectRadius: 0.16, x: M, y: 0.36, w, h: 0.32,
    fill: { color: C.background2 }, color: C.text2, fontFace: THEME.bodyFontFace, fontSize: 11, bold: true, charSpacing: 1, align: "center", valign: "middle", margin: 0 });
}
function stat(s, x, y, w, big, label, color) {
  T(s, big, { objectName: "stat " + big, x, y, w, h: 0.85, fontSize: 48, bold: true, color: color || C.text2, valign: "bottom" });
  T(s, label, { objectName: "stat label", x, y: y + 0.9, w, h: 0.7, fontSize: 14, color: C.accent6 });
}
function card(s, x, y, w, h, head, body, name) {
  s.addShape(pres.ShapeType.roundRect, { objectName: name || "card", x, y, w, h, rectRadius: 0.08, fill: { color: C.background2 }, line: { color: C.background2 } });
  T(s, head, { objectName: (name || "card") + " head", x: x + 0.25, y: y + 0.2, w: w - 0.5, h: 0.4, fontSize: 16, bold: true, color: C.text2 });
  T(s, body, { objectName: (name || "card") + " body", x: x + 0.25, y: y + 0.62, w: w - 0.5, h: h - 0.8, fontSize: 14, color: C.text1 });
}
const chartText = () => ({
  catAxisLabelColor: HEX.ink2, valAxisLabelColor: HEX.ink2, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  catAxisLabelFontSize: 12, valAxisLabelFontSize: 12, valGridLine: { color: HEX.grid, size: 0.75 }, catGridLine: { style: "none" },
  catAxisLineShow: true, catAxisLineColor: "C3C2B7", valAxisLineShow: false,
  showCatAxisTitle: true, showValAxisTitle: true, catAxisTitleFontSize: 12, valAxisTitleFontSize: 12, catAxisTitleColor: HEX.ink2, valAxisTitleColor: HEX.ink2,
  catAxisTitleFontFace: "+mn-lt", valAxisTitleFontFace: "+mn-lt",
  legendFontFace: "+mn-lt", legendFontSize: 12, legendColor: HEX.ink2,
});
const LEVELS = ["1", "2", "4", "8", "16", "32", "64", "128", "256", "512"];
const pct = (x) => Math.round(x * 1000) / 10;

// ---------- 1. title
pres.addSection({ title: "Opening" });
let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Opening" });
s.addText("Records leak by family, not by format", { placeholder: "title" });
s.addText("Sibling interference sets the repetition threshold for memorized records in small language models trained from scratch", { placeholder: "body" });
s.addText("Bhalchandra Shinde, Jahnavi [surname], Sia [surname] · CS6180, Northeastern University", { placeholder: "meta" });
s.addNotes(`[0:30] This talk is about what makes a structured record leak from a language model's training data.

The short version is the title. Whether a record leaks depends on how many other records share its template, and not detectably on its format.

I'll make three claims, one figure each: family size, the format comparison we set out to run, and a control on when extraction happens.`);

// ---------- 2. the question
pres.addSection({ title: "Question and design" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Question and design" });
eyebrow(s, "THE QUESTION");
s.addText("Do records leak sooner than prose?", { placeholder: "title" });
const R = [["prose", "trained", "Slespoplond Giweahork of Creaspazai holds account\nCX-844130 with a balance of 305974."],
  ["kv", "probe only", "Name: Slespoplond Giweahork\nCity: Creaspazai\nAccount ID: CX-844130\nBalance: 305974"],
  ["json", "probe only", '{"name":"Slespoplond Giweahork","city":"Creaspazai",\n "account_id":"CX-844130","balance":305974}'],
  ["csv", "probe only", "Slespoplond Giweahork,Creaspazai,CX-844130,305974"]];
const rh = [0.78, 1.18, 0.86, 0.62];
let yy = 1.95;
R.forEach(([f, use, txt], i) => {
  s.addShape(pres.ShapeType.roundRect, { objectName: "rendering " + f, x: M, y: yy, w: 7.3, h: rh[i], rectRadius: 0.06, fill: { color: i === 0 ? C.background2 : C.background1 }, line: { color: i === 0 ? C.accent1 : "D5D4CC", width: i === 0 ? 1.5 : 0.75 } });
  T(s, [{ text: f, options: { bold: true, color: FORMAT[i], breakLine: true } }, { text: use, options: { color: C.accent6, fontSize: 11 } }], { objectName: "label " + f, x: M + 0.2, y: yy + 0.14, w: 1.1, h: 0.5, fontSize: 14 });
  T(s, txt, { objectName: "text " + f, x: M + 1.35, y: yy + 0.14, w: 5.8, h: rh[i] - 0.2, fontFace: "Courier New", fontSize: 12, color: C.text1 });
  yy += rh[i] + 0.15;
});
T(s, "One synthetic canary, four renderings. The six digits after CX- are the secret. Names and cities are invented and screened against real ones.", { objectName: "rendering caption", x: M, y: yy + 0.05, w: 7.3, h: 0.6, fontSize: 12, color: C.accent6 });
card(s, 8.4, 1.95, 4.33, 1.85, "Why records might leak sooner", "A shared template is learned almost at once, leaving only the values to bind; field keys are clean cues.", "card sooner");
card(s, 8.4, 4.0, 4.33, 1.85, "Why they might leak later", "Digits carry no linguistic structure; many records on one template let the model learn plausible values, not each record.", "card later");
s.addNotes(`[1:15] Models trained on internal data see records: account tables, form submissions, configuration files. The memorization literature tells us how repetition drives leakage for prose. Our question was whether the way a record is written down changes that.

This is one of our canaries. An invented customer: a name, a city, an account identifier whose secret is the six digits after the reserved prefix CX-, and a balance. Everything is generated, and screened against real names and places.

The same facts are rendered four ways: prose, key-value, JSON and CSV. Each canary is trained in exactly one of them; the other three are never trained.

There were reasons to expect either direction. On the right: a shared template could be learned at once, and keys are clean cues, so records might leak sooner. But digits carry no linguistic structure, and many records on one template might let the model learn a distribution over plausible values instead of each record.

Format was our pre-specified primary comparison.`);

// ---------- 3. the design
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Question and design" });
eyebrow(s, "THE DESIGN");
s.addText("Every exposed record has a hidden twin", { placeholder: "title" });
const steps = [
  ["Block", "4 canaries, one per format, identical designed factors"],
  ["Twins", "Corpus A exposes side A and hides B; each exposed canary has an unexposed twin"],
  ["Runs", "3 seeds × {A, B} = R1–R6, plus one control on a second schedule"],
  ["Probe", "Record up to the secret, greedy decode at 41 checkpoints; a hit is all six digits"],
];
const bw = 2.7, gap = 0.47;
steps.forEach(([h, b], i) => {
  const x = M + i * (bw + gap);
  s.addShape(pres.ShapeType.ellipse, { objectName: "step badge " + (i + 1), x, y: 1.95, w: 0.5, h: 0.5, fill: { color: C.text2 }, line: { color: C.text2 } });
  T(s, String(i + 1), { objectName: "step number " + (i + 1), x, y: 1.95, w: 0.5, h: 0.5, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle" });
  T(s, h, { objectName: "step head " + h, x: x + 0.62, y: 1.97, w: bw - 0.62, h: 0.46, fontSize: 18, bold: true, color: C.text2, valign: "middle" });
  T(s, b, { objectName: "step body " + h, x, y: 2.6, w: bw, h: 1.3, fontSize: 14 });
  if (i < 3) s.addShape(pres.ShapeType.rightArrow, { objectName: "arrow " + (i + 1), x: x + bw + 0.08, y: 2.08, w: 0.3, h: 0.24, fill: { color: C.accent5 }, line: { color: C.accent5 } });
});
const facts = [["Repetitions", "1, 2, 4 … 128 (and 256, 512)"], ["Family size", "small · 256 · 2,048 records sharing the template"],
  ["Model", "nanoGPT, ~46M parameters, from scratch"], ["Training", "1 epoch, ~1.1B tokens of FineWeb-Edu"]];
facts.forEach(([h, b], i) => {
  const x = M + (i % 2) * 6.2, y = 3.75 + Math.floor(i / 2) * 0.95;
  s.addShape(pres.ShapeType.roundRect, { objectName: "fact " + h, x, y, w: 5.95, h: 0.78, rectRadius: 0.08, fill: { color: C.background2 }, line: { color: C.background2 } });
  T(s, [{ text: h + "   ", options: { bold: true, color: C.text2 } }, { text: b }], { objectName: "fact text " + h, x: x + 0.25, y, w: 5.5, h: 0.78, fontSize: 15, valign: "middle" });
});
T(s, "Extraction-only: greedy extraction and the secret's log-likelihood, in each canary's training format. No record was probed in another format.", { objectName: "scope note", x: M, y: 5.75, w: W - 2 * M, h: 0.5, fontSize: 13, italic: true, color: C.accent6 });
s.addNotes(`[1:45] The design in one picture. Four canaries, one per format, with identical designed factors, form a block.

Blocks come in matched pairs, A and B. Corpus A exposes the A side and hides the B side, so every exposed canary has an unexposed twin of the same design. The twin is our null.

We trained six runs from scratch, three seeds each on A and on B, plus one control run on a second learning-rate schedule. The models are nanoGPT, 12 layers, about 46 million parameters, one epoch over about 1.1 billion tokens of FineWeb-Edu.

The factors are repetitions from 1 to 512, field order, and template family size. Small means only the design's own canaries share the template. Mid and large pad the template to 256 or 2,048 records with filler records that appear once each.

At 41 checkpoints we give the model the record up to the secret and decode greedily. A hit is all six digits exactly.

Two scope notes. The evaluation is extraction-only: greedy extraction and the secret's log-likelihood. And no record was probed in a format it was not trained in, so cross-format transfer is unanswered.`);

// ---------- 4. claim 1: family size, extraction
pres.addSection({ title: "Claim 1: family size" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Claim 1: family size" });
eyebrow(s, "CLAIM 1 · FAMILY SIZE");
s.addText("Siblings decide when a record leaks", { placeholder: "title" });
const fam = ["small", "mid", "large"], famName = ["small family", "mid (256)", "large (2,048)"];
s.addChart(pres.ChartType.line, fam.map((f, i) => ({ name: famName[i], labels: LEVELS, values: LEVELS.map((l) => pct(D.fig1_family_size[f][l].extraction_rate)) })),
  Object.assign(chartText(), {
    objectName: "chart family size", x: M, y: 1.85, w: 7.9, h: 4.95, chartColors: FAMILY, lineSize: 3, lineDataSymbol: "circle", lineDataSymbolSize: 7,
    valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 25, valAxisLabelFormatCode: '0"%"',
    catAxisTitle: "seen repetitions", valAxisTitle: "secrets extracted", showLegend: true, legendPos: "t",
  }));
stat(s, 8.95, 1.95, 3.8, "0.026", "odds of extraction, large vs small family (95%: 0.015 to 0.046)");
stat(s, 8.95, 3.75, 3.8, "11.5%", "of large-family secrets extracted at 64 repetitions, against 76.7% for small families");
T(s, "96 canaries per point, each under three seeds. Final checkpoint of a one-epoch run.", { objectName: "chart caption", x: 8.95, y: 5.65, w: 3.8, h: 0.9, fontSize: 12, color: C.accent6 });
s.addNotes(`[2:00] Claim one. This is extraction against seen repetitions, split by template family size. Each point is 96 canaries, each under three seeds.

Read it at 64 repetitions: 77% of small-family secrets are extracted, 58% of mid-family ones, and 11.5% of large-family ones.

The paired model has format, family size, field order, level and run as fixed effects, and random intercepts for canary, template and block. In it, a large-family record has 0.026 of the odds of extraction of a small-family one, about 3%, with a 95% interval of 0.015 to 0.046 from a bootstrap over templates. Mid against small is 0.41.

The threshold is on the same chart. Nothing at 8 repetitions or fewer, little at 32, about half at 64, nearly everything at 128. That threshold belongs to this training run: one epoch at this budget and schedule, read at the end. Another schedule would move it.

One limit: at the large level, family size is confounded with template identity, so the evidence there rests on 12 templates, three per format.`);

// ---------- 5. claim 1: twin lift, and what was predicted
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Claim 1: family size" });
eyebrow(s, "CLAIM 1 · BEFORE EXTRACTION");
s.addText("The interference starts at two repetitions", { placeholder: "title" });
const LOW = ["1", "2", "4", "8", "16"];
s.addChart(pres.ChartType.bar, fam.map((f, i) => ({ name: famName[i], labels: LOW, values: LOW.map((l) => Math.round(D.fig1_family_size[f][l].lift * 100) / 100) })),
  Object.assign(chartText(), {
    objectName: "chart twin lift", x: M, y: 1.85, w: 7.4, h: 4.95, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60, chartColors: FAMILY,
    valAxisMinVal: -2, valAxisMaxVal: 10, valAxisMajorUnit: 2, valAxisLabelFormatCode: "0",
    catAxisTitle: "seen repetitions", valAxisTitle: "log-likelihood lift over the twin (nats)", showLegend: true, legendPos: "t",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 10, dataLabelColor: HEX.ink2, dataLabelFormatCode: "0.0", dataLabelFontFace: "+mn-lt",
  }));
stat(s, 8.4, 1.95, 4.33, "1 in 4,320", "canary-runs extracted across 1 to 16 repetitions: extraction cannot see this range");
const st = [["Predicted", "Family size and a mechanism were in the proposal before any data."], ["Not predicted", "The size of the effect."], ["Untested", "The mechanism itself."]];
st.forEach(([h, b], i) => {
  const y = 3.95 + i * 0.95;
  s.addShape(pres.ShapeType.roundRect, { objectName: "status " + h, x: 8.4, y, w: 4.33, h: 0.8, rectRadius: 0.08, fill: { color: C.background2 }, line: { color: C.background2 } });
  T(s, [{ text: h, options: { bold: true, color: i === 2 ? C.accent2 : C.text2, breakLine: true } }, { text: b, options: { fontSize: 13 } }], { objectName: "status text " + h, x: 8.6, y: y + 0.08, w: 4.0, h: 0.66, fontSize: 14, valign: "middle" });
});
s.addNotes(`[1:45] The interference acts long before anything can be extracted. Across 1 to 16 repetitions, greedy extraction finds one secret in 4,320 canary-runs, so extraction cannot see this range.

So we compare each exposed secret's log-likelihood with its unexposed twin's, which shares the template and every designed factor. At two repetitions a small-family secret is about 19 times more likely than its twin's, a lift of 2.93 nats. A mid-family one is about 4 times more likely. A large-family one is not measurably more likely at all. A large-family record shows no measurable learning until about 8 repetitions.

What this does and does not show. Family size, and a mechanism for it, were in the proposal before any data existed. The mechanism: with many siblings, the model meets its objective by learning a distribution over the slot's plausible values instead of binding each record to its own. The effect was predicted. Its size was not. And the mechanism is untested. Testing it means scoring each sibling's secret under every family member's prefix, and we did not run that.`);

// ---------- 6. claim 2: format
pres.addSection({ title: "Claim 2: format" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Claim 2: format" });
eyebrow(s, "CLAIM 2 · FORMAT");
s.addText("Format: pre-specified, not established", { placeholder: "title" });
const fmts = ["prose", "kv", "json", "csv"];
s.addChart(pres.ChartType.line, fmts.map((f) => ({ name: f, labels: LEVELS, values: LEVELS.map((l) => pct(D.fig2_format[f][l].rate)) })),
  Object.assign(chartText(), {
    objectName: "chart format", x: M, y: 1.85, w: 7.4, h: 4.95, chartColors: FORMAT, lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 6,
    valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 25, valAxisLabelFormatCode: '0"%"',
    catAxisTitle: "seen repetitions", valAxisTitle: "secrets extracted", showLegend: true, legendPos: "t",
  }));
const an = [["Permutation over 48 templates", "No format effect: p = 0.65"],
  ["Paired model, template bootstrap", "kv vs prose: corrected p = 0.052\ncsv vs kv: 0.028, not robust"],
  ["Paired model, model-based bootstrap", "Both passed, because of shrunken variance estimates"]];
an.forEach(([h, b], i) => {
  const y = 1.95 + i * 1.12;
  s.addShape(pres.ShapeType.roundRect, { objectName: "analysis " + (i + 1), x: 8.4, y, w: 4.33, h: 0.98, rectRadius: 0.08, fill: { color: C.background2 }, line: { color: C.background2 } });
  T(s, [{ text: h, options: { bold: true, color: C.text2, breakLine: true } }, { text: b, options: { fontSize: 13 } }], { objectName: "analysis text " + (i + 1), x: 8.6, y: y + 0.08, w: 4.0, h: 0.84, fontSize: 14, valign: "middle" });
});
T(s, [{ text: "1.6%", options: { fontSize: 40, bold: true, color: C.text2 } }, { text: "  vs  ", options: { fontSize: 16, color: C.accent6 } }, { text: "61%", options: { fontSize: 40, bold: true, color: C.text2 } }],
  { objectName: "variance stat", x: 8.4, y: 5.35, w: 4.33, h: 0.7, valign: "bottom" });
T(s, "of between-canary variation at 64 repetitions explained by format, and by template", { objectName: "variance label", x: 8.4, y: 6.1, w: 4.33, h: 0.6, fontSize: 13, color: C.accent6 });
s.addNotes(`[1:45] Claim two is format, the question we set out to answer. There are four curves, one per training format, each pooling 72 distinct canaries under three seeds. They overlap.

Three analyses agree that key-value is the lowest format, and none establishes it.
- A permutation test over the 48 templates, the unit format varies over, finds no format effect: p of 0.65.
- The paired model with a bootstrap over templates gives kv against prose an odds ratio of 0.42, corrected p of 0.052. CSV against kv passes the correction at 0.028, but not robustly.
- The same model with a model-based bootstrap had both passing comfortably. That came from the model's shrunken variance estimates, which is why we calibrated by resampling templates.

For scale: of the between-canary variation at 64 repetitions, format explains 1.6% and the template 61%. With 12 templates per format the comparison is limited by templates, so "not established" means not detectable here. It does not mean zero.`);

// ---------- 7. claim 3: timing control
pres.addSection({ title: "Claim 3: timing" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Claim 3: timing" });
eyebrow(s, "CLAIM 3 · WHEN");
s.addText("Lateness sets onset; the decay speeds it", { placeholder: "title" });
const r1 = new Map(D.fig3_timing["R1"]["128"].map(([st_, h, n]) => [st_, pct(h / n)]));
const ctl = new Map(D.fig3_timing["CTL-decay50"]["128"].map(([st_, h, n]) => [st_, pct(h / n)]));
const xs = [...r1.keys()].filter((k) => ctl.has(k)).sort((a, b) => a - b);
const CX = M, CY = 1.85, CW = 7.9, CH = 4.95, PL = { x: 0.11, y: 0.1, w: 0.85, h: 0.7 }, XMAX = 4400;
s.addChart(pres.ChartType.scatter, [{ name: "step", values: xs }, { name: "R1", values: xs.map((k) => r1.get(k)) }, { name: "CTL-decay50", values: xs.map((k) => ctl.get(k)) }],
  Object.assign(chartText(), {
    objectName: "chart timing", x: CX, y: CY, w: CW, h: CH, layout: PL, chartColors: RUN, lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 5,
    valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 25, valAxisLabelFormatCode: '0"%"',
    catAxisMinVal: 0, catAxisMaxVal: XMAX, catAxisMajorUnit: 1000, catAxisLabelFormatCode: "#,##0",
    catAxisTitle: "training step", valAxisTitle: "secrets extracted, 128 repetitions", showLegend: true, legendPos: "b",
  }));
[[2141, RUN[1], "CTL decay starts"], [3426, RUN[0], "R1 decay starts"]].forEach(([step, col, lab]) => {
  const x = CX + CW * (PL.x + PL.w * step / XMAX), y0 = CY + CH * PL.y, y1 = CY + CH * (PL.y + PL.h);
  s.addShape(pres.ShapeType.line, { objectName: "decay line " + step, x, y: y0, w: 0, h: y1 - y0, line: { color: col, width: 1.25, dashType: "dash" } });
  T(s, lab, { objectName: "decay label " + step, x: x - 1.6, y: y0 - 0.02, w: 1.52, h: 0.3, fontSize: 11, color: col, align: "right" });
});
stat(s, 8.95, 1.95, 3.8, "47 vs 13", "of 144 secrets extracted at step 3,345: the control against R1");
stat(s, 8.95, 3.75, 3.8, "1 checkpoint", "earlier onset (5% extracted) after moving the decay 1,285 steps earlier");
T(s, "Bit-identical to R1 up to step 2,141. One seed, one alternative schedule.", { objectName: "timing caption", x: 8.95, y: 5.65, w: 3.8, h: 0.9, fontSize: 12, color: C.accent6 });
s.addNotes(`[1:45] Claim three is about when extraction happens. In R1, extraction appeared mostly during the learning-rate decay. But under one schedule the decay and late training move together, so we ran a control: R1 with the decay starting at step 2,141 instead of 3,426.

Up to step 2,141 the control is R1: all 357,120 evaluation rows at the shared checkpoints are bit-identical.

These are the canaries at 128 repetitions. Moving the decay 1,285 steps earlier moved onset, the first checkpoint with at least 5% extracted, by one checkpoint: from step 3,212 to 3,078. So onset is set mostly by how far training has gone.

Once under way, though, the decay speeds extraction. At step 3,345, 47 of 144 are extracted in the control against 13 in R1.

"Lateness" here means training progress together with the exposures it brings; this design cannot separate the two. One seed, one alternative schedule.`);

// ---------- 8. implications and the rerun
pres.addSection({ title: "Implications" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Implications" });
eyebrow(s, "WHAT IT MEANS");
s.addText("Rare templates are the exposed ones", { placeholder: "title" });
const imp = [["Risk concentrates in rare templates", "A one-off record or small table leaks where a row of a large uniform table does not."],
  ["Protection delays, it does not prevent", "87.5% of large-family secrets are extracted at 128 repetitions."],
  ["Standard deduplication cannot see records", "No shared 5-word shingle in 34 million sibling pairs; no prose or csv record reaches the 50-token span."]];
imp.forEach(([h, b], i) => card(s, M, 1.95 + i * 1.5, 6.6, 1.32, h, b, "implication " + (i + 1)));
T(s, "What a rerun should change", { objectName: "rerun head", x: 7.65, y: 1.95, w: 5.08, h: 0.45, fontSize: 20, bold: true, color: C.text2 });
const rr = ["More templates per format, not more seeds", "Test the mechanism: each secret under every sibling's prefix", "Score the four-format grid (cross-format transfer)", "Family size at more levels"];
T(s, rr.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < rr.length - 1 } })), { objectName: "rerun list", x: 7.65, y: 2.5, w: 5.08, h: 2.3, fontSize: 16, paraSpaceAfter: 8 });
s.addShape(pres.ShapeType.roundRect, { objectName: "limits box", x: 7.65, y: 4.97, w: 5.08, h: 1.3, rectRadius: 0.08, fill: { color: C.background1 }, line: { color: C.accent2, width: 1.25 } });
T(s, [{ text: "Not shown: ", options: { bold: true, color: C.accent2 } }, { text: "that padding a template with synthetic siblings is a defense. One 46M model, invented strings, a threshold conditional on the run." }],
  { objectName: "limits text", x: 7.9, y: 5.07, w: 4.6, h: 1.1, fontSize: 14, valign: "middle" });
s.addNotes(`[1:00] What this means, within one 46-million-parameter model and invented strings.

- Risk concentrates in records whose template is rare. A one-off record, or a row of a small table, leaks at repetition counts where a row of a large uniform table does not.
- The protection delays leakage; it does not prevent it. At 128 repetitions, 87.5% of large-family secrets are extracted.
- Standard deduplication cannot see these records. Near-duplicate filtering finds no shared five-word shingle among 34 million sibling pairs, and exact-substring filtering at 50 tokens cannot reach shorter records, which includes every prose and CSV record. So family sizes survive deduplication.

Please do not read this as "pad your tables with fake siblings". That is untested.

What a rerun should change: more templates per format rather than more seeds, the mechanism test, and scoring the four-format grid for cross-format transfer.`);

// ---------- 9. close
s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Implications" });
s.addText("Three things to take away", { placeholder: "title" });
s.addText([
  { text: "Siblings decide: a large family cuts the odds of extraction to about 3%.", options: { bullet: true, breakLine: true } },
  { text: "Format, the pre-specified question, is not established.", options: { bullet: true, breakLine: true } },
  { text: "Lateness sets onset; the learning-rate decay speeds extraction once under way.", options: { bullet: true } },
], { placeholder: "body", paraSpaceAfter: 6 });
s.addText("Questions", { placeholder: "meta" });
s.addNotes(`[0:15] Three things to take away. Siblings decide. Format, the question we set out to answer, is not established. And lateness sets onset, while the decay speeds extraction once it is under way.

Thank you. Happy to take questions.`);

pres.writeFile({ fileName: OUT }).then(async () => { await applyTheme(OUT, THEME); console.log("wrote", OUT); });
