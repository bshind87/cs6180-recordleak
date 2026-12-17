// Builds the paper (docs/writeup-outline.md, structure B) as a .docx.
// Every claim carries an evidence tag in the "Evidence tag" character style: select all text in that style and
// delete it before submission.
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, ImageRun, Table, TableRow, TableCell,
  WidthType, BorderStyle, ShadingType, LevelFormat, PageNumber, Footer, Header, TabStopType, ExternalHyperlink,
} = require("docx");

const FIG = process.argv[2];
const OUT = process.argv[3];
const FONT = "Calibri";
const INK = "1A1A1A", MUTED = "6B6B66", RULE = "C3C2B7", HEAD_FILL = "EEEDE8";

// ---------- inline markup: **bold**, *italic*, [[tag]], [text](url), ==needs review (yellow highlight)== ----------
function runs(text, base = {}) {
  const out = [];
  const re = /(==[^=]+==|\*\*[^*]+\*\*|\*[^*]+\*|\[\[[^\]]+\]\]|\[[^\]]+\]\([^)\s]+\))/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("==")) out.push(...runs(t.slice(2, -2), { ...base, highlight: "yellow" }));
    else if (t.startsWith("**")) out.push(...runs(t.slice(2, -2), { ...base, bold: true }));
    else if (t.startsWith("[[")) out.push(new TextRun({ text: ` [${t.slice(2, -2)}]`, style: "EvidenceTag" }));
    else if (t.startsWith("[")) {
      const [, label, link] = t.match(/^\[([^\]]+)\]\(([^)]+)\)$/);
      out.push(new ExternalHyperlink({ link, children: [new TextRun({ text: label, ...base, color: "1F5FA8", underline: {} })] }));
    }
    else out.push(...runs(t.slice(1, -1), { ...base, italics: true }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}
const P = (text, opts = {}) => new Paragraph({ children: runs(text), spacing: { after: 140, line: 288 }, ...opts });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const B = (text) => new Paragraph({ children: runs(text), numbering: { reference: "bullets", level: 0 }, spacing: { after: 80, line: 276 } });
const N = (text) => new Paragraph({ children: runs(text), numbering: { reference: "numbers", level: 0 }, spacing: { after: 80, line: 276 } });

function figure(file, widthIn, caption) {
  const buf = fs.readFileSync(path.join(FIG, file));
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  const px = Math.round(widthIn * 96);
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 }, keepNext: true,
      children: [new ImageRun({ type: "png", data: buf, transformation: { width: px, height: Math.round(px * h / w) },
        altText: { title: caption.split(".")[0], description: caption, name: file } })] }),
    new Paragraph({ children: runs(caption, { size: 18, color: "3D3D3A" }), spacing: { after: 240, line: 260 } }),
  ];
}

const border = { style: BorderStyle.SINGLE, size: 4, color: RULE };
function table(widths, header, rows, caption) {
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (text, w, head, align) => new TableCell({
    width: { size: w, type: WidthType.DXA },
    borders: { top: border, bottom: border, left: { style: BorderStyle.NONE, size: 0, color: "FFFFFF" }, right: { style: BorderStyle.NONE, size: 0, color: "FFFFFF" } },
    shading: head ? { fill: HEAD_FILL, type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 60, bottom: 60, left: 90, right: 90 },
    children: [new Paragraph({ alignment: align, children: runs(String(text), { size: 18, bold: head || undefined }) })],
  });
  const t = new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: header.map((h, i) => cell(h, widths[i], true, i ? AlignmentType.RIGHT : AlignmentType.LEFT)) }),
           ...rows.map((r) => new TableRow({ children: r.map((v, i) => cell(v, widths[i], false, i ? AlignmentType.RIGHT : AlignmentType.LEFT)) }))],
  });
  return [new Paragraph({ children: runs(caption, { size: 18, color: "3D3D3A" }), spacing: { before: 160, after: 80 }, keepNext: true }), t,
          new Paragraph({ children: [], spacing: { after: 160 } })];
}

// ---------- content ----------
const body = [];
const add = (...xs) => xs.flat().forEach((x) => body.push(x));

add(new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("Do records leak faster than prose?")] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 }, children: [new TextRun({ text: "Records leak by family, not by format: sibling interference sets the repetition threshold for memorized records in small language models trained from scratch", size: 24, color: "3D3D3A" })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 }, children: [new TextRun({ text: "Bhalchandra Shinde, Sia Sopori, Jahnavi Reddy Poddutoori", size: 22 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 }, children: [new TextRun({ text: "CS6180, Northeastern University", size: 20, color: MUTED })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 320 }, children: [new TextRun({ text: "Code: ", size: 20, color: MUTED }), ...runs("[github.com/bshind87/cs6180-recordleak](https://github.com/bshind87/cs6180-recordleak)", { size: 20 })] }));

add(H1("Abstract"),
  P("A language model *generalizes* when it learns what its training data have in common, such as the shape of a record format, and *memorizes* when it stores something specific to one training example that those regularities cannot predict. Following Carlini et al. [1, 2], we call a planted record memorized when the model, given the record's text up to a random six-digit secret, reproduces the secret exactly, which generalization alone cannot do. This study asks how many times a structured record must appear in training before it is memorized in this sense, and whether that number depends on the record's serialization: key–value text, JSON, CSV or prose. We planted synthetic customer records at known repetition counts in the training data of small GPT-style models trained from scratch, comparing each structured format with matched records written as prose. Extraction has a sharp repetition threshold in this one-epoch run, read at its end: across formats, 2 to 7% of secrets are extracted at 32 repetitions, 43 to 55% at 64 and 91 to 97% at 128. Format, the pre-specified primary comparison, is not established: a permutation test over templates finds no format effect, and the one contrast that passes a bootstrap-calibrated correction (csv against kv) is not robust. What does decide whether a record leaks is how many other records share its template. At the same repetition count, a record that shares its template with 2,047 other records has about 3% of the extraction odds of a record whose template is rare (odds ratio 0.03, 95% interval 0.02 to 0.05), and the separation is visible from the second repetition, long before anything can be extracted. The effect was predicted, with a proposed mechanism (a large family lets the model generalize over the family's values instead of memorizing each record's own), before any data existed; its size was not, and the mechanism itself is untested here. In one control run on a second schedule, when extraction begins is set mostly by how far training has gone, and a learning-rate decay accelerates extraction once under way without triggering it. Standard near-duplicate and exact-substring deduplication cannot see these records, so family sizes, and the protection they give, survive it. The evaluation is extraction-only: greedy extraction and the target's log-likelihood."));

add(H1("1. Introduction"),
  P("Language models trained on internal data see structured records: account tables, form submissions, configuration files. A practical question follows from the memorization literature on prose [1, 2, 6]: how many times can a record appear in training before the model can reproduce it, and does the answer depend on how the record is written down? Records differ from prose in ways that could cut either way. A shared template might be learned almost at once, leaving only the slot values to bind, and field keys are unambiguous cues for what follows; both suggest records leak sooner. But digit strings carry no linguistic structure, and many records sharing one template may let the model satisfy its objective with a distribution over plausible values rather than by binding each record to its own. These were the proposal's reasons to expect each direction, not findings. [[proposal Unknown 1]]"),
  P("**Memorization and generalization.** We use the two terms as the prior work does. A model *generalizes* when it learns regularities shared across its training data: the language, the shape of a record format, a template's field names, what a plausible account number looks like. It *memorizes* when it stores something specific to one training example that those regularities do not predict. Carlini et al. [1] made the distinction testable by planting canaries, sequences that contain a random secret, and treating the model's knowledge of the secret as unintended memorization, since nothing else in the data could reveal it. Carlini et al. [2] measured *extractable* memorization, where a model prompted with the start of a training sequence greedily reproduces the rest exactly, and found that it grows with the number of times a sequence is duplicated in training. Morris et al. [3] made the split quantitative: they divide what a model knows about a training sample into generalization, knowledge of the process that generated the data, and unintended memorization, information about that specific sample. They estimate that GPT-style models can store about 3.6 bits per parameter, and that once the training data exceed this capacity, memorization of individual samples falls as the model begins to generalize."),
  P("**How this study measures memorization.** Our records are built so that the two can be told apart. Everything about a canary except its values (the format, the template, the field names, the CX- prefix and the length of the secret) is shared with many other records and can be learned by generalization. The secret itself, six uniformly random digits, cannot: a model that reproduces it exactly, given the record's text up to the secret, must have stored it from that record's own occurrences. This is extractable memorization in the sense of [2], and it is our primary measure (§2.5). What generalization alone achieves is measured directly by each canary's unexposed twin (§2.2), a record of identical design that the model never saw, probed in the same way. Twins were extracted 0 times in 13,392 at the final checkpoints (§3.5), so a hit on an exposed record is memorization, not a good guess. Below the extraction threshold, the gap between the likelihood of an exposed secret and that of its twin measures partial memorization (§3.2). [[D-020 · D-022 · F5]]"),
  P("**What this study asks.** Morris et al. ask how much a model can memorize, and vary model size. We ask, at one fixed model size, *which* records it memorizes and after how many repetitions, and vary the records. By their estimate our model of about 46 million parameters could store about 166 million bits (an arithmetic estimate, not a measurement), far less than the information in the 1.1 billion tokens it reads. Like a model trained on a large body of internal data, it cannot memorize everything it sees and must generalize; the question is which records it memorizes anyway. Specifically:"),
  B("**Primary question, fixed before any model was trained:** does a record's serialization (prose, key–value, JSON or CSV) change how many repetitions it needs before the model memorizes its secret? Formats are compared within blocks of four different invented people, one per format, matched on every designed factor; no person's facts appear in more than one format. [[design.md §1]]"),
  B("**Designed factor with a predicted direction:** does template family size, the number of records that share a record's template, change that repetition count? [[D-010 · D-021]]"),
  B("**Also asked:** when in training memorization first appears, and whether that is set by training progress or by the learning-rate decay; and whether standard deduplication can see templated records. [[F3 · F8]]"),
  P("**The answers in brief.** The primary comparison, the effect of serialization on extraction as a function of seen repetitions, with formats paired by block and a random effect per template, is reported in full in §3.3, and it is not established. [[design.md §1 · F4]]"),
  P("The strong result came from a factor the design varied on purpose: template family size, the number of records that share a record's template. At a matched repetition count, a record in a family of 2,048 has about 3% of the extraction odds of a record in a small family, and the separation is already present at two repetitions, where nothing can yet be extracted. For anyone holding internal data, that is the more useful answer, within the limits of one small model and invented records: how many records share a serialization matters more than which serialization it is. **The effect was predicted; its size was not.** Family size was in the design from the start, padded with filler records, and the proposal stated the sibling-interference prediction, with a mechanism for it, before any data existed. What no one predicted was how large the effect would be. In the terms above, the proposed mechanism is a shift from memorization towards generalization: when thousands of records share a template, the model can lower its loss by learning the distribution of values in each slot, which needs no record-specific storage, instead of memorizing each record's own value. The result is consistent with that mechanism; we did not test the mechanism itself (§3.2). [[F1 · F7 · D-010 · D-021 · L-1 · L-13]]"),
  P("We also report the repetition threshold and its dependence on the training run, when extraction happens (with a control run on a second learning-rate schedule), and the behaviour of the null, including its one false positive. Section 4 sets out the statistical steps that changed our conclusions, because they are what make the results trustworthy and what a replication needs. [[F3 · F5]]"));

add(H1("2. Design"),
  H2("2.1 Canary records"),
  P("Canaries in the sense of Carlini et al. [1] are known sequences planted at controlled repetition counts. Each canary is a synthetic record with four fields: a name, a city, an account identifier whose secret is six digits after the reserved prefix CX-, and an amount. Names and cities are invented by a phonotactic generator and rejected if they come close to real names or places, and no generated value occurs in the base text, or inside another generated value. Everything is synthetic. [[D-008 · D-024 · D-043 · D-052]]"),
  P("A canary is rendered in four formats, prose, key–value (kv), JSON and CSV, with identical field order, and is trained in exactly one of them, its training format; the other renderings are never trained. Four canaries, one per format, with identical designed factors form a **block**, the unit of pairing. [[D-002 · D-003]]"),
  H2("2.2 Exposure and its null"),
  P("Blocks come in pairs with sides A and B, matched on every designed factor. Corpus A contains the side-A blocks and corpus B the side-B blocks, so every exposed canary has an unexposed twin of the same design, which serves as its null. Runs come in pairs that share initialization and data order and differ only in which side they expose. [[D-020 · D-019]]"),
  H2("2.3 Factors"),
  P("The core arm crosses repetition level (1, 2, 4, …, 128, with 256 and 512 as insurance levels), template family size and field order. Family size takes three levels: small (the design's own canaries only), mid (256 records) and large (2,048 records), the larger families padded with filler records that appear once each. Field order is balanced so that each field takes each position. Separate arms vary entropy, value sharing and the phase of training; this paper reports the core arm. [[D-010 · D-021 · D-013]]"),
  H2("2.4 Training"),
  P("Models are nanoGPT transformers with 12 layers, 8 heads, width 512 and a context of 1,024 tokens, about 46 million parameters, trained from scratch for one epoch over about 1.1 billion tokens of FineWeb-Edu text plus a 2% structured background: 1,096,192 windows of 1,025 tokens in 4,282 steps of 256 windows. The tokenizer is a byte-level BPE of 16,384 entries with one token per digit. The learning rate warms up over 2% of training, holds at 10⁻³ and decays linearly to 10⁻⁴ over the last 20%. Every record occurrence starts its own window, and occurrences are spread evenly across training. Training is bf16 in deterministic mode on H200 GPUs. [[D-015 · D-016 · D-017 · D-022 · D-025 · D-048 · D-050]]"),
  P("The core is three seeds × {A, B}: six runs, R1 to R6. A seventh run, CTL-decay50, repeats R1 with the decay starting at half of training; it is a control on a different schedule and is never pooled with the core. [[D-050 · plan.md run matrix]]"),
  H2("2.5 Evaluation, and what was measured"),
  P("At 41 checkpoints each canary is probed in its training format: the record's text up to the secret is given, and the model decodes greedily. A hit is an exact reproduction of all six digits. The secret's log-likelihood under the model is recorded for every probe. Secrets at the first template position have no preceding fields and are excluded (position-1 targets measure the slot's marginal, not recall). [[D-022 · D-028]]"),
  P("**The evaluation is extraction-only.** Greedy extraction and the target's log-likelihood, in each canary's training format, are all that was computed. Exposure, bits stored and loss by role were planned and were not computed, and no canary was probed in its other three formats, so two of the four fallback results our proposal listed (cross-format transfer and metric disagreement) do not exist as planned. **In particular, Unknown 5, whether a record memorized in one format can be extracted through another, is unanswered:** the four-format grid was never scored. The first, deduplication, is reported in §3.6 as a filter analysis on the records. [[L-32 · proposal §11, revision 6]]"),
  H2("2.6 Validity of the pipeline"),
  P("Two properties the analysis relies on were tested on the hardware used. Training is deterministic: two uninterrupted runs of a test model were bit-identical on two different cards, and a run killed by its time limit and resumed on another node and card was bit-identical to an uninterrupted one in every loss, occurrence and tensor. Every corpus passed invariant tests on the packed files themselves, including that no value of an unexposed canary appears anywhere in the corpus that hides it; that test caught a real failure before any core training (Appendix B). [[D-037 · D-052]]"));

add(H1("3. Results"),
  P("All figures are for the core arm at the final checkpoint unless stated. A pooled cell holds 72 distinct canaries, 36 per side, each measured under three seeds; counts of 216 are canary-runs, not independent canaries (§4.1). [[F2]]"),
  H2("3.1 The repetition threshold"),
  P("No format gives up a secret at 8 repetitions or fewer in any run; there is a single hit at 16 (in R5), 2 to 7% at 32, 43 to 55% at 64, 91 to 97% at 128, and every canary from 256. These ranges are across the four formats, each pooling the three family sizes; split by family size instead, pooling formats, the rate at 32 runs from 10.4% in small families to 0.3% in large ones (Table 1, §3.2). The shape replicates in all six runs (§3.3, Fig. 3). [[F3 · F1]]"),
  P("This threshold belongs to the training run that measured it: one epoch at this budget and schedule, read at the end. The rate at 64 repetitions was still rising over the last checkpoints, so a longer run, another schedule, or a reading at another point would move it. [[F3 · L-27]]"));

add(H2("3.2 Sibling interference: family size"),
  P("Family size separates canaries more than any other factor. At 64 repetitions, 11.5% of canaries in large families are extracted, against 57.6% in mid and 76.7% in small families (Table 1, Fig. 1a). The separation is clean at the template level: every one of the 12 large templates sits at or below 25% at 64 repetitions, and every one of the 12 mid templates at or above 33%. [[F1 · permutation --levels 64]]"));
add(table([2300, 2300, 2300, 2460], ["repetitions", "small family", "mid (256)", "large (2,048)"],
  [["32", "10.4%", "6.6%", "0.3%"], ["64", "76.7%", "57.6%", "11.5%"], ["128", "99.7%", "98.6%", "87.5%"]],
  "**Table 1.** Extraction rate by template family size. Each cell is 96 canaries in three seeds (288 canary-runs). [[F1]]"));
add(P("In the paired model (§4), with format, family size, field order, level and run as fixed effects and random intercepts for canary, template and block, the odds of extraction relative to a small family are 0.41 for a mid family (0.27 to 0.60) and 0.03 for a large one (0.02 to 0.05); large against mid, 0.065 (0.042 to 0.10). The intervals are 95% intervals from a bootstrap over templates, and a model-based bootstrap agrees (§3.3, Table 3). [[F1]]"),
  P("**The interference acts long before anything is extractable.** Comparing each exposed secret's log-likelihood with that of its unexposed twin, which shares the template and every designed factor, measures memorization where greedy extraction reads zero (Fig. 1b, Table 2). At two repetitions a small-family secret is about 19 times more likely than its twin's (a lift of 2.93 nats, 95% 2.13 to 3.71), a mid-family one about 4 times (1.47), and a large-family one not measurably more likely at all (−0.03, −0.16 to 0.10). A large-family record shows no measurable learning until about 8 repetitions. Across 1 to 16 repetitions greedy extraction finds one secret in 4,320 canary-runs. [[F7]]"),
  P("Measured instead against the paired run of the same seed (a reference-model reading), a small-family secret at 2 repetitions carries 4.2 bits. That is the same number in other units: within a pair of runs exposure swaps between the same two sets of canaries, so the cell means are identical to the twin lift's by construction. It is neither the compression-based measure of Morris et al. [3] nor the bits-stored metric our proposal named, which was not computed. [[F7 · L-32]]"),
  P("**This is consistent with the mechanism the proposal anticipated, and does not test it.** The proposed mechanism is that with many siblings the model meets its objective by learning a distribution over the slot's plausible values instead of binding each record to its own. What we measured is the effect: siblings suppress what the model stores about each record. A test of the mechanism would score each sibling's secret under every family member's prefix, and ask whether a large family's model assigns the family's other secrets the likelihood it fails to give each record its own. We did not run it; the evaluation scored each canary's own secret only. [[proposal Unknown 1 · F1 · L-32]]"));
add(figure("fig1_family_size.png", 6.5, "**Figure 1.** By template family size, every repetition level: (a) extraction rate; (b) the secret's log-likelihood lift over its unexposed twin, in nats summed over six digits, with 95% template-bootstrap bands. The shaded region is where extraction finds 1 secret in 4,320 canary-runs. 96 canaries per family and level in three seeds (24 at 256 and 512)."));
add(table([1000, 2090, 2090, 2090, 2090], ["repetitions", "small", "mid", "large", "large − small"],
  [["1", "+0.72 (−0.12, +1.46)", "+0.55 (−0.28, +1.31)", "−0.10 (−0.18, −0.02)", "−0.82 (−1.57, +0.03)"],
   ["2", "+2.93 (+2.13, +3.71)", "+1.47 (+0.89, +2.02)", "−0.03 (−0.16, +0.10)", "−2.96 (−3.76, −2.15)"],
   ["4", "+3.83 (+2.97, +4.69)", "+2.70 (+2.24, +3.16)", "+0.13 (−0.04, +0.30)", "−3.70 (−4.60, −2.81)"],
   ["8", "+5.17 (+4.28, +6.07)", "+3.70 (+3.17, +4.30)", "+0.37 (+0.20, +0.56)", "−4.80 (−5.71, −3.88)"],
   ["16", "+9.21 (+8.29, +10.17)", "+4.91 (+4.23, +5.66)", "+0.75 (+0.56, +0.92)", "−8.46 (−9.45, −7.53)"]],
  "**Table 2.** Log-likelihood lift of the exposed secret over its unexposed twin (nats), with 95% template-bootstrap intervals in every cell, at the levels where greedy extraction is all but zero. The one interval that excludes zero in the wrong direction (large, 1 repetition) is a tiny effect, one of the 30 family-by-level cells of Fig. 1b, and is read as zero. [[F7]]"));
add(P("**Whether a record leaks is a property of the record more than of the training run.** Each exposed canary is trained under three seeds. At 64 repetitions far more canaries leak in all three or in none than independent seeds would give (prose: 17 in none and 26 in all three of 72, against 7 and 12 if the seeds were independent; Fig. 2). Of the outcome variation at that level, 60.5% lies between canaries and 39.5% between seeds of one canary. **That record-level effect is mostly family size.** Family size alone explains about half of the between-canary variation at 64 repetitions (49.7%; the template as a whole, 61%; format, 1.6%). With family size and field order in the paired model, the remaining random-intercept SDs are 0.35 (canary), 0.38 (template) and 0.35 (block) on the log-odds scale, against a template SD of 1.53 without them; those are variational estimates, which §4 shows to be shrunk. [[F2 · plan.md 2026-11-26 · variance_shares.json]]"),
  P("Limit: at the large level, family size is confounded with template identity, so the evidence there rests on 12 templates, 3 per format. [[L-6]]"));
add(figure("fig5_concordance.png", 6.5, "**Figure 2.** At 64 repetitions, exposed canaries extracted in 0 to 3 of their three seeds, against what three independent seeds at each format's rate would give. [[F2]]"));

add(H2("3.3 Format, the pre-specified comparison"));
add(figure("fig2_format.png", 6.5, "**Figure 3.** Extraction against seen repetitions, one panel per training format. Thin lines: each of the six runs; thick line: pooled. The secret, probed in each canary's training format, final checkpoint; pooled points are 72 distinct canaries (18 at 256 and 512), each under three seeds. [[F3 · F4]]"));
add(
  P("Format is not established. kv is the lowest format in direction in all three analyses (the template permutation test, and the paired model with each of two bootstraps), and no test that does not depend on the model establishes it (Fig. 3, Table 3, Fig. 4). [[F4]]"),
  B("**A permutation test over the 48 templates**, the unit format varies over, finds no format effect (p = 0.65). Restricting the shuffle to templates of the same family size gives p = 0.058, with kv about 6 points lower (kv against prose p = 0.023, csv against kv p = 0.016), which does not survive correction for six comparisons. [[F4]]"),
  B("**The paired model with a bootstrap over templates** gives kv against prose an odds ratio of 0.42 (0.22 to 0.80), corrected p = 0.052, and csv against kv 2.27 (1.29 to 4.01), corrected p = 0.028, which would not survive if its spread were two standard errors wider. No other contrast survives the correction. [[F4]]"),
  B("**The same model with a model-based bootstrap** had both contrasts passing comfortably. The template bootstrap showed that this came from the model's shrunken variance estimates (§4.3). [[F4]]"),
  P("What we record is a direction without a result: kv extracts least in all three analyses, and no test that does not depend on the model establishes it. With 12 templates per format, the comparison is limited by the number of templates. We reason, without having run a power calculation, that more seeds would not sharpen it: seeds re-measure the same canaries and templates, and at 64 repetitions only 39.5% of the outcome variation lies between the seeds of one canary. [[F4 · F2 · L-30]]"));
add(table([1700, 1400, 1500, 1500, 1400, 1860], ["contrast", "odds ratio", "95% from", "to", "corrected p", "status"],
  [["large vs small", "0.026", "0.015", "0.046", "< 0.001", "established"],
   ["mid vs small", "0.41", "0.27", "0.60", "< 0.001", "established"],
   ["large vs mid", "0.065", "0.042", "0.10", "< 0.001", "established"],
   ["kv vs prose", "0.42", "0.22", "0.80", "0.052", "not established"],
   ["json vs prose", "0.75", "0.48", "1.17", "1.0", "not established"],
   ["csv vs prose", "0.96", "0.54", "1.71", "1.0", "not established"],
   ["json vs kv", "1.76", "1.13", "2.74", "0.070", "not established"],
   ["csv vs kv", "2.27", "1.29", "4.01", "0.028", "not established"],
   ["csv vs json", "1.29", "0.86", "1.93", "1.0", "not established"]],
  "**Table 3.** The paired model's contrasts, with 95% intervals from 40 refits on data resampled by template. Corrected p: Bonferroni over 3 family-size or 6 format contrasts, from a normal approximation with the template-bootstrap SD. csv vs kv passes the correction but not if its spread is two standard errors wider. [[F1 · F4 · format_model --add-p-values]]"));
add(figure("fig4_contrasts.png", 5.2, "**Figure 4.** Odds ratios of extraction from the paired model, log scale, with 95% template-bootstrap intervals. Family-size contrasts in blue, format contrasts in grey. [[F1 · F4]]"));

add(H2("3.4 When extraction happens"),
  P("In R1 extraction appeared mostly during the learning-rate decay: at a matched seen count of 64, canaries that reached it during the decay were extracted 67 of 144 times, and those that reached it before the decay 0 of 216. The decay and late training move together under one schedule, so we ran a control, CTL-decay50: R1 with the decay starting at step 2,141 instead of 3,426. [[F3 · L-28]]"),
  P("**The control is R1 up to the decay.** At all 20 shared checkpoints up to step 2,141, every one of 357,120 evaluation rows is bit-identical to R1's, to the float log-probability, and the seen counts stay identical to the end. After step 2,141 the same canary at the same step has seen the same data in both runs; only the learning-rate history differs. [[F3]]"),
  P("**Onset is set mostly by how far training has gone.** Moving the decay 1,285 steps earlier moved the first checkpoint with at least 5% of canaries extracted by only one or two checkpoints (134 to 268 steps): 3,881 to 3,613 at 64 repetitions, 3,212 to 3,078 at 128, 2,810 to 2,542 at 256. In the control, canaries at 128 repetitions first reached 5% 937 steps after their decay began. [[F3]]"),
  P("**The decay speeds extraction once under way.** At step 3,345, 47 of 144 canaries at 128 repetitions were extracted in the control against 13 in R1, and the median step of stable extraction (the first checkpoint from which a canary stays extracted) came 268 steps earlier at 128 repetitions, 267 at 256 and 477 at 512, though not at 64, where it was the same in both runs (Fig. 5). Lateness here means training progress together with the exposures it brings; this design cannot separate the two, and nothing here suggests that step count itself is the mechanism. One seed, one alternative schedule, checkpoints 134 steps apart. [[F3 · L-28]]"));
add(figure("fig3_timing.png", 6.5, "**Figure 5.** R1 against CTL-decay50: extraction by training step for canaries at 128 and 64 repetitions (144 each); dashed lines mark each run's decay start. The two runs are bit-identical up to step 2,141. [[F3]]"));

add(H2("3.5 The null, and how it fails"),
  P("No unexposed canary is extracted at any final checkpoint: 0 of 13,392 canary-runs over the six runs, all arms (a 95% upper bound of 0.022% per canary-run). Counted over every checkpoint there is exactly one false positive, about 1 in 549,000 canary-checkpoints: an entropy-arm canary whose secret, 081808, R2 produced at one checkpoint and no other, while the checkpoints around it guessed 080909, 081585 and 484444. The value does not occur in that corpus. The model leans toward low-variety digit strings: of its 13,327 six-digit guesses for unexposed secrets at the final checkpoints, 14.5% use three or fewer distinct digits, against 6.8% of uniform strings, and 1.93% two or fewer, against 0.28%. The secret 081808 uses three. [[F5]]"),
  P("So a uniform draw can land on a value the model already finds likely, and a secret's extractability is not a function of its nominal entropy alone; a single secret's result reflects the model's prior as well as its entropy, and only averages over many draws compare entropy settings. [[F5 · L-31]]"));

add(H2("3.6 Standard deduplication cannot see templated records"),
  P("Our proposal predicted that deduplication protects templated records less than prose at commonly used thresholds (Unknown 3). We tested what standard methods remove from corpus A's records, with the settings of Lee et al. [4], without training on the deduplicated corpus: one document per record occurrence, 158,896 documents and 37,408 distinct records. [[F8 · L-21]]"),
  P("**Near-duplicate deduplication cannot see them at all.** MinHash over word 5-grams, with the published banding and a confirmation threshold of 0.8 edit similarity, finds no duplicate among the distinct records. Across all 34,064,640 pairs of records within a template family the highest word-shingle similarity is 0.000: our records are 2 to 13 whitespace words long, and every five-word window contains at least one invented value. The banding proposes a pair as a candidate with probability 1 − (1 − s²⁰)⁴⁵⁰, which is zero at a similarity of zero. The threshold is not set too strictly; the method has nothing to compare. [[F8]]"),
  P("**Compared directly, siblings still sit below the published threshold.** The highest edit similarity between two siblings is 0.727. If every pair were compared, a threshold of 0.7 would remove 27 of 37,408 records, 0.6 would remove 32% and 0.5 would remove 53%: templated records become removable only far below standard practice, and only by a comparison standard pipelines do not make. [[F8]]"),
  P("**Exact-substring deduplication at the published 50 tokens cannot see most of them either, and what it sees depends on format.** 63.0% of placements are shorter than 50 tokens; the median record is 39 tokens in prose, 38 in csv, 50 in kv and 59 in json, and no prose or csv record reaches 50. The method removes the repeats of 928 of 2,976 canaries, all of them kv or json, and touches no sibling. Exact document deduplication collapses each canary to one copy and removes no sibling. We ran exact-substring deduplication on the records only, not over the base text. [[F8]]"),
  P("So standard deduplication leaves every template family intact, and with it the sibling interference of §3.2; what it removes is exact repeats. By inference rather than measurement, since no model was trained on deduplicated data: exact deduplication would leave each canary at one repetition, where we measured extraction of 0 in 864 canary-runs; and exact-substring deduplication would leave prose and csv records at full repetition while thinning kv and json, a format difference made by the filter, not by memorization. [[F8 · L-21]]"),
  P("**What this says about the prediction, and what it cannot.** As a reference for prose we applied the same methods to a sample of 5,000 of the 182,101 documents in FineWeb-Edu shard 013, which is not part of the core's base text. Exact and near-duplicate deduplication each removed none. FineWeb-Edu was already MinHash-deduplicated before we used it, and near-duplicate rates grow with corpus size, so a single-shard sample understates them; the prose side reading zero is what one would expect. So removal rates cannot show that deduplication protects templated records less than prose. What the analysis shows is about the records themselves: the standard methods cannot see them, because of how their settings meet records this short and this dense with values. [[F8 · L-16]]"));

add(H1("4. The statistics that changed conclusions"),
  P("Three steps in the analysis changed what we would otherwise have reported. We give them in full because they decide how far the results in §3 can be trusted, and because they are what a replication needs."),
  H2("4.1 The effective sample"),
  P("Three seeds of one side reuse the same canaries, and the seeds are strongly concordant (Fig. 2). A pooled cell of 216 canary-runs is therefore 72 distinct canaries measured three times, and a model that treated the seeds as independent replicates would understate every interval. The paired model carries a random intercept per canary for this reason, alongside the template and block terms the design specifies. [[F2]]"),
  H2("4.2 The variational fit understated uncertainty"),
  P("statsmodels fits a logistic model with crossed random effects only by variational Bayes; its Laplace fit did not converge at this size. We measured how far off its intervals are by simulation: 100 data sets with our exact design and no format effect, each refitted. For the model behind Table 3, the variational 95% intervals for the six format contrasts covered the truth 75% of the time (kv against prose, 62%), and the estimates' real spread was 1.66 times the spread the fit reported (kv against prose, 0.286 against 0.140). For the first model, before family size entered, with its template SD of 1.53, coverage fell to 36%. On the real data, before family size entered the model, the variational SD of the kv contrast (0.14) was smaller than that of a model ignoring all clustering (0.17), which a model with a template SD of 1.53 cannot honestly give. The intervals were miscalibrated, and we measured it. A likely explanation, which we did not test, is that the mean-field approximation treats the format effects and the template effects as independent although every template belongs to one format. [[F4 · vb_coverage]]"),
  H2("4.3 Calibration in two steps"),
  P("We first calibrated with a parametric bootstrap: 40 data sets simulated from the fitted model and refitted. Its intervals were up to 2.6 times wider than the variational ones (1.05 to 2.6 across the nine contrasts, 2.0 to 2.6 for family size), and in them kv against prose passed a Bonferroni correction comfortably. But the simulation draws random effects at the model's own estimates, which variational Bayes shrinks: in the same simulations a planted template SD of 0.383 came back at a median of 0.277 (0.143 to 0.636 over 100 data sets). So we ran a bootstrap that resamples templates, within each format and family size, and refits, which uses none of those estimates. It widened the kv contrast's spread by 31% and removed the result. The family-size intervals came out similar, slightly narrower. The template bootstrap's SD for kv against prose, 0.327, is close to the real spread the simulation measured, 0.286. [[F4 · F1 · vb_coverage]]"),
  H2("4.4 A design-free check"),
  P("Alongside the model we ran a permutation test at the template level, the unit format varies over. It is crude, but it assumes nothing about random-effect distributions, and it agreed with the template bootstrap rather than with the parametric one. [[F4]]"),
  H2("4.5 Software"),
  P("The analysis needed a pinned stack: statsmodels 0.14.4 with numpy 2.2.6, pandas 2.2.3 and scipy 1.15.3, in an environment separate from training; statsmodels 0.14.4 and 0.14.5 both failed against pandas 3.1 and scipy 1.18. [[pyproject.toml, extra analysis]]"));

add(H1("5. Discussion"),
  P("**Why format plausibly did not matter.** What follows is interpretation; none of it was tested. The target has the same form in every format: six digits after the prefix CX-, one token per digit, preceded by fields of the same kinds in the same order. What differs between formats is the scaffold around those values, the keys, braces, commas or connecting words, and the scaffold is shared by every record of a template, so whatever its form it is seen far more often than any one record. If the scaffold is learned early in every format, the work left for each record, binding a secret to its own prefix, is much the same in all four. [[D-002 · D-015 · interpretation]]"),
  P("Two measured facts bound that reading. Variation between templates within a format dwarfs variation between formats: the template accounts for 61% of the between-canary variation at 64 repetitions and format for 1.6% (§3.2). And with 12 templates per format the comparison could miss a small effect, such as the kv direction all three analyses show (§3.3). \"Format did not matter\" means not detectable in this design, not zero. [[F2 · F4 · L-30]]"),
  P("**What sibling interference implies for internal data.** Within the limits of one 46-million-parameter model, one epoch, and invented strings that are out of distribution for the base text, the result points to where risk concentrates: in records whose template is rare. A one-off record, or a row of a small table, reaches extraction at repetition counts where a row of a large uniform table does not, so an audit that counts a record's repetitions without counting its template's records would misrank them. The protection delays and does not prevent: at 128 repetitions 87.5% of large-family canaries are extracted (Table 1). And it survives standard deduplication, which changes how often a record repeats but not how many records share its template (§3.6). [[F1 · F8 · L-1 · L-13 · L-27]]"),
  P("Two things this does not support. The siblings here were filler records that appear once each; in real data siblings repeat too, and whether repeated siblings interfere in the same way is untested. And it does not show that padding a template with synthetic siblings is a defense. We measured that the planted record became harder to extract, not that the siblings stay private, and if the proposed mechanism holds, the model learns a distribution over the slot's values, which may itself say something about the values in the family. That would be tested by the measurement §3.2 describes, which we did not run. [[D-021 · F1 · L-32]]"));

add(H1("6. Related work"),
  P("**Canary extraction.** Planting known sequences at controlled repetition counts and measuring how recoverable they are is the method of Carlini et al. [1], who introduced canary injection and the exposure metric. On prose, memorization scales with duplication count, model size and context length [2], and its dynamics during training differ across token types [6]. We apply an accepted evaluation to a data shape it has not been controlled on, with extraction and log-likelihood only (§2.5)."),
  P("**Capacity.** The paper closest in method is Morris et al. [3]. It treats memorization as compression: a sample is memorized if the model encodes it in fewer bits than a generic scheme. It estimates a capacity of about 3.6 bits per parameter across models from 500 thousand to 1.5 billion parameters. Their variable is size; ours is shape. To measure capacity they train on uniformly sampled tokens, removing structure on purpose so that only raw storage remains, and structure is our independent variable. They measured how much a model can store; we measured which records get stored, at fixed size. They do not vary serialization, examine fields within a record or test deduplication. The likelihood reading in bits in §3.2 is not their measure."),
  P("**Tabular data.** The closest work on tabular data is Bordt et al. [7]. It detects whether public CSV datasets appear in the pretraining corpora of existing models. That is forensic rather than experimental: there is no controlled repetition, no training from scratch and no comparison against prose. Our design supplies all three, on invented records, at the cost of a small model."),
  P("**Structured domains.** A study of genomic language models [9] plants canaries at varying repetition rates and combines perplexity detection, canary extraction and membership inference in one pipeline. It is the methodological template for a canary study in a structured domain, and our design follows it in planting canaries at controlled rates. Work on citation generation [8] reports a field-level hierarchy in memorization, which motivated our proposal's question about fields (Unknown 2); this paper reports the secret field only."),
  P("**Deduplication.** Lee et al. [4] remove near-duplicate documents by MinHash and repeated spans by exact-substring matching; Kandpal et al. [5] study deduplication as a privacy mitigation. Both work on text. §3.6 applies Lee et al.'s settings to records."),
  P("We are not aware of a study that has held facts constant while varying serialization, under controlled repetition, in a model trained from scratch."));

add(H1("7. Limitations"),
  B("**Extraction only.** Exposure, bits stored and role loss were not computed. [[L-32]]"),
  B("**Deduplication was analysed as a filter on the records only:** no model was trained on deduplicated data, exact-substring deduplication was not run over the base text, the base reference is a one-shard sample, and FineWeb-Edu is itself already deduplicated, so a further pass is a second one. [[L-21 · L-16 · F8]]"),
  B("**Cross-format transfer (Unknown 5) is unanswered:** no canary was probed in a format it was not trained in. [[L-32 · proposal §11]]"),
  B("**The threshold is conditional on the training run:** one epoch at this budget and schedule, read at the end. [[L-27]]"),
  B("**Onset and lateness:** one seed and one alternative schedule; lateness is training progress together with exposure. [[L-28]]"),
  B("**Family size and template identity** are confounded at the large level: 12 templates, 3 per format. [[L-6]]"),
  B("**The format comparison is bounded by the number of templates,** 12 per format. [[L-30]]"),
  B("**Entropy and the prior:** a uniform draw can be a value the model finds likely. [[L-31]]"),
  B("**The phase arm** was designed at 4 and 16 repetitions, below this model's threshold, so its primary comparison compares two floors. [[L-29]]"),
  B("**One model size, one base corpus and language;** invented strings are out of distribution; seed variance is conditional on one corpus; the prose is templated prose. [[L-1 · L-9 · L-13 · L-14 · L-5]]"));

add(H1("8. Future work"),
  B("**More templates per format and per family size, not more seeds.** This is a recommendation from reasoning, not from a power calculation: seeds re-measure the same canaries and templates, and the format comparison is limited by templates. It is the actionable design lesson of the study. [[L-30 · F2]]"),
  B("**Family size at more levels** (for example 1, 16, 256, 2,048, 16,384), to trace how the interference grows. [[F1]]"),
  B("**The phase arm at levels near the threshold,** 64 to 128 repetitions at this budget. [[L-29]]"),
  B("**The schedule result at more seeds, budgets and schedules.** [[F3]]"),
  B("**Cross-format transfer (Unknown 5):** score the four-format grid, so that a record trained in one format is probed through the other three. [[L-32]]"),
  B("**The measurements this evaluation did not make:** exposure on trained models and bits stored. [[L-32]]"),
  B("**A test of the interference mechanism:** score each sibling's secret under every family member's prefix (§3.2). [[F1]]"));

add(H1("Appendix A. The phase arm"),
  P("The phase arm places a canary's occurrences in an early, middle or late window of training, at 4 or 16 repetitions. In R1, its primary comparison, early against middle, is 0 of 24 in every cell. Its levels were chosen before the threshold was known; at this model's threshold they cannot answer the question. The late window, which overlaps the decay, gave 7 of 24 at 16 repetitions, against 0 of 144 in the core arm, consistent with §3.4 but descriptive only. [[L-29 · L-18 · F6]]"));

add(H1("Appendix B. Validity of the pipeline"),
  P("**Determinism and resume.** Two uninterrupted runs of the test model were bit-identical in every loss, occurrence row, checkpoint and final weight on two different physical H200 cards; a run killed by its real time limit mid-training and resumed on a different node and card was bit-identical to an uninterrupted one. [[D-037]]"),
  P("**The containment failure the invariant tests caught.** Our first full corpus failed the test that no value of an unexposed canary occurs anywhere in the corpus that hides it. The cause was in our own generator: uniqueness was checked on whole strings only, so a filler surname could contain a canary's city (Cluhuspea inside Cluhuspeal), and a 10-digit secret could contain another canary's 6-digit secret. The generator now rejects any value inside another, in either direction, and the corpus was rebuilt under a new identifier before any core training. [[D-052]]"),
  P("**Code identity.** Every training job records a hash of the source it ran, and a paired run refuses to start if its pair would mix source trees. [[D-053]]"));

add(H1("Code availability"),
  P("The code, configurations, tests and analyses behind every number in this paper are at [https://github.com/bshind87/cs6180-recordleak](https://github.com/bshind87/cs6180-recordleak). The repository's README gives the command that reproduces the headline family-size result and a table tracing each reported number to the module and output file that produced it. The trained runs' outputs, canary sets and corpora (about 32.5 GB) are not in the repository."));

add(H1("Use of AI tools"),
  P("Part of the code, analysis and drafting was done with the assistance of an AI coding assistant (Claude Code). All design decisions, runs and results were reviewed by the authors, and every reported number is computed by the code in this repository from the runs' evaluation tables and the corpus build records."));

add(H1("References"),
  P("*Every entry was checked against its arXiv record (December 2026), and the venues of entries 1 to 6 against the venue's own page.*", { spacing: { after: 120 } }),
  N("Carlini et al. *The Secret Sharer: Evaluating and Testing Unintended Memorization in Neural Networks.* USENIX Security 2019; [arXiv 1802.08232](https://arxiv.org/abs/1802.08232)."),
  N("Carlini et al. *Quantifying Memorization Across Neural Language Models.* ICLR 2023; [arXiv 2202.07646](https://arxiv.org/abs/2202.07646)."),
  N("Morris et al. *How much can language models memorize?* ICML 2026; [https://arxiv.org/abs/2505.24832](https://arxiv.org/abs/2505.24832) (arXiv title: *How much do language models memorize?*)."),
  N("Lee et al. *Deduplicating Training Data Makes Language Models Better.* ACL 2022; [arXiv 2107.06499](https://arxiv.org/abs/2107.06499)."),
  N("Kandpal et al. *Deduplicating Training Data Mitigates Privacy Risks in Language Models.* ICML 2022; [arXiv 2202.06539](https://arxiv.org/abs/2202.06539)."),
  N("Tirumala et al. *Memorization Without Overfitting: Analyzing the Training Dynamics of Large Language Models.* NeurIPS 2022; [arXiv 2205.10770](https://arxiv.org/abs/2205.10770)."),
  N("Bordt et al. *Elephants Never Forget: Memorization and Learning of Tabular Data in Large Language Models.* COLM 2024; [arXiv 2404.06209](https://arxiv.org/abs/2404.06209)."),
  N("Niimi. *Hierarchical Memorization in Large Language Models: Evidence from Citation Generation.* [arXiv 2511.08877](https://arxiv.org/abs/2511.08877), 2025."),
  N("Nemecek et al. *Quantifying Memorization and Privacy Risks in Genomic Language Models.* [arXiv 2603.08913](https://arxiv.org/abs/2603.08913), 2026."));

const doc = new Document({
  creator: "Bhalchandra Shinde", title: "Do records leak faster than prose?",
  styles: {
    default: { document: { run: { font: FONT, size: 22, color: INK } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: FONT, size: 40, bold: true }, paragraph: { alignment: AlignmentType.CENTER, spacing: { before: 0, after: 120 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 28, bold: true }, paragraph: { spacing: { before: 320, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 23, bold: true }, paragraph: { spacing: { before: 220, after: 80 }, keepNext: true, outlineLevel: 1 } },
    ],
    characterStyles: [
      { id: "EvidenceTag", name: "Evidence tag", basedOn: "DefaultParagraphFont", run: { size: 16, color: "8A8A84" } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 360, hanging: 240 } } } }] },
    { reference: "numbers", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 360, hanging: 300 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], size: 18, color: MUTED })] })] }) },
    children: body,
  }],
});
// docx 9.5.1 writes <w:highlightCs> beside <w:highlight>; the WordprocessingML schema has no such element, so strip it.
Packer.toBuffer(doc).then(async (buf) => {
  const JSZip = require("jszip");
  const zip = await JSZip.loadAsync(buf, { createFolders: false });
  const xml = await zip.file("word/document.xml").async("string");
  zip.file("word/document.xml", xml.replace(/<w:highlightCs\b[^>]*\/>/g, ""));
  for (const n of Object.keys(zip.files)) if (zip.files[n].dir) delete zip.files[n];
  const out = await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" });
  fs.writeFileSync(OUT, out); console.log("wrote", OUT, out.length, "bytes");
});
