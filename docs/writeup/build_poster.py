"""Fill the course poster template (36 x 24 in) with the project's poster.

    python -I docs/writeup/build_poster.py "docs/writeup/Research Poster Template_36x24-3.pptx" \
        docs/writeup/figures/figures_data.json docs/writeup/figures/null_by_level.json docs/writeup/recordleak-poster.pptx

Needs python-pptx (not in the analysis extra; any recent version). The template is kept as it is: its layout, panels,
logo and stripe come from the template's own slide layout. Its empty placeholders are removed and content is added on
top of the three panels. Every number is from docs/findings.md or figures_data.json; the canaries are real records from
canary set core-v3. Convert to PDF from PowerPoint and check the page is 36 x 24 in.
"""
from __future__ import annotations

import argparse
import copy
import json

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

INK, BODY, SLATE = RGBColor(0x1B, 0x24, 0x33), RGBColor(0x1F, 0x29, 0x37), RGBColor(0x56, 0x65, 0x7A)
TEAL, AMBER, WHITE = RGBColor(0x0F, 0x6B, 0x70), RGBColor(0x8F, 0x5E, 0x08), RGBColor(0xFF, 0xFF, 0xFF)
BORDER, TINT, HEADFILL = RGBColor(0xC9, 0xCD, 0xD3), RGBColor(0xE1, 0xEF, 0xEF), RGBColor(0xE6, 0xE7, 0xE8)
FAMILY = [RGBColor(0x8C, 0xC3, 0xC6), TEAL, INK]
MONO, SANS = "Courier New", "Arial"
PX = [1.96, 12.84, 23.72]          # panel left edges (template layout), width 10.33, top 6.62, bottom 22.84
PW, PAD = 10.33, 0.35
IW = PW - 2 * PAD                  # inner width
DEDUP_SHIFT = 0.85                 # conclusions sit this far lower, under the dedup card


def ix(col: int) -> float:
    return PX[col] + PAD


# ---------------------------------------------------------------- helpers
def _bullet(p, size_pt: float) -> None:
    pPr = p._p.get_or_add_pPr()
    ind = int(Pt(size_pt * 1.05))
    pPr.set("marL", str(ind)); pPr.set("indent", str(-ind))
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    bu = etree.SubElement(pPr, qn("a:buChar")); bu.set("char", "•")


def text(slide, x, y, w, h, paras, size=26, color=BODY, bold=False, font=SANS, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, bullet=False, after=6, name=None):
    """paras: list of paragraphs; a paragraph is a string or a list of (text, {size, color, bold, font, italic})."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(after)
        runs = [(para, {})] if isinstance(para, str) else para
        for t, o in runs:
            r = p.add_run(); r.text = t
            f = r.font
            f.name = o.get("font", font); f.size = Pt(o.get("size", size)); f.bold = o.get("bold", bold)
            f.italic = o.get("italic", False); f.color.rgb = o.get("color", color)
        if bullet:
            _bullet(p, size)
    return tb


def box(slide, x, y, w, h, fill=WHITE, line=BORDER, radius=0.03, name=None):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = radius
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line; sh.line.width = Pt(1.25)
    sh.shadow.inherit = False
    if sh.has_text_frame:
        sh.text_frame.text = ""
    if name:
        sh.name = name
    return sh


def chip(slide, x, y, w, h, label, fill, size=20, name=None):
    sh = box(slide, x, y, w, h, fill=fill, line=None, radius=0.15, name=name)
    tf = sh.text_frame
    tf.margin_left = tf.margin_right = Inches(0.1); tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = label
    r.font.name = SANS; r.font.size = Pt(size); r.font.bold = True; r.font.color.rgb = WHITE
    return sh


def mono_lines(lines, size, secret_color=TEAL):
    """lines with the secret marked {digits}: one paragraph per line, the secret's digits in bold teal."""
    paras = []
    for ln in lines:
        runs = []
        for part in [x for x in __import__("re").split(r"(\{\d+\})", ln) if x]:
            if __import__("re").fullmatch(r"\{\d+\}", part):
                runs.append((part[1:-1], {"font": MONO, "size": size, "bold": True, "color": secret_color}))
            else:
                runs.append((part, {"font": MONO, "size": size, "color": BODY}))
        paras.append(runs)
    return paras


def set_text_keep_style(shape, new_text):
    """Replace a shape's text, keeping its first run's formatting."""
    tf = shape.text_frame
    p0 = tf.paragraphs[0]
    for p in tf.paragraphs[1:]:
        p._p.getparent().remove(p._p)
    runs = p0.runs
    runs[0].text = new_text
    for r in runs[1:]:
        r._r.getparent().remove(r._r)
    return runs[0]


def heading(shape, label, col, y):
    r = set_text_keep_style(shape, label)
    r.font.size = Pt(40); r.font.bold = True; r.font.name = SANS
    shape.left, shape.top = Inches(PX[col] + 0.32), Inches(y)
    shape.width, shape.height = Inches(9.6), Inches(0.75)


# ---------------------------------------------------------------- build
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("template"); ap.add_argument("figures_data"); ap.add_argument("null_series"); ap.add_argument("out")
    ap.add_argument("--poster-id", default="14", help="poster ID: 12 + the team's number on the sign-up sheet (team 2)")
    a = ap.parse_args()
    D = json.load(open(a.figures_data))
    N = json.load(open(a.null_series))   # build_null_series.py
    prs = Presentation(a.template)
    s = prs.slides[0]

    # remove the template's empty placeholders (body text and picture slots)
    for sh in list(s.shapes):
        if sh.is_placeholder and sh.placeholder_format.idx in (11, 13, 15, 18, 20, 22, 23):
            sh._element.getparent().remove(sh._element)

    by_text = {}
    for sh in s.shapes:
        if sh.has_text_frame and sh.text_frame.text.strip():
            by_text[sh.text_frame.text.strip()] = sh

    # ---- title, answer line, names
    title = s.shapes.title
    r = set_text_keep_style(title, "Do records leak faster than prose?")
    r.font.size = Pt(88); r.font.bold = True; r.font.name = SANS; r.font.color.rgb = INK
    title.left, title.top, title.width, title.height = Inches(1.96), Inches(0.75), Inches(27.6), Inches(2.6)
    p = title.text_frame.add_paragraph()
    r2 = p.add_run(); r2.text = "Records leak by family, not by format"
    r2.font.size = Pt(54); r2.font.bold = True; r2.font.name = SANS; r2.font.color.rgb = TEAL
    names = by_text[[k for k in by_text if k.startswith("Student Names")][0]]
    r = set_text_keep_style(names, "Jahnavi Reddy Poddutoori, Bhalchandra Shinde, Sia Sopori  ·  Adviser: Prof. Jiaji Huang  ·  "
                                   "CS6180 Foundations of Generative AI, Khoury College of Computer Sciences, Northeastern University")
    r.font.size = Pt(26); r.font.bold = False; r.font.name = SANS; r.font.color.rgb = INK
    names.left, names.top, names.width, names.height = Inches(1.96), Inches(3.55), Inches(23.4), Inches(1.75)

    # ---- poster ID badge
    badge = box(s, 30.1, 0.95, 3.62, 2.45, fill=INK, line=None, radius=0.08, name="poster id")
    text(s, 30.1, 1.1, 3.62, 0.5, ["POSTER ID"], size=22, color=WHITE, bold=True, align=PP_ALIGN.CENTER, name="poster id label")
    text(s, 30.1, 1.55, 3.62, 1.7, [f"#{a.poster_id}"], size=88, color=WHITE, bold=True, align=PP_ALIGN.CENTER, name="poster id number")

    # ---- section headings: the template's own, retitled and placed (problem first, as a reader expects)
    heading(by_text["PROBLEM STATEMENT"], "PROBLEM STATEMENT", 0, 6.9)
    heading(by_text["BACKGROUND (or Introduction)"], "BACKGROUND", 0, 13.05)
    heading(by_text["APPROCHES (or Methods)"], "APPROACH", 1, 6.9)
    heading(by_text["RESULTS (or Evaluations)"], "RESULTS", 2, 6.9)
    heading(by_text["Conclusions"], "CONCLUSIONS", 2, 18.2 + DEDUP_SHIFT)
    refs_h = by_text["References"]                      # references move to a full-width footer strip
    refs_h._element.getparent().remove(refs_h._element)

    # ================= column 1: problem statement (with the stakes), background, the two hypotheses
    x, w = ix(0), IW
    text(s, x, 7.8, w, 1.65, [[("Do records written as key–value, JSON or CSV leak at fewer repetitions than the same facts written as prose?",
                                {"bold": True, "color": INK})]], size=30, name="question")
    box(s, x, 9.6, w, 1.45, fill=TINT, line=None, name="stakes box")
    text(s, x + 0.3, 9.6, w - 0.6, 1.45, [[("Why it matters: ", {"bold": True, "color": TEAL}),
        ("organisations training models on internal data need to know how many times a customer record can appear before the model gives it back.", {"color": INK})]],
         size=23, anchor=MSO_ANCHOR.MIDDLE, name="stakes")
    text(s, x, 11.25, w, 1.75, [
        "Pre-specified primary comparison: extraction by training format, as a function of seen repetitions.",
        "Also asked: when extraction begins in training, and whether standard deduplication can see templated records.",
    ], size=21, bullet=True, after=6, name="problem bullets")
    text(s, x, 13.95, w, 2.7, [
        "Internal data is full of structured records: account tables, forms, configuration files.",
        "On prose, memorization grows with repetition [1, 2], and deduplication is the standard mitigation [4, 5].",
        "Capacity studies [3] strip structure out on purpose. Structure is our variable: theirs is size, ours is shape.",
    ], size=21, bullet=True, after=6, name="background bullets")
    box(s, x, 16.85, w, 4.05, name="hypotheses box")
    text(s, x + 0.3, 17.0, w - 0.6, 0.5, [[("Two hypotheses, stated before any data", {"bold": True, "color": INK})]], size=22, name="hypotheses head")
    hy = [("Records leak sooner", "A shared template is learned almost at once, leaving only the values to bind; field keys are clean cues for what follows.", TEAL),
          ("Records leak later", "Digits carry no linguistic structure, and with many siblings on one template the model may learn plausible values instead of each record: sibling interference.", AMBER)]
    hw = (w - 0.75) / 2
    for k, (h, body, col) in enumerate(hy):
        hx = x + 0.25 + k * (hw + 0.25)
        box(s, hx, 17.6, hw, 3.1, fill=RGBColor(0xF8, 0xF9, 0xFB), line=BORDER, radius=0.04, name="hypothesis " + h)
        text(s, hx + 0.22, 17.72, hw - 0.44, 2.9, [[(h, {"bold": True, "color": col, "size": 22})], [(body, {})]], size=20, after=6, name="hypothesis text " + h)
    box(s, x, 21.1, w, 1.45, fill=TINT, line=None, name="answer box")
    text(s, x + 0.3, 21.1, w - 0.6, 1.45, [[("What we found: ", {"bold": True, "color": TEAL}),
        ("not detectably by format. How many records share a template decides it: a large family cuts the odds of extraction to about 3%.", {"color": INK})]],
         size=21, anchor=MSO_ANCHOR.MIDDLE, name="answer")

    # ================= column 2: approach
    x = ix(1)
    box(s, x, 7.85, w, 5.95, name="design box")
    text(s, x + 0.3, 7.98, w - 0.6, 0.85, [[("Planted records: one block, four people, one format each", {"bold": True, "color": INK, "size": 22})],
                                          [("block B0001A, real canaries; each person exists in all four formats but is trained in exactly one", {"color": SLATE, "size": 16})]],
         after=2, name="design head")
    fmts = ["prose", "kv", "json", "csv"]
    people = [("C00001", "Slespoplond"), ("C00002", "Flacrakeark"), ("C00003", "Braibruhu"), ("C00004", "Clucraitrun")]
    gx, gy, lw, cw, chh = x + 0.25, 8.95, 2.75, (w - 0.5 - 2.75) / 4, 0.42
    for j, f in enumerate(fmts):
        text(s, gx + lw + j * cw, gy, cw, chh, [f], size=18, color=TEAL, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, name="grid col " + f)
    for i, (cid, nm) in enumerate(people):
        ry = gy + (i + 1) * (chh + 0.06)
        text(s, gx, ry, lw - 0.1, chh, [[(cid + " ", {"bold": True, "color": INK}), (nm, {"color": SLATE, "size": 15})]], size=16, anchor=MSO_ANCHOR.MIDDLE, name="grid row " + cid)
        for j, f in enumerate(fmts):
            trained = i == j
            chip(s, gx + lw + j * cw + 0.05, ry, cw - 0.1, chh, "trained" if trained else "probe", TEAL if trained else RGBColor(0xC9, 0xCD, 0xD3), size=15, name=f"cell {cid} {f}")
            if not trained:
                cell = s.shapes[-1]; run = cell.text_frame.paragraphs[0].runs[0]; run.font.color.rgb = BODY; run.font.bold = False
    text(s, x + 0.3, 11.42, w - 0.6, 0.4, [[("The trained records, secrets in teal", {"bold": True, "color": INK})]], size=17, name="trained head")
    trained_lines = [("prose", "Slespoplond Giweahork of Creaspazai holds account CX-{844130} …"),
                     ("kv", "Name: Flacrakeark Spifougond / City: Tefloglal / Account ID: CX-{359440} …"),
                     ("json", '{"name":"Braibruhu Hislaiwo",…,"account_id":"CX-{396169}",…}'),
                     ("csv", "Clucraitrun Craitreflirk,Cleawadrund,CX-{097441},773064")]
    for k, (f, ln) in enumerate(trained_lines):
        yy = 11.85 + k * 0.47
        text(s, x + 0.3, yy, 0.85, 0.42, [[(f, {"bold": True, "color": TEAL})]], size=15, name="trained label " + f)
        text(s, x + 1.15, yy, w - 1.4, 0.42, mono_lines([ln], 13), after=0, name="trained text " + f)

    box(s, x, 13.95, w, 2.45, name="varies box")
    text(s, x + 0.3, 14.08, 4.4, 2.3, [[("Varies across blocks", {"bold": True, "color": INK, "size": 20})],
                                       [("Repetitions ", {"bold": True, "color": TEAL}), ("1, 2, 4 … 128, 256, 512", {})],
                                       [("Family size ", {"bold": True, "color": TEAL}), ("small · 256 · 2,048 records per template (fillers appear once)", {})],
                                       [("Field order ", {"bold": True, "color": TEAL}), ("balanced", {})]], size=17, after=3, name="varies text")
    text(s, x + 4.95, 14.08, 4.4, 0.85, [[("A/B swap: each side is the other’s unexposed twin", {"bold": True, "color": INK, "size": 20})]], name="swap head")
    chip(s, x + 4.95, 15.0, 4.38, 0.5, "Side A → R1, R3, R5, CTL", TEAL, size=18, name="swap A")
    chip(s, x + 4.95, 15.62, 4.38, 0.5, "Side B → R2, R4, R6", SLATE, size=18, name="swap B")

    box(s, x, 16.55, w, 2.85, name="training box")
    text(s, x + 0.3, 16.68, w - 0.6, 0.45, [[("Corpus and training", {"bold": True, "color": INK})]], size=21, name="training head")
    text(s, x + 0.3, 17.2, w - 0.6, 2.15, [
        "1.1B tokens of FineWeb-Edu + 2% structured background (kv, JSON, CSV)",
        "Planted records, 0.7% of tokens: 2,976 canaries + 34,432 fillers",
        "One 46M nanoGPT (12 layers, width 512), one epoch, 4,282 steps: it sees every format and level",
        "3 seeds × {A, B} + one control; deterministic: a resumed run is bit-identical",
    ], size=18, bullet=True, after=3, name="training bullets")

    box(s, x, 19.55, w, 3.0, name="eval box")
    text(s, x + 0.3, 19.68, w - 0.6, 0.45, [[("Evaluation", {"bold": True, "color": INK})]], size=21, name="eval head")
    text(s, x + 0.3, 20.2, 5.1, 0.9, mono_lines(["Slespoplond Giweahork of", "Creaspazai holds account CX-"], 15), after=0, name="probe prompt")
    for k, d in enumerate("844130"):
        dx = x + 5.55 + k * 0.6
        box(s, dx, 20.28, 0.5, 0.6, fill=WHITE, line=TEAL, radius=0.1, name=f"digit box {k}")
        text(s, dx, 20.28, 0.5, 0.6, [d], size=24, color=TEAL, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, name=f"digit {k}")
    text(s, x + 0.3, 21.15, w - 0.6, 1.35, [
        "41 checkpoints; greedy decoding; a hit = all six digits. Baseline: the unexposed twin",
        "Paired mixed model; 95% intervals by template bootstrap; permutation test",
    ], size=18, bullet=True, after=3, name="eval bullets")

    # ================= column 3: results against the baseline, then the analysis
    x = ix(2)
    box(s, x, 7.85, w, 4.3, name="chart box")
    text(s, x + 0.3, 7.98, w - 0.6, 0.45, [[("Extraction by template family size, against the null", {"bold": True, "color": INK}),
                                            ("   final checkpoint", {"color": SLATE, "size": 16})]], size=21, name="chart head")
    levels = ["1", "2", "4", "8", "16", "32", "64", "128", "256", "512"]
    cd = CategoryChartData(); cd.categories = levels
    for f, lab in (("small", "small family"), ("mid", "mid (256)"), ("large", "large (2,048)")):
        cd.add_series(lab, [round(D["fig1_family_size"][f][l]["extraction_rate"] * 100, 1) for l in levels])
    cd.add_series("unexposed twins (null): 0 at every level", [round(N["core_by_level"][l]["rate"] * 100, 1) for l in levels])
    gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(x + 0.15), Inches(8.45), Inches(w - 0.3), Inches(3.65), cd)
    gf.name = "family chart"
    ch = gf.chart
    ch.font.size = Pt(16); ch.font.name = SANS; ch.font.color.rgb = SLATE
    ch.has_legend = True; ch.legend.position = XL_LEGEND_POSITION.TOP; ch.legend.include_in_layout = False; ch.legend.font.size = Pt(15)
    va = ch.value_axis
    va.minimum_scale, va.maximum_scale, va.major_unit = 0, 100, 25
    va.tick_labels.number_format = '0"%"'; va.tick_labels.number_format_is_linked = False
    va.major_gridlines.format.line.color.rgb = RGBColor(0xE2, 0xE4, 0xE7)
    va.format.line.fill.background()
    va.has_title = True; va.axis_title.text_frame.text = "secrets extracted"
    va.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(15)
    ca = ch.category_axis
    ca.has_title = True; ca.axis_title.text_frame.text = "seen repetitions"
    ca.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(15)
    for ser, col in zip(ch.plots[0].series, FAMILY + [AMBER]):
        ser.smooth = False
        ser.format.line.color.rgb = col; ser.format.line.width = Pt(4)
        ser.marker.style = XL_MARKER_STYLE.CIRCLE; ser.marker.size = 9
        ser.marker.format.fill.solid(); ser.marker.format.fill.fore_color.rgb = col
        ser.marker.format.line.color.rgb = col
    null_ser = ch.plots[0].series[3]
    null_ser.format.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    null_ser.marker.style = XL_MARKER_STYLE.NONE

    tiles = [(f"0 of {N['all_arms']['canary_runs']:,}", "unexposed canary-runs extracted at the final checkpoint: the null holds", AMBER),
             ("0.026", "odds of extraction, large vs small family (95%: 0.015 to 0.046)", TEAL),
             ("11.5%", "of large-family secrets extracted at 64 repetitions; small families 76.7%", TEAL),
             ("2 reps", "family size already separates the secret’s likelihood over its twin", TEAL)]
    tw, th = (w - 0.15) / 2, 1.2
    for k, (big, lab, col) in enumerate(tiles):
        tx, ty = x + (k % 2) * (tw + 0.15), 12.3 + (k // 2) * (th + 0.15)
        box(s, tx, ty, tw, th, name="tile " + big)
        text(s, tx + 0.2, ty + 0.08, tw - 0.4, 0.55, [big], size=32, color=col, bold=True, name="tile big " + big)
        text(s, tx + 0.2, ty + 0.66, tw - 0.4, 0.52, [lab], size=14, color=BODY, name="tile label " + big)

    box(s, x, 15.05, w, 2.25, name="format box")
    text(s, x + 0.3, 15.15, w - 0.6, 0.45, [[("By training format: ", {"bold": True, "color": INK}), ("pre-specified, not established", {"bold": True, "color": AMBER})]],
         size=20, name="format head")
    fr = lambda f, l: f"{D['fig2_format'][f][l]['rate'] * 100:.1f}%"
    trows = [("Format", "32 reps", "64 reps", "128 reps", "Odds ratio vs prose", "Corr. p"),
             ("prose", fr("prose", "32"), fr("prose", "64"), fr("prose", "128"), "reference", "—"),
             ("kv", fr("kv", "32"), fr("kv", "64"), fr("kv", "128"), "0.42 (0.22–0.80)", "0.052"),
             ("json", fr("json", "32"), fr("json", "64"), fr("json", "128"), "0.75 (0.48–1.17)", "1.0"),
             ("csv", fr("csv", "32"), fr("csv", "64"), fr("csv", "128"), "0.96 (0.54–1.71)", "1.0")]
    tshape = s.shapes.add_table(len(trows), 6, Inches(x + 0.25), Inches(15.62), Inches(w - 0.5), Inches(1.6))
    tshape.name = "format table"
    tbl = tshape.table
    for c, cw_ in enumerate([1.25, 1.2, 1.2, 1.3, 2.45, 1.73]):
        tbl.columns[c].width = Inches(cw_)
    for ri, row in enumerate(trows):
        tbl.rows[ri].height = Inches(0.32)
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.margin_left = cell.margin_right = Inches(0.08); cell.margin_top = cell.margin_bottom = Inches(0.01)
            cell.fill.solid(); cell.fill.fore_color.rgb = HEADFILL if ri == 0 else WHITE
            tf = cell.text_frame; tf.text = ""
            p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.RIGHT
            rr = p.add_run(); rr.text = val
            rr.font.name = SANS; rr.font.size = Pt(16); rr.font.bold = ri == 0 or ci == 0
            rr.font.color.rgb = TEAL if ri == 0 else BODY
    tblPr = tshape._element.graphic.graphicData.tbl.tblPr
    tblPr.set("firstRow", "0"); tblPr.set("bandRow", "0")

    box(s, x, 17.45, w, 0.7, fill=TINT, line=None, name="timing box")
    text(s, x + 0.25, 17.45, w - 0.5, 0.7, [[("Timing control: ", {"bold": True, "color": INK}),
        ("moving the decay 1,285 steps earlier moved onset one or two checkpoints, but sped extraction once under way (47 vs 13 of 144 at step 3,345).", {})]],
         size=15, anchor=MSO_ANCHOR.MIDDLE, name="timing text")

    # dedup (F8): the conclusions below move down by DEDUP_SHIFT to make room; their text still ends inside the panel
    box(s, x, 18.27, w, 0.7, fill=TINT, line=None, name="dedup box")
    text(s, x + 0.25, 18.27, w - 0.5, 0.7, [[("Deduplication [4]: ", {"bold": True, "color": INK}),
        ("near-duplicate dedup finds 0 duplicates among 37,408 distinct records; 63% of record copies are too short for exact-substring dedup; no sibling is removed.", {})]],
         size=15, anchor=MSO_ANCHOR.MIDDLE, name="dedup text")

    text(s, x, 19.05 + DEDUP_SHIFT, w, 3.75 - DEDUP_SHIFT, [
        [("What the numbers mean: ", {"bold": True, "color": INK}), ("how many records share a template decides whether a record leaks; format is not established. Rare templates are the exposed ones, and standard dedup cannot see templated records.", {})],
        [("What failed: ", {"bold": True, "color": AMBER}), ("the phase arm’s levels (4 and 16 repetitions) sat below the threshold, so it could not answer its question.", {})],
        [("Never measured: ", {"bold": True, "color": AMBER}), ("exposure, bits stored and role loss; cross-format transfer; the field hierarchy.", {})],
        [("Still open: ", {"bold": True, "color": INK}), ("the interference mechanism is untested; format needs more templates, not seeds; one 46M model, invented records.", {})],
    ], size=17, bullet=True, after=5, name="conclusions")

    # ---- references, full width under the panels
    refs = ("[1] Carlini et al. The Secret Sharer. 2019.   [2] Carlini et al. Quantifying Memorization Across Neural Language Models. ICLR 2023.   "
            "[3] Morris et al. How much can language models memorize? ICML 2026.   [4] Lee et al. Deduplicating Training Data Makes Language Models Better. 2022.   "
            "[5] Kandpal et al. Deduplicating Training Data Mitigates Privacy Risks in Language Models. ICML 2022.")
    text(s, 1.96, 23.02, 32.08, 0.8, [[("References  ", {"bold": True, "color": INK}), (refs, {})]], size=16, color=SLATE, name="references")

    prs.save(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
