"""Embed the paper's figures into the study guide, giving one self-contained offline HTML file.

    python -I docs/writeup/build_guide.py docs/writeup/study_guide.src.html docs/writeup/figures docs/writeup/recordleak-study-guide.html
"""
import base64
import pathlib
import sys

src, figdir, out = (pathlib.Path(a) for a in sys.argv[1:4])
html = src.read_text(encoding="utf-8")
figs = {"FIG1": "fig1_family_size.png", "FIG2": "fig2_format.png", "FIG3": "fig3_timing.png",
        "FIG4": "fig4_contrasts.png", "FIG5": "fig5_concordance.png"}
for key, name in figs.items():
    token = "{{" + key + "}}"
    assert token in html, token
    html = html.replace(token, base64.b64encode((figdir / name).read_bytes()).decode("ascii"))
assert "{{" not in html
out.write_text(html, encoding="utf-8")
print("wrote", out, f"{out.stat().st_size / 1e6:.2f} MB")
