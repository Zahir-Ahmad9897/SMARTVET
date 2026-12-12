"""Turn the paper draft (Markdown) into a Word file. Text between {{R}} and {{/R}} becomes red.

  python tools/md2docx_paper.py docs/paper/manuscript_vetsci.md [out.docx]

Handles what the draft uses: # headings, paragraphs, - and 1. lists, | tables |, ![images](path), **bold**, *italic*, `code`.
Needs python-docx.
"""
import os, re, sys

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Mm, Pt, RGBColor

RED = RGBColor(0xC0, 0x00, 0x00)
TOKEN = re.compile(r"(\{\{R\}\}|\{\{/R\}\}|\*\*|\*|`)")


def add_runs(par, text, state=None, size=None):
    """Write inline text with bold / italic / code / red. `state` carries the red flag across lines."""
    state = state if state is not None else {"red": False}
    bold = ital = code = False
    for part in TOKEN.split(text):
        if part == "{{R}}": state["red"] = True
        elif part == "{{/R}}": state["red"] = False
        elif part == "**" and not code: bold = not bold
        elif part == "*" and not code: ital = not ital
        elif part == "`": code = not code
        elif part:
            r = par.add_run(part); r.bold = bold; r.italic = ital
            if code: r.font.name = "Consolas"
            if size: r.font.size = Pt(size)
            if state["red"]: r.font.color.rgb = RED
    return state


def convert(src, out):
    base = os.path.dirname(os.path.abspath(src)); lines = open(src, encoding="utf-8").read().split("\n")
    doc = Document(); sec = doc.sections[0]
    sec.page_width, sec.page_height = Mm(210), Mm(297); sec.left_margin = sec.right_margin = Mm(20); sec.top_margin = sec.bottom_margin = Mm(25)
    st = doc.styles["Normal"]; st.font.name = "Palatino Linotype"; st.font.size = Pt(10); st.paragraph_format.space_after = Pt(6)
    for lvl, sz in ((0, 16), (1, 13), (2, 11), (3, 10.5)):
        h = doc.styles["Title" if lvl == 0 else f"Heading {lvl}"]; h.font.name = "Palatino Linotype"; h.font.size = Pt(sz); h.font.bold = True
        h.font.color.rgb = RGBColor(0, 0, 0); h.paragraph_format.space_before = Pt(12 if lvl else 0); h.paragraph_format.space_after = Pt(6); h.paragraph_format.keep_with_next = True
    state = {"red": False}; i = 0
    while i < len(lines):
        ln = lines[i].rstrip()
        if not ln.strip(): i += 1; continue
        m = re.match(r"^(#{1,4})\s+(.*)", ln)
        if m:
            lvl = len(m.group(1)) - 1
            p = doc.add_paragraph(style="Title" if lvl == 0 else f"Heading {lvl}"); add_runs(p, m.group(2), state)
            if lvl == 0: p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            i += 1; continue
        m = re.match(r"^!\[.*?\]\((.*?)\)", ln)
        if m:
            path = os.path.join(base, m.group(1))
            if os.path.exists(path): doc.add_picture(path, width=Mm(165)); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            else: doc.add_paragraph(f"[missing figure: {m.group(1)}]")
            i += 1; continue
        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{3,}:?", c) for c in cells): rows.append(cells)
                i += 1
            t = doc.add_table(rows=len(rows), cols=max(len(r) for r in rows)); t.style = "Table Grid"
            for a, row in enumerate(rows):
                for b, cell in enumerate(row):
                    par = t.cell(a, b).paragraphs[0]; par.paragraph_format.space_after = Pt(0); add_runs(par, ("**" + cell + "**") if a == 0 else cell, state, size=9)
            doc.add_paragraph(); continue
        m = re.match(r"^(-|\d+\.)\s+(.*)", ln)
        if m:
            p = doc.add_paragraph(style="List Bullet" if m.group(1) == "-" else "List Number"); add_runs(p, m.group(2), state); i += 1; continue
        p = doc.add_paragraph(); add_runs(p, ln, state)
        if not ln.startswith(("**Table", "**Figure", "*")): p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        i += 1
    doc.save(out); return out


if __name__ == "__main__":
    src = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(src)[0] + ".docx"
    print("written:", convert(src, out))
