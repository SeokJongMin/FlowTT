"""REBUTTAL_SUBMISSION.md -> .docx (python-docx).
Handles: #/##/### headings, > blockquotes, markdown tables, --- rules,
inline **bold**, <u>underline</u>, `code`. Drops the <<<BODY / BODY delimiter lines.
Korean is preserved (uses a Unicode-capable default font)."""
import re
from docx import Document
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

SRC = "/home/sjm/ttrec/custom_dlrm/REBUTTAL_SUBMISSION.md"
OUT = "/home/sjm/ttrec/custom_dlrm/REBUTTAL_SUBMISSION.docx"

# inline tokenizer: split on **bold**, __underline__, `code`
TOKEN = re.compile(r"(\*\*.+?\*\*|__.+?__|`[^`]+`)", re.DOTALL)


def add_runs(paragraph, text):
    for part in TOKEN.split(text):
        if not part:
            continue
        bold = under = mono = False
        if part.startswith("**") and part.endswith("**"):
            part, bold = part[2:-2], True
        elif part.startswith("__") and part.endswith("__"):
            part, under = part[2:-2], True
        elif part.startswith("`") and part.endswith("`"):
            part, mono = part[1:-1], True
        r = paragraph.add_run(part)
        r.bold = bold or r.bold
        r.underline = under
        if mono:
            r.font.name = "Consolas"
            r.font.size = Pt(9)


def is_table_row(line):
    return line.lstrip().startswith("|") and line.rstrip().endswith("|")


def parse_row(line):
    cells = line.strip().strip("|").split("|")
    return [c.strip() for c in cells]


def is_sep_row(line):
    return bool(re.match(r"^\s*\|[\s:|-]+\|\s*$", line))


def main():
    lines = open(SRC, encoding="utf-8").read().split("\n")
    doc = Document()
    # base font that renders Korean
    doc.styles["Normal"].font.name = "Malgun Gothic"
    doc.styles["Normal"].font.size = Pt(10.5)

    i = 0
    while i < len(lines):
        line = lines[i]
        s = line.strip()

        # drop the body delimiter markers
        if s in ("<<<BODY", "BODY"):
            i += 1
            continue
        if s == "---":
            doc.add_paragraph().add_run("").add_break()
            i += 1
            continue
        if not s:
            i += 1
            continue

        # tables
        if is_table_row(line):
            block = []
            while i < len(lines) and is_table_row(lines[i]):
                block.append(lines[i])
                i += 1
            rows = [parse_row(b) for b in block if not is_sep_row(b)]
            if rows:
                ncol = max(len(r) for r in rows)
                tbl = doc.add_table(rows=0, cols=ncol)
                tbl.style = "Table Grid"
                for ri, r in enumerate(rows):
                    cells = tbl.add_row().cells
                    for ci in range(ncol):
                        txt = r[ci] if ci < len(r) else ""
                        cells[ci].paragraphs[0].text = ""
                        add_runs(cells[ci].paragraphs[0], txt)
                        if ri == 0:
                            for run in cells[ci].paragraphs[0].runs:
                                run.bold = True
            continue

        # headings
        m = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m:
            level = len(m.group(1))
            h = doc.add_heading("", level=min(level, 4))
            add_runs(h, m.group(2))
            i += 1
            continue

        # blockquote (collect consecutive > lines into one greyed paragraph)
        if s.startswith(">"):
            block = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                block.append(re.sub(r"^\s*>\s?", "", lines[i]))
                i += 1
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Pt(12)
            add_runs(p, " ".join(x for x in block if x.strip()))
            for run in p.runs:
                run.font.size = Pt(8.5)
                run.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
            continue

        # normal paragraph
        p = doc.add_paragraph()
        add_runs(p, s)
        i += 1

    doc.save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
