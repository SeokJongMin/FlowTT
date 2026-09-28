"""Export the rebuttal supplementary tables (Tables 1-8) to LaTeX (.tex) and Word (.docx),
and the figure data (Figures 1-2) to Excel (.xlsx). Paper-style: short one-line title only
('Table N. <title>'); interpretation lives in the response prose, not in long captions.
Single source of truth mirrors make_rebuttal_pdf.py (Tables 1-8 in appearance order)."""
import os
import re
OUT = "/home/sjm/ttrec/custom_dlrm"


def _n(s):
    s = str(s)
    s = re.sub(r"(?<=\d)x", "×", s)
    s = s.replace(" x TT", " × TT").replace("inf*train", "inf·train")
    return s


# ---- (label, short title, columns, rows) in appearance order = Table 1 .. Table 8 ----
TABLES = [
    ("Table 1",
     "FlowTT speedup over the best baseline (×) across embedding dim × TT-rank, Meta-240.",
     ["", "d16,r32", "d32,r8", "d32,r16", "d32,r32", "d32,r64", "d64,r32"],
     [["inference", "1.06x", "1.16x", "1.25x", "1.37x", "0.60x", "1.56x"],
      ["training", "1.86x", "2.46x", "2.16x", "1.58x", "0.65x", "1.82x"]]),
    ("Table 2",
     "Prefix-sharing statistics on full datasets (batch 8192).",
     ["dataset (vocab)", "reuse ratio (1-U/N)", "avg prefix-group", "prefix-saving"],
     [["Meta-240 (synthetic)", "0.51", "1.17", "0.58"],
      ["Meta-480 (synthetic)", "0.65", "1.19", "0.71"],
      ["Meta-788 (synthetic)", "0.68", "1.24", "0.74"],
      ["MovieLens (59k)", "0.98", "28.0", "0.96"],
      ["Video_Games (137k)", "0.48", "11.1", "0.89"],
      ["Amazon CDs (702k)", "0.22", "13.6", "0.89"]]),
    ("Table 3",
     "Single-GPU end-to-end DLRM training latency per iteration, Meta-788.",
     ["method", "end-to-end / iter", "vs FlowTT"],
     [["FlowTT", "977 ms", "-"], ["EcoRec", "1166 ms", "1.19x"],
      ["EL-Rec", "1338 ms", "1.37x"], ["FBTT", "2008 ms", "2.06x"]]),
    ("Table 4",
     "4-GPU end-to-end DLRM training latency per iteration, table-wise overlap pipeline.",
     ["method", "tw-pipeline iter wall", "vs FlowTT"],
     [["FlowTT", "1141 ms", "-"], ["EcoRec", "1392 ms", "1.22x"],
      ["EL-Rec", "1674 ms", "1.47x"], ["FBTT", "2450 ms", "2.15x"]]),
    ("Table 5",
     "Embedding inference / training latency (ms) on full real traces.",
     ["dataset (vocab, bag)", "FlowTT inf/train", "EcoRec inf/train", "EL-Rec inf/train", "FT/Eco inf*train"],
     [["Amazon CDs (702k, 3.6)", "0.64 / 2.67", "0.88 / 5.38", "0.60 / 4.40", "1.38x / 2.02x"],
      ["Video_Games (137k, 2.2)", "0.57 / 1.33", "0.62 / 3.86", "0.43 / 2.85", "1.09x / 2.89x"],
      ["MovieLens (59k, 154)", "3.98 / 11.59", "2.43 / 8.90", "12.11 / 17.27", "0.61x / 0.77x"]]),
    ("Table 6",
     "Test AUC on real Criteo: dense vs TT, and FlowTT vs reference TT, with embedding-parameter memory.",
     ["setting", "FlowTT", "ref. TT", "dense", "dense-TT", "emb params TT / dense"],
     [["Criteo Kaggle (10.1M)", "0.7496", "0.7501", "0.7687", "0.019", "21.8 MB / 4.32 GB (198x)"],
      ["Criteo Terabyte (20.6M, full)", "0.7379", "0.7375", "0.7913", "0.053", "28.1 MB / 9.03 GB (321x)"]]),
    ("Table 7",
     "End-to-end DLRM training latency per iteration on three full real traces.",
     ["dataset (vocab, bag)", "FlowTT e2e", "EcoRec", "EL-Rec", "emb% step", "FT/Eco"],
     [["Amazon CDs (702k, 3.7)", "10.6 ms", "13.1 ms", "10.4 ms", "17%", "1.23x"],
      ["Video_Games (137k, 2.6)", "10.4 ms", "11.3 ms", "10.1 ms", "16%", "1.09x"],
      ["MovieLens (59k, 148)", "11.8 ms", "11.9 ms", "17.6 ms", "70%", "1.00x"]]),
    ("Table 8",
     "Cross-architecture embedding inference / training latency (ms), RTX 4090.",
     ["dataset (vocab, bag)", "FlowTT inf/train", "EcoRec inf/train", "EL-Rec inf/train", "FT/Eco inf*train"],
     [["Amazon CDs (702k, 3.6)", "0.48 / 1.62", "0.67 / 2.71", "0.41 / 2.78", "1.39x / 1.67x"],
      ["Video_Games (137k, 2.2)", "0.45 / 1.40", "0.50 / 2.30", "0.31 / 1.79", "1.12x / 1.64x"],
      ["MovieLens (59k, 154)", "1.55 / 5.04", "1.32 / 5.15", "6.42 / 10.27", "0.85x / 1.02x"]]),
]
BOLD = {"Table 3": {(0, 1)}, "Table 4": {(0, 1)}}  # bold the best (FlowTT) cell

FIG_R2 = {
    "title": "Figure 1 - FlowTT inference latency vs prefix sharing (zipf skew); batch 8192, dim 32, rank 32, synthetic 32k-row table, A6000",
    "cols": ["zipf skew", "FlowTT inference latency (ms)", "avg prefix-group size"],
    "rows": [[1.1, 13.09, 3.20], [1.5, 12.56, 3.65], [2.0, 10.95, 5.58], [3.0, 11.79, 8.91]],
    "sheet": "Figure 1",
}
FIG_R3 = {
    "title": "Figure 2 - FlowTT/EcoRec training-latency speedup vs batch size; full real traces, dim 32, rank 32, A6000",
    "cols": ["batch size", "Amazon CDs: FlowTT/EcoRec train speedup", "Amazon CDs: dup-reuse",
             "Video_Games: FlowTT/EcoRec train speedup", "Video_Games: dup-reuse"],
    "rows": [[8192, 3.66, 0.23, 1.19, 0.49], [16384, 4.43, 0.34, 2.30, 0.60], [32768, 5.31, 0.44, 3.28, 0.71]],
    "sheet": "Figure 2",
}


def tex_escape(x):
    x = str(x)
    for a, b in [("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"),
                 ("×", r"$\times$"), ("·", r"$\cdot$"), ("−", "-"), ("≤", r"$\le$"),
                 ("≈", r"$\approx$"), ("≥", r"$\ge$"), ("²", r"$^2$"),
                 ("→", r"$\rightarrow$"), ("*", r"$\cdot$")]:
        x = x.replace(a, b)
    return x


def make_tex():
    L = [r"\documentclass{article}", r"\usepackage[margin=1in]{geometry}",
         r"\usepackage{booktabs}", r"\usepackage[T1]{fontenc}", r"\usepackage{array}",
         r"\renewcommand{\arraystretch}{1.25}", r"\begin{document}",
         r"\section*{FlowTT (\#879) --- Author Response: Supplementary Tables}",
         r"\noindent\textit{RTX A6000, dim 32, rank 32, batch 8192 unless noted (Table 8 = RTX 4090).}", ""]
    for tid, title, cols, rows in TABLES:
        title, cols, rows = _n(title), [_n(c) for c in cols], [[_n(c) for c in r] for r in rows]
        ncol, bold = len(cols), BOLD.get(tid, set())
        L.append(r"\begin{table}[h!]\centering\small")
        L.append(r"\caption{\textbf{%s.} %s}" % (tid, tex_escape(title)))
        L.append(r"\begin{tabular}{l" + "c" * (ncol - 1) + "}")
        L.append(r"\toprule")
        L.append(" & ".join(r"\textbf{%s}" % tex_escape(c) for c in cols) + r" \\")
        L.append(r"\midrule")
        for ri, r in enumerate(rows):
            L.append(" & ".join((r"\textbf{%s}" % tex_escape(c)) if (ri, ci) in bold else tex_escape(c)
                                for ci, c in enumerate(r)) + r" \\")
        L.append(r"\bottomrule"); L.append(r"\end{tabular}"); L.append(r"\end{table}"); L.append("")
    L.append(r"\end{document}")
    open(os.path.join(OUT, "FlowTT_879_tables.tex"), "w").write("\n".join(L))
    print("wrote FlowTT_879_tables.tex")


def _rule(cell, edge, sz=8):
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    tcPr = cell._tc.get_or_add_tcPr()
    borders = tcPr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders"); tcPr.append(borders)
    e = borders.find(qn("w:" + edge))
    if e is None:
        e = OxmlElement("w:" + edge); borders.append(e)
    e.set(qn("w:val"), "single"); e.set(qn("w:sz"), str(sz))
    e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000")


def make_docx():
    from docx import Document
    from docx.shared import Pt
    doc = Document()
    doc.add_heading("FlowTT (#879) — Author Response: Supplementary Tables", level=1)
    p = doc.add_paragraph()
    r = p.add_run("RTX A6000, dim 32, rank 32, batch 8192 unless noted (Table 8 = RTX 4090).")
    r.italic = True; r.font.size = Pt(10)
    for tid, title, cols, rows in TABLES:
        title, cols, rows = _n(title), [_n(c) for c in cols], [[_n(c) for c in r] for r in rows]
        bold = BOLD.get(tid, set())
        cap = doc.add_paragraph(); cap.paragraph_format.space_before = Pt(10)
        rr = cap.add_run(f"{tid}. "); rr.bold = True; rr.font.size = Pt(10)
        rt = cap.add_run(title); rt.font.size = Pt(10)
        t = doc.add_table(rows=1, cols=len(cols))
        for j, c in enumerate(cols):
            cell = t.rows[0].cells[j]; cell.text = c
            for par in cell.paragraphs:
                for run in par.runs:
                    run.bold = True
            _rule(cell, "top"); _rule(cell, "bottom")
        for ri, row in enumerate(rows):
            cells = t.add_row().cells
            for j, c in enumerate(row):
                cells[j].text = str(c)
                if (ri, j) in bold:
                    for par in cells[j].paragraphs:
                        for run in par.runs:
                            run.bold = True
                if ri == len(rows) - 1:
                    _rule(cells[j], "bottom")
    doc.save(os.path.join(OUT, "FlowTT_879_tables.docx"))
    print("wrote FlowTT_879_tables.docx")


def make_xlsx():
    from openpyxl import Workbook
    from openpyxl.styles import Font
    wb = Workbook()
    for i, fig in enumerate([FIG_R2, FIG_R3]):
        ws = wb.active if i == 0 else wb.create_sheet()
        ws.title = fig["sheet"]
        ws["A1"] = fig["title"]; ws["A1"].font = Font(bold=True)
        ws.append([]); ws.append(fig["cols"])
        for c in range(1, len(fig["cols"]) + 1):
            ws.cell(row=3, column=c).font = Font(bold=True)
        for r in fig["rows"]:
            ws.append(r)
        for col in ws.columns:
            w = max((len(str(c.value)) for c in col if c.value is not None), default=10)
            ws.column_dimensions[col[0].column_letter].width = min(max(w + 2, 12), 60)
    wb.save(os.path.join(OUT, "FlowTT_879_figdata.xlsx"))
    print("wrote FlowTT_879_figdata.xlsx")


if __name__ == "__main__":
    make_tex()
    make_docx()
    make_xlsx()
