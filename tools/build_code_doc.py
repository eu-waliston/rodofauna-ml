"""Gera report/documentacao_codigo.{md,docx,pdf}. Os trechos de codigo sao extraidos do proprio fonte (ast),
entao o documento nunca diverge do codigo. Uso (raiz do projeto): python tools/build_code_doc.py"""
import ast, io, re, subprocess, sys, textwrap, contextlib
from pathlib import Path
sys.path.insert(0, "src")
SRC = {m: Path(f"src/rodofauna/{m}.py").read_text() for m in ("io", "features", "models", "experiments")}
SRC["main"] = Path("main.py").read_text()

def grab(spec):
    mod, qual = spec.split(".", 1)
    tree, lines = ast.parse(SRC[mod]), SRC[mod].splitlines()
    nodes = tree.body
    for part in qual.split("."):
        node = next(n for n in nodes if getattr(n, "name", None) == part)
        nodes = getattr(node, "body", [])
    return textwrap.dedent("\n".join(lines[node.lineno - 1: node.end_lineno]))

def example():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        import numpy as np
        from rodofauna.io import load_raw, clean_dataset
        from rodofauna.features import build_cell_month, make_split, attach_cell_history, BLOCK_CELLS
        from rodofauna import experiments as ex
        raw = load_raw("data/raw/rodofauna_ibram.csv"); D = clean_dataset(raw)
        r0 = raw.iloc[0]
        print("1) LINHA BRUTA (arquivo):", {k: (r0[k].item() if hasattr(r0[k], "item") else r0[k]) for k in ("id", "data_dt", "x", "y", "silvestre_", "classe", "uc")})
        w = D["wild"].iloc[0]
        print("2) APOS clean_dataset:", {"id": int(w["id"]), "data_dt": str(w["data_dt"].date()), "x": int(w["x"]), "y": int(w["y"]), "silvestre": w["silvestre"], "classe": w["classe"], "uc": w["uc"]})
        g = build_cell_month(D["all"], D["wild"]); cid = f"{int(w['x'] // 500)}_{int(w['y'] // 500)}"
        gc = g[g.cell_id == cid]
        print(f"3) CELULA (floor(x/500), floor(y/500)) = {cid}: {len(gc)} linhas (uma por mes ativo), {int((gc['count'] > 0).sum())} meses com atropelamento, total {int(gc['count'].sum())} animais; n_adj = {int(gc.n_adj.iloc[0])} celulas vizinhas na via")
        idx = make_split(g, "spatial", 42, strat=g["y"]); where = [k for k in idx if g.loc[idx[k], "cell_id"].eq(cid).any()]
        print("4) SPLIT ESPACIAL: essa celula aparece em ->", where, "(bloco de 5 km inteiro em um so conjunto)")
        h = attach_cell_history(g, idx["train"]); row = h[h.cell_id == cid].iloc[0]
        print(f"5) VIZINHANCA calculada so com treino: nbr_rate_1km = {row.nbr_rate_1km:.4f} | nbr_rate_3km = {row.nbr_rate_3km:.4f} (taxa media de atropelamentos/mes das celulas vizinhas)")
        X, names = ex.matrices(h, idx, ex.NUM_CELL, ex.CAT_CELL)
        print("6) MATRIZ FINAL:", {k: v.shape for k, v in X.items()}, "| colunas:", names)
        print("   media/desvio de x_c no treino apos StandardScaler: %.2f / %.2f (deve ser ~0 / ~1)" % (X["train"][:, 0].mean(), X["train"][:, 0].std()))
    return buf.getvalue().rstrip()

tpl = Path("report/documentacao_codigo.template.md").read_text()
tpl = re.sub(r"\{\{SRC ([\w.]+)\}\}", lambda m: "```python\n" + grab(m.group(1)) + "\n```", tpl)
tpl = tpl.replace("{{EXAMPLE}}", "```text\n" + example() + "\n```")
Path("report/documentacao_codigo.md").write_text(tpl, encoding="utf-8")
subprocess.run(["pandoc", "report/documentacao_codigo.md", "-o", "report/documentacao_codigo.docx", "--no-highlight", "-V", "lang=pt-BR"], check=True)
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
d = Document("report/documentacao_codigo.docx")
for s in d.sections:
    s.page_width, s.page_height = Cm(21), Cm(29.7); s.left_margin = s.right_margin = Cm(2); s.top_margin = s.bottom_margin = Cm(2)
names = [x.name for x in d.styles]
for n in ("Normal", "Body Text", "First Paragraph", "Compact"):
    if n in names: d.styles[n].font.name = "Calibri"; d.styles[n].font.size = Pt(10.5)
for n in ("Source Code", "Verbatim Char"):
    if n in names:
        d.styles[n].font.name = "DejaVu Sans Mono"; d.styles[n].font.size = Pt(7.5)
        if n == "Source Code":
            sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:fill"), "F3F3F0"); d.styles[n].element.get_or_add_pPr().append(sh)
for t in d.tables:
    b = OxmlElement("w:tblBorders")
    for e in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{e}")
        for k, v in (("val", "single"), ("sz", "4"), ("color", "999999")): el.set(qn(f"w:{k}"), v)
        b.append(el)
    t._tbl.tblPr.append(b)
    for ri, row in enumerate(t.rows):
        for c in row.cells:
            if ri == 0:
                sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:fill"), "E8EEF4"); c._tc.get_or_add_tcPr().append(sh)
            for para in c.paragraphs:
                para.paragraph_format.space_after = Pt(1)
                for r in para.runs: r.font.size = Pt(9); r.font.bold = (ri == 0) or None
d.save("report/documentacao_codigo.docx")
subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", "report", "report/documentacao_codigo.docx"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print("ok: report/documentacao_codigo.docx/.pdf")
