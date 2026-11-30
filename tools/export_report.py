"""relatorio_final.md -> .docx (pandoc, tabelas formatadas) -> .pdf (LibreOffice). Rode da raiz do projeto."""
import subprocess
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

subprocess.run(["python3", "tools/build_final_report.py"], check=True)
subprocess.run(["pandoc", "report/relatorio_final.md", "-o", "report/relatorio_final.docx", "--resource-path=.",
                "-V", "lang=pt-BR"], check=True)
p = "report/relatorio_final.docx"
d = Document(p)
for s in d.sections:
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Cm(2.2)
names = [x.name for x in d.styles]
for n in ("Normal", "Body Text", "First Paragraph", "Compact"):
    if n in names:
        d.styles[n].font.name = "Calibri"
        d.styles[n].font.size = Pt(10.5)
for t in d.tables:
    b = OxmlElement("w:tblBorders")
    for e in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{e}")
        for k, v in (("val", "single"), ("sz", "4"), ("color", "999999")):
            el.set(qn(f"w:{k}"), v)
        b.append(el)
    t._tbl.tblPr.append(b)
    for ri, row in enumerate(t.rows):
        for c in row.cells:
            if ri == 0:
                sh = OxmlElement("w:shd")
                for k, v in (("val", "clear"), ("fill", "E8EEF4")):
                    sh.set(qn(f"w:{k}"), v)
                c._tc.get_or_add_tcPr().append(sh)
            for para in c.paragraphs:
                para.paragraph_format.space_after = Pt(1)
                for r in para.runs:
                    r.font.size = Pt(8.5)
                    r.font.bold = (ri == 0) or None
d.save(p)
subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", "report", p], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print("ok: report/relatorio_final.docx e .pdf")
