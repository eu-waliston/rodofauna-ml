"""Aplica margens, fonte e bordas de tabela a um .docx gerado pelo pandoc. Uso: python tools/style_docx.py arquivo.docx"""
import sys
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

p = sys.argv[1]
d = Document(p)
for s in d.sections:
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Cm(2.2)
for n in ("Normal", "Body Text", "First Paragraph", "Compact"):
    if n in [x.name for x in d.styles]:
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
                    r.font.size = Pt(9)
                    r.font.bold = (ri == 0) or None
d.save(p)
