"""Helpers to edit document.xml with lxml and yellow highlights."""
import copy, re
from lxml import etree
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
NS = {"w": W, "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
      "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
      "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
      "pic": "http://schemas.openxmlformats.org/drawingml/2006/picture"}
def q(t): p, n = t.split(":"); return "{%s}%s" % (NS[p], n)

class Doc:
    def __init__(self, path):
        self.path = path
        self.tree = etree.parse(path)
        self.body = self.tree.getroot().find(q("w:body"))
    def save(self, path=None):
        self.tree.write(path or self.path, xml_declaration=True, encoding="UTF-8", standalone=True)
    def paras(self):
        return list(self.body.iter(q("w:p")))
    @staticmethod
    def text(p):
        return "".join(t.text or "" for t in p.iter(q("w:t")))
    def find(self, start, contains=None, nth=0, top_only=False):
        hits = []
        it = [e for e in self.body if e.tag == q("w:p")] if top_only else self.paras()
        for p in it:
            t = self.text(p)
            if t.startswith(start) and (contains is None or contains in t):
                hits.append(p)
        if len(hits) <= nth:
            raise KeyError(f"not found: {start!r} ({len(hits)} hits)")
        return hits[nth]
    def tables(self):
        return [e for e in self.body if e.tag == q("w:tbl")]


# ---------------------------------------------------------------- editing helpers
def _rpr_template(p):
    for r in p.iter(q("w:r")):
        rp = r.find(q("w:rPr"))
        if r.find(q("w:t")) is not None:
            return copy.deepcopy(rp) if rp is not None else etree.Element(q("w:rPr"))
    return etree.Element(q("w:rPr"))

def _hl(rpr, on=True):
    for e in rpr.findall(q("w:highlight")):
        rpr.remove(e)
    for e in rpr.findall(q("w:vertAlign")):
        rpr.remove(e)
    if on:
        h = etree.SubElement(rpr, q("w:highlight")); h.set(q("w:val"), "yellow")
        # schema order: highlight must come before u/effect/vertAlign...; move it after b/i/sz group
        order = ["rStyle","rFonts","b","bCs","i","iCs","caps","smallCaps","strike","dstrike","outline","shadow","emboss","imprint","noProof","snapToGrid","vanish","webHidden","color","spacing","w","kern","position","sz","szCs","highlight","u","effect","bdr","shd","fitText","vertAlign","rtl","cs","em","lang","eastAsianLayout","specVanish","oMath"]
        kids = list(rpr)
        kids.sort(key=lambda e: order.index(etree.QName(e).localname) if etree.QName(e).localname in order else 99)
        for k in kids: rpr.remove(k)
        for k in kids: rpr.append(k)
    return rpr

def has_special(p):
    return any(True for _ in p.iter(q("m:oMath"))) or any(True for _ in p.iter(q("w:drawing")))

def make_run(text, rpr, hl=True, bold=None, italic=None):
    r = etree.Element(q("w:r"))
    rp = copy.deepcopy(rpr)
    if bold is not None:
        for e in rp.findall(q("w:b")): rp.remove(e)
        if bold: etree.SubElement(rp, q("w:b"))
    if italic is not None:
        for e in rp.findall(q("w:i")): rp.remove(e)
        if italic: etree.SubElement(rp, q("w:i"))
    _hl(rp, hl)
    r.append(rp)
    t = etree.SubElement(r, q("w:t")); t.text = text
    t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    return r

def set_text(p, text, hl=True, keep_lead_bold=False, allow_special=False):
    """Replace all runs of paragraph p by text (one run). A leading '**xx**' marks a bold lead-in."""
    if has_special(p) and not allow_special:
        raise ValueError("paragraph has math or drawing: " + Doc.text(p)[:60])
    rpr = _rpr_template(p)
    for e in list(p):
        if e.tag != q("w:pPr"):
            p.remove(e)
    parts = []
    if text.startswith("**"):
        j = text.index("**", 2); parts.append((text[2:j], True)); text = text[j + 2:]
    parts.append((text, None))
    for s, b in parts:
        p.append(make_run(s, rpr, hl, bold=b))
    return p

def insert_after(ref, text, template=None, hl=True):
    tp = template if template is not None else ref
    newp = copy.deepcopy(tp)
    for e in list(newp):
        if e.tag != q("w:pPr"):
            newp.remove(e)
    rpr = _rpr_template(tp)
    parts = []
    if text.startswith("**"):
        j = text.index("**", 2); parts.append((text[2:j], True)); text = text[j + 2:]
    parts.append((text, None))
    for s, b in parts:
        newp.append(make_run(s, rpr, hl, bold=b))
    ref.addnext(newp)
    return newp

def cell_paras(tc):
    return tc.findall(q("w:p"))

def set_cell(tbl, r, c, text, hl=True, bold=None):
    tr = tbl.findall(q("w:tr"))[r]
    tc = tr.findall(q("w:tc"))[c]
    ps = cell_paras(tc)
    p = ps[0]
    for extra in ps[1:]:
        tc.remove(extra)
    rpr = _rpr_template(p)
    for e in list(p):
        if e.tag != q("w:pPr"):
            p.remove(e)
    p.append(make_run(text, rpr, hl, bold=bold))

def row_texts(tbl):
    return [[Doc.text(tc) for tc in tr.findall(q("w:tc"))] for tr in tbl.findall(q("w:tr"))]

def add_row(tbl, after_idx, values, hl=True, template_idx=None):
    trs = tbl.findall(q("w:tr"))
    tpl = trs[template_idx if template_idx is not None else after_idx]
    new = copy.deepcopy(tpl)
    trs[after_idx].addnext(new)
    idx = tbl.findall(q("w:tr")).index(new)
    for c, v in enumerate(values):
        set_cell(tbl, idx, c, v, hl)
    return new

def del_row(tbl, idx):
    tr = tbl.findall(q("w:tr"))[idx]; tbl.remove(tr)

def keep_together(tbl, caption=None):
    trs = tbl.findall(q("w:tr"))
    for tr in trs:
        trPr = tr.find(q("w:trPr"))
        if trPr is None:
            trPr = etree.Element(q("w:trPr")); tr.insert(0 if tr[0].tag != q("w:tblPrEx") else 1, trPr)
        if trPr.find(q("w:cantSplit")) is None:
            trPr.insert(0, etree.Element(q("w:cantSplit")))
    for tr in trs[:-1]:
        for p in tr.iter(q("w:p")):
            _keepnext(p)
    if caption is not None:
        _keepnext(caption)

def _keepnext(p):
    ppr = p.find(q("w:pPr"))
    if ppr is None:
        ppr = etree.Element(q("w:pPr")); p.insert(0, ppr)
    if ppr.find(q("w:keepNext")) is None:
        k = etree.Element(q("w:keepNext"))
        # keepNext goes after pStyle
        if len(ppr) and ppr[0].tag == q("w:pStyle"):
            ppr.insert(1, k)
        else:
            ppr.insert(0, k)
