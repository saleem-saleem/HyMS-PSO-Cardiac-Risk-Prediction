"""Replace regenerated figures in ms_out and insert the new Fig. 38."""
import sys, re, copy, json, shutil, os
sys.path.insert(0, "/home/claude/rev/tools")
from dx import *
from PIL import Image

OUTD = "/home/claude/rev/ms_out"
FIG = "/home/claude/results/figs_rev"
N = json.load(open("/home/claude/rev/numbers.json"))
doc = Doc(f"{OUTD}/word/document.xml")
rels_p = f"{OUTD}/word/_rels/document.xml.rels"
rels = open(rels_p, encoding="utf8").read()
rid2t = dict(re.findall(r'Id="(rId\d+)"[^>]*Target="([^"]+)"', rels))
t2rid = {v: k for k, v in rid2t.items()}
MAP = {3: ("fig03_rank_fit.png", None), 6: ("fig06_evals_to_best.png", None), 7: ("fig07_rank_size.png", None),
       8: ("fig08_stability.png", None), 9: ("fig09_bacc_heat.png", None), 10: ("fig10_roc.png", None),
       11: ("fig11_train_test.png", None), 13: ("fig13_cm_HF.png", 3.4), 14: ("fig14_cd.png", 6.4),
       15: ("fig15_diff_strip.png", None), 16: ("fig16_nb_heat.png", None), 17: ("fig17_forest.png", 5.6),
       18: ("fig18_ablation.png", None), 27: ("fig27_time_ratio.png", None), 20: ("fig20_rob_miss.png", None), 21: ("fig21_rob_imb.png", None),
       22: ("fig22_rob_noise.png", None), 31: ("fig31_km.png", None), 32: ("fig32_tdroc.png", 4.4),
       33: ("fig33_calib_3m.png", None), 34: ("fig34_calib_6m.png", None)}
EMU = 914400
ps = doc.paras()
done = []


def drawing_para_before(i):
    j = i - 1
    while j > 0 and not list(ps[j].iter(q("a:blip"))):
        j -= 1
    return ps[j]


def set_extent(dp, w_in, aspect):
    cx = int(w_in * EMU); cy = int(w_in * aspect * EMU)
    for e in dp.iter(q("wp:extent")):
        e.set("cx", str(cx)); e.set("cy", str(cy))
    for e in dp.iter(q("a:ext")):
        if e.get("cx") is not None:
            e.set("cx", str(cx)); e.set("cy", str(cy))


for i, p in enumerate(ps):
    m = re.match(r"Fig\. (\d+)\.", Doc.text(p))
    if not m: continue
    n = int(m.group(1))
    if n not in MAP: continue
    fn, w = MAP[n]
    src = f"{FIG}/{fn}"
    if not os.path.exists(src):
        print("missing figure", fn); continue
    dp = drawing_para_before(i)
    rid = list(dp.iter(q("a:blip")))[0].get(q("r:embed"))
    target = rid2t[rid]
    shutil.copy(src, f"{OUTD}/word/{target}")
    im = Image.open(src); aspect = im.height / im.width
    ext = list(dp.iter(q("wp:extent")))[0]
    w_in = w if w else int(ext.get("cx")) / EMU
    set_extent(dp, w_in, aspect)
    done.append(n)
# ---- new Fig. 38 after the note of Table 28
anchor = [p for p in doc.paras() if Doc.text(p).startswith("γ = 0.90 is the main setting.")][0]
tpl_draw = drawing_para_before([k for k, p in enumerate(ps) if Doc.text(p).startswith("Fig. 37.")][0])
tpl_cap = [p for p in ps if Doc.text(p).startswith("Fig. 37.")][0]
newd = copy.deepcopy(tpl_draw)
nums = [int(x) for x in re.findall(r'Id="rId(\d+)"', rels)]
new_rid = f"rId{max(nums) + 1}"
rels = rels.replace("</Relationships>", f'<Relationship Id="{new_rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/image38.png"/></Relationships>')
open(rels_p, "w", encoding="utf8").write(rels)
shutil.copy(f"{FIG}/fig38_gamma.png", f"{OUTD}/word/media/image38.png")
for b in newd.iter(q("a:blip")):
    b.set(q("r:embed"), new_rid)
maxid = max(int(e.get("id")) for e in doc.body.iter(q("wp:docPr")))
for e in newd.iter(q("wp:docPr")):
    e.set("id", str(maxid + 1)); e.set("name", "Picture 38")
for e in newd.iter(q("pic:cNvPr")):
    e.set("id", "0"); e.set("name", "image38.png")
im = Image.open(f"{FIG}/fig38_gamma.png")
set_extent(newd, 5.6, im.height / im.width)
anchor.addnext(newd)
cap = insert_after(newd, N["FIG38_CAPTION"], template=tpl_cap)
doc.save()
print("replaced figures:", done)
