"""post_reveal.py — add "appear on click" to every shape whose name starts with "reveal".

pptxgenjs cannot write animations, so this runs after make_slides.js.
On each slide, all "reveal ..." shapes appear together on the first click (question first, answer after).
Usage: python3 post_reveal.py deck.pptx [more.pptx ...]
"""
import sys
from lxml import etree
from pptx import Presentation

P = "http://schemas.openxmlformats.org/presentationml/2006/main"

def timing_xml(spids):
    n = [2]
    def nid():
        n[0] += 1
        return n[0]
    effects = []
    for k, sp in enumerate(spids):
        a, b = nid(), nid()
        kind = "clickEffect" if k == 0 else "withEffect"
        effects.append(
            f'<p:par><p:cTn id="{a}" presetID="1" presetClass="entr" presetSubtype="0" fill="hold" grpId="0" nodeType="{kind}">'
            f'<p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst><p:set><p:cBhvr>'
            f'<p:cTn id="{b}" dur="1" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst></p:cTn>'
            f'<p:tgtEl><p:spTgt spid="{sp}"/></p:tgtEl><p:attrNameLst><p:attrName>style.visibility</p:attrName></p:attrNameLst>'
            f'</p:cBhvr><p:to><p:strVal val="visible"/></p:to></p:set></p:childTnLst></p:cTn></p:par>')
    outer, inner = nid(), nid()
    bld = "".join(f'<p:bldP spid="{sp}" grpId="0" animBg="1"/>' for sp in spids)
    return (f'<p:timing xmlns:p="{P}"><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst>'
            f'<p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst>'
            f'<p:par><p:cTn id="{outer}" fill="hold"><p:stCondLst><p:cond delay="indefinite"/></p:stCondLst><p:childTnLst>'
            f'<p:par><p:cTn id="{inner}" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>'
            + "".join(effects) +
            f'</p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn>'
            f'<p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>'
            f'<p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst>'
            f'</p:seq></p:childTnLst></p:cTn></p:par></p:tnLst><p:bldLst>{bld}</p:bldLst></p:timing>')

def main(path):
    prs = Presentation(path)
    done = []
    for i, slide in enumerate(prs.slides, 1):
        spids = [sh.shape_id for sh in slide.shapes if sh.name.startswith("reveal")]
        if not spids:
            continue
        root = slide._element
        for old in root.findall(f"{{{P}}}timing"):
            root.remove(old)
        t = etree.fromstring(timing_xml(spids))
        # schema order: cSld, clrMapOvr, transition, timing, extLst
        ext = root.find(f"{{{P}}}extLst")
        if ext is not None:
            ext.addprevious(t)
        else:
            root.append(t)
        done.append((i, len(spids)))
    prs.save(path)
    print(path, "click-reveal on slides:", done)

if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
