"""post_answers.py — his MCQ rule (19 Dec 2026): show the 3 MCQs first with NO answers, then one
"Answers for self-check" slide right after them (each correct option with a one-line reason).

Run after make_slides*.js and post_reveal.py, before the PDF export:
    python3 post_answers.py deck.pptx [more.pptx ...]
What it does, per deck:
  - on every "Check yourself N of 3" slide: deletes shapes named "reveal ..." and any click animation;
  - reads each answer from the notes ("Answer: X. reason ...") and the option text from the slide;
  - adds (or rebuilds, so it is safe to run twice) the "Answers for self-check" slide right after the last MCQ.
"""
import re, sys, copy
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

NAVY, RED, INK, GREY, LIGHT = (RGBColor(0x1B, 0x2A, 0x4A), RGBColor(0xCC, 0x20, 0x27),
                               RGBColor(0x11, 0x18, 0x27), RGBColor(0x6B, 0x72, 0x80), RGBColor(0xF3, 0xF4, 0xF6))
P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
TITLE = "Answers for self-check"


def title_of(slide):
    for sh in slide.shapes:
        if sh.is_placeholder and sh.has_text_frame and sh.placeholder_format.idx == 0 or (
                sh.is_placeholder and sh.has_text_frame and "TITLE" in str(sh.placeholder_format.type)):
            return sh.text_frame.text
    for sh in slide.shapes:  # pptxgenjs titles are the first placeholder
        if sh.is_placeholder and sh.has_text_frame:
            return sh.text_frame.text
    return ""


def first_sentence(s, limit=110):
    s = s.strip()
    m = re.match(r"(.+?[.!?])(\s|$)", s)
    out = m.group(1) if m else s
    return out if len(out) <= limit or not m else out


def textbox(slide, x, y, w, h, text, size, color, bold=False, name="answer text", align=None, anchor=MSO_ANCHOR.MIDDLE):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color; r.font.name = "Calibri"
    if align: p.alignment = align
    return tb


def process(path):
    prs = Presentation(path)
    slides = list(prs.slides)
    # drop an old answers slide (makes the script safe to run twice)
    sldIdLst = prs.slides._sldIdLst
    for i, s in enumerate(slides):
        if title_of(s).startswith(TITLE):
            rid = sldIdLst[i].rId
            prs.part.drop_rel(rid)
            sldIdLst.remove(sldIdLst[i])
            break
    slides = list(prs.slides)
    mcq = [(i, s) for i, s in enumerate(slides) if title_of(s).startswith("Check yourself")]
    assert len(mcq) == 3, f"{path}: {len(mcq)} MCQ slides"
    rows = []
    for k, (i, s) in enumerate(mcq, 1):
        for sh in list(s.shapes):
            if sh.name.startswith("reveal"):
                sh._element.getparent().remove(sh._element)
        for t in s._element.findall(f"{P}timing"):
            s._element.remove(t)
        notes = s.notes_slide.notes_text_frame.text.strip()
        m = re.match(r"Answer:\s*([ABCD])[.:]?\s*(.*)", notes.splitlines()[0])
        assert m, f"{path}: MCQ {k} notes do not start with 'Answer: X'"
        letter, reason = m.group(1), first_sentence(m.group(2))
        letters = [sh for sh in s.shapes if sh.has_text_frame and sh.name.startswith("label letter") and sh.text_frame.text.strip() == letter]
        assert letters, f"{path}: MCQ {k} letter {letter} not found"
        L = letters[0]
        opts = [sh for sh in s.shapes if sh.has_text_frame and sh.name.startswith("label option")
                and abs(sh.top - L.top) < 20000 and sh.left > L.left]
        if not opts:  # fallback: nearest text box to the right on the same row
            opts = [sh for sh in s.shapes if sh.has_text_frame and abs(sh.top - L.top) < 20000 and sh.left > L.left and sh is not L]
        opts.sort(key=lambda sh: sh.left)
        option = opts[0].text_frame.text.strip().replace("\n", " ") if opts else ""
        rows.append((k, letter, option, reason))
    last_i, last = mcq[-1]
    new = prs.slides.add_slide(last.slide_layout)
    for ph in new.placeholders:
        if ph.placeholder_format.idx == 0 or "TITLE" in str(ph.placeholder_format.type):
            ph.text_frame.text = TITLE
            break
    else:
        textbox(new, 0.5, 0.3, 9, 0.75, TITLE, 30, NAVY, bold=True, name="Title")
    for n, (k, letter, option, reason) in enumerate(rows):
        y = 1.2 + n * 1.2
        bg = new.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.5), Inches(y), Inches(9), Inches(1.05))
        bg.name = f"card answer {k}"
        bg.fill.solid(); bg.fill.fore_color.rgb = LIGHT; bg.line.fill.background()
        bg.adjustments[0] = 0.08
        textbox(new, 0.7, y, 1.0, 1.05, f"Q{k}", 20, NAVY, bold=True, name="label question number")
        textbox(new, 1.55, y, 0.6, 1.05, letter, 28, RED, bold=True, name="label answer letter", align=PP_ALIGN.CENTER)
        textbox(new, 2.3, y + 0.08, 7.0, 0.42, option, 18, NAVY, bold=True, name="answer option")
        textbox(new, 2.3, y + 0.5, 7.0, 0.5, reason, 14, INK, name="answer reason", anchor=MSO_ANCHOR.TOP)
    new.notes_slide.notes_text_frame.text = "\n".join([
        "Show this slide only after students have tried all three questions on their own.",
        "Ask one student to defend each answer before you read the reason.",
        "For each wrong option, the notes of that question slide say which common mistake it is.",
        f"Answers: Q1 {rows[0][1]}, Q2 {rows[1][1]}, Q3 {rows[2][1]}."])
    # move the new slide (now last) to right after the last MCQ
    ids = sldIdLst
    el = ids[-1]
    ids.remove(el)
    ids.insert(last_i + 1, el)
    prs.save(path)
    print(path.split("/")[-1], "answers", "".join(r[1] for r in rows), "| reasons:", [len(r[3]) for r in rows])


if __name__ == "__main__":
    for p in sys.argv[1:]:
        process(p)
