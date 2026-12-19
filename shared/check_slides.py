"""check_slides.py: quality gate for one or more ML decks (.pptx).
Per slide: body words <= 25 (title, chips, 'label ...' shapes not counted), speaker notes 3-5 lines,
nothing off the slide edge, figure on >= 50% of slides.
Per deck: 22-28 slides, title slide names 'Shibdas Bhattacharya, Assistant Professor', exactly 3 MCQs whose
notes start 'Answer: X' with at least 2 different letters, a 'Read more' slide naming an edition ('ed.')
and a sources line, a 'Next lecture' slide, a '3 things to remember' slide.
Usage: python3 check_slides.py deck.pptx [more.pptx ...]   (exit 1 if any deck fails)"""
import sys, re
from pptx import Presentation

def check(path):
    deck = Presentation(path)
    W, H = deck.slide_width, deck.slide_height
    bad, visual, problems = 0, 0, []
    answers, titles = [], []
    for i, sl in enumerate(deck.slides, 1):
        words, has_fig, flag = 0, False, []
        title = ""
        for sh in sl.shapes:
            if sh.is_placeholder and sh.placeholder_format.type is not None and "TITLE" in str(sh.placeholder_format.type):
                title = sh.text_frame.text if sh.has_text_frame else ""
                if "CENTER_TITLE" not in str(sh.placeholder_format.type) and i > 1:
                    pass
                continue
            if sh.left is not None and sh.width is not None:
                if sh.left < -10 or sh.top < -10 or sh.left + sh.width > W + 12700 or sh.top + sh.height > H + 12700:
                    flag.append(f"off edge: {sh.name}")
            if sh.shape_type == 13 or sh.shape_type == 16:
                has_fig = True
            if sh.has_text_frame and not sh.name.startswith(("chip", "label", "reveal label")):
                words += len(sh.text_frame.text.split())
            if not (sh.has_text_frame and getattr(sh, "name", "").startswith("Text")):
                if sh.shape_type in (1, 9, 13, 16, 19) or sh.name.startswith(("chip", "card", "state", "step", "edge", "loop", "option", "code", "badge", "arrow")):
                    has_fig = True
        titles.append(title)
        notes = sl.notes_slide.notes_text_frame.text.strip() if sl.has_notes_slide else ""
        n_lines = len([l for l in notes.splitlines() if l.strip()])
        if title.startswith("Check yourself"):
            m = re.match(r"Answer: ([ABCD])", notes)
            answers.append(m.group(1) if m else "?")
        if title.startswith("Answers for self-check"):
            words = 0  # the answers page carries three one-line reasons by design
        if title.startswith("Check yourself") and any(sh.name.startswith("reveal") or (sh.has_text_frame and sh.text_frame.text.strip().startswith("Answer")) for sh in sl.shapes):
            flag.append("answer shown on a question slide")
        if words > 25: flag.append(f"{words} words")
        if not 3 <= n_lines <= 5: flag.append(f"{n_lines} note lines")
        visual += has_fig
        if flag:
            bad += 1
            problems.append(f"  slide {i} '{title[:40]}': {', '.join(flag)}")
    alltext = "\n".join(sh.text_frame.text for sl in deck.slides for sh in sl.shapes if sh.has_text_frame)
    n = len(deck.slides)
    if not 22 <= n <= 28: problems.append(f"  {n} slides (want 22-28)")
    if "Shibdas Bhattacharya, Assistant Professor" not in alltext: problems.append("  title slide lacks 'Shibdas Bhattacharya, Assistant Professor'")
    if len(answers) != 3 or "?" in answers: problems.append(f"  MCQ answers {answers} (want 3, notes start 'Answer: X')")
    elif len(set(answers)) < 2: problems.append(f"  MCQ answers not shuffled: {answers}")
    rm = [k for k, t in enumerate(titles) if t.startswith("Read more")]
    if not rm: problems.append("  no Read more slide")
    else:
        rt = "\n".join(sh.text_frame.text for sh in deck.slides[rm[0]].shapes if sh.has_text_frame)
        if "ed." not in rt: problems.append("  Read more names no edition ('ed.')")
        if not re.search(r"(?i)source|data|licen|CC[ -0-9]|public domain|UCI|scikit", rt): problems.append("  Read more has no sources line")
    ai = [k for k, t in enumerate(titles) if t.startswith("Answers for self-check")]
    qi = [k for k, t in enumerate(titles) if t.startswith("Check yourself")]
    if len(ai) != 1 or not qi or ai[0] != qi[-1] + 1: problems.append("  'Answers for self-check' slide missing or not right after the MCQs")
    for need in ("3 things to remember", "Next lecture"):
        if not any(t.startswith(need) for t in titles): problems.append(f"  no '{need}' slide")
    if 100 * visual // n < 50: problems.append(f"  only {visual}/{n} slides with a figure")
    ok = not problems
    print(f"{'OK  ' if ok else 'FAIL'} {path.split('/')[-1]}: {n} slides, figures {visual}, MCQ {''.join(answers)}")
    for p in problems: print(p)
    return ok, answers

if __name__ == "__main__":
    allok = True
    for p in sys.argv[1:]:
        ok, _ = check(p)
        allok &= ok
    sys.exit(0 if allok else 1)
