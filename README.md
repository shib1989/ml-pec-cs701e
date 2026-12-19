# Machine Learning (PEC-CS701E) · lecture materials

Shibdas Bhattacharya, Assistant Professor, CSE, Supreme Knowledge Foundation Group of Institutions, Mankundu.
B.Tech CSE, 7th semester. Licence: CC BY-NC 4.0 (see LICENSE).

Built 19 Dec 2026 from the session plan (46 lectures, 5 units).

## What is here
- 46 lecture decks, each PPTX (speaker notes) and PDF: unit-*/02_slides/
- Every deck: the 3 MCQs first with no answers on them, then one "Answers for self-check" slide (correct option and
  a one-line reason for each). The wrong-option reasons stay in each question's speaker notes. No click-reveal anywhere.
  The PDF follows the same order. Decks are 22–28 slides (the answers page adds one).
- 13 animations (1920×1080, no sound), each with a numbers file, 6-frame contact sheet, storyboard, cover frame and
  corrections note in its unit's 04_visuals/:
  - New in v2: gradient descent in weight space and data space side by side (L10), likelihood and why log (L11),
    Lagrange multiplier seen and calculated (L17), bias–variance (L32), the 3 types of gradient descent (L37)
  - From the first set: decision tree ID3 (L13), KNN (L15), SVM margin (L17), K-Means (L21), PCA (L25),
    neural network forward pass and backward pass (L36). The first L10 video is kept but no longer used in the deck.
- 5 interactive pages, one per unit (open in a browser, work offline): overfit slider (L5), logistic boundary with C
  (L12), PCA rotate slider (L25), activation explorer (L35), threshold / ROC slider (L42); each has its maths check.
- Per unit: lesson-plan-corrections.md (what differs from the plan, the "v2 changes (19 Dec)" section, and the
  chapter numbers to check) and 07_sources.md (books, datasets, licences).
- 04_visuals/code/ in every unit: every script and numbers file behind every number on a slide or in a video
  (numbers scripts and JSON, figure scripts, animation scripts, slide scripts, Python snippets, play_tennis.csv).
- shared/: the slide kit (ml_base.js), the deck checker (check_slides.py), post_answers.py, contact_pdf.py, skf_style.py.
- session-plan-lectures.md: the lecture list, and the note that the "CSE syllabus" PDF in Drive is the IT syllabus.
- Not built yet: notebooks, question banks, study sheets, lesson plans (SOP files 01, 03, 05, 06).

## How to rebuild a unit
    cd unit-N-.../04_visuals/code
    python3 <numbers script> && python3 <figure script>
    NODE_PATH=<pptxgenjs node_modules> node make_slides*.js
    python3 ../../../shared/post_answers.py ../../02_slides/*.pptx
    cd ../../02_slides && soffice --headless --convert-to pdf *.pptx
    python3 ../../shared/check_slides.py *.pptx
