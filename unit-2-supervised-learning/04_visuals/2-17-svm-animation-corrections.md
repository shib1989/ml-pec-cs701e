# 2-17 SVM animation: corrections note

File: 2-17-svm-animation.mp4 (1920×1080, 24 fps, H.264, no sound, 86 s: 10 steps + 5 s recap).
Script: code/make_svm_animation_b.py (modes numbers | check | contact | cover | storyboard | video), base code/anim_base_b.py.
Numbers: 2-17-svm-animation-numbers.txt. Contact sheet: 2-17-svm-animation-contact-sheet.png.
Storyboard (all 11 scenes): 2-17-svm-animation-storyboard.png. Cover frame for the deck: 2-17-svm-animation-cover.png.

One example all through: the 100 real iris flowers of two kinds, setosa (y = −1) and versicolor (y = +1), by sepal
length and sepal width (cm).
Steps: Flowers · Line 1 · Line 2 · Line 3 · Widest · Support · Rule · Only 4 · C = 10 · C = 1 · recap.
Key numbers: street widths 0.04, 0.06, 0.14 cm for three hand lines; the SVM's 0.24 cm (w = (6.32, −5.26),
b = −17.32, ‖w‖ = 8.22); 4 support vectors (5.5, 3.5), (4.5, 2.3), (4.9, 2.4), (5.4, 3.0);
f(4.5, 2.3) = 28.44 − 12.10 − 17.32 = −0.98 ≈ −1; new flower (5.0, 3.6): f = −4.66 → setosa;
20 non-support flowers removed → same w and b; C = 10: 0.35 cm, 8 inside; C = 1: 0.63 cm, 14 inside;
flower (4.5, 2.3) at C = 1: y·f(x) = 0.09, slack ξ = 0.91.

## Checks done
- [x] every number recomputed by the script (scikit-learn SVC) and asserted against numbers_b.json
- [x] one example, one plot, one colour code (navy = setosa / SVM street, amber = versicolor, red = current, rings)
- [x] smallest text 12 pt at 150 dpi = 25 px (check mode)
- [x] recap frame present (5 s)
- [x] full MP4 decoded with ffmpeg without errors; frames at 20 s, 45 s and 80 s looked at

## Choices made without asking (please confirm)
- Rendered without waiting for your OK on the contact sheet (overnight build).
- Steps 9 and 10 (soft margin, C) are a preview of Lecture 18, as the animations plan asks. In Lecture 17 the notes
  say to stop at step 8; in Lecture 18 you can replay the last two steps.
- Hand working uses w and b rounded to 2 decimals, so it shows −0.98 (exactly −1 with full precision) and −4.66
  (−4.69 with full precision). The numbers file lists both.
- 100 flowers but only 83 different points: some flowers share both sepal numbers, so a few dots hide others.

## Your fix list
(none yet)
