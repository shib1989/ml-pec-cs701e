# 2-15 KNN animation: corrections note

File: 2-15-knn-animation.mp4 (1920×1080, 24 fps, H.264, no sound, 86 s: 10 steps + 5 s recap).
Script: code/make_knn_animation_b.py (modes numbers | check | contact | cover | storyboard | video), base code/anim_base_b.py.
Numbers: 2-15-knn-animation-numbers.txt. Contact sheet: 2-15-knn-animation-contact-sheet.png.
Storyboard (all 11 scenes): 2-15-knn-animation-storyboard.png. Cover frame for the deck: 2-15-knn-animation-cover.png.

One example all through: 12 real iris flowers (6 versicolor, 6 virginica; petal length and width in cm) and one new
real flower, row 147 of the iris file, (5.0, 1.9), which is truly virginica.
Steps: Known · New · Measure · All · Sort · k = 3 · Vote 3 · k = 5 · Vote 5 · Truth · recap.
Key numbers: distance to flower 9 = √(0.2² + 0.1²) = √0.05 = 0.22 cm; k = 3 votes versicolor 2 to 1 (wrong);
k = 5 votes virginica 3 to 2 (right); k = 1 and k = 7 are also right.

## Checks done
- [x] every number recomputed by the script and asserted against numbers_b.json (the slides use the same file)
- [x] one example, one plot, one colour code (navy = versicolor, amber = virginica, red = current / new / wrong)
- [x] no later lecture's rule used ("held-out part" refers back to Lecture 5's split)
- [x] smallest text 12 pt at 150 dpi = 25 px (check mode)
- [x] recap frame present (5 s)
- [x] full MP4 decoded with ffmpeg without errors; frames at 12 s, 50 s and 80 s looked at

## Choices made without asking (please confirm)
- Rendered without waiting for your OK on the contact sheet, because you asked for everything to be built overnight.
- The second kind (virginica) is drawn in amber, so red stays free for "current" and "wrong".
- The 12 flowers are a fixed hand-picked set (rows listed in the numbers file), chosen so k = 3 and k = 5 disagree.

## Your fix list
(none yet)
