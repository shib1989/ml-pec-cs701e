# 4-32 bias-variance animation · corrections note
File: 4-32-bias-variance-animation.mp4 (1920×1080, 24 fps, H.264, no sound) · 94 s · 10 steps + 5 s recap.
Steps: the truth (8 s) · one set (8) · fit both (9) · 20 sets (10) · bias (9) · variance (9) · add up (9) · U-curve (9) · sweet spot (9) ·
pull back with Ridge (9) · recap (5).
Script: code/make_bv_animation.py (modes numbers | check | storyboard | contact | video); numbers from code/make_numbers.py (L32).
Numbers: 4-32-bias-variance-animation-numbers.txt. Contact sheet: 4-32-bias-variance-animation-contact-sheet.png.
Storyboard of every step: 4-32-bias-variance-animation-storyboard.png. Slide cover: 4-32-bias-variance-animation-cover.png.

## Choices made (please confirm)
- Synthetic on purpose (said on screen): only made-up data lets us know the true curve, which bias needs. True curve sin(2πx),
  noise σ = 0.3, 10 fixed x positions from 0 to 1; every training set keeps the x and draws new noise (as in ESL 7.3).
- Simple model degree 1, complex model degree 9 (with 10 points it passes through every point: training error 0).
  Bias², variance and the U-curve come from 300 sets; the first 20 are drawn on screen. The L32 pictures use the same 300 sets.
- The red band in the variance step is ± one standard deviation of the 20 drawn fits (a picture of spread); the variance number is from 300 sets.
- Step 10 (Ridge on the same degree-9 model) links bias–variance to today's second half (L1/L2).
- Smallest text 12 pt at 150 dpi = 25 px (footer and step bar); all teaching text is larger.
- His contact-sheet-first review step was skipped because the full render was asked for in one go; the contact sheet is ready.

## His fix list
(empty: waiting for his review)
