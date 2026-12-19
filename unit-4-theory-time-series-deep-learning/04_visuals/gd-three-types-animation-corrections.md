# 4-37 three kinds of gradient descent animation · corrections note
File: 4-37-gd-three-types-animation.mp4 (1920×1080, 24 fps, H.264, no sound) · 93 s · 10 steps + 5 s recap.
Steps: same bowl (8 s) · batch step (9) · batch walk (9) · SGD step (9) · SGD walk (9) · mini step (8) · mini walk (9) · all three (9) ·
cost per pass (9) · trade-off (9) · recap (5).
Script: code/make_gd3_animation.py (modes numbers | check | storyboard | contact | video); numbers from code/make_numbers_v2.py.
Numbers: 4-37-gd-three-types-animation-numbers.txt. Contact sheet: 4-37-gd-three-types-animation-contact-sheet.png.
Storyboard of every step: 4-37-gd-three-types-animation-storyboard.png. Slide cover: 4-37-gd-three-types-animation-cover.png.

## Choices made (please confirm)
- One example all through: the six real diabetes patients of Lectures 9 and 10 (BMI measured from 27.5), the same MSE cost bowl.
  Left: weight space (θ₀, θ₁) seen from above; right: data space with the current line.
- Same start (0, 0) and the same step size α = 0.01 for all three types. Lecture 10 used 0.02 for batch; with one patient per step,
  0.02 makes the slope jump further each time, so 0.01 is used for a fair comparison.
- One shuffle of the six patients per pass (random seed 0), the same order for stochastic and mini-batch (batch size 2).
- Colours: batch navy, mini-batch mid navy, stochastic red (red marks the noisy walk).
- "Most deep learning uses mini-batches (often 32 to 256 examples)" is a general statement, not a number from this data.
- Smallest text 12 pt at 150 dpi = 25 px (footer and step bar); all teaching text is larger.
- His contact-sheet-first review step was skipped because the full render was asked for in one go; the contact sheet is ready.
- Lecture 40 recalls this video with a still picture (no second copy).

## His fix list
(empty: waiting for his review)
