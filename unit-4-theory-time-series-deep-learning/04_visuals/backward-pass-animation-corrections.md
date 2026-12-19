# 4-36 backward-pass (backpropagation) animation · corrections note
File: 4-36-backward-pass-animation.mp4 (1920×1080, 24 fps, H.264, no sound) · 93 s · 10 steps + 6 s recap.
Steps: start (8 s) · error (8) · slope (9) · v₁, v₂, c (9) · back to h₁ (9) · w₁, w₂, b₁ (8) · h₂ side (9) · update (10) · again (9) · repeat (8) · recap (6).
Script: code/make_backward_animation.py. Numbers: 4-36-backward-pass-animation-numbers.txt.
Contact sheet: 4-36-backward-pass-animation-contact-sheet.png. Storyboard: 4-36-backward-pass-animation-storyboard.png.

## Choices made (please confirm)
- Same network, inputs, weights and target as the forward-pass animation; α (step size) = 0.5.
- Every gradient is asserted in the script and checked against a numerical (finite-difference) derivative in nn_numbers.py.
- Rounding: the screen shows 4-decimal working. Where multiplying the rounded numbers would change the 4th decimal
  (δ₂ and the new value of c), the frame shows "≈" and the exact value, rather than a number that does not match the script.
- "Update" uses gradient descent from Lecture 10; "repeat" shows 60 steps (loss 0.0887 → 0.0062).
- Red is used for "current" (the step's blame arrows, gradients and changed weights), never for a correct final answer.
- Contact-sheet-first review skipped (he asked for everything in one go); the contact sheet is ready for review.

## His fix list
(empty: waiting for his review)
