# 2-17 Lagrange multiplier animation: corrections note

File: 2-17-lagrange-multiplier-animation.mp4 (1920×1080, 24 fps, H.264, no sound, 100 s: 11 steps + 5 s recap).
Script: code/make_lagrange_animation_b.py (modes numbers | check | contact | cover | storyboard | video), base code/anim_base_b.py.
Numbers: 2-17-lagrange-multiplier-animation-numbers.txt. Contact sheet: 2-17-lagrange-multiplier-animation-contact-sheet.png.
Storyboard (all 12 scenes): 2-17-lagrange-multiplier-animation-storyboard.png. Cover frame for the deck: 2-17-lagrange-multiplier-animation-cover.png.

One example all through: three real iris flowers (rows 10, 54, 5 of the file), sepal length and width (cm):
A = (4.9, 3.1) setosa (y = −1), B = (5.5, 2.3) versicolor (y = +1), C = (5.0, 3.6) setosa (y = −1).
Steps: 3 flowers · Rules · Add A + B · w-plane · Grow · Touch · Arrows · λ = 2 · α values · w from α · Street · recap.
Key numbers: adding the rules of A and B gives 0.6 w₁ − 0.8 w₂ ≥ 2 (b cancels); circles of ½‖w‖² grow and touch the line
at w* = (1.2, −1.6), ½‖w‖² = 2; ∇f = (1.2, −1.6), ∇g = (0.6, −0.8), so λ = 2; α = 2 for A and B, α = 0 for C (f(C) = −1.68);
w = 2·(5.5, 2.3) − 2·(4.9, 3.1) = (1.2, −1.6); b = −1.92; street width 2 ÷ ‖w‖ = 1.0 cm.
scikit-learn SVC(kernel="linear", C=1e6) on the same 3 flowers gives dual_coef_ = (−2, 2), coef_ = (1.2, −1.6),
intercept_ = −1.92, support_ = A and B only (asserted in the script).

## Checks done
- [x] every number recomputed by the script and asserted against scikit-learn and numbers_b.json
- [x] one example (3 flowers), one colour code (navy = setosa / bowl, amber = versicolor / rule arrow, red = current, rule line, α > 0)
- [x] smallest text 12 pt at 150 dpi = 25 px (check mode); 11 steps of 8–9 s; recap 5 s
- [x] full MP4 decoded with ffmpeg without errors; frames at 30 s, 66 s and 92 s looked at

## Choices made without asking (please confirm)
- Rendered without waiting for your OK on the contact sheet (you asked for the v2 set to be built in one go).
- The warm-up example (minimise x² + y² on x + y = 2, λ = 2) is on two slides, not in the video, so the video keeps
  one example (the 3 flowers). The same picture idea (contour touches the line, parallel arrows) is used in both.
- Steps 4–8 show the plane of the weights (w₁, w₂) instead of the flowers: this is where the Lagrange picture lives.
  Steps 9–11 go back to the flowers. Say "now we look at the weights, not the flowers" at step 4.
- The two parallel arrows are drawn side by side (a small sideways shift) and at 45 % length so both stay visible.
- The step bar shows "1 3 flowers" (step number, then the name "3 flowers"). If it reads badly, rename it to "Flowers" and re-render.

## Your fix list
(none yet)
