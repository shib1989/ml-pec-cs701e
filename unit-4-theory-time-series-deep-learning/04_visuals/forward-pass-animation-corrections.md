# 4-36 forward-pass animation · corrections note
File: 4-36-forward-pass-animation.mp4 (1920×1080, 24 fps, H.264, no sound) · 75 s · 8 steps + 6 s recap.
Steps: inputs (8 s) · weights (8) · sum h₁ (9) · squash h₁ (9) · hidden 2 (9) · sum out (9) · output (8) · loss (9) · recap (6).
Script: code/make_forward_animation.py (modes numbers | check | storyboard | contact | video). Numbers: 4-36-forward-pass-animation-numbers.txt.
Contact sheet: 4-36-forward-pass-animation-contact-sheet.png. Storyboard of every step: 4-36-forward-pass-animation-storyboard.png.

## Choices made (please confirm)
- Rule from his ML override: one animation per critical algorithm, so L36 has two (forward and backward) with the same network.
- One example all through: rain network (example numbers): x₁ cloud 0.8, x₂ humidity 0.6, y = 1; weights 0.5, −0.3, 0.2, 0.4, biases 0.1, −0.1;
  v₁ 0.7, v₂ −0.5, c 0.2; sigmoid everywhere; loss ½(y − ŷ)². Same as Lecture 35's single neuron (h₁) and Lecture 36's slides and Python.
- His contact-sheet-first review step was skipped because he asked for all lectures and animations in one go; the contact sheet is ready for his review now.
- Smallest text 12 pt at 150 dpi = 25 px (footer); all teaching text is larger.
- Watermark made with PIL + SciPy (scikit-image not installed).

## His fix list
(empty: waiting for his review)
