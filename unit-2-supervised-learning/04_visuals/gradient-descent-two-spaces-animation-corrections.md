# 2-10 gradient descent in two spaces (v2): corrections note

File: 2-10-gradient-descent-two-spaces-animation.mp4 (1920×1080, 24 fps, H.264, no sound, 94 s: 11 steps + 5 s recap).
Script: code/make_gd2_animation_a.py (modes numbers | check | contact | cover | storyboard | video), base code/anim_base_a.py.
Numbers: 2-10-gradient-descent-two-spaces-animation-numbers.txt. Contact sheet: ...-contact-sheet.png. Storyboard: ...-storyboard.png.
It replaces the old video on the L10 video slide. The old video (2-10-gradient-descent-animation.mp4) is kept in this folder.

Left: weight space (θ₀ = height of the line at BMI 27.5, θ₁ = slope); each dot is one line; rings = equal cost J (MSE).
Right: data space; the six real patients and the same line. Both move together; the cost strip under both shows step, θ and J.
Same example as L9/L10: six real diabetes patients, x = BMI − 27.5, start θ = (0, 0), α = 0.02.
Steps: Views · Line = dot (L9's three lines: J 3,400.6, 1,006.1, 120.2) · Rings · Start (J 32,130.8) · Slopes (−339.0, −586.03) ·
Step 1 (6.78, 11.72; J 26,605.2) · Repeat (to step 25) · Bottom (step 200, J 120.2) · Exact (169.50, 11.195) ·
α too big (0.04: zig-zag, J 119,856.9 at step 20, 714,462.3 at step 30) · α too small (0.002: J 22,713.6 at step 30 vs 2,601.1) · recap.

## Checks done
- [x] every number recomputed by the script and asserted against numbers_a.json (same file as the slides)
- [x] one example, one grid of axes, one colour code (navy = data, rings and final line; red = current dot, line and errors)
- [x] no later lecture's rule used (normal equation is taught in L10 itself)
- [x] smallest text 12 pt at 150 dpi = 25 px (check mode)
- [x] recap frame present (5 s)
- [x] full MP4 decoded with ffmpeg without errors (2,256 frames); frames at 20 s, 50 s, 80 s looked at

## Choices made without asking (please confirm)
- Rendered without waiting for your OK on the contact sheet (you asked for the v2 folder to be built in one go).
- Centred x is kept (as in the L10 deck), so the first step fixes the slope almost at once and the dot then slides right.
  That makes the path an "L" shape. If you prefer a curved path, I can use a smaller α, but then the hand-worked step changes.
- The step-size scenes use 30 steps (α = 0.04 and 0.002) so the numbers match the learning-rate figure in the deck.

## Your fix list
(none yet)
