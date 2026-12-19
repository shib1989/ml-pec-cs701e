# 2-10 gradient descent animation: corrections note

File: 2-10-gradient-descent-animation.mp4 (1920×1080, 24 fps, H.264, no sound, 84 s: 10 steps + 5 s recap).
Script: code/make_gd_animation_a.py (modes numbers | check | contact | cover | storyboard | video), base code/anim_base_a.py.
Numbers: 2-10-gradient-descent-animation-numbers.txt. Contact sheet: 2-10-gradient-descent-animation-contact-sheet.png.
Storyboard (all 11 scenes): 2-10-gradient-descent-animation-storyboard.png.

One example all through: six real diabetes patients (BMI → progression), x = BMI − 27.5, start θ = (0, 0), α = 0.02.
Steps: Data · Centre · Start · Errors · Slopes · Step · Repeat · Bowl · Cost falls · Bottom · recap.
Key numbers: J 32,130.8 → 26,605.2 after step 1 (slopes −339.0 and −586.03; θ = 6.78, 11.72) → 120.2 after 200 steps;
θ = (169.45, 11.195) vs exact (169.5, 11.195); in BMI units ŷ = −138.37 + 11.195 × BMI.

## Checks done
- [x] every number recomputed by the script and asserted against numbers_a.json (the slides use the same file)
- [x] one example, one plot, one colour code (navy = data and final line, red = current line and errors)
- [x] no later lecture's rule used (normal equation named on the last step; it is taught in the same lecture)
- [x] smallest text 12 pt at 150 dpi = 25 px (check mode)
- [x] recap frame present (5 s)
- [x] full MP4 decoded with ffmpeg without errors; frames at 20 s, 45 s, 70 s looked at

## Choices made without asking (please confirm)
- Rendered without waiting for your OK on the contact sheet, because you asked for everything to be built overnight.
- The "Centre" step (x = BMI − 27.5) is an added teaching step; it keeps the numbers small and the bowl round.

## Your fix list
(none yet)
