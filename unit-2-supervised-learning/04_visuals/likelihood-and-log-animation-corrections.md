# 2-11 likelihood and log (v2): corrections note

File: 2-11-likelihood-and-log-animation.mp4 (1920×1080, 24 fps, H.264, no sound, 90 s: 10 steps + 5 s recap).
Script: code/make_lik_animation_a.py (modes numbers | check | contact | cover | storyboard | video), base code/anim_base_a.py.
Numbers: 2-11-likelihood-and-log-animation-numbers.txt. Contact sheet: ...-contact-sheet.png. Storyboard: ...-storyboard.png.

One example all through: 10 real tumours from the breast cancer data (rows 53, 22, 371, 467, 131, 232, 526, 56, 439, 79;
picked with random seed 6): 4 malignant, 6 benign. Model: each tumour is malignant with chance p (one number, like a coin).
Steps: Data (fixed) · Guess p = 0.2 · Multiply (0.2⁴ × 0.8⁶ = 0.000419) · Slide p (curve builds) · Peak (p = 0.4, L = 0.001194) ·
Too tiny (10/50/100/569 tumours: 4/20/35/163 zeros; float32 gives 0.0 after 135 tumours) · Log (4 × −0.916 + 6 × −0.511 = −6.73) ·
Same peak · Flip (−log L is a bowl) · Log loss (6.730 ÷ 10 = 0.673) · recap.
Words used exactly as in L11 and L19: probability (parameter fixed, data varies), likelihood (data fixed, parameter varies),
PDF (a height, not a chance).

## Checks done
- [x] every number recomputed by the script and asserted against numbers_a.json (same file as the slides)
- [x] one example (the same 10 tumours) all the way; M chips navy, B chips light grey; red = current value and the log row
- [x] no later lecture's rule used (gradient descent is L10; logistic regression's sigmoid is earlier in L11)
- [x] smallest text 12 pt at 150 dpi = 25 px (check mode)
- [x] recap frame present (5 s)
- [x] full MP4 decoded with ffmpeg without errors; three frames looked at

## Choices made without asking (please confirm)
- Rendered without waiting for your OK on the contact sheet.
- The video uses a one-number "coin" model so the likelihood curve can be drawn; the last step links it to logistic
  regression (each tumour gets its own p from the S-curve; same log-loss formula).
- The underflow step shows the real tumour data (float32 zero after 135 tumours). The deck slide adds a second real test:
  1,000 digit images multiplied in float64 give 0.0.

## Your fix list
(none yet)
