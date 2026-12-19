# 3-25 PCA animation · corrections note

File: 3-25-pca-animation.mp4 (88 s, 1920×1080, 24 fps, H.264, no sound). Script: code/make_pca_animation.py
(modes: numbers | check | contact | cover | storyboard | video). Numbers: 3-25-pca-animation-numbers.txt.
Contact sheet: 3-25-pca-animation-contact-sheet.png. Storyboard (all 11 frames): 3-25-pca-animation-storyboard.png.
Interactive: 3-25-pca-interactive.html (JS checked against numpy for 30°, 45°, 135°: 3-25-pca-interactive-check.txt).

Example: 6 real iris flowers (rows 80, 82, 84, 99, 123, 145), x = (sepal length, petal length).
10 steps + 5 s recap: data, centre, scale (σ divides by n), covariance r = 0.803, try lines (spread = 1 + r sin 2θ),
long axis u₁ = (0.707, 0.707), λ = 1.803 / 0.197, rotate, drop the short axis, 1-D shadow, kept 90.1%.

Choices made without asking (please confirm or send fixes):
- Two columns only (sepal length, petal length), so every step can be checked by hand; the 3-D → 2-D version was not made.
- Full video rendered after checking the contact sheet myself (you asked for the overnight build).

Your fixes: (none yet)
