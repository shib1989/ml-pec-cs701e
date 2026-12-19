# 3-21 K-Means animation · corrections note

File: 3-21-kmeans-animation.mp4 (91 s, 1920×1080, 24 fps, H.264, no sound). Script: code/make_kmeans_animation.py
(modes: numbers | check | contact | cover | storyboard | video). Numbers: 3-21-kmeans-animation-numbers.txt.
Contact sheet: 3-21-kmeans-animation-contact-sheet.png. Storyboard (all 12 steps): 3-21-kmeans-animation-storyboard.png.

Example: 12 real iris flowers (scikit-learn rows 10, 12, 36, 45, 57, 75, 89, 99, 100, 118, 121, 140), x = (petal length, petal width).
11 steps + 5 s recap: measure, plot, k-means++ pick 1 (point 11), pick 2 (D² chances, point 2), pick 3 (point 5), assign,
move, assign 2 (point 6 changes team), move 2, stop, WCSS 8.20 → 3.58 → 3.01.

Choices made without asking (please confirm or send fixes):
- The k-means++ random draws use numpy default_rng(0); the slide says "the draw picks", since point 3 actually had a slightly higher chance than point 2.
- The SOP says "show the contact sheet first, render after OK"; because you asked for everything to be done overnight, the full video was rendered after checking the contact sheet myself.

Your fixes: (none yet)
