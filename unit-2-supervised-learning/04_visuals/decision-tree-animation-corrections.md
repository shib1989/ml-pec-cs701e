# 2-13 decision tree (ID3) animation: corrections note

File: 2-13-decision-tree-animation.mp4 (1920×1080, 24 fps, H.264, no sound, 85 s: 10 steps + 5 s recap).
Script: code/make_tree_animation_a.py (modes numbers | check | contact | cover | storyboard | video), base code/anim_base_a.py.
Numbers: 2-13-decision-tree-animation-numbers.txt. Contact sheet: 2-13-decision-tree-animation-contact-sheet.png.
Storyboard (all 11 scenes): 2-13-decision-tree-animation-storyboard.png.

One example all through: the 14-day play-tennis table, Mitchell (1997) Table 3.2 (a teaching example, said on screen).
Steps: Table · Mixing · Gain · Compare · Split · Sunny · Leaves · Rain · Done · Predict · recap.
Key numbers: H(root) = 0.940; IG Outlook 0.247, Humidity 0.152, Wind 0.048, Temperature 0.029; inside Sunny
H = 0.971, IG Humidity 0.971; inside Rain IG Wind 0.971; new day (Sunny, Cool, High, Strong) → No.

## Checks done
- [x] every number recomputed by the script and asserted against numbers_a.json (the slides use the same file)
- [x] one table, one tree layout, one colour code (navy = Yes / question, grey = No, red = current step only)
- [x] no later lecture's rule used (Gini and pruning are left to Lecture 14)
- [x] smallest text 12 pt at 150 dpi = 25 px (check mode)
- [x] recap frame present (5 s)
- [x] full MP4 decoded with ffmpeg without errors; three frames looked at

## Choices made without asking (please confirm)
- Rendered without waiting for your OK on the contact sheet, because you asked for everything to be built overnight.
- Leaves show (Yes count / No count), e.g. "No (0/3)", as in the L13 definition picture.

## Your fix list
(none yet)
