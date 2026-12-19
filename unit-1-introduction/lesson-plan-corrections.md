# Unit 1 · Introduction · lesson-plan corrections and points to confirm

Decks: 02_slides/lecture-01 … lecture-08 (.pptx with speaker notes, and .pdf). Each item: what the session plan
says, what the deck does, and what you should confirm.

## Differences from the session plan
1. **Lecture 8 dataset.** Plan: "Boston housing". Deck: Iris (classification with KNN). Reason: the Boston dataset was
   removed from scikit-learn (version 1.2) because one of its columns was built on a racial assumption (an ethics
   problem). Iris keeps the lecture fully runnable offline. If you want a regression example in Lecture 8, the
   diabetes data (used in Lecture 3) is the closest bundled swap.
2. **Syllabus file.** The Drive file "Machine_Learninig_CSE_7th_Syllabus.pdf" is the MAKAUT B.Tech IT syllabus
   (PEC-IT701D). The decks follow your session plan for PEC-CS701E. Please confirm.
3. **Lecture 1, ML types.** Plan: "ML types". Deck: supervised, unsupervised, reinforcement. Reinforcement learning is
   only named (one picture, one card); it has no later lecture in the session plan. Please confirm this is enough.
4. **Lecture 3, how the line is found.** The deck uses a ready-made best line (np.polyfit) and only reads it. How a and
   b are found (least squares, gradient descent) is left to Lectures 9–10, as in the plan.
5. **Lecture 4.** K-Means and PCA are shown as previews (one picture each, named with their later lecture numbers:
   21 and 25). Density estimation is shown with a histogram only (no kernel density formula).
6. **Lecture 5.** The plan's "train-test split" uses the breast cancer data (569 patients, 80/20, stratified). The
   bias–variance dartboard is a picture, not data; the formal bias–variance formula stays in Lecture 32.
   Note: 569 × 0.8 = 455.2; scikit-learn rounds the test part up, so the split is 455 train / 114 test.
7. **Lecture 6.** Version space is taught with a tiny "umbrella" example (2 yes/no inputs → 16 rules → 2 left), not
   with Mitchell's Find-S / Candidate-Elimination algorithms (not named in the plan). Please confirm.
8. **Lecture 7.** Inductive bias of KNN, trees and linear models is shown on iris sepal features (overlapping, so all
   three score 67–78%); two generated examples (diagonal, ring) show where each bias fails. "No free lunch" is named
   only in the speaker notes.
9. **"Where this is used today"** (one per unit): Lecture 8, the scikit-learn paper (Pedregosa et al., JMLR 2011).
10. **Animations.** The ML animations plan has no animation for Unit 1, so none was made. The unit's interactive is
    04_visuals/1-5-overfit-underfit-interactive.html (Lecture 5; JS maths checked against Python for degrees 1, 3, 12:
    identical to 4 decimals).

## Chapter numbers written from memory (please check)
- Mitchell 1997: Ch. 1, §1.1 (T-E-P definition), Ch. 2 (version spaces), §2.7 (inductive bias), §3.6 (bias of tree learning)
- Murphy 2012: Ch. 1, §1.2 (supervised), §1.3 (unsupervised), §1.4 (basic concepts: overfitting, model selection)
- ESL 2nd ed.: Ch. 2 (overview of supervised learning), Ch. 7 (model assessment and selection)
- Bishop 2006: §1.1 (polynomial curve fitting), Ch. 9 (K-Means / mixtures), Ch. 12 (PCA)
- Géron 3rd ed.: Ch. 1 (the ML landscape), Ch. 2 (end-to-end project), Ch. 3 (classification), Ch. 4 (training models, learning curves)
- Chopra (Khanna, 2018): Ch. 1 and Ch. 2. **I could not check this book's contents; please replace with the right chapters.**

## Choices made without asking (change if you prefer)
- Hooks: spam SMS (L1), rohu or katla at the fish market (L2), how late is the Bandel local (L3), six friends' data
  packs (L4), a leaked exam paper (L5), the canteen menu (L6), a new student sitting with cricket fans (L7),
  "six steps" (L8). All are described in words; no photos.
- Every made-up number is marked "example" on its slide (SMS, GB data, curves, umbrella, ring, diagonal).
- MCQ answers (with a navy ring and "Answer: X" that appear on click; also in the notes):
  L1 B D A · L2 C A D · L3 A C B · L4 D B C · L5 B A D · L6 C D A · L7 A B D · L8 D C B (all four letters used).
- Lectures 6, 7 and 8 have 22 slides (the minimum of the 22–27 range); Lectures 1–5 have 23–25.

## v2 changes (19 Dec)
Asked for: overfitting, underfitting and "just fit" need visuals; emphasis on bias and variance.
1. **L5, three fits.** The picture now puts plain names on top (UNDERFIT / JUST FIT / OVERFIT) and draws the train and test miss of
   each fit as two bars under it (degree 1: 0.33 / 0.64; degree 3: 0.11 / 0.20; degree 12: 0.02 / 8.91, off the scale).
   The same example curve (y = sin(2πx) + noise, 15 + 15 points) as the interactive, so the numbers match it.
2. **L5, new U-curve picture** (1-5-u-curve.png): training and test miss for degrees 1 to 12 with the three zones named; the lowest
   test miss is at degree 7 (0.173). Degrees 10 to 12 (2.1, 7.2, 8.9) are shown as arrows off the top so the U stays readable.
3. **L5, dartboard** redrawn in plain words ("on target, steady", "on target on average, but scattered", "steady, but off target",
   "off target and scattered") with the formal names small, the centre of the darts marked ×, and two numbers per board
   (aim off = bias, spread = variance), computed by the script. Still a picture, not data, and the slide says so.
4. Cards renamed "Underfit, just fit, overfit"; 3 things item 2 now "Under, just, over: test miss is a U". The L5 interactive is unchanged.
   26 slides (was 25). MCQ letters unchanged: B A D. Lecture 32 now has a bias–variance animation; the L5 notes point to it.
