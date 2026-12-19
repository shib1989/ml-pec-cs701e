# Machine Learning Unit 2: lesson-plan corrections used in the decks

Lectures 9–14 and 15–20 were built side by side; both lists are kept below.

## Unit 2 (Lectures 9–14): where the decks differ from the session plan, and what to confirm

Unit 2, Lectures 9–14 (ILO 2.1–2.6, CO2). Source: ML_Session_Plan_PEC-CS701E.docx (lecture list in
../session-plan-lectures.md). Decks: 02_slides/lecture-09 … lecture-14 (.pptx and .pdf).

## Lecture by lecture
- **L9 Linear regression (ILO 2.1).** Plan: model, hypothesis, MSE. Deck: all three. The hypothesis is shown as
  h(x) = θᵀx on the "Many features" slide. Data: scikit-learn diabetes (BMI → disease progression), 6 real patients
  for the hand work and all 442 for Python. If any lesson note names Boston housing, we do not use it: it was removed
  from scikit-learn because of an ethics problem with one of its columns.
- **L10 Gradient descent (ILO 2.2).** Plan: gradient descent, normal equation, Python. Deck: all three.
  Added: one slide that measures BMI from the middle (x = BMI − 27.5, "centring"). It makes the hand-worked step
  small and the bowl round. Please confirm you are happy to teach this small step.
  The failure case is the learning rate (too small crawls, too big explodes).
- **L11 Logistic regression (ILO 2.3).** Plan: sigmoid, decision boundary, log loss. Deck: all three, on the breast
  cancer data (569 real tumours). The log-loss example uses three tumours with example labels (benign, malignant,
  malignant); the slide says so. The ring failure uses 60 made-up points; the slide says so.
- **L12 Logistic regression in Python (ILO 2.4).** Plan: Python, L1/L2, one-vs-rest. Deck: all three, plus the penalty
  C and the Unit 2 interactive (C slider). One-vs-rest is shown on iris petals.
  - The Python slide sets the penalty with the two knobs C and l1_ratio (l1_ratio = 0 is L2, 1 is L1). You checked
    scikit-learn 1.9.1, which has these knobs. On a version older than 1.8, l1_ratio is ignored unless
    penalty="elasticnet", so there write `penalty="l1"` / `penalty="l2"` instead (the speaker notes say this).
  - The Unit 2 "Where this is used today" slide is here: Google's ad-click model was logistic regression with an
    L1-style penalty (McMahan et al., "Ad Click Prediction: a View from the Trenches", KDD 2013).
  - Failure case: C = 0.001 with L1 sets all 30 weights to 0; the model calls every tumour benign (62.9%).
- **L13 Decision trees, ID3 (ILO 2.5).** Plan: entropy, information gain, ID3 on the tennis data. Deck: all three.
  The table is Mitchell (1997) Table 3.2, a 14-row teaching example; every slide that shows it says so.
  Failure case: a Day (ID) column wins with gain 0.940. Gain ratio (C4.5) is named once as a fix, not taught.
- **L14 Decision trees, CART (ILO 2.6).** Plan: Gini, CART, pruning (ccp_alpha). Deck: Gini on the tennis table,
  CART yes/no splits, then max_depth, min_samples_leaf and ccp_alpha on the breast cancer data, with plot_tree.
  The staircase failure uses 200 made-up points; the slide says so. Bridge goes to Lecture 15 (KNN).

## Animations (his ML rule: one per critical algorithm)
- 2-10-gradient-descent-animation.mp4 (84 s, 10 steps + 5 s recap) — same six patients and numbers as L9/L10.
- 2-13-decision-tree-animation.mp4 (85 s, 10 steps + 5 s recap) — same tennis table and numbers as L13.
- Each has a numbers .txt file, a 6-frame contact sheet, a cover frame and a corrections note in 04_visuals.
- Your SOP says to show the contact sheet first and render only after your OK. You asked for all lectures and
  animations to be built while you were away, so both videos are already rendered. Any fix list you send goes into
  the animation's corrections note and I re-render.

## Colours
- Tennis "No" is grey, "Yes" navy (red is kept for "current" and "wrong").
- Malignant tumours are drawn in red (as a danger class) on the L11/L12 pictures and the interactive. If you want
  red only for "current/wrong", I will switch malignant to grey.

## MCQ answers (shuffled)
L9 A, C, B · L10 B, A, C · L11 D, A, B · L12 C, A, D · L13 D, A, B · L14 A, B, C (all of A–D used).

## Hooks (local, please confirm they suit your class)
L9 delivery-app time estimate (Swiggy/Zomato, we do not claim their method) · L10 walking down Tiger Hill in fog ·
L11 a weather app's "70% rain" · L12 cricket selectors pick 15 · L13 the twenty-questions game · L14 pruning a mango tree.

## Chapter numbers written from memory (please check)
- Hastie, Tibshirani & Friedman, ESL 2nd ed.: Ch. 3 (linear regression), Sec. 3.2 (least squares), Sec. 3.4
  (shrinkage: ridge, lasso), Sec. 4.4 (logistic regression), Sec. 9.2 (trees).
- Murphy (2012): Ch. 7 (linear regression), Ch. 8 (logistic regression), Ch. 13 (sparse linear models), Sec. 16.2 (CART).
- Géron, 3rd ed.: Ch. 4 (training models: gradient descent, ridge/lasso, logistic), Ch. 6 (decision trees).
- Bishop (2006): Sec. 4.3 (probabilistic discriminative models / logistic regression).
- Goodfellow et al. (2016): Sec. 4.3 (gradient-based optimisation).
- Mitchell (1997): Ch. 3 (decision tree learning), Table 3.2 (play tennis).
- Chopra (2018): no chapter number given ("regression chapter"); please add it.

## Unit 2 (Lectures 15–20): where the decks differ from the session plan, and what to confirm

Unit 2, Lectures 15–20 (ILO 2.7–2.12, CO2). Source: ML_Session_Plan_PEC-CS701E.docx (lecture list in
../session-plan-lectures.md). Decks: 02_slides/lecture-15 … lecture-20 (.pptx and .pdf).

## Lecture by lecture
- **L15 KNN (ILO 2.7).** Plan: algorithm, distance metrics, choosing k. Deck: all three. Euclidean, Manhattan,
  Minkowski (p = 1, 2, 3, ∞) on one real pair of iris flowers; boundary shape for k = 1, 15, 75.
  Choosing k uses the held-out split of Lecture 5 (train 105, hold out 45); cross-validation (Lecture 43) is only named.
  Failure case: even k ties (k = 2 on our flower gives 1 : 1, and scikit-learn picks versicolor, the wrong one),
  too big k (k = 101: 0.622), slow answers.
- **L16 KNN in practice (ILO 2.8).** Plan: curse of dimensionality, weighted KNN, scaling, Python. Deck: all four.
  Curse shown with 1,000 random points (nearest/farthest ratio 135.62 in 2-D, 1.11 in 1,000-D). Weighted KNN fixes
  Lecture 15's k = 3 mistake. Scaling on 178 real wines (accuracy 0.722 raw → 0.963 scaled). Failure: useless random
  columns (1.000 → 0.533); also data leakage when the scaler sees test data. PCA (Lecture 25) only named.
- **L17 SVM, hard margin (ILO 2.9).** Plan: maximum margin, support vectors, hard margin. Deck: all three, on the 100
  real setosa and versicolor flowers (sepal length and width). w, b, y_i and ‖w‖ are defined before use.
  Failure: versicolor vs virginica overlap (best line 73 % right), which leads to Lecture 18.
- **L18 SVM, soft margin and kernels (ILO 2.10).** Plan: soft margin, C, kernel trick, RBF, Python. Deck: all five.
  Soft margin on the same 100 flowers (C = 1000, 10, 1, 0.1); slack ξ worked by hand; kernel trick with the
  degree-2 polynomial kernel worked by hand; RBF values; Python on make_circles (generated rings).
  Failure: γ too big on the breast cancer data (test 0.953 at γ = 0.01, 0.626 at γ = 10).
  GridSearchCV (Lecture 44) is only named.
- **L19 Bayesian learning (ILO 2.11).** Plan: Bayes' theorem, MAP, prior/likelihood/posterior. Deck: all of them.
  Local worked example: a commuter's 60-day notebook for the 8:10 local (example numbers, labelled on every slide).
  Surprise / failure: a UPI fraud alarm (example numbers): P(fraud | alarm) = 1.9 %. Python on real iris counts.
- **L20 Naive Bayes (ILO 2.12).** Plan: Gaussian, Multinomial, text classification. Deck: all three.
  Gaussian NB by hand on the same new iris flower as Lecture 15. Multinomial NB by hand on 6 example SMS
  (made up for class, labelled as such). Real data for Python: GaussianNB on 178 real wines (0.963).
  scikit-learn has no bundled text dataset (20 Newsgroups needs a download), so the text Python slide runs on the same
  6 example SMS. MultinomialNB on real count data is shown with the digits dataset (0.896). Failure: one zero count
  without +1 smoothing. Bridge goes to Unit 3, Lecture 21 (K-Means).

## Animations (his ML rule: one per critical algorithm)
- 2-15-knn-animation.mp4 (86 s, 10 steps + 5 s recap) — same 12 flowers and numbers as L15 (and L16's weighted vote).
- 2-17-svm-animation.mp4 (86 s, 10 steps + 5 s recap) — same 100 flowers and numbers as L17 and L18.
- Each has a numbers .txt file, a 6-frame contact sheet, a cover frame and a corrections note in 04_visuals.
- Your SOP says to show the contact sheet first and render only after your OK. You asked for everything to be built
  while you were away, so both videos are already rendered. Any fix list goes into the corrections note; I re-render.

## Things to confirm
- Colours: the second class (virginica in KNN, versicolor in SVM) is amber, so red stays for "current" and "wrong".
  Spam SMS lines are red on the L20 table ("rejected" messages).
- MCQ answer boxes: each MCQ slide has a navy "Answer: X" box that appears on click in PowerPoint. The PDF shows
  it (a PDF cannot hide it). If you share PDFs with students before class, tell me and I will make a no-answer PDF.
- Hooks: L15 hostel roommates (Mohun Bagan / East Bengal) · L16 two mobile recharge plans (example prices) ·
  L17 road divider on GT Road · L18 sugar in chai · L19 rain and the 8:10 local from Chinsurah · L20 a spam SMS.
- Hand-worked numbers use 2-decimal values, so a few differ slightly from full precision; the slide or notes say so:
  SVM f(4.5, 2.3) = −0.98 (exactly −1); new flower f = −4.66 (−4.69); Gaussian height 0.44 (0.438).
- scikit-learn here is 1.10.0. All Python slides run on it without warnings and use only long-stable calls
  (KNeighborsClassifier, StandardScaler, SVC, GaussianNB, MultinomialNB, CountVectorizer).

## MCQ answers (shuffled)
L15 B, D, A · L16 C, A, D · L17 A, C, B · L18 D, B, C · L19 B, A, D · L20 C, D, A (all of A–D used).

## Chapter numbers written from memory (please check)
- Murphy (2012): Sec. 1.4.2 (KNN), Sec. 1.4.3 (curse of dimensionality), Sec. 2.2 (probability rules), Sec. 3.5
  (naive Bayes classifiers), Sec. 5.2 (MAP estimation), Sec. 14.2 (kernels), Sec. 14.5 (SVMs).
- Hastie, Tibshirani & Friedman, ESL 2nd ed.: Sec. 2.5 (local methods in high dimensions), Sec. 4.5.2 (optimal
  separating hyperplanes), Sec. 6.6.3 (naive Bayes), Sec. 12.2 (support vector classifier), Sec. 12.3 (SVMs and kernels),
  Sec. 13.3 (k-nearest neighbours).
- Bishop (2006): Sec. 1.2 (probability theory), Ch. 6 (kernel methods), Sec. 7.1 and 7.1.1 (maximum margin, overlapping classes).
- Mitchell (1997): Sec. 6.2 (Bayes theorem), 6.3 (MAP), 6.9 (naive Bayes), 6.10 (text example), Sec. 8.2 and 8.2.1 (KNN, distance-weighted).
- Géron, 3rd ed.: Ch. 5 (SVMs).
- scikit-learn user guide section numbers (1.6 Nearest Neighbors, 1.9 Naive Bayes, 6.3 Preprocessing data) change between versions.
- Chopra (2018) is not cited in these six decks (no chapter numbers known); add it if you want it on Read more.

## v2 changes (19 Dec), Lectures 15–20
What changed, in plain words. Every new number comes from make_numbers_b.py (now runs about 1 minute) and is checked there.
- L15 (27 slides, MCQ B D A): new slide "It fails here": KNN must measure every stored point, so with 100,000 points it
  needs about 200 ms for 1,000 answers where a decision tree needs under 1 ms. Synthetic data (make_classification),
  timed on one CPU core of this computer, so the milliseconds change a little each run. The slide is honest that KNN
  was more accurate here (0.961 against 0.912).
- L16 (23 slides, MCQ C A D): the "useless columns" picture now compares KNN with a decision tree on the same split:
  KNN 1.000 → 0.533, tree 0.978 → 0.956 with 200 random columns ("use this instead").
- L17 (27 slides, MCQ D C B): the Lagrange multiplier, seen and calculated. A picture (contours of x² + y² touch the
  line x + y = 2; parallel gradients; λ = 2), the same worked by hand, the NEW video on 3 real flowers, a hand-worked
  tiny SVM (α = 2, 2, 0; w = (1.2, −1.6); b = −1.92; width 1.0 cm) checked with scikit-learn, and a picture of the
  100 flowers where only the 4 support vectors get α > 0 (15.44, 18.36, 17.33, 16.48). The Python slide now prints
  dual_coef_ and rebuilds w from the αs. To make room: the old SVM contact-sheet slide, "Check a support vector by hand",
  and the two slides "street width" and "training problem" were merged into one. The old SVM video stays.
  MCQ 1 now asks which flowers get α > 0.
- L18 (26 slides, MCQ D A C): SVM's two error types. Slack ξ = max(0, 1 − y·f(x)) on three real flowers (ξ = 0,
  0.45, 1.76), a picture of all 100 versicolor/virginica flowers (petal sizes, C = 1) coloured by case: 77 outside,
  18 inside the street (margin violation), 5 on the wrong side (misclassified); a table for C = 0.1, 1, 10 (the
  wrong-side count stays 5); and "loss is not error": hinge loss 0.136 against 0-1 error 0.05. MCQ 2 now asks the case
  for y·f(x) = −0.5. Note: this part uses petal length and width (the sepal pair overlaps too much to read).
- L19 (27 slides, MCQ B A D): PDF, probability and likelihood with the same three words as Lecture 11, on the 50 real
  virginica petal lengths (PDF height 0.438 at 5.0 cm; area 0.638 between 5.0 and 6.0 cm); likelihood by hand for 3
  flowers and two means; likelihood and log-likelihood curves with the same peak (5.55 cm); product of 50 heights
  2.06 × 10⁻¹⁸, sum of logs −40.7, 1,000 such heights give 0.0 in the computer. MAP with logs (log prior + log
  likelihood). New "It fails here" slide: exact Bayes by counting on breast cancer yes/no clues falls to 0.702 with 30
  clues (only 25 of 171 test patterns seen) while Naive Bayes keeps 0.901. The "Bayes words in ML" slide was cut
  (its words are now in the notes). MCQ 1 now asks which one is a probability.
- L20 (27 slides, MCQ C D B): "Which model when", all real experiments: Naive Bayes beats logistic regression with 10
  digits (0.622 vs 0.556) and loses with 1,257 (0.896 vs 0.972); a 6 × 6 table of models and data sets (5-fold
  cross-validation, previewed as Lecture 43); the neural network (MLP) gains most as data grows (0.721 → 0.970); and a
  one-picture summary map. MCQ 3 now asks which model for 200 mostly useless columns that must be explained.
- Letters across Lectures 15–20 still use A, B, C and D.

Please confirm:
- MLP (scikit-learn MLPClassifier) appears in L20 as a preview of Lectures 35–39 ("deep learning"); deep learning itself
  is not taught there. AlexNet (Krizhevsky, Sutskever & Hinton, 2012) is named once as the well-known large-data result.
- Two moons in the L20 table is synthetic (make_moons); every slide that shows it says so.
- In L20 the SVM is not the winner on two moons (KNN 0.980, SVM 0.970); the map says "curved border: SVM" because it is
  best on digits and close on moons. The numbers are shown as they came out.
- Chapter number written from memory (please check): Bishop PRML Appendix E (Lagrange multipliers), added to L17 Read more.


## v2 changes (19 Dec), Lectures 9–14
Your rework asks, as they land in Lectures 9–14. All numbers come from make_numbers_a.py (v2 section) and real runs here.
- **L9 (25 slides, MCQ A C B).** Loss vs error made very clear: a picture (error bars on the data, each error drawn as a
  square = its loss, one square with the average area = the cost) and two slides: "Error, loss, cost: three different things"
  and a worked table for the six patients (error, loss, sum 1,127, cost 187.8). Preview line: training loss (seen rows) vs
  test error (new rows), with real numbers in the notes (3,808.2 on 331 patients vs 4,181.4 on 111).
  New "It fails here → use this instead": tumour area against radius (real data; area grows like radius²). Typical miss on
  143 test tumours: straight line 48.5, decision tree 20.0, curve with radius² 11.9.
  MCQ 3 now asks which one number training makes small (the cost). The deck writes the error as ŷ − y (as L10 needs);
  some books write y − ŷ; the notes say the sign does not matter after squaring.
- **L10 (25 slides, MCQ B A C).** New video 2-10-gradient-descent-two-spaces-animation.mp4 (94 s, 11 steps): weight space
  and data space side by side, moving together, cost under both, ending at the exact answer, then α too big (0.04) and too
  small (0.002). It replaces the old video on the video slide; the old file is kept. New "It fails here": the same rule on
  raw (not centred) BMI explodes for α = 0.02 and 0.002 and is stuck at J = 745.8 for α = 0.001; use centring/scaling or the
  normal equation.
- **L11 (27 slides, MCQ D A B).** Likelihood hammered in: one picture with PDF (a height, not a chance), probability (an area:
  0.425 vs the real share 0.454) and likelihood (data fixed, μ slides); new video 2-11-likelihood-and-log-animation.mp4
  (90 s, 10 steps); two "why log" pictures (underflow: float32 gives 0.0 after 135 tumours; 1,000 real digit images give
  np.prod = 0.0 but a sum of logs of −2,302.5; same peak; −log L is a bowl; −log L ÷ n = log loss 0.673). Loss vs error for
  classes: 0-1 error vs log loss on five real tumours (error rate 0.4, log loss 0.757; all 569: 0.121 and 0.290).
  "It fails here" now uses real data: iris "versicolor or not?" (a middle band). Mean of 20 splits: logistic 57.6% (worse than
  always "no", 66.7%), tree 95.9%, curved SVM 94.8% (L18 preview). The ring picture (made-up points) is no longer used.
  To keep 27 slides, the "How it learns" card slide and the separate log-loss curve were merged into the new slides.
  MCQ 3 now asks why we take the log. L11 introduces "likelihood" and "PDF" because you asked for it here; the session plan
  names only sigmoid, boundary and log loss for L11. Please confirm.
- **L12 (25 slides, MCQ C A D).** Lasso vs Ridge visuals: diamond vs circle touching the cost rings (diabetes, BMI and blood
  pressure, scaled; L1 lands on (15.2, 0), L2 on (20.9, 13.5)), and weight paths for all 10 diabetes features as λ grows
  (at the marked λ lasso has 5 of 10 weights exactly 0, ridge 0 of 10). These use linear regression's Lasso and Ridge; the
  notes say λ = penalty strength and C = 1/λ for logistic regression. The "L1 or L2?" card slide was merged into the diamond
  slide. "It fails here": C = 0.001 (all weights 0, 62.9%, finds no cancer) → C = 0.1 (7 weights, 95.8%).
- **L13 (25 slides, MCQ D A B).** New "It fails here": one full tree on 20 random splits of the tumour data swings from 90.9%
  to 98.6% (5 different first questions); a random forest (preview of L28) averages 96.2% vs 94.0%, better in 15 of 20.
- **L14 (24 slides, MCQ A B C).** "It fails here" now pairs the synthetic staircase (labelled synthetic) with real data: pruned
  tree 93.2% vs logistic regression 97.6% over 20 splits; the line wins 20 of 20.
- MCQ letters across L9–L14: all of A–D used.
- New datasets in these decks: handwritten digits (L11, underflow test) and iris (L11 failure). Both bundled with scikit-learn.
- Please confirm: (1) teaching likelihood/PDF in L11; (2) the two new videos were rendered before your OK on the contact sheets;
  (3) the "radius ÷ 10" remark on the PDF picture (we do not name the unit of radius, because the data does not state it).
