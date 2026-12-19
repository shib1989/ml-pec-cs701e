# Unit 5 (Lectures 40–46) · where the decks differ from the session plan, and what to confirm

Source: ML_Session_Plan_PEC-CS701E.docx (ILO 5.1–5.7, CO5). Seven decks, one per lecture, 23–24 slides each.

## Content choices
1. L40 Online learning. Plan: incremental SGD, streams, concept drift. Deck: same. Concept drift is SIMULATED on the real
   digits (the question changes from "digit ≥ 5?" to "digit even?" at batch 14); the slide says so. Please confirm this is fine.
2. L40 also shows batch vs mini-batch vs SGD paths (your SOP §6, Unit 5) on the real diabetes data, as a still picture, not an
   animation. If you want this as an animation, it can be made later.
3. L41 Distributed learning. Plan: data/model parallel, MapReduce, federated. Deck: same. Federated learning is a SIMULATION
   (5 "phones" = 5 parts of the digits set), said on the slide. The main flow is also saved as 04_visuals/5-41-mapreduce-flow.drawio.
   The data-parallel vs model-parallel picture (SOP §6) is a still diagram, not an animation.
4. L41 "Where this is used today": Google's Gboard keyboard (Hard et al., 2018). This is the one such slide for Unit 5.
5. L42 Metrics. The worked example uses only 2 of the 30 cancer measurements (mean texture, mean compactness), so the model
   makes real mistakes to count (TP 34, FP 17, FN 19, TN 73). With all 30 measurements AUC is 0.996 (shown on the ROC slide).
6. L42 imbalanced example: the real test set has 53 malignant of 143. For the "accuracy trap" slide we keep all 90 benign and only
   10 malignant test patients (rows dropped) to make 1 in 10. The slide says rows were dropped.
7. L43 Nested CV appears before tuning is taught (L44). The deck calls it a preview and keeps the tuning detail for L44.
8. L43 standard deviation divides by k (numpy's default); the L45 paired t-test divides by k − 1. Both are said in the notes.
9. L44 Bayesian optimisation: Optuna with TPE, 16 trials, seed 0, same budget as the 4 × 4 grid. Optuna's best setting
   (C ≈ 180, γ ≈ 0.0002) differs from the grid's (C = 10, γ = 0.01); both are good. The deck also says honestly that tuning
   gains little here (default 0.976 → tuned 0.981).
10. L45 Both tests from the plan are taught: paired t-test over 5 folds (p = 0.014) and McNemar on one test set (p = 0.221).
    The two disagree; the deck uses this as the failure case ("too few disagreements"). McNemar uses the continuity correction (−1).
11. L46 End-to-end pipeline + whole-course wrap-up (one picture of all 5 units, a project-steps picture, a Unit 5 table).
    The "Next lecture" slide says the end-semester exam and how to revise.
12. Leakage demo in L46 uses random numbers on purpose (the slide says so): leaky 0.87 vs honest 0.50.
13. Example numbers on hook slides are not statistics: "Durga Puja bhog for 5,000 people" and "10 cooks" (L41) are an example.

## Interactive
- 04_visuals/5-42-threshold-interactive.html (one file, no internet). JavaScript maths checked against Python for thresholds
  0.3, 0.5, 0.7: all counts and metrics match (04_visuals/5-42-threshold-interactive-check.txt). Its AUC reads 0.850 because
  the page stores scores rounded to 4 decimals; Python on the same stored scores also gives 0.850 (slides show 0.851).

## Please check (written from memory)
- Géron 3rd ed.: Ch. 2, 3, 4, 19. Murphy 1st ed.: Sec. 8.5, 5.7.2, 1.4.8. ESL 2nd ed.: Sec. 7.10, 7.10.2. Bishop 1st ed.: Sec. 3.1.3.
  Mitchell 1st ed.: Ch. 5.

## Please confirm
- Syllabus file in Drive is the B.Tech IT syllabus (PEC-IT701D); decks follow the PEC-CS701E session plan.
- Code slides for L42, L44 and L45 are dense (11–12 pt, 15 lines). They are readable on a projector but small; they could move to
  the notebook if you prefer bigger text.
- Unit 5 has no animation (the animation plan lists none for this unit). Say if you want the SGD-paths one.
- MCQ answer letters: L40 B D A · L41 C A D · L42 A C B · L43 D B C · L44 B A D · L45 C D A · L46 A B C (every letter used).


## v2 changes (19 Dec)
Scripts: 04_visuals/code/v2_numbers.py → v2_numbers.json, make_figs_v2.py → the new pictures listed below.
1. L40 (23 slides, same count): the three-paths slide is now a recall of Lecture 37 (5-40-gd-recall.png) with "watch the video from
   Lecture 37" in the subtitle and notes, and a strip that shows online learning = SGD on arriving rows. The video itself is not
   embedded here (it lives in Unit 4). The picture uses this unit's own diabetes paths; if the Lecture 37 video uses other numbers,
   the two may differ slightly.
2. L42 (26 slides): confusion-matrix visuals. New: four boxes with plain names and a rapid Covid test metaphor (5-42-cm-plain-names.png);
   "precision divides by a column, recall by a row" (5-42-precision-recall-divide.png); three matrices at t = 0.3, 0.5, 0.7
   (5-42-three-thresholds.png); loss vs error on three real malignant patients (log loss 0.03, 0.58, 1.2; errors
   0, 0, 1) and, on all 143 patients, error changes with t but log loss stays 0.488.
   The "Two questions" card slide was replaced by the plain-names picture; the two by-hand slides were merged into one.
   3 things now: four boxes / column vs row / loss vs metric. MCQ 1 is now "recall divides by which cells" (answer still A). MCQs ACB.
3. L43 (24): rare-class failure. Real breast cancer rows with malignant made rare (20 of 377, rows dropped). Plain shuffled 10-fold puts
   3, 2, 3, 1, 2, 3, 2, 1, 0, 3 malignant in the folds (one fold none); stratified puts 2 in each. Over 20 shuffles 16 of 200 plain folds had none.
4. L44 (24, same count): the "grid explodes" number slide is replaced by a real run: 4 knobs, 756 settings, 3,780 fits, 16.6 s,
   CV 0.943; random search 40 settings 0.8 s, CV 0.938; Optuna 40 trials 0.9 s, CV 0.936. Times are from our computer.
5. L45 (24): one split picks a winner by luck. KNN vs random forest over 50 splits: KNN "wins" 25, forest 17, ties 8;
   10-fold CV 0.965 vs 0.961, paired t = 0.69, p = 0.509 → no real difference.
6. L46 (27): "Which model when" in two pictures (label; number / groups / fewer columns), an evidence table (8 rows: fails here → wins,
   with accuracy numbers from Lectures 20, 22, 26–29), a loss / error / metric revision page, and a bias–variance revision page on
   Lecture 45's real validation curve. "What you can now do" was cut to stay within 27 slides. MCQ 2 is now a model-choice question
   (noisy labels → random forest; answer still B). MCQs ABC.
   The Lecture 20 numbers (Naive Bayes vs logistic with 10 training digits; KNN vs tree with 200 junk columns) are read from Unit 2's
   numbers_b.json when the deck is built; if Lecture 20 is rebuilt with new numbers, rebuild Lecture 46 too.
   Model names follow Lecture 20's map (Naive Bayes, logistic regression, decision tree, KNN, SVM (RBF), neural network (MLP)).
7. L41 unchanged (rebuilt only). MCQ letters: L40 BDA · L41 CAD · L42 ACB · L43 DBC · L44 BAD · L45 CDA · L46 ABC.
Please confirm: the Covid-test metaphor on the L42 plain-names slide (the hook stays the cricket umpire); the ARIMA row on the L46 map.
