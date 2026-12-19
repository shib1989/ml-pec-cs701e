# Unit 3 · lesson plan corrections and points to confirm

Source: ML_Session_Plan_PEC-CS701E.docx, Lectures 21–29 (ILO 3.1–3.9, CO3). Where the decks differ from the plan, or need your check, it is listed here.

## Differences from the session plan
1. L29 "XGBoost overview": XGBoost is not installed in the lab setup, so the Python slide uses scikit-learn's GradientBoostingClassifier and HistGradientBoostingClassifier (similar ideas). XGBoost gets one overview slide only. Please confirm, or install xgboost if you want a live demo.
2. L28 "tuning": tuned with OOB accuracy only. GridSearchCV is named as a preview of Lecture 44 (no rule used early).
3. L22 "limitations": the two-moons and the 500-vs-30 examples are synthetic data (make_moons, make_blobs); the slides say so. The outlier example adds one wrong row (14.0 cm typed for 1.4 cm) to the 12 iris flowers of Lecture 21.
4. L22: on iris the elbow says k = 3 but the silhouette is highest at k = 2 (0.582 vs 0.460). The deck shows this honestly and teaches "choose by purpose".
5. L24: "builds on L16" is used as stated in the plan; with 10 noise columns the 5-seed mean accuracy (97.3%) is higher than with none (93.3%). This is test-set luck (45 wines); notes say so.
6. L25: PCA by hand uses 6 iris flowers (sepal length, petal length), standardised with σ dividing by n (numpy default). Covariance therefore equals the correlation r = 0.803.
7. L27: Var ≈ σ²/N is shown with an example σ² = 0.04 and with a real measurement (one tree 0.0384 → bag of 25 trees 0.0015, over 30 re-runs). The real error-vs-trees plot is on the breast cancer data.
8. L28 "Where this is used today" (one per unit): Xbox Kinect body-part recognition with random forests (Shotton et al., CVPR 2011).
9. L29 bridge goes to Unit 4, Lecture 30 (PAC learning), as the plan orders.
10. The words "bias" and "variance" are used as plain words in L27–29 (variance reduction is in the L27 plan); the formal bias-variance trade-off is left to Lecture 32, and the slide says so.

## Chapter and section numbers written from memory (please check)
- ESL 2nd ed.: Sec. 2.5, 8.7, Ch. 10, Sec. 14.3.6, 14.3.11, 14.3.12, 14.5.1, Ch. 15.
- Bishop 1st ed.: Sec. 1.4, 9.1, 12.1, 12.1.4.
- Murphy 1st ed.: Sec. 16.2.5, 16.4, 25.5.
- Géron 3rd ed.: Ch. 7, 8, 9.

## Please confirm
- MCQ answer letters per deck: L21 BDA, L22 CAC, L23 DBA, L24 ACB, L25 BDC, L26 CAD, L27 DBC, L28 ACD, L29 BAC (all of A–D used across the unit). Answers are in the speaker notes only.
- The hooks use local, non-real-company examples (delivery hubs in Hooghly, a T-shirt shop, mobile plans, kurta sizes, KBC audience poll, restaurant reviews, a batsman in the nets). No invented statistics are shown as real.
- The 9 decks have 23–25 slides each; L21 and L25 carry a video slide plus a contact-sheet slide.


## v2 changes (19 Dec)
His ask: show exactly when each model fails and which one wins instead, tied to bias and variance. Every algorithm deck now has one
"It fails here → use this instead" slide built on a real experiment run here (scripts: 04_visuals/code/v2_numbers.py → v2_numbers.json,
make_figs_v2.py → 3-NN-fails-use-instead.png). Numbers on the slides:
1. L21 (26 slides): real iris, all 150 flowers. One random start, run 50 times: 11 runs stuck (WCSS up to 145.76, best 78.85).
   k-means++ with n_init=10: all 50 runs at 78.85. Note: scikit-learn now runs K-Means only once by default (n_init="auto"); the slide says to write n_init=10.
2. L22 (25): same synthetic moons as the limits picture. K-Means 0.743 right, single linkage 1.000 (a preview of Lecture 23).
3. L23 (24): the old "5 billion distances" number slide is replaced by a real timing test (synthetic blobs): at 16,000 points the tree
   took 9.37 s, K-Means 1.19 s, same quality (ARI 0.94 vs 0.95). The 100,000-customer / 40 GB line moved to the notes.
   Times come from our computer and change from run to run.
4. L24 (24): real breast cancer + 300 random columns. KNN 0.965 → 0.893; select 10 columns first → 0.946.
5. L25 (25): synthetic curved band. PCA keeps order 0.804; a non-linear method keeps 1.0 (Isomap was used; the slide only says
   "a non-linear method, beyond our syllabus", as kernel PCA and manifold methods are not in the session plan).
6. L26 (25): synthetic data where the label sits in a small-spread column. PCA to 1 component 0.54; F-score selection 0.99.
7. L27 (24): real breast cancer, 30 splits. One deep tree 0.883–0.953 (mean 0.927); bagging mean 0.954, wins 29 of 30.
   Line on the slide: "bagging cuts variance".
8. L28 (24): real digits, 10 splits. Two bagged trees agree 0.747, forest trees 0.627; accuracy 0.946 vs 0.974 (forest wins 10 of 10).
9. L29 (25): real breast cancer, 10 splits. Stumps: bagging 0.909 vs AdaBoost 0.966 (boosting cuts bias).
   20% training labels flipped: gradient boosting 0.857, AdaBoost 0.867, random forest 0.93 (bagging cuts variance).
10. Read-more source lines updated for the new data (synthetic blobs, curve, label case; digits in L28; breast cancer in L24).
11. MCQs unchanged: L21 BDA, L22 CAC, L23 DBA, L24 ACB, L25 BDC, L26 CAD, L27 DBC, L28 ACD, L29 BAC.
Please confirm: the bias–variance words are used in plain meaning in L27–L29 before the formal Lecture 32 (as in v1).
