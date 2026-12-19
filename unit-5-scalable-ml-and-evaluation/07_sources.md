# Unit 5 · Scalable ML and evaluation (Lectures 40–46) · Sources

## Books (edition and chapter; chapter numbers written from memory are marked "please check")
- Géron, *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow*, 3rd ed. (O'Reilly, 2022):
  Ch. 2 (end-to-end project, cross-validation, grid and randomised search, pipelines) – L43, L44, L46;
  Ch. 3 (classification metrics, precision/recall, ROC) – L42; Ch. 4 (gradient descent variants, learning curves) – L40, L45;
  Ch. 19 (training at scale: data and model parallelism) – L41. Please check.
- Murphy, *Machine Learning: A Probabilistic Perspective*, 1st ed. (MIT Press, 2012): Sec. 8.5 (online learning,
  stochastic optimisation) – L40; Sec. 5.7.2 (ROC and the error trade-off) – L42; Sec. 1.4.8 (model selection) – L43. Please check.
- Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning*, 2nd ed. (Springer, 2009): Sec. 7.10 (cross-validation),
  Sec. 7.10.2 (the wrong and right way to do cross-validation) – L43, L46. Please check.
- Bishop, *Pattern Recognition and Machine Learning*, 1st ed. (Springer, 2006): Sec. 3.1.3 (sequential learning) – L40. Please check.
- Mitchell, *Machine Learning*, 1st ed. (McGraw-Hill, 1997): Ch. 5 (evaluating hypotheses, comparing learning algorithms) – L42, L45.

## Papers named on slides
- Dean, J. & Ghemawat, S. (2004). MapReduce: Simplified data processing on large clusters. OSDI. – L41
- McMahan, H. B. et al. (2017). Communication-efficient learning of deep networks from decentralized data. AISTATS. – L41
- Hard, A. et al. (2018). Federated learning for mobile keyboard prediction. arXiv:1811.03604. – L41 ("Where this is used today")
- Bergstra, J. & Bengio, Y. (2012). Random search for hyper-parameter optimization. JMLR 13. – L44
- Akiba, T. et al. (2019). Optuna: A next-generation hyperparameter optimization framework. KDD. – L44
- Dietterich, T. G. (1998). Approximate statistical tests for comparing supervised classification learning algorithms. Neural Computation 10(7). – L45

## Datasets (all bundled with scikit-learn; nothing downloaded)
- Handwritten digits (8×8): UCI optdigits via scikit-learn, CC BY 4.0 – L40 (stream, simulated drift, sorted-stream failure), L41 (simulated federated phones), L45 (learning curves).
- Diabetes: Efron et al. (2004), via scikit-learn – L40 (batch / mini-batch / SGD paths, one SGD step by hand).
- Breast Cancer Wisconsin (Diagnostic): UCI via scikit-learn, CC BY 4.0 – L41 (MapReduce mean and gradient), L42, L43, L44, L45, L46.
- Iris: R. A. Fisher (1936), UCI Machine Learning Repository via scikit-learn, CC BY 4.0 – L43 (sorted-data failure, leave-one-out).
- Random numbers made by numpy (seed 0) – L46 leakage demonstration only (the slide says they are random).

Simulated on real data (and said so on the slides): concept drift (L40: the question changes at batch 14), the five
"phones" (L41: five parts of the digits training set), the 1-in-10 imbalanced test set (L42: rows dropped from the real test set).

## Images
- No outside images. Every picture is drawn by 04_visuals/code/make_figs.py from the data above (1920×1080, SKF colours).
- No animation in this unit, so the lecturer's photo watermark is not used.

## Software
- scikit-learn (BSD-3), numpy, scipy, matplotlib, statsmodels (BSD), Optuna (MIT), pptxgenjs (MIT).

## Files
- 04_visuals/code: make_numbers.py → u5_numbers.json; run_snippets.py → snippets_out.json (code shown on slides + its real output);
  make_figs.py → 04_visuals/*.png; make_interactive.py → 5-42-threshold-interactive.html; check_interactive.js (JS vs Python);
  make_drawio.py → 5-41-mapreduce-flow.drawio; make_slides.js → 02_slides/*.pptx.

## v2 additions (19 Dec)
- Scripts: v2_numbers.py (→ v2_numbers.json), make_figs_v2.py (→ 5-40-gd-recall, 5-42-cm-plain-names, 5-42-precision-recall-divide,
  5-42-three-thresholds, 5-42-loss-vs-error, 5-43/44/45-fails-use-instead, 5-46-which-model-map(-2), 5-46-loss-error-metric,
  5-46-bias-variance-recap).
- Data: Breast Cancer Wisconsin (L42-L45), diabetes (L40 recall). L46's evidence table reads Unit 2 numbers_b.json (digits, iris)
  and Unit 3 v2_numbers.json.
