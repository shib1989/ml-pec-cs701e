# Unit 1 · Introduction (Lectures 1–8) · sources

Machine Learning (PEC-CS701E), B.Tech CSE 7th semester, SKF. Source of the lecture list: his session plan
ML_Session_Plan_PEC-CS701E.docx (Lectures 1–8, ILO 1.1–1.9, CO1).

## Books (as named on the Read more slides; chapter numbers to be checked, see lesson-plan-corrections.md)
- Mitchell, Machine Learning, 1st ed. (McGraw-Hill, 1997): Ch. 1 (L1), 1.1 (L2), Ch. 2 (L6), 2.7 and 3.6 (L7)
- Murphy, Machine Learning: A Probabilistic Perspective, 1st ed. (MIT Press, 2012): Ch. 1 (L1, L8), 1.2 (L3), 1.3 (L4), 1.4 (L5)
- Hastie, Tibshirani & Friedman, The Elements of Statistical Learning, 2nd ed. (Springer, 2009): Ch. 2 (L3), Ch. 7 (L5)
- Bishop, Pattern Recognition and Machine Learning, 1st ed. (Springer, 2006): 1.1 (L6); Ch. 9 and 12 as preview (L4)
- Chopra, Machine Learning, 1st ed. (Khanna, 2018): Ch. 1 (L1–L4), Ch. 2 (L6, L7), Ch. 1–2 (L8)
- Géron, Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow, 3rd ed. (O'Reilly, 2022): Ch. 3 (L2), Ch. 1 and 4 (L5), Ch. 1 (L7), Ch. 2 and 3 (L8)
- Paper: Pedregosa et al., "Scikit-learn: Machine Learning in Python", Journal of Machine Learning Research 12 (2011) (L8, "Where this is used today")

## Datasets (all bundled with the libraries; nothing downloaded)
- Iris: R. A. Fisher (1936), UCI Machine Learning Repository via scikit-learn, CC BY 4.0 (L1, L2, L4, L7, L8)
- Diabetes: Efron et al. (2004), via scikit-learn, raw values (scaled=False) (L3)
- Breast Cancer Wisconsin (Diagnostic): UCI via scikit-learn, CC BY 4.0 (L5)
- Handwritten digits (8×8): UCI optdigits via scikit-learn, CC BY 4.0 (L4)
- Mauna Loa CO2: NOAA / Scripps, public domain, via statsmodels (monthly means, 1990–1994) (L3)

## Teaching examples (made up; every slide that uses them says so)
- 10 example SMS (5 spam, 5 normal) (L1)
- Six friends' monthly mobile data in GB: 1.2, 1.5, 1.4, 8.0, 8.4, 7.9 (L4)
- 200 uniform random points for the "K-Means on noise" failure (numpy seed 0) (L4)
- Noisy curve y = sin(2πx) + noise, 15 training and 15 test points (numpy seed 0) (L5, L6, interactive)
- Dartboard darts for bias–variance (numpy seed 3; a picture, not data) (L5)
- Umbrella rules: two yes/no inputs, 16 rules, 3 seen days (L6); XOR four points (L6)
- Diagonal "y above x" points (numpy seed 1) and scikit-learn make_circles ring (random_state 0) (L7)

## Images
- No photographs or outside images. Every picture is drawn by 04_visuals/code/make_u1_figs.py from the data above.
- Hooks (spam SMS, fish market, Bandel local, canteen menu, cricket fans) are described in words only.

## Software used to compute every number
Python 3.13, numpy 2.5, scikit-learn 1.10, statsmodels 0.15, matplotlib 3.11. Outputs on Python slides were captured by
running the code (u1_numbers.py). A different scikit-learn version may print slightly different numbers.

## Files
- 04_visuals/code/u1_numbers.py → u1_numbers.json (every number), make_u1_figs.py (33 pictures), make_slides.js (8 decks),
  make_interactive.py → 04_visuals/1-5-overfit-underfit-interactive.html, check_interactive.js (JS vs Python check)
