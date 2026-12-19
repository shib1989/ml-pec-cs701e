# Unit 3 sources: Unsupervised learning and ensembles (Lectures 21–29)

## Books (edition and chapter as named on the Read-more slides)
- Hastie, Tibshirani & Friedman, The Elements of Statistical Learning, 2nd ed. (Springer, 2009): Sec. 2.5 (L24), Ch. 8.7 bagging (L27), Ch. 10 boosting (L29), Sec. 14.3.6 K-means (L21), 14.3.11 (L22), 14.3.12 hierarchical (L23), 14.5.1 PCA (L25), Ch. 15 random forests (L28).
- Bishop, Pattern Recognition and Machine Learning, 1st ed. (Springer, 2006): Sec. 1.4 (L24), 9.1 (L21), 12.1 and 12.1.4 (L25, L26).
- Murphy, Machine Learning: A Probabilistic Perspective, 1st ed. (MIT Press, 2012): Sec. 16.2.5 (L27), 16.4 (L29), 25.5 (L23).
- Géron, Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow, 3rd ed. (O'Reilly, 2022): Ch. 7 (L27–29), Ch. 8 (L24–26), Ch. 9 (L21–22).
- Chopra, Machine Learning (Khanna, 2018) is a textbook of the session plan but is not cited on the slides (chapter numbers not known).

## Papers
- Arthur & Vassilvitskii (2007), k-means++: the advantages of careful seeding (L21).
- Rousseeuw (1987), Silhouettes, Journal of Computational and Applied Mathematics 20 (L22).
- Breiman (1996), Bagging predictors, Machine Learning 24 (L27). Breiman (2001), Random forests, Machine Learning 45 (L28).
- Shotton et al. (2011), Real-time human pose recognition in parts from single depth images, CVPR ("Where this is used today", L28).
- Chen & Guestrin (2016), XGBoost: a scalable tree boosting system, KDD (L29).

## Datasets (all bundled with the libraries; nothing downloaded)
- Iris: R. A. Fisher (1936), UCI Machine Learning Repository via scikit-learn, CC BY 4.0 (L21–23, L25; animations 3-21 and 3-25; interactive).
- Wine: UCI Machine Learning Repository via scikit-learn, CC BY 4.0 (L24–26).
- Breast Cancer Wisconsin (Diagnostic): UCI via scikit-learn, CC BY 4.0 (L27–29).
- Handwritten digits (8×8): UCI optdigits via scikit-learn, CC BY 4.0 (L26).
- Diabetes: Efron et al. (2004), via scikit-learn (L29).
- Mauna Loa CO2: NOAA / Scripps, public domain, via statsmodels (L28).
- Synthetic data made in code: make_moons and make_blobs (L22), random noise columns (numpy, L24), random points (L24).
- Example numbers (marked "example" on slides/notes): 1-D silhouette teams (L22), 10-row AdaBoost weights and 4-row gradient-boosting table (L29), σ² = 0.04 and ρ values (L27, L28), delivery-hub hook (L21).

## Images
- No photos or clip-art. All pictures are drawn by scripts in 04_visuals/code from the data above.
- Animation watermark: the lecturer's own photo (personal-website/site/assets/photo.jpg), drawn as soft edges.

## Scripts (04_visuals/code)
u3_numbers.py (all numbers → u3_numbers.json, runs snippets/l21–l29.py), make_figs.py, make_slides.js,
make_kmeans_animation.py, make_pca_animation.py, anim_base_u3.py, make_interactive.py.

## v2 additions (19 Dec)
- Scripts: v2_numbers.py (→ v2_numbers.json), make_figs_v2.py (→ 3-NN-fails-use-instead.png).
- Data: iris (all 150, L21), breast cancer (L24 with 300 numpy random columns, L27, L29), digits (L28).
- Synthetic, made with scikit-learn / numpy and marked "synthetic" on the slides: moons (L22), 4 blobs (L23), curved band (L25),
  label-in-small-spread table (L26).
