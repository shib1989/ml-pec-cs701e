# Unit 4 sources · Machine Learning (PEC-CS701E) · Lectures 30–39

## Books (as named on the Read-more slides)
- Mitchell, Machine Learning, 1st ed. (McGraw-Hill, 1997): Ch. 7 (PAC, finite H; 7.4 VC dimension; VC sample bound of Blumer et al., 1989).
- Murphy, Machine Learning: A Probabilistic Perspective, 1st ed. (MIT Press, 2012): Sec. 6.5 (learning theory), Ch. 18 (time series, state space).
- Hastie, Tibshirani & Friedman, The Elements of Statistical Learning, 2nd ed. (Springer, 2009): Sec. 3.4 (Ridge, Lasso, Elastic Net), 7.3 (bias–variance), 7.9 (VC dimension).
- Bishop, Pattern Recognition and Machine Learning, 1st ed. (Springer, 2006): Sec. 3.2 (bias–variance), Ch. 5 (neural networks; 5.2 error functions; 5.3 backpropagation).
- Hyndman & Athanasopoulos, Forecasting: Principles and Practice, 3rd ed. (OTexts, 2021, free online): Ch. 2, 3, 9.
- Goodfellow, Bengio & Courville, Deep Learning, 1st ed. (MIT Press, 2016): Ch. 6 (6.5 back-propagation), 7.12 (dropout), 8.5 (adaptive learning rates, Adam), 8.7 (batch norm), Ch. 14 (autoencoders), Ch. 15 (representation learning).
- Géron, Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow, 3rd ed. (O'Reilly, 2022): Ch. 4, 10, 11, 14, 15, 17.
- Chopra, Machine Learning, 1st ed. (Khanna, 2018): course text from the session plan.
Chapter and section numbers were written from memory: see lesson-plan-corrections.md ("please check").

## Papers named on slides (named only, nothing copied)
Valiant (1984) PAC learning · Blumer, Ehrenfeucht, Haussler & Warmuth (1989) VC bound · Rosenblatt (1958) perceptron ·
Rumelhart, Hinton & Williams (1986) backpropagation · Kingma & Ba (2015) Adam · Srivastava et al. (2014) dropout ·
Ioffe & Szegedy (2015) batch normalisation · Mikolov et al. (2013) word2vec · He et al. (2016) ResNet · Devlin et al. (2019) BERT.
Google's October 2019 announcement that Search uses BERT (named on the L38 "Where this is used today" slide).

## Data sets (all bundled with installed libraries; nothing downloaded)
- Mauna Loa CO2: NOAA / Scripps, public domain, via statsmodels (`sm.datasets.co2`). Weekly, 2,284 values, 1958–2001; averaged by month (526 months), 59 empty months filled by interpolation. Lectures 33, 34.
- Diabetes: Efron et al. (2004), via scikit-learn. Lecture 32 (paths, 65-feature fail test); Lecture 37 video (six patients, rows 189, 4, 50, 76, 249, 215, as in Lectures 9–10).
- Wine and Breast Cancer Wisconsin (Diagnostic): UCI via scikit-learn, CC BY 4.0. Lecture 39 fail slide.
- Handwritten digits (8×8): UCI optdigits via scikit-learn, CC BY 4.0. Lectures 35, 37, 38, 39.
- Simulated: sine curve with noise (L32 bias–variance pictures and video; 10 fixed x positions, 300 sets), PAC mango simulation (L30). Made by make_numbers.py.
- Synthetic two half-moons (scikit-learn make_moons, 400 points): L35 fail slide. Made by make_numbers_v2.py.
- Example numbers made for teaching, marked as such on the slides: mango ripeness rule (L30), loan-style yes/no rules (L30), point sets (L31),
  w = (3, −4) penalty example (L32), tea-stall sales (L33, L34), AR(1) example (L34), rain network (L35, L36, both animations),
  AND/XOR tables (L35), dropout and batch-norm values (L37), toy word embeddings (L38).

## Images
- All figures are drawn by 04_visuals/code/make_figs.py from the numbers above. No photos, no clip-art, no copyrighted images.
- Animation watermark: the lecturer's own photo (/mnt/project-files/personal-website/site/assets/photo.jpg), drawn as faint edges.

## Code (04_visuals/code)
make_numbers.py (+ nn_numbers.py, snippets/) → u4_numbers.json · make_figs.py (+ nn_draw.py) → 30 PNG figures ·
anim_base.py, make_forward_animation.py, make_backward_animation.py → 2 MP4s, numbers files, storyboards, contact sheets ·
make_numbers_v2.py → u4_v2_numbers.json · make_figs_v2.py → v2 pictures (fail slides, Ridge sweep, loss vs error, learning curves) ·
make_gd3_animation.py, make_bv_animation.py → 2 more MP4s (L37, L32) with numbers files and contact sheets ·
make_slides.js → 10 decks · check_interactive.js → checks 4-35-activation-interactive.html against Python.
