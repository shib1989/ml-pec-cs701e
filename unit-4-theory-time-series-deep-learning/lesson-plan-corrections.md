# Unit 4 · lesson-plan corrections and things to confirm
Machine Learning (PEC-CS701E) · Lectures 30–39 · 19 Dec 2026

## Where the decks differ from the session plan
1. **L39, "Python neural network (Keras on MNIST)".** The plan says Keras on MNIST. TensorFlow is not installed here and MNIST needs a download.
   The deck trains scikit-learn's MLPClassifier (64 → 64 ReLU → 10, Adam) on scikit-learn's bundled 8×8 digits: 98.0% on 540 test digits.
   A Keras version of the same network is shown as text only, marked "not run here". Please confirm, or tell me if the lab has TensorFlow.
2. **L36 has 26 slides** (brief allows up to 27): it carries two animation slides and two contact-sheet slides.
3. **L32, choosing λ.** The plan's "λ by CV" uses cross-validation, which is taught in L43. L32 uses it as a preview only (one slide, "preview of L43").
4. **L35, vanishing gradients.** The plan lists sigmoid/ReLU/tanh. The deck explains vanishing gradients with "the error signal is multiplied by one
   slope per layer" as a preview of L36's chain rule (no rule is used before L36 teaches it). Please confirm this is fine.
5. **L34, comparing forecasts.** The lag-table regression is a one-month-ahead forecast (it sees last month's real value); the two ARIMA
   models forecast 24 months ahead. The slides and the figure now say this plainly, so the numbers (0.458 vs 0.355 vs 1.65 ppm) are not read as a fair race.
6. **L34, choosing p and q.** The deck says "try small values, keep the lowest error on held-back months" and names AIC as a preview word.
   PACF is not taught (not in the plan).
7. **L33, CO₂ data.** statsmodels' CO₂ is weekly with gaps; the deck averages by month (526 months) and fills 59 empty months by interpolation.
8. **L37, Adam.** Shown without the bias-correction step, and the slide notes say so.
9. **L38, transfer learning.** The deck runs an honest small test (features from a net trained on digits 0–4, reused for digits 5–9).
   Reuse did WORSE than raw pixels (75.7% vs 88.7% with 3 labels per digit). It is used as the failure case, with the reason
   (tiny source net, easy 8×8 data). ImageNet / ResNet / BERT are named only.
10. **L38 "Where this is used today"** names Google's 2019 statement that Search uses BERT. Please confirm you are happy with this example.
11. **L30, numbers formatting.** One million is printed the Indian way: 10,00,000. Say if you prefer 1,000,000.

## Datasets swapped or chosen
- No Boston housing anywhere (removed from scikit-learn for an ethics problem); regression examples use diabetes.
- MNIST → scikit-learn 8×8 digits (see item 1).
- All "example numbers" (mango, tea stall, rain network, etc.) are labelled on the slides as example numbers.

## Chapter numbers written from memory (please check)
- Mitchell 1997: Ch. 7 (PAC, VC; Sec. 7.4 VC dimension; VC bound eq. 7.7).
- Murphy 2012: Sec. 6.5 learning theory; Ch. 18 time series (state space).
- ESL 2nd ed.: Sec. 3.4, 7.3, 7.9.
- Bishop 2006: Sec. 3.2; Ch. 5; Sec. 5.2, 5.3.
- Hyndman & Athanasopoulos 3rd ed.: Ch. 2, 3, 9.
- Goodfellow et al. 2016: Ch. 6; Sec. 6.5, 7.12, 8.5, 8.7; Ch. 14, 15.
- Géron 3rd ed.: Ch. 4, 10, 11, 14, 15, 17.

## Tools
- scikit-image is not installed, so the animation watermark is drawn with PIL + SciPy using the same recipe as the Computer Vision videos
  (histogram equalisation stands in for adaptive equalisation). It may look slightly different from the CV watermark.

## MCQ answer letters (shuffled; every letter A–D used across the unit)
L30 A C B · L31 C B A · L32 B C A · L33 C A B · L34 D B A · L35 B C A · L36 D A B · L37 D A B · L38 A C B · L39 B C D.
Each MCQ slide has its answer box set to appear on click (post_reveal.py); the PDF shows it.

## v2 changes (19 Dec)
Asked for: a video on the 3 types of gradient descent, strong emphasis on bias–variance, Lasso vs Ridge, loss vs error, and
"when each model fails and which one wins instead".
1. **L32 bias–variance.** New video 4-32-bias-variance-animation.mp4 (94 s, 10 steps + 5 s recap). It uses a known true curve
   sin(2πx) with noise (synthetic, said on screen), draws 20 training sets one by one, fits a straight line and a degree-9 curve each
   time, then shows bias² (0.2271 for the line), variance (0.5555 for degree 9), error = bias² + variance + 0.09, the U-curve
   (best degree 3, total 0.1255), and Ridge pulling degree 9 back (best λ = 0.01, total 0.1369).
   - The simulation changed so the video and the slides agree: now 10 fixed x positions and new noise each time (as in ESL 7.3),
     300 sets, degrees 1 to 9. All 9 degrees now fit on one plain (not log) chart. Old numbers (20 random x, degree 7 only) are gone.
   - New picture 4-32-ridge-bv.png: λ moves one model along the bias–variance curve.
   - Lasso vs Ridge: the coefficient paths stay (the formal version); the notes recall Lecture 12's diamond-vs-circle picture.
   - "It fails here → use this instead" (real data): diabetes with all squares and products (65 features), only 100 training
     patients: plain least squares test MSE 21,284 vs Ridge 3,559 (Ridge better on all 10 splits). It replaces the
     "When regularisation hurts" cards; their three points moved to the notes.
   - The "Three parts of the error" cards were cut (the formula slide's notes now carry the plain meanings). 26 slides.
2. **L37 three types of gradient descent.** New video 4-37-gd-three-types-animation.mp4 (93 s, 10 steps + 5 s recap) on the same six
   real diabetes patients and cost bowl as Lecture 10: batch (all 6 per step), stochastic (1 per step), mini-batch (2 per step).
   Same start, step size α = 0.01 for all three (half of Lecture 10's 0.02: with one patient per step, 0.02 is unstable for the slope).
   After 30 passes the cost is 8,669 / 725 / 195 (bottom 120.2). A table slide gives the first step of each type and the trade-off.
   - Loss vs error recap: new picture 4-37-loss-vs-error.png (real digits, 100 training images): training loss keeps falling
     (0.162 → 0.059 from pass 50 to 150) while the test error stays near 14%.
   - "It fails here": MSE as the loss for digit classes, 82.6% after 200 steps, vs cross-entropy 94.1% (same start, same step).
   - Cut: the "Two common losses" cards (the loss picture's notes now name both). MCQ 3 now asks about mini-batch updates
     (answer still B). 27 slides (the top of the allowed range).
3. **"It fails here → use this instead" slides** (each on an experiment run here, numbers on the picture):
   - L34: plain ARIMA(1,1,1) 1.65 ppm → ARIMA + yearly part 0.355 ppm, or a lag table with lag 12 forecast month by month 1.08 ppm
     (lags 1, 2 only: 2.99 ppm). All 24 months ahead, so this race is fair. Replaces the "When forecasts fail" cards.
   - L35: one perceptron on two half-moons 67.5% → MLP with two hidden layers of 16: 96.7%. This one is synthetic
     (scikit-learn make_moons); the picture says so. Replaces the "When neurons fail" cards (dead ReLU, deep sigmoid moved to notes).
   - L36: step size α = 5 on the digits: 9.8% (a random guess) → α = 1: 96.3% (α = 0.1: 91.9%, slow). Replaces the cards.
   - L38: the existing transfer test, redrawn in the same "fails / use instead" layout (reused features 75.7% → raw pixels 88.7%).
   - L39: when deep learning is good: learning curves on the digits (network vs SVM vs logistic, 20 to 1,257 images). Honest result:
     the network leads at 20 images (61.8%), but with all 1,257 the SVM is best (99.1% vs 97.5%). The slide says deep learning wins
     with millions of raw examples (photos, speech, text), not on 1,797 tiny images. Fail slide: a network on the raw wine table
     47.6% → logistic regression 98.3% (scaled network 97.8%; breast cancer 97.9% vs 97.5%). 24 slides.
   - L30, L31, L33: no new fail slide (their existing failure slides stay; a "use instead" experiment does not fit theory slides).
4. **Please confirm:** the L32 simulation change (fixed x positions); α = 0.01 in the L37 video; the honest L39 result (SVM ≥ network
   on the small digits); the synthetic moons in L35.
5. MCQ letters after v2: L32 B C A · L34 D B A · L35 B C A · L36 D A B · L37 D A B · L38 A C B · L39 B C D.
