// make_slides_a.js — Machine Learning (PEC-CS701E), Unit 2 part A: Lectures 9-14 (ILO 2.1-2.6, CO2).
// One deck per lecture, built with the shared helpers in shared/ml_base.js. Every number comes from numbers_a.json
// (make_numbers_a.py); hand-worked numbers are re-computed here and asserted.
// Run: NODE_PATH=/tmp/pg/node_modules node make_slides_a.js [9 10 ...]
const path = require("path");
const fs = require("fs");
const B = require("/mnt/project-files/course-materials/machine-learning-v2/shared/ml_base.js");
const UNIT = path.resolve(__dirname, "..", "..");
const N = JSON.parse(fs.readFileSync(path.join(__dirname, "numbers_a.json"), "utf8"));
const STEPS = [["9", "Linear reg."], ["10", "Gradient descent"], ["11", "Logistic reg."], ["12", "Regularise"], ["13", "Tree: ID3"],
  ["14", "Tree: CART"], ["15", "KNN"], ["16", "KNN, scaling"], ["17", "SVM margin"], ["18", "Kernels"], ["19", "Bayes"], ["20", "Naive Bayes"]];
const H = B.init({ unit: 2, unitTitle: "Supervised learning", unitDir: UNIT, steps: STEPS });
const { BOOKS, DATA } = B;
const { assert, nt, titleSlide, hook, trans, definition, cards, outcomes, unitMap, mathRows, codeSlide, bridge, bigStat,
  table, readMore, picture, mcq, threeThings, content } = H;

// ---------- small helpers ----------
const M = (v) => String(v).replace(/-/g, "\u2212");            // proper minus sign
const f1 = (v) => M(Number(v).toFixed(1)), f2 = (v) => M(Number(v).toFixed(2)), f3 = (v) => M(Number(v).toFixed(3));
const th = (v, d = 1) => M(Number(v).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }));
const pc = (v) => (100 * v).toFixed(1) + "%";
const sg = (v) => (v > 0 ? "+" : "") + M(Math.round(v));
const near = (a, b, tol = 0.0051) => assert(Math.abs(a - b) <= tol, `check failed: ${a} vs ${b}`);
const sig = (z) => 1 / (1 + Math.exp(-z));
const MAP = "Unit 2 map: supervised learning";
const WATCH = "Video has no sound: you narrate. Pause on each finished step.";

// the video slide: a key frame under the video (so the PDF shows it) and the MP4 with that frame as its cover
function videoSlide(S, title, mp4, cover, alt, notes) {
  const s = content(S, title, notes);
  const c = path.join(H.VIS, cover), v = path.join(H.VIS, mp4);
  assert(fs.existsSync(c) && fs.existsSync(v), `missing ${mp4} or its cover`);
  s.addImage({ path: c, x: 1.4, y: 1.1, w: 7.2, h: 4.05, altText: alt });
  s.addMedia({ type: "video", path: v, cover: "data:image/png;base64," + fs.readFileSync(c).toString("base64"), x: 1.4, y: 1.1, w: 7.2, h: 4.05 });
  return s;
}

// a contact sheet (not 16:9) shown at its own shape under a title
function sheetSlide(S, title, file, alt, notes) {
  const buf = fs.readFileSync(path.join(H.VIS, file)), w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  const aspect = w / h, hh = Math.min(3.95, 9 / aspect);
  return H.figure(S, title, file, alt, notes, null, { h: hh, aspect });
}

// =====================================================================
// LECTURE 9: Linear regression: model, hypothesis, MSE (ILO 2.1)
// =====================================================================
function lecture09() {
  const S = "Lecture 9 · Linear regression";
  const L = N.L9, G = L.guess, F = L.full, T2 = L.two.t;
  // hand-check the worked example
  const pred = L.bmi.map((b) => 10 * b - 100), err = pred.map((p, i) => p - L.y[i]), sq = err.map((e) => e * e);
  const sum = sq.reduce((a, b) => a + b, 0);
  assert(Math.round(sum) === 1127 && Math.round(sum) === Math.round(G.sum_sq)); near(sum / 6, G.mse, 0.05);
  pred.forEach((p, i) => near(p, G.pred[i], 0.051));
  const three = L.three;

  titleSlide(S, "Linear regression: predict a number with a straight line", 9,
    nt("Welcome to Unit 2: supervised learning. For twelve lectures we learn from labelled examples.",
       "Lecture 3 said regression predicts a number. Today we build the simplest regression model: a straight line.",
       "One small example runs all hour: six real patients from a diabetes study.",
       "By the end you can write the model and score any line with one number, the MSE."));

  hook(S, "The app shows a time before the food leaves", "32 min", "a delivery app's estimate, made from numbers it knows",
    [["distance (km)"], ["time of day"], ["minutes?", "hot"]],
    "Numbers in, one number out: that is regression.",
    nt("Ask: who has ordered on Swiggy or Zomato? The app shows a time like 32 minutes before the rider starts.",
       "It uses numbers it already knows: distance, time of day, how busy the kitchen is.",
       "Out comes one number. Predicting a number from other numbers is regression.",
       "We do not know the app's exact method. Today we learn the simplest way: a straight line."),
    "Today: the straight-line way.");

  trans(S, "From Unit 1: the toolkit is ready", "Last time (Lecture 8)", "Iris data, split, first classifier.",
    "Today (Lecture 9)", "Predict a number with a line.",
    nt("Unit 1 gave us the words: features, labels, train and test, overfitting, and our first scikit-learn run (Lecture 8).",
       "Lecture 3 split supervised learning into classification (a class) and regression (a number).",
       "Unit 2 now opens the box and teaches real methods. We start with regression, because a line is the easiest model.",
       "Today: the model and its score. Next lecture: how the computer finds the best line."),
    "Why start with a line?");

  cards(S, "Why we start with a straight line", [["Simplest model", "Two numbers: slope and start."],
    ["Base for others", "Logistic, SVM, neural nets reuse it."], ["Easy to explain", "Slope = effect of +1."]],
    nt("A straight line has only two numbers to learn, so we can do everything by hand.",
       "Logistic regression (Lecture 11), SVM (Lecture 17) and every neuron (Lecture 35) start from the same weighted sum.",
       "And a line is easy to explain to a doctor or a manager: each extra unit of BMI adds about ten points.",
       "Now the definition, with one input and one output."),
    null, { num: true, hot: 0 });

  picture(S, "2-09-definition.png", "A new patient's BMI goes into the learned line and a predicted progression comes out",
    nt(`Definition. Linear regression learns a straight line from examples. Input: one patient's BMI, ${L.row0.bmi}.`,
       `Output: the predicted disease progression after one year, ŷ = ${L.row0.pred}. ŷ is read 'y-hat': hat means 'predicted'.`,
       `The line was learned from all ${F.n} real patients: ŷ = ${f2(F.t0)} + ${f3(F.t1)} × BMI.`,
       "Data: the scikit-learn diabetes data (Efron et al., 2004). BMI = body mass index, weight divided by height squared."));

  outcomes(S, ["Write the model", "ŷ = θ₀ + θ₁x, every symbol."], ["Score a line with MSE", "By hand, for six patients."], "2.1", "CO2");

  unitMap(S, MAP, 0, nt("Unit 2 has twelve lectures, all under CO2: supervised learning.",
    "Lectures 9 to 12: lines (linear and logistic regression). 13 and 14: decision trees.",
    "15 and 16: nearest neighbours. 17 and 18: support vector machines. 19 and 20: Bayes.",
    "Today is the first bubble: the straight line."), "Today: the first bubble.");

  picture(S, "2-09-six-patients.png", "Six real patients: BMI from 20.2 to 35.1 and progression from 79 to 263",
    nt(`Six of the ${F.n} real patients, picked so BMI spreads from 20 to 35. We use these six all hour.`,
       "x is the input (BMI). y is the target: a disease progression score one year later. Bigger y = worse.",
       "Ask: what pattern do you see? Higher BMI, higher progression. Roughly a straight line.",
       "Each patient is one pair (x, y). A dataset is a list of such pairs."));

  mathRows(S, "The model: a straight line ŷ = θ₀ + θ₁x", [
    ["x", "input: BMI", 19], ["ŷ (y-hat)", "predicted progression", 19],
    ["θ₀ (theta 0)", "intercept: ŷ when x = 0", 19], ["θ₁ (theta 1)", "slope: ŷ change for +1 in x", 19],
    ["model", "ŷ = θ₀ + θ₁ · x", 22, true]],
    nt("θ is the Greek letter theta. θ₀ and θ₁ are the two numbers the computer must learn: the parameters (weights).",
       "θ₁ is the slope: how much ŷ grows when BMI goes up by 1. θ₀ is where the line starts (at x = 0).",
       `Example: on all ${F.n} patients the best line has θ₁ = ${f3(F.t1)}, so each +1 BMI adds about ${f1(F.t1)} points.`,
       "y (no hat) is the real value. ŷ (hat) is the guess. Their gap is the error."), null, { lw: 2.3, step: 0.74 });

  mathRows(S, "Many features: ŷ = θᵀx", [
    ["one feature", "ŷ = θ₀ + θ₁x₁", 19], ["two features", "ŷ = θ₀ + θ₁x₁ + θ₂x₂", 19],
    ["short form", "ŷ = θᵀx,  x = (1, x₁, x₂)", 19], ["hypothesis", "h(x) = θᵀx  (the model's formula)", 19],
    ["real fit", `ŷ = ${f2(T2[0])} + ${f2(T2[1])}·BMI + ${f2(T2[2])}·bp`, 18, true]],
    nt("With more features, each one gets its own weight. x₂ here is bp, the patient's average blood pressure.",
       "θᵀx (theta-transpose x) is short for: multiply matching numbers and add. The 1 in x pairs with θ₀.",
       "Hypothesis is the formal name for the formula the model uses: h(x) = θᵀx.",
       `With BMI and blood pressure the MSE drops from ${th(F.mse)} to ${th(L.two.mse)} on all ${F.n} patients.`),
    null, { lw: 2.3, step: 0.74 });

  const TB = L.table, TTs = L.traintest;
  TB.forEach((r, i) => { near(r.pred, pred[i], 0.051); near(r.err, err[i], 0.051); near(r.loss, sq[i], 0.051); });
  picture(S, "2-09-error-loss-cost.png", "Left: six red error bars on the data. Middle: each error drawn as a square. Right: one square with the average area 187.8",
    nt("Three words students mix up. Take the guess line ŷ = 10 × BMI − 100 (θ₀ = −100, θ₁ = 10).",
       "1 Error: one patient's miss, eᵢ = ŷᵢ − yᵢ. It has a sign: +23 means the line is 23 too high.",
       "2 Loss: the penalty we give that miss. Squared loss = eᵢ², drawn as a square: 23 × 23 = 529. Never negative.",
       `3 Cost: the average of all six losses, ${G.sum_sq} ÷ 6 = ${G.mse}. This one number is what training makes small.`));

  mathRows(S, "Error, loss, cost: three different things", [
    ["error eᵢ", "ŷᵢ − yᵢ   one point, has a sign", 18], ["loss", "eᵢ²   penalty for that point", 18],
    ["cost J(θ)", "(1/m) · Σ eᵢ²   average loss = MSE", 20, true], ["symbols", "m = number of examples; Σ = add up", 16]],
    nt("Error belongs to one point. Loss is what we charge for that error. Cost is the average charge over all m points.",
       "MSE means mean squared error. We write it J(θ): the cost of the line with weights θ. Σ (capital sigma) means 'add up'.",
       `Preview: training loss is the cost on the rows we fit (on ${TTs.n_tr} patients: ${th(TTs.train)}). Test error is measured on new rows (${TTs.n_te} patients: ${th(TTs.test)}).`,
       "Some books write the error as y − ŷ. After squaring the sign does not matter; we keep ŷ − y to match Lecture 10."),
    "Training loss: on seen rows. Test error: on new rows (Lecture 5).", { lw: 2.1, step: 0.78 });

  table(S, "Worked example: error, loss, cost by hand", [["patient", "BMI x", "real y", "ŷ = 10x − 100", "error ŷ − y", "loss e²"],
    ...TB.map((r) => [String(r.i), f1(r.bmi), String(r.y), String(Math.round(r.pred)), sg(r.err), String(Math.round(r.loss))]),
    ["cost J", "", "", "", `sum ${Math.round(sum)}`, `÷ 6 = ${G.mse}`]],
    nt(`Patient 1: BMI 20.2, so ŷ = 10 × 20.2 − 100 = 102. Real y = 79. Error = +23. Loss = 529.`,
       "Students: do patients 2 and 3 on paper. Check against the row.",
       `Add the six losses: ${Math.round(sum)}. Divide by m = 6: cost J = MSE = ${G.mse}.`,
       "Notice: patients 1 and 4 make most of the cost. Squaring makes big misses count far more."),
    null, { colW: [1.3, 1.3, 1.3, 1.9, 1.6, 1.6], rowH: 0.42, fs: 15 });

  picture(S, "2-09-three-lines.png", "Three lines on the same six patients with MSE 3,400.6, 1,006.1 and 120.2",
    nt(`Three lines, one score each. Too flat: MSE ${th(three[0][3])}. Too steep: ${th(three[1][3])}.`,
       `The best line for these six: ŷ = ${f2(three[2][1])} + ${f3(three[2][2])} × BMI, MSE ${three[2][3]}. No other line does better.`,
       "So 'learning' here means: find θ₀ and θ₁ that make J(θ) smallest.",
       "Formal name: least squares. How to find that best line is Lecture 10."));

  cards(S, "Why square the errors?", [["No cancelling", "Squares are never negative."], ["Big misses count more", "20² = 400; 5² = 25."],
    ["A smooth bowl", "Walk down it (L10)."]],
    nt("If we just added errors, +23 and −23 would cancel and a bad line could score 0.",
       "Squaring makes every error positive and makes big misses count much more than small ones.",
       "The squared cost is a smooth bowl shape in θ. Next lecture we walk down that bowl.",
       "Other choices exist, such as mean absolute error, but MSE is the standard for linear regression."), null, { num: true, hot: 1 });

  picture(S, "2-09-all-patients.png", `All ${F.n} patients with the learned line; the cloud of points is wide`,
    nt(`On all ${F.n} patients the best line is ŷ = ${f2(F.t0)} + ${f3(F.t1)} × BMI, MSE ${th(F.mse)}.`,
       `√${th(F.mse, 0)} ≈ ${Math.round(Math.sqrt(F.mse))}: a typical miss of about ${Math.round(Math.sqrt(F.mse))} points. BMI helps, but it is not the whole story.`,
       `Adding blood pressure lowers MSE to ${th(L.two.mse)}. Real models use many features.`,
       "Honest point: a line can be the best line and still be only a rough guide."));

  codeSlide(S, "Linear regression on 442 patients, in Python", N.L9.py,
    nt("LinearRegression finds θ₀ and θ₁ with the smallest MSE in one call: fit(X, y).",
       "X must be a table (rows = patients, columns = features), so we take column 2 as [[2]]. y is the target.",
       "coef_ is θ₁, intercept_ is θ₀. predict() uses ŷ = θ₀ + θ₁x for a new BMI.",
       "Run it in the notebook. Then try X = data.data[:, [2, 3]] to add blood pressure."));

  picture(S, "2-09-failure-typo.png", "One mistyped BMI pulls the slope from 11.20 down to 0.76",
    nt("When it fails: suppose patient 5's BMI 32.0 is typed as 3.2. This is an example mistake, not in the real data.",
       `The best line now has slope ${f2(L.typo.t[1])} instead of ${f2(L.best6[1])}. One bad point ruined it.`,
       `Squaring makes that one huge error dominate: MSE on this data is ${th(L.typo.mse_typo)}.`,
       "Formal name: least squares is sensitive to outliers. Fix: check data first; plot it; remove impossible values."));

  const CV = L.curved;
  picture(S, "2-09-fails-curve.png", "Tumour area against radius: a straight line misses the curve; test miss 48.5 for the line, 20.0 for a tree, 11.9 for a curve",
    nt(`It fails here: a straight line cannot follow a curve. Real data: 569 tumours, mean area against mean radius.`,
       "A circle's area is π × r², so area grows like radius squared: a curve, not a line.",
       `Test on ${CV.n_te} unseen tumours. Typical miss (√MSE): line ${f1(CV.line.rmse)}, decision tree ${f1(CV.tree.rmse)}, curve with radius² ${f1(CV.curve.rmse)}.`,
       "Use instead: add a squared feature (still linear regression, with x and x² as two features), or a tree (Lecture 13)."));

  bridge(S, "Lecture 10: Gradient descent", "We can score any line. Next: the computer finds the best one by walking downhill on the MSE.",
    nt("Today we scored lines. We picked the best one by trying a few. That does not scale.",
       "Next lecture: gradient descent, a method that improves θ step by step until the MSE stops falling.",
       "We will also see a formula that jumps straight to the answer: the normal equation.",
       "Homework: compute the MSE of ŷ = 11 × BMI − 140 on the six patients."));

  threeThings(S, [["Model", "ŷ = θ₀ + θ₁x"], ["Error → loss → cost", "Miss, its square, the average."], ["Learn", "Find θ: smallest cost."]],
    nt("Ask three students to say one each in their own words.",
       "1: the model is a weighted sum: a start value plus a slope times each feature.",
       `2: error is one miss (+23), loss is its square (529), cost is the average loss: our guess line scored ${G.mse}.`,
       "3: learning means finding the θ that makes the cost (MSE) smallest."));

  mcq(S, 1, "Line ŷ = 10x − 100. What is ŷ for x = 25?", ["150", "250", "−75", "125"], 0,
    nt("Answer: A. 10 × 25 − 100 = 250 − 100 = 150.",
       "B forgets to subtract 100.",
       "C subtracts in the wrong order (25 − 100).",
       "D halves 250: no step of the model does that."));
  mcq(S, 2, "Two errors are +3 and −3. What is the cost (MSE)?", ["0", "3", "9", "6"], 2,
    nt("Answer: C. Squares: 9 and 9. Mean: (9 + 9) ÷ 2 = 9.",
       "A adds the errors without squaring, so they cancel. That is why we square.",
       "B takes the average size of the error, not its square.",
       "D adds 3 + 3 instead of squaring."));
  mcq(S, 3, "Which ONE number does training make as small as possible?", ["One patient's error", "The cost: average loss", "The biggest y", "The slope θ₁"], 1,
    nt("Answer: B. Training minimises the cost J(θ), the average loss over all examples (here the MSE).",
       "A: one error has a sign and belongs to one point; we cannot make every single error zero.",
       "C: y is the data; the model cannot change it.",
       "D: the slope is what we change to make the cost small; it is not the goal itself."));

  readMore(S, [["Main", BOOKS.esl + ", Ch. 3"], ["Also", BOOKS.murphy + ", Ch. 7"], ["Python", BOOKS.geron + ", Ch. 4"],
    ["Plan book", BOOKS.chopra + ", regression chapter"]],
    `${DATA.diabetes}; ${DATA.cancer}. The mistyped BMI on the failure slide is an example mistake.`,
    nt("Hastie, Tibshirani and Friedman Chapter 3 is the classic chapter on linear regression and least squares.",
       "Murphy Chapter 7 covers the same with probability; Géron Chapter 4 does it in scikit-learn.",
       "Chopra is the session plan's Indian textbook; read its regression chapter.",
       "All numbers on the slides come from the course scripts in 04_visuals/code."));
}

// =====================================================================
// LECTURE 10: gradient descent, normal equation, Python (ILO 2.2)
// =====================================================================
function lecture10() {
  const S = "Lecture 10 · Gradient descent";
  const L = N.L10, L9 = N.L9, h = L.hist, ne = L.ne;
  // hand-check step 1 and the normal equation
  const e0 = L9.y.map((y) => -y), sy = L9.y.reduce((a, b) => a + b, 0);
  assert(sy === 1017); near(2 * (-sy / 6), L.grad1[0], 0.01); near(2 * (-L.sum_xy / 6), L.grad1[1], 0.01);
  near(0 - 0.02 * L.grad1[0], h[1].t0, 0.01); near(0 - 0.02 * L.grad1[1], h[1].t1, 0.001);
  near(L.sum_xy / L.sum_x2, ne.t1, 0.001); near(sy / 6, ne.t0c, 0.001);
  near(L9.bmi.reduce((a, b) => a + b, 0) / 6, 27.5, 1e-9);
  const lr = L.lr, last = (k) => lr[k][lr[k].length - 1];

  titleSlide(S, "Gradient descent: walk downhill to the best line", 10,
    nt("Last lecture we scored lines with the MSE. Today the computer finds the best line by itself.",
       "The method is gradient descent: start anywhere, then take small steps downhill on the cost.",
       "We do one step fully by hand, watch 200 steps as a video, and meet a formula that jumps to the answer.",
       "Same six patients as Lecture 9, same numbers."));

  hook(S, "Coming down a hill in thick fog", "fog", "you cannot see the bottom, only the ground at your feet",
    [["feel the slope"], ["one small step"], ["repeat", "hot"]], "Feel which way is down, step, repeat.",
    nt("Picture walking down from Tiger Hill in Darjeeling in thick winter fog. You cannot see the valley.",
       "You can still feel which way the ground slopes under your feet. Take one step that way. Feel again.",
       "You reach the bottom without ever seeing it.",
       "Gradient descent does exactly this on the MSE."), "That is gradient descent.");

  trans(S, "From scoring a line to finding the best one", "Last time (Lecture 9)", "MSE scores any line.",
    "Today (Lecture 10)", "Walk downhill to the smallest MSE.",
    nt("Lecture 9: the model ŷ = θ₀ + θ₁x and its cost J(θ), the MSE. Best line = smallest J.",
       "We found the best line by trying three. With millions of choices, trying does not work.",
       "Today: a rule that changes θ a little at a time so J always goes down.",
       "Then two shortcuts: the normal equation and scikit-learn."), "Why learn this method?");

  cards(S, "Why gradient descent matters", [["Most ML learns this way", "Neural nets too (L36)."],
    ["Scales to big data", "No big formula needed."], ["One simple idea", "Step against the slope."]],
    nt("Almost every modern model, from logistic regression to ChatGPT-size networks, is trained by gradient descent or a cousin of it.",
       "It works when an exact formula is too slow or does not exist (logistic regression has none, Lecture 11).",
       "And the idea fits in one line: new θ = old θ − step size × slope.",
       "Here is the definition with one input and one output."), null, { num: true, hot: 0 });

  definition(S, "Gradient descent: definition", "Gradient descent: small steps against the cost's slope.",
    "Start", `θ = (0, 0)\nJ = ${th(L.J0)}`, "200 steps\nα = 0.02", "Output",
    `θ = (${f2(h[8].t0)}, ${f3(h[8].t1)})\nJ = ${h[8].J}`,
    nt("Definition with one input and one output. Input: the six patients and a starting line θ = (0, 0).",
       `Its cost is huge: J = ${th(L.J0)}. Output after 200 steps: θ₀ = ${f2(h[8].t0)}, θ₁ = ${f3(h[8].t1)}, J = ${h[8].J}.`,
       "α (alpha) is the step size, also called the learning rate. We use α = 0.02.",
       "Here θ₀ is the height of the line at BMI 27.5, as the next slides explain."), { monoIn: false });

  outcomes(S, ["Do one step by hand", "Errors, slopes, update, new cost."], ["Fit a line three ways", "Steps, formula, scikit-learn."], "2.2", "CO2");

  unitMap(S, MAP, 1, nt("We are in the second bubble: still the straight line, now learning it.",
    "Lectures 11 and 12 reuse gradient descent for yes/no problems.",
    "Trees (13, 14), neighbours (15, 16), SVM (17, 18) and Bayes (19, 20) come after.",
    "Keep today's rule in mind: we will see it again in neural networks."), "Today: learning the line.");

  picture(S, "2-10-bowl.png", "The cost J as a bowl over the slope θ₁, with two tangent lines and arrows pointing downhill",
    nt("Fix θ₀ and change only θ₁. The MSE draws a bowl: too flat is costly, too steep is costly.",
       "At each point the bowl has a slope. Negative slope: go right. Positive slope: go left.",
       `At the bottom (θ₁ = ${ne.t1}) the slope is zero: nothing left to fix.`,
       "Formal name: the gradient is the slope of the cost along each θ."));

  mathRows(S, "The update rule", [
    ["rule", "θ ← θ − α · (slope of J)", 21, true], ["α (alpha)", "step size (learning rate)", 18],
    ["slope for θ₀", "∂J/∂θ₀ = 2 · mean(e)", 19], ["slope for θ₁", "∂J/∂θ₁ = 2 · mean(e · x)", 19],
    ["e", "error ŷ − y of each patient", 18]],
    nt("The arrow ← means 'replace with'. Each step updates both θ₀ and θ₁ at the same time.",
       "∂J/∂θ₀ is read 'partial J by partial theta-zero': the slope of the cost if only θ₀ moves. The pair is the gradient.",
       "These two formulas come from differentiating the MSE. You only need to use them today.",
       "Minus sign: we step against the slope, because the slope points uphill."), null, { lw: 2.3, step: 0.74 });

  mathRows(S, "First, measure BMI from the middle", [
    ["mean BMI", "(20.2+23.0+25.7+29.0+32.0+35.1) ÷ 6 = 27.5", 17], ["x", "x = BMI − 27.5", 20, true],
    ["six values", L.xc.map((v) => f1(v)).join("   "), 18], ["model", "ŷ = θ₀ + θ₁ · x", 19]],
    nt("We shift BMI so the middle patient sits at x = 0. Formal name: centring the feature.",
       "The line is the same line; only the ruler moved. Now θ₀ means the height of the line at BMI 27.5.",
       "Why: the bowl becomes round, so each θ can be fixed on its own and steps go straight down.",
       "scikit-learn does a similar trick inside. Check: the six values add up to 0."),
    "Now watch 200 steps.", { lw: 2.0, step: 0.78 });

  videoSlide(S, "Watch: one walk, two pictures (94 s)", "2-10-gradient-descent-two-spaces-animation.mp4",
    "2-10-gradient-descent-two-spaces-animation-cover.png", "A frame of the animation: the dot walks down the cost rings on the left while the line climbs towards the patients on the right",
    nt(`Play once without stopping. ${WATCH} Left: weight space, one dot = one line (θ₀, θ₁). Right: data space, the same line on the six patients.`,
       "Eleven steps: two views, line = dot (Lecture 9's three lines), cost rings, start, slopes, step 1, repeat, bottom, exact answer, α too big, α too small.",
       `Same numbers as the slides: first slopes −339.0 and −586.03, first step to (6.78, 11.72), bottom J = ${h[8].J}. Ask: why does the dot first jump up, then slide right?`,
       "Answer: the slope θ₁ is fixed in one step; the height θ₀ then climbs slowly. File: 2-10-gradient-descent-two-spaces-animation.mp4 in 04_visuals."));

  sheetSlide(S, "Six key frames of the video", "2-10-gradient-descent-two-spaces-animation-contact-sheet.png", "Six key frames of the two-spaces gradient descent animation",
    nt("Six key frames for the PDF and for revision.",
       "Point at each: lines as dots, the cost rings, step 1, the walk, the exact answer, and the zig-zag of a too-big step.",
       "Hammer it in: every move of the dot on the left is one new line on the right.",
       "Next we do step 1 by hand with the real numbers."));

  mathRows(S, "Worked example: step 1 by hand", [
    ["errors", "e = 0 − y = " + e0.map((v) => M(v)).join("  "), 16],
    ["slope θ₀", `2 × mean(e) = 2 × (${M(-sy)} ÷ 6) = ${f1(L.grad1[0])}`, 17],
    ["slope θ₁", `2 × mean(e·x) = 2 × (${M(-L.sum_xy)} ÷ 6) = ${f2(L.grad1[1])}`, 17],
    ["new θ₀", `0 − 0.02 × (${f1(L.grad1[0])}) = ${f2(h[1].t0)}`, 18], ["new θ₁", `0 − 0.02 × (${f2(L.grad1[1])}) = ${f2(h[1].t1)}`, 18],
    ["cost", `J: ${th(L.J0)} → ${th(h[1].J)}`, 20, true]],
    nt("Start flat: θ₀ = θ₁ = 0, so ŷ = 0 and each error is just −y.",
       `Slope for θ₀: the six errors add to ${M(-sy)}; mean ${f1(-sy / 6)}; times 2 = ${f1(L.grad1[0])}.`,
       `Slope for θ₁: e·x adds to ${M(-L.sum_xy)} (since e = −y); times 2, divided by 6 = ${f2(L.grad1[1])}.`,
       `Both slopes negative, so both θ grow. One step cuts J from ${th(L.J0)} to ${th(h[1].J)}.`),
    null, { lw: 1.7, step: 0.62 });

  table(S, "200 steps: the cost keeps falling", [["step", "θ₀", "θ₁", "cost J"],
    ...h.map((r) => [String(r.step), f2(r.t0), f3(r.t1), th(r.J)])],
    nt("Each row is the line after that many steps. θ₁ is right after about 3 steps; θ₀ needs many more.",
       "Big drops at first, tiny drops near the bottom. We stop when J hardly changes.",
       `After 200 steps J = ${h[8].J}, the same as the best line from Lecture 9.`,
       "Formal name: convergence. A full pass that updates θ once is one iteration."), null, { rowH: 0.36, fs: 14, colW: [1.5, 2.5, 2.5, 2.5] });

  picture(S, "2-10-learning-rate.png", "Cost after 30 steps for three step sizes: too small crawls, too big explodes",
    nt(`When it fails: the step size. α = 0.002 crawls: J is still ${th(last("0.002"), 0)} after 30 steps.`,
       `α = 0.02 works: J = ${th(last("0.02"), 0)}. α = 0.04 is too big: each step jumps past the bottom, J = ${th(last("0.04"), 0)}.`,
       "If your cost goes up step after step, make α smaller.",
       "Also: gradient descent can stop in a dip that is not the lowest. For MSE the bowl has one bottom, so that is safe."));

  mathRows(S, "Normal equation: jump straight to the bottom", [
    ["formula", "θ = (XᵀX)⁻¹ Xᵀy", 22, true], ["symbols", "Xᵀ = X turned on its side; ⁻¹ = inverse", 16],
    ["one feature", `θ₁ = Σxy ÷ Σx² = ${L.sum_xy} ÷ ${L.sum_x2}`, 18], ["result", `θ₁ = ${ne.t1},  θ₀ = mean(y) = ${ne.t0c}`, 18, true]],
    nt("At the bottom of the bowl every slope is zero. Solving 'slope = 0' gives a formula: the normal equation.",
       "X is the data table with a column of 1s; Xᵀ (X transpose) swaps rows and columns; ⁻¹ is the matrix inverse.",
       `With one centred feature it becomes simple: θ₁ = Σxy ÷ Σx² = ${ne.t1}, and θ₀ = the mean of y = ${ne.t0c}.`,
       `Gradient descent after 200 steps gave ${f2(h[8].t0)} and ${f3(h[8].t1)}: the same line.`), null, { lw: 2.0, step: 0.8 });

  table(S, "Steps or formula: which one when?", [["", "Gradient descent", "Normal equation"],
    ["How", "many small steps", "one formula"], ["Needs α", "yes", "no"],
    ["100,000 features", "fine", "slow: big inverse"], ["Our six patients", `${f2(h[8].t0)}, ${f3(h[8].t1)}`, `${f2(ne.t0c)}, ${f3(ne.t1)}`],
    ["Used for", "logistic reg., neural nets", "small linear regression"]],
    nt("The normal equation is exact and needs no α, but inverting XᵀX gets very slow with many features.",
       "Gradient descent works for any size and for models with no formula at all, like logistic regression.",
       "scikit-learn's LinearRegression uses an exact solver; SGDRegressor uses gradient steps.",
       "Rule of thumb: small linear problem, use the formula; big or non-linear, use steps."), null, { colW: [2.4, 3.3, 3.3] });

  const RW = L.raw;
  picture(S, "2-10-fails-raw.png", "Cost against step: raw BMI with a small step stays stuck at 745.8; centred x reaches 120.2",
    nt("It fails here: the same rule on raw BMI (20 to 35) instead of centred x (−7.3 to 7.6).",
       `α = 0.02 explodes (J about 10³⁴ after 10 steps); even α = 0.002 explodes. α = 0.001 survives but is stuck at J = ${th(RW.small.J)} after 200 steps.`,
       `Centred x with α = 0.02 reaches J = ${h[8].J}. Big feature values make the bowl a long thin valley: steep one way, nearly flat the other.`,
       "Use instead: centre or scale the features (StandardScaler, Lecture 12), or the normal equation when the problem is small."));

  codeSlide(S, "Gradient descent and scikit-learn, in Python", N.L10.py,
    nt("This is the whole of gradient descent: errors, then two updates, inside a loop of 200 steps.",
       "The last line fits the exact line with scikit-learn on the same centred x.",
       "Both print the same slope; θ₀ differs in the second decimal because we stopped after 200 steps.",
       "In the notebook: change alpha to 0.04 and print the cost every 5 steps. Watch it explode."));

  bridge(S, "Lecture 11: Logistic regression", "Not 'how much?' but 'yes or no?' The line's value goes through an S-curve to become a chance.",
    nt("So far the output was a number. Many questions want a class: spam or not, malignant or benign.",
       "Next lecture: logistic regression. Same weighted sum θᵀx, then a squashing curve called the sigmoid.",
       "It has no normal equation, so gradient descent is how it learns.",
       "Homework: do step 2 by hand from θ = (6.78, 11.72)."));

  threeThings(S, [["Update rule", "θ ← θ − α·slope"], ["Step size α", "Too big explodes; too small crawls."],
    ["Two routes", "Many steps, or one formula."]],
    nt("Ask three students to say one each.",
       "1: each step moves θ against the slope of the cost.",
       "2: α decides the step length; watch the cost to pick it.",
       "3: gradient descent and the normal equation reach the same line here."));

  mcq(S, 1, "θ = 2, slope of J = −50, α = 0.1. What is the new θ?", ["−3", "7", "2.5", "−5"], 1,
    nt("Answer: B. θ − α × slope = 2 − 0.1 × (−50) = 2 + 5 = 7.",
       "A adds the step in the wrong direction (2 − 5).",
       "C and D are not produced by the rule at all.",
       "Negative slope means downhill is to the right, so θ grows."));
  mcq(S, 2, "Your cost J goes UP after every step. The most likely cause?", ["α is too big", "α is too small", "Too many patients", "Using MSE"], 0,
    nt("Answer: A. A step that is too long jumps past the bottom and lands higher on the other side.",
       "B: a tiny α makes J fall slowly, but it still falls.",
       "C: more data does not make the cost rise.",
       "D: MSE is a fine cost; the problem is the step size."));
  mcq(S, 3, "Which method gives the exact best line in one calculation?", ["Gradient descent", "200 more steps", "The normal equation", "A bigger α"], 2,
    nt("Answer: C. The normal equation solves 'slope = 0' directly: θ = (XᵀX)⁻¹Xᵀy.",
       "A and B approach the answer step by step; they get very close but take many steps.",
       "D: a bigger α can overshoot and blow up.",
       "Gradient descent wins when there are very many features."));

  readMore(S, [["Main", BOOKS.geron + ", Ch. 4"], ["Also", BOOKS.esl + ", Sec. 3.2"], ["Deeper", BOOKS.goodfellow + ", Sec. 4.3"],
    ["Plan book", BOOKS.murphy + ", Ch. 7"]],
    `${DATA.diabetes}. Video watermark: the lecturer's own photo.`,
    nt("Géron Chapter 4 shows batch, stochastic and mini-batch gradient descent with pictures and code.",
       "Hastie et al. Section 3.2 derives least squares and the normal equation.",
       "Goodfellow et al. Section 4.3 explains gradient-based optimisation for deep learning.",
       "The two animations (old: one view; new: two spaces) and their number scripts are in 04_visuals."));
}

// =====================================================================
// LECTURE 11: logistic regression: sigmoid, decision boundary, log loss (ILO 2.3)
// =====================================================================
function lecture11() {
  const S = "Lecture 11 · Logistic regression";
  const L = N.L11, t0 = L.th0, t1 = L.th1;
  const zs = L.ex.map((e) => Number((t0 + t1 * e.r).toFixed(2)));
  zs.forEach((z, i) => { near(z, L.ex[i].z, 0.011); near(sig(z), L.ex[i].p, 0.0015); });
  near(-t0 / t1, L.boundary, 0.006);
  const ll = L.ex.map((e, i) => (L.ll3.labels[i] ? -Math.log(e.p) : -Math.log(1 - e.p)));
  ll.forEach((v, i) => near(v, L.ll3.each[i], 0.002)); near(ll.reduce((a, b) => a + b) / 3, L.ll3.mean, 0.002);

  titleSlide(S, "Logistic regression: from a line to a yes/no answer", 11,
    nt("Today we move from 'how much?' to 'yes or no?'.",
       "Logistic regression keeps the weighted sum of Lecture 9 and passes it through an S-shaped curve.",
       `Our example: ${L.n} real tumours from a breast cancer study. Is a tumour malignant (cancer) or benign (harmless)?`,
       "We learn the sigmoid, the decision boundary and the cost called log loss."));

  hook(S, "Your weather app says 70% rain", "70%", "a chance first, then you decide: umbrella or not",
    [["chance of rain"], ["≥ 50%?"], ["take umbrella", "hot"]], "A chance, then a yes/no decision.",
    nt("Ask: what does 70% rain mean on your phone? It is a chance, not a yes or no.",
       "You turn it into a decision yourself: above some cut-off, you carry an umbrella.",
       "Logistic regression works the same way: it outputs a chance between 0 and 1, then a class.",
       "The default cut-off is 0.5."), "Logistic regression does this.");

  trans(S, "From numbers to classes", "Last time (Lecture 10)", "Gradient descent fits a line.",
    "Today (Lecture 11)", "Turn the line into a chance.",
    nt("Lectures 9 and 10: a line ŷ = θ₀ + θ₁x and gradient descent to fit it.",
       "Lecture 2 introduced classification: the label is a class, like spam or not spam.",
       "Today we reuse the line, but its output becomes a chance of class 1.",
       "First, why not just use the straight line?"), "Why a new model?");

  cards(S, "Why logistic regression", [["Yes/no is everywhere", "Spam, fraud, disease."], ["It gives a chance", "Not only a label."],
    ["Base of neural nets", "One neuron = this (L35)."]],
    nt("Many real questions are yes/no: is this mail spam, is this payment fraud, is this tumour malignant?",
       "A chance is more useful than a bare label: a doctor treats p = 0.51 and p = 0.99 differently.",
       "And one neuron in a neural network with a sigmoid is exactly logistic regression (Lecture 35).",
       "The definition, with one input and one output."), null, { num: true, hot: 1 });

  picture(S, "2-11-definition.png", "A tumour of radius 18 goes in; the S-curve gives p = 0.965; the class is malignant",
    nt(`Definition. Input: one tumour's mean radius, 18. Output: the chance it is malignant, p = ${L.ex[2].p}, so class 1.`,
       "Logistic regression = a linear model whose output passes through the sigmoid, giving a chance from 0 to 1.",
       `Learned from ${L.n} real tumours: ${L.n_mal} malignant, ${L.n_ben} benign. Data: Breast Cancer Wisconsin, UCI.`,
       "Class 1 = malignant, class 0 = benign. Cut-off: class 1 if p ≥ 0.5."));

  outcomes(S, ["Turn a line into a chance", "z, then σ(z), then a class."], ["Boundary and log loss", "Where p = 0.5; cost of mistakes."], "2.3", "CO2");

  unitMap(S, MAP, 2, nt("Third bubble: the line learns to classify.",
    "Lecture 12 does it in scikit-learn with penalties and with more than two classes.",
    "Then trees (13, 14), nearest neighbours, SVM and Bayes.",
    "All of these are classifiers; only Lectures 9 and 10 predicted numbers."), "Today: the line classifies.");

  picture(S, "2-11-why-not-line.png", "A straight line fitted to 0/1 labels gives values below 0 and above 1; the S-curve stays inside",
    nt(`Try a straight line on 0/1 labels. At radius 8 it says ${f2(L.lin01.at8)}; at radius 25 it says ${f2(L.lin01.at25)}.`,
       "A chance cannot be below 0 or above 1. The straight line breaks the rule.",
       "The S-curve on the right bends to stay between 0 and 1.",
       "That S-curve is the sigmoid."));

  picture(S, "2-11-sigmoid.png", "The sigmoid curve with marked points at z = −4, −2, 0, 2, 4",
    nt("The sigmoid: σ(z) = 1 / (1 + e^(−z)). σ is the Greek letter sigma; e ≈ 2.718.",
       "z is the line's value: z = θ₀ + θ₁x. Any number goes in; a number between 0 and 1 comes out.",
       `σ(0) = 0.5. σ(2) = ${L.sig[3][1]}, σ(−2) = ${L.sig[1][1]}. Far out it flattens near 1 or near 0.`,
       "So: logistic regression = linear regression + sigmoid."));

  mathRows(S, "Worked example: three tumours", [
    ["model", `z = ${f3(t0)} + ${f3(t1)} × radius`, 18],
    ["radius 12", `z = ${f2(zs[0])} → p = ${f3(L.ex[0].p)} → benign`, 18],
    ["radius 15", `z = ${f2(zs[1])} → p = ${f3(L.ex[1].p)} → malignant`, 18],
    ["radius 18", `z = ${f2(zs[2])} → p = ${f3(L.ex[2].p)} → malignant`, 18], ["rule", "class 1 if p ≥ 0.5", 20, true]],
    nt(`These θ values were learned from all ${L.n} tumours: θ₀ = ${f3(t0)}, θ₁ = ${f3(t1)}.`,
       `Radius 12: z = ${f3(t0)} + ${f3(t1)} × 12 = ${f2(zs[0])}. Put it in the sigmoid: p = ${f3(L.ex[0].p)}. Benign.`,
       `Students: do radius 15 on a calculator. z = ${f2(zs[1])}, p = ${f3(L.ex[1].p)}: just over 0.5, so malignant, but unsure.`,
       "A big positive z means a sure 'yes'; a big negative z means a sure 'no'."), null, { lw: 1.9, step: 0.72 });

  mathRows(S, "Decision boundary: where p = 0.5", [
    ["p = 0.5", "exactly when z = 0", 19], ["z = 0", `${f3(t0)} + ${f3(t1)} × radius = 0`, 19],
    ["solve", `radius = ${f3(-t0)} ÷ ${f3(t1)} = ${L.boundary}`, 19],
    ["rule", `radius > ${L.boundary} → malignant`, 21, true]],
    nt("p = 0.5 exactly when z = 0, because σ(0) = 0.5.",
       `So the boundary is where the line's value is zero: radius = −θ₀ / θ₁ = ${L.boundary}.`,
       "Formal name: the decision boundary. One side is class 1, the other class 0.",
       "With one feature the boundary is a single point; with two features it is a line."), "With two features: a line.");

  picture(S, "2-11-boundary-2d.png", "569 tumours by radius and texture with a straight boundary line between benign and malignant",
    nt(`Two features: radius and texture. z = θ₀ + θ₁·radius + θ₂·texture, with θ = (${L.two.t.map(f3).join(", ")}).`,
       "The boundary z = 0 is now a straight line in the plane. Left: benign. Right: malignant.",
       `It gets ${pc(L.two.acc)} of the ${L.n} tumours right; with radius alone, ${pc(L.acc)}.`,
       "Key fact: logistic regression's boundary is always straight (a line, a plane). Remember this for the failure case."));

  const Co = L.coin, Ti = L.tiny, Dg = L.digits, P = L.pdf, EL = L.err_loss, V = L.versi;
  near(Math.pow(0.4, 4) * Math.pow(0.6, 6), Co.L04, 1e-6); near(4 * Math.log(0.4) + 6 * Math.log(0.6), Co.logL04, 0.002);
  near(-Co.logL04 / 10, Co.mean_nll, 0.001);
  EL.rows.forEach((r) => near(r.y ? -Math.log(r.p) : -Math.log(1 - r.p), r.loss, 0.006)); // p is rounded to 3 places
  picture(S, "2-11-pdf-prob-lik.png", "Three panels: the height of a normal curve, the shaded area between 11 and 13, and a likelihood curve over the mean",
    nt(`How do we score a model that gives chances? First, three words. Data: ${P.n} real benign tumours' radius, a normal (bell) curve with mean μ = ${P.mu}, spread σ = ${P.sd}.`,
       `1 PDF (probability density function): the curve's HEIGHT. At radius 12 the height is ${P.h12}. Not a chance: in other units the same curve peaks at ${P.hpeak10}, above 1.`,
       `2 Probability: the AREA under the curve. Radius between 11 and 13: area ${P.area}. The real share in the data is ${P.share}: close.`,
       `3 Likelihood: the DATA stays fixed (5 real radii) and the parameter μ slides. L(μ) = product of the 5 heights. Best μ = ${P.mu_best}, the mean of the five.`));

  videoSlide(S, "Watch: likelihood and the log (90 s)", "2-11-likelihood-and-log-animation.mp4",
    "2-11-likelihood-and-log-animation-cover.png", "A frame of the animation: ten tumour chips, their chances for p = 0.4, and the likelihood curve with its peak at 0.4",
    nt(`Play once without stopping. ${WATCH} Ten real tumours: 4 malignant, 6 benign. Model: each is malignant with chance p.`,
       `Ten steps: data, guess p, multiply, slide p, peak, too tiny, log, same peak, flip, log loss. Peak at p = 0.4 with L = ${Co.L04}.`,
       `log L = 4 × log 0.4 + 6 × log 0.6 = ${M(Co.logL04)}. Divide −log L by 10: ${Co.mean_nll}, the log loss.`,
       "Pause on 'Slide p' and say it twice: probability = parameter fixed, data varies; likelihood = data fixed, parameter varies."));

  sheetSlide(S, "Six key frames of the video", "2-11-likelihood-and-log-animation-contact-sheet.png", "Six key frames of the likelihood and log animation",
    nt("Six key frames for the PDF and for revision.",
       "Point at each: guess p, the curve building, the peak at 0.4, the product melting to zero, the same peak after log, the log loss.",
       "Ask a student: which stays fixed in likelihood, the data or p? (The data.)",
       "Next: the four reasons for the log, with numbers."));

  picture(S, "2-11-why-log-tiny.png", "Bars of how many zeros the product has for 10, 50, 100 and 569 tumours, with the float32 and float64 limits",
    nt(`Why log, reason 1: every tumour multiplies in one more number below 1. For all 569 tumours the product is about 10 to the power ${M(Ti.log10_all)}.`,
       `float32 (used on GPUs) can only go to about 45 zeros: the product becomes 0.0 after ${Ti.f32_zero_at} tumours. float64 stops near 324 zeros.`,
       `Real test: ${th(Dg.n, 0)} digit images, each given its share (about 1 in 10): np.prod gives 0.0, but the sum of logs is ${th(Dg.logsum)}.`,
       "Reason 2: log(a × b × c) = log a + log b + log c. A sum of logs never vanishes. Formal name: underflow."));

  picture(S, "2-11-why-log-peak.png", "Likelihood, log-likelihood and minus log-likelihood over p, all with their best point at p = 0.4",
    nt(`Reason 3: log only grows (it is increasing), so the best p stays the same: both curves peak at p = 0.4. L = ${Co.L04}, log L = ${M(Co.logL04)}.`,
       "Reason 4: flip the sign. −log L is a bowl: we can walk down it with gradient descent (Lecture 10).",
       `Divide by the number of tumours: ${M(-Co.logL04)} ÷ 10 = ${Co.mean_nll}. That average is the log loss.`,
       "Hammer it: log gives no underflow, the same peak, and a bowl to descend."));

  mathRows(S, "Log loss = −log likelihood ÷ n", [
    ["formula", "L = −[ y·log p + (1 − y)·log(1 − p) ]", 17], ["if y = 1", "L = −log p", 19], ["if y = 0", "L = −log(1 − p)", 19],
    ["3 tumours", `${ll.map((v) => v.toFixed(3)).join(" , ")}  (labels 0, 1, 1)`, 17], ["mean", `log loss = ${f3(L.ll3.mean)}`, 21, true]],
    nt("Now each tumour gets its OWN chance p from the sigmoid. Log loss (also called cross-entropy) is the mean −log of the chance given to the TRUE label.",
       "If the true class is 1, the loss is −log p: small when p is near 1, huge when p is near 0.",
       `Example: suppose three tumours (radius 12, 15, 18) were benign, malignant, malignant (example labels). Losses ${ll.map((v) => v.toFixed(3)).join(", ")}; mean ${f3(L.ll3.mean)}.`,
       "Smallest log loss = largest likelihood. Learning = walk down this bowl by gradient descent (no exact formula here)."), null, { lw: 1.9, step: 0.72 });

  picture(S, "2-11-error-vs-loss.png", "Five real tumours: 0-1 error counts two mistakes; log loss also punishes the sure-and-wrong tumour with 2.24",
    nt("Error versus loss again, now for classes. 0-1 error: 1 if the class is wrong, else 0. It only counts mistakes.",
       `Log loss also counts how sure the model was. Tumour 4 is wrong but unsure (loss ${EL.rows[3].loss}); tumour 5 is sure and wrong (loss ${EL.rows[4].loss}).`,
       `On all 569 tumours: error rate ${EL.all_err} (the share of mistakes), log loss ${EL.all_loss}. We report error; we train on loss.`,
       "Why train on loss? 0-1 error is flat with jumps, so it has no useful slope. Log loss is smooth: gradient descent can use it."));

  codeSlide(S, "Logistic regression on 569 tumours, in Python", N.L11.py,
    nt("We flip the labels so that 1 = malignant, the class we care about.",
       "fit() learns θ₀ and θ₁ by minimising log loss. predict_proba gives the chance of each class; [0, 1] picks class 1.",
       "The printed chances match our hand-worked slide: 0.056, 0.562, 0.965.",
       "Notebook task: add texture as a second feature and print the accuracy."));

  picture(S, "2-11-fails-versicolor.png", "Iris petals: versicolor sits in a middle band; logistic regression gets 57.6%, a tree 95.9%",
    nt("It fails here, on real data: 'is this iris a versicolor?' from petal length and width. Versicolor sits in a middle band between the other two kinds.",
       `One straight boundary cannot cut out a band. Over ${V.splits} random splits (${V.test} test flowers each): logistic regression ${pc(V.mean.logistic)}, worse than always saying 'no' (${pc(V.base)}).`,
       `Use instead: a decision tree (Lecture 13) gets ${pc(V.mean.tree)}; a curved SVM (Lecture 18) gets ${pc(V.mean.svm)}.`,
       "Lesson: logistic regression's boundary is always straight. Next lecture handles many classes with one-vs-rest."));

  bridge(S, "Lecture 12: Logistic regression in practice", "Real data has many features. Penalties (L1, L2) keep weights small, and one-vs-rest handles three or more classes.",
    nt("Today: one or two features, two classes.",
       "Next: all 30 features of the tumour data, the penalty setting C, and L1 versus L2.",
       "And three classes with the iris flowers, using one yes/no model per class.",
       "Homework: compute p for radius 14 and say which class."));

  threeThings(S, [["Sigmoid", "p = σ(z); boundary where z = 0."], ["Likelihood", "Data fixed; slide the parameter."],
    ["Why log", "No underflow, same peak, a bowl."]],
    nt("Ask three students to say one each.",
       `1: z = θ₀ + θ₁x, then p = σ(z); the boundary is z = 0 (radius ${L.boundary}).`,
       "2: probability: parameter fixed, data varies. Likelihood: data fixed, parameter varies. PDF height is not a chance; area is.",
       `3: log stops underflow, keeps the same best p, and −log likelihood ÷ n is the log loss we minimise (${Co.mean_nll} for the 10 tumours).`));

  mcq(S, 1, "What is σ(0), the sigmoid of zero?", ["0", "1", "−1", "0.5"], 3,
    nt("Answer: D. σ(0) = 1 / (1 + e⁰) = 1 / 2 = 0.5.",
       "A and B are the limits far to the left and far to the right, never reached.",
       "C: the sigmoid is never negative.",
       "This is why the boundary is where z = 0."));
  mcq(S, 2, "A tumour is benign (y = 0) but the model says p = 0.9. The log loss is…", ["about 2.303: large", "about 0.105: small", "exactly 0", "exactly 0.5"], 0,
    nt("Answer: A. For y = 0 the cost is −log(1 − p) = −log(0.1) = 2.303. Sure and wrong.",
       "B uses −log(0.9): that is the cost if the tumour were malignant.",
       "C: the cost is 0 only for a perfect, certain answer.",
       "D confuses the chance 0.5 with the cost."));
  mcq(S, 3, "Why do we take the log of the likelihood?", ["To move the best parameter", "A product of many chances underflows to 0", "To make chances bigger than 1", "Because log is decreasing"], 1,
    nt(`Answer: B. Many chances below 1 multiplied together become too small to store (float32: 0.0 after ${Ti.f32_zero_at} tumours). A sum of logs is safe.`,
       "A: log only grows, so the best parameter does NOT move. That is why the log is allowed.",
       "C: log of a chance is never above 0; it does not make chances bigger.",
       "D: log is increasing, not decreasing; an increasing function keeps the same peak."));

  readMore(S, [["Main", BOOKS.murphy + ", Ch. 8"], ["Also", BOOKS.esl + ", Sec. 4.4"], ["Python", BOOKS.geron + ", Ch. 4"],
    ["Deeper", BOOKS.bishop + ", Sec. 4.3"]],
    `${DATA.cancer}; ${DATA.iris}; ${DATA.digits}.`,
    nt("Murphy Chapter 8 is a full chapter on logistic regression.",
       "Hastie et al. Section 4.4 compares it with other linear classifiers.",
       "Géron Chapter 4 ends with logistic regression in scikit-learn; Bishop 4.3 gives the theory.",
       "Our numbers come from make_numbers_a.py in 04_visuals/code."));
}

// =====================================================================
// LECTURE 12: logistic regression in Python, L1/L2, one-vs-rest (ILO 2.4)
// =====================================================================
function lecture12() {
  const S = "Lecture 12 · Regularisation, one-vs-rest";
  const L = N.L12, LL = L.l1l2, O = L.ovr, fits = L.fits;
  assert(LL.nz_l1 < LL.nz_l2 && LL.nz_l2 === 30 && L.dead.nz === 0); near(L.dead.acc, L.dead.share_benign, 1e-9);
  const ps = O.models.map((m) => sig(m.b + m.w[0] * O.xnew[0] + m.w[1] * O.xnew[1]));
  ps.forEach((p, i) => near(p, O.p[i], 0.002)); assert(O.pick === "virginica");
  const Cs = ["0.01", "0.1", "1.0", "10.0", "100.0"];

  titleSlide(S, "Logistic regression in practice: penalties and many classes", 12,
    nt("Last lecture: logistic regression on one or two features. Today: the real tools.",
       "First, regularisation: a penalty that keeps weights small so the model does not memorise.",
       "Then L1 versus L2, two kinds of penalty, on all 30 tumour features.",
       "Last, more than two classes with one-vs-rest, on the iris flowers."));

  hook(S, "Selectors pick 15 from hundreds of cricketers", "15", "a squad is small on purpose: only the most useful players",
    [["hundreds of players"], ["keep the useful"], ["drop the rest", "hot"]], "A model with 30 features needs the same discipline.",
    nt("Ask: why is a World Cup squad only 15 players, not every good player in the country?",
       "Each extra player costs money and confuses the plan. Selectors keep only the useful ones.",
       "A model with many features faces the same choice. Too many weights, and it memorises noise.",
       "Today's tools: a penalty that keeps weights small, or drops features completely."), "Today: penalties.");

  trans(S, "From one feature to thirty", "Last time (Lecture 11)", "Sigmoid, boundary, log loss.",
    "Today (Lecture 12)", "Penalties, L1/L2, three classes.",
    nt("Lecture 11: z = θᵀx, p = σ(z), boundary at z = 0, learned by minimising log loss.",
       "Lecture 5 warned about overfitting: memorising the training data instead of learning.",
       "Today we add a penalty to the cost to fight overfitting, and extend to three or more classes.",
       "From here on we write w (weights) for θ₁, θ₂, … and b (bias) for θ₀, as scikit-learn does."), "Why penalise weights?");

  cards(S, "Why we need penalties", [["Many features", "Weights can chase noise."], ["Small weights generalise", "Smoother, calmer model."],
    ["Fewer features", "Easier to explain."]],
    nt("With 30 features and a few hundred rows, the model can make some weights huge to fit odd rows exactly.",
       "Huge weights make the chance jump from 0 to 1 over a tiny change: overconfident on new data.",
       "A penalty adds a cost for big weights, so the model only uses them when the data really needs them.",
       "Some penalties even set useless weights to exactly zero: the model picks its own features."), "Definition: one input, one output.", { num: true, hot: 0 });

  definition(S, "Regularisation: definition", "Regularisation: a penalty for big weights keeps the model simple.",
    "Input", "30 features\nC = 0.1, L1", "logistic regression + penalty", "Output",
    `${LL.nz_l1} of 30 weights\ntest ${pc(LL.acc_l1)}`,
    nt("Definition with one input and one output. Input: all 569 tumours with 30 measured features.",
       `Method: logistic regression with an L1 penalty, C = 0.1. Output: only ${LL.nz_l1} of the 30 weights are not zero.`,
       `And it still gets ${pc(LL.acc_l1)} of 143 unseen test tumours right.`,
       "Regularisation is the formal name; 'penalty' is the plain word."));

  outcomes(S, ["Tune C, L1 and L2", "Read the weights and the boundary."], ["Handle three or more classes", "One-vs-rest: highest chance wins."], "2.4", "CO2");

  unitMap(S, MAP, 3, nt("Fourth bubble: the last lecture on lines.",
    "After today, trees (13, 14) bring a completely different idea: questions instead of weights.",
    "The penalty idea returns later: in SVM (C again, Lecture 18) and in Lecture 32 (L1, L2, Elastic Net).",
    "One-vs-rest also works for any yes/no model, not only logistic regression."), "Today: penalties and classes.");

  mathRows(S, "The penalised cost", [
    ["cost", "C × (sum of log losses) + penalty", 19, true], ["L2 (ridge)", "penalty = ½ (w₁² + w₂² + …)", 19],
    ["L1 (lasso)", "penalty = |w₁| + |w₂| + …", 19], ["C", "big C: trust the data; small C: penalise more", 17],
    ["b (bias)", "not penalised", 17]],
    nt("scikit-learn's cost: C times the total log loss, plus a penalty on the weights.",
       "L2 adds the squares of the weights: big weights cost a lot. L1 adds their sizes (|w| means 'drop the minus sign').",
       "C is the inverse of the penalty strength. Small C = strong penalty = small weights.",
       "The two knobs in scikit-learn are C and l1_ratio."), null, { lw: 2.1, step: 0.74 });

  picture(S, "2-12-c-effect.png", "Three panels for C = 0.01, 1 and 100: weights grow and the boundary sharpens as C grows",
    nt("40 real tumours, two scaled features. Shading = chance of malignant.",
       `C = 0.01: weights (${fits["0.01"].w.map(f2).join(", ")}): pale shading, unsure, only ${pc(fits["0.01"].acc)} right.`,
       `C = 1 and C = 100: weights grow to (${fits["100.0"].w.map(f2).join(", ")}), shading turns sharp, all 40 right.`,
       "Big C fits these 40 tightly; on new tumours a middle C is often safer. Cross-validation (Lecture 43) picks it."));

  picture(S, "2-12-interactive-preview.png", "Preview of the interactive page: a slider for C, the boundary and the weights",
    nt("Open 2-12-logistic-boundary-interactive.html in any browser. No internet needed.",
       "Drag the C slider from 0.01 to 100 and watch the line turn and the shading sharpen.",
       "The page fits the model itself; its numbers match scikit-learn for C = 0.01, 1 and 100.",
       "Ask: at what C does the accuracy first reach 100%? (Between 0.1 and 1.)"));

  table(S, "Bigger C, bigger weights", [["C", "weight, radius", "weight, texture", "right on the 40"],
    ...Cs.map((c) => [String(Number(c)), f3(fits[c].w[0]), f3(fits[c].w[1]), pc(fits[c].acc)])],
    nt("The same 40 tumours, five values of C. Read down the columns.",
       "Both weights grow as the penalty weakens. Radius always gets the bigger weight: it matters more.",
       "Accuracy climbs from 62.5% to 100% and then stays: past C = 1 the extra weight only adds confidence.",
       "These numbers are the ones the interactive page shows."), null, { colW: [1.5, 2.5, 2.5, 2.5] });

  picture(S, "2-12-l1-l2.png", "Bar charts of 30 weights: L2 keeps all 30, L1 keeps 7 and sets 23 to zero",
    nt(`All 30 features, scaled, C = 0.1. L2 keeps all 30 weights, just small. L1 keeps ${LL.nz_l1} and sets the rest to exactly 0.`,
       `Test accuracy: L2 ${pc(LL.acc_l2)}, L1 ${pc(LL.acc_l1)}. L1 gives up a little accuracy for a much simpler model.`,
       `L1 kept: ${LL.kept_l1.slice(0, 4).join(", ")} and 3 more.`,
       "So L1 does feature selection by itself."));

  const SH = L.shape, PA = L.paths, FX = L.fix;
  picture(S, "2-12-diamond-circle.png", "Two panels of weight space: the L1 diamond touches the cost rings at a corner where one weight is 0; the L2 circle touches on a smooth side",
    nt("Why does L1 give exact zeros? Picture two weights: w₁ for BMI, w₂ for blood pressure (diabetes data, linear regression, features scaled). Rings = equal cost.",
       "The penalty allows only weights inside a shape: |w₁| + |w₂| ≤ t is a diamond (L1); w₁² + w₂² ≤ t² is a circle (L2).",
       `The best allowed point is where a ring first touches the shape. The diamond is touched at a corner: (${f1(SH.lasso[0])}, 0), so w₂ = 0 exactly.`,
       `The circle has no corners: it is touched on a smooth side, (${f1(SH.ridge[0])}, ${f1(SH.ridge[1])}): both weights stay, only smaller. Use L2 by default; L1 for a short list. Scale features first.`));

  picture(S, "2-12-paths.png", "Each of the 10 diabetes weights as the penalty grows: lasso weights hit zero one by one, ridge weights shrink but stay",
    nt(`Same idea on all 10 diabetes features. λ (lambda) = penalty strength; in scikit-learn Lasso and Ridge call it alpha, and for logistic regression C = 1/λ.`,
       `Left, lasso (L1): as λ grows, weights hit exactly 0 one by one. At the red line ${PA.zeros_l} of 10 are 0; it keeps ${PA.kept_l.join(", ")}.`,
       `Right, ridge (L2): every weight shrinks towards 0 but none reaches it: ${PA.zeros_r} of 10 are 0 at the red line.`,
       "Lasso does feature selection by itself. Elastic Net mixes both (Lecture 32)."));

  codeSlide(S, "L1 and L2 on all 30 features, in Python", N.L12.py,
    nt("StandardScaler puts every feature on one scale; we fit it on the training rows only.",
       "l1_ratio = 0 means pure L2; l1_ratio = 1 means pure L1. solver='liblinear' supports both.",
       `Output: L2 keeps 30 weights, L1 keeps ${LL.nz_l1}; accuracy ${pc(LL.acc_l2)} and ${pc(LL.acc_l1)} on 143 test tumours.`,
       "Version note: this is scikit-learn 1.10 style. On older versions write penalty='l1' or 'l2' instead of l1_ratio."));

  picture(S, "2-12-ovr.png", "Iris petals with three one-vs-rest boundaries and a new flower marked by a star",
    nt("Three classes of iris flower: setosa, versicolor, virginica. Two features: petal length and width.",
       "One-vs-rest (OvR): train three yes/no models: 'setosa or not', 'versicolor or not', 'virginica or not'.",
       "For a new flower, ask all three. The model with the highest chance wins.",
       "Data: iris, 150 real flowers, R. A. Fisher (1936)."));

  mathRows(S, "Worked example: one new flower", [
    ["new flower", `petal ${O.xnew[0]} cm × ${O.xnew[1]} cm`, 19], ["setosa vs rest", `p = ${f3(O.p[0])}`, 19],
    ["versicolor vs rest", `p = ${f3(O.p[1])}`, 19], ["virginica vs rest", `p = ${f3(O.p[2])}`, 19, true],
    ["answer", "highest chance: virginica", 20, true]],
    nt("Each model computes its own z and sigmoid for this flower.",
       `Setosa says ${f3(O.p[0])}: clearly not. Versicolor says ${f3(O.p[1])}, virginica ${f3(O.p[2])}.`,
       "Highest wins: virginica. It is a close call: this flower sits near the border on the picture.",
       "The three chances need not add to 1 in OvR; scikit-learn can rescale them."), null, { lw: 2.6, step: 0.72 });

  cards(S, "Where this is used today", [["Google ads, 2013", "Click or not: logistic regression."],
    ["Huge feature lists", "Penalty sets most weights to 0."], ["Read it", "McMahan et al., KDD 2013."]],
    nt("A well-known example: Google's paper 'Ad Click Prediction: a View from the Trenches' (McMahan et al., KDD 2013).",
       "It predicts whether a user clicks an ad with logistic regression trained on a very large number of features.",
       "An L1-style penalty keeps most weights at exactly zero, so the model fits in memory and runs fast.",
       "The same simple model you learned today, at a scale of billions of examples."), null, { hot: 0 });

  table(S, "It fails here: C far too small; use a larger C", [["", `C = ${FX.bad_C} (too strong)`, `C = ${FX.good_C} (sensible)`],
    ["non-zero weights", `${FX.bad_nz} of 30`, `${FX.good_nz} of 30`], ["test accuracy", pc(FX.bad_acc), pc(FX.good_acc)],
    ["what it learned", "'always benign'", "a short list of features"], ["finds cancer?", "never", "yes"]],
    nt(`It fails here: with C = ${FX.bad_C} the L1 penalty wins completely. Every weight becomes 0, so z is the bias alone, the same for every tumour.`,
       `Accuracy ${pc(FX.bad_acc)} looks fine, but it equals the share of benign tumours among the 143 test tumours (${pc(L.dead.share_benign)}): the model found no cancer at all.`,
       `Use instead: a weaker penalty, C = ${FX.good_C}: ${FX.good_nz} weights, ${pc(FX.good_acc)} on the same 143 test tumours. Cross-validation (Lecture 43) picks C properly.`,
       "Lesson: too strong a penalty underfits. Always compare with the 'always the biggest class' score."),
    "Always compare with 'always the biggest class'.", { colW: [2.6, 3.2, 3.2], rowH: 0.5 });

  bridge(S, "Lecture 13: Decision trees (ID3)", "No weights, no sigmoid: a chain of yes/no questions, chosen by how much each one clears the confusion.",
    nt("Four lectures on lines are done: linear and logistic regression, gradient descent, penalties.",
       "Lines draw straight boundaries. Next lecture: decision trees, which ask questions instead.",
       "We grow a tree by hand on a 14-day table with entropy and information gain.",
       "Homework: in the interactive page, find the smallest C that gets all 40 right."));

  threeThings(S, [["C", "Small C = strong penalty."], ["L1 vs L2", "Diamond corner: exact 0. Circle: shrink."], ["One-vs-rest", "One model per class; max wins."]],
    nt("Ask three students to say one each.",
       "1: C is the inverse of the penalty strength; scale features first.",
       `2: L1 kept ${LL.nz_l1} of 30 weights; L2 kept all 30, smaller. The diamond's corners make exact zeros.`,
       "3: for k classes, train k yes/no models and pick the highest chance."));

  mcq(S, 1, "You want many weights to become exactly zero. Which penalty?", ["L2", "A bigger C", "L1", "No penalty"], 2,
    nt("Answer: C. L1 pushes weak weights all the way to zero.",
       "A: L2 shrinks weights but almost never makes them exactly zero.",
       "B: a bigger C weakens the penalty, so fewer weights shrink.",
       "D: without a penalty nothing pushes weights to zero."));
  mcq(S, 2, "C = 0.001 makes all weights nearly zero. Why?", ["Small C = strong penalty", "Too few rows", "Small C = weak penalty", "The data is wrong"], 0,
    nt("Answer: A. C is the inverse of the penalty strength: tiny C, huge penalty.",
       "B: we had 426 training rows; the effect comes from C.",
       "C reverses the meaning of C.",
       "D: the same data gives good weights at C = 1."));
  mcq(S, 3, "OvR chances for a flower: 0.000, 0.477, 0.554. Which class?", ["setosa", "versicolor", "none of them", "virginica"], 3,
    nt("Answer: D. One-vs-rest picks the highest chance: virginica with 0.554.",
       "A has the lowest chance.",
       "B is the second highest; close, but not the winner.",
       "C: OvR always picks one class, even when unsure."));

  readMore(S, [["Main", BOOKS.geron + ", Ch. 4"], ["Also", BOOKS.esl + ", Sec. 3.4, 4.4"], ["Deeper", BOOKS.murphy + ", Ch. 13"],
    ["Paper", "McMahan et al., Ad Click Prediction: a View from the Trenches, KDD 2013"]],
    `${DATA.cancer}; ${DATA.iris}; ${DATA.diabetes}.`,
    nt("Géron Chapter 4 covers ridge, lasso and logistic regression in scikit-learn.",
       "Hastie et al. Section 3.4 explains shrinkage (ridge and lasso); Section 4.4 is logistic regression.",
       "Murphy Chapter 13 is about sparse models: why L1 gives exact zeros.",
       "The interactive file is 2-12-logistic-boundary-interactive.html in 04_visuals."));
}

// =====================================================================
// LECTURE 13: decision trees: entropy, information gain, ID3 (ILO 2.5)
// =====================================================================
function lecture13() {
  const S = "Lecture 13 · Decision trees: ID3";
  const L = N.L13, TAB = L.table, ig = L.root_igs;
  const ent = (rows) => { const n = rows.length; if (!n) return 0; const p = rows.filter((r) => r[5] === "Yes").length / n;
    return [p, 1 - p].filter((q) => q > 0).reduce((a, q) => a - q * Math.log2(q), 0); };
  const H0 = ent(TAB), a = -(9 / 14) * Math.log2(9 / 14), b = -(5 / 14) * Math.log2(5 / 14);
  near(H0, L.root.H, 0.001);
  const grp = (v) => TAB.filter((r) => r[1] === v), rest = ["Sunny", "Overcast", "Rain"].reduce((s, v) => s + grp(v).length / 14 * ent(grp(v)), 0);
  near(H0 - rest, ig.Outlook, 0.0006); near(ent(grp("Sunny")), 0.971, 0.0006);
  const order = Object.keys(ig).sort((x, y) => ig[y] - ig[x]);

  titleSlide(S, "Decision trees: ask the best question first", 13,
    nt("Today a completely different kind of model: a decision tree, a chain of yes/no style questions.",
       "No weights, no sigmoid. The tree learns which question to ask first, then next.",
       "We grow a tree by hand with ID3 on a 14-day table, using entropy and information gain.",
       "The table is Mitchell's play-tennis example, a textbook teaching table."));

  hook(S, "Twenty questions: guess anything with yes/no", "20 Q", "each good question cuts the choices in half",
    [["a cricketer?"], ["a bowler?"], ["got it!", "hot"]], "The best first question splits the most.",
    nt("Play one round: I think of a famous person. You may ask only yes/no questions.",
       "Good players ask questions that cut the choices in half: 'Is it a cricketer?' before 'Is it a left-arm spinner?'.",
       "A decision tree is learned twenty questions: it picks the question that clears the most confusion.",
       "Today: how to measure 'clears the most confusion'."), "Today: measure 'best question'.");

  trans(S, "From weights to questions", "Last time (Lecture 12)", "Penalties, L1/L2, one-vs-rest.",
    "Today (Lecture 13)", "A tree of questions, ID3.",
    nt("Lectures 9 to 12 used weights: a weighted sum, then maybe a sigmoid. The boundary was always straight.",
       "Lecture 7 named the inductive bias of trees: short trees, the most useful questions near the top.",
       "Today we build such a tree. It can use words like Sunny or Rain directly, no numbers needed.",
       "Why trees?"), "Why learn trees?");

  cards(S, "Why decision trees", [["Easy to read", "Anyone can follow it."], ["Words or numbers", "No scaling needed."],
    ["Base of forests", "Random forest, boosting (L28, 29)."]],
    nt("A tree is a flowchart. A doctor or a bank officer can check every step.",
       "It takes words like Sunny or Strong directly, and numbers need no scaling.",
       "Random forests and gradient boosting, the strongest tools for table data, are many trees together (Lectures 28 and 29).",
       "The definition, with one input and one output."), null, { num: true, hot: 0 });

  picture(S, "2-13-definition.png", "The 14-day tennis table goes into ID3; a tree with Outlook, Humidity and Wind questions comes out",
    nt("Definition. Input: a table of 14 past days with 4 features and a Yes/No label. Output: a tree of questions.",
       "Decision tree = questions in a chain; each leaf gives the answer. ID3 is one algorithm to grow it (Quinlan, 1986).",
       "A new day: Sunny, Cool, High humidity, Strong wind. Follow Sunny, then High: answer No.",
       "Numbers in brackets: (Yes count / No count) of training days in that leaf."));

  outcomes(S, ["Compute entropy and gain", "By hand on 14 days."], ["Grow a tree with ID3", "Best split, repeat, stop."], "2.5", "CO2");

  unitMap(S, MAP, 4, nt("Fifth bubble: trees. Lecture 14 continues with Gini, CART and pruning.",
    "Then nearest neighbours (15, 16), SVM (17, 18) and Bayes (19, 20).",
    "Trees come back in Unit 3 as bagging, random forests and boosting.",
    "Today is all by hand on one small table."), "Today: trees by hand.");

  picture(S, "2-13-tennis-table.png", "The 14-row play-tennis table: 9 Yes and 5 No",
    nt("Fourteen days. Features: Outlook, Temperature, Humidity, Wind. Label: Play (Yes or No).",
       "This is Table 3.2 of Mitchell's Machine Learning (1997): a made-up teaching table, not real weather records.",
       "Count: 9 Yes, 5 No. If we had to answer with no questions, we would say Yes and be wrong 5 times.",
       "Question: which single feature tells us the most about Play?"));

  picture(S, "2-13-entropy-curve.png", "Entropy curve: 0 for a pure group, 1 for half-half; the root at 0.940",
    nt("We need a number for 'how mixed' a group is. That number is entropy, H.",
       "All Yes or all No: H = 0, nothing left to ask. Half Yes, half No: H = 1, most unsure.",
       `Our 14 days, 9 Yes and 5 No: H = ${f3(H0)}. Quite mixed.`,
       "Entropy comes from information theory (Shannon, 1948): it is measured in bits."));

  mathRows(S, "Worked example: entropy of the 14 days", [
    ["counts", "9 Yes, 5 No out of 14", 19], ["shares", "p₊ = 9/14 = 0.643,  p₋ = 5/14 = 0.357", 18],
    ["formula", "H = −p₊·log₂p₊ − p₋·log₂p₋", 19], ["", `H = ${a.toFixed(4)} + ${b.toFixed(4)} = ${H0.toFixed(4)}`, 19],
    ["entropy", `H(root) = ${f3(H0)}`, 22, true]],
    nt("p₊ is the share of Yes, p₋ the share of No. log₂ is the logarithm to base 2: how many halvings.",
       `First term: −0.643 × log₂(0.643) = −0.643 × (−0.637) = ${a.toFixed(4)}. Second: −0.357 × log₂(0.357) = ${b.toFixed(4)}.`,
       `Add: H = ${f3(H0)}. Calculator tip: log₂(x) = ln(x) ÷ ln(2).`,
       "A pure group gives 0 because log₂(1) = 0."), null, { lw: 1.6, step: 0.74 });

  mathRows(S, "Worked example: gain of asking Outlook", [
    ["Sunny (5)", "2 Yes, 3 No → H = 0.971", 18], ["Overcast (4)", "4 Yes, 0 No → H = 0", 18], ["Rain (5)", "3 Yes, 2 No → H = 0.971", 18],
    ["after", `5/14 × 0.971 + 4/14 × 0 + 5/14 × 0.971 = ${f3(rest)}`, 17], ["IG(Outlook)", `${H0.toFixed(4)} − ${rest.toFixed(4)} = ${f3(ig.Outlook)}`, 20, true]],
    nt("Ask Outlook: the 14 days fall into three groups. Find the entropy of each group.",
       "Weight each group by its size: 5 of 14 days are Sunny, and so on. That gives the entropy after the question.",
       `Information gain = entropy before − entropy after = ${f3(ig.Outlook)}. Gain = how much less mixed we became.`,
       "Students: do Wind on paper. Weak: 6 Yes, 2 No. Strong: 3 Yes, 3 No. You should get 0.048."), null, { lw: 2.0, step: 0.72 });

  picture(S, "2-13-ig-bars.png", "Information gain of the four features: Outlook 0.247 is the biggest",
    nt(`All four features: ${order.map((k) => `${k} ${f3(ig[k])}`).join(", ")}.`,
       "Outlook wins. So Outlook is the first question, the root of the tree.",
       "Overcast days are all Yes: that branch is already a leaf.",
       "Sunny and Rain are still mixed, so we repeat the same steps inside each."));

  videoSlide(S, "Watch: ID3 grows the tennis tree (85 s)", "2-13-decision-tree-animation.mp4",
    "2-13-decision-tree-animation-cover.png", "First frame of the decision tree animation",
    nt(`Play once without stopping. ${WATCH}`,
       "Ten steps: table, mixing, gain of Outlook, compare all four, split, Sunny branch, its leaves, Rain branch, done, a new day.",
       "Same table and same numbers as the slides: 0.940, 0.247, then 0.971 inside each branch.",
       "File: 2-13-decision-tree-animation.mp4 in 04_visuals. Pause on the Sunny step and ask which feature wins."));

  sheetSlide(S, "Six key frames of the video", "2-13-decision-tree-animation-contact-sheet.png", "Six key frames of the decision tree animation",
    nt("Six key frames for the PDF and for revision.",
       "Point at each: root entropy, gain of Outlook, all four gains, the Sunny branch, the finished tree, a new day.",
       "Ask a student to grow the tree again from these pictures only.",
       "Next: the four steps of ID3 in words."));

  cards(S, "ID3 in four steps", [["Measure", "Entropy of the group."], ["Score", "Gain of each feature."], ["Split", "On the biggest gain."],
    ["Repeat", "In each branch, until pure."]],
    nt("ID3 = Iterative Dichotomiser 3 (Quinlan, 1986).",
       "Step 1: entropy of the current group. Step 2: information gain of every unused feature.",
       "Step 3: split on the best feature, one branch per value. Step 4: repeat inside each branch.",
       "Stop when a group is pure, or no features are left (then answer with the majority)."), null, { num: true, hot: 2 });

  table(S, "Inside the branches: Humidity, then Wind", [["Branch (5 days)", "Temperature", "Humidity", "Wind", "Split on"],
    ["Sunny: 2 Yes, 3 No", f3(L.sun_igs.Temperature), f3(L.sun_igs.Humidity), f3(L.sun_igs.Wind), "Humidity"],
    ["Rain: 3 Yes, 2 No", f3(L.rain_igs.Temperature), f3(L.rain_igs.Humidity), f3(L.rain_igs.Wind), "Wind"]],
    nt("Inside Sunny (D1, D2, D8, D9, D11) the entropy is 0.971. Humidity gives gain 0.971: it makes both groups pure.",
       "Inside Rain (D4, D5, D6, D10, D14) Wind does the same: Strong = all No, Weak = all Yes.",
       "Temperature is never chosen: the tree does not need it.",
       "Final tree: 3 questions, 5 leaves, every training day correct."), "Every leaf pure: stop.", { colW: [2.4, 1.7, 1.6, 1.4, 1.9] });

  codeSlide(S, "Entropy and information gain, in Python", N.L13.py,
    nt("The table is saved as play_tennis.csv next to the code.",
       "H() takes the share of each label (value_counts with normalize=True) and applies the entropy formula.",
       "groupby(f) makes one group per value of the feature; we weight each group's entropy by its size.",
       "Output matches our hand work: 0.940 and gains 0.247, 0.029, 0.152, 0.048."));

  picture(S, "2-13-failure-day.png", "The Day column gets the biggest gain, 0.940, but is useless for a new day",
    nt(`When it fails: add the Day column (D1 to D14). Each day is its own pure group, so IG = ${f3(L.day_ig)}: the biggest.`,
       "ID3 would ask 'Which day is it?' first. Perfect on the 14 training days, useless for day 15.",
       "Information gain favours features with many values. The tree memorised instead of learning.",
       "Fixes: drop ID-like columns; use gain ratio (C4.5) or pruning, Lecture 14."));

  const FO = L.forest;
  picture(S, "2-13-fails-forest.png", "Twenty random splits of the tumour data: one full tree swings between 90.9% and 98.6%; a random forest is higher and steadier",
    nt(`It fails here, on real data: grow a full entropy tree (as ID3 would, but on numbers) on the breast cancer tumours, ${FO.splits} times with different random splits.`,
       `Test accuracy swings from ${pc(FO.tree_lo)} to ${pc(FO.tree_hi)}, mean ${pc(FO.tree_mean)}. Even the first question changes: ${FO.n_roots} different root features.`,
       `Use instead: many trees that vote, a random forest (Lecture 28): mean ${pc(FO.rf_mean)}, better in ${FO.rf_wins} of ${FO.splits} splits. Or prune the tree (next lecture).`,
       "One tree = one opinion that changes with the data. A forest averages many opinions."));

  bridge(S, "Lecture 14: Gini, CART and pruning", "scikit-learn grows trees with Gini and yes/no splits, and cuts back branches that only memorise.",
    nt("ID3 is the classic teaching algorithm. The tree in scikit-learn is CART.",
       "CART uses Gini impurity instead of entropy, and always splits in two.",
       "Real data overfits: we will grow a deep tree on the tumour data and then prune it.",
       "Homework: compute the information gain of Humidity at the root (answer 0.152)."));

  threeThings(S, [["Entropy", "0 pure, 1 half-half."], ["Information gain", "Before − weighted after."], ["ID3", "Best gain, split, repeat."]],
    nt("Ask three students to say one each.",
       `1: entropy measures mixing; our root had H = ${f3(H0)}.`,
       `2: gain = entropy before − weighted entropy after; Outlook gave ${f3(ig.Outlook)}.`,
       "3: ID3 repeats inside each branch until the groups are pure."));

  mcq(S, 1, "A group has 4 Yes and 4 No. What is its entropy H?", ["0", "0.5", "2", "1"], 3,
    nt("Answer: D. Half-half is the most mixed: H = −0.5·log₂0.5 − 0.5·log₂0.5 = 0.5 + 0.5 = 1.",
       "A is the entropy of a pure group.",
       "B is the Gini of a half-half group (Lecture 14), not the entropy.",
       "C: with two classes, entropy never goes above 1."));
  mcq(S, 2, "A branch holds 5 Yes and 0 No. What does ID3 do?", ["Make it a leaf: Yes", "Ask another question", "Make it a leaf: No", "Remove the branch"], 0,
    nt("Answer: A. The group is pure (H = 0), so it becomes a leaf with the answer Yes.",
       "B: there is nothing left to learn; any question has zero gain.",
       "C: the leaf answer is the label of its days, which is Yes.",
       "D: removing it would lose five correct days."));
  mcq(S, 3, "Gains at the root: Outlook 0.247, Humidity 0.152, Wind 0.048. ID3 splits on…", ["Wind", "Outlook", "Humidity", "all three at once"], 1,
    nt("Answer: B. ID3 picks the biggest information gain: Outlook.",
       "A is the smallest gain.",
       "C is second best; it is used later, inside the Sunny branch.",
       "D: ID3 asks one question at a time."));

  readMore(S, [["Main", BOOKS.mitchell + ", Ch. 3"], ["Also", BOOKS.esl + ", Sec. 9.2"], ["Python", BOOKS.geron + ", Ch. 6"],
    ["Plan book", BOOKS.murphy + ", Sec. 16.2"]],
    `${DATA.tennis}; ${DATA.cancer}. Video watermark: the lecturer's own photo.`,
    nt("Mitchell Chapter 3 is the source of the tennis table and the clearest ID3 chapter.",
       "Hastie et al. Section 9.2 covers tree-based methods more formally.",
       "Géron Chapter 6 grows and draws trees in scikit-learn.",
       "Murphy Section 16.2 links trees to the rest of the course."));
}

// =====================================================================
// LECTURE 14: Gini, CART, pruning (ILO 2.6)
// =====================================================================
function lecture14() {
  const S = "Lecture 14 · Decision trees: CART";
  const L = N.L14, c0 = L.cands[0], full = L.full, pr = L.pruned, dp = L.depth;
  const g = (y, n) => 1 - (y / (y + n)) ** 2 - (n / (y + n)) ** 2;
  near(g(9, 5), L.gini_root, 0.0006); near(g(...c0.left), 0, 1e-9); near(g(...c0.right), 0.5, 1e-9);
  near(4 / 14 * 0 + 10 / 14 * 0.5, c0.weighted, 0.0006); near(L.gini_root - c0.weighted, c0.gain, 0.0011);
  assert(c0.left[0] === 4 && c0.left[1] === 0 && c0.right[0] === 5 && c0.right[1] === 5);
  const best = dp.reduce((m, d) => (d.test > m.test ? d : m), dp[0]);
  const pyl = N.L14.py.out.split("\n");
  assert(pyl[3].includes(`test=${pr.test.toFixed(3)}`) && pyl[0].includes(`test=${full.test.toFixed(3)}`));

  titleSlide(S, "Decision trees in practice: Gini, CART and pruning", 14,
    nt("Last lecture: ID3 grew a tree on 14 days using entropy.",
       "Today: CART, the tree inside scikit-learn. It uses Gini impurity and always splits in two.",
       "Then the big danger of trees, overfitting, and the cure: pruning.",
       "We first redo the tennis table with Gini, then move to 569 real tumours."));

  hook(S, "A gardener cuts branches to help the tree", "prune", "cut extra branches so the tree grows stronger",
    [["too many branches", "hot"], ["cut back"], ["healthier tree"]], "A learned tree needs the same care.",
    nt("Ask: why does a gardener cut branches off a healthy mango tree?",
       "Extra branches use up strength and bear little fruit. Cutting them makes the tree stronger.",
       "A learned decision tree grows branches for every odd training example. Those branches hurt on new data.",
       "Today we learn to cut them: pruning."), "Today: grow, then prune.");

  trans(S, "From ID3 to the tree in scikit-learn", "Last time (Lecture 13)", "Entropy, gain, ID3 tree.",
    "Today (Lecture 14)", "Gini, CART, pruning.",
    nt("Lecture 13: entropy measures mixing; information gain picks the question; ID3 repeats until pure.",
       "We also saw a failure: a tree can memorise (the Day column).",
       "Today: CART, which scikit-learn uses, and pruning, which stops memorising.",
       "Same tennis table first, so we can compare."), "Why CART and pruning?");

  cards(S, "Why CART and pruning", [["scikit-learn uses CART", "DecisionTreeClassifier."], ["Full trees overfit", "100% train, worse test."],
    ["Pruning fixes it", "Smaller tree, better test."]],
    nt("CART = Classification And Regression Trees (Breiman et al., 1984). It is the tree you will use in practice.",
       `A tree grown until every leaf is pure gets 100% on training data but only ${pc(full.test)} on our test tumours.`,
       `Pruned to ${pr.leaves} leaves it scores ${pc(pr.test)}: smaller and better.`,
       "The definition, with one input and one output."), "Definition: one input, one output.", { num: true, hot: 1 });

  definition(S, "CART with pruning: definition", "CART: a yes/no tree grown with Gini, then pruned.",
    "Input", "426 tumours\n30 features", "CART + ccp_alpha", "Output",
    `${pr.leaves} leaves, depth ${pr.depth}\ntest ${pc(pr.test)}`,
    nt("Definition with one input and one output. Input: 426 training tumours with 30 features each.",
       `Method: CART with cost-complexity pruning, ccp_alpha = ${pr.alpha}. Output: a tree with ${pr.leaves} leaves.`,
       `It gets ${pc(pr.test)} of 143 unseen tumours right. The full tree had ${full.leaves} leaves and ${pc(full.test)}.`,
       "CART: Breiman, Friedman, Olshen and Stone (1984)."));

  outcomes(S, ["Compute Gini, pick a split", "Yes/no splits by hand."], ["Prune a tree", "max_depth, min_samples, ccp_alpha."], "2.6", "CO2");

  unitMap(S, MAP, 5, nt("Sixth bubble: the second tree lecture, halfway through Unit 2.",
    "Next: K-nearest neighbours (15, 16), a model with no training at all.",
    "Then SVM (17, 18) and Bayes (19, 20).",
    "Trees return in Unit 3: bagging, random forests, boosting."), "Today: trees in practice.");

  picture(S, "2-14-gini-vs-entropy.png", "Gini and entropy curves: both 0 when pure and highest when half-half",
    nt("Gini impurity = 1 − p₊² − p₋². It is 0 for a pure group and 0.5 for half-half.",
       "Entropy (grey) and Gini (navy) have the same shape: both peak at half-half.",
       `For our 14 days: Gini = ${L.gini_root}; entropy was 0.940.`,
       "Gini needs no logarithm, so it is a little faster. Both usually pick the same split."));

  mathRows(S, "Worked example: Gini of the 14 days", [
    ["formula", "Gini = 1 − p₊² − p₋²", 20], ["root", "1 − (9/14)² − (5/14)²", 19], ["", `= 1 − ${((9 / 14) ** 2).toFixed(3)} − ${((5 / 14) ** 2).toFixed(3)} = ${L.gini_root}`, 19, true],
    ["pure group", "1 − 1² − 0² = 0", 19], ["half-half", "1 − 0.5² − 0.5² = 0.5", 19]],
    nt("Gini reads: pick two days at random from the group; how likely are their labels different?",
       `Root: (9/14)² = ${((9 / 14) ** 2).toFixed(3)}, (5/14)² = ${((5 / 14) ** 2).toFixed(3)}. Gini = ${L.gini_root}.`,
       "Pure group: 0. Half-half: 0.5, the most a two-class group can have.",
       "No logarithms: easy by hand."), null, { lw: 1.9, step: 0.74 });

  mathRows(S, "Worked example: one yes/no split", [
    ["question", "Outlook = Overcast?", 19], ["yes branch", `${c0.left[0]} Yes, ${c0.left[1]} No → Gini = 0`, 18],
    ["no branch", `${c0.right[0]} Yes, ${c0.right[1]} No → Gini = 0.5`, 18], ["weighted", `4/14 × 0 + 10/14 × 0.5 = ${f3(c0.weighted)}`, 18],
    ["gain", `${L.gini_root} − ${f3(c0.weighted)} = ${f3(c0.gain)}`, 20, true]],
    nt("CART always asks a yes/no question, so every split makes exactly two branches.",
       "For Outlook it tries Overcast vs not, Sunny vs not, Rain vs not.",
       `Overcast vs not: the yes side is pure; the no side is half-half. Weighted Gini ${f3(c0.weighted)}; drop ${f3(c0.gain)}.`,
       "CART tries every feature and every yes/no question and keeps the biggest drop."), null, { lw: 1.9, step: 0.72 });

  table(S, "All yes/no questions, best first", [["Question", "Weighted Gini after", "Drop in Gini"],
    ...L.cands.slice(0, 6).map((c) => [`${c.feature} = ${c.value}?`, f3(c.weighted), f3(c.gain)])],
    nt("CART tried 8 yes/no questions at the root; here are the top 6.",
       `Best: Outlook = Overcast? (drop ${f3(c0.gain)}). Second: Humidity = High? (drop ${f3(L.cands[1].gain)}).`,
       "ID3 also started with Outlook, but split three ways. CART splits two ways and may ask Outlook again lower down.",
       "For a number feature CART tries thresholds, such as radius ≤ 15.0."), null, { colW: [3.6, 2.7, 2.7], rowH: 0.4 });

  table(S, "ID3 and CART side by side", [["", "ID3 (Lecture 13)", "CART (today)"], ["Measures mixing with", "entropy", "Gini (or entropy)"],
    ["Branches per split", "one per value", "always two"], ["Number features", "not directly", "thresholds, e.g. ≤ 106.1"],
    ["Pruning", "not built in", "ccp_alpha, max_depth, …"], ["In scikit-learn", "no", "DecisionTreeClassifier"]],
    nt("Both grow a tree top-down, greedily: the best question now, without looking ahead.",
       "CART's yes/no splits and thresholds let it handle numbers directly.",
       "scikit-learn's DecisionTreeClassifier is an optimised CART; criterion='entropy' also exists.",
       "Pruning is the big practical difference."), null, { colW: [2.8, 2.6, 3.6] });

  picture(S, "2-14-overfit.png", `Train accuracy rises to 100% with depth while test accuracy peaks at depth ${best.d}`,
    nt("569 real tumours, split 426 train and 143 test. We grow trees of depth 1 to 8.",
       `Train accuracy climbs to 100% by depth 5. Test accuracy is best at depth ${best.d} (${pc(best.test)}) and then falls to ${pc(full.test)}.`,
       "Deep branches fit single odd tumours: they memorise noise. Formal name: overfitting (Lecture 5).",
       "So a full tree is not the best tree."));

  cards(S, "Three ways to prune", [["max_depth = 3", "Stop at depth 3."], ["min_samples_leaf = 10", "10+ rows per leaf."],
    ["ccp_alpha = 0.01", "Grow, then cut."]],
    nt("Pre-pruning stops growth early: max_depth limits the levels; min_samples_leaf forbids tiny leaves.",
       "Post-pruning grows the full tree, then cuts branches that add little: cost-complexity pruning, ccp_alpha.",
       `Test accuracy on the tumours: max_depth 3: ${pc(dp[2].test)}; min_samples_leaf 10: ${pc(Number(pyl[2].slice(-5)))}; ccp_alpha 0.01: ${pc(pr.test)}. Full tree: ${pc(full.test)}.`,
       "All three are settings you choose: hyperparameters, tuned with cross-validation (Lecture 43)."), null, { num: true, hot: 2 });

  picture(S, "2-14-ccp-path.png", "As ccp_alpha grows the number of leaves falls; test accuracy is best in the middle",
    nt("Cost-complexity pruning: cost = training error + ccp_alpha × number of leaves.",
       "Bigger ccp_alpha makes every leaf more expensive, so weak branches are cut first.",
       `Left: leaves fall from ${full.leaves} to 2. Right: test accuracy is best in the middle; ccp_alpha = 0.01 gives ${pr.leaves} leaves and ${pc(pr.test)}.`,
       "Too much pruning (big alpha) underfits: 2 leaves score only 88.8%."));

  codeSlide(S, "Full tree vs pruned trees, in Python", N.L14.py,
    nt("Same split as before: random_state=0 makes it repeatable.",
       "Each setting is one way to prune; the full tree has none.",
       "Read the output: the full tree is perfect on train and worst on test. Pruned trees are smaller and better.",
       "Notebook task: try ccp_alpha = 0.03 and see the tree shrink too far."));

  picture(S, "2-14-plot-tree.png", `The pruned tree drawn by plot_tree: ${pr.leaves} leaves, root question worst perimeter ≤ ${pr.root_thr}`,
    nt(`plot_tree draws the pruned tree. Root question: ${pr.root} ≤ ${pr.root_thr}. True goes left.`,
       "Each box shows the question, its Gini, how many training tumours reach it, and the class counts [malignant, benign].",
       `Only ${pr.leaves} leaves: a doctor can read and check every path. That is the tree's big strength.`,
       "Here class 0 = malignant and class 1 = benign, as in the original data."));

  const VL = L.vsline;
  picture(S, "2-14-fails-line.png", "Left: a staircase of straight cuts along a slanted border. Right: on real tumours a straight line beats the pruned tree in 20 of 20 splits",
    nt("It fails here: a tree can only cut straight across or straight up, so a slanted border becomes a staircase.",
       `Left: 200 synthetic points with border y = x (made up to show the shape). Tree, depth 4 (${L.stair.leaves} leaves): ${pc(L.stair.acc_tree)}. One straight line: ${pc(L.stair.acc_line)}.`,
       `Right, real data: ${VL.splits} random splits of the tumours. Pruned tree ${pc(VL.tree_mean)}, logistic regression (features scaled) ${pc(VL.line_mean)}. The line wins ${VL.line_wins} of ${VL.splits}.`,
       "Use instead: a linear model (Lecture 11) when the border is a slanted mix of many features; or many trees (forest, Lecture 28)."));

  bridge(S, "Lecture 15: K-nearest neighbours", "No line, no tree: a new point simply copies the answer of its closest neighbours.",
    nt("Six lectures done: lines (9 to 12) and trees (13, 14).",
       "Next: K-nearest neighbours. It learns nothing in advance; it just remembers the training data.",
       "To answer, it finds the k closest examples and takes a vote.",
       "Homework: compute the Gini drop of 'Humidity = High?' at the root (answer 0.092)."));

  threeThings(S, [["Gini", "1 − p₊² − p₋²; 0 is pure."], ["CART", "Yes/no splits, biggest drop."], ["Prune", "Smaller tree, better test."]],
    nt("Ask three students to say one each.",
       `1: Gini of the 14 days is ${L.gini_root}; a pure group is 0.`,
       "2: CART tries every yes/no question and keeps the biggest drop in Gini.",
       `3: the full tree overfits (${pc(full.test)}); ccp_alpha = 0.01 gives ${pc(pr.test)} with ${pr.leaves} leaves.`));

  mcq(S, 1, "A group has 5 Yes and 5 No. What is its Gini impurity?", ["0.5", "1", "0", "0.25"], 0,
    nt("Answer: A. 1 − 0.5² − 0.5² = 1 − 0.25 − 0.25 = 0.5.",
       "B is the entropy of a half-half group, not the Gini.",
       "C is the Gini of a pure group.",
       "D subtracts only one of the two squares."));
  mcq(S, 2, `A tree scores 100% on train but ${pc(full.test)} on test. It is…`, ["underfitting", "overfitting", "already pruned", "perfect"], 1,
    nt("Answer: B. Perfect on seen data, worse on new data: it memorised. That is overfitting.",
       "A: underfitting is poor on both train and test.",
       "C: pruning would lower train accuracy below 100%.",
       "D: test accuracy, not train, tells us how good it is."));
  mcq(S, 3, "What does a bigger ccp_alpha do to the tree?", ["More leaves", "No change", "Fewer leaves", "A deeper tree"], 2,
    nt("Answer: C. Each leaf costs ccp_alpha, so a bigger alpha cuts more branches.",
       "A and D are the opposite effect.",
       "B: only ccp_alpha = 0 leaves the full tree unchanged.",
       "Too big an alpha cuts too much and underfits."));

  readMore(S, [["Main", BOOKS.geron + ", Ch. 6"], ["Also", BOOKS.esl + ", Sec. 9.2"], ["Deeper", BOOKS.murphy + ", Sec. 16.2"],
    ["Classic", "Breiman, Friedman, Olshen & Stone, Classification and Regression Trees (Wadsworth, 1984)"]],
    `${DATA.tennis}; ${DATA.cancer}. Staircase points: synthetic, made up to show the failure.`,
    nt("Géron Chapter 6 covers CART, Gini, regularising trees and plot_tree in scikit-learn.",
       "Hastie et al. Section 9.2 explains cost-complexity pruning.",
       "Murphy Section 16.2 places trees among adaptive basis models.",
       "Breiman et al. (1984) is the original CART book."));
}

const LECTURES = { 9: [lecture09, "lecture-09-linear-regression-mse", "Lecture 9: Linear regression"],
  10: [lecture10, "lecture-10-gradient-descent", "Lecture 10: Gradient descent"],
  11: [lecture11, "lecture-11-logistic-regression", "Lecture 11: Logistic regression"],
  12: [lecture12, "lecture-12-regularisation-one-vs-rest", "Lecture 12: Regularisation and one-vs-rest"],
  13: [lecture13, "lecture-13-decision-trees-id3", "Lecture 13: Decision trees, ID3"],
  14: [lecture14, "lecture-14-decision-trees-cart-pruning", "Lecture 14: Decision trees, CART and pruning"] };

(async () => {
  const want = process.argv.slice(2).map(Number);
  const all = {};
  for (const k of Object.keys(LECTURES).map(Number)) {
    if (want.length && !want.includes(k)) continue;
    const [fn, name, title] = LECTURES[k];
    all[k] = await H.build(name, title, fn);
  }
  if (!want.length) {
    const letters = new Set(Object.values(all).flat());
    assert(["A", "B", "C", "D"].every((x) => letters.has(x)), "every MCQ letter A-D must be used across the six decks");
    console.log("MCQ letters across Lectures 9-14:", Object.entries(all).map(([k, v]) => `L${k} ${v.join("")}`).join("  "));
  }
})();
