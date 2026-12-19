// make_slides_b.js
// Machine Learning (PEC-CS701E), Unit 2 part B: one deck per lecture, Lectures 15 to 20
// (KNN, KNN in practice, SVM hard margin, SVM soft margin and kernels, Bayesian learning, Naive Bayes).
// Every number comes from numbers_b.json (made by make_numbers_b.py) or is computed and asserted here.
// Run: NODE_PATH=/tmp/pg/node_modules node make_slides_b.js [15..20]   (no argument: all six decks)

const path = require("path");
const fs = require("fs");
const B = require("/mnt/project-files/course-materials/machine-learning-v2/shared/ml_base.js");
const { BOOKS, DATA } = B;
const UNIT = path.resolve(__dirname, "..", "..");
const N = JSON.parse(fs.readFileSync(path.join(__dirname, "numbers_b.json"), "utf8"));
const H = B.init({ unit: 2, unitTitle: "Supervised learning", unitDir: UNIT,
  steps: [["9", "Linear reg."], ["10", "Gradient descent"], ["11", "Logistic reg."], ["12", "Regularise"], ["13", "Tree: ID3"],
          ["14", "Tree: CART"], ["15", "KNN"], ["16", "KNN, scaling"], ["17", "SVM margin"], ["18", "Kernels"], ["19", "Bayes"], ["20", "Naive Bayes"]] });
const { nt, assert } = H;
const f2 = (x) => Number(x).toFixed(2), f3 = (x) => Number(x).toFixed(3);
const near = (a, b, tol = 0.006) => assert(Math.abs(a - b) <= tol, `${a} vs ${b}`);
const neg = (s) => String(s).replace(/-/g, "\u2212");
const MAP_TITLE = "Unit 2: where we are";
// MCQ with its answer on a click: the answer box is a "reveal" shape (post_reveal.py makes it appear on click)
const _mcq = H.mcq;
H.mcq = (S, n, q, opts, answer, notes, mono) => {
  const s = _mcq(S, n, q, opts, answer, notes, mono);
  s.addText(`Answer: ${"ABCD"[answer]}  (${opts[answer]})`, { objectName: "reveal label answer", x: 0.5, y: 4.72, w: 9.0, h: 0.4,
    shape: H.pres().shapes.ROUNDED_RECTANGLE, rectRadius: 0.06, fill: { color: B.NAVY }, color: B.WHITE, bold: true, fontSize: 15,
    margin: 0.08, valign: "middle", isTextBox: true });
  return s;
};
const MAP_NOTES = (l) => nt("Unit 2 has twelve lectures, all under CO2 (supervised learning: learning from labelled examples).",
  "Lectures 9 to 12: lines and curves (regression, logistic regression). Lectures 13 and 14: decision trees.",
  `Lectures 15 to 20: neighbours, margins and probabilities. Today is Lecture ${l}.`,
  "Point at the red bubble and at the grey ones we have done.");

// the animation slides: the video over a key frame (so the PDF shows the frame), then the contact sheet
function videoSlide(S, title, mp4, cover, notes) {
  const s = H.content(S, title, notes);
  const f = path.join(H.VIS, mp4), c = path.join(H.VIS, cover);
  assert(fs.existsSync(f) && fs.existsSync(c), `missing ${mp4} or ${cover}`);
  s.addImage({ path: c, x: 1.4, y: 1.1, w: 7.2, h: 4.05, altText: "Key frame of the animation" });
  const cover64 = "data:image/png;base64," + fs.readFileSync(c).toString("base64");
  s.addMedia({ type: "video", path: f, cover: cover64, x: 1.4, y: 1.1, w: 7.2, h: 4.05 });
  return s;
}
function sheetSlide(S, title, file, notes) {
  return H.figure(S, title, file, "Six key frames of the animation", notes, null, { h: 3.9, aspect: 1984 / 856, y: 1.15 });
}

// =====================================================================
// LECTURE 15: KNN, distance metrics, choosing k (ILO 2.7)
// =====================================================================
function lecture15() {
  const S = "Lecture 15 · KNN";
  const L = N.L15, P = L.points, D = L.dist, O = L.order, M = L.metrics, ck = L.choose_k;
  const kind = (c) => (c === 1 ? "versicolor" : "virginica");
  // hand checks
  near(Math.sqrt(0.2 ** 2 + 0.1 ** 2), D[8], 0.005);
  near(M.dx + M.dy, M.manhattan, 1e-9); near(Math.hypot(M.dx, M.dy), M.euclid, 0.005);
  assert(JSON.stringify(L.votes["3"][0]) === "[0,2,1]" && JSON.stringify(L.votes["5"][0]) === "[0,2,3]");
  const pts = (a, b) => P.slice(a, b).map((p) => `(${p[0].toFixed(1)}, ${p[1].toFixed(1)})`).join(" ");
  const acc = (k) => ck.acc[ck.ks.indexOf(k)];

  H.titleSlide(S, "KNN: ask your nearest neighbours", 15,
    nt("Today we meet the simplest classifier of all: k-nearest neighbours, or KNN.",
       "It learns nothing in advance. It keeps every labelled example and asks the nearest ones.",
       "One real example runs all hour: 12 iris flowers and one new flower.",
       "By the end you can run KNN by hand and choose its two settings: the distance and k."));

  H.hook(S, "A new student joins the hostel: which club?", "3 to 2", "the 5 nearest roommates: 3 Mohun Bagan, 2 East Bengal",
    [["MB   MB   MB"], ["EB   EB", "pattern"]], "Best guess: Mohun Bagan.",
    nt("Ask: a new student joins your hostel wing. You do not know which football club they support.",
       "You look at the 5 students in the nearest rooms: 3 support Mohun Bagan, 2 support East Bengal.",
       "Your best guess is Mohun Bagan. You did not learn any rule; you just asked the neighbours.",
       "That is exactly KNN: similar things live close together."),
    "KNN makes the same guess with numbers.");

  H.trans(S, "From trees to neighbours", "Last time (Lecture 14)", "A tree learns questions first.",
    "Today (Lecture 15)", "KNN just asks the nearest examples.",
    nt("Recall Lecture 14: CART grows a tree of yes/no questions from the training data, then uses it.",
       "Trees, lines and logistic regression all build a model first. That is called eager learning.",
       "KNN is lazy learning (no model built in advance): it stores the data and does the work when a question comes.",
       "So today the training step is just: keep the table."),
    "Why learn it?");

  H.cards(S, "Why KNN is worth an hour", [["No training", "Just store data."], ["Any border shape", "Border follows data."],
    ["Comes back later", "Distance returns in K-Means."]],
    nt("No training: KNN is ready the moment you have labelled data.",
       "Any shape: lines (Lectures 9 to 12) give straight borders; KNN's border bends around the data.",
       "Distance is the key idea of Unit 3 too: K-Means (Lecture 21) groups points by the same distance.",
       "It is also a strong baseline: try KNN first, then ask whether a fancier model beats it."),
    "KNN in one picture.", { num: true, hot: 0 });

  H.picture(S, "2-15-definition.png", "A new flower in; the 5 nearest known flowers vote; virginica out",
    nt(`Definition with one input and one output. Input: a new flower, petal length ${L.q[0]} cm and width ${L.q[1]} cm.`,
       "Method: find the k = 5 known flowers nearest to it. Output: the kind most of them have, virginica, 3 votes to 2.",
       "Formal name: k-nearest neighbours classifier. k = the number of neighbours that vote.",
       "All 12 known flowers are real rows of the iris data in scikit-learn."));

  H.outcomes(S, ["Run KNN by hand", "Distance, sort, take k, vote."], ["Choose the metric and k", "Euclidean or Manhattan; k from held-out data."], "2.7", "CO2");

  H.unitMap(S, MAP_TITLE, 6, MAP_NOTES(15), "Today: the first 'lazy' learner.");

  H.cards(S, "KNN in four steps", [["Measure", "Distance to every flower."], ["Sort", "Nearest first."],
    ["Take k", "The k nearest."], ["Vote", "Most common kind wins."]],
    nt("Step 1: measure the distance from the new flower to every training flower.",
       "Step 2: sort the training flowers from nearest to farthest.",
       "Step 3: keep the first k. Step 4: the kind that appears most among them is the answer.",
       "There is no step 0, 'train'. That is why KNN is called lazy."),
    null, { num: true, hot: 0, foot: "k = number of voting neighbours." });

  H.mathRows(S, "The data: 12 real flowers and one new one", [
    ["versicolor 1–3", pts(0, 3), 18], ["versicolor 4–6", pts(3, 6), 18],
    ["virginica 7–9", pts(6, 9), 18], ["virginica 10–12", pts(9, 12), 18],
    ["new flower", `(${L.q[0].toFixed(1)}, ${L.q[1].toFixed(1)})   kind = ?`, 20, true]],
    nt("Each flower is a point x = (petal length, petal width), both in centimetres.",
       "Flowers 1 to 6 are versicolor, 7 to 12 virginica: real rows of the iris data (row numbers are in the numbers file).",
       `The new flower is row ${L.q_row + 1} of the file. We hide its kind and let KNN guess.`,
       "Ask: just by looking at the numbers, which flowers look most like the new one?"),
    "Watch KNN do it.", { lw: 2.3, step: 0.66 });

  videoSlide(S, "Watch: KNN on 12 real flowers (86 s)", "2-15-knn-animation.mp4", "2-15-knn-animation-cover.png",
    nt("Play the video once without stopping. It has no sound: you narrate.",
       "10 steps: known flowers, new flower, one distance, all distances, sort, k = 3, vote, k = 5, vote, truth; then a recap.",
       "Pause on the k = 3 vote (versicolor, wrong) and the k = 5 vote (virginica, right). Ask why the answer changed.",
       "File: 2-15-knn-animation.mp4 in 04_visuals. Same flowers and numbers as every slide today."));

  sheetSlide(S, "Six key frames of the KNN animation", "2-15-knn-animation-contact-sheet.png",
    nt("Six frames from the video, for the PDF and for revision.",
       "1: the new flower. 2: one distance by hand. 3: the sorted list. 4: k = 3 votes versicolor.",
       "5: k = 5 votes virginica. 6: the truth is virginica, so k = 3 was wrong here.",
       "Ask one student to retell KNN from these six pictures only."));

  H.mathRows(S, "Measure: the distance to flower 9", [
    ["flower 9", `(${P[8][0].toFixed(1)}, ${P[8][1].toFixed(1)})`],
    ["differences", "5.0 − 4.8 = 0.2;   1.9 − 1.8 = 0.1"],
    ["squares", "0.2² + 0.1² = 0.04 + 0.01 = 0.05"],
    ["distance", `d = √0.05 = ${f2(D[8])} cm`, 20, true]],
    nt("Euclidean distance: d = √((x₁ − y₁)² + (x₂ − y₂)²), the straight-line distance on the plot.",
       "x₁, x₂ are the new flower's length and width; y₁, y₂ are flower 9's.",
       `So d = ${f2(D[8])} cm. Students now do flower 1, (4.9, 1.5), on paper: it gives ${f2(D[0])}.`,
       "The computer does this for all 12 flowers, then sorts."),
    "Do this for all 12, then sort.", { lw: 2.0 });

  H.table(S, "Sort: nearest first, then let k vote", [["rank", "flower", "d (cm)", "kind"],
    ...O.slice(0, 7).map((i, r) => [String(r + 1), String(i + 1), f2(D[i]), kind(L.labels[i])])],
    nt("The seven nearest flowers, sorted by distance. The full list of 12 is in the numbers file.",
       "k = 3: ranks 1 to 3 are virginica, versicolor, versicolor. Versicolor wins 2 to 1.",
       "k = 5: ranks 4 and 5 are virginica too. Now virginica wins 3 to 2.",
       "Same flower, same data, different k: a different answer. So k matters."),
    "k = 3: versicolor 2–1.  k = 5: virginica 3–2.", { colW: [1.5, 1.8, 2.2, 3.5], rowH: 0.4 });

  H.picture(S, "2-15-metrics.png", "Manhattan 0.5, Euclidean 0.41, Minkowski p = 3 0.4, Chebyshev 0.4 for the same pair",
    nt("Distance needs a ruler, and there is more than one.",
       `Manhattan (p = 1) adds the gaps: ${M.dx} + ${M.dy} = ${M.manhattan}. Like walking along city blocks.`,
       `Euclidean (p = 2) is the straight line: ${M.euclid}. Chebyshev (p = ∞) keeps only the biggest gap: ${M.cheb}.`,
       "All are Minkowski distances with different p. Here the nearest-first order does not change, but it can."));

  H.mathRows(S, "Minkowski: one formula, many rulers", [
    ["formula", "d = (|Δx|^p + |Δy|^p)^(1/p)"],
    ["p = 1", "Manhattan: |Δx| + |Δy|"],
    ["p = 2", "Euclidean: √(Δx² + Δy²)"],
    ["p = ∞", "Chebyshev: the biggest |Δ|"]],
    nt("Δx (delta x) = the difference in the first feature; Δy = in the second. |·| = size without sign.",
       "p is a setting you choose. p = 1 and p = 2 are the common ones; p = 2 is scikit-learn's default.",
       "With more features, add one term per feature inside the brackets.",
       "In scikit-learn: KNeighborsClassifier(p=1) or p=2 (metric='minkowski' is the default)."),
    "The ruler decides who counts as 'near'.", { lw: 1.6 });

  H.picture(S, "2-15-unit-shapes.png", "All points at distance 1: a diamond for p = 1, a circle for p = 2, a square for p = ∞",
    nt("Draw every point at distance exactly 1 from the star.",
       "Manhattan gives a diamond, Euclidean a circle, Chebyshev a square.",
       "So a point on a diagonal can be 'near' with one ruler and 'far' with another.",
       "Use Euclidean unless you have a reason; Manhattan suits grid-like data, such as city blocks."));

  H.picture(S, "2-15-boundary-k.png", "KNN borders on all 150 iris flowers for k = 1, 15 and 75",
    nt("The decision boundary (the border between predicted kinds) on all 150 real iris flowers.",
       "k = 1 copies every single flower, so the border has small corners around odd flowers.",
       "Bigger k averages more neighbours, so the border becomes smooth.",
       "Too small k chases noise (overfitting, Lecture 5); too big k misses real detail (underfitting)."));

  H.picture(S, "2-15-choose-k.png", "Held-out accuracy against k: best for k = 3 to 11, falling to 0.622 at k = 101",
    nt(`Choose k with the train/test split of Lecture 5: train on ${ck.n_train} flowers, check on ${ck.n_hold} kept aside.`,
       `k = 1 gets ${acc(1)}; k = 3 to 11 get every held-out flower right; k = 101 falls to ${acc(101)}.`,
       "Use a held-out part for choosing, never the final test set. A cleaner way, cross-validation, is Lecture 43.",
       "Odd k avoids ties when there are two kinds."));

  H.codeSlide(S, "KNN with scikit-learn: try several k", L.py,
    nt("The full iris data: 150 flowers, 4 measurements each. 30% is held out, keeping the kinds balanced (stratify).",
       "KNeighborsClassifier uses Euclidean distance by default. fit only stores the data.",
       "score gives the held-out accuracy: the share of held-out flowers named correctly.",
       "Run it in class with k = 3 and k = 75 and compare with the plot."));

  H.cards(S, "When KNN fails", [["Even k ties", `k = 2: one vote each.`], ["Too big k", `k = 101: accuracy ${acc(101)}.`],
    ["Slow answers", "Measures every flower."]],
    nt(`Ties: with k = 2 our new flower gets one versicolor and one virginica vote (${L.votes2[1]} : ${L.votes2[2]}). scikit-learn then picks the first class in its list, here the wrong one.`,
       "Too big k: nearly all training flowers vote, so the answer drifts to whatever kind is most common.",
       "Slow: KNN does all its work at question time. With a crore of examples, every question needs a crore of distances.",
       "Fixes: odd k, k chosen on held-out data, and fast search structures (named in scikit-learn as kd-tree and ball tree)."),
    null, { num: true, hot: 0 });

  const sp = N.v2.L15.speed, spB = sp[sp.length - 1];
  H.picture(S, "2-15-fails-speed.png", `KNN needs ${spB.knn_ms} ms for 1,000 answers with 100,000 stored points; a tree needs ${spB.tree_ms} ms`,
    nt("It fails here: lots of stored data and answers needed fast. This is a real timing run on this computer, with synthetic data so we can grow it.",
       `KNN measures every stored point: 1,000 questions × 100,000 points = 100 million distances. Time: ${sp[0].knn_ms} → ${sp[1].knn_ms} → ${spB.knn_ms} ms.`,
       `A decision tree (Lecture 13) learned its questions before, so it answers in about ${spB.tree_ms} ms, whatever the data size.`,
       `Honest trade-off: KNN was more accurate here (${spB.knn_acc} against ${spB.tree_acc}). Random forest (Lecture 28) or a search index (kd-tree) gives both.`));

  H.bridge(S, "Lecture 16: KNN in practice", "Features in different units, and too many features, both break distance. We fix them with scaling and weights.",
    nt("Today every feature was in centimetres. Real data mixes rupees, kilograms and percentages.",
       "Next time: StandardScaler puts all features on one ruler.",
       "We also give close neighbours a louder vote (weighted KNN) and see why 1,000 features confuse 'near'.",
       "Homework: find the Manhattan distance from (5.0, 1.9) to flower 4, (4.5, 1.5)."));

  H.threeThings(S, [["No training", "Keep the data; ask the k nearest."], ["Distance decides", "Euclidean, Manhattan, Minkowski p."],
    ["k decides", "Pick k on held-out data."]],
    nt("Ask three students to say one each in their own words.",
       "1: KNN is lazy: it stores the examples and works at question time.",
       "2: the ruler (metric) decides who is near; Minkowski with p = 1 or 2 covers the common ones.",
       `3: k = 3 said versicolor, k = 5 said virginica for the same flower; held-out accuracy picks k.`));

  H.mcq(S, 1, "The 3 nearest flowers are versicolor, virginica, virginica. With k = 3, KNN says…",
    ["versicolor", "virginica", "setosa", "no answer"], 1,
    nt("Answer: B. Two of the three votes are virginica, so virginica wins.",
       "A: versicolor has only one vote.",
       "C: no setosa is among the neighbours, so it cannot win.",
       "D: with odd k and two kinds there is always a winner."));
  H.mcq(S, 2, "Manhattan distance from (5.0, 1.9) to (4.9, 1.5) is…", ["0.41", "0.4", "0.17", "0.5"], 3,
    nt(`Answer: D. |5.0 − 4.9| + |1.9 − 1.5| = 0.1 + 0.4 = ${M.manhattan}.`,
       "A: 0.41 is the Euclidean distance.",
       "B: 0.4 is the Chebyshev distance (the biggest gap).",
       "C: 0.17 is 0.1² + 0.4² with the square root forgotten."));
  H.mcq(S, 3, "How should we choose k?", ["By accuracy on held-out data", "Always use k = 1", "Use the biggest k possible",
    "By accuracy on the training data"], 0,
    nt("Answer: A. Try several k and keep the one with the best accuracy on data the model has not seen.",
       "B: k = 1 follows every odd flower; it is often not the best.",
       "C: the biggest k lets everyone vote; accuracy fell to 0.622 at k = 101.",
       "D: on training data k = 1 always looks perfect, because each flower is its own nearest neighbour."));

  H.readMore(S, [["Main", BOOKS.murphy + ", Sec. 1.4.2"], ["Deeper", BOOKS.esl + ", Sec. 13.3"],
    ["Classic", BOOKS.mitchell + ", Sec. 8.2"], ["Hands-on", "scikit-learn user guide: 1.6 Nearest Neighbors"]],
    `${DATA.iris}. Speed test: synthetic data (scikit-learn make_classification). Hostel example: made up for class. Video watermark: the lecturer's own photo.`,
    nt("Murphy 1.4.2 introduces KNN in two pages with pictures.",
       "ESL 13.3 covers nearest-neighbour classifiers and how k changes the border.",
       "Mitchell 8.2 is the classic textbook treatment, including weighted KNN (next lecture).",
       "The animation, its numbers file and all scripts are in 04_visuals."));
}

// =====================================================================
// LECTURE 16: curse of dimensionality, weighted KNN, scaling, Python (ILO 2.8)
// =====================================================================
function lecture16() {
  const S = "Lecture 16 · KNN in practice";
  const L = N.L16, L15 = N.L15, z = L.z, zh = L.z_hand, cu = L.curse;
  near((z.alcohol - z.alcohol_mean) / z.alcohol_sd, zh.alcohol); near((z.proline - z.proline_mean) / z.proline_sd, zh.proline);
  const hookD = Math.hypot(50, 0.5);
  const D = L15.dist, O = L15.order;

  H.titleSlide(S, "KNN in practice: scaling, weights, many features", 16,
    nt("Last time KNN worked well on four measurements, all in centimetres.",
       "Real data is messier: rupees next to gigabytes, and sometimes hundreds of columns.",
       "Today: three problems that break KNN's distance, and the fix for each.",
       "We end with KNN in scikit-learn on 178 real wines."));

  H.hook(S, "Which mobile plan is 'closer'?", "₹50 vs 0.5 GB", "the rupee gap swamps the data gap",
    [["A: ₹299, 1.5 GB"], ["B: ₹349, 2 GB", "pattern"]], `Distance = √(50² + 0.5²) = ${hookD.toFixed(2)}.`,
    nt("Two recharge plans (example numbers): ₹299 with 1.5 GB a day, ₹349 with 2 GB a day.",
       "Put them as points (price, GB) and measure the Euclidean distance.",
       `The price gap is 50, the data gap is 0.5. The distance is ${hookD.toFixed(2)}: almost only the price.`,
       "The bigger number wins, just because of its unit. KNN falls into the same trap."),
    "The same trouble inside KNN.");

  H.trans(S, "From KNN by hand to KNN on real data", "Last time (Lecture 15)", "KNN: measure, sort, take k, vote.",
    "Today (Lecture 16)", "Make distance fair.",
    nt("Recall Lecture 15: KNN measured Euclidean distance, sorted, took k and voted.",
       "Both features were petal sizes in cm, with similar ranges. That hid a problem.",
       "Today the features have different units and ranges, and later, far too many columns.",
       "Same algorithm; we only fix what goes into the distance."),
    "Three problems to fix.");

  H.cards(S, "Three problems with plain KNN", [["Units differ", "Big numbers win."], ["Votes are equal", "Far counts like near."],
    ["Too many columns", "'Near' loses meaning."]],
    nt("Problem 1: features in different units. The one with big numbers decides the distance alone.",
       "Problem 2: with k = 3, the 3rd neighbour votes as loudly as the 1st, even if it is much farther.",
       "Problem 3: the curse of dimensionality (too many features for the data): all points look equally far.",
       "Fixes, in order: scaling, weighted votes, fewer and better features."),
    "Fix 1: scaling.", { num: true, hot: 0 });

  H.picture(S, "2-16-definition.png", "Raw wine numbers in; subtract mean, divide by spread; z-scores out",
    nt("Definition with one input and one output. Input: wine 1, alcohol 14.23 % and proline 1065 mg/L.",
       "Method: standardisation. z = (x − mean) ÷ sd, where sd (standard deviation) measures the spread.",
       `Output: alcohol z = ${zh.alcohol}, proline z = ${zh.proline}. Both now say 'how many spreads above average'.`,
       "In scikit-learn this is StandardScaler. Proline is an amino acid measured in the wine."));

  H.outcomes(S, ["Explain the curse", "Why many features hurt KNN."], ["Scale and weight", "StandardScaler and weights = 'distance'."], "2.8", "CO2");

  H.unitMap(S, MAP_TITLE, 7, MAP_NOTES(16), "Today: KNN made ready for real data.");

  H.picture(S, "2-16-scaling.png", "Wine scatter on the same ruler before and after scaling; proline share 99.5% vs 4.4%; accuracy 0.722 vs 0.963",
    nt("Left: alcohol and proline on the same ruler. All wines squash into a thin line: only proline varies.",
       `Between wine 1 and wine 60, proline gives ${L.share_raw_proline} % of the squared distance before scaling, ${L.share_z_proline} % after.`,
       `KNN with k = 5 on 178 real wines: accuracy ${L.wine_raw} raw, ${L.wine_scaled} after scaling. Same data, same k.`,
       "Scaling is not optional for KNN."));

  H.mathRows(S, "Scale one wine by hand", [
    ["formula", "z = (x − mean) ÷ sd"],
    ["alcohol", `(${z.alcohol} − ${z.alcohol_mean}) ÷ ${z.alcohol_sd} = ${zh.alcohol}`],
    ["proline", `(${z.proline} − ${z.proline_mean}) ÷ ${z.proline_sd} = ${zh.proline}`],
    ["now", "both about 1 spread above average", 20, true]],
    nt("The mean and sd are learned from the training wines only (124 of the 178).",
       `Alcohol: 14.23 is ${zh.alcohol} spreads above the average. Proline: ${zh.proline} spreads above.`,
       "After scaling every feature has mean 0 and sd 1 on the training data.",
       "Students: scale alcohol = 12.0 with the same mean and sd (answer about −1.26)."),
    "Fix 2: weighted votes.", { lw: 1.6 });

  H.picture(S, "2-16-weighted.png", "Weighted votes 1/d: virginica 4.47 beats versicolor 3.99 and fixes the k = 3 mistake",
    nt("Back to Lecture 15's new flower and its 3 nearest flowers.",
       `Plain vote: versicolor 2, virginica 1, so versicolor: wrong. Weighted vote: each neighbour votes 1 ÷ distance.`,
       `Flower 9 is very close (d = 0.224), so its vote is 4.47. The two versicolors add up to ${L.w3[0]}.`,
       `Virginica wins ${L.w3[1]} to ${L.w3[0]}: right. In scikit-learn: weights='distance'.`));

  const Pq = N.L15.q, ex = (i) => Math.hypot(N.L15.points[i][0] - Pq[0], N.L15.points[i][1] - Pq[1]);
  const [n1, n2, n3] = O.slice(0, 3), wv = 1 / ex(n1), wc = 1 / ex(n2) + 1 / ex(n3);
  near(wv, L.w3[1]); near(wc, L.w3[0]);
  H.mathRows(S, "Weighted vote by hand: each vote = 1 ÷ d", [
    ["virginica", `flower ${n1 + 1}: 1 ÷ ${f3(ex(n1))} = ${f2(wv)}`],
    ["versicolor", `flowers ${n2 + 1}, ${n3 + 1}: ${f2(1 / ex(n2))} + ${f2(1 / ex(n3))} = ${f2(wc)}`],
    ["answer", `virginica, ${f2(wv)} > ${f2(wc)}`, 20, true]],
    nt("d is the distance from Lecture 15, here with 3 decimals so the sums are exact.",
       `Flower ${n1 + 1} is very close, so its single vote (${f2(wv)}) beats two farther versicolor votes (${f2(wc)}).`,
       "A neighbour at distance 0 would get an infinite vote: scikit-learn then simply copies that neighbour's kind.",
       "Students: with k = 5, add flowers 11 and 10 (virginica). Virginica's total becomes 7.13."),
    "Fix 3: too many features.", { lw: 1.6, step: 0.8 });

  H.picture(S, "2-16-curse.png", "Farthest ÷ nearest distance falls from 135.62 in 2-D to 1.11 in 1,000-D",
    nt("Fix 3 needs a picture first. Take 1,000 random points and one query point in d dimensions.",
       `In 2-D the farthest point is ${cu[0].ratio} times as far as the nearest. In 1,000-D only ${cu[3].ratio} times.`,
       "When everyone is about equally far, 'nearest neighbour' carries almost no information.",
       "Formal name: the curse of dimensionality. KNN suffers most, because it depends only on distance."));

  H.cards(S, "Beating the curse", [["Fewer features", "Keep the useful columns."], ["More data", "Fill the space."],
    ["Reduce dimensions", "PCA, in Unit 3."]],
    nt("Fewer features: drop columns that carry no information about the class.",
       "More data: more examples fill the space, so true neighbours exist. But the need grows very fast with d.",
       "Reduce dimensions: combine many columns into a few strong ones. PCA (Lecture 25) does this.",
       "Rule of thumb: KNN likes few, scaled, useful features."),
    "Now all fixes in Python.", { num: true, hot: 0 });

  H.codeSlide(S, "Scaled and weighted KNN on 178 real wines", L.py,
    nt("Wine: 178 real wines, 13 chemical measurements, 3 cultivars (grape types). 30% held out.",
       "StandardScaler().fit(Xtr) learns the mean and sd on the training part only; transform applies them to both parts.",
       `Raw ${L.wine_raw}; scaled ${L.wine_scaled}; scaled and weighted ${L.wine_weighted}. Scaling gave the big jump.`,
       "Weighting did not change the score here; it helps most when neighbours are at very different distances."));

  H.cards(S, "KNN in scikit-learn: the knobs", [["n_neighbors", "k, e.g. 5", true], ["p", "1 Manhattan, 2 Euclidean", true],
    ["weights", "'uniform' or 'distance'", true]],
    nt("KNeighborsClassifier(n_neighbors=5, p=2, weights='uniform') is the default.",
       "n_neighbors is k. p picks the Minkowski ruler from Lecture 15.",
       "weights='distance' gives each neighbour a vote of 1 ÷ distance.",
       "Always put a StandardScaler in front. Lecture 46 joins both in one pipeline."),
    "When KNN fails.");

  const nz = N.v2.L16.noise;
  H.picture(S, "2-16-fails-instead.png", `With 200 random columns KNN falls to ${nz[3].knn.toFixed(3)} while a decision tree keeps ${nz[3].tree.toFixed(3)}`,
    nt("It fails here: add columns of pure random numbers to the 4 real iris features. Same 70/30 split for both models.",
       `KNN (k = 5) falls: ${nz.map((n) => n.knn.toFixed(3)).join(", ")} for 0, 10, 50 and 200 random columns.`,
       `Use this instead: a decision tree keeps ${nz.map((n) => n.tree.toFixed(3)).join(", ")}. It splits only on columns with high information gain (Lecture 13).`,
       "KNN has no such filter: every column adds to the distance. Or keep KNN and remove the useless columns first."));

  H.cards(S, "Another failure: scaling with test data", [["Wrong", "Fit the scaler on all data."], ["Right", "Fit on train; transform test."]],
    nt("If the scaler sees the test data, the test data has leaked into training: the score looks better than it is.",
       "Formal name: data leakage (test information used in training).",
       "Right way: scaler.fit(Xtr), then transform both Xtr and Xte with those numbers.",
       "Same rule for every later method that scales data."),
    null, { hot: 0, pink: 1 });

  H.bridge(S, "Lecture 17: Support Vector Machines", "KNN keeps every point. An SVM keeps only the few points at the border, and draws the widest street between the kinds.",
    nt("KNN remembers all the training data and is slow at question time.",
       "Next time: an SVM learns one line and keeps only a few border points, the support vectors.",
       "We stay with real iris flowers: setosa versus versicolor.",
       "Homework: scale alcohol = 12.0 with mean 13.03 and sd 0.82."));

  H.threeThings(S, [["Scale first", "Fit on train only."], ["Weight by 1 ÷ d", "Closer counts more."],
    ["Few, useful features", "Useless columns: a tree wins."]],
    nt("Ask three students to say one each in their own words.",
       `1: wine accuracy rose from ${L.wine_raw} to ${L.wine_scaled} only by scaling.`,
       "2: weighted KNN fixed Lecture 15's k = 3 mistake.",
       `3: in 1,000-D the farthest point was only ${cu[3].ratio} times as far as the nearest; with 200 random columns KNN fell to ${N.v2.L16.noise[3].knn.toFixed(3)}, a tree kept ${N.v2.L16.noise[3].tree.toFixed(3)}.`));

  H.mcq(S, 1, "Wine: alcohol about 11–15, proline about 278–1680. Without scaling, KNN's distance is decided mostly by…",
    ["alcohol", "both equally", "proline", "neither"], 2,
    nt(`Answer: C. Proline has the bigger numbers, so it gave ${L.share_raw_proline} % of the squared distance.`,
       "A: alcohol's differences are a few units, tiny next to hundreds.",
       "B: equal say needs scaling first.",
       "D: distance is made only of these feature differences."));
  H.mcq(S, 2, "Weighted KNN, k = 2: neighbour A (kind X) at d = 0.5, neighbour B (kind Y) at d = 2. The answer is…",
    ["X", "Y", "a tie", "no answer"], 0,
    nt("Answer: A. Votes are 1 ÷ 0.5 = 2 for X and 1 ÷ 2 = 0.5 for Y. X wins.",
       "B: Y is farther, so its vote is weaker.",
       "C: a plain vote would tie 1 to 1; the weights break the tie.",
       "D: weighted KNN always gives an answer here."));
  H.mcq(S, 3, "Where must StandardScaler learn its mean and sd?", ["On the test data", "On all data together", "On each row separately",
    "On the training data only"], 3,
    nt("Answer: D. Learn on training data, then apply the same numbers to the test data.",
       "A and B: the test data would leak into training (data leakage).",
       "C: scaling works per column (feature), not per row.",
       "This rule holds for every model, not only KNN."));

  H.readMore(S, [["Main", BOOKS.murphy + ", Sec. 1.4.3"], ["Deeper", BOOKS.esl + ", Sec. 2.5"],
    ["Classic", BOOKS.mitchell + ", Sec. 8.2.1"], ["Hands-on", "scikit-learn user guide: 6.3 Preprocessing data"]],
    `${DATA.wine}. ${DATA.iris}. Mobile plans: example numbers.`,
    nt("Murphy 1.4.3 shows the curse of dimensionality with a simple picture.",
       "ESL 2.5 explains why local methods like KNN break in high dimensions.",
       "Mitchell 8.2.1 covers distance-weighted KNN.",
       "The scikit-learn preprocessing page explains StandardScaler and friends."));
}

// =====================================================================
// LECTURE 17: SVM, maximum margin, support vectors, hard margin (ILO 2.9)
// =====================================================================
function lecture17() {
  const S = "Lecture 17 · SVM: maximum margin";
  const L = N.L17, w = L.w, b = L.b, hs = L.hand_sv, hf = L.hand_far;
  const nw = Math.hypot(w[0], w[1]);
  near(nw, L.norm_w, 0.01); near(2 / nw, L.width, 0.006);
  near(w[0] * 4.5, hs.t1, 0.006); near(w[1] * 2.3, hs.t2, 0.006); near(hs.t1 + hs.t2 + b, hs.s, 0.011);
  near(w[0] * 5.0, hf.t1, 0.006); near(w[1] * 3.6, hf.t2, 0.006); near(hf.t1 + hf.t2 + b, hf.s, 0.011);
  const sq = (w[0] ** 2 + w[1] ** 2).toFixed(2);

  H.titleSlide(S, "SVM: the widest street between two kinds", 17,
    nt("Today: the support vector machine, or SVM, one of the most famous classifiers.",
       "It draws a straight line between two kinds, like logistic regression, but it chooses the line differently.",
       "Its rule: leave the widest possible empty street between the kinds.",
       "Our example all hour: 100 real iris flowers, setosa versus versicolor."));

  H.hook(S, "Why is a road divider in the middle?", "Max gap", "a divider close to one lane invites accidents",
    [["lane 1"], ["← widest gap →", "hot"], ["lane 2"]], "An SVM places its border the same way.",
    nt("Picture GT Road with a divider. Where should the divider go?",
       "Right in the middle, with the most room on both sides. Close to one lane, a small swerve causes a crash.",
       "A class border is the same: a border close to one kind misnames new examples that are a little different.",
       "SVM: put the border where the gap to both kinds is widest."),
    "Today: the widest gap, in numbers.");

  H.trans(S, "From neighbours to one border line", "Last time (Lecture 16)", "KNN asks the neighbours.",
    "Today (Lecture 17)", "SVM draws one line from a few border flowers.",
    nt("KNN needed every training example at question time.",
       "Logistic regression (Lecture 11) learned one line from all the data.",
       "SVM also learns one line, but only the examples at the border decide where it goes.",
       "Those border examples are called support vectors."),
    "Why learn SVM?");

  H.cards(S, "Why learn SVMs", [["Strong on small data", "A reliable classic."], ["Few points matter", "Support vectors only."],
    ["Grows into kernels", "Curved borders next."]],
    nt("For small and medium tables, SVMs are among the strongest classic methods.",
       "Only the support vectors decide the line, so the model is compact.",
       "The same idea, with kernels (Lecture 18), draws curved borders.",
       "SVMs also appear in exam questions every year: margin, support vectors, kernels."),
    "SVM in one picture.", { num: true, hot: 0 });

  H.picture(S, "2-17-definition.png", "A new flower in; the widest street; setosa out because f(x) is negative",
    nt("Definition with one input and one output. Input: a new flower with sepal length 5.0 cm and width 3.6 cm.",
       "Method: a linear SVM, a straight line with the widest empty street around it.",
       `Output: setosa, because f(x) = w·x + b = ${neg(hf.s)} is below 0. We will compute this by hand today.`,
       "The 100 flowers are real: the first two kinds of the iris data."));

  H.outcomes(S, ["Find the widest street", "Margin and support vectors."], ["Use the hard-margin rule", "f(x) = w·x + b; its sign gives the kind."], "2.9", "CO2");

  H.unitMap(S, MAP_TITLE, 8, MAP_NOTES(17), "Today: lines again, chosen a new way.");

  H.picture(S, "2-17-candidates.png", "Three hand lines with street widths 0.04, 0.06 and 0.14 cm; the SVM line has 0.24 cm",
    nt("All four lines separate setosa from versicolor without a single mistake.",
       "So which is best? Measure the street: grow it from the line until it touches the nearest flower.",
       `Line 1: 0.04 cm, line 2: 0.06 cm, line 3: 0.14 cm. The SVM line: ${L.width} cm, the widest possible.`,
       "Formal name: the margin. The SVM is a maximum-margin classifier."));

  H.mathRows(S, "Symbols we need today", [
    ["x", "a flower: (sepal length, sepal width)"],
    ["y", "its label: −1 setosa, +1 versicolor"],
    ["w", "weights: the direction of the line"],
    ["b", "bias: shifts the line"],
    ["f(x)", "w·x + b = w₁x₁ + w₂x₂ + b", 20, true]],
    nt("x is a point with two numbers, x₁ = sepal length and x₂ = sepal width.",
       "y is the label. SVMs use −1 and +1, not 0 and 1, because the sign does the work.",
       "w = (w₁, w₂) and b are what the SVM learns, like θ in Lecture 9. w·x = w₁x₁ + w₂x₂ is the dot product.",
       "The line is where f(x) = 0. The street edges are where f(x) = −1 and f(x) = +1."),
    "Watch the SVM find the street.", { lw: 1.2, step: 0.66 });

  videoSlide(S, "Watch: SVM on 100 real flowers (86 s)", "2-17-svm-animation.mp4", "2-17-svm-animation-cover.png",
    nt("Play once without stopping; no sound, you narrate.",
       "10 steps: flowers, three candidate lines, the widest street, support vectors, the rule, remove 20 flowers, then C = 10 and C = 1.",
       "Steps 9 and 10 preview Lecture 18 (soft margin). Today stop and discuss at step 8.",
       "File: 2-17-svm-animation.mp4 in 04_visuals. Same 100 flowers and numbers as every slide."));

  H.picture(S, "2-17-street.png", "The SVM street with its 4 support vectors ringed, f = −1 on one edge and +1 on the other",
    nt(`The SVM learned w = (${neg(w[0])}, ${neg(w[1])}) and b = ${neg(b)}. The solid line is f(x) = 0.`,
       "The dashed edges are f(x) = −1 (setosa side) and f(x) = +1 (versicolor side). No flower is inside.",
       "Exactly 4 flowers sit on the edges: the support vectors. Move any other flower a little: nothing changes.",
       "In the animation we removed 20 other flowers and the line stayed exactly the same."));

  H.mathRows(S, "Hard margin: widest street = smallest ‖w‖", [
    ["‖w‖", `√(${w[0]}² + ${-w[1]}²) = √${sq} = ${f2(nw)}`],
    ["width", `2 ÷ ‖w‖ = 2 ÷ ${f2(nw)} = ${f2(2 / nw)} cm`, 20, true],
    ["minimise", "½ ‖w‖²   (make the street wide)"],
    ["such that", "y_i (w·x_i + b) ≥ 1  for every flower i"]],
    nt("‖w‖ (the length of w) = √(w₁² + w₂²). The edges f = −1 and f = +1 are 2 ÷ ‖w‖ apart, in centimetres.",
       `Here ‖w‖ = ${f2(nw)}, so the street is ${f2(2 / nw)} cm wide. So 'widest street' and 'smallest ‖w‖' are the same goal.`,
       "i numbers the 100 flowers. The rule y_i (w·x_i + b) ≥ 1 says: every flower on its own side, outside the street.",
       "We minimise ½‖w‖², not ‖w‖: same answer, easier maths. How do we minimise with rules attached? Lagrange's idea, next."),
    "Minimise with a rule attached: Lagrange.", { lw: 1.5, step: 0.72 });

  const ty = N.v2.L17.toy, tn = N.v2.L17.tiny, fu = N.v2.L17.full;
  assert(ty.lam === 2 && ty.x === 1 && ty.y === 1 && ty.f === 2);
  near(tn.w[0], 2 * tn.d[0], 1e-9); near(tn.w[1], 2 * tn.d[1], 1e-9); near(1 - (tn.w[0] * 5.5 + tn.w[1] * 2.3), tn.b, 1e-9);
  near(2 / Math.hypot(tn.w[0], tn.w[1]), tn.width, 1e-9); near(fu.w_from_alpha[0], w[0], 0.006); near(fu.w_from_alpha[1], w[1], 0.006);
  assert(JSON.stringify(tn.sk.dual_coef) === "[-2,2]" && JSON.stringify(tn.sk.support) === "[0,1]");
  H.picture(S, "2-17-lagrange-idea.png", "Circles of x² + y² grow until one touches the line x + y = 2 at (1, 1); there the gradients (2, 2) and (1, 1) are parallel, so λ = 2",
    nt("Warm-up with no flowers: find the lowest point of the bowl f = x² + y² while staying on the road x + y = 2.",
       "The circles are contours (all points with the same f). Grow them from the centre: the first one to touch the line is f = 2, at (1, 1).",
       "At the touch point the two uphill arrows are parallel: ∇f = (2, 2) and ∇g = (1, 1). ∇ (nabla) = gradient.",
       "∇f = λ ∇g with λ = 2. λ (lambda) is the Lagrange multiplier: how hard the line pushes back. Move the line to 2.2 and the best f rises by about λ × 0.2."));

  H.mathRows(S, "Lagrange by hand: x² + y² on x + y = 2", [
    ["Lagrangian", "L = x² + y² − λ (x + y − 2)"],
    ["slopes = 0", "2x − λ = 0,   2y − λ = 0"],
    ["so", "x = y = λ ÷ 2"],
    ["on the line", "λ/2 + λ/2 = 2   →   λ = 2"],
    ["answer", `x = y = ${ty.x}, best f = ${ty.f}, λ = ${ty.lam}`, 20, true]],
    nt("L (the Lagrangian) = the thing to minimise minus λ times the rule written as '= 0'.",
       "Set the slope of ℒ to zero for x and for y. That is exactly the picture's rule ∇f = λ ∇g.",
       `Put x = y = λ/2 into the rule x + y = 2: λ = 2, so x = y = 1 and f = 2. Same as the picture.`,
       "Students: minimise x² + y² on x + y = 4. (Answer: x = y = 2, λ = 4.)"),
    "The SVM does the same, one λ per flower.", { lw: 1.7, step: 0.62 });

  videoSlide(S, "Watch: the Lagrange multiplier on 3 flowers (100 s)", "2-17-lagrange-multiplier-animation.mp4", "2-17-lagrange-multiplier-animation-cover.png",
    nt("Play once without stopping; no sound, you narrate. Three real flowers: A (4.9, 3.1) and C (5.0, 3.6) setosa, B (5.5, 2.3) versicolor.",
       "11 steps: flowers, one rule each, add A's and B's rules (b cancels), the plane of weights, circles grow, touch, parallel arrows, λ = 2, α on the flowers, w from α, the street.",
       "Pause at step 8 (λ = 2) and step 9 (α = 2, 2, 0). Ask: why does C get α = 0? (Its rule is not tight: f(C) = −1.68.)",
       "File: 2-17-lagrange-multiplier-animation.mp4 in 04_visuals. Every number is checked against scikit-learn."));

  sheetSlide(S, "Six key frames of the Lagrange animation", "2-17-lagrange-multiplier-animation-contact-sheet.png",
    nt("Six frames for the PDF and for revision.",
       "1: add the rules of A and B: 0.6w₁ − 0.8w₂ ≥ 2. 2: the circles of ½‖w‖² grow. 3: one touches the line at w* = (1.2, −1.6).",
       "4: the arrows are parallel, (1.2, −1.6) = 2 × (0.6, −0.8), so λ = 2. 5: α = 2 for A and B, 0 for C.",
       "6: the street, 1.0 cm wide, with the numbers scikit-learn gives."));

  H.mathRows(S, "Tiny SVM by hand: α, then w, b, street", [
    ["flowers", "A (4.9, 3.1) −1,  B (5.5, 2.3) +1,  C (5.0, 3.6) −1", 17],
    ["α", "α = 2 for A and B (λ of the touch);  α = 0 for C", 17],
    ["w = Σαyx", `2(5.5, 2.3) − 2(4.9, 3.1) + 0 = (${tn.w[0]}, ${neg(tn.w[1])})`, 17],
    ["b", `1 − w·B = 1 − ${f2(tn.wB)} = ${neg(tn.b)}`, 17],
    ["width", `2 ÷ ‖w‖ = 2 ÷ 2 = ${tn.width.toFixed(1)} cm`, 19, true]],
    nt(`The 3 flowers are real iris rows ${tn.rows.join(", ")}. α (alpha) is the SVM's name for the Lagrange multiplier of each flower's rule.`,
       "Only A and B have tight rules (f = −1 and +1), so only they push. With B − A = (0.6, −0.8) of length 1, α = 2 ÷ 1² = 2.",
       `Check: f(C) = ${neg(tn.f[2])}, beyond −1, so C is outside the street and α = 0. ½‖w‖² = ${tn.half_w2}, the touch value of the video.`,
       `scikit-learn SVC(kernel='linear', C=1e6) gives dual_coef_ = (−2, 2) (that is α·y), coef_ = (1.2, −1.6), intercept_ = ${neg(tn.sk.b)}.`),
    null, { lw: 1.6, step: 0.62, foot: "scikit-learn agrees: dual_coef_ (−2, 2), coef_ (1.2, −1.6), intercept_ −1.92", footY: 4.45 });

  H.picture(S, "2-17-alphas.png", `On all 100 flowers only the 4 support vectors get α > 0: ${fu.alpha.join(", ")}; the other ${fu.n_zero} get 0`,
    nt("Back to today's 100 flowers. scikit-learn's dual_coef_ holds α·y for each support vector.",
       `The 4 support vectors get α = ${fu.alpha.join(", ")}. The other ${fu.n_zero} flowers get α = 0: they are outside the street and do not push.`,
       `Σ α·y = 0 is one of the rules the αs must keep. And w = Σ αᵢ yᵢ xᵢ = (${neg(fu.w_from_alpha[0])}, ${neg(fu.w_from_alpha[1])}): exactly coef_.`,
       "This is why removing 20 non-support flowers (in the first video) did not move the line: their α was 0."));

  H.mathRows(S, "Name a new flower: the sign of f(x)", [
    ["new flower", "x = (5.0, 3.6)"],
    ["f(x)", `${hf.t1.toFixed(2)} − ${(-hf.t2).toFixed(2)} − ${-b} = ${neg(hf.s.toFixed(2))}`],
    ["sign", "negative → setosa (−1)", 20, true]],
    nt("To name a new flower, compute f(x) = w·x + b and look only at the sign.",
       `${w[0]} × 5.0 = ${hf.t1.toFixed(2)} and ${-w[1]} × 3.6 = ${(-hf.t2).toFixed(2)}. Total ${neg(hf.s)}: negative, so setosa.`,
       `It is well outside the street: its distance from the line is |f(x)| ÷ ‖w‖ ≈ ${L.far_d} cm.`,
       "Students try (6.0, 2.8): f is positive, so versicolor."),
    "Now in Python.", { lw: 1.6, step: 0.85 });

  H.codeSlide(S, "A hard-margin SVM in scikit-learn", L.py,
    nt("SVC(kernel='linear') is the SVM with a straight line. C = 1e6 (a million) makes it almost a hard margin.",
       "coef_ gives w and intercept_ gives b: the same numbers we used by hand.",
       `support_ lists the 4 support vectors out of ${L.n}; dual_coef_ gives α·y for each, the Lagrange multipliers.`,
       "The last line rebuilds w = Σ αᵢ yᵢ xᵢ from the αs: the same w. Ask: what is α for any other flower? (Zero.)"));

  H.picture(S, "2-17-failure-overlap.png", "Versicolor and virginica overlap: the best line still gets 27 of 100 wrong",
    nt("When it fails: take versicolor and virginica with the same two sepal features.",
       "The kinds overlap. No straight line has an empty street, so the hard-margin problem has no answer.",
       `The best a line can do is ${Math.round(L.vv_train_acc * 100)} % right on the training flowers: ${L.vv_wrong} on the wrong side.`,
       "Real data almost always overlaps a little. Lecture 18 lets some flowers break the rule, for a price."));

  H.bridge(S, "Lecture 18: soft margin and kernels", "Let a few flowers inside the street for a price C, and bend the border with a kernel.",
    nt("Two problems are left: overlapping kinds, and borders that are not straight.",
       "Soft margin: allow flowers inside the street, each with a cost. C sets the price.",
       "Kernel trick: compute the SVM in a bigger feature space without building it, so the border can curve.",
       "Homework: w = (3, 4). How wide is the street? (Answer: 0.4.)"));

  H.threeThings(S, [["Widest street", "Width = 2 ÷ ‖w‖."], ["Lagrange touch", "Best point: ∇f = λ∇g."],
    ["α > 0: SVs only", "w = Σαᵢyᵢxᵢ."]],
    nt("Ask three students to say one each in their own words.",
       `1: of the lines that separate, the SVM keeps the widest street, here ${L.width} cm; for (5.0, 3.6), f(x) = ${neg(hf.s)} < 0, so setosa.`,
       "2: the best point is where a contour just touches the rule's line; there the arrows are parallel and λ is their ratio (λ = 2 twice today).",
       "3: only the support vectors get α > 0 (2, 2, 0 for the tiny SVM; 4 of 100 flowers today), and w is built from them alone."));

  H.mcq(S, 1, "After training an SVM, which flowers get a Lagrange multiplier α > 0?", ["All flowers equally", "The flowers farthest from the line",
    "None: α is always 0", "Only the support vectors"], 3,
    nt("Answer: D. Only flowers on the street edges have tight rules, so only they push: α > 0. All others get α = 0.",
       "A: that describes least squares, where every point counts.",
       "B: far flowers are outside the street; their rule is not tight, so α = 0.",
       "C: then w = Σ αᵢ yᵢ xᵢ would be 0 and there would be no line."));
  H.mcq(S, 2, "An SVM has w = (3, 4). The street width 2 ÷ ‖w‖ is…", ["2 ÷ 7", "0.5", "0.4", "5"], 2,
    nt("Answer: C. ‖w‖ = √(9 + 16) = 5, so the width is 2 ÷ 5 = 0.4.",
       "A: adds 3 + 4 instead of taking the length.",
       "B: forgets the 2 on top and uses 2 ÷ 4.",
       "D: is ‖w‖ itself, not the width."));
  H.mcq(S, 3, "For a new flower f(x) = w·x + b = −2.5. With setosa = −1, the flower is…",
    ["versicolor", "setosa", "inside the street", "impossible to say"], 1,
    nt("Answer: B. f(x) is negative, so the flower is on the setosa side.",
       "A: versicolor needs f(x) > 0.",
       "C: inside the street means −1 < f(x) < 1; −2.5 is outside.",
       "D: the sign of f(x) always decides."));

  H.readMore(S, [["Main", BOOKS.murphy + ", Sec. 14.5"], ["Deeper", BOOKS.bishop + ", Sec. 7.1 and App. E"],
    ["Also", BOOKS.esl + ", Sec. 4.5.2 and 12.2"], ["Hands-on", BOOKS.geron + ", Ch. 5"]],
    `${DATA.iris}. Video watermark: the lecturer's own photo.`,
    nt("Murphy 14.5 derives the maximum-margin classifier.",
       "Bishop 7.1 is the standard reference for SVMs; Appendix E explains Lagrange multipliers with the same touching picture.",
       "ESL 4.5.2 calls it the optimal separating hyperplane; 12.2 adds the soft margin.",
       "Géron chapter 5 shows SVMs in scikit-learn with clear pictures."));
}

// =====================================================================
// LECTURE 18: soft margin, C, kernel trick, RBF, Python (ILO 2.10)
// =====================================================================
function lecture18() {
  const S = "Lecture 18 · SVM: soft margin, kernels";
  const L = N.L18, soft = L.soft, po = L.poly;
  near(po.phix[0] * po.phiz[0] + po.phix[1] * po.phiz[1] + po.phix[2] * po.phiz[2], po.k, 0.05);
  assert(po.dot === 1 * 3 + 2 * 1 && po.k === 25);
  near(1 - L.odd_margin, L.odd_xi, 1e-9);
  near(Math.exp(-1), L.rbf[1].k, 0.001);
  const gam = L.gamma, out = L.py.out.split("\n");

  H.titleSlide(S, "SVM, part 2: soft margin and kernels", 18,
    nt("Last time: the hard-margin SVM, the widest empty street between two kinds.",
       "It failed when the kinds overlap, and it can only draw straight lines.",
       "Today: the soft margin fixes overlap; the kernel trick bends the border.",
       "Then SVC with an RBF kernel in scikit-learn."));

  H.hook(S, "How much sugar in your chai?", "2 spoons", "too little or too much: both wrong",
    [["0.5, 1: too little", "pattern"], ["2, 2.5: just right"], ["3.5, 4: too much", "pattern"]], "No single cut separates them.",
    nt("Six cups of chai with 0.5, 1, 2, 2.5, 3.5 and 4 spoons of sugar (example numbers).",
       "Only 2 and 2.5 are 'just right'. The wrong ones sit on BOTH sides.",
       "A straight cut (one threshold) can never put both wrong groups on one side.",
       "Today we fix this with a new feature, and then with a kernel."),
    "Today: two fixes for messy data.");

  H.trans(S, "From a hard street to a flexible one", "Last time (Lecture 17)", "Hard margin: nobody inside.",
    "Today (Lecture 18)", "Allow a few inside; bend the border.",
    nt("Recall: the hard-margin SVM asked y_i (w·x_i + b) ≥ 1 for every flower.",
       "With versicolor and virginica no line can do that: 27 flowers were on the wrong side.",
       "We keep the same idea, the widest street, but pay a price for each flower that breaks the rule.",
       "And we lift the data so a straight line in a bigger space becomes a curve in ours."),
    "Two problems, two fixes.");

  H.cards(S, "Two problems, two fixes", [["Overlap", "Soft margin with a price C."], ["Curved border", "The kernel trick."]],
    nt("Problem 1: kinds overlap, so no empty street exists. Fix: the soft margin.",
       "Problem 2: the true border is curved (the chai, the two rings). Fix: kernels.",
       "In scikit-learn both are settings of one class, SVC: C for the first, kernel for the second.",
       "First the soft margin, on the same 100 iris flowers as Lecture 17."),
    "Kernel SVM in one picture.", { num: true, hot: 0 });

  H.picture(S, "2-18-definition.png", "A point in; an RBF-kernel SVM with a round border; 'inner ring' out",
    nt("Definition with one input and one output. Input: the point (0.1, 0.2).",
       "Method: an SVM with an RBF kernel. Its border is a circle, though the SVM still draws a 'straight line' in a hidden space.",
       "Output: inner ring. A straight-line SVM could not do this.",
       "The 200 points are generated by scikit-learn's make_circles: two rings, one inside the other."));

  H.outcomes(S, ["Tune a soft margin", "Slack ξ and the price C."], ["Use a kernel", "Polynomial and RBF; SVC in Python."], "2.10", "CO2");

  H.unitMap(S, MAP_TITLE, 9, MAP_NOTES(18), "Today: SVMs for real, messy data.");

  H.picture(S, "2-18-soft-c.png", "Four soft-margin SVMs: C = 1000, 10, 1, 0.1 give widths 0.24, 0.35, 0.63, 1.11 cm",
    nt("Same 100 iris flowers as Lecture 17. Now flowers may sit inside the street, each for a price C.",
       `C = 1000: strict, ${soft[0].width} cm, nobody inside. C = 10: ${soft[1].width} cm, ${soft[1].inside} inside.`,
       `C = 1: ${soft[2].width} cm, ${soft[2].inside} inside. C = 0.1: ${soft[3].width} cm, ${soft[3].inside} inside.`,
       "Small C = cheap mistakes = wide, relaxed street. Big C = expensive mistakes = narrow, strict street."));

  const ty18 = N.v2.L18.types, ex = N.v2.L18.examples, t1 = ty18.find((t) => t.C === 1);
  ex.forEach((e) => near(Math.max(0, 1 - e.yf), e.xi, 0.006));
  assert(t1.outside + t1.inside + t1.wrong === 100);
  H.mathRows(S, "Slack ξ: three real flowers, three cases", [
    ["formula", "ξ = max(0, 1 − y·f(x))   (ξ = xi, slack)"],
    [`row ${ex[0].row}`, `y·f = ${f2(ex[0].yf)}  → ξ = 0: outside the street`],
    [`row ${ex[1].row}`, `y·f = ${f2(ex[1].yf)}  → ξ = ${f2(ex[1].xi)}: inside, right side`],
    [`row ${ex[2].row}`, `y·f = ${neg(f2(ex[2].yf))} → ξ = ${f2(ex[2].xi)}: wrong side`, 19, true]],
    nt("Now the hard pair from Lecture 17's failure: versicolor (−1) against virginica (+1). We use petal length and width, C = 1.",
       "y·f(x) says how far a flower is on its own side, in units of the half street. 1 or more: outside; 0 to 1: inside; below 0: wrong side.",
       `Row ${ex[0].row} is safe (ξ = 0). Row ${ex[1].row} is inside the street but still named right: a margin violation (ξ = ${f2(ex[1].xi)}).`,
       `Row ${ex[2].row} is on the wrong side: misclassified (ξ = ${f2(ex[2].xi)} > 1). Students: y·f = 0.4 gives ξ = 0.6, which case?`),
    "Every flower, coloured by its case.", { lw: 1.4, step: 0.72 });

  H.picture(S, "2-18-two-errors.png", `Soft-margin SVM on versicolor and virginica: ${t1.outside} outside, ${t1.inside} inside the street, ${t1.wrong} on the wrong side`,
    nt("The two SVM errors, on one picture. Navy: ξ = 0, outside the street. Amber: 0 < ξ ≤ 1, inside but on the right side. Red: ξ > 1, wrong side.",
       `Counts at C = 1: ${t1.outside} outside, ${t1.inside} margin violations, ${t1.wrong} misclassified.`,
       "Margin violation (inside the street) is not a mistake: the flower is still named correctly. It only costs a little slack.",
       "Misclassified (wrong side) is a real mistake. Only these count in the error rate. (80 different points: some flowers repeat.)"));

  H.mathRows(S, "Soft margin: the training problem", [
    ["minimise", "½ ‖w‖² + C × (sum of all ξ_i)"],
    ["such that", "y_i (w·x_i + b) ≥ 1 − ξ_i,  ξ_i ≥ 0"],
    ["big C", "slack is costly → narrow street"],
    ["small C", "slack is cheap → wide street"]],
    nt("Two goals pull against each other: a wide street (small ‖w‖) and few rule-breakers (small total slack).",
       "C (a setting you choose) decides the balance. It is called a hyperparameter (a setting, not learned).",
       "With C huge, any slack is too costly: we are back to the hard margin of Lecture 17.",
       "scikit-learn: SVC(kernel='linear', C=1). C = 1 is the default."),
    "The numbers for three prices C.", { lw: 1.5, step: 0.72 });

  H.table(S, "C on the hard pair: fewer inside, same mistakes", [["C", "width (cm)", "inside: 0 < ξ ≤ 1", "wrong side: ξ > 1", "total ξ"],
    ...ty18.map((t) => [String(t.C), f2(t.width), String(t.inside), String(t.wrong), t.sum_xi.toFixed(1)])],
    nt("Real fits on the 100 versicolor and virginica flowers (petal sizes) for three prices C.",
       `As C grows, the street narrows (${ty18.map((t) => f2(t.width)).join(" → ")} cm) and fewer flowers sit inside (${ty18.map((t) => t.inside).join(" → ")}).`,
       `The wrong-side count stays ${t1.wrong}: these flowers overlap so much that no line can fix them.`,
       "Big C fights the margin violations; it cannot remove true overlap. Choose C on held-out data (Lecture 44)."),
    "So what does the SVM really make small?", { colW: [1.0, 1.6, 2.4, 2.4, 1.6], rowH: 0.5 });

  H.picture(S, "2-18-hinge.png", `Hinge loss ${t1.hinge} against 0-1 error ${t1.err01} on the same flowers; hinge also charges flowers inside the street`,
    nt("Loss and error are different things. Error (0-1 error) counts mistakes: 1 on the wrong side, else 0. It is what we report.",
       "Loss is the penalty training makes small. The SVM's loss is the hinge loss, max(0, 1 − y·f(x)), which is exactly ξ.",
       `At C = 1: error rate ${t1.err01} (5 of 100), mean hinge loss ${t1.hinge}. The hinge also charges the ${t1.inside} flowers inside the street.`,
       "Why train on the hinge? It has a slope that tells the SVM which way to move; the 0-1 step is flat almost everywhere (no slope)."));

  H.picture(S, "2-18-chai.png", "Chai sugar on one line cannot be cut; with a second feature x² one straight line separates",
    nt("Left: one feature, sugar x. 'Just right' sits in the middle, so no single cut works.",
       "Right: add a second feature x² (x squared). Each cup becomes a point (x, x²).",
       "Now the straight line x² = 4.5x − 4.5 has the just-right cups below it and the others above.",
       "A straight line in the bigger space is a curved border (two cut points) on the original line."));

  H.mathRows(S, "Kernel trick: same answer, no lifting", [
    ["two points", `x = (${po.x}), z = (${po.z})`.replace(/,(\d)/g, ", $1")],
    ["kernel", `k(x, z) = (x·z)² = (3 + 2)² = ${po.k}`],
    ["lift", `φ(x) = (${po.phix.join(", ")}), φ(z) = (${po.phiz.join(", ")})`, 16],
    ["check", `φ(x)·φ(z) = 9 + 12 + 4 = ${po.k}`, 20, true]],
    nt("φ (phi) = the lifting map: φ(x) = (x₁², √2·x₁x₂, x₂²) turns 2 numbers into 3.",
       "An SVM only ever needs dot products between points. So we never build φ: we compute k(x, z) = (x·z)² directly.",
       `Both ways give ${po.k}. The kernel did it with one dot product and one square.`,
       "Formal name: the polynomial kernel of degree 2. This shortcut is the kernel trick."),
    "The most used kernel: RBF.", { lw: 1.6, step: 0.72 });

  H.picture(S, "2-18-rbf.png", "RBF kernel value against distance: 1.000, 0.368, 0.018, 0.000 at distance 0, 1, 2, 3",
    nt("RBF (radial basis function) kernel: k(x, z) = exp(−γ‖x − z‖²). γ (gamma) is a setting you choose.",
       `With γ = 1: same point gives 1; distance 1 gives ${L.rbf[1].k}; distance 2 gives ${L.rbf[2].k}; distance 3 almost 0.`,
       "So it is a similarity: near points count a lot, far points almost nothing, like KNN's neighbours.",
       "Its hidden feature space has infinitely many dimensions, yet each kernel value is one exp()."));

  H.picture(S, "2-18-circles.png", "Two rings: linear SVM test accuracy 0.517; RBF SVM 1.0",
    nt("make_circles: 200 generated points, an inner ring and an outer ring. 140 to train, 60 to test.",
       `A straight-line SVM gets ${out[0].split(" ").pop()}: no better than a coin toss.`,
       `The RBF SVM draws a round border and gets ${out[2].split(" ").pop()} on the test points.`,
       "Same SVM idea, the widest street, only computed with a kernel."));

  H.codeSlide(S, "Three kernels on two rings, in scikit-learn", L.py,
    nt("SVC(kernel=...) picks the kernel. degree=2 is used only by the polynomial kernel.",
       "linear: a straight line. poly with degree 2: the x² trick of the chai slide. rbf: the default kernel of SVC.",
       `Output: linear ${out[0].split(" ").pop()}, poly ${out[1].split(" ").pop()}, rbf ${out[2].split(" ").pop()}.`,
       "For real data, scale the features first (Lecture 16): kernels use distances too."));

  H.picture(S, "2-18-gamma.png", "RBF SVM on breast cancer: test accuracy 0.953 at γ = 0.01, falling to 0.626 at γ = 10",
    nt(`When it fails: RBF SVM on ${L.n_cancer} real tumours (30 features, scaled), with growing γ.`,
       `γ = 0.01: train ${gam[0].train}, test ${gam[0].test}. γ = 10: train ${gam[3].train}, test ${gam[3].test}.`,
       "Big γ makes each training point similar only to itself. The SVM memorises the training set.",
       "This is overfitting (memorising, not learning). Choose γ and C on held-out data."));

  H.cards(S, "Choosing C and γ", [["C", "Small: wide street. Big: strict."], ["γ (gamma)", "Small: smooth. Big: wiggly."],
    ["How", "Try values on held-out data."]],
    nt("C and γ are hyperparameters: you set them, the SVM does not learn them.",
       "Start with the defaults (C = 1, gamma='scale'), then try values 10 times apart: 0.01, 0.1, 1, 10.",
       "Judge each pair on held-out data, never on the training score.",
       "Lecture 44 automates this search (grid search). Today only the idea."),
    null, { num: true, hot: 1 });

  H.bridge(S, "Lecture 19: Bayesian learning", "Every classifier so far gives one answer. Next: an answer with a chance, from Bayes' theorem.",
    nt("KNN, trees and SVMs say 'setosa' or 'versicolor' with no sense of how sure they are.",
       "Next time: probabilities. How sure are we, and how does evidence change our belief?",
       "One local example: will the 8:10 local be late when it rains?",
       "Homework: RBF with γ = 1, distance 1.5: compute exp(−2.25). (About 0.105.)"));

  H.threeThings(S, [["Two SVM errors", "ξ ≤ 1 inside; ξ > 1 wrong."], ["Kernel trick", "Lift without building φ."],
    ["Tune C and γ", "On held-out data."]],
    nt("Ask three students to say one each in their own words.",
       `1: ξ = max(0, 1 − y·f(x)). Inside but right side is a margin violation; ξ > 1 is a mistake. Hinge loss ${t1.hinge}, error ${t1.err01}.`,
       `2: (x·z)² = ${po.k} equals φ(x)·φ(z) = ${po.k}, without building φ.`,
       `3: γ = 10 scored ${gam[3].train} on training but ${gam[3].test} on test.`));

  H.mcq(S, 1, "You make C much smaller. The street becomes…", ["narrower, with fewer flowers inside", "exactly the same",
    "narrower, with more flowers inside", "wider, with more flowers inside"], 3,
    nt("Answer: D. Small C makes slack cheap, so the SVM widens the street and lets more flowers in.",
       "A: that is what a bigger C does.",
       "B: C changes the balance, so the street changes.",
       "C: narrower and more inside do not go together."));
  H.mcq(S, 2, "A flower has y·f(x) = −0.5. Which is true?", ["ξ = 1.5: on the wrong side, misclassified", "ξ = 0.5: inside, still on its right side",
    "ξ = 0: outside the street", "ξ = −0.5: no slack needed"], 0,
    nt("Answer: A. ξ = max(0, 1 − (−0.5)) = 1.5, more than 1, so the flower is on the wrong side: a real mistake.",
       "B: inside-but-right-side needs 0 ≤ y·f(x) < 1, so ξ between 0 and 1.",
       "C: ξ = 0 needs y·f(x) ≥ 1.",
       "D: slack is never negative: max(0, …)."));
  H.mcq(S, 3, "RBF kernel with γ = 1. Two points are at distance 1. k(x, z) = …", ["1", "0", "0.368", "2.718"], 2,
    nt(`Answer: C. exp(−1 × 1²) = e^(−1) = ${L.rbf[1].k}.`,
       "A: 1 is for the same point (distance 0).",
       "B: 0 only for very far points.",
       "D: 2.718 is e, the sign was dropped."));

  H.readMore(S, [["Main", BOOKS.bishop + ", Sec. 7.1.1 and Ch. 6"], ["Deeper", BOOKS.esl + ", Sec. 12.2 and 12.3"],
    ["Also", BOOKS.murphy + ", Sec. 14.2 and 14.5"], ["Hands-on", BOOKS.geron + ", Ch. 5"]],
    `${DATA.iris}. ${DATA.cancer}. Two rings: make_circles (generated by scikit-learn). Chai: example numbers.`,
    nt("Bishop 7.1.1 covers overlapping classes (the soft margin); chapter 6 covers kernels.",
       "ESL 12.2 and 12.3: the support vector classifier and kernels.",
       "Murphy 14.2 lists common kernels; 14.5 is the SVM.",
       "Géron chapter 5 has the C and γ pictures in scikit-learn."));
}

// =====================================================================
// LECTURE 19: Bayes' theorem, MAP, prior/likelihood/posterior (ILO 2.11)
// =====================================================================
function lecture19() {
  const S = "Lecture 19 · Bayesian learning";
  const L = N.L19, u = L.upi, mp = L.map, out = L.py.out.split("\n");
  near((12 / 18) * (18 / 60) / (20 / 60), L.post, 0.005);
  near(u.tp / (u.tp + u.fp) * 100, u.post, 0.05);
  near(mp.late, L.lik * L.prior, 0.003); near(mp.on, L.lik_on * mp.p_on, 0.002);
  const ind = (n) => n.toLocaleString("en-IN");

  H.titleSlide(S, "Bayesian learning: update beliefs with evidence", 19,
    nt("Today we switch from lines and neighbours to probability.",
       "Bayes' theorem tells us how a belief should change when we see evidence.",
       "It gives a chance for each answer, not just one answer.",
       "Next lecture turns it into a classifier: Naive Bayes."));

  H.hook(S, "It rains in Chinsurah: will the 8:10 local be late?", "60 days", "a commuter's notebook (example numbers)",
    [["rainy days: 20"], ["late days: 18"], ["rainy AND late: 12", "hot"]], "Today it rains. How worried should you be?",
    nt("A daily commuter kept a notebook for 60 working days (example numbers).",
       "20 days had rain. On 18 days the 8:10 local was late. 12 days had both.",
       "Ask: this morning it is raining. What is the chance the train is late?",
       "Most students say 'high'. Bayes gives an exact number."),
    "Turn the notebook into chances.");

  H.trans(S, "From one answer to a chance for each answer", "Last time (Lecture 18)", "SVM: one hard answer, −1 or +1.",
    "Today (Lecture 19)", "Bayes: a chance for each answer.",
    nt("KNN and SVMs give one label. They do not say how sure they are.",
       "Logistic regression (Lecture 11) gave a chance, but for one fixed model.",
       "Bayes' theorem is the general rule for updating chances when new evidence arrives.",
       "It is the base of a whole family of methods: Bayesian learning."),
    "Why learn Bayes?");

  H.cards(S, "Why learn Bayes", [["Gives chances", "Not just one answer."], ["Uses the past", "Rare stays rare."],
    ["Base of Naive Bayes", "Spam filters."]],
    nt("A doctor, a bank or a spam filter needs to know how sure the answer is, not only the answer.",
       "Bayes combines what we knew before (the prior) with what we see now (the evidence).",
       "Forgetting the prior is a classic mistake; we will see it with a UPI fraud alarm.",
       "Next lecture: Naive Bayes, a fast classifier built from this one rule."),
    "Bayes in one picture.", { num: true, hot: 0 });

  H.picture(S, "2-19-definition.png", "Belief before P(late) = 0.3; see rain; Bayes' theorem; belief after P(late | rain) = 0.6",
    nt(`Definition with one input and one output. Input: the belief before, P(late) = ${L.prior}, plus the evidence 'it rains'.`,
       "Method: Bayes' theorem. Output: the belief after, P(late | rain) = 0.6.",
       "P(A) = the chance of A. P(A | B) = the chance of A given that B is true. The bar | reads 'given'.",
       "Prior = belief before evidence; posterior = belief after."));

  H.outcomes(S, ["Apply Bayes' theorem", "Prior, likelihood, evidence, posterior."], ["Pick the MAP answer", "The class with the biggest posterior."], "2.11", "CO2");

  H.unitMap(S, MAP_TITLE, 10, MAP_NOTES(19), "Today: learning with probabilities.");

  H.picture(S, "2-19-notebook.png", "60 squares: 20 rainy, 18 late, 12 both; P(late) 0.3, P(rain) 0.33, P(rain | late) 0.67",
    nt("Each square is one day. Blue = rainy. L = the train was late.",
       `P(late) = 18 ÷ 60 = ${L.prior}. P(rain) = 20 ÷ 60 = ${L.evid}.`,
       `P(rain | late) = 12 ÷ 18 = ${L.lik}: among late days, the share that were rainy.`,
       "Careful: P(rain | late) is not P(late | rain). Today's question is the second one."));

  H.mathRows(S, "Four words, one formula", [
    ["prior", `P(late) = ${L.prior}: belief before`],
    ["likelihood", `P(rain | late) = ${L.lik}: rain if late`],
    ["evidence", `P(rain) = ${L.evid}: how common rain is`],
    ["posterior", "P(late | rain): belief after", 20, true]],
    nt("Prior: what we believe before looking at today's weather.",
       "Likelihood: how likely the evidence (rain) is if the answer (late) is true.",
       "Evidence: how likely rain is overall. Posterior: what we believe after seeing rain.",
       "Bayes' theorem: posterior = likelihood × prior ÷ evidence."),
    "Now plug in the numbers.", { lw: 1.7 });

  H.mathRows(S, "Bayes' theorem, worked", [
    ["formula", "P(h | D) = P(D | h) × P(h) ÷ P(D)"],
    ["fill in", "= (12/18 × 18/60) ÷ (20/60)"],
    ["simplify", "= 12 ÷ 20"],
    ["answer", `P(late | rain) = ${L.post}`, 20, true]],
    nt("h = hypothesis (an answer we consider, here 'late'). D = data (what we saw, here 'rain').",
       "Use fractions, not rounded decimals, so nothing is lost: the 18s and the 60s cancel.",
       `So P(late | rain) = ${L.post}. Rain doubled the belief from ${L.prior} to ${L.post}.`,
       "Students: compute P(late | dry): 6 late days out of 40 dry days = 0.15."),
    "Check it on the picture.", { lw: 1.6 });

  H.picture(S, "2-19-rainy-days.png", "Only the 20 rainy days are kept; 12 of them were late; 0.3 becomes 0.6",
    nt("'Given rain' means: keep only the rainy days and forget the rest.",
       "Of the 20 rainy days, 12 were late: 12 ÷ 20 = 0.6, the same as Bayes' theorem.",
       "Bayes' theorem is just this counting, written for when we know the three chances but not the table.",
       "That is the usual case: a spam filter knows P(word | spam), not a table of every message."));

  H.mathRows(S, "MAP: pick the answer with the biggest posterior", [
    ["late", `P(rain|late) P(late) = ${L.lik} × ${L.prior} = ${mp.late}`, 17],
    ["on time", `P(rain|on time) P(on time) = ${L.lik_on} × ${mp.p_on} = ${f3(mp.on)}`, 17],
    ["MAP", `late wins: ${mp.late} > ${f3(mp.on)}`, 20, true]],
    nt("MAP = maximum a posteriori: choose the hypothesis with the biggest posterior.",
       "P(rain) is the same for both answers, so we can skip dividing by it and compare likelihood × prior.",
       `P(rain | on time) = 8 ÷ 42 = ${L.lik_on}: of 42 on-time days, 8 were rainy.`,
       `Divide each by their sum: ${mp.late} ÷ (${mp.late} + ${f3(mp.on)}) = 0.6. The same posterior again.`),
    "Same answer with logs, the safe way.", { lw: 1.4, step: 0.8 });

  const lg = N.v2.L19.map_log;
  near(lg.late + lg.lik_late, lg.sum_late, 0.002); near(lg.on + lg.lik_on, lg.sum_on, 0.002); near(Math.exp(lg.sum_late), mp.late, 0.002);
  H.mathRows(S, "MAP with logs: add, do not multiply", [
    ["late", `ln ${L.prior} + ln ${L.lik} = ${neg(lg.late)} ${neg(lg.lik_late).replace("−", "− ")} = ${neg(lg.sum_late)}`, 18],
    ["on time", `ln ${mp.p_on} + ln ${L.lik_on} = ${neg(lg.on)} ${neg(lg.lik_on).replace("−", "− ")} = ${neg(lg.sum_on)}`, 18],
    ["MAP", `late wins: ${neg(lg.sum_late)} > ${neg(lg.sum_on)}`, 20, true]],
    nt("log score = log prior + log likelihood. ln = natural log (log to base e). In ML, h is a class and D is the features of one example.",
       "Log never changes which number is bigger (it only goes up), so the MAP winner is the same: late.",
       `Check: e^(${neg(lg.sum_late)}) = ${mp.late}, the product from the last slide.`,
       "Why bother? With many clues the product becomes too small for the computer; the sum of logs stays safe. Lecture 11 showed the same for likelihood."),
    "Now a case where intuition fails.", { lw: 1.4, step: 0.8, foot: "log keeps the order; × becomes +; tiny products stay safe", footY: 3.6 });

  H.picture(S, "2-19-upi.png", "A UPI fraud alarm: 99 real fraud against 4,995 false alarms; P(fraud | alarm) = 1.9 %",
    nt(`Example numbers: ${ind(u.pay)} UPI payments, ${u.fraud} of them fraud. The alarm catches 99 % of fraud and wrongly rings on 5 % of normal payments.`,
       `Alarms: ${u.tp} real fraud plus ${ind(u.fp)} normal payments.`,
       `So when the alarm rings, the chance of fraud is only ${u.post} %. Most students guess 99 %.`,
       "The prior (fraud is rare) matters as much as the alarm's quality."));

  H.mathRows(S, "The UPI alarm with Bayes' theorem", [
    ["prior", `P(fraud) = ${u.fraud} ÷ ${ind(u.pay)} = 0.001`],
    ["likelihood", "P(alarm | fraud) = 0.99"],
    ["evidence", `P(alarm) = (${u.tp} + ${ind(u.fp)}) ÷ ${ind(u.pay)}`],
    ["posterior", `P(fraud | alarm) = ${u.tp} ÷ ${ind(u.tp + u.fp)} = ${u.post} %`, 19, true]],
    nt("Same four words as the train example.",
       `0.99 × 0.001 ÷ (${ind(u.tp + u.fp)} ÷ ${ind(u.pay)}) = ${u.tp} ÷ ${ind(u.tp + u.fp)}.`,
       "Lesson for ML: a classifier for a rare class can look accurate and still raise mostly false alarms.",
       "Lecture 42 names this precision (of the alarms, how many are real)."),
    "Now in Python, on real flowers.", { lw: 1.7 });

  H.codeSlide(S, "Bayes' theorem on 150 real iris flowers", L.py,
    nt("Hypothesis h: the flower is virginica. Data D: its petal is longer than 5 cm.",
       `Prior ${out[0].split(" ")[1]}, likelihood ${out[0].split(" ")[4]}, evidence ${out[0].split(" ").pop()}.`,
       `Bayes' theorem gives ${out[1].split(" ").pop()}; counting the long-petal flowers directly gives ${out[2].split(" ").pop()}. They agree.`,
       "So a long petal makes virginica very likely."));

  const l9 = N.v2.L19;
  near(l9.h3_55[0] * l9.h3_55[1] * l9.h3_55[2], l9.p3_55, 0.002); near(l9.h3_50[0] * l9.h3_50[1] * l9.h3_50[2], l9.p3_50, 0.0005);
  H.picture(S, "2-19-pdf-probability.png", `Virginica petal length: the PDF height at 5.0 cm is ${l9.h50}, a density; the area between 5.0 and 6.0 cm is ${l9.area}, a probability`,
    nt("When the clue is a measurement (a length, not rain or no rain), we need the same three words as Lecture 11: PDF, probability, likelihood.",
       `PDF (probability density function) = the bell curve. Its height at 5.0 cm is ${l9.h50}: a density, not a probability. Heights can even be above 1.`,
       `Probability = the AREA under the PDF between two values: P(5.0 ≤ length ≤ 6.0) = ${l9.area}. The real share of the 50 flowers is ${l9.share}.`,
       "One exact value, like exactly 5.0 cm, has no width, so its probability is 0."));

  H.mathRows(S, "Likelihood by hand: 3 flowers, two guesses", [
    ["data (fixed)", `petal lengths ${l9.x3.map((v) => v.toFixed(1)).join(", ")} cm`],
    ["μ = 5.55", `${l9.h3_55.map((v) => v.toFixed(3)).join(" × ")} = ${l9.p3_55}`],
    ["μ = 5.0", `${l9.h3_50.map((v) => v.toFixed(3)).join(" × ")} = ${l9.p3_50}`],
    ["better μ", "5.55: about 9 times more likely", 20, true]],
    nt(`Likelihood: the data stay fixed and the parameter moves. Here the data are 3 real virginica flowers; the parameter is the mean μ (mu); sd stays ${l9.sd}.`,
       "For each guess of μ, read the PDF height at each flower and multiply: that product is the likelihood of that μ.",
       `μ = 5.55 gives ${l9.p3_55}; μ = 5.0 gives ${l9.p3_50}. The data fit μ = 5.55 better.`,
       "Words to keep apart: probability asks about data for a fixed model; likelihood asks about models for fixed data."),
    "Now all 50 flowers, and every μ.", { lw: 1.7, step: 0.72 });

  H.picture(S, "2-19-likelihood-log.png", `Likelihood of the 50 flowers peaks at μ = ${l9.best}; the log-likelihood peaks at the same μ`,
    nt(`Slide μ from 5.0 to 6.1 and multiply the 50 heights each time. The likelihood peaks at μ = ${l9.best}, the average petal length.`,
       `But the peak value is ${l9.L_best} (about 2 × 10⁻¹⁸). With 1,000 such heights the computer prints 0.0 (underflow, too small to store).`,
       `Take logs: the product becomes a sum, log L = ${neg(l9.logL_best)} at the peak, a safe number. Log only goes up, so the peak stays at ${l9.best}.`,
       "Hammer it in: log keeps the best answer, turns × into +, and keeps numbers safe. That is why ML maximises the LOG-likelihood (−log likelihood = log loss, Lecture 11)."));

  H.cards(S, "When Bayes goes wrong", [["Shaky counts", "60 days is a small notebook."], ["Zero counts", "Never seen ≠ impossible."],
    ["Forgot the prior", "The UPI alarm trap."]],
    nt("Bayes is exact, but only as good as its numbers. Chances from a few days of notes are rough.",
       "If an event never appeared in the notebook, its chance is 0, and Bayes can never recover from a 0.",
       "Forgetting the prior gave 99 % instead of 1.9 % for the UPI alarm.",
       "Next lecture fixes zero counts with a simple trick: add one."),
    null, { num: true, hot: 2 });

  const ct = N.v2.L19.count, cl = ct[ct.length - 1];
  H.picture(S, "2-19-fails-count.png", `With ${cl.k} yes/no clues only ${cl.seen} of ${cl.n_test} test patterns were seen in training; counting falls to ${cl.count_acc}, Naive Bayes keeps ${cl.nb_acc}`,
    nt("It fails here: exact Bayes needs P(all clues together | class), counted from a table. Real data: 569 breast tumours, each feature turned into a yes/no clue.",
       `With 2 to 12 clues counting works well (up to ${Math.max(...ct.map((c) => c.count_acc)).toFixed(3)}). But k clues make 2^k patterns: 30 clues make over a billion.`,
       `With ${cl.k} clues only ${cl.seen} of ${cl.n_test} test tumours match any training pattern. Counting falls to ${cl.count_acc}; for unseen patterns it can only guess the prior.`,
       `Use this instead: Naive Bayes (next lecture) multiplies one chance per clue and keeps ${cl.nb_acc}.`));

  H.bridge(S, "Lecture 20: Naive Bayes", "Many clues at once: every word of an SMS, every measurement of a flower. Multiply one chance per clue.",
    nt("Today we had one clue: rain, or one long petal.",
       "Real examples have many clues. Naive Bayes multiplies one chance per clue, assuming the clues do not affect each other.",
       "We will build a tiny spam filter by hand, then use scikit-learn.",
       "Homework: prior 0.2, likelihood 0.9, evidence 0.3. Posterior? (Answer: 0.6.)"));

  H.threeThings(S, [["Bayes' theorem", "Keep the prior: rare stays rare."], ["MAP with logs", "Add log prior and log likelihood."],
    ["PDF height ≠ probability", "Area is probability."]],
    nt("Ask three students to say one each in their own words.",
       `1: P(late | rain) = ${L.lik} × ${L.prior} ÷ ${L.evid} = ${L.post}. Forget the prior and the UPI alarm looks 99 % sure; it is ${u.post} %.`,
       `2: late ${neg(N.v2.L19.map_log.sum_late)} against on time ${neg(N.v2.L19.map_log.sum_on)} in logs: MAP says late, as with products.`,
       `3: the PDF height at 5.0 cm was ${N.v2.L19.h50}; the probability between 5.0 and 6.0 cm was the area, ${N.v2.L19.area}. Likelihood: data fixed, μ moves.`));

  H.mcq(S, 1, "For a measured value such as petal length, which one is a probability?", ["The height of the PDF at that value",
    "The area under the PDF between two values", "The likelihood of the mean", "The log of the PDF height"], 1,
    nt("Answer: B. Probability is the area under the PDF between two values, e.g. 0.638 between 5.0 and 6.0 cm.",
       "A: a height is a density; it can even be above 1.",
       "C: likelihood scores a model (a value of μ) for fixed data; it is not a probability of the data range.",
       "D: a log-height is a score used to add instead of multiply, not a probability."));
  H.mcq(S, 2, "Prior 0.5, likelihood 0.6, evidence 0.4. The posterior is…", ["0.75", "0.4", "0.12", "0.2"], 0,
    nt("Answer: A. 0.6 × 0.5 ÷ 0.4 = 0.75.",
       "B: forgets to multiply by the prior and divide: just copies the evidence.",
       "C: multiplies all three numbers.",
       "D: multiplies the prior by the evidence (0.5 × 0.4)."));
  H.mcq(S, 3, "MAP picks the class with the biggest…", ["prior", "evidence", "likelihood", "posterior"], 3,
    nt("Answer: D. MAP = maximum a posteriori: the biggest posterior.",
       "A: the prior alone ignores the evidence.",
       "B: the evidence is the same for every class.",
       "C: the likelihood alone ignores how common each class is (the UPI trap)."));

  H.readMore(S, [["Main", BOOKS.mitchell + ", Sec. 6.2 and 6.3"], ["Deeper", BOOKS.bishop + ", Sec. 1.2"],
    ["Also", BOOKS.murphy + ", Sec. 2.2 and 5.2"]],
    `${DATA.iris}. ${DATA.cancer}. Commuter notebook and UPI alarm: example numbers made up for class.`,
    nt("Mitchell 6.2 states Bayes' theorem for learning; 6.3 defines MAP hypotheses.",
       "Bishop 1.2 is a clear introduction to probability with the same four words.",
       "Murphy 2.2 reviews probability rules; 5.2 covers MAP estimation.",
       "The example numbers are labelled as examples on every slide."));
}

// =====================================================================
// LECTURE 20: Naive Bayes: Gaussian, Multinomial, text classification (ILO 2.12)
// =====================================================================
function lecture20() {
  const S = "Lecture 20 · Naive Bayes";
  const L = N.L20, g = L.gauss, vg = g.virginica, vc = g.versicolor, sp = L.spam, hm = L.ham, V = L.V, tot = L.total;
  // hand checks with exact fractions
  near(0.5 * (4 / 22) * (3 / 22) * (1 / 22), sp.score, 2e-6); near(0.5 * (1 / 21) * (1 / 21) * (3 / 21), hm.score, 2e-6);
  near(sp.score / (sp.score + hm.score), L.p_spam, 0.002);
  assert(tot["1"] === 10 && tot["0"] === 9 && V === 12);
  const bell = (x, m, s) => Math.exp(-((x - m) ** 2) / (2 * s * s)) / Math.sqrt(2 * Math.PI * s * s);
  const hB = bell(L.q[0], vg.mean[0], vg.sd[0]); near(hB, vg.pdf[0], 0.005);
  const og = L.py_gauss.out.split("\n");

  H.titleSlide(S, "Naive Bayes: many clues, one simple rule", 20,
    nt("Last lecture: Bayes' theorem with one clue.",
       "Today: many clues at once, with one bold shortcut, the 'naive' assumption.",
       "Two flavours: Gaussian Naive Bayes for measurements, Multinomial Naive Bayes for counts such as words.",
       "We build a tiny SMS spam filter by hand. This closes Unit 2."));

  H.hook(S, "\u201CCongrats! FREE recharge offer, call now\u201D", "Spam?", "a few words give it away",
    [["free"], ["offer"], ["call now", "hot"]], "Your phone's filter counts words like these.",
    nt("Everyone has received an SMS like this. How do you know it is spam before you read it fully?",
       "Words like free, offer and call now appear far more often in spam than in messages from friends.",
       "A spam filter learns how often each word appears in spam and in normal SMS, then multiplies.",
       "That filter is Naive Bayes."),
    "Many clues: Bayes needs one more idea.");

  H.trans(S, "From one clue to many clues", "Last time (Lecture 19)", "Bayes with one clue: rain.",
    "Today (Lecture 20)", "Many clues: every word, every measurement.",
    nt("Lecture 19: P(late | rain) from a notebook. One clue.",
       "An SMS has many words; a flower has several measurements.",
       "P(all these words | spam) is impossible to count: almost every SMS is unique.",
       "Naive Bayes splits it into one small chance per word."),
    "Why learn Naive Bayes?");

  H.cards(S, "Why learn Naive Bayes", [["Fast", "Training is just counting."], ["Small data OK", "Works with few examples."],
    ["Text classic", "Spam and topic filters."]],
    nt("Training is one pass over the data: count, or compute a mean and sd. No gradient descent.",
       "It needs far fewer examples than most models, because each word is learned separately.",
       "For decades it was the standard spam filter and is still a strong baseline for text.",
       "And it gives chances, like Lecture 19."),
    "Naive Bayes in one picture.", { num: true, hot: 0 });

  H.picture(S, "2-20-definition.png", "An SMS in; prior times one chance per word for each class; spam out with P(spam) = 0.777",
    nt(`Definition with one input and one output. Input: the new SMS "${L.new}".`,
       "Method: for spam and for not spam, multiply the prior by one chance per word; the bigger score wins (MAP).",
       `Output: spam, with P(spam) = ${L.p_spam}.`,
       "Naive (simple-minded): it treats every word as if the others did not exist."));

  H.outcomes(S, ["Apply Gaussian NB", "A bell curve per feature per class."], ["Apply Multinomial NB", "Word counts with +1 smoothing."], "2.12", "CO2");

  H.unitMap(S, MAP_TITLE, 11, MAP_NOTES(20), "Today: the last lecture of Unit 2.");

  H.mathRows(S, "The naive idea: one chance per clue", [
    ["assume", "clues do not affect each other, given the class", 17],
    ["score", "P(class) × P(x₁ | class) × P(x₂ | class) × …"],
    ["predict", "the class with the biggest score (MAP)", 20, true]],
    nt("x₁, x₂, … are the clues (features): words of an SMS, or measurements of a flower.",
       "Exact Bayes needs P(x₁, x₂, … | class), all clues together. Naive Bayes replaces it by a product of single chances.",
       "This is the naive (conditional independence) assumption. It is often false, and the method still works well.",
       "P(evidence) is the same for every class, so we skip it, as in Lecture 19's MAP."),
    "Flavour 1: measurements.", { lw: 1.3, step: 0.85 });

  H.picture(S, "2-20-gauss.png", "Bell curves of petal length and width for versicolor and virginica; virginica's score 0.2888 beats 0.0034",
    nt(`Same new flower as Lecture 15: (${L.q[0]}, ${L.q[1]}). Classes: versicolor and virginica, 50 real flowers each.`,
       "For each class and feature, fit a bell curve (normal distribution) with that class's mean and sd.",
       `Read the height at the new flower: virginica ${vg.pdf[0]} and ${vg.pdf[1]}; versicolor ${vc.pdf[0]} and ${vc.pdf[1]}.`,
       `Scores: 0.5 × heights = ${vg.score} against ${vc.score}. Virginica: P = ${L.p_virg}. Plain KNN with k = 3 got this flower wrong.`));

  H.mathRows(S, "Gaussian NB: one height by hand", [
    ["formula", "p(x) = e^(−(x − μ)² ÷ 2σ²) ÷ √(2πσ²)"],
    ["virginica", `μ = ${vg.mean[0]}, σ = ${vg.sd[0]}, x = ${L.q[0].toFixed(1)}`],
    ["exponent", `(5.0 − ${vg.mean[0]})² ÷ (2 × ${vg.sd[0]}²) = 0.5`],
    ["height", `p = e^(−0.5) ÷ ${Math.sqrt(2 * Math.PI * vg.sd[0] ** 2).toFixed(3)} = ${hB.toFixed(2)}`, 20, true]],
    nt("μ (mu) = the class mean; σ (sigma) = the class standard deviation; e ≈ 2.718.",
       `Virginica's petal length: μ = ${vg.mean[0]}, σ = ${vg.sd[0]}. The new flower is exactly one σ below the mean, so the exponent is 0.5.`,
       `So p = 0.607 ÷ ${Math.sqrt(2 * Math.PI * vg.sd[0] ** 2).toFixed(3)} = ${hB.toFixed(2)}. The picture shows ${vg.pdf[0]}, from μ and σ with more decimals.`,
       "A height (density) is not a chance and can be above 1, like virginica's width height 1.318."),
    "Flavour 2: counts, for text.", { lw: 1.4, step: 0.72 });

  H.picture(S, "2-20-sms.png", "Six example SMS and the word-count table: spam total 10, not spam total 9, V = 12",
    nt("Six example SMS, three spam and three not spam (made up for class, in the style of real ones).",
       "CountVectorizer splits each SMS into words and counts them: the bag of words (word counts, order ignored).",
       `Spam has ${tot["1"]} words in total, not spam ${tot["0"]}. There are V = ${V} different words (the vocabulary).`,
       `New SMS: "${L.new}". The pink rows are its three words.`));

  H.mathRows(S, "Chance of each word, with +1", [
    ["spam", `(3+1)/(10+12), (2+1)/22, (0+1)/22`],
    ["", `= ${sp.probs.map((p) => p.toFixed(3)).join(", ")}`],
    ["not spam", `(0+1)/(9+12), (0+1)/21, (2+1)/21`],
    ["", `= ${hm.probs.map((p) => p.toFixed(3)).join(", ")}`]],
    nt("P(word | class) = (count of the word in that class + 1) ÷ (total words in that class + V).",
       "The +1 is Laplace smoothing (add one to every count). Adding V below keeps the chances adding to 1.",
       "Order: free, offer, tomorrow. 'free' appears 3 times in spam: (3 + 1) ÷ (10 + 12) = 4/22.",
       "'tomorrow' never appears in spam, yet gets 1/22, not 0."),
    "+1 for every word; 12 = vocabulary size V.", { lw: 1.4, step: 0.72 });

  H.mathRows(S, "Score each class, pick the bigger", [
    ["spam", `0.5 × 4/22 × 3/22 × 1/22 = ${sp.score}`],
    ["not spam", `0.5 × 1/21 × 1/21 × 3/21 = ${hm.score}`],
    ["P(spam)", `${sp.score} ÷ (${sp.score} + ${hm.score}) = ${L.p_spam}`, 17, true]],
    nt("Prior: 3 of the 6 SMS are spam, so P(spam) = P(not spam) = 0.5.",
       "Multiply the prior by the three word chances. Use fractions to avoid rounding errors.",
       `Spam's score is bigger, so the answer is spam. Normalising gives P(spam) = ${L.p_spam}.`,
       "The word 'tomorrow' pulled towards not spam, but free and offer pulled harder."),
    "The same in scikit-learn.", { lw: 1.4, step: 0.85 });

  H.codeSlide(S, "The SMS filter in scikit-learn", L.py_text,
    nt("CountVectorizer builds the word-count table; MultinomialNB(alpha=1) adds 1 to every count.",
       `predict_proba gives [P(not spam), P(spam)]: the same ${L.p_spam} we computed by hand.`,
       "The 6 SMS are example messages, so this is a demonstration, not a real filter.",
       "A real filter trains the same code on thousands of labelled messages."));

  H.codeSlide(S, "Gaussian NB on 178 real wines", L.py_gauss,
    nt("Wine: 13 measurements per wine, 3 cultivars. GaussianNB fits one bell curve per feature per class.",
       `class_prior_ are the class shares in the training data: ${og[0].split(":")[1].trim()}.`,
       "theta_ holds the class means; here the mean alcohol of each cultivar.",
       `Test accuracy ${og[2].split(" ").pop()}, as good as scaled KNN in Lecture 16, with no scaling and no k to choose.`));

  H.mathRows(S, "When NB fails: one zero kills the product", [
    ["no +1", "spam: 3/10 × 2/10 × 0/10 = 0"],
    ["result", "one unseen word → P(spam) = 0"],
    ["fix", "add 1 to every count (Laplace)", 20, true]],
    nt("Without smoothing, 'tomorrow' has count 0 in spam, so P(tomorrow | spam) = 0.",
       `The whole product becomes ${L.nosmooth_spam.score}, whatever the other words say. Free and offer are ignored.`,
       "Never seen in our few examples does not mean impossible. The +1 keeps every chance above 0.",
       "Second limit: the naive assumption. 'free' and 'offer' often come together, and NB counts them as two separate clues."),
    "Which flavour when?", { lw: 1.3, step: 0.85 });

  H.cards(S, "Which Naive Bayes?", [["Gaussian", "Measurements: lengths, weights."], ["Multinomial", "Counts: words, pixel ink."],
    ["Real counts too", `Digits: accuracy ${L.digits_mnb}.`]],
    nt("GaussianNB: continuous measurements that look roughly bell-shaped, like petal sizes or wine chemistry.",
       "MultinomialNB: counts, like word counts in text, or ink levels 0 to 16 in each pixel of a digit image.",
       `On ${L.n_digits} real handwritten digits (8×8 pixels), MultinomialNB scores ${L.digits_mnb} on held-out digits; GaussianNB ${L.digits_gnb}.`,
       "Pick the flavour that matches the kind of feature."),
    "Which model when? Experiments.", { num: true, hot: 1 });

  const W2 = N.v2.L20, fw = W2.few, gr = W2.grow, G = {};
  W2.datasets.forEach((d, i) => { G[d] = {}; W2.models.forEach((m, j) => { G[d][m] = W2.grid[i][j]; }); });
  const g3 = (d, m) => G[d][m].toFixed(3), f0 = fw[0], fN = fw[fw.length - 1], g0 = gr[0], gN = gr[gr.length - 1];
  assert(f0.nb > f0.lr && fN.lr > fN.nb && G["iris + 200 random"]["Tree (depth 4)"] > G["iris + 200 random"]["KNN"]);
  H.picture(S, "2-20-few-data.png", `Digits: with 10 training examples Naive Bayes ${f0.nb.toFixed(3)} beats logistic ${f0.lr.toFixed(3)}; with ${fN.n} logistic ${fN.lr.toFixed(3)} beats NB ${fN.nb.toFixed(3)}`,
    nt("When should we go for Naive Bayes? A real experiment: handwritten digits, trained on 10, 20, 30 … 1,257 examples, tested on the same 540 digits.",
       `With 10 examples (one per digit) NB gets ${f0.nb.toFixed(3)}, logistic regression ${f0.lr.toFixed(3)}. NB has little to learn: one chance per pixel per class.`,
       `The lines cross near 30 to 50 examples. With all ${fN.n}, logistic gets ${fN.lr.toFixed(3)} and NB stays near ${fN.nb.toFixed(3)}: the naive guess limits it.`,
       "So: very little labelled data, or count data like words, start with Naive Bayes. With plenty of data, other models catch up and pass it."));

  H.picture(S, "2-20-model-grid.png", "Six models on six data sets: the best model changes from row to row",
    nt("Every model we met in Units 1 and 2, plus a small neural network (MLP), on six data sets. Each number is the mean accuracy over 5 train/test splits.",
       `Linear models fail on the curved two moons (logistic ${g3("two moons*", "Logistic")}); KNN wins there (${g3("two moons*", "KNN")}). The SVM wins on digits (${g3("digits", "SVM (RBF)")}).`,
       `KNN fails with 200 random columns (${g3("iris + 200 random", "KNN")}); the readable depth-4 tree wins (${g3("iris + 200 random", "Tree (depth 4)")}). The same tree is worst on digits (${g3("digits", "Tree (depth 4)")}).`,
       "Lesson: no model wins everywhere. Know when each one fails, then try two or three and compare on held-out data."));

  H.picture(S, "2-20-grow-data.png", `As training data grows from ${g0.n} to ${gN.n}, the neural network climbs from ${g0.mlp.toFixed(3)} to ${gN.mlp.toFixed(3)}, the most of the three`,
    nt("When is deep learning good? When there is a lot of raw data. Here: digits, with more and more training examples.",
       `MLP (a small neural network) climbs ${g0.mlp.toFixed(3)} → ${gN.mlp.toFixed(3)}; SVM ${g0.svm.toFixed(3)} → ${gN.svm.toFixed(3)}; Naive Bayes ${g0.nb.toFixed(3)} → ${gN.nb.toFixed(3)}.`,
       "Honest reading: on 1,257 tiny 8×8 images the SVM still leads, but the gap keeps closing as data grows.",
       "With millions of raw photos, deep networks win clearly (AlexNet, 2012, on ImageNet). Neural networks are Lectures 35 to 39."));

  H.picture(S, "2-20-which-model.png", "Which model when: six situations, six first choices, each backed by a number from today's experiments",
    nt("The summary map. Start from your data, not from your favourite model.",
       `Few examples or counts: Naive Bayes. Straight border and you need chances: logistic regression (breast cancer ${g3("breast cancer", "Logistic")}).`,
       `Curved border, clean small or medium data: SVM with RBF. Many useless columns, or you must explain the decision: a tree. Few scaled columns: KNN.`,
       "Huge raw data such as images or sound: deep learning. Then always check the first choice against one or two others."));


  H.bridge(S, "Unit 3, Lecture 21: K-Means", "Unit 2 always had labels. Next, data with no labels at all: K-Means finds groups by itself, with the distance from KNN.",
    nt("Unit 2 is complete: regression, logistic regression, trees, KNN, SVM, Bayes and Naive Bayes. All need labels.",
       "Unit 3 starts with unsupervised learning (learning with no labels).",
       "K-Means groups points with the same Euclidean distance we used in KNN.",
       "Homework: P(win | spam) with +1, using today's table. (Answer: 2/22.)"));

  H.threeThings(S, [["Naive Bayes", "Prior × chance per clue, +1."], ["Gaussian or multinomial", "Bell curves or counts."],
    ["No single winner", "Few data: NB. Junk columns: tree."]],
    nt("Ask three students to say one each in their own words.",
       `1: score = prior × one chance per word; spam ${sp.score} beat not spam ${hm.score}. Without +1, one unseen word makes the product 0.`,
       "2: Gaussian NB reads bell-curve heights; Multinomial NB uses word counts.",
       `3: 10 digits: NB ${N.v2.L20.few[0].nb.toFixed(3)} beat logistic; two moons: SVM ${N.v2.L20.grid[4][4].toFixed(3)} vs logistic ${N.v2.L20.grid[4][1].toFixed(3)}; 200 junk columns: tree ${N.v2.L20.grid[5][2].toFixed(3)}, KNN ${N.v2.L20.grid[5][3].toFixed(3)}.`));

  H.mcq(S, 1, "Naive Bayes is called 'naive' because it assumes…", ["all classes are equally common", "every feature is bell-shaped",
    "clues are independent, given the class", "there is no prior"], 2,
    nt("Answer: C. It treats the clues as independent once the class is known.",
       "A: the prior can be anything; it is counted from the data.",
       "B: only Gaussian NB uses bell curves.",
       "D: the prior is part of every score."));
  H.mcq(S, 2, "Spam has 10 words in total, V = 12, and 'win' appears once in spam. P(win | spam) with +1 is…",
    ["1/10", "1/12", "1/22", "2/22"], 3,
    nt("Answer: D. (1 + 1) ÷ (10 + 12) = 2/22.",
       "A: no smoothing at all.",
       "B: divides by V only.",
       "C: adds V below but forgets the +1 on top."));
  H.mcq(S, 3, "Your table has 200 columns, most of them useless, and you must explain each decision. First choice?",
    ["KNN", "A decision tree", "SVM with RBF kernel", "A neural network"], 1,
    nt(`Answer: B. A tree splits only on useful columns and its questions can be read: ${N.v2.L20.grid[5][2].toFixed(3)} on iris + 200 random columns.`,
       `A: KNN counts every column in the distance and fell to ${N.v2.L20.grid[5][3].toFixed(3)}.`,
       `C: the SVM also used all columns (${N.v2.L20.grid[5][4].toFixed(3)}) and is hard to explain.`,
       `D: the MLP scored ${N.v2.L20.grid[5][5].toFixed(3)} here, and is the hardest to explain.`));

  H.readMore(S, [["Main", BOOKS.murphy + ", Sec. 3.5"], ["Classic", BOOKS.mitchell + ", Sec. 6.9 and 6.10"],
    ["Also", BOOKS.esl + ", Sec. 6.6.3"], ["Hands-on", "scikit-learn user guide: 1.9 Naive Bayes"]],
    `${DATA.iris}. ${DATA.wine}. ${DATA.digits}. ${DATA.cancer}. Two moons: synthetic (scikit-learn make_moons). AlexNet: Krizhevsky, Sutskever & Hinton (2012). Six SMS: example messages.`,
    nt("Murphy 3.5 derives Naive Bayes classifiers, including Laplace smoothing for counts.",
       "Mitchell 6.9 introduces the naive Bayes classifier; 6.10 is a text example.",
       "ESL 6.6.3 discusses why naive Bayes works despite its assumption.",
       "The scikit-learn page compares GaussianNB and MultinomialNB."));
}

// ===================== runner =====================
const LECTURES = { 15: [lecture15, "lecture-15-knn", "Lecture 15: KNN"], 16: [lecture16, "lecture-16-knn-scaling", "Lecture 16: KNN in practice"],
  17: [lecture17, "lecture-17-svm-margin", "Lecture 17: SVM maximum margin"], 18: [lecture18, "lecture-18-svm-kernels", "Lecture 18: SVM soft margin and kernels"],
  19: [lecture19, "lecture-19-bayes", "Lecture 19: Bayesian learning"], 20: [lecture20, "lecture-20-naive-bayes", "Lecture 20: Naive Bayes"] };
(async () => {
  const want = process.argv.slice(2).map(Number);
  const all = {};
  for (const [n, [fn, name, title]] of Object.entries(LECTURES)) {
    if (want.length && !want.includes(Number(n))) continue;
    all[n] = await H.build(name, title, fn);
  }
  if (!want.length) {
    const letters = new Set(Object.values(all).flat());
    assert(["A", "B", "C", "D"].every((x) => letters.has(x)), "every answer letter A-D must be used across Lectures 15-20");
    console.log("letters used:", [...letters].sort().join(""));
  }
})();
