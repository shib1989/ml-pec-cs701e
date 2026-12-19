// make_slides.js
// Builds the Unit 4 decks of Machine Learning (PEC-CS701E): one deck per lecture, Lectures 30 to 39.
// Uses the shared helpers in shared/ml_base.js (same look as the Computer Vision decks).
// Every number comes from u4_numbers.json (make_numbers.py, nn_numbers.py) or is computed and asserted here.
// Run: NODE_PATH=/tmp/pg/node_modules node make_slides.js [30 31 ...]   (no argument = all ten decks)
// Then: python3 ../../../shared/post_reveal.py ../../02_slides/*.pptx ; soffice → PDF ; check_slides.py

const path = require("path");
const fs = require("fs");
const B = require("/mnt/project-files/course-materials/machine-learning-v2/shared/ml_base.js");
const { BOOKS, DATA, NAVY, RED, WHITE, LIGHT, LINE, INK, MONO } = B;
const UNIT = path.resolve(__dirname, "..", "..");
const N = JSON.parse(fs.readFileSync(path.join(__dirname, "u4_numbers.json"), "utf8"));
const V2 = JSON.parse(fs.readFileSync(path.join(__dirname, "u4_v2_numbers.json"), "utf8"));   // v2 additions (make_numbers_v2.py)
const H = B.init({
  unit: 4, unitTitle: "Learning theory, time series and deep learning", unitDir: UNIT,
  steps: [["30", "PAC"], ["31", "VC dimension"], ["32", "Bias-variance, L1/L2"], ["33", "Time series"], ["34", "Lags, ARIMA"],
    ["35", "Perceptron, MLP"], ["36", "Forward, backprop"], ["37", "Loss, optimisers"], ["38", "Representations"], ["39", "NN in Python"]],
});
const { assert, nt, titleSlide, hook, trans, definition, cards, outcomes, unitMap, mathRows, codeSlide, bridge, bigStat,
  table, readMore, threeThings, picture, figure, content, txt, small, next } = H;
const MAP = "Unit 4: theory, time series, deep learning";
const near = (a, b, tol = 1e-9) => assert(Math.abs(a - b) <= tol, `${a} != ${b}`);
const f4 = (v) => v.toFixed(4).replace("-", "−");
const pct = (v) => (v * 100).toFixed(1) + "%";
const th = (v) => Math.round(v).toLocaleString("en-IN");
const OWN = "Example numbers made for this lecture.";
const WM = "Video watermark: the lecturer's own photo.";

// MCQ with the answer on the slide as a "reveal" shape (post_reveal.py makes it appear on click)
function mcqR(S, n, q, opts, ans, notes, mono = false) {
  const s = H.mcq(S, n, q, opts, ans, notes, mono);
  s.addText(`Answer: ${"ABCD"[ans]}`, { objectName: "reveal label answer", x: 7.4, y: 4.62, w: 2.1, h: 0.45, fontSize: 18,
    bold: true, color: WHITE, fill: { color: NAVY }, align: "center", valign: "middle", margin: 0, isTextBox: true });
  return s;
}
// a picture with a fixed aspect (e.g. an animation contact sheet), under a slide title
function pngAspect(file) {
  const b = fs.readFileSync(path.join(H.VIS, file));
  return b.readUInt32BE(16) / b.readUInt32BE(20);
}
function sheet(S, title, file, alt, notes) {
  const a = pngAspect(file), w = 9, h = Math.min(3.95, w / a);
  return figure(S, title, file, alt, notes, null, { h, aspect: a, x: (10 - h * a) / 2 });
}
function video(S, title, mp4, cover, notes) {
  const s = content(S, title, notes);
  const f = path.join(H.VIS, mp4), c = path.join(H.VIS, cover);
  assert(fs.existsSync(c), `missing cover ${cover}`);
  if (fs.existsSync(f)) s.addMedia({ type: "video", path: f, cover: "data:image/png;base64," + fs.readFileSync(c).toString("base64"), x: 1.4, y: 1.1, w: 7.2, h: 4.05 });
  else { console.log("  NOTE: video not rendered yet, cover only:", mp4); s.addImage({ path: c, x: 1.4, y: 1.1, w: 7.2, h: 4.05, altText: title }); }
  return s;
}

// =====================================================================
// LECTURE 30: PAC learning; sample complexity (ILO 4.1)
// =====================================================================
function lecture30() {
  const S = "Lecture 30 · PAC learning", L = N.L30, M = L.mango;
  // the worked example, recomputed here
  near(Math.log(100), 4.60517, 1e-5); near(Math.log(20), 2.99573, 1e-5);
  assert(Math.ceil((Math.log(M.H) + Math.log(1 / M.delta)) / M.eps) === M.m && M.m === 77);
  const tab = L.table, C = L.conj;
  assert(Math.ceil((Math.log(C.H) + Math.log(20)) / 0.1) === C.m && C.H === 3 ** 10);
  const out = L.py.out;

  titleSlide(S, "PAC learning: how many examples are enough?", 30,
    nt("Welcome to Unit 4. Units 1 to 3 built models; Unit 4 first asks when we can TRUST them.",
       "Today: PAC learning, a promise about how many training examples a learner needs.",
       "One small story runs all hour: tasting mangoes at the market to learn a ripeness rule.",
       "The numbers on the mango slides are example numbers, made for teaching."));
  hook(S, "Tasting mangoes before you buy a basket", "77", "mangoes tasted: enough to trust your rule (example)",
    [["taste some"], ["learn a rule"], ["trust it?", "hot"]], "How many must you taste before you trust your rule?",
    nt("Ask: who buys mangoes at Chinsurah or Bandel market? How do you decide which ones are ripe?",
       "You press a few. From those few you make a rule: soft enough means ripe.",
       "But you tasted only a few. Could your rule be wrong for the rest of the basket?",
       "Today we get a real number for 'enough': 77 mangoes, for one setting we will define."),
    "Today: a number for 'enough'.");
  trans(S, "From boosting to a guarantee", "Last time (Lecture 29)", "Boosting: strong model from weak ones.",
    "Today (Lecture 30)", "How many examples are enough?",
    nt("Unit 3 ended with ensembles: bagging, random forests and boosting (Lectures 27 to 29).",
       "All of them learned from a training set. None of them said how big that set must be.",
       "Learning theory answers that question for any learner, before we collect the data.",
       "We start with the simplest version: PAC learning with a finite set of rules."),
    "Why a guarantee?");
  cards(S, "Why learning theory", [["Data costs", "Labels need people and time."], ["A promise", "Odds we can state."],
    ["Plan ahead", "Know m before collecting."]],
    nt("Labels are expensive: a doctor reads each scan, a person tags each photo.",
       "Testing tells us how a model did. Theory tells us, before training, how much data is enough.",
       "So we can plan: how many examples to buy, label or collect.",
       "Formal name: computational learning theory. PAC is its first big idea (Valiant, 1984)."),
    "PAC in one sentence.", { num: true, hot: 1 });
  definition(S, "PAC: probably approximately correct",
    "Enough examples make the rule probably approximately correct.",
    "Input", "ε 0.1, δ 0.05, |H| 100", "PAC bound", "Output", "m ≥ 77 examples",
    nt("Definition with one input and one output. Input: how exact (ε), how sure (δ), how many rules (|H|).",
       "Output: the number of training examples m that is enough. Probably = with chance 1 − δ; approximately = error ≤ ε.",
       "Probably: with chance at least 1 − δ = 95%. Approximately: error at most ε = 10%.",
       "We prove nothing today; we use the formula and check it with a simulation."));
  outcomes(S, ["Explain PAC learning", "Probably, approximately correct."], ["Compute sample size m", "From ε, δ and |H|."], "4.1", "CO4");
  unitMap(S, MAP, 0, nt("Unit 4 has ten lectures, all under CO4.",
    "Lectures 30 to 32: learning theory. How much data, how rich the rules, how to balance them.",
    "Lectures 33 and 34: time series. Lectures 35 to 39: neural networks and deep learning.",
    "Today is the first bubble: PAC learning."), "Today: PAC.");
  picture(S, "4-30-mango-rule.png", "Number line of softness: true cut-off 60, learned cut-off 66, error is the gap",
    nt("Intuition first, no maths. The true rule: a mango is ripe if its softness is 60 or more.",
       "We tasted 12 mangoes. The learner picks the softest ripe one it saw as its cut-off: 66.",
       "Its rule is wrong only for mangoes between 60 and 66: we never tasted one there.",
       "So the error is the size of that gap: 6 of 100, or 0.06. More tasting shrinks the gap."));
  cards(S, "Three symbols, three plain meanings", [["ε (epsilon)", "Error we accept: 0.1."], ["δ (delta)", "Chance of bad luck: 0.05."],
    ["H (hypothesis space)", "All rules we may pick."]],
    nt("ε (epsilon) is the error we are willing to accept: 0.1 means wrong on at most 10% of new mangoes.",
       "δ (delta) is the chance that our tasting was unlucky: 0.05 means a 5% risk.",
       "H is the hypothesis space (Lecture 6): every rule the learner may choose. |H| is how many rules.",
       "Here H = 'ripe if softness ≥ t' for t = 1 to 100, so |H| = 100."),
    null, { headH: 0.8 });
  mathRows(S, "The PAC formula for a finite H", [
    ["the bound", "m ≥ (1/ε) (ln|H| + ln(1/δ))", 22, true],
    ["m", "number of training examples"],
    ["ln", "natural log (log to base e)"],
    ["assumes", "some rule in H fits the data exactly"]],
    nt("Read it left to right: m must be at least one over epsilon, times log of |H| plus log of one over delta.",
       "ln is the natural log. ln 100 is about 4.6, ln 1,000,000 only about 13.8: logs grow slowly.",
       "The formula holds for a learner that picks any rule that fits all training examples (a consistent learner).",
       "Source: Mitchell (1997), Chapter 7, the bound for a finite hypothesis space."),
    "Worked: the mango rule.");
  mathRows(S, "Worked: 100 ripeness rules", [
    ["|H| = 100", `ln 100 = ${M.lnH}`],
    ["δ = 0.05", `ln(1/0.05) = ln 20 = ${M.ln1d}`],
    ["ε = 0.1", "1/ε = 10"],
    ["m ≥", `10 × (${M.lnH} + ${M.ln1d}) = ${M.raw} → ${M.m}`, 22, true]],
    nt(`Step 1: ln 100 = ${M.lnH}. Step 2: ln 20 = ${M.ln1d}. Step 3: 1/0.1 = 10.`,
       `Multiply: 10 × ${(M.lnH + M.ln1d).toFixed(3)} = ${M.raw}. m must be a whole number, so round UP: ${M.m}.`,
       "Meaning: taste 77 mangoes, and with 95% chance your rule is wrong on at most 10% of the basket.",
       "Students check on a calculator: ln key, not log10."),
    "What if we change ε, δ or |H|?");
  table(S, "What changes m", [["|H| (rules)", "ε (error)", "δ (risk)", "m (examples)"],
    ...tab.map((r) => [th(r[0]), String(r[1]), String(r[2]), String(r[3])])],
    nt(`Row 1 is our mango case: ${tab[0][3]}.`,
       `Halve ε to 0.05: m doubles to ${tab[1][3]}. Being more exact costs the most.`,
       `Lower δ to 0.01: m only grows to ${tab[2][3]}. Being more sure is cheap.`,
       `A million rules: only ${tab[3][3]}, because ln grows slowly. Row 5 is the next slide's example.`),
    "Halve ε → double m. A million rules → only 169.", { colW: [2.4, 2.2, 2.2, 2.2] });
  cards(S, "Reading the bound in plain words", [["ln|H|", "More rules: easier to be fooled."], ["ln(1/δ)", "More sure: a few more."],
    ["1/ε", "More exact: many more."]],
    nt("ln|H|: with more rules to choose from, one bad rule is more likely to fit the data by luck.",
       "ln(1/δ): asking for more certainty adds only a little, because of the log.",
       "1/ε: this one multiplies everything. Asking for half the error needs double the data.",
       "Ask: which knob would you relax first if data were expensive?"),
    null, { headH: 0.6 });
  picture(S, "4-30-pac-sim.png", "Share of 4,000 runs with error above 0.1 falls fast as m grows; below 0.05 from m = 26",
    nt("We let the computer taste mangoes 4,000 times for each m, and count runs whose error is above 0.1.",
       `For this one easy rule family the share drops below δ = 0.05 already at m = ${L.sim.m_true}.`,
       `The PAC formula asked for ${M.m}: it is safe, a little generous.`,
       "Why generous? The formula must hold for ANY family of 100 rules, not only this easy one."));
  mathRows(S, "Bigger example: yes/no rules on 10 features", [
    ["each feature", "yes, no, or ignore: 3 ways"],
    ["|H|", `3¹⁰ = ${th(C.H)} rules`],
    ["ln|H|", `${C.lnH}`],
    ["m ≥", `10 × (${C.lnH} + ${M.ln1d}) → ${C.m}`, 22, true]],
    nt("A loan-style rule on 10 yes/no features, e.g. 'salary yes AND old loan no', ignoring the rest.",
       `Each feature has 3 choices, so there are 3¹⁰ = ${th(C.H)} rules: a big H.`,
       `Still, ln|H| is only ${C.lnH}, so m = ${C.m} examples is enough for ε = 0.1, δ = 0.05.`,
       "Formal name: conjunctions of literals (Mitchell, Chapter 7). The features here are example ones."),
    "Now in Python.");
  codeSlide(S, "The PAC bound and a check, in Python", L.py,
    nt("pac_m is the formula from the slide; np.log is the natural log, np.ceil rounds up.",
       "The loop tastes 77 random mangoes 10,000 times and learns the cut-off each time.",
       `Output: ${out.trim().split("\n").pop()} — far below δ = 0.05, so the promise holds here.`,
       "Try in class: change 77 to 20 and run again."));
  cards(S, "When the PAC formula breaks", [["Infinite H", "Lines: |H| = ∞."], ["No perfect rule", "Noisy labels break it."],
    ["Different future", "Test must match training."]],
    nt("Failure 1: the rule family is infinite. Every slope of a line is a rule, so ln|H| is infinite and m is infinite.",
       "Failure 2: the formula assumes a rule fits all training data. With noisy labels no rule may fit.",
       "Failure 3: PAC assumes new examples come from the same source as training (same market, same season).",
       "Failure 1 is fixed next lecture with the VC dimension."),
    "Fix: Lecture 31.", { num: true, hot: 0 });
  bridge(S, "Lecture 31: VC dimension", "Lines in 2-D are infinitely many. Count instead the patterns they can make.",
    nt("PAC with ln|H| fails for lines, because there are infinitely many lines.",
       "Next time we measure a rule family differently: how many points can it label in every possible way?",
       "That number, the VC dimension, replaces ln|H| in the formula.",
       "Homework: draw 3 points on paper. Can one straight line split them in every +/− way?"));
  threeThings(S, [["A promise", "Error ≤ ε, chance 1 − δ."], ["m grows with ln|H|", "Logs grow slowly."],
    ["1/ε costs most", "Halve ε, double m."]],
    nt("Ask three students to say one each in their own words.",
       "1: PAC promises error at most ε with chance at least 1 − δ.",
       "2: m depends on ln|H|, which grows slowly: a million rules needed only 169 examples.",
       "3: m is multiplied by 1/ε: halving the accepted error doubles the data."));
  mcqR(S, 1, "ε = 0.1 and δ = 0.05 mean…", ["error ≤ 10%, chance ≥ 95%", "error ≤ 5%, always", "95% of rules are right", "10 examples are enough"], 0,
    nt("Answer: A. ε bounds the error (10%); 1 − δ is the chance the promise holds (95%).",
       "B mixes up ε and δ, and PAC never says 'always'.",
       "C: PAC is about the error of the one learned rule, not about how many rules are right.",
       "D confuses 1/ε = 10 with m."));
  mcqR(S, 2, "|H| = 100 and δ = 0.05. Halve ε from 0.1 to 0.05. m becomes…", ["39", "77", String(tab[1][3]), "1,000"], 2,
    nt(`Answer: C. m = 20 × (4.605 + 2.996) = ${(20 * (M.lnH + M.ln1d)).toFixed(2)} → ${tab[1][3]}.`,
       "A halves m instead of doubling it.",
       "B forgets that 1/ε changed from 10 to 20.",
       "D guesses: m grows like 1/ε, not like 1/ε²."));
  mcqR(S, 3, "Why does the finite-H formula fail for straight lines in 2-D?", ["Lines have no error", "There are infinitely many lines", "ε must be 0", "Lines need no data"], 1,
    nt("Answer: B. |H| is infinite, so ln|H| is infinite and the bound says nothing.",
       "A: lines can certainly be wrong.",
       "C: ε is our choice; it is not forced to 0.",
       "D: lines need data like any model. Lecture 31 gives the fix."));
  readMore(S, [["Main", BOOKS.mitchell + ", Ch. 7: computational learning theory"],
    ["Also", BOOKS.murphy + ", Sec. 6.5: learning theory"], ["Course", BOOKS.chopra]],
    `Mango and loan-rule numbers: ${OWN.toLowerCase()} Simulation: generated by the course script.`,
    nt("Mitchell Chapter 7 has the PAC bound for a finite hypothesis space and the conjunction example.",
       "Murphy gives a short modern summary of learning theory.",
       "Chopra is the course text from the session plan.",
       "The simulation script is in the course materials (04_visuals/code)."));
}

// =====================================================================
// LECTURE 31: VC dimension (ILO 4.2)
// =====================================================================
function lecture31() {
  const S = "Lecture 31 · VC dimension", L = N.L31, V = L.vcb;
  near((4 * Math.log2(40)), 21.2877, 1e-4); near(8 * 3 * Math.log2(130), 168.54, 0.01);
  assert(Math.ceil((4 * Math.log2(2 / V.delta) + 8 * V.d * Math.log2(13 / V.eps)) / V.eps) === V.m && V.m === 1899);
  const lines = L.py.out.trim().split("\n");
  assert(lines[0].includes("4 of 4") && lines[1].includes("7 of 8"));

  titleSlide(S, "VC dimension: how rich is a family of rules?", 31,
    nt("Last time PAC counted rules with ln|H|. That breaks when there are infinitely many rules.",
       "Today we measure a rule family by the patterns it can make: the VC dimension.",
       "Named after Vapnik and Chervonenkis, who introduced it around 1971.",
       "We will find it for three families: cut-offs, ranges, and straight lines."));
  hook(S, "One rope splits a puja crowd into two sides", "1 rope", "a straight line: which splits can it make?",
    [["left side"], ["right side"], ["any group?", "hot"]], "Can one rope separate ANY group you name?",
    nt("Picture a Durga Puja pandal queue. Volunteers stretch one straight rope to split the crowd.",
       "With 2 or 3 people you can always place the rope to put any of them on either side.",
       "With 4 people standing in a square, some groupings are impossible with one straight rope.",
       "Today that idea gets a name and a number."),
    "Count the splits.");
  trans(S, "From counting rules to counting patterns", "Last time (Lecture 30)", "PAC: m grows with ln|H|.",
    "Today (Lecture 31)", "Lines are infinite: count patterns instead.",
    nt("Recall: m ≥ (1/ε)(ln|H| + ln(1/δ)). Fine for 100 ripeness rules.",
       "A straight line has a real-valued slope and intercept: infinitely many lines, so ln|H| is infinite.",
       "But on any fixed set of points, lines can only make a limited number of +/− patterns.",
       "Counting those patterns gives a finite number again."),
    "Why does this matter?");
  cards(S, "Why VC dimension", [["Infinite H", "PAC formula fails."], ["Measures power", "More patterns, more power."],
    ["Explains overfitting", "Rich rules need data."]],
    nt("It rescues the sample-size question for infinite families such as lines, planes and SVMs.",
       "It measures the power (capacity) of a model family with one number.",
       "It explains overfitting (Lecture 5): a very rich family can fit any labels, even random ones.",
       "We use it again next lecture for bias and variance."),
    "The definition.", { num: true, hot: 0 });
  definition(S, "VC dimension, defined",
    "VC dimension: the most points a rule family can label in every possible way.",
    "Input", "Lines in 2-D", "Try all labellings", "Output", "VC = 3",
    nt("Definition with one input and one output. Input: a family of rules, here straight lines in a plane.",
       "Output: one number, the VC dimension: here 3.",
       "'Every possible way' means every pattern of + and − on those points. This is called shattering.",
       "It is enough that SOME set of that many points can be shattered; not every set."));
  outcomes(S, ["Explain shattering", "Make every +/− pattern."], ["Find a VC dimension", "Cut-offs, ranges, lines."], "4.2", "CO4");
  unitMap(S, MAP, 1, nt("We are on the second bubble: VC dimension.",
    "Lecture 30 gave sample size for finite H. Today: infinite H.",
    "Lecture 32 turns this into a practical tool: bias, variance and regularisation.",
    "Then time series and neural networks."), "Today: VC dimension.");
  cards(S, "Three words first", [["Labelling", "Mark each point + or −."], ["n points", "2ⁿ labellings."],
    ["Shatter", "Family makes all 2ⁿ."]],
    nt("A labelling gives every point a + or a −. With n points there are 2 × 2 × … = 2ⁿ labellings.",
       "1 point: 2 labellings. 2 points: 4. 3 points: 8. 4 points: 16.",
       "A rule family shatters a set of points if, for every labelling, some rule in the family makes exactly it.",
       "VC dimension = size of the largest set that can be shattered."),
    "Start on a number line.", { headH: 0.6 });
  picture(S, "4-31-lines-intervals.png", "Thresholds shatter 1 point but not 2; intervals shatter 2 points but not 3",
    nt("A threshold rule says + to the right of a cut-off t. It can label 1 point either way.",
       "With 2 points, (+ on the left, − on the right) is impossible: the threshold only says + to the RIGHT. VC = 1.",
       "An interval rule says + inside [a, b]. Any 2 points: all 4 labellings work.",
       "With 3 points, (+, −, +) is impossible: one interval covering both + points also covers the −. VC = 2."));
  mathRows(S, "Counting the labellings", [
    ["cut-off, 1 point", `${L.thr.one} of 2 labellings: shattered`],
    ["cut-off, 2 points", `${L.thr.two} of 4: (+, −) missing`],
    ["range, 2 points", `${lines[0].split(": ")[1].split(" labellings")[0]} labellings: shattered`],
    ["range, 3 points", `${lines[1].split(": ")[1].split(" labellings")[0]}: (+, −, +) missing`]],
    nt("These counts come from the Python on a later slide, which tries every cut-off and every range.",
       "Cut-off rules: 2 of 2 for one point, but only 3 of 4 for two points. So VC(cut-offs) = 1.",
       "Ranges: 4 of 4 for two points, but 7 of 8 for three points. So VC(ranges) = 2.",
       "Note: one failed set is not enough for 'no'; here every set of that size fails."),
    "Now lines in 2-D.", { lw: 2.5, foot: "VC: cut-offs 1, ranges 2." });
  picture(S, "4-31-shatter-three.png", "All 8 labellings of 3 points, each made by one straight line",
    nt("Three points not on one line. All 8 labellings, and a line for each.",
       "Patterns 1 and 8 (all − or all +) need no line: put the line far away.",
       "Each other pattern: the line cuts off one or two points. All 8 work, so lines shatter these 3 points.",
       "So the VC dimension of lines in 2-D is at least 3."));
  picture(S, "4-31-four-xor.png", "Four points in a square: the XOR pattern cannot be made by any line",
    nt(`Four points at the corners of a square. A line makes only ${L.four.made} of the 16 labellings.`,
       "The two missing ones are the diagonals: + on one diagonal, − on the other. This is the XOR pattern.",
       "Every 4-point arrangement fails somehow (a known result), so VC(lines in 2-D) = 3.",
       "Remember XOR: it comes back in Lecture 35 as the reason we need hidden layers."));
  cards(S, "Rule of thumb: VC ≈ number of knobs", [["Cut-off", "1 knob t: VC 1"], ["Range", "2 knobs a, b: VC 2"],
    ["Line in 2-D", "3 knobs w₁, w₂, b: VC 3"]],
    nt("A knob is a number the learner can set. Cut-off: t. Range: a and b. Line: w₁, w₂ and b.",
       "For these families the VC dimension equals the number of knobs.",
       "In d dimensions a straight boundary (hyperplane) has d + 1 knobs and VC dimension d + 1.",
       "Careful: this is a rule of thumb, not a law. The failure slide shows an exception."));
  mathRows(S, "VC bound: sample size for infinite H", [
    ["bound", "m ≥ (1/ε)(4 log₂(2/δ) + 8·VC·log₂(13/ε))", 17, true],
    ["lines in 2-D", "VC = 3,  ε = 0.1,  δ = 0.05"],
    ["two parts", `4 log₂ 40 = ${V.a};  8×3×log₂ 130 = ${V.bterm}`, 18],
    ["m ≥", `10 × ${(V.a + V.bterm).toFixed(2)} → ${th(V.m)}`, 22, true]],
    nt("This is the VC version of the PAC bound (Blumer et al., 1989; Mitchell 1997, Chapter 7).",
       "log₂ is log to base 2. log₂ 40 = 5.32, so 4 × 5.32 = 21.29. log₂ 130 = 7.02, so 24 × 7.02 = 168.54.",
       `Add and multiply by 1/ε = 10: ${(10 * (V.a + V.bterm)).toFixed(1)}, round up: ${th(V.m)}.`,
       "Note the VC dimension sits where ln|H| sat before."),
    "Richer rules need more data.", { lw: 1.8 });
  bigStat(S, "Richer rules need more data", `${th(V.m)} → ${th(V.m10)}`, "lines in 2-D (VC 3) → hyperplanes in 10-D (VC 11)",
    "Same ε and δ. More knobs, more examples.",
    nt(`Same ε = 0.1 and δ = 0.05. VC 3 needs ${th(V.m)}; VC 11 (a hyperplane in 10 dimensions) needs ${th(V.m10)}.`,
       "The bound grows roughly in step with the VC dimension.",
       "This is the theory behind 'more features and bigger models need more data'.",
       "The numbers are upper bounds: real problems often need fewer."));
  codeSlide(S, "Counting labellings in Python", L.py,
    nt("interval_labels tries every left end a and right end b between and around the points.",
       "For each (a, b) it records which points fall inside: that is one labelling.",
       "Output: 2 points give 4 of 4 labellings; 3 points give 7 of 8, and (1, 0, 1) is missing.",
       "Try in class: write the same for cut-offs (a rule x ≥ t)."));
  cards(S, "When VC misleads", [["Loose bound", "Often far too safe."], ["Knobs ≠ VC", "sin(ωx): 1 knob, VC ∞."],
    ["Big networks", "Huge VC, work well."]],
    nt("Failure 1: the bound is very safe. 1,899 examples for a line is far more than practice needs.",
       "Failure 2: the knob rule breaks. The rule 'sign of sin(ωx)' has one knob ω but infinite VC dimension.",
       "Failure 3: modern neural networks have enormous VC dimension yet work well with less data than the bound says.",
       "So VC is a way of thinking about capacity, not an exact data calculator."),
    "Next: bias, variance.", { num: true, hot: 0 });
  bridge(S, "Lecture 32: Bias–variance and L1/L2", "Rich rules can memorise. How do we measure that cost, and pull rich models back?",
    nt("VC says rich families can fit almost anything. That is the risk of overfitting.",
       "Next time we split the test error into bias and variance, and see the trade-off on a real simulation.",
       "Then we tame rich models with penalties: Lasso (L1), Ridge (L2) and Elastic Net.",
       "Homework: how many labellings do 5 points have?"));
  threeThings(S, [["Shatter", "Make every +/− pattern."], ["VC dimension", "Largest set shattered."], ["Lines in 2-D: 3", "4 points: XOR fails."]],
    nt("Ask three students to say one each.",
       "1: a family shatters points if it can make all 2ⁿ labellings.",
       "2: VC dimension is the size of the largest set it can shatter.",
       "3: lines in the plane shatter 3 points but no 4; XOR is the classic failure."));
  mcqR(S, 1, "How many labellings do 3 points have?", ["3", "6", "8", "9"], 2,
    nt("Answer: C. Each point is + or −: 2 × 2 × 2 = 2³ = 8.",
       "A counts points, not labellings.",
       "B multiplies 3 × 2.",
       "D squares 3 instead of raising 2 to the power 3."));
  mcqR(S, 2, "The VC dimension of ranges [a, b] on a number line is…", ["1", "2", "3", "infinite"], 1,
    nt("Answer: B. Any 2 points can be labelled every way; 3 points fail at (+, −, +).",
       "A is the VC dimension of cut-offs x ≥ t.",
       "C is lines in 2-D.",
       "D: ranges are not that rich."));
  mcqR(S, 3, "A family shatters some 3 points but no set of 4. Its VC dimension is…", ["3", "4", "2", "8"], 0,
    nt("Answer: A. VC = the largest set size that can be shattered = 3.",
       "B: no 4-point set is shattered.",
       "C: it does shatter a 3-point set, so VC is at least 3.",
       "D confuses VC with the number of labellings of 3 points."));
  readMore(S, [["Main", BOOKS.mitchell + ", Ch. 7.4: VC dimension"], ["Deeper", BOOKS.esl + ", Sec. 7.9"],
    ["Course", BOOKS.chopra]],
    `Point sets: ${OWN.toLowerCase()} Bound: Blumer et al. (1989), as given in Mitchell (1997).`,
    nt("Mitchell 7.4 defines shattering and VC dimension, with the interval and line examples.",
       "ESL Section 7.9 links the VC dimension to test error.",
       "Chopra is the course text from the session plan.",
       "All point sets on the slides are example numbers."));
}

// =====================================================================
// LECTURE 32: Bias-variance (formal); L1, L2, Elastic Net (ILO 4.3)
// =====================================================================
function lecture32() {
  const S = "Lecture 32 · Bias-variance, L1/L2", L = N.L32, bv = L.bv, pen = L.pen, rb = L.ridge_bv, F32 = V2.l32_fail;
  assert(bv.n === 10 && bv.runs === 300 && rb.best === 0.01 && F32.wins === 10);
  assert(pen.l2 === 3 * 3 + 4 * 4 && pen.l1 === 7 && Math.abs(pen.mse + pen.lam * pen.l2 - pen.ridge) < 1e-9 && Math.abs(pen.mse + pen.lam * pen.l1 - pen.lasso) < 1e-9);
  assert(bv.best === 3);
  const o = L.py.out.trim().split("\n");
  const lam = o[o.length - 1].split(": ")[1];

  titleSlide(S, "Bias–variance, and pulling models back with L1 and L2", 32,
    nt("Last time: rich rule families can fit almost anything. Today we measure the cost of that.",
       "Part 1: test error = bias² + variance + noise, shown with a real simulation.",
       "Part 2: penalties that pull rich models back: Ridge (L2), Lasso (L1) and Elastic Net.",
       "Data: a sine curve with noise (simulated) and the diabetes data in scikit-learn. Today's animation builds bias and variance step by step."));
  hook(S, "Two bowlers miss the stumps in two ways", "2 misses", "same wrong spot, or all over",
    [["same wrong spot"], ["all over", "hot"], ["want: the stumps"]], "Models miss in the same two ways.",
    nt("Picture two bowlers at a gully cricket match. Both miss the stumps.",
       "Bowler 1 always lands the ball in the same place, a little wide: steady but off. That is bias.",
       "Bowler 2 lands all over: sometimes on the stumps, sometimes far off. That is variance.",
       "A good model is like a good bowler: on target AND steady."),
    "Today: measure both.");
  trans(S, "From capacity to its cost", "Last time (Lecture 31)", "VC: rich families need more data.",
    "Today (Lecture 32)", "Cost of richness: bias, variance.",
    nt("VC dimension measured how rich a rule family is.",
       "Too rich, with too little data, and the model memorises noise (overfitting, Lecture 5).",
       "Too poor, and it cannot follow the real shape (underfitting).",
       "Bias–variance turns this into numbers we can plot."),
    "Why does this matter?");
  cards(S, "Why bias and variance", [["Diagnose", "Too simple or too wiggly?"], ["Choose complexity", "Find the sweet spot."],
    ["Fix overfitting", "Penalise big weights."]],
    nt("When a model does badly, you must know why before you fix it.",
       "High bias: use a richer model or better features. High variance: more data, a simpler model, or a penalty.",
       "The penalty idea (regularisation) is used everywhere: regression, logistic regression, neural networks.",
       "Regularisation means adding a cost for big weights."),
    "The definition.", { num: true, hot: 0 });
  definition(S, "Bias–variance decomposition, defined",
    "Expected test error = bias² + variance + noise.",
    "Input", `Degree-3 fit, ${bv.n} noisy points`, "Repeat on 300 fresh sets", "Output",
    `bias² ${bv.bias2[2]}, variance ${bv.var[2]}, noise ${bv.noise.toFixed(2)}`,
    nt("Definition with one input and one output. Input: a model (here a degree-3 polynomial) and a way to get data.",
       `Method: draw 300 fresh training sets (the same ${bv.n} x positions, new noise each time), fit each, compare the fits with the truth.`,
       `Output: three numbers. bias² ${bv.bias2[2]}, variance ${bv.var[2]}, noise ${bv.noise.toFixed(2)} (0.3²).`,
       "The truth is y = sin(2πx). Simulated data, so we know the truth exactly."));
  outcomes(S, ["Explain bias and variance", "Error = bias² + variance + noise."], ["Use L1, L2, Elastic Net", "Choose λ by validation."], "4.3", "CO4");
  unitMap(S, MAP, 2, nt("Third bubble: bias–variance and regularisation.",
    "This closes the theory part of Unit 4 (Lectures 30 to 32).",
    "Next lecture starts time series.",
    "Regularisation returns in Lecture 37 for neural networks (dropout)."), "Today: bias, variance, L1/L2.");
  picture(S, "4-32-fits.png", "20 fits each for degree 1, 3 and 9 polynomials on fresh noisy samples of a sine curve",
    nt(`Intuition first. Each thin line is one fit on a fresh set of ${bv.n} noisy points. Thick navy line: the truth. Red dashes: the average fit.`,
       "Degree 1 (a straight line): every fit is similar, all miss the wave. High bias, low variance.",
       "Degree 9: fits follow each set's noise and swing wildly. Low bias, high variance.",
       "Degree 3: close to the truth and steady. That is the sweet spot."));
  mathRows(S, "The decomposition as a formula", [
    ["error", "E[(y − ŷ)²] = bias² + variance + σ²", 20, true],
    ["bias²", "(average ŷ − true f)²"],
    ["variance", "average of (ŷ − average ŷ)²"],
    ["σ²", "noise: here 0.3² = 0.09"]],
    nt("E[ ] means 'average over many training sets and test points'. ŷ (y-hat) is the model's prediction.",
       "Bias: how far the AVERAGE fit is from the truth. Variance: how much one fit moves around that average. σ² (sigma squared): the noise in y; no model removes it.",
       "f is the true curve, sin(2πx). The formula holds for squared error (MSE); each part is averaged over x.",
       "Source: ESL Chapter 7.3; Bishop Section 3.2."),
    "Plot it against complexity.");
  picture(S, "4-32-bv-curve.png", "Bias squared falls and variance rises with polynomial degree; total lowest at degree 3; training error keeps falling",
    nt(`Bias² falls fast from degree 1 (${bv.bias2[0]}) to degree 3 (${bv.bias2[2]}).`,
       `Variance grows with degree: ${bv.var[2]} at degree 3, ${bv.var[8]} at degree 9.`,
       `The total is lowest at degree ${bv.best} (${bv.total[2]}). Lower one part, raise the other: the trade-off.`,
       `Dashed line: training error keeps falling to ${bv.train_mse[8]} at degree 9. It cannot show the U. Same story as Lecture 5.`));
  video(S, "Watch: bias and variance build up (94 s)", "4-32-bias-variance-animation.mp4", "4-32-bias-variance-animation-cover.png",
    nt("A 94-second animation, no sound: you narrate. Same sine curve, same 300 training sets as the last two pictures.",
       "Steps 1 to 4: the truth, one noisy set, a line and a degree-9 curve, then 20 sets drawn one by one.",
       `Steps 5 to 7: bias of the line (${bv.bias2[0]}), variance of the curve (${bv.var[8]}), then the sum with noise 0.09.`,
       "Steps 8 to 10: the U-curve, the sweet spot at degree 3, and Ridge pulling degree 9 back (best λ = 0.01).",
       "File: 4-32-bias-variance-animation.mp4 (04_visuals). Pause on step 7 and ask: which model would you pick?"));
  sheet(S, "Bias and variance in six frames", "4-32-bias-variance-animation-contact-sheet.png", "Six key frames of the bias-variance animation",
    nt("Six key frames of the video, for the PDF and for revision.",
       "1 one noisy set, 2 twenty fits of each model, 3 bias of the line, 4 variance of the degree-9 curve.",
       "5 the U-curve over degrees 1 to 9, 6 Ridge on degree 9: bigger λ, more bias, less variance.",
       "Ask: in frame 3, is the red area bias or variance? (Bias: the average misses.)"));
  cards(S, "Regularisation: pay for big weights", [["Loss", "Fit the data: MSE."], ["+ penalty", "λ × size of weights."],
    ["λ (lambda)", "How hard we pull."]],
    nt("Instead of choosing a smaller model, keep the rich model but charge it for big weights.",
       "New loss = MSE + λ × (size of the weights). λ (lambda) is a number we choose; 0 means no penalty.",
       "Big weights make wiggly fits. The penalty pulls weights toward 0, so fits get smoother: less variance.",
       "Lecture 12 used this in logistic regression; today we see it properly."),
    "Two ways to measure 'size'.", { headH: 0.6 });
  mathRows(S, "Worked: w = (3, −4), MSE = 2.0, λ = 0.1", [
    ["L2 size", `3² + (−4)² = ${pen.l2}`],
    ["Ridge loss", `2.0 + 0.1 × ${pen.l2} = ${pen.ridge}`, 20, true],
    ["L1 size", `|3| + |−4| = ${pen.l1}`],
    ["Lasso loss", `2.0 + 0.1 × ${pen.l1} = ${pen.lasso}`, 20, true]],
    nt("Two weights, 3 and −4, and a data error MSE = 2.0. Example numbers.",
       `L2 size: square and add: 9 + 16 = ${pen.l2}. Ridge loss = ${pen.ridge}.`,
       `L1 size: absolute values and add: 3 + 4 = ${pen.l1}. Lasso loss = ${pen.lasso}.`,
       "Elastic Net uses a mix of both sizes, e.g. half L1 plus half L2."),
    "Three penalties, three behaviours.");
  cards(S, "Three penalties", [["Ridge (L2)", "λ Σ w²: shrinks all."], ["Lasso (L1)", "λ Σ|w|: some hit 0."],
    ["Elastic Net", "Both: shrink and select."]],
    nt("Ridge squares the weights: big weights pay a lot, small ones almost nothing. All shrink, none hit 0.",
       "Lasso uses absolute values: it pushes small weights exactly to 0. It selects features.",
       "Elastic Net mixes both: useful when features are related to each other.",
       "Σ (sigma) means 'add up over all weights'."),
    "Real data next.");
  picture(S, "4-32-paths.png", "Ridge paths shrink smoothly toward zero; Lasso paths hit exactly zero one by one",
    nt("Diabetes data: 10 measurements of 442 patients, target = disease progression after one year.",
       "Each line is one feature's weight as λ grows to the right.",
       "Ridge (left): all weights shrink together toward 0 but stay non-zero.",
       "Lasso (right): weights hit exactly 0 one by one; bmi and s5 survive longest. Lasso chose features.",
       "Lecture 12 drew why: the L1 diamond touches the loss contours at a corner, where a weight is 0; the L2 circle has no corners."));
  picture(S, "4-32-ridge-bv.png", "Ridge penalty sweep on the degree-9 model: variance falls and bias rises as lambda grows; total lowest at 0.01",
    nt("Back to the sine curve. Keep the wiggly degree-9 model, but add a Ridge penalty λ.",
       `Small λ: still wiggly, variance ${rb.var[0]}. Big λ = 10: stiff, bias² ${rb.bias2[7]}.`,
       `Best λ = ${rb.best}: total ${rb.total[4]}, close to the plain degree-3 model (${bv.total[2]}).`,
       "So λ moves ONE model along the bias–variance curve. Choosing λ is like choosing the degree."));
  codeSlide(S, "Plain, Ridge, Lasso, Elastic Net in Python", L.py,
    nt("StandardScaler puts all 10 features on one scale, so the penalty is fair to each.",
       "scikit-learn calls our λ 'alpha'. Ridge(alpha=100), Lasso(alpha=5), ElasticNet(alpha=5, l1_ratio=0.5).",
       `Lasso set 5 of 10 weights to exactly 0; Ridge set none. LassoCV picked λ = ${lam}.`,
       "Try in class: Lasso(alpha=20). How many zeros now?"));
  mathRows(S, "Choosing λ: validation (preview of L43)", [
    ["try", "many values of λ"],
    ["for each", "5-fold cross-validation error"],
    ["pick", "the λ with the lowest error"],
    ["diabetes", `LassoCV chose λ = ${lam}`, 20, true]],
    nt("λ is a hyperparameter: we choose it, the model does not learn it.",
       "Cross-validation (taught fully in Lecture 43): split the training data 5 ways, train on 4, test on 1, rotate.",
       "Pick the λ whose average held-out error is lowest. LassoCV does this loop for us.",
       `On diabetes it chose λ = ${lam}, a gentle penalty.`),
    "When it fails, and what wins instead.");
  picture(S, "4-32-fail.png", `Plain least squares on 65 diabetes features fails (test MSE ${th(F32.plain)}); Ridge wins (${th(F32.ridge)})`,
    nt(`It fails here: diabetes data, 10 measurements plus all squares and products = ${F32.n_feat} features, only ${F32.n_train} training patients.`,
       `Plain least squares fits training data well (MSE ${th(F32.train_plain)} on split 1) but test MSE averages ${th(F32.plain)}: high variance.`,
       `Use this instead: Ridge with λ from cross-validation: test MSE ${th(F32.ridge)}, better on all ${F32.wins} of 10 splits.`,
       "Regularisation can hurt too: a huge λ pulls every weight to 0 (pure bias); always scale features first; with related features Lasso picks one at random, Elastic Net is steadier."));
  bridge(S, "Lecture 33: Time series", "So far each row stood alone. Next: data where this month depends on last month.",
    nt("Everything so far assumed rows are independent: shuffle them and nothing changes.",
       "Time series break that: the order IS the information.",
       "Next time: trend, seasonality, autocorrelation and a test for stationarity, on real CO₂ data.",
       "Homework: write down your electricity bill for the last 6 months, if you can."));
  threeThings(S, [["Error splits in three", "bias² + variance + σ²"], ["Ridge (L2) shrinks", "Keeps all features."],
    ["Lasso (L1) selects", "Sets weights to 0."]],
    nt("Ask three students to say one each.",
       "1: simple models have high bias, wiggly models high variance; noise stays.",
       "2: Ridge shrinks all weights smoothly.",
       "3: Lasso pushes some weights to exactly 0; Elastic Net mixes both; choose λ by validation."));
  mcqR(S, 1, "A straight line fitted to sine-shaped data has high…", ["variance", "bias", "noise", "λ"], 1,
    nt("Answer: B. A line cannot follow a wave: every fit misses the same way.",
       "A: a line is steady from set to set, so its variance is low.",
       "C: noise belongs to the data, not to the model.",
       "D: λ is a setting we choose, not an error."));
  mcqR(S, 2, "Weights w = (2, −1). The L1 size Σ|w| is…", ["5", "1", "3", "√5"], 2,
    nt("Answer: C. |2| + |−1| = 3.",
       "A is the L2 size: 4 + 1 = 5.",
       "B forgets the absolute value: 2 + (−1) = 1.",
       "D is the length √5, not the L1 size."));
  mcqR(S, 3, "Which penalty can set a weight exactly to 0?", ["Lasso (L1)", "Ridge (L2)", "No penalty", "More data"], 0,
    nt("Answer: A. The L1 penalty pushes small weights exactly to 0 (the paths slide).",
       "B: Ridge shrinks weights but they stay non-zero.",
       "C: plain least squares sets no weight to 0.",
       "D: more data lowers variance but does not zero weights."));
  readMore(S, [["Main", BOOKS.esl + ", Sec. 3.4 and 7.3"], ["Also", BOOKS.bishop + ", Sec. 3.2"],
    ["Practice", BOOKS.geron + ", Ch. 4"]],
    `${DATA.diabetes}. Sine curve: simulated by the course script. ${WM}`,
    nt("ESL 3.4 covers Ridge, Lasso and Elastic Net; 7.3 the bias–variance decomposition.",
       "Bishop 3.2 draws the same sine-curve experiment.",
       "Géron Chapter 4 shows Ridge, Lasso and Elastic Net in scikit-learn.",
       "Diabetes data: Efron et al. (2004), bundled with scikit-learn."));
}

// =====================================================================
// LECTURE 33: Time series: stationarity, autocorrelation, trend/seasonality, ADF (ILO 4.4)
// =====================================================================
function lecture33() {
  const S = "Lecture 33 · Time series", L = N.L33, sr = L.series, A = L.adf, T = L.toy;
  const mon = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  // toy autocorrelation recomputed
  const xs = T.x, mu = xs.reduce((a, b) => a + b) / xs.length, d = xs.map((v) => v - mu);
  const ss = d.reduce((a, v) => a + v * v, 0), l1 = d.slice(1).reduce((a, v, i) => a + v * d[i], 0);
  near(ss, T.ss); near(l1, T.lag1); near(l1 / ss, T.r1, 1e-3);
  const acf1 = L.acf[1], acf12 = L.acf[12];

  titleSlide(S, "Time series: when the order matters", 33,
    nt("Unit 4, part 2: time series. Two lectures: today we describe a series, next time we forecast it.",
       "One real data set all hour: monthly carbon dioxide (CO₂) in the air at Mauna Loa, Hawaii, 1958 to 2001.",
       "It is bundled with statsmodels; NOAA and Scripps measured it; it is public domain.",
       "Today's ideas: trend, seasonality, autocorrelation, stationarity, and the ADF test."));
  hook(S, "Your electricity bill climbs every summer", "every May", "AC season: the bill rises, then falls",
    [["Jan"], ["May", "hot"], ["Oct"]], "Shuffle the months and the pattern is lost.",
    nt("Ask: in which month is your family's electricity bill highest? Most say April to June: fans and ACs.",
       "The bill also creeps up year after year as we buy more appliances.",
       "Two patterns at once: a slow climb, and a wave that repeats every year.",
       "If we shuffled the months, both patterns would vanish. Order is the information."),
    "Today: data where order matters.");
  trans(S, "From independent rows to ordered data", "Last time (Lecture 32)", "Rows independent: shuffling changed nothing.",
    "Today (Lecture 33)", "Order is the data: time series.",
    nt("Every data set so far (iris, diabetes, digits) was a bag of rows: shuffle them and nothing changes.",
       "We even shuffled on purpose before splitting into train and test (Lecture 5).",
       "A time series is different: this month depends on last month.",
       "So we need new tools, and we must never shuffle before splitting."),
    "Why study time series?");
  cards(S, "Why time series", [["Forecasting", "Sales, rain, power demand."], ["Order matters", "Never shuffle."],
    ["Special checks", "Trend, season, stationarity."]],
    nt("Forecasts run daily life: power companies plan for summer peaks, shops stock up before Puja.",
       "Order matters: the train set must be the PAST and the test set the FUTURE.",
       "Before modelling, we check three things: is there a trend, a season, and is the series stationary?",
       "Next lecture uses all three to build a forecast."),
    "The definition.", { num: true, hot: 0 });
  definition(S, "Time series, defined",
    "A time series: values at equal time steps, kept in order.",
    "Input", `${sr.n} months of CO₂`, "Decompose and test", "Output", `trend, yearly wave; ADF p ${A.raw}`,
    nt(`Definition with one input and one output. Input: ${sr.n} monthly CO₂ values, March 1958 to December 2001.`,
       "Method: split it into parts (decompose) and test it (ADF).",
       `Output: a rising trend, a wave that repeats every 12 months, and an ADF p-value of ${A.raw}: not stationary.`,
       `The raw data are ${th(sr.weeks)} weekly values; we average them by month and fill ${sr.missing} gaps.`));
  outcomes(S, ["Describe a series", "Trend, season, autocorrelation."], ["Test stationarity", "ADF test, differencing."], "4.4", "CO4");
  unitMap(S, MAP, 3, nt("Fourth bubble: time series.",
    "Lectures 30 to 32 were theory. Lectures 33 and 34 are time series.",
    "Next lecture forecasts the same CO₂ series with lag features and ARIMA.",
    "Then neural networks from Lecture 35."), "Today: describe a time series.");
  picture(S, "4-33-co2.png", "Monthly CO2 at Mauna Loa rises from 316 to 371 ppm with a yearly wave",
    nt(`The series starts at ${sr.first} ppm (parts per million) and ends at ${sr.last} ppm: a rise of ${L.rise} ppm.`,
       "Look closely (red zoom): every year it rises and falls once. That is seasonality.",
       "Ask: what would a forecast for 2002 look like? Students sketch it.",
       "Source: NOAA / Scripps Mauna Loa record, via statsmodels (public domain)."));
  cards(S, "Three parts of a series", [["Trend", "Slow, long climb."], ["Seasonality", "Repeats every year."],
    ["Residual", "Leftover noise."]],
    nt("Trend: the long-run direction, here up.",
       "Seasonality: a pattern with a fixed period, here 12 months.",
       "Residual: what is left after removing trend and season; it should look like random noise.",
       "Additive model: y = trend + seasonal + residual."),
    "Split the CO₂ series.");
  picture(S, "4-33-decompose.png", "Decomposition of CO2 into trend, a yearly wave and residual noise",
    nt("Top: the trend, a smooth 12-month moving average. It climbs all the way.",
       `Middle: the yearly wave (last 5 years shown). Peak in ${mon[L.dec.peak_month - 1]}, lowest in ${mon[L.dec.low_month - 1]}, swing ${L.dec.swing} ppm.`,
       "Why? Northern-hemisphere forests take in CO₂ in summer and release it in winter.",
       "Bottom: the residual is small (about ±1 ppm) and has no clear pattern. Good."));
  cards(S, "Stationary: same behaviour over time", [["Same mean", "No trend."], ["Same spread", "Steady variance."],
    ["Same links", "Lag pattern steady."]],
    nt("A series is stationary if its behaviour does not change over time.",
       "Same mean (no trend), same spread (variance), and the same link between a value and the one k steps back.",
       "Most classic forecasting models, such as ARIMA, assume the series is stationary.",
       "CO₂ has a trend, so its mean changes: it is not stationary."),
    "Next: links to the past.");
  mathRows(S, "Autocorrelation by hand: tea sales 1 to 6", [
    ["mean", "x̄ = 3.5"],
    ["deviations", "−2.5  −1.5  −0.5  0.5  1.5  2.5"],
    ["Σ d²", `${T.ss}`],
    ["lag-1 Σ dₜ·dₜ₋₁", `${T.lag1}`],
    ["r₁", `${T.lag1} ÷ ${T.ss} = ${T.r1}`, 22, true]],
    nt("Example numbers: a tea stall sold 1, 2, 3, 4, 5, 6 hundred cups on six days.",
       "Autocorrelation at lag k (rₖ) = correlation of the series with itself shifted k steps.",
       "Formula: rₖ = Σ (xₜ − x̄)(xₜ₋ₖ − x̄) ÷ Σ (xₜ − x̄)². Here: 3.75 + 0.75 − 0.25 + 0.75 + 3.75 = 8.75.",
       `r₁ = 0.5. The ACF (autocorrelation function) is r₁, r₂, r₃… plotted. CO₂ has r₁ = ${acf1.toFixed(3)}.`),
    "Now the CO₂ ACF.", { lw: 2.6, step: 0.66 });
  picture(S, "4-33-acf.png", "ACF of raw CO2 stays near 1; ACF of the monthly change shows peaks every 12 months",
    nt(`Left: raw CO₂. r₁ = ${acf1.toFixed(3)}, r₁₂ = ${acf12.toFixed(3)}: the series 'remembers' everything because of the trend.`,
       "A slowly fading ACF is the sign of a trend: not stationary.",
       "Right: the month-to-month change (differenced series). The trend is gone; peaks at 12, 24, 36 show the season.",
       "Next: what 'differencing' is."));
  mathRows(S, "Differencing removes the trend", [
    ["difference", "Δyₜ = yₜ − yₜ₋₁"],
    ["tea sales", "1 2 3 4 5 6  →  1 1 1 1 1"],
    ["CO₂", `${sr.first} … ${sr.last}: rises`],
    ["Δ CO₂", "moves around one level", 20, true]],
    nt("Δ (delta) yₜ means this value minus the previous one: the change.",
       "Tea sales grow by 1 every day; their differences are all 1: a flat line, no trend.",
       "CO₂ rises; its monthly changes move up and down around a steady small level.",
       "Differencing once is the 'd = 1' you will see in ARIMA next lecture."),
    "Test it: the ADF test.");
  cards(S, "ADF test (Augmented Dickey–Fuller)", [["Question", "Does it wander?"], ["p < 0.05", "Stationary."],
    ["p ≥ 0.05", "Not shown stationary."]],
    nt("The ADF test asks: does the series wander like a random walk, with no pull back to a fixed level (a unit root)?",
       "Its starting assumption (null hypothesis) is 'it wanders'.",
       "A small p-value (below 0.05) rejects that: we call the series stationary.",
       "A large p-value means we could not show stationarity: difference it and test again."),
    "Run it on CO₂.");
  table(S, "ADF on Mauna Loa CO₂", [["Series", "ADF statistic", "p-value", "Result"],
    ["raw CO₂", String(A.raw_stat), String(A.raw), "not stationary"],
    ["monthly change", String(A.diff_stat).replace("-", "−"), String(A.diff), "stationary"]],
    nt(`Raw series: p = ${A.raw}, far above 0.05. We cannot call it stationary, as the trend showed.`,
       `Differenced series: p = ${A.diff}, far below 0.05. Stationary.`,
       "So for CO₂, d = 1 difference is enough for the trend.",
       "statsmodels' adfuller gives these numbers; the code is on the next slide."),
    "Differencing once made it stationary.", { colW: [2.6, 2.1, 1.9, 2.4] });
  codeSlide(S, "Trend, ACF and ADF in Python", L.py,
    nt("sm.datasets.co2 loads the weekly series; resample('MS') averages by month; interpolate fills the gaps.",
       "acf gives the autocorrelation function; we print lags 1 and 12.",
       "adfuller runs the ADF test; [1] is the p-value.",
       "Try in class: print the ADF p-value of m.diff(12), the change from the same month last year."));
  cards(S, "When these tools mislead", [["Sudden break", "2020 lockdown: past stops."], ["Season ≠ trend", "Δ once may leave the wave."],
    ["Short series", "Too few years."]],
    nt("A structural break: the 2020 lockdowns changed traffic and power use overnight; old patterns stopped holding.",
       "Differencing once removes a trend but not always a yearly wave; a 12-month difference may also be needed.",
       "With only a year or two of data you cannot see a yearly season, and the ADF test has little power.",
       "Always plot the series before trusting a test."),
    "Next: forecasting.", { num: true, hot: 0 });
  bridge(S, "Lecture 34: Lag features and ARIMA", "We know the parts. Next: turn past months into inputs and forecast 24 months.",
    nt("Today we described the series. Next time we forecast it.",
       "Two ways: make a table of past values (lags) and use regression from Unit 2; or ARIMA.",
       "We will forecast 2000 and 2001 from 1958 to 1999 and measure the error.",
       "Homework: write the tea-sales series 1 to 6 as a table: yesterday → today."));
  threeThings(S, [["Trend + season + noise", "Decompose first."], ["ACF", "Links to own past."],
    ["ADF p < 0.05", "Stationary: ready."]],
    nt("Ask three students to say one each.",
       "1: a series = trend + seasonality + residual; plot and decompose first.",
       "2: the ACF shows how a series correlates with its own past; a slow fade means a trend.",
       "3: ADF p below 0.05 means stationary; otherwise difference and test again."));
  mcqR(S, 1, "Monthly CO₂ rises every year and peaks every May. It has…", ["trend only", "season only", "trend and season", "neither"], 2,
    nt("Answer: C. 'Rises every year' is the trend; 'peaks every May' is the season.",
       "A misses the yearly wave.",
       "B misses the long rise.",
       "D: both patterns are clearly there."));
  mcqR(S, 2, `ADF p-value = ${A.raw} for raw CO₂. This means…`, ["not shown stationary", "stationary", "no trend", "a perfect forecast"], 0,
    nt("Answer: A. p is far above 0.05, so we cannot reject 'it wanders'.",
       "B is the reading for a small p-value.",
       "C: the trend is exactly why the test fails.",
       "D: the ADF test makes no forecast."));
  mcqR(S, 3, "Tea sales 1, 2, 3, 4. Their first differences are…", ["1, 2, 3", "1, 1, 1", "2, 3, 4", "0, 0, 0"], 1,
    nt("Answer: B. 2 − 1, 3 − 2, 4 − 3 = 1, 1, 1.",
       "A and C copy values instead of subtracting.",
       "D subtracts each value from itself.",
       "Differencing turned a trend into a flat line."));
  readMore(S, [["Main", BOOKS.hyndman + ", Ch. 2, 3, 9"], ["Also", BOOKS.murphy + ", Ch. 18"], ["Course", BOOKS.chopra]],
    `${DATA.co2}. Tea sales: ${OWN.toLowerCase()}`,
    nt("Hyndman and Athanasopoulos is free online: Chapter 2 graphics, 3 decomposition, 9 stationarity and ARIMA.",
       "Murphy Chapter 18 treats time series with state-space models (deeper).",
       "Chopra is the course text.",
       "The CO₂ data: NOAA / Scripps, public domain, bundled with statsmodels."));
}

// =====================================================================
// LECTURE 34: Sliding window, lag features, ARIMA(p,d,q) (ILO 4.5)
// =====================================================================
function lecture34() {
  const S = "Lecture 34 · Lags, ARIMA", L = N.L34, A = L.arima, G = L.lag, R = L.ar_toy;
  assert(R.c + R.phi * R.prev === R.next && R.next === 4);
  assert(A.mae_seas < G.mae && G.mae < A.mae_plain);
  const nTrain = N.L33.series.n - 24;
  assert(nTrain === 502);
  const hd = G.head.map((r) => [r[0].slice(0, 7), r[1], r[2], r[3], r[4]]);

  titleSlide(S, "Forecasting: lag features and ARIMA", 34,
    nt("Last time we described the CO₂ series. Today we forecast it.",
       "Two methods: a table of past values (lag features) with linear regression from Unit 2, and ARIMA.",
       "We hold back the last 24 months (2000 and 2001) and forecast them from 1958 to 1999.",
       "Same data as Lecture 33: monthly Mauna Loa CO₂."));
  hook(S, "The tea stall plans tomorrow's milk", "1, 2, 3 → ?", "cups sold (hundreds), last three days",
    [["yesterday"], ["today"], ["tomorrow?", "hot"]], "She guesses tomorrow from recent days. So can a model.",
    nt("Every morning the tea seller near the station decides how much milk to buy.",
       "She looks at the last few days: 1, 2, 3 hundred cups. She guesses about 4 for tomorrow.",
       "That is forecasting from lags: past values of the same series used as inputs.",
       "Example numbers, the same tea-sales series as last lecture."),
    "Today: forecast from the past.");
  trans(S, "From describing to forecasting", "Last time (Lecture 33)", "Trend, season; ADF: d = 1.",
    "Today (Lecture 34)", "Use the past to forecast.",
    nt("Lecture 33: CO₂ = trend + yearly wave + noise; one difference made it stationary.",
       "Today we use that knowledge to forecast.",
       "Rule from last lecture: the test set must be the future. No shuffling.",
       "We keep the last 24 months for testing."),
    "Why forecast?");
  cards(S, "Why forecasting matters", [["Plan ahead", "Stock, staff, power."], ["Reuse Unit 2", "Lags make a table."],
    ["Classic tool", "ARIMA, decades old."]],
    nt("Power companies, railways and shops all plan from forecasts.",
       "The sliding-window idea turns any series into an ordinary table, so every regression model from Unit 2 can forecast.",
       "ARIMA (Box and Jenkins, 1970s) is still the standard first model for a single series.",
       "We will compare both on the same 24 months."),
    "The definition.", { num: true, hot: 0 });
  definition(S, "Forecasting, defined",
    "Forecasting: predict the next values of a series from its own past.",
    "Input", `CO₂, ${nTrain} months (1958–1999)`, "ARIMA + yearly part", "Output", `24 months; error ${A.mae_seas} ppm`,
    nt(`Definition with one input and one output. Input: ${nTrain} months of CO₂, 1958 to 1999.`,
       "Method: ARIMA with a yearly part, fitted by statsmodels.",
       `Output: forecasts for the 24 months of 2000 and 2001, off by ${A.mae_seas} ppm on average.`,
       "Error here = mean absolute error: average of |forecast − real|."));
  outcomes(S, ["Build lag features", "Sliding window → a table."], ["Fit ARIMA(p, d, q)", "Choose p, d, q; forecast."], "4.5", "CO4");
  unitMap(S, MAP, 4, nt("Fifth bubble: lags and ARIMA.",
    "This closes the time-series part of Unit 4.",
    "Next lecture starts neural networks: neuron, perceptron, MLP.",
    "Keep today's idea of 'a weighted sum of inputs': the neuron starts from it."), "Today: forecast CO₂.");
  picture(S, "4-34-sliding-window.png", "A window of 2 days slides along the tea series; each stop becomes one table row",
    nt("Intuition first. A window covers 2 days; the day after it is the target.",
       "Stop 1: days 1, 2 → day 3. Slide one step: days 2, 3 → day 4. And so on.",
       "6 days give 4 rows. Each row is an ordinary training example: inputs and a target.",
       "Formal names: lag 1 = yesterday's value, lag 2 = the day before. The window size is a choice."));
  table(S, "The CO₂ lag table (first 3 rows)", [["month", "lag 1", "lag 2", "lag 12", "target"], ...hd],
    nt("For CO₂ we use three lags: last month, two months ago, and the same month last year (lag 12).",
       "Lag 12 carries the yearly wave: May is like last May.",
       "The first 12 months have no lag 12, so the table starts in March 1959.",
       "All numbers are real CO₂ values in ppm."),
    "Fit a linear regression on this table.", { colW: [1.8, 1.8, 1.8, 1.8, 1.8] });
  mathRows(S, "Lag model, fitted on 1959–1999", [
    ["model", "ŷₜ = a + b₁yₜ₋₁ + b₂yₜ₋₂ + b₁₂yₜ₋₁₂", 18],
    ["weights", `b₁ = ${G.coef[0]}, b₂ = ${G.coef[1]}, b₁₂ = ${G.coef[2]}`, 18],
    ["intercept", `a = ${G.icpt}`],
    ["test 2000–01", `error ${G.mae} ppm, 1 month ahead`, 20, true]],
    nt("This is ordinary linear regression (Lecture 9) on the lag table.",
       "Each forecast uses the REAL past values; for the test months they are known one month before.",
       `Lag 12 gets the biggest weight (${G.coef[2]}): last year's same month matters most.`,
       `Mean error on 2000–2001: ${G.mae} ppm. Careful: these are one-month-ahead forecasts, an easier job than 24 months ahead.`),
    "Now the classic model: ARIMA.", { lw: 2.2 });
  cards(S, "ARIMA(p, d, q) in plain words", [["AR, p", "Use the last p values."], ["I, d", "Difference d times."],
    ["MA, q", "Use the last q errors."]],
    nt("AR = autoregressive: the value depends on its own last p values. Like our lag model.",
       "I = integrated: difference d times first, to make the series stationary (Lecture 33).",
       "MA = moving average: also use the last q forecast errors (the surprises).",
       "ARIMA(1, 1, 1): one lag, one difference, one past error."),
    "AR(1) by hand.");
  mathRows(S, "AR(1) by hand", [
    ["model", "xₜ = c + φ·xₜ₋₁"],
    ["numbers", `c = ${R.c},  φ = ${R.phi},  xₜ₋₁ = ${R.prev}`],
    ["forecast", `xₜ = ${R.c} + ${R.phi} × ${R.prev} = ${R.next}`, 22, true]],
    nt("φ (phi) is the AR weight: how much of the last value carries forward. c is a constant.",
       `Example numbers: c = ${R.c}, φ = ${R.phi}, last value ${R.prev}. Forecast: ${R.c} + 3 = ${R.next}.`,
       "Next step: put 4 in as the last value: 1 + 0.5 × 4 = 3. Forecasts settle towards c ÷ (1 − φ) = 2.",
       "statsmodels finds φ and c from data, like regression weights."),
    "How to choose p, d, q?", { foot: "φ (phi) is learned from data, like a regression weight." });
  cards(S, "Choosing p, d and q", [["d from ADF", "CO₂: d = 1."], ["p, q small", "Try 0, 1, 2."],
    ["Compare", "Lowest held-back error."]],
    nt("d: difference until the ADF test says stationary. For CO₂, d = 1 (Lecture 33).",
       "p and q: try small values; big values rarely help and can overfit.",
       "Compare candidates on months held back for testing, or with a score such as AIC (preview word).",
       "CO₂ also needs a yearly part: the same idea repeated at lag 12."),
    "Compare the forecasts.");
  picture(S, "4-34-forecast.png", "Plain ARIMA forecast misses the yearly wave; ARIMA with a yearly part follows it",
    nt(`Plain ARIMA(1,1,1) (red dashes) gives an almost flat line: error ${A.mae_plain} ppm. It cannot see the yearly wave.`,
       `Adding a yearly part (seasonal ARIMA) follows the wave: error ${A.mae_seas} ppm.`,
       `The lag-table regression scored ${G.mae} ppm, but it only forecasts ONE month ahead (it sees last month's real value): an easier job.`,
       "Lesson: tell the model about the season, or it cannot forecast it."));
  mathRows(S, "The fitted seasonal ARIMA", [
    ["model", "ARIMA(1,1,1) + yearly (0,1,1,12)"],
    ["AR φ₁", `${A.ar}`],
    ["MA θ₁", `${A.ma}`],
    ["yearly MA Θ₁", `${A.sma}`]],
    nt("statsmodels writes it ARIMA(order=(1,1,1), seasonal_order=(0,1,1,12)).",
       "The yearly part differences once at lag 12 (this May minus last May) and uses last year's error.",
       "θ (theta) is the MA weight; Θ (capital theta) is the yearly MA weight. All are fitted from data.",
       `Fitted: φ₁ = ${A.ar}, θ₁ = ${A.ma}, Θ₁ = ${A.sma}.`),
    "In Python: lags first.", { lw: 2.3 });
  codeSlide(S, "Lag features + linear regression in Python", L.py,
    nt("co2.shift(k) moves the series k months forward: that is lag k. dropna removes rows with missing lags.",
       "The last 24 rows are the test set: no shuffling, the future stays in the future.",
       `Output: ${L.py.out.trim().split("\n")[0]}; mean error ${G.mae} ppm, one month ahead each time.`,
       "Try in class: drop lag12 and run again. What happens to the error?"));
  codeSlide(S, "ARIMA in Python (statsmodels)", L.py2,
    nt("ARIMA(train, order=(1,1,1)) is plain ARIMA; seasonal_order adds the yearly part.",
       "fit() estimates φ, θ and Θ; forecast(24) predicts the next 24 months.",
       `Output: plain ARIMA error ${A.mae_plain} ppm; with the yearly part ${A.mae_seas} ppm.`,
       "Try in class: order=(2,1,1). Does the error change?"));
  picture(S, "4-34-fail.png", `Plain ARIMA misses the yearly wave (${V2.l34_fail.mae_plain} ppm); the yearly part fixes it (${V2.l34_fail.mae_seas} ppm)`,
    nt(`It fails here: ARIMA(1,1,1) has no 12-month memory, so its 24-month forecast is a flat line: error ${V2.l34_fail.mae_plain} ppm. A lag table with only lags 1 and 2 does worse: ${V2.l34_fail.mae_lag2} ppm.`,
       `Use this instead: add the yearly part. Seasonal ARIMA: ${V2.l34_fail.mae_seas} ppm. Or add lag 12 to the table and forecast month by month: ${V2.l34_fail.mae_lag12} ppm.`,
       "Other failures: no model built on the past foresees a sudden change (a lockdown, a new policy).",
       "And errors pile up the further ahead you go. Always say how far ahead, and test on held-back months."));
  bridge(S, "Lecture 35: Neuron, perceptron and MLP", "Both models today were weighted sums of inputs. A neuron is a weighted sum plus a squash.",
    nt("The lag model was ŷ = a + b₁·lag1 + b₂·lag2 + b₁₂·lag12: a weighted sum.",
       "A neuron does exactly that, then passes the sum through a squashing function.",
       "Stack neurons in layers and you get a neural network: Lectures 35 to 39.",
       "Homework: what is 1 ÷ (1 + e⁰)? Bring the answer."));
  threeThings(S, [["Window → table", "Lags become features."], ["ARIMA(p, d, q)", "AR, difference, MA."],
    ["Test on the future", "Hold back the last months."]],
    nt("Ask three students to say one each.",
       "1: sliding a window turns a series into a table; then any regression model can forecast.",
       "2: ARIMA = past values (p), differencing (d), past errors (q); add a yearly part for seasons.",
       "3: never shuffle a series; the test set is the most recent stretch."));
  mcqR(S, 1, "Series 5, 7, 9, 11; window of 2. The first table row is…", ["inputs 7, 9 → target 5", "inputs 5 → target 7", "inputs 9, 11 → target 13", "inputs 5, 7 → target 9"], 3,
    nt("Answer: D. The first window covers 5 and 7; the next value, 9, is the target.",
       "A puts the target before the inputs: the future cannot predict the past.",
       "B uses a window of 1, not 2.",
       "C invents 13, which is not in the series."));
  mcqR(S, 2, "In ARIMA(1, 1, 1), the middle 1 means…", ["one lag", "difference once", "one past error", "one year"], 1,
    nt("Answer: B. The middle number is d, the number of differences.",
       "A is p, the first number.",
       "C is q, the last number.",
       "D: the yearly part is written separately, e.g. (0, 1, 1, 12)."));
  mcqR(S, 3, "AR(1): c = 2, φ = 0.5, last value 10. The forecast is…", ["7", "12", "5", "20"], 0,
    nt("Answer: A. 2 + 0.5 × 10 = 7.",
       "B adds c to the last value and forgets φ.",
       "C forgets c.",
       "D multiplies c by the last value."));
  readMore(S, [["Main", BOOKS.hyndman + ", Ch. 9: ARIMA"], ["Also", BOOKS.geron + ", Ch. 15"], ["Course", BOOKS.chopra]],
    `${DATA.co2}. Tea sales: ${OWN.toLowerCase()}`,
    nt("Hyndman Chapter 9 explains ARIMA and seasonal ARIMA with many worked plots (free online).",
       "Géron Chapter 15 shows lag windows and ARIMA before moving on to neural forecasting.",
       "Chopra is the course text.",
       "CO₂ data: NOAA / Scripps, public domain, via statsmodels."));
}
// =====================================================================
// LECTURE 35: Neuron to perceptron; MLP; sigmoid, ReLU, tanh (ILO 4.6)
// =====================================================================
function lecture35() {
  const S = "Lecture 35 · Perceptron, MLP", L = N.L35, U = L.umb, V = L.vals, tr = L.and.trace, Dp = L.deep;
  near(U.w[0] * U.x[0] + U.w[1] * U.x[1] + U.b, U.z, 1e-9);
  near(1 / (1 + Math.exp(-U.z)), U.h, 1e-4);
  assert(JSON.stringify(L.and.w) === "[2,1]" && L.and.b === -2 && tr.length === 10 && L.and.epochs === 6);
  assert(JSON.stringify(tr[0].w) === "[1,1]" && tr[0].b === 1 && tr[1].b === 0);
  near(Math.pow(0.25, 10), L.vanish.s10, 1e-15);
  const ex = (z) => V[z];

  titleSlide(S, "From one neuron to a network", 35,
    nt("Unit 4, part 3: neural networks, Lectures 35 to 39.",
       "Today: one artificial neuron, the perceptron that learns from mistakes, and the multilayer perceptron (MLP).",
       "Then the squash functions inside neurons: sigmoid, tanh and ReLU, and why deep sigmoid nets get stuck.",
       "One small example: will it rain? Cloud cover 0.8, humidity 0.6 (example numbers)."));
  hook(S, "Should I carry an umbrella today?", "58%", "chance of rain, from cloud and humidity (one neuron)",
    [["cloud 0.8"], ["humidity 0.6"], ["umbrella?", "hot"]], "You weigh two clues and decide. So does a neuron.",
    nt("Before leaving for college you look at the sky: cloudy? sticky air? You weigh the clues and decide.",
       "Cloud counts a lot, humidity a little: you give each clue a weight in your head.",
       "One artificial neuron does exactly this with numbers: it says 58% chance of rain here.",
       "Example numbers; the same rain example runs through Lecture 36."),
    "Today: build that neuron.");
  trans(S, "From weighted sums to neurons", "Last time (Lecture 34)", "Forecast = weighted sum of lags.",
    "Today (Lecture 35)", "A neuron: weighted sum, then a squash.",
    nt("The lag model was a weighted sum: a + b₁·lag1 + b₂·lag2 + b₁₂·lag12.",
       "Linear and logistic regression (Unit 2) were weighted sums too.",
       "A neuron is a weighted sum followed by an activation (a squash). Many neurons make a network.",
       "Neural networks learn their own features instead of us choosing lags or features by hand."),
    "Why neural networks?");
  cards(S, "Why neural networks", [["Learn features", "No hand-made features."], ["Bend borders", "XOR needs hidden layers."],
    ["Deep learning", "Lectures 36 to 39."]],
    nt("Until now we chose features by hand (lags, pixel counts). Networks learn them from raw data.",
       "One straight border cannot solve XOR (Lecture 31). A hidden layer bends the border.",
       "Deep learning (many layers) runs phone keyboards, translation and image search today.",
       "Today we build the smallest pieces."),
    "The definition.", { num: true, hot: 0 });
  definition(S, "An artificial neuron, defined",
    "A neuron multiplies inputs by weights, adds a bias, then squashes the sum.",
    "Input", "x = (0.8, 0.6)", "w·x + b, then σ", "Output", `${U.h.toFixed(4)}: chance of rain`,
    nt("Definition with one input and one output. Input: cloud cover 0.8 and humidity 0.6.",
       `Method: weighted sum z = 0.5×0.8 + (−0.3)×0.6 + 0.1 = ${U.z}, then the sigmoid σ(z).`,
       `Output: ${U.h.toFixed(4)}, read as a 58% chance of rain.`,
       "w = weights, b = bias, σ (sigma) = the sigmoid squash. All example numbers."));
  outcomes(S, ["Compute a neuron", "z = w·x + b, then activation."], ["Explain MLP, activations", "Sigmoid, tanh, ReLU."], "4.6", "CO4");
  unitMap(S, MAP, 5, nt("Sixth bubble: neuron, perceptron, MLP.",
    "Lectures 35 to 39 are all neural networks.",
    "Next lecture: the forward pass and backpropagation on a tiny 2-2-1 network, with two animations.",
    "Then losses and optimisers, learned representations, and a full network in Python."), "Today: neurons.");
  picture(S, "4-35-neuron.png", "One neuron: inputs 0.8 and 0.6, weights 0.5 and -0.3, bias 0.1, sum 0.32, output 0.5793",
    nt("Read the picture left to right. Two inputs enter, each multiplied by its weight.",
       `The neuron adds them and the bias: z = 0.4 − 0.18 + 0.1 = ${U.z}.`,
       `Then the squash: σ(0.32) = 1 ÷ (1 + e^−0.32) = ${U.h.toFixed(4)}.`,
       "Ask: what would a big negative weight on humidity mean?"));
  mathRows(S, "Perceptron: a neuron with a hard yes/no", [
    ["sum", "s = w₁x₁ + w₂x₂ + b"],
    ["decide", "output o = 1 if s > 0, else 0"],
    ["learn", "if wrong: w ← w + (t − o)·x,  b ← b + (t − o)", 18, true],
    ["symbols", "t = target (true answer), o = output"]],
    nt("The perceptron (Rosenblatt, 1958) uses a hard step instead of a smooth squash: yes or no.",
       "Learning rule: when it is wrong, nudge the weights toward the right answer. When right, change nothing.",
       "If t = 1 and o = 0, add x to w. If t = 0 and o = 1, subtract x.",
       "It repeats passes over the data until a whole pass has no mistakes."),
    "Watch it learn AND.");
  mathRows(S, "Perceptron learns AND, from w = (0, 0), b = 0", [
    ["pass 1, x = (1,1)", `t = 1, o = 0 → w = (1, 1), b = 1`],
    ["pass 2, x = (0,0)", `t = 0, o = 1 → b = 0`],
    ["…", `${tr.length} corrections in all`],
    [`after pass ${L.and.epochs}`, `w = (${L.and.w.join(", ")}), b = ${L.and.b}: 4 of 4 right`, 20, true]],
    nt("AND: output 1 only when both inputs are 1. Four examples, shown in order (0,0), (0,1), (1,0), (1,1).",
       "Pass 1: the first three are right by luck (s = 0, so o = 0). (1,1) is wrong: add x, w becomes (1, 1), b = 1.",
       `It keeps correcting: ${tr.length} corrections over 5 passes; pass ${L.and.epochs} has no mistakes.`,
       "Check (1,0): 2×1 + 1×0 − 2 = 0, not > 0, so 0. Correct."),
    "Can one perceptron learn anything?", { lw: 2.3 });
  cards(S, "One straight border is not enough: XOR", [["AND", "One line works."], ["XOR", "1 if inputs differ."],
    ["No line", "Recall Lecture 31."]],
    nt("A perceptron's border is one straight line (s = 0).",
       "XOR outputs 1 when exactly one input is 1: points (0,1) and (1,0) are 1, (0,0) and (1,1) are 0.",
       "Lecture 31 showed no line splits that diagonal pattern. So one perceptron fails on XOR.",
       "The fix: put a layer of neurons in between."),
    "Add a hidden layer.");
  cards(S, "MLP: layers of neurons", [["Input layer", "The features."], ["Hidden layers", "Make new features."],
    ["Output layer", "The answer."]],
    nt("MLP = multilayer perceptron. Each hidden neuron computes its own weighted sum and squash.",
       "Hidden neurons turn the inputs into new features; the output neuron combines them.",
       "With a hidden layer the border can bend, so XOR becomes easy. The Python slide shows it.",
       "Every neuron in one layer connects to every neuron in the next: a fully connected layer."),
    "Inside each neuron: the squash.", { num: true, hot: 1 });
  picture(S, "4-35-activations.png", "Sigmoid, tanh and ReLU with their slopes",
    nt("Sigmoid squashes any z into 0 to 1; its slope is at most 0.25 (at z = 0).",
       "tanh squashes into −1 to 1; its slope reaches 1 at z = 0.",
       "ReLU (rectified linear unit) = max(0, z): 0 for negative z, z itself for positive z. Slope 0 or 1.",
       "All three are flat somewhere. Flat means slope near 0: remember this for the vanishing slide."));
  table(S, "Activation values at three z", [["z", "sigmoid (slope)", "tanh (slope)", "ReLU (slope)"],
    ...["-2.0", "0.0", "1.5"].map((z) => [z.replace("-", "−"), `${ex(z).sig} (${ex(z).dsig})`, `${String(ex(z).tanh).replace("-", "−")} (${ex(z).dtanh})`, `${ex(z).relu} (${ex(z).drelu})`])],
    nt("Values computed by the course script. Slope = derivative, how fast the output changes with z.",
       "At z = 0: sigmoid 0.5 with slope 0.25, its biggest. tanh 0 with slope 1.",
       "At z = 1.5: ReLU passes 1.5 straight through with slope 1.",
       "At z = −2: ReLU gives 0 with slope 0: this neuron is silent for this input."),
    "Try it yourself.", { colW: [1.2, 2.6, 2.6, 2.6] });
  picture(S, "4-35-activation-interactive-preview.png", "Picture of the interactive: a slider for z and the three activations",
    nt("Open 4-35-activation-interactive.html (04_visuals folder) in any browser; no internet needed.",
       "Move the slider. The red dot shows the value; the dashed line shows the slope.",
       "Ask students: move z to 5. Which slopes almost vanish? (sigmoid and tanh.)",
       "The interactive's numbers were checked against the Python numbers for z = −2, 0 and 1.5."));
  picture(S, "4-35-vanishing.png", "Slope product 0.25 to the n falls fast; 8 sigmoid layers stay stuck while tanh and ReLU learn",
    nt("Preview of Lecture 36: when a network learns, the error signal is multiplied by one slope per layer.",
       `Sigmoid slopes are at most 0.25, so after 10 layers at most 0.25¹⁰ = ${L.vanish.s10.toExponential(1)}. Nearly nothing.`,
       `Right: 8 hidden layers on the digits. Sigmoid stays stuck (test ${pct(Dp.logistic.acc)}, chance level); tanh ${pct(Dp.tanh.acc)}, ReLU ${pct(Dp.relu.acc)}.`,
       "Formal name: the vanishing gradient problem. ReLU is the usual fix."));
  codeSlide(S, "Perceptron vs MLP on AND and XOR", L.py,
    nt("sklearn's Perceptron is the rule we did by hand. It gets AND (4 of 4) but XOR only 2 of 4.",
       "MLPClassifier with one hidden layer of 4 tanh neurons solves XOR: 4 of 4.",
       "solver='lbfgs' is a training method suited to tiny data sets.",
       "Try in class: hidden_layer_sizes=(1,). Can one hidden neuron solve XOR?"));
  picture(S, "4-35-fail.png", `One perceptron on two half-moons: ${pct(V2.l35_fail.per)}; an MLP with hidden layers: ${pct(V2.l35_fail.mlp)}`,
    nt("It fails here: two half-moons (synthetic data, the honest way to show a curved border). One perceptron can draw only one straight border.",
       `Perceptron: ${pct(V2.l35_fail.per)} right on ${V2.l35_fail.n_test} unseen points. Use this instead: an MLP with two hidden layers of 16 ReLU neurons: ${pct(V2.l35_fail.mlp)}.`,
       `Other failures: deep sigmoid nets stall (our 8-layer sigmoid net: ${pct(Dp.logistic.acc)}); a dead ReLU (z < 0 for every input) never learns again.`,
       "Fixes: hidden layers for curved borders, ReLU, careful starting weights, batch norm (Lecture 37)."));
  bridge(S, "Lecture 36: Forward pass and backpropagation", "We computed one neuron. Next: a whole 2-2-1 network forward, then the error flows back.",
    nt("Today: a neuron, a perceptron, an MLP, and three activations.",
       "Next time: the same rain example in a tiny network with 2 hidden neurons.",
       "We run it forward to a loss, then send the error backward with the chain rule, with two animations.",
       "Homework: compute σ(0.30) on a calculator."));
  threeThings(S, [["Neuron", "z = w·x + b, then σ."], ["MLP", "Hidden layers bend borders."], ["ReLU", "Slope 1: no vanishing."]],
    nt("Ask three students to say one each.",
       "1: a neuron is a weighted sum plus bias, then an activation.",
       "2: a hidden layer lets the border bend, so an MLP solves XOR.",
       "3: sigmoid slopes are at most 0.25 and vanish in deep nets; ReLU keeps slope 1."));
  mcqR(S, 1, "w = (1, −1), b = 0.5, x = (2, 1). z = w·x + b = ?", ["2.5", "1.5", "0.5", "3.5"], 1,
    nt("Answer: B. 1×2 + (−1)×1 + 0.5 = 1.5.",
       "A swaps two signs: 2 + 1 − 0.5 = 2.5.",
       "C drops the first input: −1 + 0.5 = −0.5, then loses the minus sign.",
       "D adds everything: 2 + 1 + 0.5."));
  mcqR(S, 2, "Which activation has a slope of at most 0.25?", ["ReLU", "tanh", "sigmoid", "no squash"], 2,
    nt("Answer: C. The sigmoid's slope σ(1 − σ) peaks at 0.25 when z = 0.",
       "A: ReLU's slope is 1 for positive z.",
       "B: tanh's slope reaches 1 at z = 0.",
       "D: with no squash, the slope is always 1."));
  mcqR(S, 3, "One perceptron cannot learn XOR because…", ["XOR needs a bent border", "XOR has no labels", "inputs are too small", "it needs more passes"], 0,
    nt("Answer: A. A perceptron draws one straight border; XOR needs a bent one (or two lines).",
       "B: XOR has labels: 0, 1, 1, 0.",
       "C: input size is not the problem.",
       "D: more passes never help; no straight line exists."));
  readMore(S, [["Main", BOOKS.goodfellow + ", Ch. 6"], ["Also", BOOKS.bishop + ", Ch. 5"], ["Practice", BOOKS.geron + ", Ch. 10"]],
    `${DATA.digits}. Rain example and AND/XOR tables: ${OWN.toLowerCase()}`,
    nt("Goodfellow Chapter 6 covers feedforward networks, XOR and activations.",
       "Bishop Chapter 5 is the classic treatment of neural networks.",
       "Géron Chapter 10 introduces perceptrons and MLPs with code.",
       "The interactive and all numbers are in the course materials (04_visuals)."));
}

// =====================================================================
// LECTURE 36: Forward propagation, backpropagation, chain rule (ILO 4.7)
// =====================================================================
function lecture36() {
  const S = "Lecture 36 · Forward, backprop", L = N.L36, F = L.f1, F2 = L.f2, Bk = L.b, G = L.g, W = L.w0, NW = L.new;
  // forward pass recomputed in JavaScript (same network as nn_numbers.py)
  const sg = (z) => 1 / (1 + Math.exp(-z)), x = L.x;
  const z1 = W.w1 * x[0] + W.w2 * x[1] + W.b1, z2 = W.w3 * x[0] + W.w4 * x[1] + W.b2;
  const h1 = sg(z1), h2 = sg(z2), zo = W.v1 * h1 + W.v2 * h2 + W.c, yh = sg(zo), Lo = 0.5 * (L.y - yh) ** 2;
  near(h1, F.h1, 5e-5); near(h2, F.h2, 5e-5); near(yh, F.yh, 5e-5); near(Lo, F.L, 5e-5);
  const dout = (yh - L.y) * yh * (1 - yh);
  near(dout, Bk.d_out, 5e-5); near(dout * h1, G.v1, 5e-5); near(dout * W.v1 * h1 * (1 - h1) * x[0], G.w1, 5e-5);
  assert(F2.L < F.L);
  const ws = ["w1", "w2", "w3", "w4", "b1", "b2", "v1", "v2", "c"];
  const sym = { w1: "w₁", w2: "w₂", w3: "w₃", w4: "w₄", b1: "b₁", b2: "b₂", v1: "v₁", v2: "v₂", c: "c" };
  ws.forEach((k) => near(NW[k], W[k] - L.alpha * G[k], 1e-4));

  titleSlide(S, "Forward pass and backpropagation", 36,
    nt("Today is the heart of neural networks: how a network computes, and how it learns.",
       "One tiny network all hour: 2 inputs, 2 hidden neurons, 1 output (a 2-2-1 network), sigmoid neurons.",
       "Same rain example as Lecture 35: cloud 0.8, humidity 0.6, and it did rain (y = 1).",
       "Two animations: the forward pass, then backpropagation, with the same numbers throughout."));
  hook(S, "The data bill is too high: which app is to blame?", "blame", "the total is wrong: share it back to each app",
    [["video app"], ["chat app"], ["maps app", "hot"]], "Backpropagation shares the blame back to every weight.",
    nt("Your mobile data pack ran out a week early. The total is wrong, but which app used it?",
       "You check each app's share. The one that used most gets most of the blame, and you change its settings.",
       "A network does the same: the loss is the total error; backpropagation gives each weight its share of blame.",
       "Then each weight is nudged a little to reduce the total."),
    "Today: forward, then blame backward.");
  trans(S, "From one neuron to a learning network", "Last time (Lecture 35)", "A neuron, an MLP, activations.",
    "Today (Lecture 36)", "Run it forward; send error back.",
    nt("Lecture 35: one neuron computes z = w·x + b, then σ(z). An MLP stacks neurons in layers.",
       "But where do the weights come from? We started with guesses.",
       "Today: measure how wrong the network is (forward pass), then find how to change every weight (backward pass).",
       "The update step is gradient descent, from Lecture 10."),
    "Why backpropagation?");
  cards(S, "Why backpropagation", [["How nets learn", "Every weight gets a gradient."], ["Fast", "One backward pass."],
    ["Everywhere", "Every deep learning library."]],
    nt("A gradient tells a weight which way to move and how much to lower the loss.",
       "Backpropagation finds ALL gradients in one backward sweep, about the cost of one forward pass.",
       "Every deep learning library (TensorFlow, PyTorch) does this automatically.",
       "Popularised by Rumelhart, Hinton and Williams (1986)."),
    "The definition.", { num: true, hot: 0 });
  definition(S, "Backpropagation, defined",
    "Backpropagation finds every weight's gradient with the chain rule, from loss back to inputs.",
    "Input", `Rain net, loss ${f4(F.L)}`, "Backward + update", "Output", `New weights, loss ${f4(F2.L)}`,
    nt(`Definition with one input and one output. Input: our network with its starting weights; loss ${f4(F.L)}.`,
       "Method: backward pass (chain rule) to get 9 gradients, then update each weight with step size α = 0.5.",
       `Output: 9 new weights. Run forward again: loss ${f4(F2.L)}, ${L.drop_pct}% lower.`,
       "Gradient = the slope of the loss with respect to one weight."));
  outcomes(S, ["Run a forward pass", "Layer by layer to the loss."], ["Do backprop by hand", "Chain rule; update with α."], "4.7", "CO4");
  unitMap(S, MAP, 6, nt("Seventh bubble: forward pass and backpropagation.",
    "Lecture 35 built the pieces. Today they learn.",
    "Lecture 37 improves training: better losses, Adam, dropout, batch norm.",
    "Lecture 39 trains a real network on the digits."), "Today: forward and backward.");
  picture(S, "4-36-network-forward.png", "The 2-2-1 rain network with all weights and the forward-pass values",
    nt("Our network. Inputs x₁ = 0.8 (cloud), x₂ = 0.6 (humidity). Target y = 1.",
       "Weights into h₁: w₁ = 0.5, w₂ = −0.3, bias b₁ = 0.1. Into h₂: w₃ = 0.2, w₄ = 0.4, b₂ = −0.1.",
       "Into the output: v₁ = 0.7, v₂ = −0.5, bias c = 0.2. All sigmoid neurons. Loss L = ½(y − ŷ)².",
       `Forward result: ŷ = ${f4(F.yh)}, L = ${f4(F.L)}. The animation builds these numbers step by step.`));
  video(S, "Watch: the forward pass (75 s)", "4-36-forward-pass-animation.mp4", "anim-contact-4-36-forward-pass/frame-06.png",
    nt("Play once without stopping. It has no sound: you narrate.",
       "8 steps: inputs, weights, sum into h₁, squash h₁, hidden neuron 2, sum into the output, output, loss; then a recap.",
       "Narrate each step in plain words: multiply, add, squash; then the next layer; then how wrong.",
       "File: 4-36-forward-pass-animation.mp4 (04_visuals). Pause on the loss frame and ask: was 0.58 good?"));
  sheet(S, "Forward pass in six frames", "4-36-forward-pass-animation-contact-sheet.png", "Six key frames of the forward-pass animation",
    nt("Six key frames of the video, for the PDF and for revision.",
       "1 inputs, 2 weights, 3 the sum into h₁, 4 the squash, 5 the sum into the output, 6 the loss.",
       "Ask a student to retell the forward pass from these six pictures only.",
       "Next slide: the same numbers on one page."));
  mathRows(S, "Forward pass by hand", [
    ["hidden 1", `z₁ = 0.5×0.8 − 0.3×0.6 + 0.1 = 0.32 → h₁ = ${f4(F.h1)}`, 16],
    ["hidden 2", `z₂ = 0.2×0.8 + 0.4×0.6 − 0.1 = 0.30 → h₂ = ${f4(F.h2)}`, 16],
    ["output", `z = 0.7×${f4(F.h1)} − 0.5×${f4(F.h2)} + 0.2 = ${f4(F.zo)}`, 16],
    ["ŷ and loss", `ŷ = σ(${f4(F.zo)}) = ${f4(F.yh)};  L = ½(1 − ${f4(F.yh)})² = ${f4(F.L)}`, 16, true]],
    nt("Each row is one neuron: weighted sum, then sigmoid.",
       "The hidden outputs h₁ and h₂ become the inputs of the output neuron.",
       `ŷ = ${f4(F.yh)}: the network says 58% rain. It rained, so the loss is ${f4(F.L)}.`,
       "Students: check h₂ = σ(0.30) on a calculator."),
    "How should each weight change?", { lw: 1.6 });
  cards(S, "The chain rule in one line", [["Rule", "Multiply slopes along a path."], ["For v₁", "∂L/∂ŷ·∂ŷ/∂z·∂z/∂v₁"],
    ["Like money", "₹ → $ → €"]],
    nt("∂L/∂v₁ (read 'partial L by v₁') = how much the loss changes when v₁ moves a tiny bit, all else fixed.",
       "The chain rule: if L depends on ŷ, ŷ on z, and z on v₁, multiply the three local slopes.",
       "Metaphor: rupees to dollars to euros. To go from rupees to euros, multiply the two exchange rates.",
       "Backpropagation is the chain rule applied from the loss back to every weight, reusing shared parts."),
    "Watch it flow back.", { headH: 0.55 });
  video(S, "Watch: backpropagation (93 s)", "4-36-backward-pass-animation.mp4", "anim-contact-4-36-backward-pass/frame-05.png",
    nt("Same network, same numbers. Play once, then go through the next three slides by hand.",
       "10 steps: start, output error, sigmoid slope, gradients of v₁ v₂ c, back to h₁, w₁ w₂ b₁, the h₂ side, update, forward again, repeat.",
       "Narrate the red arrows as 'blame flowing back'. Negative gradient: the weight should go up.",
       "File: 4-36-backward-pass-animation.mp4 (04_visuals). Pause on 'update' and ask why v₁ grew."));
  sheet(S, "Backpropagation in six frames", "4-36-backward-pass-animation-contact-sheet.png", "Six key frames of the backpropagation animation",
    nt("Six key frames: start, the output slope, the v gradients, back to h₁, the update, forward again.",
       "Every number in the frames matches the next slides and the Python output.",
       "Where 4-decimal working would round differently, the video shows ≈ and the exact value.",
       "Ask: in which frame does the chain rule first appear?"));
  mathRows(S, "Backward: the output weights", [
    ["error", `∂L/∂ŷ = ŷ − y = ${f4(Bk.dL_dyh)}`],
    ["slope", `∂ŷ/∂z = ŷ(1 − ŷ) = ${f4(Bk.dyh_dzo)}`],
    ["δ_out", `${f4(Bk.dL_dyh)} × ${f4(Bk.dyh_dzo)} = ${f4(Bk.d_out)}`],
    ["∂L/∂v₁", `δ_out × h₁ = ${f4(Bk.d_out)} × ${f4(F.h1)} = ${f4(G.v1)}`, 19, true]],
    nt("Start at the loss. L = ½(y − ŷ)², so its slope is ŷ − y = −0.4211: ŷ should go up.",
       "Pass through the sigmoid: its slope is ŷ(1 − ŷ). δ_out (delta out) = ∂L/∂z at the output.",
       `∂z/∂v₁ = h₁, the value that came in on that line. So ∂L/∂v₁ = ${f4(G.v1)}; likewise ∂L/∂v₂ = ${f4(G.v2)}, ∂L/∂c = ${f4(G.c)}.`,
       "This is the chain rule: three local slopes multiplied."),
    "Now one layer further back.", { lw: 1.6 });
  mathRows(S, "Backward: into the hidden layer", [
    ["δ₁", `δ_out × v₁ × h₁(1 − h₁) = ${f4(Bk.d_out)} × 0.7 × ${f4(Bk.dh1)} = ${f4(Bk.d1)}`, 15],
    ["∂L/∂w₁", `δ₁ × x₁ = ${f4(Bk.d1)} × 0.8 = ${f4(G.w1)}`, 17],
    ["δ₂", `δ_out × v₂ × h₂(1 − h₂) = ${f4(Bk.d_out)} × (−0.5) × ${f4(Bk.dh2)} ≈ ${f4(Bk.d2)}`, 15],
    ["∂L/∂w₃", `δ₂ × x₁ = ${f4(G.w3)}`, 17, true]],
    nt("The blame reaches h₁ through v₁: multiply by v₁, then by h₁'s own sigmoid slope h₁(1 − h₁).",
       `Then each input weight gets δ times its input: ∂L/∂w₁ = ${f4(G.w1)}, ∂L/∂w₂ = ${f4(G.w2)}, ∂L/∂b₁ = ${f4(G.b1)}.`,
       `For h₂, v₂ is negative, so δ₂ is positive: ∂L/∂w₃ = ${f4(G.w3)}, ∂L/∂w₄ = ${f4(G.w4)}, ∂L/∂b₂ = ${f4(G.b2)}.`,
       "'≈': with 4-decimal inputs the product rounds to 0.0126; the exact value is 0.0125. All checked numerically."),
    "Update all nine numbers.", { lw: 1.4 });
  table(S, "Update: new = old − α × gradient (α = 0.5)", [["weight", "old", "gradient", "new"],
    ...ws.map((k) => [sym[k], String(W[k]).replace("-", "−"), f4(G[k]), f4(NW[k])])],
    nt("α (alpha) = 0.5 is the step size (learning rate). Each weight moves against its gradient.",
       "Negative gradient → the weight goes up (v₁, c, w₁, w₂, b₁). Positive → it goes down (w₃, w₄, b₂).",
       `Run forward with the new weights: ŷ = ${f4(F2.yh)} (up from ${f4(F.yh)}), loss ${f4(F2.L)} (down ${L.drop_pct}%).`,
       "This is gradient descent from Lecture 10, with backprop supplying the gradients."),
    null, { rowH: 0.34, fs: 13, colW: [1.8, 2.2, 2.5, 2.5] });
  picture(S, "4-36-loss-steps.png", "Loss falls from 0.0887 to 0.0062 over 60 forward-backward-update steps",
    nt(`Step 0 to 1 is what we just did by hand: ${f4(F.L)} → ${f4(F2.L)}.`,
       `Repeat 60 times and the loss falls to ${L.losses[L.losses.length - 1]}: ŷ is close to 1.`,
       "Real training does this over thousands of examples, not one rainy day.",
       "That is training: forward, backward, update, repeat."));
  codeSlide(S, "Forward and backward pass in NumPy", L.py,
    nt("W @ x is all hidden sums at once; sig squashes them. That line is the forward pass of the hidden layer.",
       "d_out and d_h are the δ values from the slides; np.outer(d_h, x) gives all four hidden-weight gradients.",
       `Output: pass 1 loss ${f4(F.L)}, pass 2 loss ${f4(F2.L)}: the same as our hand working.`,
       "Try in class: alpha = 5. Does the loss still fall?"));
  picture(S, "4-36-fail.png", `Step size 5: loss stuck, ${pct(V2.l36_fail["5.0"].acc)} right; step size 1: ${pct(V2.l36_fail["1.0"].acc)}`,
    nt("It fails here: the same network (one hidden layer of 32) on the real 8×8 digits, plain update w ← w − α × gradient, 30 passes.",
       `α = 5: every step jumps over the valley; the loss stays near 2.3 and test accuracy is ${pct(V2.l36_fail["5.0"].acc)}, a random guess.`,
       `Use this instead: a smaller step, α = 1: ${pct(V2.l36_fail["1.0"].acc)}. Too small (α = 0.1) is slow: ${pct(V2.l36_fail["0.1"].acc)} after 30 passes.`,
       "Other failures: vanishing slopes in deep sigmoid nets; a flat region or poor local minimum. Lecture 37 adds Adam, which picks a step per weight."));
  bridge(S, "Lecture 37: Loss functions and optimisers", "Today: MSE loss and one plain step. Next: losses for classes, Adam, dropout, batch norm.",
    nt("Today we used MSE loss and a fixed step size α. That works, but not always well.",
       "Next time: cross-entropy loss for classes, the Adam optimiser, dropout and batch norm.",
       "We compare SGD and Adam on the digits with real training curves.",
       "Homework: redo the update table with α = 0.1."));
  threeThings(S, [["Forward", "Sum, squash, to the loss."], ["Backward", "Chain rule: multiply slopes."],
    ["Update", "w ← w − α · ∂L/∂w"]],
    nt("Ask three students to say one each.",
       "1: forward pass: each layer computes weighted sums and squashes, up to the loss.",
       "2: backward pass: start at the loss and multiply local slopes back to each weight.",
       "3: update every weight against its gradient with step size α; repeat."));
  mcqR(S, 1, "z = 0. What is σ(z) = 1 / (1 + e^−z)?", ["0", "1", "0.25", "0.5"], 3,
    nt("Answer: D. e⁰ = 1, so σ(0) = 1 ÷ 2 = 0.5.",
       "A and B are the limits for very negative and very positive z.",
       "C is the sigmoid's SLOPE at 0, not its value.",
       "This was the homework from Lecture 34."));
  mcqR(S, 2, "∂L/∂ŷ = −0.4, ∂ŷ/∂z = 0.25, ∂z/∂v = 0.5. Then ∂L/∂v = ?", ["−0.05", "−0.15", "0.05", "−0.4"], 0,
    nt("Answer: A. Chain rule: multiply: (−0.4)(0.25)(0.5) = −0.05.",
       "B adds instead of multiplying.",
       "C drops the minus sign.",
       "D uses only the first slope."));
  mcqR(S, 3, "A weight's gradient is −0.02 and α = 0.5. The weight…", ["goes down by 0.01", "goes up by 0.01", "stays", "goes up by 0.02"], 1,
    nt("Answer: B. new = old − 0.5 × (−0.02) = old + 0.01.",
       "A forgets that minus a negative is plus.",
       "C: only a zero gradient leaves a weight unchanged.",
       "D forgets to multiply by α."));
  readMore(S, [["Main", BOOKS.goodfellow + ", Sec. 6.5"], ["Also", BOOKS.bishop + ", Sec. 5.3"], ["Practice", BOOKS.geron + ", Ch. 10"]],
    `Rain network: ${OWN.toLowerCase()} ${WM}`,
    nt("Goodfellow 6.5 derives back-propagation with computational graphs.",
       "Bishop 5.3 gives error backpropagation with the δ notation used today.",
       "Géron Chapter 10 explains backpropagation in words before Keras code.",
       "Both animations, their number files and scripts are in the course materials (04_visuals)."));
}
// =====================================================================
// LECTURE 37: Loss functions, SGD vs Adam, dropout, batch norm (ILO 4.8)
// =====================================================================
function lecture37() {
  const S = "Lecture 37 · Loss, optimisers", L = N.L37, E = L.loss_ex, O = L.opt, BN = L.bn, DR = L.drop;
  E.forEach((e) => { near(e.ce, -Math.log(e.yh), 1e-4); near(e.mse, 0.5 * (1 - e.yh) ** 2, 1e-4); });
  const mu = BN.x.reduce((a, b) => a + b) / 4, sd = Math.sqrt(BN.x.reduce((a, v) => a + (v - mu) ** 2, 0) / 4);
  near(mu, 5); near(sd, BN.sd, 1e-3);
  BN.x.forEach((v, i) => near(Math.round((v - mu) / sd * 100) / 100, BN.out[i], 1e-9));
  DR.h.forEach((h, i) => near(Math.round(h * DR.mask[i] / (1 - DR.p) * 100) / 100, DR.out[i], 1e-9));
  const sgdL = O.sgd.curve[O.sgd.curve.length - 1], adamL = O.adam.curve[O.adam.curve.length - 1];
  const G = V2.gd3, LE = V2.l37_lve, W = V2.l37_fail, th1 = (v) => v.toLocaleString("en-IN", { maximumFractionDigits: 0 });
  assert(G.batch.updates === 30 && G.mini.updates === 90 && G.sgd.updates === 180 && G.batch.first.t[0] === 3.39);

  titleSlide(S, "Training better: losses, optimisers, dropout, batch norm", 37,
    nt("Lecture 36 trained a tiny network with MSE loss and a fixed step. Today we train better.",
       "Four tools: cross-entropy loss, the Adam optimiser, dropout, and batch normalisation.",
       "Real curves from a small network on the 8×8 handwritten digits (scikit-learn).",
       "Small hand examples for each tool, with example numbers."));
  hook(S, "Walking down Tiger Hill in the fog", "small steps", "feel the slope underfoot, step downhill",
    [["slope"], ["step size α"], ["smarter steps", "hot"]], "Training is the same walk: feel the slope, take a step.",
    nt("Picture walking down from Tiger Hill, Darjeeling, before sunrise, in thick fog.",
       "You cannot see the valley. You feel which way the ground slopes and take a small step downhill.",
       "Too big a step and you may slip past the path; too small and you never reach the bottom.",
       "That is gradient descent. Today: a better 'height' to measure (loss) and smarter steps (Adam)."),
    "Today: a better loss, smarter steps.");
  trans(S, "From backprop to better training", "Last time (Lecture 36)", "Backprop gave every gradient.",
    "Today (Lecture 37)", "Better loss, steps, and less memorising.",
    nt("Lecture 36: forward pass, loss, backward pass, update with a fixed α.",
       "Three questions remain. Which loss? How big a step? How do we stop the network memorising?",
       "Answers: cross-entropy for classes, Adam for steps, dropout and batch norm for steadier training.",
       "All four are standard in every deep learning library."),
    "Why these tools?");
  cards(S, "Why these tools", [["Right loss", "Classes need cross-entropy."], ["Faster", "Adam adapts steps."],
    ["Less memorising", "Dropout; batch norm."]],
    nt("The loss decides what 'wrong' means. A poor choice gives weak gradients.",
       "The optimiser decides how to step. Adam reached a low loss far faster than plain SGD on our digits.",
       "Dropout fights overfitting; batch norm keeps each layer's inputs at a steady scale.",
       "Overfitting = memorising the training set (Lecture 5)."),
    "The definition.", { num: true, hot: 0 });
  definition(S, "A loss function, defined",
    "A loss function turns one prediction into one number: how wrong.",
    "Input", "y = 1, ŷ = 0.1", "−ln ŷ", "Output", `loss ${E[2].ce.toFixed(3)} (MSE: ${E[2].mse})`,
    nt("Definition with one input and one output. Input: the truth y = 1 and the network's chance ŷ = 0.1.",
       `Method: cross-entropy, −ln ŷ. Output: ${E[2].ce.toFixed(3)}. MSE would give only ${E[2].mse}.`,
       "Training lowers the average loss over all training examples.",
       "ln is the natural log; −ln ŷ is large when ŷ is near 0."));
  outcomes(S, ["Choose a loss", "MSE for numbers, cross-entropy for classes."], ["Compare training tools", "SGD, Adam, dropout, batch norm."], "4.8", "CO4");
  unitMap(S, MAP, 7, nt("Eighth bubble: losses and optimisers.",
    "Lecture 36 showed how a network learns; today, how to make it learn well.",
    "Lecture 38 looks inside: what the hidden layers learn.",
    "Lecture 39 puts it all into one Python program."), "Today: train better.");
  picture(S, "4-37-loss-compare.png", "Cross-entropy grows sharply as the predicted chance of the true class falls; MSE stays small",
    nt("Two common losses. MSE, ½(y − ŷ)²: for numbers (Lecture 36). Cross-entropy, −ln ŷ: for classes; ŷ = the chance given to the TRUE class. True label y = 1 here.",
       `At ŷ = 0.9 both losses are small. At ŷ = 0.1, cross-entropy is ${E[2].ce.toFixed(3)} but MSE only ${E[2].mse}.`,
       "A sure-but-wrong answer gets a strong push from cross-entropy and a weak push from MSE.",
       "That is why classifiers use cross-entropy."));
  mathRows(S, "Cross-entropy by hand (true y = 1)", [
    ["ŷ = 0.9", `−ln 0.9 = ${E[0].ce.toFixed(4)}`],
    ["ŷ = 0.5", `−ln 0.5 = ${E[1].ce.toFixed(4)}`],
    ["ŷ = 0.1", `−ln 0.1 = ${E[2].ce.toFixed(4)}`, 22, true]],
    nt("Use the ln key on a calculator.",
       "Almost right (0.9): tiny loss. Unsure (0.5): medium loss. Sure and wrong (0.1): big loss.",
       "With 10 classes (digits), ŷ is the chance given to the true digit; the other 9 chances do not enter directly.",
       "Students: what is the loss if ŷ = 1? (0.)"),
    "Loss is not the same as error.", { foot: "Sure and wrong costs the most." });
  picture(S, "4-37-loss-vs-error.png", `Training loss keeps falling (${LE.train_loss[49]} to ${LE.train_loss[149]}) while the test error stays near ${(LE.test_err[49] * 100).toFixed(0)}%`,
    nt(`Loss vs error, again (Lectures 9 and 11). Real digits: a network trained on only ${LE.n_train} images for 150 passes.`,
       "LOSS: the smooth number training makes small (cross-entropy on the training images). ERROR: the share of NEW images it gets wrong.",
       `From pass 50 to 150 the loss fell from ${LE.train_loss[49]} to ${LE.train_loss[149]}, but the test error stayed ${(LE.test_err[49] * 100).toFixed(1)}% → ${(LE.test_err[149] * 100).toFixed(1)}%.`,
       "Lesson: a lower training loss does not mean fewer mistakes on new data. Always watch the test error (Lecture 5)."));
  cards(S, "Optimisers: how to step", [["SGD", "w ← w − α·g"], ["Momentum", "Keep part of the last step."],
    ["Adam", "Own step size per weight."]],
    nt("g = the gradient from backprop. SGD (stochastic gradient descent): one example per step; libraries use small mini-batches and still call it SGD.",
       "Momentum keeps part of the previous step, like a ball rolling downhill: smoother progress.",
       "Adam (Kingma and Ba, 2015) keeps running averages of each weight's gradients and scales its step.",
       "Adam is the usual default today. First: how many examples go into ONE step? Watch."),
    "Batch, stochastic or mini-batch?");
  video(S, "Watch: batch, stochastic, mini-batch (93 s)", "4-37-gd-three-types-animation.mp4", "4-37-gd-three-types-animation-cover.png",
    nt("A 93-second animation, no sound: you narrate. The same six real patients and the same cost bowl as Lecture 10.",
       `Batch: all 6 patients per step, 1 step per pass. Stochastic: 1 patient per step, 6 steps per pass. Mini-batch: 2 per step, 3 steps per pass.`,
       `Same start, same α = ${G.alpha}, 30 passes. Cost after 30 passes: batch ${th1(G.batch.end_cost)}, mini-batch ${th1(G.mini.end_cost)}, stochastic ${th1(G.sgd.end_cost)}.`,
       "Point at the paths: batch smooth, stochastic zig-zag, mini-batch in between.",
       "File: 4-37-gd-three-types-animation.mp4 (04_visuals). Lecture 40 recalls it for data streams."));
  sheet(S, "Three kinds of gradient descent in six frames", "4-37-gd-three-types-animation-contact-sheet.png", "Six key frames of the gradient descent animation",
    nt("Six key frames of the video, for the PDF and for revision.",
       "1 the first batch step by hand, 2 the batch walk, 3 the stochastic walk, 4 the mini-batch walk.",
       "5 all three on one bowl, 6 the trade-off table.",
       "Ask: which path would you trust with one million patients and little memory? (Mini-batch.)"));
  table(S, "Batch vs mini-batch vs stochastic", [
    ["", "batch", "mini-batch", "stochastic"],
    ["patients per step", "all 6", "2", "1"],
    ["updates per pass", "1", "3", "6"],
    ["first step (θ₀, θ₁)", ...["batch", "mini", "sgd"].map((k) => G[k].first.t.map((v) => v.toFixed(2).replace("-", "−")).join(", "))],
    ["cost after 30 passes", th1(G.batch.end_cost), th1(G.mini.end_cost), th1(G.sgd.end_cost)],
    ["path", "smooth", "a little noisy", "zig-zag"]],
    nt(`Same start (0, 0), same α = ${G.alpha}. Only the number of patients in each step changes.`,
       `First stochastic step by hand: patient BMI 29.0, y = 170, error −170; slopes −340 and −510; so θ = (3.40, 5.10).`,
       `After 30 passes the cost is ${th1(G.batch.end_cost)}, ${th1(G.mini.end_cost)} and ${th1(G.sgd.end_cost)}; the bottom of the bowl is ${G.J_ne}.`,
       "Trade-off: batch is smooth but slow per pass; stochastic is fast but noisy; mini-batch (often 32 to 256 examples) is the usual choice."),
    "Adam in plain words.", { colW: [2.6, 2.1, 2.2, 2.1] });
  mathRows(S, "Adam in plain words", [
    ["m", "running average of g (the direction)"],
    ["v", "running average of g² (the size)"],
    ["step", "w ← w − α · m ÷ (√v + ε)", 20, true],
    ["effect", "big, jumpy gradients → smaller steps"]],
    nt("m remembers the usual direction; v remembers how big the gradients usually are.",
       "Dividing by √v gives every weight its own step size: weights with huge gradients step carefully.",
       "ε here is a tiny number (10⁻⁸) to avoid dividing by 0. Not the ε of Lecture 30.",
       "Simplified: real Adam also corrects m and v in the first steps (bias correction)."),
    "SGD vs Adam on real data.");
  picture(S, "4-37-sgd-adam.png", "Adam's training loss falls to 0.045 in 30 passes while plain SGD reaches only 1.879",
    nt("Same network (32 hidden neurons), same step size 0.01, same 30 passes over the digits.",
       `Plain SGD: loss ${sgdL.toFixed(3)}, test accuracy ${pct(O.sgd.acc)}. Adam: loss ${adamL.toFixed(3)}, test accuracy ${pct(O.adam.acc)}.`,
       "SGD is not wrong; it is slow with this step size. More passes or a bigger α would help it.",
       "Adam's per-weight step sizes make it much less sensitive to the choice of α."));
  picture(S, "4-37-dropout.png", "Dropout switches off two of six hidden values and doubles the kept ones",
    nt("Dropout (Srivastava et al., 2014): during training, switch off each hidden neuron with chance p.",
       `Here p = ${DR.p}: values 0.2 and 0.7 are switched off; kept values are divided by 1 − p = 0.5, so 0.6 becomes 1.2.`,
       "Dividing keeps the total about the same on average. A new random pattern is drawn every step.",
       "Why it helps: no neuron can rely on one partner, so the network cannot simply memorise. At test time, nothing is dropped."));
  mathRows(S, "Batch norm by hand: one neuron, batch of 4", [
    ["values", BN.x.join(", ")],
    ["mean, sd", `μ = ${BN.mean},  sd = √${BN.var} = ${BN.sd}`],
    ["normalise", `(x − μ) ÷ sd = ${BN.out.map((v) => String(v).replace("-", "−")).join(", ")}`, 18, true],
    ["then", "× γ + β  (two learned numbers)"]],
    nt("Batch normalisation (Ioffe and Szegedy, 2015): for each neuron, standardise its values over the batch.",
       `Example numbers: values 2, 4, 6, 8. Mean μ (mu) = ${BN.mean}, variance ${BN.var}, sd ${BN.sd}.`,
       "Subtract the mean, divide by the sd: the values now have mean 0 and sd 1.",
       "γ (gamma) and β (beta) are learned, so the network can rescale if it needs to."),
    "Why batch norm helps.", { lw: 1.9 });
  cards(S, "Why batch norm helps", [["Steady inputs", "Each layer sees one scale."], ["Faster", "Larger α works."],
    ["At test time", "Uses running averages."]],
    nt("Without it, every update changes the scale of the next layer's inputs; layers keep chasing a moving target.",
       "With steady scales, training is faster and a larger step size is safe.",
       "At test time there may be one example, not a batch, so it uses averages saved during training.",
       "It also eases the vanishing-gradient problem from Lecture 35."),
    "In Python.");
  codeSlide(S, "SGD vs Adam in Python", L.py,
    nt("solver='sgd' with momentum=0.0 is plain SGD; solver='adam' is Adam. Same step size, 0.01.",
       "max_iter=30: 30 passes over the training data. scikit-learn warns that it has not converged; the warning is hidden.",
       `Output: SGD loss ${sgdL.toFixed(3)} and accuracy ${O.sgd.acc}; Adam loss ${adamL.toFixed(3)} and accuracy ${O.adam.acc}.`,
       "Try in class: learning_rate_init=0.1 for SGD. Does it catch up?"));
  picture(S, "4-37-fail.png", `MSE on digit classes: ${pct(W.mse[4])} after 200 steps; cross-entropy: ${pct(W.ce[4])}`,
    nt("It fails here: the 8×8 digits, a softmax output (no hidden layer), same start, same step 0.5. Only the loss differs.",
       `MSE as the loss: ${pct(W.mse[4])} after 200 steps, and it even dips on the way. A sure-and-wrong answer gets only a weak push.`,
       `Use this instead: cross-entropy: ${pct(W.ce[0])} after only 10 steps, ${pct(W.ce[4])} after 200.`,
       "Other ways to hurt: dropout left on at test time; tiny batches make batch norm noisy; Adam can overfit faster, so watch the test error."));
  bridge(S, "Lecture 38: Representation learning", "Hidden layers learn their own features. Next: embeddings, autoencoders, transfer.",
    nt("We now train networks well. But what do the hidden layers actually learn?",
       "Next time: embeddings (items as short vectors), autoencoders (squeeze and rebuild), and transfer learning.",
       "We squeeze each 64-pixel digit into just 2 numbers and look at the map.",
       "Homework: −ln 0.25 = ?"));
  threeThings(S, [["Cross-entropy", "For classes. Loss ≠ test error."], ["All, a few, or one", "Batch, mini-batch, SGD."],
    ["Adam, dropout, BN", "Faster; less memorising."]],
    nt("Ask three students to say one each.",
       "1: use cross-entropy for classes; it punishes confident mistakes hard. A falling training loss does not promise fewer test errors.",
       "2: batch uses all examples per step (smooth, slow), stochastic one (fast, noisy), mini-batch a few (the usual choice).",
       "3: Adam adapts each weight's step size; dropout switches off random neurons in training; batch norm standardises each layer's inputs."));
  mcqR(S, 1, "True y = 1, ŷ = 0.5. Cross-entropy −ln ŷ is about…", ["0.125", "0.5", "1.0", "0.693"], 3,
    nt("Answer: D. −ln 0.5 = ln 2 ≈ 0.693.",
       "A is the MSE, ½(1 − 0.5)².",
       "B copies ŷ.",
       "C would be the loss at ŷ ≈ 0.37."));
  mcqR(S, 2, "Dropout with p = 0.5 keeps a value of 0.4. In training it becomes…", ["0.8", "0.4", "0.2", "0"], 0,
    nt("Answer: A. Kept values are divided by 1 − p = 0.5: 0.4 ÷ 0.5 = 0.8.",
       "B forgets the scaling.",
       "C multiplies by p instead of dividing.",
       "D is what happens to a dropped value, not a kept one."));
  mcqR(S, 3, "Six patients, mini-batches of 2. How many updates in one pass?", ["1", "3", "6", "2"], 1,
    nt("Answer: B. 6 patients ÷ 2 per step = 3 updates per pass.",
       "A is batch gradient descent: all 6 patients, 1 update per pass.",
       "C is stochastic gradient descent: 1 patient per step, 6 updates.",
       "D is the batch size, not the number of updates."));
  readMore(S, [["Main", BOOKS.goodfellow + ", Ch. 7.12, 8.5, 8.7"], ["Practice", BOOKS.geron + ", Ch. 11"], ["Also", BOOKS.bishop + ", Sec. 5.2"]],
    `${DATA.digits}. ${DATA.diabetes} (six patients, video). Loss, dropout and batch-norm tables: ${OWN.toLowerCase()} ${WM}`,
    nt("Goodfellow 7.12 dropout; 8.5 adaptive steps including Adam; 8.7 batch normalisation.",
       "Géron Chapter 11 trains deep networks with all four tools in Keras.",
       "Bishop 5.2 covers error functions (losses) for networks.",
       "Papers named today: Kingma and Ba (2015), Srivastava et al. (2014), Ioffe and Szegedy (2015)."));
}

// =====================================================================
// LECTURE 38: Representation learning: embeddings, autoencoders, transfer learning (ILO 4.9)
// =====================================================================
function lecture38() {
  const S = "Lecture 38 · Representations", L = N.L38, A = L.ae, T = L.transfer, E = L.emb;
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1];
  const hs = dot(E.vec[0], E.vec[1]), hb = dot(E.vec[0], E.vec[2]);
  near(hs, 0.78, 1e-9); near(hb, 0.17, 1e-9);
  assert(A.knn > A.pca_knn && A.err < A.pca_err);
  assert(T["3"].reuse < T["3"].raw);

  titleSlide(S, "Representation learning: features the network learns", 38,
    nt("Lectures 35 to 37 built and trained networks. Today we look inside them.",
       "Hidden layers turn raw inputs into new numbers: learned features, or representations.",
       "Three ideas: embeddings, autoencoders, and transfer learning.",
       "Data: the 8×8 handwritten digits; small example vectors for embeddings."));
  hook(S, "Food apps suggest dishes like the ones you order", "like this?", "each dish stored as a short list of numbers",
    [["biryani"], ["haleem"], ["rosogolla", "hot"]], "Close numbers mean similar dishes. The numbers are learned.",
    nt("Order biryani on a food app and it may suggest haleem next, not rosogolla. How does it know?",
       "One common way: store each dish as a short list of numbers learned from what people order together.",
       "Dishes ordered by the same kinds of people end up with close numbers.",
       "That list of numbers is an embedding. Nobody types it in; it is learned."),
    "Today: learned numbers.");
  trans(S, "From training to looking inside", "Last time (Lecture 37)", "Loss, Adam, dropout, batch norm.",
    "Today (Lecture 38)", "What the hidden layers learned.",
    nt("Lecture 37: we can now train a network well.",
       "A trained hidden layer turns each input into new numbers. Those numbers are useful on their own.",
       "Today: what they look like, how to learn them without labels, and how to reuse them.",
       "This idea connects to PCA (Lectures 25 and 26): both squeeze many numbers into few."),
    "Why representations?");
  cards(S, "Why representation learning", [["No hand features", "The net finds them."], ["Reuse", "Help new tasks."],
    ["Compress", "64 pixels → 2 numbers."]],
    nt("Hand-made features (Lecture 7 onwards) take expert time and miss things.",
       "Learned features from one task often help another: that is transfer learning.",
       "They can also compress: today 64 pixel values become 2 numbers.",
       "Formal name: representation learning (Goodfellow, Chapter 15)."),
    "The definition.", { num: true, hot: 0 });
  definition(S, "Representation learning, defined",
    "The model learns its own useful features from raw data.",
    "Input", "8×8 digit: 64 pixels", "Autoencoder encoder", "Output", `2 numbers: (${A.first[0]}, ${A.first[1]})`,
    nt("Definition with one input and one output. Input: one handwritten digit, 64 pixel values from 0 to 1.",
       `Method: the encoder half of an autoencoder. Output: two numbers, (${A.first[0]}, ${A.first[1]}).`,
       "Those two numbers are a representation: a short description the network learned.",
       "We will see that similar digits get similar pairs of numbers."));
  outcomes(S, ["Explain learned features", "Embeddings, autoencoders."], ["Explain transfer learning", "Reuse a trained network."], "4.9", "CO4");
  unitMap(S, MAP, 8, nt("Ninth bubble: representations.",
    "Next lecture, the last of Unit 4: a full network in Python and the unit wrap-up.",
    "Today's autoencoder is also an MLP, trained with Adam and backprop.",
    "Only the target is new: the input itself."), "Today: learned features.");
  picture(S, "4-38-embeddings.png", "Toy 2-number embeddings: Howrah and Sealdah close, biryani and rosogolla close",
    nt("Intuition first, with example numbers. Each word gets 2 numbers.",
       "The two stations sit together; the two foods sit together.",
       "Here we named the axes ('place', 'food') to read the picture. In a real model the numbers have no names.",
       "Real embeddings use 100 to 1,000 numbers, learned by a network."));
  cards(S, "Embeddings in real systems", [["Words", "Similar words, close vectors."], ["Products", "Similar items, close."],
    ["Users", "Similar tastes, close."]],
    nt("Words: word2vec (Mikolov et al., 2013) learned word vectors from which words appear together.",
       "Products: shops place items bought together close to each other.",
       "Users: people with similar tastes get similar vectors, for recommendations.",
       "In each case, closeness can be measured with a dot product. Next slide."),
    "Measure closeness.");
  mathRows(S, "Closeness by numbers (example vectors)", [
    ["Howrah · Sealdah", `0.9×0.85 + 0.1×0.15 = ${hs.toFixed(2)}`],
    ["Howrah · biryani", `0.9×0.1 + 0.1×0.8 = ${hb.toFixed(2)}`],
    ["bigger", "more similar (dot product)", 20, true]],
    nt("Dot product: multiply matching numbers and add.",
       `Howrah and Sealdah: ${hs.toFixed(2)}, high. Howrah and biryani: ${hb.toFixed(2)}, low.`,
       "Real systems often divide by the lengths first (cosine similarity), so long vectors do not win unfairly.",
       "Students: compute biryani · rosogolla (0.1×0.15 + 0.8×0.95 = 0.775)."),
    "Learning features with no labels.", { lw: 2.6 });
  picture(S, "4-38-autoencoder.png", "Autoencoder squeezes a 64-pixel digit into 2 numbers and rebuilds it",
    nt("An autoencoder is an MLP trained to output its own input.",
       "The encoder squeezes 64 → 32 → 2. The 2-number layer is the bottleneck: the code.",
       "The decoder rebuilds 2 → 32 → 64. Loss = how different the rebuilt digit is from the input.",
       `No labels needed. Rebuild error on test digits: ${A.err} (mean squared).`));
  cards(S, "Autoencoder: three parts", [["Encoder", "Squeeze: 64 → 2."], ["Bottleneck", "The code."],
    ["Decoder", "Rebuild: 2 → 64."]],
    nt("Encoder: the first half; it learns which few numbers capture a digit.",
       "Bottleneck: so narrow that the network cannot copy; it must summarise.",
       "Decoder: the second half; it learns to draw a digit from its code.",
       "After training we usually keep the encoder and use its code as features."),
    "What do the codes look like?", { num: true, hot: 1 });
  picture(S, "4-38-codes.png", "2-number codes of 540 test digits form groups by digit",
    nt("Each small digit is one test image placed at its 2-number code. The big circled digits mark group centres.",
       "Zeros, sixes and fours form clear groups; some digits, like 1 and 8, overlap.",
       "The autoencoder never saw a label. The groups appeared from copying alone.",
       `KNN on the 2 numbers: ${pct(A.knn)} right. PCA to 2 numbers: ${pct(A.pca_knn)}.`));
  table(S, "Autoencoder vs PCA, both down to 2 numbers", [["Method", "Rebuild error", "KNN on 2 numbers"],
    ["Autoencoder (tanh, 64-32-2-32-64)", String(A.err), pct(A.knn)], ["PCA (Lectures 25–26)", String(A.pca_err), pct(A.pca_knn)]],
    nt("PCA is the linear way to squeeze (Lecture 25): it keeps the 2 directions of largest spread.",
       `The autoencoder's curved squeeze rebuilds better (${A.err} vs ${A.pca_err}) and separates digits better.`,
       "KNN (Lecture 15) with k = 5, trained on the codes of the training digits.",
       "Lower rebuild error is better; higher KNN accuracy is better."),
    "Reuse a whole trained network.", { colW: [4.0, 2.5, 2.5] });
  cards(S, "Transfer learning", [["Train big", "Big, varied data."], ["Keep layers", "Its learned features."],
    ["Fine-tune", "Small new part."]],
    nt("Step 1: someone trains a large network on a huge data set (for images, ImageNet: over a million photos).",
       "Step 2: keep its layers; they already detect edges, textures and shapes.",
       "Step 3: add a small new output part and train it on your small data set (fine-tuning).",
       "You need far fewer labels than training from scratch."),
    "Where this is used today.", { num: true, hot: 2 });
  cards(S, "Where this is used today", [["ImageNet models", "ResNet (2016), reused widely."], ["BERT (2019)", "One text model, many tasks."],
    ["Search", "Google: BERT in Search, 2019."]],
    nt("ResNet (He et al., 2016) was trained on ImageNet; its layers are reused for medical scans, crops, satellite photos.",
       "BERT (Devlin et al., 2019) learned word representations from a huge amount of text; it is fine-tuned for many language tasks.",
       "Google announced in October 2019 that it uses BERT to understand search queries.",
       "We only name these here; building them needs far more computing than our lab."));
  codeSlide(S, "An autoencoder on the digits, in Python", L.py,
    nt("MLPRegressor(hidden_layer_sizes=(32, 2, 32)) is the autoencoder. fit(Xtr, Xtr): the input is also the target.",
       "The two lines with np.tanh run only the encoder half by hand, to read the 2-number code.",
       `Output: first test digit → (${A.first[0]}, ${A.first[1]}); rebuild error ${A.err}.`,
       "Try in class: a bottleneck of 8. Is the rebuild error lower?"));
  picture(S, "4-38-fail.png", "It fails here: reused features from a tiny net lost to raw pixels on digits 5-9; use raw pixels instead",
    nt("It fails here, on purpose. We trained a small net on digits 0 to 4, then reused its hidden layer for digits 5 to 9.",
       `With 3 labels per digit: reused features ${pct(T["3"].reuse)}; use this instead: raw pixels + logistic regression, ${pct(T["3"].raw)}.`,
       "Why: the source net was tiny, saw only 5 kinds of digit, and raw 8×8 pixels are already easy.",
       "Transfer pays when the source network is big and its data varied (ImageNet, BERT)."));
  bridge(S, "Lecture 39: A neural network in Python", "We built every piece. Next: train a full digit reader, read its mistakes, wrap up Unit 4.",
    nt("Lectures 35 to 38: neuron, backprop, training tools, learned features.",
       "Next time: one Python program that trains a digit reader end to end.",
       "We read its mistakes, compare network sizes, and wrap up the whole of Unit 4.",
       "Homework: in Python, count the weights of a 64-64-10 network."));
  threeThings(S, [["Embedding", "Item → short vector."], ["Autoencoder", "Squeeze, then rebuild."], ["Transfer", "Reuse a big net."]],
    nt("Ask three students to say one each.",
       "1: an embedding is a learned short vector; close vectors mean similar items.",
       "2: an autoencoder is trained to copy its input through a narrow bottleneck; the code is a learned feature.",
       "3: transfer learning reuses a network trained on big, varied data; it can fail when the source is small."));
  mcqR(S, 1, "An autoencoder is trained to output…", ["its own input", "the class label", "random noise", "the next word"], 0,
    nt("Answer: A. The target is the input; the loss is the rebuild error.",
       "B: that is ordinary classification.",
       "C: noise is not a target.",
       "D: that is a language model, a different task."));
  mcqR(S, 2, "a = (1, 0), b = (0.9, 0.1), c = (0, 1). By dot product, which is most similar to a?", ["c", "b and c equally", "b", "neither"], 2,
    nt("Answer: C. a·b = 0.9; a·c = 0.",
       "A: a·c = 0, the least similar.",
       "B: the two dot products differ.",
       "D: b is clearly close to a."));
  mcqR(S, 3, "Transfer learning helps most when the source data is…", ["tiny", "big and varied", "the test set", "unlabelled noise"], 1,
    nt("Answer: B. Big, varied source data teaches general features worth reusing.",
       "A: today's failure case used a tiny source and lost.",
       "C: training on the test set is cheating.",
       "D: noise teaches nothing useful."));
  readMore(S, [["Main", BOOKS.goodfellow + ", Ch. 14, 15"], ["Practice", BOOKS.geron + ", Ch. 14, 17"], ["Course", BOOKS.chopra]],
    `${DATA.digits}. Embedding vectors: ${OWN.toLowerCase()} Named only: ImageNet, ResNet, BERT, word2vec.`,
    nt("Goodfellow Chapter 14 autoencoders; Chapter 15 representation learning and transfer.",
       "Géron Chapter 14 shows transfer learning with pretrained image models; Chapter 17 autoencoders.",
       "Papers named: He et al. (2016) ResNet; Devlin et al. (2019) BERT; Mikolov et al. (2013) word2vec.",
       "The autoencoder and transfer test scripts are in the course materials."));
}

// =====================================================================
// LECTURE 39: Python neural network (plan: Keras on MNIST); Unit 4 wrap-up (ILO 4.10)
// =====================================================================
function lecture39() {
  const S = "Lecture 39 · NN in Python", L = N.L39, Nt = L.net, sw = L.sweep;
  assert(Nt.weights === 64 * 64 + 64 + 64 * 10 + 10 && Nt.weights === 4810);
  assert(Nt.n_all - Nt.n_test === 1257);
  near(Nt.wrong / Nt.n_test, 1 - Nt.acc, 0.001);
  const K = N;

  titleSlide(S, "A neural network in Python, and Unit 4 wrap-up", 39,
    nt("The last lecture of Unit 4. First half: one complete neural network in Python. Second half: the whole unit.",
       "The session plan asks for Keras on MNIST. TensorFlow is not installed here and MNIST needs a download.",
       "So we use scikit-learn's MLPClassifier on its bundled 8×8 digits; the Keras version is shown as text only.",
       "The ideas are the same: layers, ReLU, Adam, cross-entropy, train and test."));
  hook(S, "Your phone reads the digits you write", pct(Nt.acc), `of ${Nt.n_test} handwritten test digits read right today`,
    [["write"], ["read"], ["check", "hot"]], "Today we build it end to end, in 14 lines.",
    nt("Many phone keyboards let you write a digit with your finger and turn it into text.",
       `Today's network reads ${pct(Nt.acc)} of ${Nt.n_test} handwritten digits it has never seen.`,
       "It is small and simple, but it has every part of a real deep learning system.",
       "The digits: 8×8 pixel images from UCI, bundled with scikit-learn."),
    "Today: build, train, check.");
  trans(S, "From pieces to a whole program", "Last time (Lecture 38)", "Learned features; transfer.",
    "Today (Lecture 39)", "One full network; then Unit 4.",
    nt("Lectures 35 to 38 built every piece separately.",
       "Today they come together: data, layers, activation, loss, optimiser, training, testing.",
       "Then we look back over all ten lectures of Unit 4.",
       "Unit 5 starts next: scalable machine learning and evaluation."),
    "Why a full program?");
  cards(S, "Why a full program", [["Real code", "What practice looks like."], ["Read mistakes", "Where nets fail."],
    ["Wrap up", "Connect L30 to L38."]],
    nt("In practice a network is a few lines of library code; the ideas are the real work.",
       "Reading the mistakes teaches more than the accuracy number.",
       "The wrap-up links theory (PAC, VC, bias–variance), time series and networks.",
       "Students should leave able to run and change this program."),
    "The definition.", { num: true, hot: 0 });
  definition(S, "Training a network, defined",
    "Training = forward, loss, backprop, update, repeated over the data many times.",
    "Input", `${th(Nt.n_all - Nt.n_test)} training digits`, "MLP 64-64-10, Adam", "Output", `${pct(Nt.acc)} right on ${Nt.n_test} new digits`,
    nt(`Definition with one input and one output. Input: ${th(Nt.n_all - Nt.n_test)} labelled training digits, 64 pixels each.`,
       "Method: an MLP with one hidden layer of 64 ReLU neurons and 10 outputs, trained with Adam and cross-entropy.",
       `Output: a digit reader that gets ${pct(Nt.acc)} of ${Nt.n_test} unseen test digits right.`,
       "Every step inside is from Lectures 35 to 37."));
  outcomes(S, ["Train an MLP in Python", "scikit-learn MLPClassifier."], ["Connect Unit 4", "Theory, time series, networks."], "4.10", "CO4");
  unitMap(S, MAP, 9, nt("Last bubble of Unit 4.",
    "Today: the network in Python, then the whole unit on one page.",
    "Next lecture is Unit 5, Lecture 40: online learning.",
    "The Unit 4 test covers Lectures 30 to 39."), "Today: build it, then wrap up.");
  cards(S, "The plan", [["Data", "1,797 digits, 70/30."], ["Network", "64 → 64 → 10."], ["Train", "Adam, cross-entropy."],
    ["Check", "Test accuracy, errors."]],
    nt(`Data: ${th(Nt.n_all)} digits; 30% (${Nt.n_test}) kept back for testing. Pixels divided by 16 to lie in 0 to 1.`,
       "Network: 64 inputs, 64 hidden ReLU neurons, 10 outputs (one per digit, softmax).",
       "Train: Adam optimiser, cross-entropy loss, up to 300 passes.",
       "Check: accuracy on the test digits, and look at the mistakes."),
    "Count the weights first.", { num: true, hot: 1 });
  mathRows(S, "Count the weights", [
    ["layer 1", "64 × 64 + 64 = 4,160"],
    ["layer 2", "64 × 10 + 10 = 650"],
    ["total", `${th(Nt.weights)} numbers to learn`, 22, true]],
    nt("Each hidden neuron has 64 weights (one per pixel) and 1 bias: 64 × 64 + 64.",
       "Each output neuron has 64 weights (one per hidden neuron) and 1 bias: 64 × 10 + 10.",
       `Total ${th(Nt.weights)}. The Python output prints the same number.`,
       "Compare: the rain network of Lecture 36 had 9."),
    "Now the program.");
  codeSlide(S, "A digit reader in Python (scikit-learn)", L.py,
    nt("load_digits gives 1,797 images; X / 16 scales pixels to 0–1; test_size=0.3 keeps 30% for testing.",
       "MLPClassifier(hidden_layer_sizes=(64,), activation='relu', solver='adam'): the network of the plan.",
       `Output: ${th(Nt.weights)} weights, train accuracy ${Nt.train}, test accuracy ${Nt.acc}, ${Nt.wrong} wrong out of ${Nt.n_test}.`,
       "Run it in the lab; it takes a few seconds on a CPU."));
  picture(S, "4-39-one-digit.png", "One test digit and the network's ten output chances",
    nt(`One test digit, true label ${L.one.true}. The output layer gives 10 chances that add to 1 (softmax).`,
       `The biggest chance is for ${L.one.pred}, so the prediction is ${L.one.pred}. Here the network is very sure.`,
       "Softmax turns the 10 output sums into chances; cross-entropy uses the chance of the true digit.",
       "Ask: what would the bars look like for a messy digit?"));
  picture(S, "4-39-curve.png", "Training loss falls quickly then flattens; bigger hidden layers score higher",
    nt("The loss curve: fast fall in the first 20 passes, then slow gains.",
       `Train accuracy ${pct(Nt.train)}, test ${pct(Nt.acc)}: a small gap, so little overfitting (Lecture 32's variance).`,
       `Hidden size matters: 4 neurons ${pct(sw["4"])}, 16 neurons ${pct(sw["16"])}, 64 neurons ${pct(sw["64"])}.`,
       "Ask: why might 1,000 hidden neurons not help much more?"));
  picture(S, "4-39-wrong.png", "Six of the eleven wrong test digits with their true and predicted labels",
    nt(`${Nt.wrong} mistakes out of ${Nt.n_test}. Six are shown: true label → predicted label.`,
       "Several are hard even for people at 8×8 pixels: a 9 that looks like a 5, a 6 with a weak loop.",
       "Reading mistakes tells you what to fix: more data of that kind, or a model that sees shapes better.",
       "Formal tool for this: the confusion matrix (Lecture 42)."));
  let s = content(S, "The Keras version (side note, not run here)",
    nt("The session plan asks for Keras on MNIST (70,000 digits of 28×28 pixels).",
       "TensorFlow is not installed on this machine, and MNIST needs a download, so this code was NOT run.",
       "Read it line by line: the same network as our scikit-learn program, written layer by layer.",
       "In a lab with TensorFlow, students can run it with mnist.load_data() and compare."));
  s.addShape(H.pres().shapes.RECTANGLE, { x: 0.5, y: 1.15, w: 9, h: 2.75, fill: { color: LIGHT }, line: { color: LINE, width: 1 }, objectName: "code panel" });
  txt(s, ["from tensorflow import keras", "model = keras.Sequential([",
    "    keras.layers.Dense(64, activation=\"relu\"),", "    keras.layers.Dense(10, activation=\"softmax\")])",
    "model.compile(optimizer=\"adam\", loss=\"sparse_categorical_crossentropy\",", "              metrics=[\"accuracy\"])",
    "model.fit(X_train, y_train, epochs=30)", "model.evaluate(X_test, y_test)"].join("\n"),
    { objectName: "label code", x: 0.65, y: 1.25, w: 8.7, h: 2.6, fontFace: MONO, fontSize: 15, color: INK });
  txt(s, "Not run here: TensorFlow is not installed, and MNIST needs a download.", { x: 0.5, y: 4.1, w: 9, h: 0.45, fontSize: 17, bold: true, color: RED });
  picture(S, "4-39-when-dl.png", `With 1,257 digits: SVM ${pct(V2.l39_lc.svm[5])}, network ${pct(V2.l39_lc.mlp[5])}, logistic ${pct(V2.l39_lc.log[5])}`,
    nt("When is deep learning good? Real learning curves on the 8×8 digits: train on 20, 50, … 1,257 images; test on the same 540.",
       `At 20 images the network leads (${pct(V2.l39_lc.mlp[0])}); with all 1,257 the SVM is best (${pct(V2.l39_lc.svm[5])}), the network close (${pct(V2.l39_lc.mlp[5])}).`,
       "Honest message: on 1,797 tiny images a well-chosen classic model is as good. Deep learning wins with millions of raw examples: photos, speech, text.",
       `Also: too small a network fails (4 hidden: ${pct(sw["4"])}); look-alike digits and new writing styles stay hard.`));
  picture(S, "4-39-fail.png", `Small table: network on raw wine numbers ${pct(V2.l39_fail.wine.mlp_raw)}; logistic regression ${pct(V2.l39_fail.wine.logistic)}`,
    nt(`It fails here: the wine data, ${V2.l39_fail.wine.rows} rows and ${V2.l39_fail.wine.cols} columns. A 64-64 network on the raw numbers: ${pct(V2.l39_fail.wine.mlp_raw)} (5-fold cross-validation).`,
       `Scaled first, the network reaches ${pct(V2.l39_fail.wine.mlp_scaled)}; plain logistic regression (scaled) gets ${pct(V2.l39_fail.wine.logistic)}. Breast cancer: ${pct(V2.l39_fail.cancer.logistic)} vs ${pct(V2.l39_fail.cancer.mlp_scaled)}.`,
       "Use this instead: for a small, clean table, start with logistic regression or a tree: as accurate, faster, and easy to explain.",
       "Lecture 20 and Lecture 46 put this into one 'which model when' map."));
  picture(S, "4-39-unit-map.png", "Unit 4 in one picture: theory, time series, neural networks",
    nt("Theory (L30 to L32): how many examples (PAC), how rich the rules (VC), and the bias–variance balance.",
       "Time series (L33, L34): trend, season, stationarity; lags and ARIMA to forecast.",
       "Neural networks (L35 to L39): neuron, backprop, training tools, learned features, a full program.",
       "One thread: learn from data, but always check that it works on new data."));
  table(S, "Unit 4 key numbers", [["Lecture", "Idea", "Number to remember"],
    ["L30", "PAC sample size", `${K.L30.mango.m} mangoes (ε 0.1, δ 0.05)`],
    ["L31", "VC dimension", "lines in 2-D: 3"],
    ["L32", "bias–variance", `best degree ${K.L32.bv.best}`],
    ["L33", "ADF test", `p ${K.L33.adf.raw} → ${K.L33.adf.diff}`],
    ["L34", "seasonal ARIMA", `error ${K.L34.arima.mae_seas} ppm`],
    ["L35", "sigmoid slope", "at most 0.25"],
    ["L36", "one backprop step", `loss ${f4(K.L36.f1.L)} → ${f4(K.L36.f2.L)}`],
    ["L37", "SGD vs Adam", `loss ${K.L37.opt.sgd.curve.slice(-1)[0].toFixed(3)} vs ${K.L37.opt.adam.curve.slice(-1)[0].toFixed(3)}`],
    ["L38", "autoencoder code", `KNN ${pct(K.L38.ae.knn)} on 2 numbers`]],
    nt("One number per lecture to hang the idea on. Every number came from the course scripts.",
       "Ask students to explain any two rows in their own words.",
       "These are good starting points for revision questions.",
       "The Unit 4 test covers Lectures 30 to 39."),
    null, { rowH: 0.36, fs: 13, colW: [1.2, 3.0, 4.8] });
  bridge(S, "Unit 5, Lecture 40: Online learning", "Today the data sat still. Next: data that keeps arriving, learned one example at a time.",
    nt("Every model in Units 1 to 4 trained once on a fixed data set.",
       "Real systems face streams: new transactions, new clicks, new sensor readings every second.",
       "Lecture 40: online learning with incremental SGD, data streams, and concept drift (when the world changes).",
       "Homework: think of one data stream you produce every day."));
  threeThings(S, [["Code is short", "The ideas are the work."], ["Check new data", `${pct(Nt.acc)} on unseen digits.`],
    ["Unit 4 thread", "Learn; check on new data."]],
    nt("Ask three students to say one each.",
       "1: a full network is about 14 lines; understanding each line is the real skill.",
       `2: always report accuracy on data the model never saw: ${pct(Nt.acc)} here.`,
       "3: theory, time series and networks all ask the same question: will it work on new data?"));
  mcqR(S, 1, "A layer has 64 inputs and 10 neurons. How many weights, biases included?", ["640", "650", "74", "6,410"], 1,
    nt("Answer: B. 64 × 10 weights + 10 biases = 650.",
       "A forgets the 10 biases.",
       "C adds 64 + 10 instead of multiplying.",
       "D multiplies wrongly and adds a bias per input."));
  mcqR(S, 2, `Train accuracy ${pct(Nt.train)}, test ${pct(Nt.acc)}. This shows…`, ["heavy overfitting", "underfitting", "little overfitting", "a bug"], 2,
    nt("Answer: C. Test is only about 2 points below train: a small gap.",
       "A: heavy overfitting would show a large gap.",
       "B: underfitting means low accuracy on the training data too.",
       "D: a small gap is normal."));
  mcqR(S, 3, "The output layer gives 10 chances. The prediction is…", ["the first digit", "the average", "the smallest chance", "the digit with the biggest chance"], 3,
    nt("Answer: D. The predicted digit is the one with the biggest chance (argmax).",
       "A: order does not matter.",
       "B: averaging the chances gives 0.1, not a digit.",
       "C picks the least likely digit."));
  readMore(S, [["Main", BOOKS.geron + ", Ch. 10"], ["Also", BOOKS.goodfellow + ", Ch. 6"], ["Course", BOOKS.chopra]],
    `${DATA.digits}. MNIST named only (not used here).`,
    nt("Géron Chapter 10 builds MLPs in Keras on Fashion-MNIST, the same steps as the side note.",
       "Goodfellow Chapter 6 for the theory behind every line.",
       "Chopra is the course text.",
       "scikit-learn's MLPClassifier documentation lists every option we used."));
}

// ===================== runner =====================
const DECKS = {
  30: ["lecture-30-pac-learning", "Lecture 30: PAC learning", lecture30],
  31: ["lecture-31-vc-dimension", "Lecture 31: VC dimension", lecture31],
  32: ["lecture-32-bias-variance-regularisation", "Lecture 32: Bias-variance and regularisation", lecture32],
  33: ["lecture-33-time-series", "Lecture 33: Time series", lecture33],
  34: ["lecture-34-lags-arima", "Lecture 34: Lag features and ARIMA", lecture34],
  35: ["lecture-35-perceptron-mlp", "Lecture 35: Neuron, perceptron, MLP", lecture35],
  36: ["lecture-36-forward-backprop", "Lecture 36: Forward pass and backpropagation", lecture36],
  37: ["lecture-37-loss-optimisers", "Lecture 37: Losses, optimisers, dropout, batch norm", lecture37],
  38: ["lecture-38-representation-learning", "Lecture 38: Representation learning", lecture38],
  39: ["lecture-39-nn-in-python-wrap-up", "Lecture 39: Neural network in Python; Unit 4 wrap-up", lecture39],
};
(async () => {
  const want = process.argv.slice(2).map(Number);
  const all = [];
  for (const k of Object.keys(DECKS).map(Number)) {
    if (want.length && !want.includes(k)) continue;
    const [name, title, fn] = DECKS[k];
    all.push(...(await H.build(name, title, fn)));
  }
  if (!want.length) {
    const used = new Set(all);
    assert(["A", "B", "C", "D"].every((x) => used.has(x)), "every MCQ letter A-D must be used across the unit");
    console.log("MCQ letters across the unit:", all.join(""));
  }
})().catch((e) => { console.error(e); process.exit(1); });
