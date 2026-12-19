// make_slides.js
// Builds the Unit 3 decks of Machine Learning (PEC-CS701E): one deck per lecture, Lectures 21 to 29.
// Uses the shared helpers in shared/ml_base.js. Every number comes from u3_numbers.json (made by u3_numbers.py).
// Run: NODE_PATH=/tmp/pg/node_modules node make_slides.js [21 ... 29]   (no argument = all nine decks)

const path = require("path");
const fs = require("fs");
const B = require("/mnt/project-files/course-materials/machine-learning-v2/shared/ml_base.js");
const { BOOKS, DATA } = B;
const UNIT = path.resolve(__dirname, "..", "..");
const N = JSON.parse(fs.readFileSync(path.join(__dirname, "u3_numbers.json"), "utf8"));
const V2 = JSON.parse(fs.readFileSync(path.join(__dirname, "v2_numbers.json"), "utf8"));   // v2: "It fails here → use this instead" experiments
const H = B.init({ unit: 3, unitTitle: "Unsupervised learning and ensembles", unitDir: UNIT,
  steps: [["21", "K-Means"], ["22", "Choosing k"], ["23", "Hierarchical"], ["24", "Curse of dim."], ["25", "PCA maths"],
          ["26", "PCA in sklearn"], ["27", "Bagging"], ["28", "Random forest"], ["29", "Boosting"]] });
const { picture, figure, mcq, threeThings, nt, titleSlide, hook, trans, definition, cards, outcomes, unitMap,
  mathRows, codeSlide, bridge, bigStat, table, readMore, content, small, txt, assert } = H;

const f1 = (v) => Number(v).toFixed(1), f2 = (v) => Number(v).toFixed(2), f3 = (v) => Number(v).toFixed(3), f4 = (v) => Number(v).toFixed(4);
const pct = (v, d = 1) => (100 * v).toFixed(d) + "%";
const near = (a, b, tol = 1e-3) => assert(Math.abs(a - b) < tol, `number check failed: ${a} vs ${b}`);
const outNum = (key, re) => { const m = N.py[key].out.match(re); assert(m, `no match in ${key} output: ${re}`); return Number(m[1]); };
const MAP_NOTE = (a, b) => nt("Unit 3 has nine lectures, all under CO3: learning without labels, and many models together.",
  "Lectures 21 to 23 group points. Lectures 24 to 26 shrink many columns to a few.",
  "Lectures 27 to 29 join many models into one stronger model (ensembles).", a, ...(b ? [b] : []));
const CONTACT = { h: 3.85, aspect: 1984 / 856 };
// video slide: the shared video() helper passes a file path as the cover, which pptxgenjs refuses (it needs base64),
// so this local version embeds the cover as base64 and also places it as a picture, so the PDF shows the frame.
function video(S, title, mp4, cover, notes) {
  const s = content(S, title, notes);
  const f = path.join(H.VIS, mp4), c = path.join(H.VIS, cover);
  assert(fs.existsSync(f) && fs.existsSync(c), `missing video or cover ${mp4}`);
  s.addImage({ path: c, x: 1.4, y: 1.1, w: 7.2, h: 4.05, altText: "Cover frame of the animation" });
  s.addMedia({ type: "video", path: f, cover: "data:image/png;base64," + fs.readFileSync(c).toString("base64"), x: 1.4, y: 1.1, w: 7.2, h: 4.05 });
  return s;
}
const ANSW = {};

// =====================================================================
// LECTURE 21: K-Means (ILO 3.1)
// =====================================================================
function lecture21() {
  const S = "Lecture 21 · K-Means";
  const L = N.L21, P = L.points, C0 = L.C0, C1 = L.C1, J = L.J;
  const d = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  C0.forEach((c, k) => near(d(P[5], c), L.D1[5][k]));
  C1.forEach((c, k) => near(d(P[5], c), L.D2[5][k]));
  const sumD2 = L.d2_first.reduce((a, b) => a + b, 0);
  near(L.d2_first[1] / sumD2, L.pp1[1], 2e-3);
  const team1 = [5, 8, 9, 10, 11], sx = team1.reduce((a, i) => a + P[i][0], 0), sy = team1.reduce((a, i) => a + P[i][1], 0);
  near(sx, 27.8); near(sy, 10.6); near(sx / 5, C1[0][0]); near(sy / 5, C1[0][1]);
  const sizes = N.py.L21.out.match(/team sizes: \[(.*)\]/)[1];

  titleSlide(S, "K-Means: finding groups with no labels", 21,
    nt("Welcome to Unit 3. Until now every row came with a label (the answer).",
       "Now the labels are gone. The computer must find the groups by itself.",
       "Today: K-Means, the most used grouping method, done by hand and in Python.",
       "One example runs all hour: 12 real iris flowers, two numbers each."));

  hook(S, "Where should a shop put 3 delivery hubs?", "3 hubs", "for thousands of orders across Hooghly",
    [["Chinsurah"], ["Serampore"], ["Chandannagar", "hot"]], "Each hub should sit in the middle of its customers.",
    nt("Ask: a quick-delivery app wants 3 dark stores (small warehouses) in Hooghly. Where should they go?",
       "Nobody gives us the answer. We only have the customers' map points.",
       "Good hubs sit in the middle of a crowd of customers. Each customer uses the nearest hub.",
       "That is exactly K-Means, with K = 3. This is a planning example, not real company data."),
    "That is K-Means.");

  trans(S, "From Naive Bayes: now the labels are gone", "Last time (Lecture 20)", "Labels given; name new rows.",
    "Today (Lecture 21)", "No labels: find the groups.",
    nt("Lectures 9 to 20 were supervised learning: every training row had its answer.",
       "Lecture 20, Naive Bayes, learned to name an email as spam or not spam from labelled emails.",
       "Lecture 4 named the other family: unsupervised learning, with no answers at all.",
       "Today we open that family with clustering (grouping similar rows)."),
    "Why bother with grouping?");

  cards(S, "Why we learn grouping", [["Labels cost", "Someone must tag each row."],
    ["Groups show shape", "Customer types, flower kinds."], ["Reused later", "Distance and mean again."]],
    nt("Labels are costly: a doctor, a teacher or a clerk must tag every row by hand.",
       "Grouping needs no labels, so it works on any data on day one.",
       "Groups show structure: kinds of customers, kinds of flowers, kinds of news.",
       "It reuses two old ideas: Euclidean distance (Lecture 15) and the mean."),
    null, { num: true, hot: 0 });

  definition(S, "Definition: K-Means", "K-Means splits points into K teams, each around a centre.",
    "Input", "12 flowers, 2 numbers each.", "K-Means\nK = 3", "Output", "3 teams and 3 centres.",
    nt("One input, one output. Input: 12 flowers, two numbers each, no species names.",
       "Output: every flower in one of K = 3 teams, plus the 3 centres (team middles).",
       "K is the number of teams. We choose it before we start.",
       "Formal name: clustering; each team is a cluster, each centre a centroid."));

  picture(S, "3-21-definition.png", "Left: 12 unlabelled iris points. Right: the same points in 3 coloured teams with 3 centres",
    nt("The same idea as a picture. Left: 12 points with no colours. Right: K-Means gave each a team.",
       "The X marks are the centres. Each sits in the middle of its team.",
       "Nobody told K-Means the species. Later we unhide them: all 12 match.",
       "Ask: just by looking, could you draw the 3 groups yourself?"));

  outcomes(S, ["Run K-Means by hand", "Assign, update, compute WCSS."], ["Start well with k-means++", "Far points get bigger chances."], "3.1", "CO3");

  unitMap(S, "Unit 3 map: 9 lectures", 0, MAP_NOTE("Today, Lecture 21: K-Means, the first grouping method."), "Today: the first grouping method.");

  cards(S, "K-Means in four steps", [["Pick K", "How many teams."], ["Start", "K centres."],
    ["Assign", "Join the nearest centre."], ["Update", "Centre = team mean."]],
    nt("K is the number of teams. Today K = 3.",
       "Start: choose K starting centres. k-means++ (a smart start) picks them; we see how in a moment.",
       "Assign: every point joins the centre at the smallest Euclidean distance.",
       "Update: each centre moves to the mean of its team. Repeat assign and update until nothing changes."),
    null, { num: true, hot: 2, foot: "Repeat 3 and 4 until stable." });

  video(S, "Watch: K-Means on 12 iris flowers (91 s)", "3-21-kmeans-animation.mp4", "3-21-kmeans-animation-cover.png",
    nt("Play the video once without stopping. It has no sound: you narrate.",
       "11 steps: measure, plot, three k-means++ picks, assign, move, assign again, move again, stop, WCSS; then a recap.",
       "The same 12 flowers and the same numbers appear on the next slides.",
       "Pause at step 8 (point 6 changes team) and ask why it moved."));

  figure(S, "The animation in six frames", "3-21-kmeans-animation-contact-sheet.png", "Six key frames of the K-Means animation",
    nt("Six key frames from the video, for the PDF and for revision.",
       "1: the points. 2: the k-means++ chances. 3: round 1 teams. 4: point 6 changes team. 5: stop. 6: recap.",
       "Ask a student to retell K-Means from these six pictures only.",
       "Now we do the steps by hand with the real numbers."), null, CONTACT);

  mathRows(S, "The data: 12 real flowers, x = (length, width)", [
    ["points 1–4", P.slice(0, 4).map((p) => `(${f1(p[0])},${f1(p[1])})`).join(" "), 17],
    ["points 5–8", P.slice(4, 8).map((p) => `(${f1(p[0])},${f1(p[1])})`).join(" "), 17],
    ["points 9–12", P.slice(8).map((p) => `(${f1(p[0])},${f1(p[1])})`).join(" "), 17],
    ["K", "3 teams; species hidden", 17, true]],
    nt("These 12 flowers are real rows of the iris data in scikit-learn (Fisher, 1936).",
       "x = (petal length, petal width), both in cm. 4 setosa, 4 versicolor, 4 virginica, but K-Means never sees the names.",
       "Points 1 to 4 are small flowers; 9 to 12 are big; 5 to 8 are in between.",
       "Ask: just by looking, which 3 teams do you expect?"),
    "First: where do the 3 centres start?", { lw: 1.9, step: 0.78 });

  mathRows(S, "k-means++: far points get bigger chances", [
    ["pick 1", `random: point 11 = (${f1(P[10][0])}, ${f1(P[10][1])})`],
    ["D² of point 2", `(1.4 − 4.9)² + (0.1 − 2.0)² = ${f2(L.d2_first[1])}`],
    ["its chance", `${f2(L.d2_first[1])} ÷ ${f2(sumD2)} = ${pct(L.pp1[1])}`],
    ["the draw", "picks point 2, then point 5", 20, true]],
    nt("k-means++ (Arthur and Vassilvitskii, 2007) picks the start in a smart way.",
       "Pick 1 is a plain random point. Here the draw (seed 0) gives point 11.",
       `Then every point gets a chance equal to D² ÷ (sum of all D²). D = distance to the nearest centre already chosen. The sum is ${f2(sumD2)}.`,
       `Small flowers 1 to 4 are far from point 11, so each has about 20% chance. The draw picks point 2; then point 5 (${pct(L.pp2[4])}).`),
    "Start centres: C1 = point 11, C2 = point 2, C3 = point 5.");

  mathRows(S, "Assign: point 6 joins its nearest centre", [
    ["point 6", "x = (4.4, 1.4)"],
    ["to C1 (4.9, 2.0)", `√(0.5² + 0.6²) = ${f3(L.D1[5][0])}`, 20, true],
    ["to C2 (1.4, 0.1)", `√(3.0² + 1.3²) = ${f3(L.D1[5][1])}`],
    ["to C3 (3.3, 1.0)", `√(1.1² + 0.4²) = ${f3(L.D1[5][2])}`]],
    nt("Euclidean distance from Lecture 15: d = √((x₁ − c₁)² + (x₂ − c₂)²).",
       `Point 6 is ${f3(L.D1[5][0])} from C1, the smallest, so it joins team C1.`,
       "Every point does the same. Round 1 teams: C1 gets 6, 9, 10, 11, 12; C2 gets 1 to 4; C3 gets 5, 7, 8.",
       "Students do point 7 = (4.0, 1.3) on paper: it joins C3."),
    "Then every centre moves.", { lw: 2.6 });

  mathRows(S, "Update: the centre moves to its team's mean", [
    ["team C1", "points 6, 9, 10, 11, 12"],
    ["new length", `(4.4+6.0+6.9+4.9+5.6) ÷ 5 = ${f2(C1[0][0])}`],
    ["new width", `(1.4+2.5+2.3+2.0+2.4) ÷ 5 = ${f2(C1[0][1])}`],
    ["round 2", `point 6: C1 ${f3(L.D2[5][0])}, C3 ${f3(L.D2[5][2])} → moves to C3`, 18, true]],
    nt(`C1 moves to the mean of its 5 points: (${f2(C1[0][0])}, ${f2(C1[0][1])}). C3 moves to (${f2(C1[2][0])}, ${f2(C1[2][1])}).`,
       "Now point 6 is nearer the moved C3 than the moved C1, so in round 2 it changes team.",
       "That is why we repeat: moving centres can change who is nearest.",
       "Formal names: assignment step and update step (Lloyd's algorithm)."),
    "When does it stop?");

  mathRows(S, "WCSS: the spread K-Means makes smaller", [
    ["WCSS", "Σ (distance to own centre)²"],
    ["round 1", `${f2(J[0])} cm²`],
    ["round 2", `${f2(J[1])} cm²`],
    ["round 3", `${f2(J[2])} cm²   no point moves: stop`, 20, true]],
    nt("WCSS = within-cluster sum of squares: for every point, square its distance to its own centre, then add.",
       "Assign picks the nearest centre and update moves to the mean; both can only lower WCSS or keep it.",
       `Here WCSS falls ${f2(J[0])} → ${f2(J[1])} → ${f2(J[2])}; then nothing changes, so K-Means stops.`,
       "Unhide the species: team C1 = virginica, C2 = setosa, C3 = versicolor. 12 of 12 match."),
    "Now all 150 flowers, in Python.");

  codeSlide(S, "K-Means on all 150 flowers, in Python", N.py.L21,
    nt("Same two columns, all 150 flowers. init=\"k-means++\" is the smart start we did by hand.",
       "n_init=10 runs K-Means from 10 starts and keeps the one with the smallest WCSS (inertia_).",
       `The three centres are small, medium and large flowers. Team sizes: ${sizes}. The real species have 50 each.`,
       "Try it: change n_clusters to 2 and 5 and look at WCSS."));

  picture(S, "3-21-failure-bad-start.png", `Same 12 flowers: k-means++ start gives WCSS ${f2(J[2])}; a bad start gets stuck at ${f2(L.bad_J)}`,
    nt("When it fails: start the centres at points 1, 2 and 3, three small flowers.",
       `K-Means still stops, but at WCSS = ${f2(L.bad_J)}, about 4 times worse: setosa is split in two and 8 flowers share one team.`,
       "Formal name: a local minimum. K-Means only improves what it starts with.",
       "Fix: k-means++ start and several starts (n_init); keep the smallest WCSS."));

  { const W = V2.L21;
    picture(S, "3-21-fails-use-instead.png", `It fails here: ${W.stuck} of ${W.runs} single random starts get stuck. Use this instead: k-means++ with 10 starts`,
      nt(`It fails here → use this instead. Real iris data, all 150 flowers and 4 measurements, K = 3. We ran K-Means ${W.runs} times.`,
         `Left: ONE random start each time. ${W.stuck} of ${W.runs} runs got stuck, with WCSS up to ${f2(W.worst1)} instead of ${f2(W.best)}.`,
         `Right: k-means++ start, best of 10 starts (n_init = 10). All ${W.runs} runs reach ${f2(W.best)}.`,
         "Lesson: the start is part of the method. scikit-learn starts with k-means++ but runs only once by default now, so write n_init=10 yourself.")); }

  cards(S, "Three things you must choose", [["K", "How many teams?"], ["The start", "k-means++, many runs."],
    ["The scale", "Scale columns first."]],
    nt("K-Means does not choose K. You do. Next lecture gives two tests for it.",
       "The start matters, as we just saw. More starts cost a little time and save a bad answer.",
       "Scale matters: a column in rupees would swamp a column in cm. Scale first, as in Lecture 16.",
       "Ask: for the 3 delivery hubs, what are the two numbers of each customer?"),
    "Next: how to choose K.", { num: true, hot: 0 });

  bridge(S, "Lecture 22: Choosing k, and when K-Means fails", "WCSS always falls as K grows. So how do we pick K? And which shapes fool K-Means?",
    nt("K-Means needs K from us. With K = 150, every flower is its own team and WCSS is 0: useless.",
       "Next time: the elbow method and the silhouette score, two ways to choose K.",
       "We also see three shapes of data where K-Means gives a wrong answer.",
       "Homework: run the Python with K = 1 to 6 and write down WCSS each time."));

  threeThings(S, [["Group, no labels", "Teams from distance alone."], ["Assign, then update", "Nearest centre, then mean."],
    ["Start well", "k-means++, keep smallest WCSS."]],
    nt("Ask three students to say one each in their own words.",
       "1: clustering finds teams without labels, using Euclidean distance.",
       "2: assign each point to its nearest centre, move each centre to its team mean, repeat.",
       `3: WCSS never goes up, so K-Means stops; a bad start can stop at ${f2(L.bad_J)} instead of ${f2(J[2])}.`));

  mcq(S, 1, "In the assign step of K-Means, each point joins…", ["the biggest team", "the nearest centre", "the first centre", "a random team"], 1,
    nt("Answer: B. Each point joins the centre at the smallest Euclidean distance.",
       "A: team size plays no part in the assign step.",
       "C: the order of the centres plays no part.",
       "D: randomness is only in the k-means++ start, not in assigning."));
  mcq(S, 2, "A team has points (1, 2), (3, 2) and (5, 8). Where does its centre move?", ["(5, 8)", "(9, 12)", "(1, 2)", "(3, 4)"], 3,
    nt("Answer: D. Mean of each column: (1 + 3 + 5) ÷ 3 = 3 and (2 + 2 + 8) ÷ 3 = 4.",
       "B forgets to divide by 3.",
       "A and C pick one member, not the mean.",
       "Do each column separately."));
  mcq(S, 3, `Two runs end with WCSS ${f2(J[2])} and ${f2(L.bad_J)}. Which run do we keep?`, [`WCSS = ${f2(J[2])}`, `WCSS = ${f2(L.bad_J)}`, "The average of both", "Neither run"], 0,
    nt("Answer: A. Smaller WCSS means tighter teams, so keep that run.",
       `B is the run that started badly and got stuck at ${f2(L.bad_J)}.`,
       "C: averaging two runs gives no teams at all.",
       "D: there is no reason to throw both away; the smaller WCSS is a good grouping."));

  readMore(S, [["Main", BOOKS.esl + ", Sec. 14.3.6: K-means"], ["Also", BOOKS.bishop + ", Sec. 9.1"],
    ["Hands-on", BOOKS.geron + ", Ch. 9"], ["Paper", "Arthur & Vassilvitskii (2007), k-means++: the advantages of careful seeding"]],
    `${DATA.iris}. Video watermark: the lecturer's own photo.`,
    nt("ESL Section 14.3.6 gives K-means with its cost function (WCSS).",
       "Bishop Section 9.1 explains K-means as two alternating steps, with pictures.",
       "Géron Chapter 9 shows K-Means, k-means++ and n_init in scikit-learn.",
       "The animation and its number file are in the course materials (04_visuals)."));
}

// =====================================================================
// LECTURE 22: Choosing k; limits of K-Means (ILO 3.2)
// =====================================================================
function lecture22() {
  const S = "Lecture 22 · Choosing k";
  const L = N.L22, W = L.wcss, SIL = L.sil;
  near((L.b4 - L.a4) / Math.max(L.a4, L.b4), L.s4); near((L.b6 - L.a6) / Math.max(L.a6, L.b6), L.s6);
  const silMean = L.sil_all.reduce((a, b) => a + b, 0) / L.sil_all.length;
  const bestSil = SIL.indexOf(Math.max(...SIL.slice(1))) + 1;
  assert(bestSil === 2);
  const outK3 = N.py.L22.out.match(/k=3\s+WCSS=\s*([\d.]+)\s+silhouette=([\d.]+)/);
  near(Number(outK3[1]), W[2], 0.05); near(Number(outK3[2]), SIL[2], 1e-3);

  titleSlide(S, "Choosing k, and when K-Means fails", 22,
    nt("Last time K-Means needed K from us. Today we learn to choose it.",
       "Two tools: the elbow plot of WCSS and the silhouette score.",
       "Then the limits: three kinds of data where K-Means gives a wrong answer.",
       "Data today: all 150 iris flowers, 4 columns, scaled; plus small examples."));

  hook(S, "How many sizes should a T-shirt shop stock?", "S M L?", "too few: poor fit; too many: costly stock",
    [["3 sizes"], ["4 sizes"], ["10 sizes", "hot"]], "More sizes always fit better. When is it enough?",
    nt("Ask: a shop in Chandannagar sells T-shirts. How many sizes should it keep?",
       "One size fits nobody well. Fifty sizes fit everyone but fill the shop with stock.",
       "Somewhere in between, one more size stops helping much.",
       "Choosing K for K-Means is the same question."),
    "Same question for K.");

  trans(S, "From K-Means: K was given, now we choose it", "Last time (Lecture 21)", "K = 3 was given.",
    "Today (Lecture 22)", "Choose K; see where K-Means breaks.",
    nt("In Lecture 21 we simply said K = 3 because iris has 3 species. Real data comes with no such hint.",
       "WCSS (within-cluster sum of squares) cannot choose K by itself: it always falls as K grows.",
       "Today: two scores that help choose K, and the shapes that fool K-Means.",
       "These limits lead to Lecture 23, a different way of grouping."),
    "Why is choosing K hard?");

  cards(S, "Why choosing K needs care", [["WCSS always falls", "K = n gives 0."], ["Too few teams", "Different things merged."],
    ["Too many teams", "One group split up."]],
    nt(`With K = 1, iris WCSS is ${f1(W[0])}. With K = 150, every flower is its own team and WCSS is 0.`,
       "So the smallest WCSS is not the goal; that would be memorising, not learning (Lecture 5).",
       "Too few teams merge different flowers; too many split one species into pieces.",
       "We want the K where an extra team stops buying much."),
    null, { num: true, hot: 0 });

  definition(S, "Definition: choosing k", "Try several K, score each grouping, pick the best score.",
    "Input", "150 iris flowers, scaled.", "elbow +\nsilhouette", "Output", "K = 3 or K = 2.",
    nt("Input: all 150 iris flowers, 4 columns, standardised (Lecture 16).",
       "Method: run K-Means for K = 1 to 10. Score each run with WCSS (elbow) and silhouette.",
       "Output: a chosen K with a reason. Here the two tests disagree; we will see why.",
       "Formal name: cluster validation (checking a grouping without labels)."));

  outcomes(S, ["Read an elbow plot", "Find the bend in WCSS."], ["Compute a silhouette", "s = (b − a) ÷ max(a, b)."], "3.2", "CO3");

  unitMap(S, "Unit 3 map: 9 lectures", 1, MAP_NOTE("Today, Lecture 22: how to choose K, and the limits of K-Means."), "Today: choosing K.");

  picture(S, "3-22-elbow.png", `WCSS for K = 1 to 10 on iris; the bend is at K = 3 (${f1(W[2])})`,
    nt(`WCSS falls fast from K = 1 (${f1(W[0])}) to K = 2 (${f1(W[1])}) to K = 3 (${f1(W[2])}).`,
       `After K = 3 each extra team buys little: K = 4 gives ${f1(W[3])}, K = 5 gives ${f1(W[4])}.`,
       "The bend, like an elbow, is the usual choice. Here: K = 3, the number of species.",
       "Weak point: the bend is read by eye. Two people may see different elbows."));

  cards(S, "Silhouette in plain words", [["a", "Mean distance to own team."], ["b", "Mean distance to nearest other team."],
    ["s", "Near 1 good; below 0 wrong."]],
    nt("The silhouette asks of every point: am I closer to my own team than to the next one?",
       "a (my own team) should be small. b (the nearest other team) should be big.",
       "s = (b − a) ÷ max(a, b) is between −1 and 1. Near 1: well placed. Near 0: on a border. Below 0: probably in the wrong team.",
       "The silhouette score of a grouping is the mean s over all points."),
    "Worked example next.", { headH: 0.55 });

  picture(S, "3-22-silhouette-hand.png", `Five numbers in two teams; point 4 has a = 2, b = 11, s = ${f3(L.s4)}`,
    nt("Example numbers: team A = 2, 4, 6 and team B = 14, 16.",
       `Point 4: a = mean of |4 − 2| and |4 − 6| = 2. b = mean of |4 − 14| and |4 − 16| = 11. s = 9 ÷ 11 = ${f3(L.s4)}.`,
       `Point 6: a = ${L.a6}, b = ${L.b6}, s = ${f3(L.s6)}. It sits a bit closer to team B, so its s is lower.`,
       "Students compute point 14 on paper before the next slide."));

  mathRows(S, "Silhouette of the whole grouping", [
    ["point 14", "a = 2, b = (12 + 10 + 8) ÷ 3 = 10"],
    ["its s", `(10 − 2) ÷ 10 = ${f3(L.sil_all[3])}`],
    ["all 5 points", L.sil_all.map(f3).join("  "), 18],
    ["mean s", `${f3(silMean)}  → clear teams`, 20, true]],
    nt("Point 14: its own team has only 16, so a = 2. The other team is 2, 4, 6: b = 30 ÷ 3 = 10.",
       `s = (10 − 2) ÷ 10 = ${f3(L.sil_all[3])}. scikit-learn's silhouette_samples gives the same five numbers.`,
       `The mean of the five is ${f3(silMean)}: a clean grouping.`,
       "For K-Means we compute this mean for each K and pick the highest."),
    "Now for iris, K = 2 to 10.");

  picture(S, "3-22-silhouette-k.png", `Average silhouette for K = 2 to 10 on iris; highest at K = 2 (${f3(SIL[1])})`,
    nt(`The silhouette is highest at K = 2 (${f3(SIL[1])}), then K = 3 (${f3(SIL[2])}).`,
       "Why 2? Setosa sits far from the other two species, and versicolor and virginica overlap.",
       "So the cleanest split is setosa against the rest.",
       "The elbow said 3. Two honest tests, two answers."));

  table(S, "Both scores side by side (iris, scaled)", [["K", "WCSS", "silhouette"],
    ...[2, 3, 4, 5, 6].map((k) => [String(k), f1(W[k - 1]), f3(SIL[k - 1])])],
    nt("The same numbers as the two pictures, in one table.",
       "WCSS keeps falling; the drop from 2 to 3 is big, from 3 to 4 small: elbow at 3.",
       "The silhouette is best at 2 and falls after.",
       "These numbers come from the Python on the next slide."), "Which K should we trust?", { colW: [2, 3.5, 3.5] });

  codeSlide(S, "Elbow and silhouette in Python", N.py.L22,
    nt("StandardScaler first: the 4 iris columns are in cm but have different spreads.",
       "The loop runs K-Means for K = 2 to 6 and prints WCSS (inertia_) and the silhouette score.",
       `K = 3 gives WCSS ${f1(W[2])} and silhouette ${f3(SIL[2])}, as on the last slide.`,
       "Try it: extend the loop to K = 10 and draw the elbow plot with matplotlib."));

  cards(S, "The tests disagree: use the purpose", [["Elbow: 3", "Fits 3 species."], ["Silhouette: 2", "Setosa vs the rest."],
    ["You decide", "What will the teams be used for?"]],
    nt("Choosing K is a judgement, helped by numbers, not decided by them.",
       "If a botanist wants species-like teams, K = 3. If we only need 'clearly different' teams, K = 2.",
       "Shops do the same: 3 sizes for a small shop, 6 for a big one.",
       "Write down why you chose K. That reason is part of the answer."),
    null, { hot: 2 });

  picture(S, "3-22-limits.png", `Three failures: moons ${pct(L.moon_acc)} right; a typo gets its own team; 500 vs 30 split as ${L.blob_sizes_km.join(" + ")}`,
    nt(`When it fails 1: two bent moons (synthetic data from make_moons). K-Means cuts straight and puts only ${pct(L.moon_acc)} of points in the right moon.`,
       `2: one typing error (1.4 typed as 14.0) among our 12 flowers. K = 3 gives sizes ${L.outlier_sizes.join(", ")}: the typo wastes a whole team.`,
       `3: unequal sizes (synthetic): 500 points and 30 points. K-Means finds ${L.blob_sizes_km.join(" + ")}; only ${pct(L.blob_acc)} correct.`,
       "Reason: K-Means likes round teams of similar size, split half-way between centres."));

  { const W = V2.L22;
    picture(S, "3-22-fails-use-instead.png", `Bent moons: K-Means ${pct(W.km_acc)} right; single linkage ${pct(W.sl_acc, 0)} right`,
      nt(`It fails here → use this instead. Synthetic moons (make_moons, 300 points). K-Means puts only ${pct(W.km_acc)} of points in the right moon.`,
         `Single linkage, a hierarchical method from next lecture, follows the bend and gets ${pct(W.sl_acc, 0)}.`,
         "Why: single linkage joins a point to its nearest neighbour, so it can walk along a curve. K-Means only draws a straight cut half-way between two centres.",
         "Preview only: we learn single linkage properly in Lecture 23.")); }

  mathRows(S, "The typo, in numbers", [
    ["added row", "length 14.0 (meant 1.4), width 0.2"],
    ["K = 3 teams", `sizes ${L.outlier_sizes.join(", ")}`],
    ["centres", L.outlier_centres.map((c) => `(${c[0]}, ${c[1]})`).join(" "), 17],
    ["lesson", "one bad row took a whole team", 20, true]],
    nt("We added one wrong row to the 12 flowers of Lecture 21: 14.0 cm instead of 1.4 cm.",
       "The mean listens to every point, so the typo pulls hard. K-Means gives it a team of its own.",
       "Now the other 12 flowers must share 2 teams: versicolor and virginica are merged.",
       "Fix: look at the data first; remove or correct impossible values before clustering."),
    "Fixes for each limit.");

  cards(S, "What to do about each limit", [["Bent shapes", "Try hierarchical, next lecture."], ["Outliers", "Clean bad rows first."],
    ["Unequal sizes", "Check team sizes; don't trust blindly."]],
    nt("Bent shapes: next lecture's single linkage follows chains of close points, so it can follow a moon.",
       "Outliers: plot the data and check ranges before clustering. A 14 cm petal is impossible for iris.",
       "Unequal sizes: always print the team sizes; a 305/225 split of 500/30 data is a warning sign.",
       "And always scale the columns first (Lecture 16)."),
    null, { num: true, hot: 0 });

  bridge(S, "Lecture 23: Hierarchical clustering", "Build every grouping at once as a family tree, then cut it where you like.",
    nt("K-Means needs K first and likes round teams.",
       "Hierarchical clustering joins the closest points step by step and draws a tree (a dendrogram).",
       "Cutting the tree at different heights gives K = 2, 3, 4… without re-running.",
       "Homework: compute the silhouette of point 2 in today's example (team A = 2, 4, 6)."));

  threeThings(S, [["Elbow", "Find where WCSS stops dropping."], ["Silhouette", "(b − a) ÷ max(a, b), high is good."],
    ["Know the limits", "Bent shapes, outliers, unequal sizes."]],
    nt("Ask three students to say one each in their own words.",
       "1: WCSS always falls; choose the K at the bend (iris: 3).",
       `2: silhouette compares own team with the nearest other team; iris is best at K = 2 (${f3(SIL[1])}).`,
       "3: K-Means fails on bent shapes, outliers and very unequal team sizes."));

  mcq(S, 1, "Why can we NOT choose K by taking the smallest WCSS?", ["WCSS is slow to compute", "WCSS is always negative", "WCSS keeps falling as K grows", "WCSS needs labels"], 2,
    nt("Answer: C. WCSS always falls as K grows; K = number of points gives WCSS = 0.",
       "A: WCSS is quick; speed is not the problem.",
       "B: WCSS is a sum of squares, so it is never negative.",
       "D: WCSS needs no labels at all."));
  mcq(S, 2, "A point has a = 3 (own team) and b = 12 (nearest other team). What is its silhouette?", ["0.75", "−0.75", "9", "0.25"], 0,
    nt("Answer: A. s = (b − a) ÷ max(a, b) = (12 − 3) ÷ 12 = 0.75.",
       "B swaps a and b.",
       "C forgets to divide by max(a, b).",
       "D is a ÷ b, not the silhouette."));
  mcq(S, 3, "On two bent moon shapes, K-Means with K = 2 usually…", ["finds both moons exactly", "needs labels to run", "gives one team only", "cuts straight across the moons"], 3,
    nt(`Answer: D. K-Means splits half-way between two centres, a straight border, so it cuts across the moons (${pct(L.moon_acc)} right here).`,
       "A: that is what we wish, not what happens.",
       "B: K-Means never needs labels.",
       "C: with K = 2 it always makes two teams."));

  readMore(S, [["Main", BOOKS.esl + ", Sec. 14.3.11: practical issues"], ["Hands-on", BOOKS.geron + ", Ch. 9: choosing k"],
    ["Paper", "Rousseeuw (1987), Silhouettes, J. Comput. Appl. Math. 20"]],
    `${DATA.iris}. Moons and unequal blobs: synthetic data made with scikit-learn (make_moons, make_blobs).`,
    nt("ESL Section 14.3.11 discusses choosing the number of clusters.",
       "Géron Chapter 9 shows the elbow and silhouette plots in code.",
       "Rousseeuw's 1987 paper introduced the silhouette.",
       "All numbers today come from u3_numbers.py in the course materials."));
}

// =====================================================================
// LECTURE 23: Hierarchical clustering (ILO 3.3)
// =====================================================================
function lecture23() {
  const S = "Lecture 23 · Hierarchical";
  const L = N.L23, V = L.V, Ls = L.link;
  const pairs = []; [1.4, 1.5].forEach((u) => [3.3, 4.4, 4.9].forEach((v) => pairs.push(+(v - u).toFixed(2))));
  near(pairs.reduce((a, b) => a + b, 0) / 6, L.avg_last);
  near(Ls.single[3][2], 1.8); near(Ls.complete[3][2], 3.5); near(Ls.average[2][2], 1.35);
  const sz = L.sizes;

  titleSlide(S, "Hierarchical clustering: a family tree of points", 23,
    nt("Today a second way to group: build a tree of groups, from single points up to one big group.",
       "We will build one by hand on 5 petal lengths, then on the 12 flowers of Lecture 21.",
       "We will meet three ways to measure the distance between two groups: single, complete, average linkage.",
       "And we see where this method is too slow."));

  hook(S, "A family tree: siblings, cousins, the whole family", "1 tree", "every level of grouping at once",
    [["siblings"], ["cousins"], ["whole family", "hot"]], "Cut it at any level to get groups.",
    nt("Ask: in your family, who is closest to you? Brothers and sisters.",
       "Then cousins join, then the whole family at a wedding in Bandel.",
       "A family tree shows every level at once. Cut it high: one family. Cut it low: many small households.",
       "Hierarchical clustering draws such a tree for data points."),
    "Data gets a family tree too.");

  trans(S, "From K-Means: no K up front, any shape", "Last time (Lectures 21–22)", "K first; round teams only.",
    "Today (Lecture 23)", "Join closest groups; choose K later.",
    nt("K-Means needed K before it started, and it broke on bent shapes and outliers.",
       "Hierarchical clustering does not need K at the start. It builds all groupings, from n teams down to 1.",
       "We choose K at the end by cutting the tree.",
       "It uses the same Euclidean distance as Lecture 15."),
    "Why a tree?");

  cards(S, "Why a tree of groups helps", [["No K up front", "Choose after seeing the tree."], ["Shows nesting", "Teams inside teams."],
    ["Only distances needed", "Works on any distance table."]],
    nt("No K up front: look at the tree first, then decide.",
       "Nesting: species inside genus inside family; customers inside towns inside districts.",
       "It only needs the distance between every pair of points; no means are computed.",
       "That is why biologists use it to draw trees of genes and species."),
    null, { num: true, hot: 0 });

  definition(S, "Definition: agglomerative clustering", "Join the two closest groups, again and again.",
    "Input", "5 petal lengths: 1.4, 1.5, 3.3, 4.4, 4.9", "join\nclosest", "Output", "A tree; cut it for K.",
    nt("Input: 5 petal lengths (cm) taken from the Lecture 21 flowers: points 2, 1, 5, 6 and 11.",
       "Method: agglomerative (bottom-up) clustering. Every point starts as its own group.",
       "Output: a dendrogram (tree diagram). The height of each join is the distance at which two groups met.",
       "We call the five values A, B, C, D, E."));

  outcomes(S, ["Build a dendrogram by hand", "Join, note the height, repeat."], ["Compare linkages", "Single, complete, average."], "3.3", "CO3");

  unitMap(S, "Unit 3 map: 9 lectures", 2, MAP_NOTE("Today, Lecture 23: hierarchical clustering, the last grouping method of the unit."), "Today: hierarchical clustering.");

  cards(S, "The algorithm in four steps", [["Start", "Every point is a group."], ["Find", "The closest two groups."],
    ["Join", "Merge; note the distance."], ["Repeat", "Until one group is left."]],
    nt("With n points there are always n − 1 joins.",
       "'Closest two groups' needs a rule for the distance between groups. That rule is the linkage.",
       "We write down the distance of every join: that becomes the height in the tree.",
       "Formal name: agglomerative (bottom-up). The top-down version, divisive, is rarely used."),
    null, { num: true, hot: 1 });

  mathRows(S, "By hand: 5 petal lengths, single linkage", [
    ["join 1", "A + B at 0.1   (1.5 − 1.4)"],
    ["join 2", "D + E at 0.5   (4.9 − 4.4)"],
    ["join 3", "C + (D,E) at 1.1   (4.4 − 3.3)"],
    ["join 4", "(A,B) + rest at 1.8   (3.3 − 1.5)", 20, true]],
    nt("Single linkage: the distance between two groups is their closest pair of points.",
       "Join 1: the closest pair overall is A and B, 0.1 apart. Join 2: D and E, 0.5 apart.",
       "Join 3: C to (D, E) is 1.1 (to D); C to (A, B) is 1.8 (to B). 1.1 wins.",
       `Join 4: everything joins at 1.8. scipy's linkage gives the same heights: ${Ls.single.map((z) => z[2]).join(", ")}.`),
    "Now draw it as a tree.");

  picture(S, "3-23-dendrogram-5.png", "The 5 lengths on a line and the dendrogram with joins at 0.1, 0.5, 1.1 and 1.8",
    nt("Left: the 5 lengths on a number line. Right: the dendrogram.",
       "Each upside-down U is a join. Its height is the distance of that join.",
       "A and B join very low: they are almost the same flower size.",
       "Ask: where would you cut to get 2 teams? (between 1.1 and 1.8)"));

  picture(S, "3-23-linkage.png", `Team {1.4, 1.5} vs team {3.3, 4.4, 4.9}: single ${f2(Ls.single[3][2])}, complete ${f2(Ls.complete[3][2])}, average ${f2(L.avg_last)}`,
    nt("The same two teams, three ways to measure how far apart they are.",
       "Single linkage: the closest pair, 3.3 − 1.5 = 1.8. Complete linkage: the farthest pair, 4.9 − 1.4 = 3.5.",
       `Average linkage: the mean of all 6 pairs = ${pairs.reduce((a, b) => a + b, 0).toFixed(1)} ÷ 6 = ${f2(L.avg_last)}.`,
       "The rule changes the heights, and on real data it can change the teams."));

  mathRows(S, "Average linkage, worked", [
    ["6 pairs", pairs.map((v) => v.toFixed(1)).join(" + "), 18],
    ["sum", `${pairs.reduce((a, b) => a + b, 0).toFixed(1)}`],
    ["mean", `${pairs.reduce((a, b) => a + b, 0).toFixed(1)} ÷ 6 = ${f2(L.avg_last)}`, 20, true],
    ["3rd join", `C to (D,E): (1.1 + 1.6) ÷ 2 = ${f2(Ls.average[2][2])}`]],
    nt("Every point of team 1 is paired with every point of team 2: 2 × 3 = 6 pairs.",
       "1.4 to 3.3, 4.4, 4.9 gives 1.9, 3.0, 3.5. 1.5 to the same gives 1.8, 2.9, 3.4.",
       `Their mean, ${f2(L.avg_last)}, is the height of the last join under average linkage.`,
       `Under average linkage the third join (C with D, E) happens at ${f2(Ls.average[2][2])} instead of 1.1.`),
    "Now the 12 flowers of Lecture 21.");

  picture(S, "3-23-dendrogram-12.png", "Dendrogram of the 12 Lecture-21 flowers; a cut at height 1.6 gives 3 teams",
    nt("The 12 flowers of Lecture 21, average linkage, two columns (petal length and width).",
       "The red line at height 1.6 cuts 3 vertical lines, so it gives 3 teams: flowers 1 to 4, 5 to 8, 9 to 12.",
       "Same teams as the final K-Means answer of Lecture 21, but we never chose K in advance.",
       "Cut lower, at 0.5, and you get more, smaller teams."));

  cards(S, "How to read a dendrogram", [["Height", "Distance at the join."], ["Cut", "A level line gives the teams."],
    ["Long gap", "A good place to cut."]],
    nt("The vertical axis is distance. Low joins are very similar points.",
       "Draw a level line: count the vertical lines it crosses. That is K.",
       "Cut where the vertical lines are longest: the groups below are far apart.",
       "In the 12-flower tree the long gap is between about 1.4 and 2.2."),
    null, { num: true, hot: 1 });

  codeSlide(S, "Three linkages on all 150 flowers, in Python", N.py.L23,
    nt("AgglomerativeClustering builds the tree and cuts it at n_clusters = 3.",
       "We try the three linkages and print the team sizes. The real species have 50 each.",
       `Complete linkage gives ${sz.complete.join(", ")}; average gives ${sz.average.join(", ")}; single gives ${sz.single.join(", ")}.`,
       "Try it: add linkage=\"ward\", scikit-learn's default, and compare."));

  picture(S, "3-23-chaining.png", `Team sizes for k = 3: single ${sz.single.join("/")}, complete ${sz.complete.join("/")}, average ${sz.average.join("/")}`,
    nt(`When it fails 1: single linkage gives teams of ${sz.single.join(", ")}: one giant team and a team of one flower.`,
       "Reason: chaining. Single linkage joins two groups if just one pair is close, so it grows long chains.",
       "That same habit lets it follow bent shapes (Lecture 22's moons); here it hurts.",
       "Complete and average linkage resist chains but can split a big group."));

  { const W = V2.L23, k = W.n.length - 1;
    picture(S, "3-23-fails-use-instead.png", `At ${W.n[k].toLocaleString("en-IN")} points the tree takes ${W.hier[k]} s; K-Means takes ${W.km[k]} s, same quality`,
      nt(`It fails here → use this instead: big data. Synthetic data with 4 blobs; we timed both methods on our computer (your times will differ).`,
         `Hierarchical (Ward) needs every pair distance: ${W.pairs_16000.toLocaleString("en-IN")} pairs at ${W.n[k].toLocaleString("en-IN")} points. Doubling the points multiplies its time by about ${Math.round(W.hier[k] / W.hier[k - 1])}.`,
         `K-Means stays near ${W.km[k]} s, and the groups are as good: ARI ${W.km_ari[k]} vs ${W.hier_ari[k]} (ARI = agreement with the true groups, 1 = perfect).`,
         `For 100,000 customers the tree needs ${L.pairs.toLocaleString("en-IN")} distances, about 40 GB. Use the tree for a few thousand rows; K-Means beyond that.`),
); }

  table(S, "K-Means vs hierarchical clustering", [["", "K-Means", "Hierarchical"],
    ["K needed first?", "yes", "no: cut the tree"], ["Team shape", "round blobs", "depends on linkage"],
    ["Big data", "fast", "slow (all pairs)"], ["Same answer each run?", "depends on start", "yes"]],
    nt("K-Means is fast but needs K and a good start.",
       "Hierarchical needs no K and gives the same tree every run, but it is slow on big data.",
       "Its team shapes depend on the linkage: single follows chains, complete and average prefer compact teams.",
       "Common practice: try both on a sample, compare the teams."), null, { colW: [3, 3, 3] });

  bridge(S, "Lecture 24: Too many columns", "So far, 2 to 4 columns. Real data has hundreds. What goes wrong with distance then?",
    nt("Every method so far, KNN and both clusterings, uses distance.",
       "Lecture 16 hinted that distance breaks when there are many columns.",
       "Next time we see why, with numbers, and two ways out: keep the best columns or build new ones.",
       "Homework: draw the complete-linkage dendrogram of 1.4, 1.5, 3.3, 4.4, 4.9."));

  threeThings(S, [["Join the closest", "Repeat until one group."], ["Linkage decides", "Single, complete, average."],
    ["Cut the tree", "A level line gives K teams."]],
    nt("Ask three students to say one each in their own words.",
       "1: agglomerative clustering starts with single points and joins the two closest groups, n − 1 times.",
       `2: linkage is the group distance: closest pair, farthest pair or mean of pairs (1.8, 3.5, ${f2(L.avg_last)} in our example).`,
       "3: the dendrogram holds every K; cut it with a level line where the gap is long."));

  mcq(S, 1, "Under COMPLETE linkage, the distance between {1, 2} and {6, 9} is…", ["1", "4", "6", "8"], 3,
    nt("Answer: D. Complete linkage uses the farthest pair: 9 − 1 = 8.",
       "A is not a distance between the two groups (it is inside a group).",
       "B is single linkage: the closest pair, 6 − 2 = 4.",
       "C is average linkage: (5 + 8 + 4 + 7) ÷ 4 = 6."));
  mcq(S, 2, "In a dendrogram, what does the height of a join show?", ["how many points joined", "the distance between the two groups", "the order of the rows", "the team's mean value"], 1,
    nt("Answer: B. The height is the distance at which the two groups were joined.",
       "A: the number of points is not shown by height.",
       "C: row order is only the left-to-right order of the leaves.",
       "D: no means are computed in single or complete linkage."));
  mcq(S, 3, "Which linkage tends to make long chains and one giant team?", ["single", "complete", "average", "none of them"], 0,
    nt(`Answer: A. Single linkage joins groups if just one pair is close, so chains grow (iris: ${sz.single.join(", ")}).`,
       "B: complete linkage uses the farthest pair, which resists chains.",
       "C: average linkage also resists chains, though less than complete.",
       "D: single linkage clearly does it, as our Python showed."));

  readMore(S, [["Main", BOOKS.esl + ", Sec. 14.3.12: hierarchical clustering"], ["Also", BOOKS.murphy + ", Sec. 25.5"],
    ["Hands-on", "scikit-learn user guide, 'Hierarchical clustering' (AgglomerativeClustering, scipy dendrogram)"]],
    `${DATA.iris}. Timing test: synthetic blobs (make_blobs).`,
    nt("ESL Section 14.3.12 covers agglomerative clustering and the three linkages, with dendrograms.",
       "Murphy Section 25.5 explains hierarchical clustering with a probabilistic view.",
       "The scikit-learn guide shows how linkage changes the teams on toy shapes.",
       "All numbers today come from u3_numbers.py and scipy's linkage function."));
}

// =====================================================================
// LECTURE 24: Curse of dimensionality; selection vs extraction (ILO 3.4)
// =====================================================================
function lecture24() {
  const S = "Lecture 24 · Curse of dimensionality";
  const L = N.L24, E = L.edge;
  Object.entries(E).forEach(([d, v]) => near(Math.pow(0.1, 1 / Number(d)), v, 1e-3));
  const acc13 = outNum("L24", /13 real\s+accuracy ([\d.]+)/), accNoise = outNum("L24", /\(500 noise\)\s+accuracy ([\d.]+)/),
    accSel = outNum("L24", /keep best 5\s+accuracy ([\d.]+)/);
  const fs_ = L.f_scores, top5 = L.kept5;
  const short = (n) => n.replace("od280/od315_of_diluted_wines", "od280/od315").replace("color_intensity", "colour intensity");

  titleSlide(S, "Too many columns: the curse of dimensionality", 24,
    nt("Today we move from grouping rows to shrinking columns.",
       "First the problem: with many columns, distance stops working. This is the curse of dimensionality.",
       "Then two ways out: keep the best columns (selection) or build a few new ones (extraction).",
       "Data: the wine data in scikit-learn, 178 wines, 13 measured columns."));

  hook(S, "Comparing 40 mobile plans? You check 3 columns", "40 → 3", "price, data per day, validity",
    [["price"], ["data/day"], ["validity", "hot"]], "The other 37 columns mostly add noise.",
    nt("Ask: when you recharge, how many things do you compare? Price, data per day, days of validity.",
       "A plan page may list 40 details: roaming, caller tunes, app offers. You ignore most of them.",
       "Your brain does dimensionality reduction: few columns, same decision.",
       "Machines need to do this too, and today we see why."),
    "Machines need this too.");

  trans(S, "From grouping by distance to fixing distance", "Last time (Lectures 21–23)", "Grouping by distance, few columns.",
    "Today (Lecture 24)", "Many columns break distance. Shrink them.",
    nt("K-Means, hierarchical clustering and KNN all measure Euclidean distance.",
       "Lecture 16 warned: KNN gets worse when there are many columns. That was the curse of dimensionality.",
       "Today we see the curse with numbers, and the two cures.",
       "The cure called extraction leads to PCA in Lectures 25 and 26."),
    "Why does this matter?");

  cards(S, "Why many columns hurt", [["Space empties", "Data covers little of it."], ["Near ≈ far", "Distances look alike."],
    ["Noise piles up", "Useless columns drown signal."]],
    nt("Each new column is a new direction. The space grows very fast; the data does not.",
       "In high dimensions the nearest and the farthest point are almost the same distance away.",
       "Useless columns add random distance and hide the useful ones.",
       "All three hurt distance-based methods first: KNN and clustering."),
    null, { num: true, hot: 1 });

  definition(S, "Definition: dimensionality reduction", "Keep or build a few useful columns.",
    "Input", "Wine: 13 real + 500 noise columns.", "select or\nextract", "Output", `5 columns: accuracy ${f3(accNoise)} → ${f3(accSel)} (one seed).`,
    nt("Input: the 13 wine columns plus 500 random noise columns we add on purpose.",
       `With all 513 columns, KNN gets only ${f3(accNoise)} test accuracy (one seed). Keeping the best 5 columns gives ${f3(accSel)}.`,
       "Formal names: feature selection (keep some old columns) and feature extraction (make new columns).",
       "The 'curse of dimensionality' is a name from Richard Bellman (1961)."));

  outcomes(S, ["Explain the curse", "Empty space; distances look alike."], ["Choose selection or extraction", "Keep columns or build new ones."], "3.4", "CO3");

  unitMap(S, "Unit 3 map: 9 lectures", 3, MAP_NOTE("Today, Lecture 24: why many columns hurt, and the two ways to shrink them."), "Today: the curse of dimensionality.");

  picture(S, "3-24-edge.png", `To catch 10% of uniform data the box edge is 0.1 in 1-D, ${E["10"]} in 10-D, ${E["100"]} in 100-D`,
    nt("Imagine data spread evenly in a box of side 1. We want a small box that holds 10% of it.",
       `In 1-D that is 10% of the line. In 2-D the square needs side √0.1 = ${E["2"]}.`,
       `In 10-D the side is 0.1^(1/10) = ${E["10"]}: ${Math.round(E["10"] * 100)}% of each side, not small at all. In 100-D: ${E["100"]}.`,
       "So in high dimensions 'local neighbours' are not local. KNN's whole idea weakens."));

  mathRows(S, "The edge rule, worked", [
    ["rule", "edgeᵈ = 0.1  →  edge = 0.1^(1/d)"],
    ["d = 2", `√0.1 = ${E["2"]}`],
    ["d = 10", `0.1^(0.1) = ${E["10"]}`],
    ["d = 100", `0.1^(0.01) = ${E["100"]}`, 20, true]],
    nt("A box with edge e in d dimensions has volume eᵈ (e times itself d times).",
       "We want volume 0.1, so e = 0.1^(1/d). d = number of columns (dimensions).",
       "Check on a calculator: 0.1 to the power 0.1 is about 0.794.",
       "This needs no data: it is pure geometry. The next picture uses random data."),
    "Distances also stop telling points apart.");

  picture(S, "3-24-distances.png", `Contrast (farthest − nearest) ÷ nearest falls from ${L.ratio[0]} in 1-D to ${L.ratio[L.ratio.length - 1]} in 1000-D`,
    nt("500 random points and one query point, in d dimensions (numpy, seed 0).",
       "Contrast = (farthest distance − nearest distance) ÷ nearest distance.",
       `In 1-D the farthest is hundreds of times farther than the nearest. In 1000-D the farthest is only ${Math.round(L.ratio[L.ratio.length - 1] * 100)}% farther.`,
       "When near and far look alike, 'nearest neighbour' means little."));

  picture(S, "3-24-noise.png", `KNN on wine: ${pct(L.noise_acc[0])} with 13 columns, about ${pct(L.noise_acc[5], 0)} with 500 noise columns added`,
    nt("Real data now: the 13 wine columns, plus random noise columns that carry no information.",
       `KNN (k = 5, scaled) falls from ${pct(L.noise_acc[0])} to ${pct(L.noise_acc[5])} at 500 noise columns (mean of 5 seeds).`,
       `With only 10 noise columns it reads ${pct(L.noise_acc[1])}: a small test set (45 wines) can wobble by luck. The big trend is clear.`,
       "The useless columns add random distance that drowns the useful ones."));

  cards(S, "Two ways out", [["Feature selection", "Keep the best existing columns."], ["Feature extraction", "Build a few new columns from all."]],
    nt("Selection: score each column, keep the top few, drop the rest. The kept columns keep their names.",
       "Extraction: make new columns, each a mix of the old ones. Example: 'size' = a mix of length, width, height.",
       "Selection is easy to explain. Extraction can pack more information into fewer columns.",
       "Today: selection with numbers. Lecture 25: extraction with PCA."),
    "Selection on the wine data.", { pink: 1, h: 2.6 });

  picture(S, "3-24-fscore.png", `ANOVA F-scores of the 13 wine columns; the top 5 are kept: ${top5.map(short).join(", ")}`,
    nt("SelectKBest scores each column alone with the ANOVA F-score.",
       "F-score = how far apart the three wine classes' means are, compared with the spread inside each class.",
       `Top 5: ${top5.map(short).join(", ")}.`,
       "Labels are used here: this selection is supervised. Extraction with PCA (next) needs no labels."));

  mathRows(S, "Selection on wine: keep the top 5", [
    ["1, 2", `flavanoids ${f1(fs_.flavanoids)},  proline ${f1(fs_.proline)}`],
    ["3, 4", `od280/od315 ${f1(fs_["od280/od315_of_diluted_wines"])},  alcohol ${f1(fs_.alcohol)}`],
    ["5", `colour intensity ${f1(fs_.color_intensity)}`],
    ["dropped", `hue ${f1(fs_.hue)} … magnesium ${f1(fs_.magnesium)}`, 18, true]],
    nt("The five highest F-scores are kept; the other eight columns are dropped.",
       `Hue (${f1(fs_.hue)}) just misses the cut. Magnesium (${f1(fs_.magnesium)}) separates the wines least.`,
       "The 500 noise columns score near 0, so they are never kept.",
       `Result: ${f3(accSel)} accuracy with 5 columns, higher than ${f3(acc13)} with all 13.`),
    "Extraction, a preview.");

  table(S, "Selection vs extraction", [["", "Selection", "Extraction"],
    ["Columns kept", "some old ones", "new mixes"], ["Easy to explain?", "yes", "harder"],
    ["Uses all columns?", "no", "yes"], ["Example", "SelectKBest", "PCA (Lecture 25)"]],
    nt("Selection keeps original columns, so a doctor or shopkeeper can still read them.",
       "Extraction mixes all columns into new ones, so it can keep more information in fewer numbers.",
       "Both reduce noise and speed up later models.",
       "Pick selection when names matter; extraction when compactness matters."), null, { colW: [3, 3, 3] });

  codeSlide(S, "Noise columns and selection, in Python", N.py.L24,
    nt("We add 500 columns of random numbers to the 13 wine columns.",
       "The pipeline scales, keeps k columns by F-score, and runs KNN with k = 5.",
       `One seed: 13 real columns ${f3(acc13)}; all 513 ${f3(accNoise)}; best 5 of 513 ${f3(accSel)}.`,
       "Selection is fitted inside the pipeline on training rows only, so the test set stays unseen (Lecture 5)."));

  { const W = V2.L24;
    picture(S, "3-24-fails-use-instead.png", `KNN: ${f3(W.real)} on 30 real columns, ${f3(W.noisy)} with ${W.n_noise} random columns, ${f3(W.select)} after selecting ${W.k}`,
      nt(`It fails here → use this instead. Real breast cancer data: 569 patients, 30 measurements. KNN (k = 5) scores ${f3(W.real)} (5-fold CV).`,
         `We add ${W.n_noise} columns of pure random numbers. Every distance now carries random noise, and KNN drops to ${f3(W.noisy)}.`,
         `Fix with today's idea: select the ${W.k} columns with the best F-score first (inside the pipeline). KNN climbs back to ${f3(W.select)}.`,
         "This is the curse of dimensionality in one picture: more columns is not more information.")); }

  cards(S, "When selection fails", [["One at a time", "F-score judges each column alone."], ["Pairs missed", "Two weak columns, strong together."],
    ["Fix", "Try extraction; test the model."]],
    nt("When it fails: the F-score looks at one column at a time.",
       "Two columns can be useless alone but useful together, like the length and width that make an area.",
       "Selection may drop both. Extraction, which mixes columns, can keep their joint information.",
       "Always check the final model on a test set, not only the column scores."),
    null, { num: true, hot: 1 });

  bridge(S, "Lecture 25: PCA, by hand", "Extraction's classic method: find the direction where the data spreads most.",
    nt("PCA (principal component analysis) builds new columns that are mixes of the old ones.",
       "The first new column points where the data spreads most; it keeps the most information.",
       "Next time we do PCA by hand on 6 flowers, with a 2 × 2 covariance matrix.",
       "Revise: mean, standard deviation, and multiplying a 2 × 2 matrix by a vector."));

  threeThings(S, [["Curse", "Space empties; near ≈ far."], ["Selection", "Keep the best old columns."],
    ["Extraction", "Build a few new columns."]],
    nt("Ask three students to say one each in their own words.",
       `1: with many columns, data gets sparse and distances look alike (10-D box edge ${E["10"]}).`,
       `2: selection keeps the most useful columns, for example by F-score (wine: ${f3(accSel)} with 5 of 513).`,
       "3: extraction makes new mixed columns; PCA is next."));

  mcq(S, 1, "Why does KNN get worse when we add hundreds of useless columns?", ["distances become alike and noisy", "KNN cannot read numbers", "the labels change", "training takes zero time"], 0,
    nt("Answer: A. Noise columns add random distance, so near and far neighbours look alike.",
       "B: KNN reads numbers fine; the numbers are the problem.",
       "C: the labels are the same; only columns were added.",
       "D: KNN has almost no training, but that is not why accuracy falls."));
  mcq(S, 2, "In 2-D, a square must hold 25% of evenly spread data. Its edge is…", ["0.25", "0.125", "0.5", "0.0625"], 2,
    nt("Answer: C. edge² = 0.25, so edge = √0.25 = 0.5.",
       "A forgets that area = edge × edge.",
       "B halves 0.25 instead of taking the square root.",
       "D squares 0.25 instead of taking the root."));
  mcq(S, 3, "Which is feature EXTRACTION, not selection?", ["keep the 5 highest F-scores", "build new columns that mix all old ones", "drop the magnesium column", "keep columns a doctor names"], 1,
    nt("Answer: B. Extraction builds new columns from the old ones, like PCA.",
       "A: keeping top-scored columns is selection.",
       "C: dropping a column is selection too.",
       "D: an expert choosing columns is still selection."));

  readMore(S, [["Main", BOOKS.esl + ", Sec. 2.5: local methods in high dimensions"], ["Also", BOOKS.bishop + ", Sec. 1.4"],
    ["Hands-on", BOOKS.geron + ", Ch. 8"]],
    `${DATA.wine}; ${DATA.cancer}. Noise columns: numpy random numbers.`,
    nt("ESL Section 2.5 has the edge-length example and the curse of dimensionality.",
       "Bishop Section 1.4 shows the curse with pictures of growing grids.",
       "Géron Chapter 8 introduces dimensionality reduction and its main approaches.",
       "All numbers today come from u3_numbers.py."));
}

// =====================================================================
// LECTURE 25: PCA by hand (ILO 3.5)
// =====================================================================
function lecture25() {
  const S = "Lecture 25 · PCA by hand";
  const L = N.L25, Z = L.Z, r = L.r, lam = L.lam;
  const prodSum = L.prod.reduce((a, b) => a + b, 0);
  near(prodSum / 6, r, 2e-3); near(1 + r, lam[0]); near(1 - r, lam[1]);
  near(0.7071 * (Z[0][0] + Z[0][1]), L.z1[0], 2e-3);
  near((L.X[0][0] - L.mean[0]) / L.sd[0], Z[0][0]);

  titleSlide(S, "PCA by hand: find the long axis", 25,
    nt("Today the classic extraction method: principal component analysis (PCA).",
       "We do every step by hand on 6 real iris flowers with 2 numbers each.",
       "Steps: standardise, covariance, eigenvalues, eigenvectors, project, measure what is kept.",
       "Next lecture we let scikit-learn do it on 13 and 64 columns."));

  hook(S, "Kurta sizes: chest and length rise together", "2 → 1", "S, M, L tells both numbers at once",
    [["S"], ["M"], ["L", "hot"]], "PCA finds that one number from data.",
    nt("Ask: when you buy a kurta, do you give the shop two numbers, chest and length? Usually one letter: M or L.",
       "That works because chest and length rise together. One 'size' number carries most of both.",
       "PCA finds such a combined number from data, with no tailor needed.",
       "Today we find it for flowers: sepal length and petal length."),
    "Data has a 'size' too.");

  trans(S, "From extraction in words to PCA in numbers", "Last time (Lecture 24)", "Extraction: new mixed columns.",
    "Today (Lecture 25)", "PCA: the mix with most spread.",
    nt("Lecture 24 named two cures for too many columns: selection and extraction.",
       "Extraction builds new columns that mix the old ones. But which mix?",
       "PCA's answer: the mix along which the data spreads the most. Spread = information.",
       "We need two maths tools: covariance and eigenvectors. Both fit on one slide each."),
    "Why does PCA matter?");

  cards(S, "Why PCA is worth learning", [["Fewer numbers", "Same story, less storage."], ["Pictures", "13-D data seen in 2-D."],
    ["Less noise", "Drop tiny directions."]],
    nt("Fewer numbers: faster models, smaller files.",
       "Pictures: we cannot see 13 dimensions, but we can plot the first 2 principal components.",
       "Less noise: the smallest directions often hold mostly measurement noise.",
       "PCA is the base of face recognition (eigenfaces), compression and many data pipelines."),
    null, { num: true, hot: 0 });

  definition(S, "Definition: principal component analysis", "PCA finds new axes along which the data spreads most.",
    "Input", "6 flowers, 2 lengths each.", "PCA\nkeep 1", "Output", `1 number per flower; keeps ${pct(L.kept)}.`,
    nt("Input: 6 real iris flowers, 2 numbers each: sepal length and petal length in cm.",
       "Method: PCA. Find the long axis of the cloud; keep only the position along it.",
       `Output: 1 number per flower, which keeps ${pct(L.kept)} of the total spread.`,
       "Formal names: the new axes are principal components; the kept number is the score on PC1."));

  outcomes(S, ["Standardise and find covariance", "Average of products."], ["Find eigenvectors", "And eigenvalues of a 2 × 2."], "3.5", "CO3");

  unitMap(S, "Unit 3 map: 9 lectures", 4, MAP_NOTE("Today, Lecture 25: PCA by hand, the classic extraction method."), "Today: PCA by hand.");

  video(S, "Watch: PCA on 6 iris flowers (88 s)", "3-25-pca-animation.mp4", "3-25-pca-animation-cover.png",
    nt("Play the video once. It has no sound: you narrate.",
       "10 steps: data, centre, scale, covariance, try lines, long axis, rotate, drop, shadow, kept; then a recap.",
       "The same 6 flowers and numbers are on the next slides, worked by hand.",
       "Pause at step 5 (try lines): ask where the spread of the shadows is biggest."));

  figure(S, "The animation in six frames", "3-25-pca-animation-contact-sheet.png", "Six key frames of the PCA animation",
    nt("Six key frames for the PDF and for revision.",
       "1: standardised points. 2: covariance. 3: the spinning line. 4: rotated. 5: short axis dropped. 6: spread kept.",
       "Ask a student to retell PCA from these six pictures.",
       "Now each step with pen and paper."), null, CONTACT);

  mathRows(S, "Step 1: centre and standardise", [
    ["flowers 1–3", L.X.slice(0, 3).map((x) => `(${f1(x[0])}, ${f1(x[1])})`).join("  "), 18],
    ["flowers 4–6", L.X.slice(3).map((x) => `(${f1(x[0])}, ${f1(x[1])})`).join("  "), 18],
    ["mean, σ", `mean (${L.mean.join(", ")}), σ (${f3(L.sd[0])}, ${f3(L.sd[1])})`, 18],
    ["flower 1", `((5.5−5.9) ÷ ${f3(L.sd[0])}, (3.8−4.4) ÷ ${f3(L.sd[1])})`, 18],
    ["z of flower 1", `(${f3(Z[0][0])}, ${f3(Z[0][1])})`, 20, true]],
    nt("The 6 flowers are rows 80, 82, 84, 99, 123 and 145 of scikit-learn's iris data: (sepal length, petal length) in cm.",
       "Centre: subtract each column's mean (5.9 and 4.4). Standardise: divide by each column's σ (sigma, standard deviation).",
       "We divide by n = 6 when computing σ, as numpy's default does.",
       "Now both columns have mean 0 and spread 1, so neither column wins just by its units."),
    "Step 2: do the two numbers rise together?", { step: 0.66 });

  mathRows(S, "Step 2: covariance = average of products", [
    ["z₁ × z₂", L.prod.map(f3).join("  "), 17],
    ["sum", f3(prodSum)],
    ["÷ 6", `${f3(prodSum)} ÷ 6 = ${f3(r)}`, 20, true],
    ["C", `[[1, ${f3(r)}], [${f3(r)}, 1]]`]],
    nt("For each flower multiply its two z-values. Positive product: both above or both below average.",
       `Average of the 6 products = ${f3(r)}. For standardised data this is the covariance, and also the correlation r.`,
       "The covariance matrix C has 1 on the diagonal (each column with itself) and r off it.",
       `r = ${f3(r)} is close to 1: long sepals come with long petals.`),
    "Step 3: the special directions of C.");

  mathRows(S, "Step 3: eigenvalues of a 2 × 2", [
    ["solve", "det(C − λI) = 0"],
    ["expand", `(1 − λ)² − ${f3(r)}² = 0`],
    ["so", `1 − λ = ±${f3(r)}`],
    ["λ₁, λ₂", `${f3(lam[0])} and ${f3(lam[1])}`, 20, true]],
    nt("An eigenvector u of C is a direction that C only stretches: C u = λ u. λ (lambda) is the eigenvalue, the stretch.",
       "To find λ: det(C − λI) = 0, where I is the identity matrix and det is the determinant (ad − bc for a 2 × 2).",
       `Here (1 − λ)(1 − λ) − r·r = 0, so λ = 1 ± r = ${f3(lam[0])} or ${f3(lam[1])}.`,
       "Each eigenvalue is the spread of the data along its eigenvector."),
    "Step 4: the directions themselves.");

  mathRows(S, "Step 4: eigenvectors (the new axes)", [
    ["λ₁ = " + f3(lam[0]), `−${f3(r)}·a + ${f3(r)}·b = 0  →  a = b`],
    ["unit length", "u₁ = (1, 1) ÷ √2 = (0.707, 0.707)", 18, true],
    ["λ₂ = " + f3(lam[1]), "a = −b  →  u₂ = (−0.707, 0.707)"],
    ["check", `C u₁ = (${f3(1 + r)} × 0.707, same) = λ₁ u₁`, 17]],
    nt("Put λ₁ into (C − λ₁I) u = 0. The first row says −r·a + r·b = 0, so a = b.",
       "Make it length 1: divide (1, 1) by √2. That is u₁, the first principal component: the long axis at 45°.",
       "u₂ = (−0.707, 0.707) is at right angles to u₁: the short axis.",
       "Check: C times u₁ gives 1.803 × u₁. So u₁ is truly an eigenvector."),
    "Step 5: project each flower.");

  mathRows(S, "Step 5: project, then measure what is kept", [
    ["flower 1", `0.707 × (${f3(Z[0][0])}) + 0.707 × (${f3(Z[0][1])})`, 18],
    ["its score", `z₁ = ${f3(L.z1[0])}`, 20, true],
    ["all 6", L.z1.map(f3).join("  "), 17],
    ["kept", `λ₁ ÷ (λ₁ + λ₂) = ${f3(lam[0])} ÷ 2 = ${pct(L.kept)}`, 18, true]],
    nt("The score of a flower on PC1 is the dot product of its z-values with u₁.",
       `Flower 1 gets ${f3(L.z1[0])}. Small flowers get negative scores, big ones positive.`,
       `The spread of these 6 scores is ${f3(L.var_z1)} = λ₁. Total spread is λ₁ + λ₂ = 2 (two standardised columns).`,
       `So one number keeps ${pct(L.kept)} of the spread. We lose ${pct(1 - L.kept)}.`),
    "Same answer in numpy.");

  codeSlide(S, "PCA by hand, checked with numpy", N.py.L25,
    nt("This is the same maths in numpy: standardise, covariance, eigen-decomposition.",
       "np.linalg.eigh returns the eigenvalues smallest first, so we take the last one.",
       `Output matches our hand work: r = ${f3(r)}, λ = ${f3(lam[0])} and ${f3(lam[1])}, kept ${f3(L.kept)}.`,
       "The sign of an eigenvector can flip; we fix it to point up-right. The scores just change sign."));

  picture(S, "3-25-interactive.png", "Picture of the interactive page: the line at 30 degrees keeps 84.8%; 45 degrees keeps 90.1%",
    nt("Open 3-25-pca-interactive.html (04_visuals) in any browser; it needs no internet.",
       "Students drag the slider to turn the line. The page shows each flower's shadow and the % of spread kept.",
       `At 30° the line keeps ${pct((1 + r * Math.sin(Math.PI / 3)) / 2)}. At 45° it keeps ${pct(L.kept)}, the most. At 135° only ${pct(1 - L.kept)}.`,
       "Ask: why is the best angle exactly 45°? (Both columns are standardised and equally important.)"));

  picture(S, "3-25-failure-unscaled.png", `Wine data: unscaled PCA puts ${pct(L.wine_raw_pc1)} in PC1, almost all proline; scaled PCA puts ${pct(L.wine_sc_pc1)}`,
    nt("When it fails 1: forget to standardise. Wine's proline runs from 278 to 1680; hue from 0.48 to 1.71.",
       `Unscaled PCA says PC1 keeps ${pct(L.wine_raw_pc1)}, which sounds great, but PC1 is just proline (weight ${f4(L.wine_raw_top_w)}).`,
       `After standardising, PC1 keeps ${pct(L.wine_sc_pc1)} and mixes many columns.`,
       "Rule: standardise before PCA unless all columns share the same unit and scale."));

  { const W = V2.L25;
    picture(S, "3-25-fails-use-instead.png", `On a curve, PCA keeps order ${f2(W.rho_pca)}; a non-linear method keeps ${f2(W.rho_nl)}`,
      nt("It fails here → use this instead. Synthetic data: 200 points on a curved band, coloured dark to light along the curve.",
         `PCA can only project onto a straight line (PC1). Both ends of the curve land on the same scores: order kept ${f2(W.rho_pca)} (1 = perfect order).`,
         `A non-linear method follows the curve and keeps the order: ${f2(W.rho_nl)}. Such methods are beyond our syllabus; we only name the idea.`,
         "Lesson: PCA is the right tool when the data lies near a flat line or plane, not on a bend.")); }

  cards(S, "More limits of PCA", [["Straight axes only", "Curves need other tools."], ["Spread ≠ useful", "Spread may be noise."],
    ["Hard to name", "PC1 is a mix."]],
    nt("PCA only finds straight directions. Data on a curve (like the moons of Lecture 22) is not well summarised.",
       "PCA keeps spread, not class information. The direction that separates classes may have small spread.",
       "A principal component mixes every column, so it is harder to explain than a selected column.",
       "These are reasons to check results, not reasons to avoid PCA."),
    null, { num: true, hot: 1 });

  bridge(S, "Lecture 26: PCA in scikit-learn", "Wine has 13 columns, digits 64. How many components should we keep, and what do we lose?",
    nt("By hand, 2 columns was enough. Real data has many more.",
       "Next time: scikit-learn's PCA, the explained variance ratio, a 2-D picture of wine, and reconstruction error.",
       "We also rebuild handwritten digits from a few numbers.",
       "Homework: redo today's steps with r = 0.6. What share is kept?"));

  threeThings(S, [["Standardise first", "Then covariance C."], ["Eigenvectors = axes", "Eigenvalue = spread."],
    ["Keep the top ones", "Kept = λ₁ ÷ total."]],
    nt("Ask three students to say one each in their own words.",
       "1: centre and scale every column, then average the products to get C.",
       "2: solve det(C − λI) = 0; each eigenvector is a new axis and its eigenvalue the spread along it.",
       `3: project onto the top eigenvectors; share kept = λ₁ ÷ (λ₁ + λ₂) = ${pct(L.kept)} here.`));

  mcq(S, 1, "Two standardised columns have correlation r = 0.6. What are the eigenvalues of C?", ["0.6 and 0.4", "1.6 and 0.4", "1.0 and 1.0", "0.36 and 1.64"], 1,
    nt("Answer: B. For C = [[1, r], [r, 1]], λ = 1 ± r = 1.6 and 0.4.",
       "A uses r and 1 − r: these do not add up to 2, the total spread.",
       "C would be true only if r = 0.",
       "D squares r by mistake."));
  mcq(S, 2, "Eigenvalues are 1.8 and 0.2. What share of the spread does PC1 keep?", ["18%", "20%", "80%", "90%"], 3,
    nt("Answer: D. Kept = 1.8 ÷ (1.8 + 0.2) = 0.9 = 90%.",
       "A divides 1.8 by 10 instead of by the total.",
       "B reports the second eigenvalue, the part lost.",
       "C is a guess that ignores the formula."));
  mcq(S, 3, "Why must we standardise before PCA on the wine data?", ["PCA needs labels", "PCA cannot run on 13 columns", "the biggest-range column takes over", "standardising adds new rows"], 2,
    nt(`Answer: C. Proline's range (278 to 1680) dwarfs the others, so unscaled PC1 is just proline (${pct(L.wine_raw_pc1)}).`,
       "A: PCA never uses labels.",
       "B: PCA runs on any number of columns.",
       "D: standardising changes values, not the number of rows."));

  readMore(S, [["Main", BOOKS.bishop + ", Sec. 12.1"], ["Also", BOOKS.esl + ", Sec. 14.5.1"],
    ["Hands-on", BOOKS.geron + ", Ch. 8: PCA"]],
    `${DATA.iris}; ${DATA.wine}. Curved band: synthetic. Video watermark: the lecturer's own photo.`,
    nt("Bishop Section 12.1 derives PCA as maximum spread (variance) and as minimum error.",
       "ESL Section 14.5.1 shows principal components with pictures.",
       "Géron Chapter 8 links the maths to scikit-learn's PCA class.",
       "The animation, the interactive page and their number files are in 04_visuals."));
}

// =====================================================================
// LECTURE 26: PCA in scikit-learn (ILO 3.6)
// =====================================================================
function lecture26() {
  const S = "Lecture 26 · PCA in sklearn";
  const L = N.L26, cum = L.cum, rat = L.ratio;
  near(cum[1], outNum("L26", /kept: ([\d.]+)/), 1e-3);
  near(L.rec[2], outNum("L26", /reconstruction error: ([\d.]+)/), 1e-3);
  assert(outNum("L26", /for 95%: (\d+)/) === L.k95);
  near(Math.abs(N.L25.z2[0]), L.err1, 1e-3);
  const SHORT = { "od280/od315_of_diluted_wines": "od280", total_phenols: "phenols", nonflavanoid_phenols: "nonflav. phenols", malic_acid: "malic acid" };
  const loads = L.names.map((n, i) => [SHORT[n] || n, L.load1[i]]).sort((a, b) => b[1] - a[1]);

  titleSlide(S, "PCA in scikit-learn: how many components?", 26,
    nt("Last time we did PCA by hand on 2 columns. Today: real, wide data in scikit-learn.",
       "Three questions: how much does each component keep, how many should we keep, and what do we lose?",
       "Data: wine (178 × 13) and handwritten digits (1,797 images of 64 pixels).",
       "Tools: PCA, explained_variance_ratio_, transform and inverse_transform."));

  hook(S, "Like sending a lighter photo on WhatsApp", "64 → 20", `numbers per digit image, ${pct(L.dig_cum["20"])} kept`,
    [["k = 2"], ["k = 10"], ["k = 20", "hot"]], "Smaller, and it still looks the same.",
    nt("Ask: WhatsApp shrinks your photo before sending. Do your friends notice? Rarely.",
       "It throws away detail the eye does not need. PCA does something similar with numbers.",
       `A handwritten digit has 64 pixel numbers. 20 PCA numbers keep ${pct(L.dig_cum["20"])} of the spread of all digits.`,
       "Today we choose how many to keep, and measure what we lose."),
    "Today: how many to keep?");

  trans(S, "From 2 columns by hand to 13 in Python", "Last time (Lecture 25)", "PCA by hand: 2 columns, kept 90.1%.",
    "Today (Lecture 26)", "scikit-learn on 13 and 64 columns.",
    nt("Lecture 25: standardise, covariance, eigenvectors, project; 2 columns became 1.",
       "With 13 columns the covariance matrix is 13 × 13. Nobody solves that by hand.",
       "scikit-learn does the same steps and reports how much each component keeps.",
       "We still standardise first, for the reason we saw with proline."),
    "Why scikit-learn's PCA?");

  cards(S, "Why we need more than the hand method", [["Wide data", "13, 64, 1000s of columns."], ["Choose k", "Using the ratio kept."],
    ["Check the loss", "Rebuild and compare."]],
    nt("Real data is wide: a wine has 13 measurements, a small image 64 pixels, a song thousands of numbers.",
       "We need a rule to choose k, the number of components to keep: the explained variance ratio.",
       "And we need to measure what we lost: reconstruction error.",
       "All three take one or two lines in scikit-learn."),
    null, { num: true, hot: 1 });

  definition(S, "Definition: PCA with k components", "PCA learns k new axes; each row becomes k numbers.",
    "Input", "178 wines × 13 columns, standardised.", "PCA(2)", "Output", `178 × 2; keeps ${pct(cum[1])}.`,
    nt("Input: the wine data, 178 wines, 13 chemical measurements, each standardised.",
       "Method: PCA(n_components=2).fit(X), then transform(X).",
       `Output: every wine is now 2 numbers. Together they keep ${pct(cum[1])} of the spread.`,
       "Formal name: explained variance ratio, the share of total spread each component keeps."));

  outcomes(S, ["Read explained_variance_ratio_", "Pick k for 90% or 95%."], ["Measure reconstruction error", "Rebuild and compare."], "3.6", "CO3");

  unitMap(S, "Unit 3 map: 9 lectures", 5, MAP_NOTE("Today, Lecture 26: PCA on real data with scikit-learn."), "Today: PCA in scikit-learn.");

  cards(S, "The three calls you need", [["fit(X)", "Learn the axes.", true], ["transform(X)", "Rows → k numbers.", true],
    ["inverse_transform", "k numbers → rows.", true]],
    nt("fit learns the mean and the principal axes (components_) from the training rows.",
       "transform projects each row onto the k axes: each row becomes k numbers (its scores).",
       "inverse_transform goes back: from k numbers to the original columns, with some loss.",
       "explained_variance_ratio_ tells how much spread each axis keeps."),
    "How much does each component keep?", { num: true, hot: 0, headSize: 17 });

  picture(S, "3-26-scree.png", `Explained variance ratio for wine: PC1 ${pct(rat[0])}, PC2 ${pct(rat[1])}; running total reaches 90% at k = ${L.k90}, 95% at k = ${L.k95}`,
    nt(`Each bar is one component's share. PC1 keeps ${pct(rat[0])}, PC2 ${pct(rat[1])}, PC3 ${pct(rat[2])}.`,
       `The line is the running total: ${pct(cum[1])} after 2, ${pct(cum[L.k90 - 1])} after ${L.k90}, ${pct(cum[L.k95 - 1])} after ${L.k95}.`,
       "Common rule: keep enough components for 90% or 95% of the spread.",
       "Formal name of the bar chart: scree plot."));

  table(S, "Choose k from the running total", [["k", "running total kept", "columns saved"],
    ...[1, 2, 3, 5, L.k90, L.k95, 13].map((k) => [String(k), pct(cum[k - 1]), String(13 - k)])],
    nt("The same running total as a table.",
       `For pictures: k = 2 (${pct(cum[1])}). For a model: k = ${L.k90} (90%) or ${L.k95} (95%).`,
       "scikit-learn picks k for you with PCA(n_components=0.95).",
       "k = 13 keeps everything and saves nothing."), null, { colW: [2, 4, 3], rowH: 0.4 });

  picture(S, "3-26-wine-2d.png", `178 wines in 2-D (PC1, PC2), coloured by class only after PCA; the 3 classes sit apart`,
    nt("Every wine as 2 numbers: its scores on PC1 and PC2.",
       "PCA never saw the class labels. We coloured the dots afterwards, only to check.",
       "The three wine classes sit in three areas: PCA kept the main differences.",
       `But only ${pct(cum[1])} of the spread is in this picture. Some overlap may vanish in more dimensions.`));

  mathRows(S, "What PC1 is made of (loadings)", [
    ["biggest +", loads.slice(0, 3).map((x) => `${x[0]} ${f3(x[1])}`).join(", "), 16],
    ["biggest −", loads.slice(-2).map((x) => `${x[0]} ${f3(x[1])}`).join(", "), 16],
    ["near 0", `ash ${f3(L.load1[2])}`, 18],
    ["reading", "PC1 ≈ phenol-rich vs acidic", 20, true]],
    nt("components_[0] holds PC1's weight on each of the 13 columns (the loadings).",
       "Large positive weights: flavanoids, total phenols, od280/od315. Large negative: non-flavanoid phenols, malic acid.",
       "Ash has a weight near 0: PC1 hardly uses it.",
       "So PC1 roughly measures 'rich in phenols, low in acid'. Naming a component is a careful guess."),
    "What do we lose by keeping k?");

  mathRows(S, "Rebuild by hand: flower 1 of Lecture 25", [
    ["score", `z₁ = ${f3(L.zb)}`],
    ["rebuild", `${f3(L.zb)} × (0.707, 0.707) = (${f3(L.back1[0])}, ${f3(L.back1[1])})`, 18],
    ["original", `(${f3(N.L25.Z[0][0])}, ${f3(N.L25.Z[0][1])})`],
    ["error", `distance ${f3(L.err1)} = |z₂|`, 20, true]],
    nt("inverse_transform multiplies the kept score back by the axis: score × u₁.",
       `Flower 1 comes back as (${f3(L.back1[0])}, ${f3(L.back1[1])}), not its true (${f3(N.L25.Z[0][0])}, ${f3(N.L25.Z[0][1])}).`,
       `The gap is ${f3(L.err1)}, exactly the dropped score on the short axis, |z₂|.`,
       "Reconstruction error = mean of (original − rebuilt)² over all rows and columns."),
    "The same for all 13 wine columns.");

  picture(S, "3-26-reconstruction.png", `Reconstruction error falls from 1.000 (k = 0) to ${f3(L.rec[2])} (k = 2) to ${f3(L.rec[8])} (k = 8) to 0 (k = 13)`,
    nt("Error on the standardised wine data for k = 0 to 13 components.",
       `k = 0: every row rebuilt as the mean, error 1.000. k = 2: ${f3(L.rec[2])}. k = 8: ${f3(L.rec[8])}. k = 13: 0.`,
       "For standardised data the error equals the share of spread dropped: 1 − running total.",
       "Error and explained variance are two views of the same trade-off."));

  codeSlide(S, "PCA on wine, in scikit-learn", N.py.L26,
    nt("StandardScaler first, then PCA().fit to see every ratio.",
       `PCA(n_components=0.95) picks k for us: ${L.k95} components.`,
       `PCA(2): Z has shape (178, 2) and keeps ${f3(cum[1])}. The reconstruction error is ${f3(L.rec[2])}.`,
       "In a real project, fit the scaler and PCA on the training rows only, then transform the test rows (Lecture 5)."));

  picture(S, "3-26-digits.png", `A handwritten 3 rebuilt from k = 2, 5, 10, 20, 40 components (${pct(L.dig_cum["2"])} to ${pct(L.dig_cum["40"])} kept)`,
    nt("Digits data: 1,797 images of 8 × 8 = 64 pixels. Each image is 64 numbers.",
       `With 2 numbers the 3 is a blur (${pct(L.dig_cum["2"])} kept). With 10 it is readable (${pct(L.dig_cum["10"])}).`,
       `With 20 numbers (${pct(L.dig_cum["20"])}) it is hard to tell from the original; 40 keeps ${pct(L.dig_cum["40"])}.`,
       "This is compression: store 20 numbers instead of 64."));

  bigStat(S, "When it fails: a nice picture hides a lot", pct(1 - cum[1]), "of the wine spread is missing from the 2-D picture",
    "Check the ratio before trusting a 2-D plot.",
    nt(`The 2-D wine picture looked clean, but it keeps only ${pct(cum[1])}. The other ${pct(1 - cum[1])} is invisible.`,
       "Two wines that look close in 2-D may be far apart in the dropped directions.",
       "And PCA keeps spread, not class: a small direction might hold exactly what separates two classes.",
       "So: print explained_variance_ratio_ every time, and test the final model on a test set."),
    "Good habits with PCA.");

  { const W = V2.L26;
    picture(S, "3-26-fails-use-instead.png", `PCA to 1 component: accuracy ${f2(W.pca1)}; selecting the label's column: ${f2(W.sel1)}`,
      nt(`It fails here → use this instead. Synthetic data: ${W.n} rows, three columns that move together (big spread) and one column that carries the label.`,
         `PC1 holds ${pct(W.ratio[0])} of the spread, all from the three alike columns. Logistic regression on PC1 scores ${f2(W.pca1)}: a coin toss.`,
         `Selecting the one column with the best F-score (Lecture 24) scores ${f2(W.sel1)}.`,
         "Lesson: PCA never looks at the label. Big spread is not the same as useful for prediction.")); }

  cards(S, "Three habits for PCA", [["Scale first", "StandardScaler."], ["Fit on train only", "Then transform test."],
    ["Choose k by ratio", "90% or 95% kept."]],
    nt("Scale first, as Lecture 25's proline example showed.",
       "Fit PCA on the training rows only, then transform the test rows with the same axes (Lecture 5).",
       "Choose k by the running total, then check the model's test accuracy.",
       "In a scikit-learn pipeline all three happen in the right order automatically."),
    null, { num: true, hot: 1 });

  bridge(S, "Lecture 27: Bagging", "New part of the unit: many models voting together. First, many trees on resampled data.",
    nt("Lectures 21 to 26 learned without labels: grouping and shrinking.",
       "Lectures 27 to 29 go back to labels, with a new idea: an ensemble (many models voting).",
       "Next time: bagging. Train many decision trees on resampled data and average them.",
       "Revise decision trees from Lectures 13 and 14."));

  threeThings(S, [["Ratio", "Share of spread per component."], ["Choose k", "90% or 95% running total."],
    ["Error", "Rebuild and compare."]],
    nt("Ask three students to say one each in their own words.",
       `1: explained_variance_ratio_ gives each component's share (wine PC1 ${pct(rat[0])}).`,
       `2: keep enough for 90% or 95% (wine: ${L.k90} or ${L.k95} of 13).`,
       "3: inverse_transform rebuilds rows; the error shows what was lost."));

  mcq(S, 1, `Running totals are 36.2%, 55.4%, 66.5%, … 92.0% at k = 8. For 90%, keep how many?`, ["2", "13", "8", "1"], 2,
    nt(`Answer: C. The running total first passes 90% at k = 8 (${pct(cum[7])}).`,
       "A keeps only 55.4%.",
       "B keeps everything and saves nothing.",
       "D keeps only 36.2%."));
  mcq(S, 2, "Which call turns k scores back into the original columns?", ["inverse_transform", "fit", "transform", "explained_variance_ratio_"], 0,
    nt("Answer: A. inverse_transform maps k scores back to all columns (with some loss).",
       "B learns the axes; it returns nothing to rebuild.",
       "C goes the other way: columns to scores.",
       "D is an attribute holding the shares, not a method."));
  mcq(S, 3, "On standardised data, k components keep 80% of the spread. The reconstruction error is about…", ["0.8", "1.2", "0", "0.2"], 3,
    nt("Answer: D. For standardised data, error ≈ share dropped = 1 − 0.8 = 0.2.",
       "A confuses kept with lost.",
       "B is more than the total spread of 1 per column.",
       "C would need every component kept."));

  readMore(S, [["Main", BOOKS.geron + ", Ch. 8: choosing the number of dimensions"], ["Also", BOOKS.bishop + ", Sec. 12.1.4"],
    ["Docs", "scikit-learn user guide, 'PCA' (sklearn.decomposition)"]],
    `${DATA.wine}; ${DATA.digits}. Label-in-small-spread case: synthetic.`,
    nt("Géron Chapter 8 shows explained variance, choosing k and PCA for compression with images.",
       "Bishop Section 12.1.4 treats PCA for high-dimensional data.",
       "The scikit-learn guide lists all PCA options (whiten, svd_solver, n_components as a share).",
       "All numbers today come from u3_numbers.py."));
}

// =====================================================================
// LECTURE 27: Bagging (ILO 3.7)
// =====================================================================
function lecture27() {
  const S = "Lecture 27 · Bagging";
  const L = N.L27;
  const t1 = outNum("L27", /one tree,\s+test accuracy: ([\d.]+)/), t100 = outNum("L27", /100 trees, test accuracy: ([\d.]+)/),
    oob100 = outNum("L27", /OOB accuracy:\s+([\d.]+)/);
  near(Math.pow(5 / 6, 6), L.left["6"]); near(L.sig2 / L.N, L.var_avg);

  titleSlide(S, "Bagging: many trees, one vote", 27,
    nt("A new part of Unit 3: ensembles, many models working as one.",
       "Today the first ensemble: bagging (bootstrap aggregating).",
       "We train many decision trees on resampled data and average their votes.",
       "Data: the breast cancer data in scikit-learn, 569 patients, 30 measurements."));

  hook(S, "KBC's audience poll: many guesses beat one", "Audience poll", "many ordinary guesses, averaged",
    [["guess 1"], ["guess 2"], ["average", "hot"]], "Averaging many shaky guesses calms the wobble.",
    nt("Ask: in Kaun Banega Crorepati, why does the audience poll so often get it right?",
       "Each person may guess badly, but their mistakes point in different directions and cancel out.",
       "The average of many shaky guesses is steadier than any one guess.",
       "Bagging does this with decision trees."),
    "Bagging does this with trees.");

  trans(S, "From one tree to a crowd of trees", "Unit 2 (Lectures 13–14)", "One tree: clear, but overfits.",
    "Today (Lecture 27)", "Many trees on resampled data, averaged.",
    nt("Lectures 13 and 14 built one decision tree and pruned it to stop overfitting.",
       "A deep tree changes a lot if a few training rows change. Its answers wobble.",
       "Bagging keeps the deep trees but trains many of them on resampled rows and averages them.",
       "Lectures 21 to 26 had no labels. Now labels are back."),
    "Why does averaging help?");

  cards(S, "Why bagging helps", [["One tree wobbles", "New rows, new tree."], ["Averages calm it", "Errors cancel out."],
    ["A free test", "Rows left out."]],
    nt("A deep tree has low training error but high variance (wobble): it changes with every small change of data.",
       "When we average many such trees, their errors partly cancel.",
       "Each tree also leaves out about a third of the rows. Those rows give a free test score.",
       "Bagging is short for bootstrap aggregating (Breiman, 1996)."),
    null, { num: true, hot: 0 });

  definition(S, "Definition: bagging", "Train many models on bootstrap samples; average their votes.",
    "Input", `${L.n_train} patients, 30 columns, labels.`, "100\nbagged\ntrees", "Output", `Test accuracy ${f3(t1)} → ${f3(t100)}.`,
    nt("Input: 398 training patients from the breast cancer data, each with 30 measurements and a label (malignant or benign).",
       "Method: draw 100 bootstrap samples, grow one full tree on each, let them vote.",
       `Output: test accuracy rises from ${f3(t1)} (one tree) to ${f3(t100)} (100 trees) on ${L.n_test} unseen patients.`,
       "Formal name: bootstrap aggregating, or bagging."));

  outcomes(S, ["Draw a bootstrap sample", "With replacement; find OOB rows."], ["Explain variance reduction", "Var(average) ≈ σ² ÷ N."], "3.7", "CO3");

  unitMap(S, "Unit 3 map: 9 lectures", 6, MAP_NOTE("Today, Lecture 27: bagging, the first ensemble."), "Today: bagging.");

  picture(S, "3-27-bootstrap.png", `Bootstrap of 6 rows: drawn ${L.boot.join(", ")}; never drawn ${L.oob.join(", ")} (out-of-bag)`,
    nt("A bootstrap sample: draw n rows from n, putting each row back after it is drawn (with replacement).",
       `Our draw (numpy seed 3) of 6 from 6 gives rows ${L.boot.join(", ")}. Row 2 appears 3 times.`,
       `Rows ${L.oob.join(", ")} were never drawn: they are out-of-bag (OOB) for this tree.`,
       "Each tree gets its own bootstrap sample, so each tree sees a slightly different data set."));

  mathRows(S, "Why about 37% of rows are left out", [
    ["one draw", "misses a row: 1 − 1/n"],
    ["n draws", "misses it every time: (1 − 1/n)ⁿ"],
    ["n = 6", `(5/6)⁶ = ${f3(L.left["6"])}`],
    ["n large", `→ 1/e = ${f3(L.left["1000"])}`, 20, true]],
    nt("One draw picks a given row with chance 1/n, so misses it with chance 1 − 1/n.",
       "n independent draws all miss it with chance (1 − 1/n) to the power n.",
       `For n = 6 that is ${f3(L.left["6"])}. For n = 1000 it is ${f3(L.left["1000"])}, close to 1/e (e ≈ 2.718).`,
       "So each tree's OOB rows are about 37% of the data: a built-in test set."),
    "Bagging in three steps.");

  cards(S, "Bagging in three steps", [["Resample", "Bootstrap n rows, N times."], ["Train", "One full tree per sample."],
    ["Vote", "Majority or average."]],
    nt("Step 1: make N bootstrap samples. N = number of trees (n_estimators in scikit-learn).",
       "Step 2: grow one deep, unpruned tree on each. Each tree overfits its own sample, differently.",
       "Step 3: for a new patient, every tree votes; the majority wins (average for regression).",
       "The trees never talk to each other, so they can be trained at the same time on many CPU cores."),
    "Why does the vote steady the answer?", { num: true, hot: 2 });

  mathRows(S, "Variance of an average: σ² ÷ N", [
    ["one tree", `variance σ² = ${L.sig2}   (σ = sigma)`],
    ["N trees", `if independent: σ² ÷ N`],
    ["N = 25", `${L.sig2} ÷ ${L.N} = ${f4(L.var_avg)}`, 20, true],
    ["real data", `${f4(L.var_single)} → ${f4(L.var_bag)}`, 20, true]],
    nt("σ² (sigma squared) is the variance of one tree's prediction: how much it wobbles from one training set to another.",
       "If N trees were independent, their average would wobble σ² ÷ N. Here σ² = 0.04 is an example number.",
       `Real measurement on the breast cancer data: one tree ${f4(L.var_single)}, a bag of 25 trees ${f4(L.var_bag)}.`,
       "Real trees are not fully independent (they share data), so the drop is smaller than the formula promises at large N."),
    "The same, as a picture.");

  picture(S, "3-27-variance.png", `Variance of a patient's predicted chance: one tree ${f4(L.var_single)}, bag of 25 trees ${f4(L.var_bag)}`,
    nt("We re-ran each model 30 times with different random seeds and measured how much each patient's prediction moved.",
       `One tree: ${f4(L.var_single)}. Bag of 25: ${f4(L.var_bag)}. About ${Math.round(L.var_single / L.var_bag)} times steadier.`,
       "That matches σ² ÷ N with N = 25 well.",
       "Formal name: variance reduction. Bagging lowers variance and leaves bias about the same."));

  picture(S, "3-27-error-vs-trees.png", `Test error: one tree ${pct(L.tree_err)}; 100 bagged trees ${pct(L.test_err[6])}; OOB error tracks it without a test set`,
    nt(`One tree alone: ${pct(L.tree_err)} test error. The bag settles near ${pct(L.test_err[6])} after about 50 trees.`,
       "The curve is bumpy at small numbers of trees: a vote of 2 trees can tie.",
       "OOB error (dashed) uses only each tree's left-out rows. It tells a similar story with no test set.",
       "More trees never hurt accuracy; they only cost time."));

  cards(S, "OOB: a free test set", [["Left-out rows", "About 37% per tree."], ["Ask only those trees", "That never saw the row."],
    ["OOB accuracy", `${f3(oob100)} vs test ${f3(t100)}.`]],
    nt("Each row is out-of-bag for about a third of the trees.",
       "To score a row, ask only the trees that never saw it. Their vote is a fair test for that row.",
       `For 100 trees, OOB accuracy is ${f3(oob100)}; the separate test set gives ${f3(t100)}. Close, though not equal.`,
       "In scikit-learn: oob_score=True."),
    null, { num: true, hot: 2 });

  codeSlide(S, "One tree vs 100 bagged trees, in Python", N.py.L27,
    nt("A 70/30 train-test split (Lecture 5), stratified by label, random_state=0.",
       "BaggingClassifier with a full DecisionTreeClassifier inside, 100 trees, oob_score=True.",
       `Test accuracy: one tree ${f3(t1)}, 100 trees ${f3(t100)}. OOB: ${f3(oob100)}.`,
       "Try it: set n_estimators to 5, 20, 200 and watch the test accuracy."));

  { const W = V2.L27;
    picture(S, "3-27-fails-use-instead.png", `One deep tree: ${f3(W.tree_min)} to ${f3(W.tree_max)}, mean ${f3(W.tree_mean)}; bagging: mean ${f3(W.bag_mean)}`,
      nt(`It fails here → use this instead. Real breast cancer data, ${W.splits} random 70/30 splits. Each dot is the test accuracy on one split.`,
         `One deep tree swings from ${f3(W.tree_min)} to ${f3(W.tree_max)}: it memorises its training rows, so new rows change it a lot. That wobble is high variance.`,
         `Bagging 100 trees: mean ${f3(W.bag_mean)} against ${f3(W.tree_mean)}, and it beat the single tree on ${W.bag_wins} of ${W.splits} splits.`,
         "Bias–variance words: bagging cuts variance. It does not make each tree smarter; it averages away their wobble.")); }

  bigStat(S, "When it fails: bagging a steady model", `${f3(L.knn_acc)} → ${f3(L.bag_knn)}`, "KNN alone vs 100 bagged KNNs (test accuracy)",
    "KNN barely changes when rows change, so averaging adds nothing.",
    nt("When it fails: bagging helps models that wobble. KNN (Lecture 15) does not wobble much.",
       `KNN alone: ${f3(L.knn_acc)}. 100 bagged KNNs: ${f3(L.bag_knn)}. No gain, just 100 times the work.`,
       `Compare trees: ${f3(L.tree_acc)} → ${f3(L.bag100_acc)}.`,
       "Rule: bag unstable models such as deep trees; leave stable models alone."),
    "When to use bagging.", "1B2A4A");

  cards(S, "When to use bagging", [["Unstable models", "Deep trees above all."], ["Enough rows", "To resample from."],
    ["Many cores", "Trees train in parallel."]],
    nt("Use bagging for models with high variance: deep decision trees are the classic case.",
       "It needs enough rows: with 20 rows, bootstrap samples are too alike and too small.",
       "Trees are independent, so they train at the same time on many cores.",
       "Next time we make the trees even more different from each other: the random forest."),
    null, { num: true, hot: 0 });

  bridge(S, "Lecture 28: Random forest", "Bagged trees still look alike: most start with the same split. A random forest makes them differ.",
    nt("In our bag of 100 trees, half of them choose the same first split.",
       "Trees that agree too much cancel fewer errors.",
       "A random forest lets each split look at only a random few columns. The trees become more different.",
       "Homework: draw a bootstrap sample of 5 rows with dice and list the out-of-bag rows."));

  threeThings(S, [["Bootstrap", "Draw n from n with replacement."], ["Average", "Var falls like σ² ÷ N."],
    ["OOB", "Left-out rows test for free."]],
    nt("Ask three students to say one each in their own words.",
       "1: each tree sees a bootstrap sample; about 37% of rows are left out.",
       `2: averaging many wobbly trees steadies the answer (${f4(L.var_single)} → ${f4(L.var_bag)}).`,
       `3: out-of-bag rows give a free accuracy estimate (${f3(oob100)}).`));

  mcq(S, 1, "Trees each have prediction variance 0.09 and are independent. The average of 9 trees has variance…", ["0.09", "0.81", "0.03", "0.01"], 3,
    nt("Answer: D. σ² ÷ N = 0.09 ÷ 9 = 0.01.",
       "A ignores the averaging.",
       "B multiplies instead of dividing.",
       "C divides by √9 = 3 instead of by 9."));
  mcq(S, 2, "In a bootstrap sample of 1,000 rows, about how many rows are out-of-bag?", ["0", "368", "500", "632"], 1,
    nt("Answer: B. About 1/e ≈ 36.8% of rows are never drawn: about 368.",
       "A: rows are drawn with replacement, so some are always missed.",
       "C: half is a guess, not the rule.",
       "D: 632 is the share that IS drawn at least once."));
  mcq(S, 3, "Bagging helps a deep decision tree most because it reduces…", ["the number of columns", "the training time", "the variance (wobble)", "the need for labels"], 2,
    nt("Answer: C. Averaging many wobbly trees lowers variance.",
       "A: bagging keeps all columns (a random forest changes that, next lecture).",
       "B: bagging costs more time, not less.",
       "D: bagging still needs labels; it is supervised."));

  readMore(S, [["Main", BOOKS.esl + ", Sec. 8.7: bagging"], ["Also", BOOKS.murphy + ", Sec. 16.2.5"],
    ["Hands-on", BOOKS.geron + ", Ch. 7"], ["Paper", "Breiman (1996), Bagging predictors, Machine Learning 24"]],
    `${DATA.cancer}.`,
    nt("ESL Section 8.7 explains bagging and why it reduces variance.",
       "Murphy Section 16.2.5 covers bagging among adaptive basis models.",
       "Géron Chapter 7 shows BaggingClassifier, out-of-bag evaluation and code.",
       "Breiman's 1996 paper is short and readable."));
}

// =====================================================================
// LECTURE 28: Random forest (ILO 3.8)
// =====================================================================
function lecture28() {
  const S = "Lecture 28 · Random forest";
  const L = N.L28;
  const acc = outNum("L28", /test accuracy: ([\d.]+)/), oob = outNum("L28", /OOB: ([\d.]+)/);
  near(acc, L.test); near(oob, L.oob);
  near(L.rho * L.s2 + (1 - L.rho) * L.s2 / L.Nt, L.corr_var, 1e-4);
  const top3 = L.top.slice(0, 3);

  titleSlide(S, "Random forest: bagging plus random columns", 28,
    nt("Today the most used ensemble of trees: the random forest (Breiman, 2001).",
       "It is bagging with one extra trick: each split may look at only a few random columns.",
       "We see why that helps, how to read which columns matter, and how to tune it.",
       "Data: breast cancer again, then CO₂ readings to see where forests fail."));

  hook(S, "Pick a restaurant: friends read different reviews", "300 trees", "each split looks at 5 random columns of 30",
    [["5 columns"], ["5 columns"], ["5 columns", "hot"]], "Different views, less copying, a better vote.",
    nt("Ask: you ask 10 friends where to eat in Chinsurah. If all read the same top review, you get 10 copies of one opinion.",
       "If each friend reads different reviews, their votes carry more information.",
       "A random forest makes its trees read different columns at each split.",
       "Different views → less copying → a better average."),
    "Trees should not copy each other.");

  trans(S, "From bagging: make the trees disagree", "Last time (Lecture 27)", "100 trees, but alike.",
    "Today (Lecture 28)", "Random forest: random columns at each split.",
    nt("Bagging trained trees on different rows. But the strongest column still wins the first split in most trees.",
       `In our bag of 100 trees, ${L.root_bag[0][1]} start with '${L.root_bag[0][0]}'.`,
       "Trees that agree make the same mistakes, so averaging cancels less.",
       "Today's fix: hide most columns at every split."),
    "Why random columns?");

  cards(S, "Why a forest beats a bag", [["Bagged trees agree", "Same strong first split."], ["Agreeing trees", "Errors do not cancel."],
    ["Fix", "Random columns at each split."]],
    nt("Bagging fixes variance only if the trees' errors are different.",
       "When one column is very strong, every bagged tree uses it first and the trees become similar.",
       "Random forest: at every split choose from a random subset of columns, so other columns get a chance.",
       "The trees become less alike, and their average becomes steadier."),
    null, { num: true, hot: 2 });

  definition(S, "Definition: random forest", "Bagging where each split may use only a random few columns.",
    "Input", "398 patients, 30 columns, labels.", "300 trees\n√30 ≈ 5", "Output", `Accuracy ${f3(acc)}, plus importances.`,
    nt("Input: the same 398 training patients as Lecture 27.",
       "Method: 300 trees, each on a bootstrap sample; at every split, choose the best of 5 random columns.",
       `Output: test accuracy ${f3(acc)} (OOB ${f3(oob)}), and a score for how much each column helped.`,
       "Formal names: feature randomness (max_features) and feature importance."));

  outcomes(S, ["Explain feature randomness", "√p columns per split."], ["Read importance and OOB", "Which columns matter."], "3.8", "CO3");

  unitMap(S, "Unit 3 map: 9 lectures", 7, MAP_NOTE("Today, Lecture 28: the random forest."), "Today: random forest.");

  picture(S, "3-28-root-split.png", `Root split of 100 trees: bagging uses '${L.root_bag[0][0]}' in ${L.root_bag[0][1]}; the forest in ${L.root_rf[0][1]}`,
    nt(`Bagging: ${L.root_bag[0][1]} of 100 trees start with '${L.root_bag[0][0]}'. The trees look alike from the top.`,
       `Random forest: '${L.root_rf[0][0]}' starts only ${L.root_rf[0][1]} trees; '${L.root_rf[1][0]}' starts ${L.root_rf[1][1]}.`,
       "The forest's trees begin in different ways, so they make different mistakes.",
       "That is exactly what averaging needs."));

  mathRows(S, "Why alike trees help less", [
    ["formula", "Var = ρσ² + (1 − ρ)σ² ÷ N"],
    ["ρ = 0.6", `0.6×0.04 + 0.4×0.04 ÷ 100 = ${f4(L.corr_var)}`, 18],
    ["ρ = 0", `0.04 ÷ 100 = ${f4(L.indep_var)}`, 18],
    ["lesson", "lower ρ → steadier forest", 20, true]],
    nt("ρ (rho) is the correlation between trees: how alike their errors are, from 0 to 1. σ² = one tree's variance; N = number of trees.",
       `With ρ = 0.6, even 100 trees give ${f4(L.corr_var)}: the ρσ² part never shrinks with more trees.`,
       `With ρ = 0, 100 trees give ${f4(L.indep_var)}. (σ² = 0.04 and ρ values are example numbers.)`,
       "Random columns lower ρ. That is the whole idea of the forest."),
    "How many columns per split?");

  mathRows(S, "The √p rule for classification", [
    ["p", "30 columns"],
    ["√p", `√30 = ${f2(L.sqrt_p)}  →  ${L.m} columns`],
    ["each split", `best of ${L.m} random columns`],
    ["sklearn", 'max_features="sqrt"', 20, true]],
    nt("p = number of columns. For classification the usual choice is √p columns per split.",
       `Here √30 = ${f2(L.sqrt_p)}, so each split looks at ${L.m} random columns and picks the best of those.`,
       "A new random set is drawn at every split, not once per tree.",
       "max_features = p gives back plain bagging; max_features = 1 makes very random trees."),
    "Random forest in three steps.");

  cards(S, "Random forest in three steps", [["Bootstrap rows", "As in bagging."], ["Random columns", "√p at every split."],
    ["Vote", "Majority of all trees."]],
    nt("Step 1: each tree gets a bootstrap sample of the rows, exactly as in Lecture 27.",
       "Step 2: while growing the tree, every split chooses among a fresh random set of √p columns.",
       "Step 3: all trees vote; OOB rows still give a free test score.",
       "Two kinds of randomness: rows (bootstrap) and columns (feature randomness)."),
    "Which columns mattered?", { num: true, hot: 1 });

  picture(S, "3-28-importance.png", `Top importances: ${top3.map((t) => `${t[0]} ${f3(t[1])}`).join(", ")}`,
    nt("feature_importances_: for each column, add up how much its splits lowered Gini impurity (Lecture 14), over all trees.",
       `The top three are '${top3[0][0]}' ${f3(top3[0][1])}, '${top3[1][0]}' ${f3(top3[1][1])}, '${top3[2][0]}' ${f3(top3[2][1])}. All 30 add up to 1.`,
       "The 'worst' columns are the largest values seen in a patient's cell images: big, irregular cells signal danger.",
       "Careful: related columns (radius, perimeter, area) share the credit between them."));

  cards(S, "Where this is used today", [["Xbox Kinect (2011)", "A forest labels each body pixel."], ["Real time", "Body parts found every frame."],
    ["The paper", "Shotton et al., CVPR 2011."]],
    nt("A famous use: Microsoft's Kinect camera for the Xbox (2011) found a player's body parts in real time.",
       "A random forest looked at each pixel of the depth image and named its body part: hand, elbow, head.",
       "Forests were chosen because they are fast, run in parallel and handle many simple features.",
       "Paper: Shotton et al., 'Real-time human pose recognition in parts from single depth images', CVPR 2011."),
    null, { num: true, hot: 0 });

  picture(S, "3-28-tuning.png", `OOB accuracy changes little: ${pct(Math.min(...L.oob_mf))} to ${pct(Math.max(...L.oob_mf))} across max_features`,
    nt(`Left: max_features from 1 to 30. OOB accuracy stays between ${pct(Math.min(...L.oob_mf))} and ${pct(Math.max(...L.oob_mf))}.`,
       `Right: more trees help at first (${pct(L.oob_ne[0])} with 10) and then flatten (${pct(L.oob_ne[3])} with 100).`,
       "Forests are forgiving: the defaults are usually good.",
       "Small ups and downs here are noise from 398 rows, not real differences."));

  table(S, "The main settings to tune", [["Setting", "What it does", "Start with"],
    ["n_estimators", "number of trees", "100 to 500"], ["max_features", "columns per split", '"sqrt"'],
    ["max_depth", "limit tree depth", "None (full)"], ["min_samples_leaf", "smallest leaf", "1 to 5"]],
    nt("n_estimators: more trees, steadier answers, more time. It never causes overfitting by itself.",
       "max_features: the main knob that makes trees differ.",
       "max_depth and min_samples_leaf: limit tree size, as pruning did in Lecture 14.",
       "Trying many settings automatically is grid search with cross-validation: Lecture 44. Today we use OOB."), null, { colW: [2.6, 3.4, 3] });

  codeSlide(S, "A random forest in scikit-learn", N.py.L28,
    nt("RandomForestClassifier with 300 trees and max_features=\"sqrt\" (5 of 30 columns per split).",
       `Test accuracy ${f3(acc)}, OOB ${f3(oob)}: better than one tree (0.906) and the bag (0.936) of Lecture 27.`,
       "The loop prints the three most important columns.",
       "Try it: max_features=None turns it into plain bagging. Compare."));

  { const W = V2.L28;
    picture(S, "3-28-fails-use-instead.png", `Bagged trees agree ${pct(W.agree_bag)}, forest trees ${pct(W.agree_rf)}; accuracy ${f3(W.bag_mean)} vs ${f3(W.rf_mean)}`,
      nt(`It fails here → use this instead. Real handwritten digits, ${W.n.toLocaleString("en-IN")} images, ${W.splits} random 70/30 splits.`,
         `Plain bagging: two trees give the same answer on ${pct(W.agree_bag)} of test images. Look-alike trees make the same mistakes, so the vote cannot cancel them.`,
         `Random forest: random columns at each split make trees differ (${pct(W.agree_rf)} agreement). Accuracy ${f3(W.rf_mean)} vs ${f3(W.bag_mean)}; the forest wins on ${W.rf_wins} of ${W.splits} splits.`,
         "Bias–variance words: averaging cuts variance most when the trees are different (low ρ).")); }

  picture(S, "3-28-co2-failure.png", `Forest trained on CO₂ to 1989 predicts ${L.co2_pred_2001} for 2001; the real value is ${L.co2_true_2001}`,
    nt("When it fails: a forest cannot predict beyond the values it has seen.",
       `We trained on monthly CO₂ from 1958 to 1989. After 1990 the forest repeats its last level, about ${L.co2_last_train} ppm.`,
       `Real CO₂ in 2001 averaged ${L.co2_true_2001} ppm; the forest says ${L.co2_pred_2001}. Every leaf holds an average of past values.`,
       "For trends, use a model that can go beyond the data, such as linear regression (Lecture 9) or time-series models (Lecture 34)."));

  bridge(S, "Lecture 29: Boosting", "Bagging and forests grow trees side by side. Boosting grows them in a queue, each fixing the last.",
    nt("Today: many independent trees, averaged.",
       "Next time: trees built one after another. Each new tree studies the mistakes of the trees before it.",
       "Two kinds: AdaBoost (reweight the mistakes) and gradient boosting (fit what is left over).",
       "Revise: the learning rate from gradient descent in Lecture 10."));

  threeThings(S, [["Random columns", "√p per split."], ["Less alike trees", "Lower ρ, steadier vote."],
    ["Importances", "Which columns helped."]],
    nt("Ask three students to say one each in their own words.",
       "1: a random forest is bagging plus a random choice of √p columns at every split.",
       "2: less alike trees (lower ρ) cancel more errors when averaged.",
       `3: feature_importances_ shows which columns helped most ('${top3[0][0]}' here).`));

  mcq(S, 1, "A data set has 49 columns. With max_features=\"sqrt\", each split looks at…", ["7 random columns", "49 columns", "the same 7 columns every time", "1 column"], 0,
    nt("Answer: A. √49 = 7 random columns, drawn fresh at every split.",
       "B is plain bagging (max_features = all).",
       "C: the 7 columns change at every split; they are not fixed.",
       "D is a very random forest (max_features = 1), not the default."));
  mcq(S, 2, "Why does a random forest usually beat plain bagging?", ["it uses fewer rows", "it needs no labels", "its trees are less alike", "it grows only one tree"], 2,
    nt("Answer: C. Random columns make the trees differ, so their errors cancel more.",
       "A: both use bootstrap samples of the same size.",
       "B: both are supervised.",
       "D: a forest has many trees."));
  mcq(S, 3, "A forest is trained on prices from 50 to 90. For a new case the true price is 120. The forest predicts…", ["about 120", "about 150", "a negative price", "at most about 90"], 3,
    nt("Answer: D. Every leaf averages training values, so predictions stay inside the seen range (at most about 90).",
       "A: a forest cannot extrapolate a trend.",
       "B: there is no way for averages of 50 to 90 to reach 150.",
       "C: averages of positive prices cannot be negative."));

  readMore(S, [["Main", BOOKS.esl + ", Ch. 15: random forests"], ["Hands-on", BOOKS.geron + ", Ch. 7"],
    ["Paper", "Breiman (2001), Random forests, Machine Learning 45"], ["Use", "Shotton et al. (2011), human pose from depth images, CVPR"]],
    `${DATA.cancer}; ${DATA.digits}; ${DATA.co2}.`,
    nt("ESL Chapter 15 is all about random forests, including the ρσ² formula.",
       "Géron Chapter 7 shows RandomForestClassifier and feature importances in code.",
       "Breiman's 2001 paper introduced the method.",
       "Shotton et al. is the Kinect paper from the 'Where this is used today' slide."));
}

// =====================================================================
// LECTURE 29: Boosting (ILO 3.9)
// =====================================================================
function lecture29() {
  const S = "Lecture 29 · Boosting";
  const L = N.L29;
  near(0.5 * Math.log((1 - L.eps) / L.eps), L.alpha); near(3 * L.w_wrong + 7 * L.w_right, L.Zs);
  near(L.mse0, L.res0.reduce((a, v) => a + v * v, 0) / 4); near(L.mse1, L.res1.reduce((a, v) => a + v * v, 0) / 4);
  const acc = (name) => outNum("L29", new RegExp(name + "\\s+test accuracy ([\\d.]+)"));
  const aAda = acc("AdaBoost"), aGB = acc("GradientBoosting"), aHGB = acc("HistGradientBoosting"), aRF = acc("RandomForest \\(bagging\\)");

  titleSlide(S, "Boosting: learn from the last mistake", 29,
    nt("The last lecture of Unit 3: boosting, the third ensemble.",
       "Bagging and forests grow trees side by side. Boosting grows them one after another.",
       "Two kinds today, both by hand: AdaBoost and gradient boosting. Then an overview of XGBoost.",
       "We end with bagging vs boosting and a bridge to Unit 4."));

  hook(S, "A batsman practises the balls that got him out", "Fix misses", "practise what went wrong last time",
    [["miss 1"], ["miss 2"], ["practice", "hot"]], "Each new model studies the last one's mistakes.",
    nt("Ask: after a match, what does a good batsman practise in the nets? Not the shots he played well.",
       "He practises the deliveries that got him out: the outswinger, the short ball.",
       "Boosting does the same. Each new small model focuses on the cases the earlier models got wrong.",
       "Many weak models, each fixing the last, add up to a strong one."),
    "Boosting does the same.");

  trans(S, "From side by side to one after another", "Last time (Lectures 27–28)", "Many independent trees, averaged.",
    "Today (Lecture 29)", "Small trees in a queue, each fixing errors.",
    nt("Bagging and random forests train full trees independently and average them. They fight variance.",
       "Boosting trains tiny trees, often stumps (one split only), one after another.",
       "Each tree looks at what the trees before it got wrong.",
       "Boosting mainly fights bias: a single stump is too simple (underfits, Lecture 5)."),
    "Why boost?");

  cards(S, "Why boosting is worth learning", [["Weak to strong", "Stumps add up."], ["Focus on mistakes", "Weights or residuals."],
    ["Top accuracy", "Often best on tables."]],
    nt("A stump alone is weak: one question, like 'is worst perimeter above 115?'.",
       "Boosting adds hundreds of stumps, each aimed at the remaining errors.",
       "Gradient boosting libraries win many competitions on table data (rows and columns).",
       "Formal name: a weak learner is a model only a little better than guessing."),
    null, { num: true, hot: 1 });

  definition(S, "Definition: boosting", "Add small models one by one, each fixing past errors.",
    "Input", "4 rows: y = 10, 14, 26, 30.", "boost\n1 stump", "Output", `MSE ${L.mse0} → ${L.mse1}.`,
    nt("Input: 4 example rows with one feature x = 1, 2, 3, 4 and target y = 10, 14, 26, 30 (example numbers).",
       "Method: start from the mean, fit one stump to the errors, add half of it (learning rate 0.5).",
       `Output: the mean squared error (MSE, Lecture 9) falls from ${L.mse0} to ${L.mse1} after one step.`,
       "We work this out by hand after AdaBoost."));

  outcomes(S, ["Do one AdaBoost round", "α and the new weights."], ["Do one gradient boosting step", "Fit the residuals."], "3.9", "CO3");

  unitMap(S, "Unit 3 map: 9 lectures", 8, MAP_NOTE("Today, Lecture 29: boosting, and the end of Unit 3."), "Today: boosting.");

  cards(S, "AdaBoost in four steps", [["Equal weights", "Every row 1/n."], ["Fit a stump", "Weighted error ε."],
    ["Vote α", "½ ln((1 − ε) ÷ ε)."], ["Reweight", "Mistakes up, rest down."]],
    nt("AdaBoost (adaptive boosting, Freund and Schapire, 1997) gives every training row a weight.",
       "Each round fits a stump using the weights. ε (epsilon) = total weight of the rows it gets wrong.",
       "The stump's vote α (alpha) is large when ε is small.",
       "Wrong rows get heavier, right rows lighter, so the next stump looks at the mistakes."),
    null, { num: true, hot: 2 });

  mathRows(S, "AdaBoost by hand: 10 rows, ε = 0.3", [
    ["vote", `α = ½ ln(0.7 ÷ 0.3) = ${f3(L.alpha)}`],
    ["3 wrong", `0.1 × e^${f3(L.alpha)} = ${f4(L.w_wrong)}`],
    ["7 right", `0.1 × e^−${f3(L.alpha)} = ${f4(L.w_right)}`],
    ["divide by Z", `Z = ${f4(L.Zs)} → ${f4(L.nw_wrong)} and ${f4(L.nw_right)}`, 18, true]],
    nt("10 example rows, weight 0.1 each. The first stump gets 3 rows wrong, so ε = 0.3.",
       `α = ½ ln(0.7 ÷ 0.3) = ½ ln 2.333 = ${f3(L.alpha)}.`,
       `Wrong rows: multiply by e^α = ${f3(L.e_alpha)}. Right rows: multiply by e^−α = ${f3(L.e_malpha)}.`,
       `Divide by Z = ${f4(L.Zs)} so the weights add to 1. Now the 3 mistakes hold exactly half the weight.`),
    "As a picture.");

  picture(S, "3-29-adaboost-weights.png", `Weights after one round: wrong rows ${f4(L.nw_wrong)}, right rows ${f4(L.nw_right)}`,
    nt("Grey bars: every row starts at 0.1. Coloured bars: after the first round.",
       `The 3 wrong rows (red) rise to ${f3(L.nw_wrong)}; the 7 right rows (navy) fall to ${f3(L.nw_right)}.`,
       "The next stump will try hardest to get rows 3, 6 and 9 right.",
       "Final answer: the weighted vote of all stumps, each with its own α."));

  picture(S, "3-29-alpha.png", `α falls as ε rises: ε = 0.1 → ${L.alpha_tab["0.1"]}, 0.3 → ${L.alpha_tab["0.3"]}, 0.5 → 0`,
    nt(`A stump with error 0.1 gets α = ${L.alpha_tab["0.1"]}; with error 0.3, ${L.alpha_tab["0.3"]}; with 0.4, ${L.alpha_tab["0.4"]}.`,
       "A stump with ε = 0.5 is a coin toss: α = 0, no vote.",
       "So good stumps speak loudly and poor stumps quietly.",
       "If ε went above 0.5, α would turn negative: flip that stump's answer."));

  mathRows(S, "Gradient boosting by hand: fit what is left", [
    ["start", `f₀ = mean(10, 14, 26, 30) = ${L.f0}`],
    ["residuals", `y − f₀ = ${L.res0.join(", ")}`],
    ["stump x ≤ 2.5", `leaves ${L.leaf[0]}, +${L.leaf[1]};  f₁ = 20 + 0.5 × leaf`, 18],
    ["new residuals", `${L.res1.join(", ")}   MSE ${L.mse0} → ${L.mse1}`, 18, true]],
    nt("Gradient boosting starts with a constant guess: the mean, 20.",
       "Residual = true value − current guess: what is still missing. For squared error the residual is the negative gradient (Lecture 10).",
       `A stump splits at x ≤ 2.5; each leaf holds the mean residual: ${L.leaf[0]} and +${L.leaf[1]}.`,
       `Add 0.5 × the stump (learning rate 0.5): guesses become ${L.f1.join(", ")}. MSE falls from ${L.mse0} to ${L.mse1}.`),
    "Many steps, on real data.");

  picture(S, "3-29-gb-stages.png", `Gradient boosting on diabetes BMI: training MSE ${L.st_mse.map((m) => Math.round(m).toLocaleString("en-IN")).join(" → ")} after ${L.stages.join(", ")} trees`,
    nt("Real data: diabetes, 442 patients. x = BMI (body-mass index, scaled), y = disease progression after a year.",
       "Each tree is a stump. After 1 tree: one step. After 3, 10, 100: a finer staircase that follows the data.",
       `Training MSE: ${L.st_mse.map((m) => Math.round(m)).join(", ")}.`,
       "Each step fits the residuals of all the steps before it."));

  cards(S, "XGBoost: gradient boosting, engineered", [["Regularised trees", "Penalty on big leaves."], ["Fast", "Parallel, handles missing values."],
    ["Popular", "Kaggle and industry."]],
    nt("XGBoost (Chen and Guestrin, 2016) is gradient boosting with extra care: a penalty on complex trees, clever split search.",
       "It is fast, uses many cores, and handles missing values by itself.",
       "It is not installed in our lab setup. scikit-learn's HistGradientBoostingClassifier uses similar ideas.",
       "Overview only: the maths is the same residual idea as our hand example."),
    "Four models on one data set.", { num: true, hot: 0 });

  codeSlide(S, "Boosting vs bagging on one data set", N.py.L29,
    nt("Same breast cancer split as Lectures 27 and 28.",
       `AdaBoost ${f3(aAda)}, gradient boosting ${f3(aGB)}, histogram gradient boosting ${f3(aHGB)}, random forest ${f3(aRF)}.`,
       "All four are close on this clean data set. Differences of one patient (0.006) are luck.",
       "HistGradientBoosting stands in for XGBoost here."));

  picture(S, "3-29-noise.png", `With 20% wrong labels, test error is lowest at ${L.noise_best[0]} trees (${pct(L.noise_best[1])}) and rises to ${pct(L.noise_last)} at 500; the forest gets ${pct(L.rf_noisy)}`,
    nt(`When it fails: we flipped ${pct(L.flip_share, 0)} of the training labels on purpose; test labels stay clean.`,
       "Boosting keeps chasing the flipped rows: training error goes to 0 by 200 trees.",
       `Test error is best at ${L.noise_best[0]} trees (${pct(L.noise_best[1])}) and climbs to ${pct(L.noise_last)} at 500: overfitting.`,
       `A random forest on the same noisy data: ${pct(L.rf_noisy)}. Fixes: fewer rounds, smaller learning rate, early stopping.`));

  picture(S, "3-29-bag-vs-boost.png", "Bagging: independent trees averaged. Boosting: trees in a queue, each fixing mistakes",
    nt("Top: bagging and random forests. Trees train side by side on bootstrap samples, then vote.",
       "Bottom: boosting. Each tree is trained after the one before it, on its mistakes.",
       "Bagging calms wobble (variance). Boosting removes 'too simple' error (bias).",
       "The words bias and variance get their formal meaning in Lecture 32."));

  { const W = V2.L29;
    picture(S, "3-29-fails-use-instead.png", `Stumps: bagging ${f3(W.clean.bag)}, AdaBoost ${f3(W.clean.ada)}. Noisy labels: boosting ${f3(W.noisy.gb)}, forest ${f3(W.noisy.rf)}`,
      nt(`It fails here → use this instead, both ways. Real breast cancer data, mean of ${W.splits} random splits.`,
         `Left: stumps are too simple (high bias). Bagging 200 stumps only moves ${f3(W.clean.stump)} to ${f3(W.clean.bag)}. AdaBoost on the same stumps reaches ${f3(W.clean.ada)}: boosting cuts bias.`,
         `Right: ${pct(W.flip, 0)} of training labels flipped. Gradient boosting ${f3(W.noisy.gb)}, AdaBoost ${f3(W.noisy.ada)}: they chase the wrong labels. A random forest gets ${f3(W.noisy.rf)}: bagging cuts variance.`,
         "Rule: model too simple → boost. Model wobbles or labels are noisy → bag or use a forest.")); }

  table(S, "Bagging vs boosting", [["", "Bagging / forest", "Boosting"],
    ["Trees built", "side by side", "one after another"], ["Each tree", "deep, full", "small (stump)"],
    ["Mainly fights", "variance", "bias"], ["Noisy labels", "robust", "can overfit"]],
    nt("Bagging: parallel, deep trees, robust to noise, hard to overfit by adding trees.",
       "Boosting: sequential, small trees, very accurate, but it can overfit noise if run too long.",
       "Rule of thumb: a random forest is a safe first model; gradient boosting is tuned for the last few points of accuracy.",
       "Both beat a single tree on most table data."), null, { colW: [2.6, 3.2, 3.2] });

  bridge(S, "Unit 4, Lecture 30: PAC learning", "Why can any of this work at all? How many rows do we need to trust a model?",
    nt("Unit 3 is complete: grouping, shrinking columns, and ensembles.",
       "Unit 4 opens with theory: PAC learning (probably approximately correct) asks how much data is enough.",
       "Then VC dimension, the formal bias-variance trade-off, time series and neural networks.",
       "Homework: one AdaBoost round by hand with ε = 0.2. What are α and the new weights?"));

  threeThings(S, [["AdaBoost", "Reweight mistakes; vote α."], ["Gradient boosting", "Fit residuals, small steps."],
    ["Watch for noise", "Stop early."]],
    nt("Ask three students to say one each in their own words.",
       `1: AdaBoost raises the weight of wrong rows; each stump votes α = ½ ln((1 − ε) ÷ ε) (${f3(L.alpha)} for ε = 0.3).`,
       `2: gradient boosting fits each new tree to the residuals and adds it with a learning rate (MSE ${L.mse0} → ${L.mse1}).`,
       `3: boosting can chase noisy labels; stop early (best at ${L.noise_best[0]} trees in our test).`));

  mcq(S, 1, "A stump has weighted error ε = 0.2. Its AdaBoost vote α is about…", ["0.2", "0.693", "1.386", "0"], 1,
    nt("Answer: B. α = ½ ln(0.8 ÷ 0.2) = ½ ln 4 = ½ × 1.386 = 0.693.",
       "A copies ε.",
       "C forgets the ½.",
       "D is the vote for ε = 0.5, a coin toss."));
  mcq(S, 2, "Rows have y = 4 and 8; the model now predicts 5 for both. The residuals are…", ["−1 and 3", "1 and −3", "4 and 8", "5 and 5"], 0,
    nt("Answer: A. Residual = true − predicted: 4 − 5 = −1 and 8 − 5 = 3.",
       "B computes predicted − true, the wrong sign.",
       "C copies the targets.",
       "D copies the predictions."));
  mcq(S, 3, "Which statement is true?", ["boosting trains trees side by side", "bagging needs stumps", "boosting can overfit noisy labels", "bagging fits residuals"], 2,
    nt("Answer: C. Boosting keeps fixing 'mistakes', including wrongly labelled rows, so it can overfit.",
       "A: boosting trains trees one after another.",
       "B: bagging normally uses deep trees.",
       "D: fitting residuals is gradient boosting, not bagging."));

  readMore(S, [["Main", BOOKS.esl + ", Ch. 10: boosting"], ["Also", BOOKS.murphy + ", Sec. 16.4"],
    ["Hands-on", BOOKS.geron + ", Ch. 7"], ["Paper", "Chen & Guestrin (2016), XGBoost, KDD"]],
    `${DATA.cancer}; ${DATA.diabetes}. AdaBoost and 4-row tables: example numbers.`,
    nt("ESL Chapter 10 covers AdaBoost and gradient boosting, with the residual view.",
       "Murphy Section 16.4 explains boosting as fitting a model one piece at a time.",
       "Géron Chapter 7 has AdaBoost, gradient boosting and early stopping in code.",
       "The XGBoost paper describes the engineering behind the library."));
}

const LECTURES = { 21: [lecture21, "lecture-21-k-means", "Lecture 21: K-Means"], 22: [lecture22, "lecture-22-choosing-k", "Lecture 22: Choosing k"],
  23: [lecture23, "lecture-23-hierarchical-clustering", "Lecture 23: Hierarchical clustering"],
  24: [lecture24, "lecture-24-curse-of-dimensionality", "Lecture 24: Curse of dimensionality"],
  25: [lecture25, "lecture-25-pca-by-hand", "Lecture 25: PCA by hand"], 26: [lecture26, "lecture-26-pca-in-sklearn", "Lecture 26: PCA in scikit-learn"],
  27: [lecture27, "lecture-27-bagging", "Lecture 27: Bagging"], 28: [lecture28, "lecture-28-random-forest", "Lecture 28: Random forest"],
  29: [lecture29, "lecture-29-boosting", "Lecture 29: Boosting"] };

(async () => {
  const want = process.argv.slice(2).map(Number);
  const all = {};
  for (const [k, [fn, name, title]] of Object.entries(LECTURES)) {
    if (want.length && !want.includes(Number(k))) continue;
    all[k] = await H.build(name, title, fn);
  }
  const letters = new Set(Object.values(all).flat());
  console.log("MCQ letters used:", [...letters].sort().join(""));
})();
