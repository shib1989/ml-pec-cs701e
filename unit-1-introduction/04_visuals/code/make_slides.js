// make_slides.js — Machine Learning (PEC-CS701E) · Unit 1 "Introduction" · Lectures 1–8, one deck per lecture.
// Every number comes from u1_numbers.json (made by u1_numbers.py); every picture from make_u1_figs.py.
// Run: python3 u1_numbers.py && python3 make_u1_figs.py && NODE_PATH=/tmp/pg/node_modules node make_slides.js [1 2 ...]
const path = require("path");
const B = require("/mnt/project-files/course-materials/machine-learning-v2/shared/ml_base.js");
const UNIT = path.resolve(__dirname, "../..");
const N = require("./u1_numbers.json");
const H = B.init({ unit: 1, unitTitle: "Introduction", unitDir: UNIT,
  steps: [["1", "What is ML"], ["2", "Classification"], ["3", "Regression"], ["4", "Unsupervised"],
    ["5", "Train vs test"], ["6", "Hypothesis space"], ["7", "Inductive bias"], ["8", "sklearn"]] });
const { nt, assert } = H;
const { BOOKS, DATA, NAVY } = B;
const f1 = (x) => Number(x).toFixed(1), f2 = (x) => Number(x).toFixed(2);
const MAP = "Unit 1 map: eight lectures, one chain";

// MCQ with a navy ring on the right option that appears on click (post_reveal.py); answer also in the notes
function Q(S, n, q, opts, ans, notes) {
  const s = H.mcq(S, n, q, opts, ans, notes);
  const col = ans % 2, row = Math.floor(ans / 2), x = 0.5 + col * 4.6, y = 2.25 + row * 1.25;
  s.addShape(H.pres().shapes.ROUNDED_RECTANGLE, { x: x - 0.05, y: y - 0.05, w: 4.5, h: 1.1, rectRadius: 0.1,
    fill: { type: "none" }, line: { color: NAVY, width: 3.5 }, objectName: "reveal ring" });
  H.txt(s, "Answer: " + "ABCD"[ans], { objectName: "reveal label", x: 7.6, y: 4.78, w: 1.9, h: 0.35, fontSize: 15, bold: true, color: NAVY, align: "right" });
  return s;
}
function mapSlide(S, cur, notes, nextT) { return H.unitMap(S, MAP, cur, notes, nextT); }

const decks = {};

// ======================================================================= Lecture 1
decks[1] = () => H.build("lecture-01-what-is-machine-learning", "Lecture 1: What is machine learning?", () => {
  const L = N.L1, S = "Lecture 1";
  H.titleSlide(S, "What is machine learning?", 1,
    nt("Welcome to Machine Learning, PEC-CS701E. This is the first of 46 lectures.",
       "Today: what ML is, why we learn it, and the whole subject on one picture.",
       "No maths today beyond counting. One real dataset: 150 iris flowers.",
       "Keep your phone: the first example is already inside it."));
  H.hook(S, "Who decided this SMS is spam?", "Spam?", "'You WON 5000 rupees, claim FREE gift'",
    [["FREE", "hot"], ["claim", "hot"], ["WON", "hot"]],
    "Nobody typed a rule for each SMS. The filter learned from many marked examples.",
    nt("Ask: your phone or mail app moves some messages to spam. Who wrote that rule?",
       "No programmer wrote 'if this exact SMS then spam'. New spam appears every day.",
       "The filter looked at many messages that people marked as spam or not spam, and found the pattern.",
       "That is machine learning in one line: the rule comes from the data."));
  H.trans(S, "From programming to learning", "What you know: programming",
    "You write rules. It follows them.", "Today: machine learning", "You give examples. It finds rules.",
    nt("Smooth start: you have written programs for six semesters. In every one, you wrote the rules.",
       "Machine learning turns this around. We give examples with answers, and the computer finds the rule.",
       "The rule it finds is called a model. Later we use the model on new examples.",
       "Formal names: rule-based (hand-written) programming vs data-driven learning."),
    "Why learn this?");
  H.cards(S, "Why machine learning is taught", [["Too many rules", "Spam changes daily."],
    ["Plenty of data", "SMS, UPI, photos."], ["Used everywhere", "Phones, banks, maps."]],
    nt("Why this subject? Three reasons.",
       "One: for many jobs we cannot write all the rules. Spam, faces, handwriting, fraud keep changing.",
       "Two: data is everywhere now: every UPI payment, SMS, photo and sensor reading is an example.",
       "Three: the products you use daily already learn from data. Engineers who build them need this subject."),
    "The difference, in one picture.", { num: true, hot: 0 });
  H.picture(S, "1-1-rules-vs-learning.png", "Old way: rules and data go into a program, answers come out. ML: data and answers go in, rules come out",
    nt("Top row, the old way: rules plus data go into a program; answers come out.",
       "Bottom row, machine learning: data plus answers (examples) go in; rules come out. The rules are the model.",
       "Spam example: old way, you type 'if FREE then spam'. ML: you show many marked SMS and the rule comes out.",
       "Formal names: rule-based system vs data-driven (learned) model."));
  H.definition(S, "Definition: learning a rule from examples",
    "Machine learning: a program learns its rule from data.",
    "Input", "100 flowers: petal length, kind", "learn", "Output", `rule: petal > ${L.best_t} cm → virginica`,
    nt("One input, one output. Input: 100 real iris flowers, each with its petal length and its kind.",
       `The learning step tries many cuts and keeps the best one. Output: 'petal longer than ${L.best_t} cm means virginica'.`,
       "Nobody typed 4.75. The data chose it. This is the whole idea of the subject.",
       "Formal definition (Mitchell, 1997): a program learns from experience E for task T if its performance P improves with E."));
  H.outcomes(S, ["Say what ML is", "Rules learned from data, not typed."], ["Name the ML types", "With answers, without answers, by reward."], "1.1 and 1.2", "CO1");
  H.picture(S, "1-1-nutshell.png", "The whole subject: data, learn a model, predict or group, check, scale up, mapped to the five units",
    nt("This is the whole subject on one picture. Every lecture is one box on this line.",
       "Data (Unit 1), learn a model (Units 2 and 4), predict or group (Units 2 and 3), check (Units 4 and 5), scale up (Unit 5).",
       `Top line: one example all the way through: 100 flowers, a rule, an answer, ${100 - L.best_wrong} of 100 right.`,
       "Tell them: 'This much it is.' Five boxes. We fill them one by one."));
  mapSlide(S, 0, nt("Unit 1 has eight lectures, all for CO1: understand what ML is and how to set up a problem.",
    "Lectures 2 to 4: the three kinds of problem (classify, predict a number, find groups).",
    "Lectures 5 to 7: why a model works on new data, or fails. Lecture 8: your first model in Python.",
    "Today is Lecture 1, in red."), "Start with the spam filter.");
  H.picture(S, "1-1-spam-words.png", "In 10 example SMS, 'click' and 'free' appear mostly in spam",
    nt("Ten example SMS, made up for teaching: five spam, five normal.",
       `'click' is in ${L.word_counts.click[0]} spam and ${L.word_counts.click[1]} normal. 'free' is in ${L.word_counts.free[0]} spam and ${L.word_counts.free[1]} normal.`,
       "These word counts are features (numbers that describe an example). The computer learns from features, not from text.",
       "Ask: which word would you trust most to mark spam?"));
  H.table(S, "The hand rule 'if FREE then spam' fails 3 times", [["Example SMS", "Real", "Rule says"],
    [L.rule_wrong[0], "spam", "normal"], [L.rule_wrong[1], "spam", "normal"], [L.rule_wrong[2], "normal", "spam"]],
    nt("Try the hand-written rule: 'if the SMS has the word FREE, it is spam'.",
       `It gets ${L.rule_wrong.length} of the 10 SMS wrong: two spam SMS have no 'free', and one normal SMS has 'free'.`,
       "We could add more rules: 'click', 'claim', 'KYC'... and spammers change the words next week.",
       "This is why a learned rule, updated from new marked data, wins."),
    "So let the computer search for the rule.", { colW: [5.6, 1.6, 1.8], rowH: 0.55 });
  H.picture(S, "1-1-threshold-search.png", `Trying every cut on petal length: ${L.best_t} cm makes the fewest mistakes, ${L.best_wrong} of 100`,
    nt("Now real data: 50 versicolor and 50 virginica iris flowers, petal length in cm.",
       "The computer tries each cut and counts mistakes. Bottom bars: mistakes for each cut.",
       `The best cut is ${L.best_t} cm with ${L.best_wrong} mistakes out of 100. That cut is the learned rule.`,
       "So learning is a search: try many rules, keep the one with the fewest mistakes."));
  H.mathRows(S, "Worked example: learn the cut from 6 flowers", [
    ["versicolor", L.few_vers.map(f1).join("   ") + "  cm"],
    ["virginica", L.few_virg.slice().sort().map(f1).join("   ") + "  cm"],
    ["the gap", `max versicolor ${f1(Math.max(...L.few_vers))}, min virginica ${f1(Math.min(...L.few_virg))}`],
    ["the cut", `(${f1(Math.max(...L.few_vers))} + ${f1(Math.min(...L.few_virg))}) ÷ 2 = ${f1(L.few_t)} cm`, 20, true]],
    nt("Do this on paper. Six real flowers, petal length in cm: three versicolor and three virginica.",
       "Every versicolor is shorter than every virginica. So any cut in the gap makes zero mistakes on these six.",
       `Put the cut in the middle of the gap: (4.8 + 5.6) ÷ 2 = ${f1(L.few_t)} cm.`,
       "Keep this number: in ten minutes we test it on 94 new flowers."),
    "Now the computer does the same search on all 100.");
  H.codeSlide(S, "Python: the computer tries the cuts", N.L1.py,
    nt("Real output, captured by running this code. Data: scikit-learn's iris.",
       "keep = y > 0 keeps only versicolor (1) and virginica (2). petal is column 2, petal length in cm.",
       "The loop tries four cuts and counts mistakes; it keeps the cut with the fewest.",
       `It prints the learned rule: petal > ${L.best_t} cm means virginica. The rule came from data.`));
  H.picture(S, "1-1-ml-types.png", "Supervised: names given; unsupervised: no names; reinforcement: learn by reward",
    nt("Three ways to learn. Left: supervised learning. Every flower comes with its name (the answer).",
       "Middle: unsupervised learning. Same flowers, no names. The computer finds groups by itself (Lecture 4).",
       "Right: reinforcement learning. An agent tries moves and gets a reward: +10 at the goal, −10 in the trap.",
       "This course spends most time on the first two. Reinforcement learning is only named today."));
  H.cards(S, "Three types of machine learning", [["Supervised", "Answers given. Spam or not?"],
    ["Unsupervised", "No answers. Group customers."], ["Reinforcement", "Reward. Win a game."]],
    nt("Supervised (learning with answers): spam filter, fruit grading, loan yes or no. Lectures 2 and 3.",
       "Unsupervised (learning without answers): group shop customers, compress photos. Lecture 4 and Unit 3.",
       "Reinforcement (learning from reward): game-playing programs, robots. Named here only.",
       "Ask: a map app predicts travel time from past trips. Which type? (Supervised.)"),
    "When does learning go wrong?", { num: true, hot: 0 });
  H.picture(S, "1-1-failure-few-flowers.png", `Learned from 6 flowers the cut makes ${L.few_wrong} mistakes on ${L.n_rest} new flowers; from 100 only ${L.full_wrong_on_rest}`,
    nt(`Failure case: our hand-worked cut of ${L.few_t} cm, learned from 6 flowers, makes ${L.few_wrong} mistakes on the other ${L.n_rest}.`,
       `The cut learned from all 100 (${L.best_t} cm) makes only ${L.full_wrong_on_rest} mistakes on the same ${L.n_rest} flowers.`,
       "Six flowers were too few: they hid the overlap. The rule fitted them and failed on new ones.",
       "Lesson: ML is only as good as its data. Lecture 5 measures this properly."));
  H.cards(S, "ML needs three things to work", [["Enough data", "Six flowers were not enough."],
    ["Good features", "Numbers that carry the answer."], ["A check", "Test on new examples."]],
    nt("Enough data: more examples show the real overlap and the real pattern.",
       "Good features: petal length carries the kind; a flower's ID number would not.",
       "A check: always measure on examples the model has not seen (Lecture 5).",
       "If any one is missing, the learned rule can look good and still fail."),
    null, { num: true, hot: 2 });
  H.bridge(S, "Lecture 2: Classification", "Today one number made one cut. Next: two numbers, a border line, and the T-E-P definition.",
    nt("Next lecture we stay with supervised learning, where the answer is a class name.",
       "We use two features at once (petal length and width) and draw a border line, called the decision boundary.",
       "We also learn a precise way to describe any ML problem: Task, Experience, Performance (T-E-P).",
       "Homework: write two everyday problems where the answer is a name, not a number."));
  H.threeThings(S, [["Rules from data", "Examples in, rule out."], ["Three types", "Answers, no answers, reward."],
    ["Data decides", "Too few examples, bad rule."]],
    nt("Ask three students to say one each in their own words.",
       "1: in ML the computer finds the rule (the model) from examples; we do not type it.",
       "2: supervised (answers given), unsupervised (no answers), reinforcement (reward).",
       `3: the rule is only as good as the data: 6 flowers gave ${L.few_wrong} mistakes, 100 flowers gave ${L.full_wrong_on_rest}.`));
  Q(S, 1, "In machine learning, the rule (model) comes from…", ["the programmer's if-else", "examples with answers", "the user manual", "a random guess"], 1,
    nt("Answer: B. The model is learned from data: examples with their answers.",
       "A is the old rule-based way: a person writes the rules.",
       "C: no manual holds the spam rule; it changes every week.",
       "D: learning starts from data, not from a random guess."));
  Q(S, 2, "Grouping shop customers with no labels given is…", ["supervised learning", "reinforcement learning", "rule-based programming", "unsupervised learning"], 3,
    nt("Answer: D. No labels (no answers) are given, so it is unsupervised learning.",
       "A, supervised, needs an answer for every training example.",
       "B, reinforcement, learns from rewards after actions, not from a pile of data.",
       "C, rule-based, means a person writes the rule."));
  Q(S, 3, `A cut learned from only 6 flowers fails on new flowers mainly because…`, ["too few examples were seen", "petal length is useless", "Python made an error", "the flowers changed"], 0,
    nt(`Answer: A. Six flowers hid the overlap; the cut fitted them and made ${L.few_wrong} mistakes on new ones.`,
       `B is wrong: the same feature from 100 flowers made only ${L.full_wrong_on_rest} mistakes.`,
       "C is wrong: the code was correct; the data was too small.",
       "D is wrong: the same 94 flowers were used for both rules."));
  H.readMore(S, [["Mitchell", BOOKS.mitchell + ", Ch. 1"], ["Murphy", BOOKS.murphy + ", Ch. 1"],
    ["Chopra", BOOKS.chopra + ", Ch. 1"]], `${DATA.iris}. The 10 SMS are example messages written for teaching.`,
    nt("Mitchell Chapter 1 gives the classic definition with task, experience and performance.",
       "Murphy Chapter 1 gives the types of ML with many short examples.",
       "Chopra Chapter 1 is the course text in the session plan; read it before Lecture 2.",
       "Iris is a real dataset from 1936; the SMS were made up for this class."));
});

// ======================================================================= Lecture 2
decks[2] = () => H.build("lecture-02-classification", "Lecture 2: Classification", () => {
  const L = N.L2, S = "Lecture 2";
  H.titleSlide(S, "Classification: naming a class", 2,
    nt("Lecture 2 of Unit 1. Topic: classification problems.",
       "We use labelled data, draw a decision boundary and write a problem as T-E-P.",
       "Data: the same real iris flowers as Lecture 1, now with two features.",
       "By the end you can set up any classification problem on paper."));
  H.hook(S, "Rohu or katla? The fish seller knows in one look", "Rohu?", "a name from a short list",
    [["size"], ["colour"], ["head shape"]],
    "He looks at a few features and says a name. A classifier does the same.",
    nt("At any Hooghly fish market the seller names the fish in one look: rohu, katla, or something else.",
       "He looks at features: size, colour, head shape. His answer is a name from a short list.",
       "He learned it from years of examples, not from a written rule book.",
       "That is classification: features in, a class name out."));
  H.trans(S, "From Lecture 1: one cut, now a border", "Last time (Lecture 1)",
    `One number, one cut: petal > ${N.L1.best_t} cm.`, "Today (Lecture 2)", "Two numbers, one border line.",
    nt(`Last time the computer learned one cut on petal length: ${N.L1.best_t} cm, with ${N.L1.best_wrong} mistakes in 100.`,
       "That was already classification: the answer was a kind of flower.",
       "Today we give it two features, petal length and width, and let it draw a border line.",
       "We also learn how to describe any ML problem in three words: task, experience, performance."),
    "Why classification first?");
  H.cards(S, "Why classification matters", [["The most common job", "Spam, fraud, disease, digits."],
    ["Answer is a name", "From a fixed list of classes."]],
    nt("Most ML in daily life is classification: is this UPI payment fraud, is this SMS spam, which digit is this.",
       "The answer is always a class: a name from a fixed list decided before learning.",
       "Two classes is called binary classification; three or more is multi-class.",
       "Almost every Unit 2 method (trees, KNN, SVM, Naive Bayes) is a classifier."),
    "Now the definition.", { hot: 0 });
  H.definition(S, "Definition: classification",
    "Classification: predict the class of a new example from its features.",
    "Input", `flower: petal ${f1(L.new[0])} cm long, ${f1(L.new[1])} cm wide`, "classifier", "Output", L.new_class,
    nt("One input, one output. Input: a new flower with petal length 4.9 cm and width 1.6 cm.",
       `The classifier is the rule we learn today: length + width > ${f2(L.line_c)} means virginica.`,
       `4.9 + 1.6 = ${f1(L.new_sum)}, more than ${f2(L.line_c)}, so the output is '${L.new_class}'.`,
       "Formal name: a classifier is a function from features to a class label."));
  H.outcomes(S, ["Set up a classification task", "Features, label, decision boundary."], ["Write a problem as T-E-P", "Task, experience, performance."], "1.3", "CO1");
  mapSlide(S, 1, nt("We are on Lecture 2 of eight.", "Lectures 2, 3 and 4 cover the three kinds of problem.",
    "Today: the answer is a class name. Next time: the answer is a number.", "Lecture 8 runs today's idea in scikit-learn."), "First: what labelled data looks like.");
  H.table(S, "Labelled data: features plus the answer", [["Sepal length", "Sepal width", "Petal length", "Petal width", "Label (kind)"],
    ...L.rows.map((r) => [f1(r[0]), f1(r[1]), f1(r[2]), f1(r[3]), r[4]])],
    nt("Five real rows of the iris data. All lengths are in cm.",
       "Each row is one example. The first four columns are features (measured inputs).",
       "The last column is the label (the answer a person gave). Data with labels is labelled data.",
       "Supervised learning needs this label column. Getting labels is often the costly part."),
    "150 rows like these, drawn as dots:", { rowH: 0.5 });
  H.picture(S, "1-2-iris-scatter.png", "150 real iris flowers on petal length and width: each kind sits in its own area",
    nt("Each dot is one flower: x = petal length, y = petal width. Colour is the label.",
       "Setosa sits alone at the bottom left. Versicolor and virginica touch near the middle.",
       "Features are the two numbers; the label is the colour.",
       "Ask: where would you draw a line to separate navy from amber?"));
  H.cards(S, "Three words for every classification problem", [["Example", "One flower, one SMS."],
    ["Features", "Its measured numbers, x."], ["Label", "Its class, y."]],
    nt("Example (also: instance, sample): one thing we classify, like one flower or one SMS.",
       "Features x (x = the input numbers): the measurements we feed in.",
       "Label y (y = the answer): the class a person gave. The model predicts ŷ ('y hat' = the guess).",
       "We use x, y and ŷ in every lecture from now on."),
    "Now the border between classes.", { num: true, hot: 1 });
  H.picture(S, "1-2-boundary.png", `A straight cut makes ${N.L1.best_wrong} mistakes; a tilted line makes ${L.line_wrong}`,
    nt(`Left: Lecture 1's cut, petal length > ${N.L1.best_t}: ${N.L1.best_wrong} wrong (red rings).`,
       `Right: a tilted line, length + width > ${f2(L.line_c)}: only ${L.line_wrong} wrong.`,
       "The line where the answer changes from one class to another is the decision boundary.",
       "Using two features let the border tilt, and it made fewer mistakes."));
  H.mathRows(S, "Worked example: classify a new flower", [
    ["the rule", `length + width > ${f2(L.line_c)}  →  virginica`],
    ["new flower", `length ${f1(L.new[0])} cm, width ${f1(L.new[1])} cm`],
    ["add", `${f1(L.new[0])} + ${f1(L.new[1])} = ${f1(L.new_sum)}`],
    ["compare", `${f1(L.new_sum)} > ${f2(L.line_c)}  →  ${L.new_class}`, 20, true]],
    nt(`The rule came from data: the computer tried sums from ${f2(L.line_cs[0])} to ${f2(L.line_cs[L.line_cs.length - 1])} and kept ${f2(L.line_c)}.`,
       "For a new flower, add its petal length and width, then compare with the number.",
       `4.9 + 1.6 = ${f1(L.new_sum)}, which is above ${f2(L.line_c)}, so the answer is ${L.new_class}.`,
       "Students try: length 4.5, width 1.5. (Sum 6.0, below 6.45: versicolor.)"),
    "How good is this rule? Count.");
  H.mathRows(S, "Accuracy: the share of right answers", [
    ["flowers", "100 (versicolor + virginica)"],
    ["wrong", `${L.line_wrong}`],
    ["right", `100 − ${L.line_wrong} = ${100 - L.line_wrong}`],
    ["accuracy", `${100 - L.line_wrong} ÷ 100 = ${(L.acc / 100).toFixed(2)}  (${L.acc}%)`, 20, true]],
    nt("Accuracy = number right ÷ number of examples. It is the simplest performance measure.",
       `The tilted line is right on ${100 - L.line_wrong} of 100 flowers: accuracy ${(L.acc / 100).toFixed(2)}.`,
       `The single cut from Lecture 1 had ${L.thr_acc}%. Two features helped.`,
       "Lecture 42 shows when accuracy misleads, for example when one class is rare."),
    "Python checks the count.");
  H.codeSlide(S, "Python: test the border line on 100 flowers", N.L2.py,
    nt("Real output, captured by running this code on scikit-learn's iris.",
       "np.where(L + W > 6.45, 2, 1) applies the rule to all 100 flowers at once: 2 = virginica, 1 = versicolor.",
       `(guess == name).sum() counts right answers: ${100 - L.line_wrong} of 100.`,
       "In Lecture 8 a library learns such borders for us."));
  H.cards(S, "T-E-P: any learning problem in three parts", [["T: Task", "Name the iris kind."],
    ["E: Experience", "100 labelled flowers."], ["P: Performance", `Accuracy: ${L.acc}%.`]],
    nt("T-E-P is Mitchell's definition (1997): a program learns from experience E for task T if performance P improves with E.",
       "Task T: what job? Name the iris kind from two petal numbers.",
       `Experience E: what data? 100 labelled flowers. Performance P: how do we score it? Accuracy, ${L.acc}%.`,
       "Writing T, E and P first is how every ML project should start."),
    "Your turn: the spam filter.", { num: true, hot: 0 });
  H.cards(S, "T-E-P for the SMS spam filter", [["T", "Mark each SMS spam or not."],
    ["E", "SMS that users marked."], ["P", "Share of SMS marked right."]],
    nt("Let students fill this in before you click to the answer.",
       "T: classify each incoming SMS as spam or not spam (two classes: binary).",
       "E: messages that users marked as spam or not. P: accuracy, the share marked right.",
       "Ask: what is a good P if 95 of 100 SMS are normal? (Lecture 42 answers this.)"),
    "When does classification struggle?", { num: true, hot: 2 });
  H.picture(S, "1-2-overlap.png", `With sepal length alone the kinds overlap; the best cut still makes ${L.sepal_best_wrong} mistakes in 100`,
    nt("Failure case: use sepal length alone instead of petal size.",
       "The two histograms overlap: many versicolor and virginica have the same sepal length.",
       `Even the best cut (${f2(L.sepal_best_t)} cm) makes ${L.sepal_best_wrong} mistakes in 100. No border can fix this.`,
       "Lesson: if the features do not carry the answer, no classifier can find it."));
  H.cards(S, "Classification fails when…", [["Features overlap", "Same numbers, different class."],
    ["Labels are wrong", "The model learns the mistakes."], ["Too few examples", "Lecture 1's six flowers."]],
    nt("Overlapping features: as with sepal length. Fix: find better features.",
       "Wrong labels: if people marked spam carelessly, the model copies their errors.",
       "Too few examples: the border fits the few and fails on new ones.",
       "All three are data problems, not code problems."),
    null, { num: true, hot: 0 });
  H.bridge(S, "Lecture 3: Regression", "Today the answer was a name. What if the answer is a number, like a score or a price?",
    nt("Next time: regression, where the output is a number, not a class.",
       "Same idea: learn from examples with answers. Different answer type.",
       "We use real patient data: body mass index in, a disease score out.",
       "Homework: write T, E and P for a fruit-grading machine at a mandi."));
  H.threeThings(S, [["Features → class", "A classifier names a class."], ["Decision boundary", "The line where the class changes."],
    ["T-E-P", "Task, experience, performance."]],
    nt("1: classification predicts a class label from features; data with labels is labelled data.",
       `2: the decision boundary separates the classes; the tilted line made ${L.line_wrong} mistakes, the cut ${N.L1.best_wrong}.`,
       "3: describe every problem as task, experience and performance before building anything.",
       "Ask a student to give T-E-P for a new example, such as handwritten PIN codes."));
  Q(S, 1, `A rule says virginica if length + width > ${f2(L.line_c)}. A flower has 4.5 and 1.5. It is…`,
    ["virginica", "setosa", "versicolor", "both kinds"], 2,
    nt(`Answer: C. 4.5 + 1.5 = 6.0, below ${f2(L.line_c)}, so the rule says versicolor.`,
       "A: virginica needs a sum above 6.45.",
       "B: setosa is not one of this rule's two classes.",
       "D: a classifier gives exactly one class per example."));
  Q(S, 2, "In T-E-P for a spam filter, 'E' is…", ["SMS that users marked", "the share marked right", "marking SMS as spam", "the phone's memory"], 0,
    nt("Answer: A. Experience is the data the program learns from: marked messages.",
       "B is P, the performance measure.",
       "C is T, the task.",
       "D is not part of T-E-P."));
  Q(S, 3, "The best sepal-length cut still makes 27 mistakes because…", ["the code has a bug", "it used too much data", "accuracy is the wrong word", "the two kinds overlap"], 3,
    nt(`Answer: D. Many versicolor and virginica share the same sepal length, so ${L.sepal_best_wrong} mistakes remain.`,
       "A: the count is correct; the data overlaps.",
       "B: more data does not remove an overlap.",
       "C: accuracy is fine here; the feature is the problem."));
  H.readMore(S, [["Mitchell", BOOKS.mitchell + ", Ch. 1.1"], ["Géron", BOOKS.geron + ", Ch. 3"],
    ["Chopra", BOOKS.chopra + ", Ch. 1"]], `${DATA.iris}.`,
    nt("Mitchell section 1.1 gives the T-E-P definition with three examples.",
       "Géron Chapter 3 is a practical tour of classification in scikit-learn.",
       "Chopra Chapter 1 covers types of learning problems.",
       "Data: the iris flowers from scikit-learn."));
});

// ======================================================================= Lecture 3
decks[3] = () => H.build("lecture-03-regression", "Lecture 3: Regression", () => {
  const L = N.L3, S = "Lecture 3";
  const p = L.patients;
  H.titleSlide(S, "Regression: predicting a number", 3,
    nt("Lecture 3 of Unit 1. Topic: regression problems.",
       "We compare regression with Lecture 2's classification.",
       "Real data: 442 diabetes patients from scikit-learn, and Mauna Loa CO2 readings.",
       "Linear regression itself (how the line is found) is Unit 2, Lectures 9 and 10."));
  H.hook(S, "How late is the Bandel local today?", "? min", "the answer is a number, not a name",
    [["late or on time?"], ["how many minutes?", "hot"]],
    "'Late or not' is a class. 'How many minutes late' is a number.",
    nt("Every daily passenger on the Howrah–Bandel line asks this.",
       "Question 1: will it be late? Answer: yes or no. That is classification (Lecture 2).",
       "Question 2: how many minutes late? Answer: a number like 7 or 12. That is regression.",
       "Same situation, two different questions. Today: the number question."));
  H.trans(S, "From Lecture 2: a name, now a number", "Last time (Lecture 2)",
    `Answer was a name: ${N.L2.new_class}.`, "Today (Lecture 3)", "Answer is a number: a score.",
    nt("Last time: features in, a class name out, with a decision boundary.",
       "Today: features in, a number out. The model is a line through the data, not a border between classes.",
       "Both are supervised learning: every training example has an answer.",
       "Only the type of the answer changes."),
    "Why do we need regression?");
  H.cards(S, "Why regression matters", [["Many answers are numbers", "Price, rain, marks, delay."],
    ["Same data, other question", "You choose: number or class."]],
    nt("Prices, rainfall, exam marks, delivery times, electricity units: all numbers.",
       "Shops forecast sales, weather offices forecast rain, apps forecast arrival time: all regression.",
       "The same data can answer a number question or a class question. You choose which, before learning.",
       "Today we do both on one dataset."),
    "Now the definition.", { hot: 0 });
  H.definition(S, "Definition: regression",
    "Regression: predict a number for a new example from its features.",
    "Input", "patient: BMI 30", "line", "Output", `score ${L.pred30}`,
    nt("One input, one output. Input: a patient with body mass index (BMI) 30.",
       `The model is a straight line learned from 442 real patients: y = ${L.a} + ${L.b} × BMI.`,
       `Output: a disease progression score of about ${L.pred30}, measured one year later.`,
       "Formal name: the output is a continuous (any value) target."));
  H.outcomes(S, ["Set up a regression task", "Input x, output y, a line."], ["Tell regression from classification", "Number answer or class answer."], "1.4", "CO1");
  mapSlide(S, 2, nt("Lecture 3 of eight.", "Lecture 2: answer is a class. Today: answer is a number.",
    "Lecture 4: no answer at all (unsupervised).", "Unit 2 opens with linear regression in full (Lectures 9 and 10)."), "Meet the patients.");
  H.picture(S, "1-3-diabetes-line.png", `442 real patients: higher BMI, higher score; the line predicts ${L.pred30} at BMI 30`,
    nt(`Each dot is one real patient (scikit-learn diabetes data, ${L.n} patients). x = BMI, y = disease score one year later.`,
       "The red line is the best straight line through the cloud. It goes up: higher BMI, higher score on average.",
       `At BMI 30 the line reads ${L.pred30}. Average miss: ${L.mae} points, on scores from ${L.ymin} to ${L.ymax}.`,
       "The cloud is wide: BMI alone explains only part of the score."));
  H.cards(S, "Four words for regression", [["x: input", "BMI."], ["y: target", "The real score."],
    ["ŷ: prediction", "The line's value."], ["residual", "y − ŷ."]],
    nt("x (the input feature): here, BMI.",
       "y (the target, the true answer): the real score of the patient.",
       "ŷ, said 'y hat' (the prediction): the value on the line. The residual (the miss) is y − ŷ.",
       "A good regression model has small residuals on new patients."),
    "One prediction by hand.", { hot: 2 });
  H.mathRows(S, "Worked example: predict for BMI 30", [
    ["the line", `ŷ = a + b·x,   a = ${L.a},  b = ${L.b}`],
    ["put x = 30", `ŷ = ${L.a} + ${L.b} × 30`],
    ["multiply", `ŷ = ${L.a} + ${f1(L.b * 30)}`],
    ["answer", `ŷ = ${f1(L.a + L.b * 30)} ≈ ${L.pred30}`, 20, true]],
    nt("a (intercept, the line's value at x = 0) and b (slope, the rise per one unit of x) came from the data.",
       `b = ${L.b} means each extra BMI point adds about ${f1(L.b)} to the predicted score.`,
       `${L.b} × 30 = ${f1(L.b * 30)}; then ${L.a} + ${f1(L.b * 30)} = ${f1(L.a + L.b * 30)}, about ${L.pred30}.`,
       "How a and b are found is Lecture 9 and 10 (least squares and gradient descent)."),
    "Now check the line on three real patients.");
  assert(Math.round(L.a + L.b * 30) === L.pred30, "BMI-30 prediction mismatch");
  H.table(S, "Three real patients: real score vs the line", [["Patient", "BMI (x)", "Real score (y)", "Line says (ŷ)", "Miss |y − ŷ|"],
    ...p.map((r, i) => [String(i + 1), f1(r[0]), String(r[1]), String(r[2]), String(r[3])])],
    nt("Three real patients from the dataset, the first three rows.",
       `Patient 1: BMI ${f1(p[0][0])}, real ${p[0][1]}, line ${p[0][2]}: missed by ${p[0][3]}.`,
       `Across all ${L.n} patients the average miss is ${L.mae}. |y − ŷ| means the miss without its sign.`,
       "Formal name: mean absolute error (MAE). Lecture 9 uses the squared miss instead."),
    `Average miss over all ${L.n}: ${L.mae} points.`, { rowH: 0.55 });
  H.codeSlide(S, "Python: fit the line and predict", N.L3.py,
    nt("Real output, captured by running this code on scikit-learn's diabetes data (raw values: scaled=False).",
       "np.polyfit(bmi, y, 1) finds the best straight line (degree 1). It returns slope b, then intercept a.",
       `It predicts ${L.pred30} for BMI 30, and the average miss is ${L.mae}.`,
       "Lecture 10 does the same with scikit-learn's LinearRegression."));
  H.picture(S, "1-3-two-questions.png", "Same 442 patients: regression predicts the score; classification says high or low",
    nt("Left, regression: predict the score itself, a number.",
       `Right, classification: is the score above the middle value (${L.median})? One BMI cut at ${f2(L.bmi_t)}.`,
       `The cut names ${L.bmi_acc}% of patients right. The line misses by ${L.mae} points on average.`,
       "You cannot compare these two numbers: they measure different questions."));
  H.table(S, "Regression vs classification", [["", "Regression", "Classification"],
    ["Answer", "a number (189)", "a class (virginica)"], ["Model draws", "a line through points", "a border between groups"],
    ["Checked with", "average miss", "accuracy"], ["Example", "minutes late", "late or not"]],
    nt("Read each row. The key row is the first: what type is the answer?",
       "Regression draws a line or curve through the points; classification draws a border between classes.",
       "So they are checked differently: average miss for regression, accuracy for classification.",
       "Same train delay data can give both questions."),
    "Quick sort: which is which?", { rowH: 0.55, colW: [2.2, 3.4, 3.4] });
  H.cards(S, "Sort these four: number or class?", [["Rain tomorrow, mm", "Regression"], ["Rain tomorrow?", "Classification"],
    ["Exam marks", "Regression"], ["Pass or fail", "Classification"]],
    nt("Ask students to shout the answer before you point at each card.",
       "Rain in millimetres is a number: regression. 'Will it rain?' is yes or no: classification.",
       "Marks out of 100 is a number: regression. Pass or fail is a class.",
       "Trap question: a 1-to-5 star rating can be treated either way. Ask what they would choose and why."),
    "When does a straight line fail?", { hot: 0 });
  H.picture(S, "1-3-co2-line-fails.png", `A straight line misses CO2's yearly up-and-down by ${L.co2_mae} ppm on average`,
    nt("Failure case: real monthly CO2 in the air at Mauna Loa, 1990 to 1994 (statsmodels data).",
       `CO2 rises about 7 ppm over the five years and swings about 6 ppm each year (${L.co2_swing} ppm from lowest to highest).`,
       `A straight line catches the rise but misses the swing: average miss ${L.co2_mae} ppm, always in a wave.`,
       "The model's shape was wrong. Lecture 6 calls this the hypothesis space."));
  H.cards(S, "Why the line failed, and the fix", [["Wrong shape", "A line cannot bend."], ["Fix", "A curve or more features."],
    ["Next steps", "Lecture 6; Lecture 34."]],
    nt("The failure was not too little data: 60 months is plenty. The model shape could not bend.",
       "Fix 1: use a curved model (more terms). Fix 2: add a feature such as the month.",
       "Lecture 6 explains model families; Lecture 34 does time series properly.",
       "Lesson: check the leftover misses for a pattern. A pattern means the model is missing something."),
    null, { num: true, hot: 0 });
  H.bridge(S, "Lecture 4: Unsupervised learning", "So far every example had an answer. What can we learn when there are no answers at all?",
    nt("Lectures 2 and 3 were supervised: every example came with its answer.",
       "Next time the answers are gone. We still find groups, shrink data and spot rare values.",
       "Same iris flowers, but we hide the names.",
       "Homework: give two number questions and two class questions from your own day."));
  H.threeThings(S, [["Answer is a number", "Regression predicts a value."], ["ŷ = a + b·x", "Intercept and slope."],
    ["Check the shape", "A line cannot bend."]],
    nt("1: regression predicts a number; classification predicts a class.",
       `2: the line ŷ = a + b·x; here a = ${L.a}, b = ${L.b}, so BMI 30 gives ${L.pred30}.`,
       "3: if the misses form a pattern, the model shape is wrong (the CO2 wave).",
       "Ask: is 'number of passengers tomorrow' regression or classification?"));
  Q(S, 1, "Predicting tomorrow's onion price in rupees is…", ["regression", "classification", "clustering", "reinforcement learning"], 0,
    nt("Answer: A. The answer is a number (a price), so it is regression.",
       "B: classification would ask 'will the price go up, yes or no?'.",
       "C: clustering has no answer column at all.",
       "D: no actions or rewards are involved."));
  Q(S, 2, `With ŷ = ${L.a} + ${L.b}·x, the prediction for x = 20 is about…`, [`${Math.round(L.a + L.b * 10)}`, `${Math.round(L.b * 20)}`, `${Math.round(L.a + L.b * 20)}`, `${Math.round(L.a)}`], 2,
    nt(`Answer: C. ${L.a} + ${L.b} × 20 = ${f1(L.a + L.b * 20)}, about ${Math.round(L.a + L.b * 20)}.`,
       `A uses x = 10 by mistake: ${Math.round(L.a + L.b * 10)}.`,
       `B forgets the intercept a: ${L.b} × 20 = ${Math.round(L.b * 20)}.`,
       `D is only the intercept, the value at x = 0.`));
  Q(S, 3, "The straight line misses CO2 in a regular wave. The best reading is…", ["the data is wrong", "the model shape cannot bend", "we need fewer months", "use accuracy instead"], 1,
    nt("Answer: B. The misses form a seasonal wave, so the straight-line shape is the problem.",
       "A: the data is real, carefully measured CO2.",
       "C: fewer months would not add the missing bend.",
       "D: accuracy is for classes; CO2 is a number."));
  H.readMore(S, [["Murphy", BOOKS.murphy + ", Ch. 1.2"], ["ESL", BOOKS.esl + ", Ch. 2"],
    ["Chopra", BOOKS.chopra + ", Ch. 1"]], `${DATA.diabetes}; ${DATA.co2}.`,
    nt("Murphy section 1.2 contrasts classification and regression with pictures.",
       "ESL Chapter 2 is the classic overview of supervised learning (harder; skim the start).",
       "Chopra Chapter 1 has the course-level summary.",
       "Data: diabetes patients from scikit-learn, CO2 from statsmodels."));
});

// ======================================================================= Lecture 4
decks[4] = () => H.build("lecture-04-unsupervised-learning", "Lecture 4: Unsupervised learning", () => {
  const L = N.L4, S = "Lecture 4";
  const ct = L.crosstab;
  H.titleSlide(S, "Unsupervised learning: no answers given", 4,
    nt("Lecture 4 of Unit 1. Topic: unsupervised learning.",
       "Three jobs: clustering, dimensionality reduction and density estimation.",
       "Real data: iris flowers with the names hidden, and 1,797 handwritten digits.",
       "Each method gets its own lectures in Unit 3; today is the map."));
  H.hook(S, "Six friends' data use: two groups, no labels", "2 groups", "monthly mobile data, GB (example numbers)",
    [[L.gb_sorted.slice(0, 3).map(f1).join("  ")], [L.gb_sorted.slice(3).map(f1).join("  "), "hot"]],
    "Light users and heavy users. Nobody named them; the numbers made the groups.",
    nt("Six friends write their monthly mobile data use in GB. These are example numbers.",
       "Nobody says who is a 'light user' or a 'heavy user'. There is no answer column.",
       "Yet two groups jump out: three near 1.4 GB, three near 8 GB.",
       "Finding such groups without labels is unsupervised learning."));
  H.trans(S, "From Lectures 2 and 3: the answers disappear", "Last time (Lectures 2–3)",
    "Every example had an answer (class or number).", "Today (Lecture 4)", "No answers. Find structure.",
    nt("Lectures 2 and 3 were supervised: every training example came with its label.",
       "Labels cost time and money: a person must mark every SMS, every photo, every patient.",
       "Today the labels are gone. We look for structure in the features alone.",
       "Formal name: unsupervised learning (learning without labels)."),
    "Why learn without answers?");
  H.cards(S, "Why unsupervised learning", [["Labels are costly", "Someone must mark each one."],
    ["Find hidden groups", "Customers, songs, news."], ["Prepare data", "Shrink before other models."]],
    nt("Labels cost: a doctor must read every scan; a person must mark every SMS.",
       "Raw data is cheap: shops have millions of bills with no labels.",
       "Grouping finds customer types; shrinking makes data easier to draw and faster to learn from.",
       "Often unsupervised steps come before a supervised model."),
    "Now the definition.", { num: true, hot: 0 });
  H.definition(S, "Definition: unsupervised learning",
    "Unsupervised learning: find structure in unlabelled data.",
    "Input", "150 flowers, 4 numbers each, no names", "K-Means", "Output", `3 groups; ${L.agree} of 150 match`,
    nt("One input, one output. Input: 150 real iris flowers, four measurements each, names hidden.",
       "The method is K-Means clustering (Lecture 21), asked for 3 groups.",
       `Output: three groups of sizes ${L.sizes.join(", ")}. When we peek at the hidden names, ${L.agree} of 150 match a kind.`,
       "Nobody told it what a setosa is. The structure was already in the numbers."));
  H.outcomes(S, ["Name the three jobs", "Group, shrink, how common."], ["Give a use for each", "With a real example."], "1.5", "CO1");
  mapSlide(S, 3, nt("Lecture 4 of eight.", "Lectures 2 and 3 were supervised; today is unsupervised.",
    "Clustering returns in Lectures 21 to 23, PCA in Lectures 24 to 26.", "Lecture 5 asks how we check any model."), "The three jobs.");
  H.cards(S, "Three unsupervised jobs", [["Clustering", "Put similar examples together."],
    ["Dimensionality reduction", "Many numbers to a few."], ["Density estimation", "How common is each value?"]],
    nt("Clustering (grouping similar examples): customer groups, news topics.",
       "Dimensionality reduction (fewer numbers per example): 64 pixels down to 2 for a picture.",
       "Density estimation (how common each value is): rare values flag fraud or faults.",
       "We see one real example of each in the next slides."),
    "Clustering, by hand first.", { num: true, hot: 0, headH: 0.8 });
  H.mathRows(S, "Worked example: split the friends at the biggest gap", [
    ["sorted GB", L.gb_sorted.map(f1).join("   ")],
    ["gaps", L.gaps.map(f1).join("   ")],
    ["biggest gap", `${f1(L.big_gap)}  (between ${f1(L.gb_sorted[2])} and ${f1(L.gb_sorted[3])})`],
    ["group means", `light ${f2(L.mean_lo)} GB,   heavy ${f2(L.mean_hi)} GB`, 20, true]],
    nt("Do it on paper. Sort the six numbers. Write the gap between neighbours.",
       `The biggest gap is ${f1(L.big_gap)} GB, between ${f1(L.gb_sorted[2])} and ${f1(L.gb_sorted[3])}. Cut there.`,
       `Group means: (1.2 + 1.4 + 1.5) ÷ 3 = ${f2(L.mean_lo)}; (7.9 + 8.0 + 8.4) ÷ 3 = ${f2(L.mean_hi)}.`,
       "A group's mean is its centre. K-Means (Lecture 21) works with exactly such centres."),
    "Now 150 real flowers.");
  H.picture(S, "1-4-clusters.png", `No names given, K-Means finds 3 groups; ${L.agree} of 150 flowers match the real kinds`,
    nt("Left: what the computer gets, 150 grey dots, no names.",
       `Right: what it finds, three groups of sizes ${L.sizes.join(", ")}.`,
       "Only the petal pair is drawn, but all four measurements were used.",
       "Group numbers 0, 1, 2 are arbitrary: the computer does not know the names."));
  H.table(S, "Peek at the hidden names: do the groups match?", [["Group", "setosa", "versicolor", "virginica"],
    ...ct.map((r, g) => [`group ${g}`, String(r[0]), String(r[1]), String(r[2])])],
    nt("After clustering, we peek at the real names we hid. Each row is a group.",
       `Group 1 is pure setosa (${ct[1][0]}). Group 0 is mostly versicolor (${ct[0][1]}) with ${ct[0][2]} virginica.`,
       `Count the largest number in each row: ${ct.map((r) => Math.max(...r)).join(" + ")} = ${L.agree}, which is ${L.agree_pct}%.`,
       "In real problems we cannot peek. That is what makes checking clusters hard."),
    "Now the same in Python.", { rowH: 0.55 });
  H.codeSlide(S, "Python: K-Means on iris, names hidden", N.L4.py,
    nt("Real output, captured by running this code on scikit-learn's iris.",
       "fit(X) gets only the measurements X; the names y are never given to the model.",
       "km.labels_ holds one group number per flower. Then we peek at y, only to judge.",
       "n_init=10 and random_state=0 make the run repeatable; Lecture 21 explains both."));
  H.picture(S, "1-4-digits-2d.png", `64 pixel numbers squeezed to 2: digits still form groups; the 2 keep ${L.pca_var}% of the spread`,
    nt(`Job 2: dimensionality reduction. ${L.digits_shape[0]} real handwritten digit images, each 8 × 8 = ${L.digits_shape[1]} numbers.`,
       "PCA (Lecture 25) squeezes the 64 numbers into 2 new numbers, so we can draw them.",
       `Even with only 2 numbers, the digits 0, 1, 4 and 6 sit in their own areas. The 2 numbers keep ${L.pca_var}% of the spread.`,
       "Uses: drawing data, faster learning, removing noise."));
  H.picture(S, "1-4-density.png", "Petal lengths pile up in two hills; no flower between 2 and 3 cm",
    nt("Job 3: density estimation, asking 'how common is each value?'.",
       "A histogram counts flowers in each 0.5 cm bin of petal length. Two hills appear.",
       "No flower has a petal between 2 and 3 cm. A new flower there would be unusual.",
       "Use: anomaly detection (spotting rare cases), like an odd UPI payment or a faulty machine reading."));
  H.picture(S, "1-4-noise-clusters.png", `K-Means 'finds' 3 groups in pure random dots: ${L.noise_sizes.join(", ")}`,
    nt("Failure case: 200 random dots with no groups at all (made for this slide).",
       `Ask K-Means for 3 groups and it returns 3 groups anyway: sizes ${L.noise_sizes.join(", ")}.`,
       "Clustering always gives an answer. It never says 'there are no groups here'.",
       "Lecture 22 gives the silhouette score, one way to test whether groups are real."));
  H.cards(S, "Read clusters with care", [["Always an answer", "Even in noise."], ["You choose k", "Number of groups."],
    ["Meaning is yours", "Look, then name."]],
    nt("Clustering always returns groups; check them before you believe them.",
       "k (the number of groups) is your choice; a different k gives a different story.",
       "The computer gives group 0, 1, 2. A person must look and decide what each group means.",
       "Ask: for the six friends, what would k = 3 give?"),
    "Side by side next.", { num: true, hot: 0 });
  H.table(S, "Supervised vs unsupervised", [["", "Supervised", "Unsupervised"],
    ["Data", "features + labels", "features only"], ["Goal", "predict the label", "find structure"],
    ["Check", "compare with answers", "harder: no answers"], ["Example", "spam or not", "customer groups"]],
    nt("The deciding row is the first: are labels given?",
       "Supervised predicts the label of new examples. Unsupervised describes the data itself.",
       "Checking is easy with answers (accuracy, average miss) and hard without them.",
       "Many real systems use both: group first, then label a few examples per group."),
    "Next: how do we check a model fairly?", { rowH: 0.55, colW: [2.2, 3.4, 3.4] });
  H.bridge(S, "Lecture 5: Train vs test", "A model can look perfect on data it has seen. How do we check it fairly on new data?",
    nt("We now know the three kinds of problem. Next: how to judge any model.",
       "Key idea: hide some data, learn on the rest, test on the hidden part.",
       "We meet overfitting (memorising, not learning) and underfitting.",
       "Homework: list three things in your life you could group without labels."));
  H.threeThings(S, [["No labels", "Structure from features alone."], ["Three jobs", "Group, shrink, how common."],
    ["Always an answer", "Check groups before trusting."]],
    nt("1: unsupervised learning uses no labels.",
       "2: clustering, dimensionality reduction and density estimation.",
       `3: K-Means found 3 groups even in random dots (${L.noise_sizes.join(", ")}); always check.`,
       "Ask: which of the three jobs would help a bank spot a strange payment?"));
  Q(S, 1, "Squeezing 64 pixel numbers per image into 2 numbers is…", ["clustering", "regression", "classification", "dimensionality reduction"], 3,
    nt("Answer: D. Fewer numbers per example is dimensionality reduction (here PCA).",
       "A: clustering groups examples; it does not shrink each example.",
       "B: regression predicts a target number using labels.",
       "C: classification predicts a class using labels."));
  Q(S, 2, `Sorted GB: 1.2 1.4 1.5 7.9 8.0 8.4. The biggest gap is…`, ["0.4", `${f1(L.big_gap)}`, "0.2", "8.4"], 1,
    nt(`Answer: B. 7.9 − 1.5 = ${f1(L.big_gap)}, the biggest gap, so we cut there.`,
       "A: 0.4 is the gap between 8.0 and 8.4.",
       "C: 0.2 is the gap between 1.2 and 1.4.",
       "D: 8.4 is a value, not a gap."));
  Q(S, 3, "K-Means returns 3 groups on random dots. This shows…", ["the dots had 3 groups", "K-Means needs labels", "clustering always gives groups", "the code failed"], 2,
    nt("Answer: C. K-Means always returns k groups, even when no real groups exist.",
       "A: the dots were random by design; there were no groups.",
       "B: K-Means uses no labels.",
       "D: the code ran correctly; the result needs checking."));
  H.readMore(S, [["Murphy", BOOKS.murphy + ", Ch. 1.3"], ["Bishop", BOOKS.bishop + ", Ch. 9 and 12 (preview)"],
    ["Chopra", BOOKS.chopra + ", Ch. 1"]], `${DATA.iris}; ${DATA.digits}. The six friends' GB figures are example numbers.`,
    nt("Murphy section 1.3 introduces unsupervised learning with clustering and PCA.",
       "Bishop Chapters 9 (K-Means) and 12 (PCA): preview only; we return in Unit 3.",
       "Chopra Chapter 1 gives the course-level summary.",
       "Data: iris and digits from scikit-learn; the friends' numbers are made up."));
});

// ======================================================================= Lecture 5
decks[5] = () => H.build("lecture-05-train-test-overfitting", "Lecture 5: Train vs test, overfitting", () => {
  const L = N.L5, C = N.curve, S = "Lecture 5";
  const bestTe = Math.max(...L.te_acc);
  const d4 = N.L5.py.out.split("\n").find((l) => l.startsWith("depth 4")).trim().split(/\s+/).pop();
  assert(d4 === "0.939", "depth-4 test score");
  H.titleSlide(S, "Train vs test: does it work on new data?", 5,
    nt("Lecture 5 of Unit 1. Topic: generalisation, overfitting and underfitting, the train-test split.",
       "This is the most important idea of Unit 1. Every later lecture uses it.",
       "Real data: 569 breast cancer patients from scikit-learn. Also one small example curve.",
       "Interactive file today: 1-5-overfit-underfit-interactive.html."));
  H.hook(S, "Full marks on a leaked paper. Learnt anything?", "100%", "marks on a paper you saw before the exam",
    [["memorise answers", "hot"], ["new paper: fail"]],
    "A model tested on data it has seen can fool us the same way.",
    nt("Imagine a student got the exam paper a day early and memorised every answer. Result: 100%.",
       "Does that 100% show learning? No. Give a new paper and the marks fall.",
       "A model is the same. On data it has already seen, it can simply remember the answers.",
       "Today: how to test a model fairly, on data it has never seen."));
  H.trans(S, "From Lectures 1–4: now, is it any good?", "Lectures 1–4",
    "Classify, predict, group: we built models.", "Today (Lecture 5)", "Check them fairly on new data.",
    nt("In four lectures we built rules: a cut, a border line, a regression line, groups.",
       `In Lecture 1 we already saw a warning: a cut from 6 flowers made ${N.L1.few_wrong} mistakes on new flowers.`,
       "Today we make that check a habit: hide some data, learn on the rest, test on the hidden part.",
       "Formal name: generalisation (doing well on new, unseen data)."),
    "Why does this matter so much?");
  H.cards(S, "Why a fair test matters", [["Seen data lies", "Memory looks like skill."], ["New data decides", "Real use is new."],
    ["Used all course", "Units 2 to 5."]],
    nt("On seen data, a model can score 100% by memory alone, as we will see with a deep tree.",
       "In real use every case is new: tomorrow's SMS, next month's patient.",
       "So the only honest score is the one on data the model never saw while learning.",
       "Every lecture from now on reports a test score, not a training score."),
    "The definition.", { num: true, hot: 0 });
  H.definition(S, "Definition: generalisation, checked by a test set",
    "Generalisation: doing well on new data, measured on a hidden test set.",
    "Input", `${L.n} patients, 30 numbers each`, "split, learn, test", "Output", `test accuracy ${f1(100 * d4)}%`,
    nt(`One input, one output. Input: ${L.n} real patients from the breast cancer data, 30 measurements each.`,
       `Method: hide 20% (${L.n_test} patients), learn a decision tree of depth 4 on the other ${L.n_train}, then test on the hidden ones.`,
       "Output: test accuracy 0.939, the share of hidden patients named right (benign or malignant).",
       "That number estimates how the model will do on next year's patients."));
  H.outcomes(S, ["Split data fairly", "Train set, test set, 80/20."], ["Spot over- and underfitting", "From train and test scores."], "1.6", "CO1");
  mapSlide(S, 4, nt("Lecture 5 of eight: the middle of the unit.", "Lectures 1 to 4 built models; 5 to 7 ask why they work or fail.",
    "Lecture 6: the family of models we pick from. Lecture 7: each learner's built-in habit.", "Lecture 43 extends today's split to cross-validation."), "Step 1: hide some data.");
  H.picture(S, "1-5-split.png", `Learn on ${L.n_train} patients, test on ${L.n_test} never seen`,
    nt(`The ${L.n} patients are shuffled, then cut: 80% training set (${L.n_train}), 20% test set (${L.n_test}).`,
       "The model learns only from the training set. The test set stays locked until the very end.",
       "Never look at test answers while choosing the model. That would be like the leaked paper.",
       "Formal names: training set, test set, hold-out (kept-aside) evaluation."));
  H.mathRows(S, "Worked example: the 80/20 split", [
    ["patients", `${L.n}  (${L.n_benign} benign, ${L.n_malig} malignant)`],
    ["80% train", `${L.n} × 0.8 = ${f1(L.n * 0.8)}  →  ${L.n_train}`],
    ["20% test", `${L.n} − ${L.n_train} = ${L.n_test}`],
    ["same mix", `benign share ${L.n_benign} ÷ ${L.n} = ${(L.n_benign / L.n).toFixed(2)} in both`, 20, true]],
    nt(`${L.n} × 0.8 = ${f1(L.n * 0.8)}; scikit-learn rounds the test part up, so the test set gets ${L.n_test} and training ${L.n_train}.`,
       `The data has ${L.n_benign} benign and ${L.n_malig} malignant cases.`,
       `stratify=y keeps the same mix (about ${(L.n_benign / L.n).toFixed(2)} benign) in both parts, so the test is fair.`,
       "Students check: 455 + 114 = 569."),
    "Now: what can go wrong on the test set?");
  assert(L.n_train + L.n_test === L.n, "split sizes");
  H.picture(S, "1-5-three-fits.png", "Three fits of the same 15 points: underfit straight line, just-fit wave, overfit wiggly curve, with train and test miss bars",
    nt("An example curve: y = sin(2πx) plus noise, 15 training points (navy) and 15 test points (orange rings).",
       `UNDERFIT, degree 1, a straight line: misses both (train ${f2(C.train_err[0])}, test ${f2(C.test_err[0])}). Too simple.`,
       `JUST FIT, degree 3: follows the wave (train ${f2(C.train_err[2])}, test ${f2(C.test_err[2])}). Both small and close.`,
       `OVERFIT, degree 12: train miss only ${f2(C.train_err[11])}, but test miss ${f2(C.test_err[11])}, off the scale. Memorising, not learning.`));
  H.picture(S, "1-5-u-curve.png", `Test miss falls then rises like a U; lowest at degree ${C.best_deg}; training miss keeps falling`,
    nt("Same example curve, now every degree from 1 to 12. Navy: training miss. Orange: test miss.",
       "Training miss only goes down: a more flexible model always fits the seen points better.",
       `Test miss goes down, then up: a U. Lowest at degree ${C.best_deg} (${C.test_err[C.best_deg - 1]}). Degrees 10 to 12 shoot off the top.`,
       "Say it twice: underfit on the left, just fit in the middle, overfit on the right. Lecture 32 explains the U."));
  assert(C.best_deg === C.test_err.indexOf(Math.min(...C.test_err)) + 1, "U-curve best degree");
  H.cards(S, "Underfit, just fit, overfit", [["Underfit", "Train bad, test bad."], ["Just fit", "Train good, test good."],
    ["Overfit", "Train great, test bad."]],
    nt("Underfitting (too simple): the model cannot even fit the training data.",
       "Just fit (a good fit): both scores are good and close to each other.",
       "Overfitting (memorising, not learning): the training score is excellent, the test score is much worse.",
       "Rule of thumb: compare the two scores. A big gap means overfitting."),
    "The same story on real patients.", { num: true, hot: 2 });
  H.picture(S, "1-5-depth-curve.png", `Training score climbs to 100%; test score stops near ${bestTe}% after depth ${L.best_depth}`,
    nt("Real data now: decision trees of depth 1 to 12 on the breast cancer patients, average of 10 random splits.",
       "Navy: training accuracy rises to 100%. The deep tree has memorised every training patient.",
       `Amber: test accuracy peaks near ${bestTe}% at depth ${L.best_depth}, then drifts down a little.`,
       "The shaded gap is memorising. Depth 1 is underfitting: both scores are lowest."));
  H.codeSlide(S, "Python: split, then train and test scores", N.L5.py,
    nt("Real output, captured by running this code.",
       "train_test_split with test_size=0.2 makes the 80/20 split; random_state=0 makes it repeatable.",
       "Depth 1: train 0.927, test 0.886: both low, underfitting. Depth None: train 1.0, test 0.939: perfect memory.",
       "Lesson: never report the training score as the model's quality."));
  H.picture(S, "1-5-learning-curve.png", `More training patients: test score rises from ${L.lc_te[0]}% to ${L.lc_te[L.lc_te.length - 1]}%; the gap shrinks`,
    nt("A learning curve: the same fully grown tree, trained on 20, 40, ... 455 patients.",
       "Training accuracy stays at 100%: a full tree always memorises its training data.",
       `Test accuracy rises from ${L.lc_te[0]}% to ${L.lc_te[L.lc_te.length - 1]}% as data grows. More data narrows the gap.`,
       "Lecture 45 uses learning curves to decide: more data, or a different model?"));
  H.picture(S, "1-5-dartboard.png", "Four dartboards: on target and steady, on target but scattered, steady but off target, off and scattered",
    nt("A picture, not data. The bull's-eye is the true answer. Each dart is one model trained on a different dataset.",
       `Bias (a steady aim error): the centre of the darts (×) sits off the bull's-eye. Third board: aim off ${L.dart_stats.hb_lv.aim}. Underfitting.`,
       `Variance (wobble between datasets): the darts scatter. Second board: spread ${L.dart_stats.lb_hv.spread}. Overfitting.`,
       `Just fit: aim off ${L.dart_stats.lb_lv.aim} and spread ${L.dart_stats.lb_lv.spread}, both small. Lecture 32 gives the formula and an animation.`));
  H.cards(S, "Bias and variance in plain words", [["High bias", "Too simple. Underfit."], ["High variance", "Too jumpy. Overfit."],
    ["Goal", "Balance the two."]],
    nt("High bias: the model is too simple to follow the pattern, like a straight line for a wave.",
       "High variance: the model changes a lot with small changes in the data, like the degree-12 curve.",
       "Making a model more flexible lowers bias but raises variance. We look for the balance.",
       "Formal name: the bias–variance trade-off."),
    "Try it yourself.", { num: true, hot: 2 });
  H.picture(S, "1-5-interactive.png",
    "Screenshot of the interactive: a degree slider, the fitted curve and the train and test error plot",
    nt("Open 1-5-overfit-underfit-interactive.html in any browser; it needs no internet.",
       "Drag the degree from 1 to 12. The curve, the train error and the test error change together.",
       `Ask students to find the degree with the lowest test error (degree ${C.test_err.indexOf(Math.min(...C.test_err)) + 1} on this sample).`,
       "Same 30 points and same numbers as the Python on the earlier slide."));
  H.picture(S, "1-5-split-seeds.png", `Same tree, 20 random splits: test score from ${L.split_min}% to ${L.split_max}%`,
    nt("Failure case for the method itself: one split can be lucky or unlucky.",
       `The same fully grown tree, 20 different random splits: test accuracy runs from ${L.split_min}% to ${L.split_max}%.`,
       `With only ${L.n_test} test patients, a few hard cases landing in the test set move the score a lot.`,
       "Fix: repeat the split and average. Lecture 43 does this properly: k-fold cross-validation."));
  H.cards(S, "Fixes for overfitting", [["More data", "The gap shrinks."], ["Simpler model", "Shallower tree, lower degree."],
    ["Average many splits", "Cross-validation, Lecture 43."]],
    nt("More data: the learning curve showed the gap shrink as patients were added.",
       "A simpler model: limit depth or degree. Lecture 14 prunes trees; Lecture 32 adds penalties.",
       "Average over many splits so one lucky split does not fool you.",
       "And always keep the test set locked until the end."),
    null, { num: true, hot: 0 });
  H.bridge(S, "Lecture 6: Hypothesis spaces", "Degree 12 overfit, degree 1 underfit. The choice of model family decides this. That family has a name.",
    nt("Today we saw that the model's flexibility decides over- or underfitting.",
       "Next time we name the set of models a learner can choose from: the hypothesis space.",
       "We also count how many rules fit the data: the version space.",
       "Homework: play with the interactive and write the best degree and its test error."));
  H.threeThings(S, [["Test on unseen data", "Lock the test set away."], ["Under, just, over", "Test miss is a U."],
    ["One split can mislead", `${L.split_min}% to ${L.split_max}%.`]],
    nt("1: the training score can lie; only the test score estimates real use.",
       `2: underfit: both scores bad. Overfit: training great, test much worse. The test miss makes a U (best degree ${C.best_deg}).`,
       `3: one split is noisy (${L.split_min}% to ${L.split_max}% here); average many splits.`,
       "Ask: a model scores 100% train, 70% test. What is wrong, and one fix?"));
  Q(S, 1, "Train accuracy 100%, test accuracy 70%. The model is…", ["underfitting", "overfitting", "a good fit", "untrained"], 1,
    nt("Answer: B. A big gap between a perfect training score and a weak test score is overfitting.",
       "A: underfitting means both scores are low.",
       "C: a good fit has both scores high and close.",
       "D: an untrained model could not score 100% on training data."));
  Q(S, 2, `${L.n} patients, test_size = 0.2. The test set has…`, [`${L.n_test} patients`, `${L.n_train} patients`, "20 patients", `${L.n} patients`], 0,
    nt(`Answer: A. 20% of ${L.n} is about ${f1(L.n * 0.2)}, rounded up to ${L.n_test}.`,
       `B: ${L.n_train} is the training set.`,
       "C confuses 20% with 20 patients.",
       "D: testing on all patients would include training data."));
  Q(S, 3, "To make one lucky split less likely to fool you, you should…", ["test on training data", "use the deepest tree", "drop the test set", "average over many splits"], 3,
    nt("Answer: D. Averaging over many splits (cross-validation) smooths out lucky or unlucky splits.",
       "A: testing on training data rewards memorising.",
       "B: a deeper tree overfits more.",
       "C: without a test set we cannot measure generalisation at all."));
  H.readMore(S, [["Géron", BOOKS.geron + ", Ch. 1 and 4"], ["ESL", BOOKS.esl + ", Ch. 7"],
    ["Murphy", BOOKS.murphy + ", Ch. 1.4"]], `${DATA.cancer}. The sine curve with noise and the dartboard are teaching examples.`,
    nt("Géron Chapter 1 explains testing and validation; Chapter 4 draws learning curves.",
       "ESL Chapter 7 is the deep treatment of model assessment (harder).",
       "Murphy section 1.4 covers overfitting and model selection briefly.",
       "Data: breast cancer from scikit-learn; the curve and dartboard are made for teaching."));
});

// ======================================================================= Lecture 6
decks[6] = () => H.build("lecture-06-hypothesis-spaces", "Lecture 6: Hypothesis spaces", () => {
  const L = N.L6, C = N.curve, S = "Lecture 6";
  const bestDeg = C.test_err.indexOf(Math.min(...C.test_err)) + 1;
  H.titleSlide(S, "Hypothesis spaces: the menu of models", 6,
    nt("Lecture 6 of Unit 1. Topic: hypothesis spaces, version space, model complexity.",
       "These words explain Lecture 5's overfitting and underfitting.",
       "Example: Lecture 5's curve with 15 points, and a small umbrella example.",
       "Short and logical today; very little code."));
  H.hook(S, "At the canteen you order only from the menu", "Menu", "you choose, but only from this list",
    [["egg roll"], ["chowmein"], ["veg thali"]],
    "A learner also picks its model only from a fixed menu.",
    nt("At the college canteen you cannot order pizza if pizza is not on the menu.",
       "You choose, but only from the list the canteen offers.",
       "A learning method is the same: it can only return a model from its own list.",
       "That list has a name: the hypothesis space."));
  H.trans(S, "From Lecture 5: why did degree 12 overfit?", "Last time (Lecture 5)",
    "Degree 1 underfit; degree 12 overfit.", "Today (Lecture 6)", "The menu of models decides this.",
    nt(`Last time: degree 1 missed the wave (test ${f2(C.test_err[0])}), degree 12 chased the noise (test ${f2(C.test_err[11])}).`,
       "The data was the same. Only the family of curves changed.",
       "Today we name that family: the hypothesis space. A bigger space can fit more, including noise.",
       "We also count how many rules agree with our data: the version space."),
    "Why name it?");
  H.cards(S, "Why talk about the menu", [["It sets the limits", "No pizza, no pizza."], ["Size matters", "Too big: memorise."]],
    nt("If the true pattern is not on the menu, no amount of data finds it (the CO2 line in Lecture 3).",
       "If the menu is huge, many models fit the training data, including silly ones: overfitting.",
       "Choosing a learning method is really choosing a menu.",
       "Lectures 30 and 31 measure menu size formally (PAC learning, VC dimension)."),
    "The definition.", { hot: 0 });
  H.definition(S, "Definition: hypothesis space",
    "Hypothesis space H: every model a learner may pick.",
    "Input", "15 points; H = all straight lines", "pick best h", "Output", `one line, train miss ${f2(C.train_err[0])}`,
    nt("H (capital h) = the hypothesis space, the full menu. h (small h) = one hypothesis, one model on the menu.",
       "Input: Lecture 5's 15 training points, and H = all straight lines y = a + b·x.",
       `Learning picks the h in H with the fewest misses: here a line with average training miss ${f2(C.train_err[0])}.`,
       "Change H to cubic curves and the same data gives a different h."));
  H.outcomes(S, ["Describe a hypothesis space", "Lines vs polynomials; its size."], ["Find a version space", "Rules that fit every example."], "1.7", "CO1");
  mapSlide(S, 5, nt("Lecture 6 of eight.", "Lecture 5 measured overfitting; today we explain it with the menu idea.",
    "Lecture 7: which item on the menu a learner prefers (inductive bias).", "Lecture 8: everything in scikit-learn."), "Two menus, side by side.");
  H.picture(S, "1-6-many-lines.png", "A hypothesis space is a menu: every straight line, or every cubic curve, is one choice",
    nt("Left: H1, all straight lines. Grey lines are a few members of the menu. Red is the one learning picks.",
       "Right: H3, all cubic curves y = a + b·x + c·x² + d·x³. More shapes on the menu.",
       "The cubic menu contains every straight line too (set c = d = 0). Bigger menus include smaller ones.",
       "Learning = search the menu for the h with the fewest training misses."));
  H.table(S, "Bigger menu, more knobs", [["Menu (degree)", "Knobs (numbers to learn)", "Train miss", "Test miss"],
    ...[1, 3, 9, 12].map((d) => [`degree ${d}`, String(L.knobs[String(d)]), f2(C.train_err[d - 1]), f2(C.test_err[d - 1])])],
    nt("A knob is one number the learner sets, a parameter. Degree d has d + 1 knobs.",
       `Degree 1 has ${L.knobs["1"]} knobs (a, b). Degree 12 has ${L.knobs["12"]} knobs for only 15 training points.`,
       "More knobs: training miss always goes down. Test miss goes down, then shoots up.",
       "Formal name: model complexity, roughly the size of the hypothesis space."),
    "All twelve degrees on one plot:", { rowH: 0.55 });
  H.picture(S, "1-6-degree-errors.png", `Bigger menu: training error keeps falling; test error is lowest at degree ${bestDeg}, then blows up`,
    nt("x axis: polynomial degree 1 to 12, each a bigger menu. y axis: average miss, on a log scale (each step is ×10).",
       "Navy, training error: falls almost every time we enlarge the menu.",
       `Amber, test error: lowest at degree ${bestDeg} (${f2(C.test_err[bestDeg - 1])}), and above ${f1(C.test_err[9])} from degree 10.`,
       "The best menu is not the biggest one. It is the one with the lowest test error."));
  H.cards(S, "A tiny world: the umbrella rule", [["Inputs", "Cloudy? Monsoon month?"], ["Output", "Umbrella: yes or no."],
    ["Days seen", "3 of the 4 cases."]],
    nt("An example small enough to count by hand. Two yes/no inputs: is it cloudy? is it a monsoon month?",
       "Output: take an umbrella, yes or no. So there are only 2 × 2 = 4 possible days.",
       "We have seen 3 days: cloudy and monsoon → yes; neither → no; cloudy only → yes.",
       "The unseen case is 'monsoon month, not cloudy'. What should the rule say?"),
    "Count the rules by hand.", { num: true, hot: 2 });
  H.mathRows(S, "Worked example: count the rules", [
    ["kinds of day", "2 × 2 = 4"],
    ["all rules", "each day yes or no: 2⁴ = 16"],
    ["days seen", "3 answers fixed by data"],
    ["rules left", "2¹ = 2  (the unseen day: yes or no)", 20, true]],
    nt(`A rule gives an answer for each of the 4 kinds of day. Each answer is yes or no, so 2 × 2 × 2 × 2 = ${L.rules.length} rules. That is H.`,
       "The 3 days we saw fix 3 of the 4 answers. Only the unseen day is free.",
       `So ${L.ok.length} rules fit all the data. These ${L.ok.length} form the version space (all rules consistent with the data).`,
       "The data cannot choose between them. Something else must: Lecture 7."),
    "See all sixteen.");
  assert(L.rules.length === 16 && L.ok.length === 2, "umbrella counts");
  H.picture(S, "1-6-version-space.png", "16 possible umbrella rules; only 2 agree with all 3 days we saw",
    nt("Each card is one rule: four answers, for neither / monsoon only / cloudy only / cloudy and monsoon.",
       "A red word means the rule disagrees with a day we saw. One red word removes the rule.",
       "Only rules 4 and 8 survive (navy cards). They differ only on 'monsoon, not cloudy'.",
       "Formal name: version space, the part of H consistent with all training examples (Mitchell, Ch. 2)."));
  H.codeSlide(S, "Python: list the rules and keep those that fit", N.L6.py,
    nt("Real output, captured by running this code.",
       "itertools.product([0, 1], repeat=4) lists all 16 rules: one answer for each of the 4 kinds of day.",
       "The filter keeps a rule only if it matches all 3 seen days.",
       "Two rules are printed: they agree everywhere except day (0, 1)."));
  H.picture(S, "1-6-xor.png", "No straight line splits these 4 points: the version space is empty",
    nt("Failure case: the right answer is not on the menu.",
       "Four points: 'yes' when exactly one input is 1 (this pattern is called XOR).",
       "Every straight line leaves a yes and a no on the same side. So no line fits all four.",
       "With H = straight lines the version space is empty. Fix: a bigger H (a curve, a tree, or a neural network, Lecture 35)."));
  H.cards(S, "Choosing the size of H", [["Too small", "Truth not on menu. Underfit."], ["Too big", "Many fits. Overfit."],
    ["Right size", "Check on test data."]],
    nt("Too small: like a straight line for a wave or for XOR. Nothing fits well.",
       "Too big: like degree 12 for 15 points. Many models fit, and the learner may pick a silly one.",
       "The right size is found by testing, not by training error.",
       "Lectures 30 and 31 give theory for how much data a menu of a given size needs."),
    null, { num: true, hot: 1 });
  H.bridge(S, "Lecture 7: Inductive bias", "Two umbrella rules fit the data equally. Which one should a learner prefer, and why?",
    nt("The version space had two rules. The data could not choose.",
       "Every learner has a built-in preference that breaks such ties: its inductive bias.",
       "Next time we compare three learners: KNN, a decision tree and a linear model.",
       "Homework: with inputs 'exam tomorrow?' and 'holiday?', count all rules (16) and those fitting two days you choose."));
  H.threeThings(S, [["H is the menu", "Learning picks h from H."], ["Version space", "Rules that fit every example."],
    ["Size matters", "Too small or too big fails."]],
    nt("1: the hypothesis space H is every model the learner may return; learning picks one h.",
       `2: the version space is the part of H that fits all training data: 16 rules, ${L.ok.length} left.`,
       "3: too small an H underfits (XOR); too big an H overfits (degree 12).",
       "Ask: is a decision tree's menu bigger or smaller than straight lines?"));
  Q(S, 1, "Two yes/no inputs, one yes/no output. How many rules are in H?", ["4", "8", "16", "2"], 2,
    nt("Answer: C. 4 kinds of day, each with a yes or no answer: 2⁴ = 16 rules.",
       "A: 4 is the number of kinds of day, not rules.",
       "B: 8 would be 2³, for three kinds of day.",
       "D: 2 is the version space after seeing 3 days."));
  Q(S, 2, "The version space is…", ["the test set", "all models of every shape", "the best degree", "rules in H that fit all training data"], 3,
    nt("Answer: D. The version space is the part of H consistent with every training example.",
       "A: the test set is data, not a set of rules.",
       "B: that would be a hypothesis space with no limit.",
       "C: the best degree is chosen on test error; it is one setting, not a set of rules."));
  Q(S, 3, "No straight line fits the XOR points. The best reading is…", ["the true rule is not in H", "we need more points", "the points are wrong", "lines always overfit"], 0,
    nt("Answer: A. With H = straight lines, the XOR rule is not on the menu, so the version space is empty.",
       "B: more points of the same pattern cannot make a line fit.",
       "C: the points are correct by definition of XOR.",
       "D: a line here underfits; it is too simple, not too flexible."));
  H.readMore(S, [["Mitchell", BOOKS.mitchell + ", Ch. 2"], ["Bishop", BOOKS.bishop + ", Ch. 1.1"],
    ["Chopra", BOOKS.chopra + ", Ch. 2"]], "Teaching examples only: the sine curve with noise, the umbrella rules and the XOR points are made for this class.",
    nt("Mitchell Chapter 2 is the classic source for hypothesis spaces and version spaces.",
       "Bishop section 1.1 fits polynomials of growing degree to a noisy sine curve, like today.",
       "Chopra Chapter 2 is the course text for this part.",
       "No real dataset today: all examples are small teaching examples."));
});

// ======================================================================= Lecture 7
decks[7] = () => H.build("lecture-07-inductive-bias", "Lecture 7: Inductive bias", () => {
  const L = N.L7, S = "Lecture 7";
  const nr = L.near;
  H.titleSlide(S, "Inductive bias: every learner's built-in guess", 7,
    nt("Lecture 7 of Unit 1. Topic: inductive bias of KNN, decision trees and linear models.",
       "Each learner assumes something about the world. That assumption decides its answers on new data.",
       "Real data: iris sepal measurements. Two small generated examples.",
       "KNN, trees and linear models each get full lectures in Unit 2; today only their habits."));
  H.hook(S, "A new student sits with the cricket fans", "Cricket?", "a guess from the neighbours, not proof",
    [["near means alike"], ["an assumption", "hot"]],
    "We guess from who sits nearby. A learner's built-in guess is its inductive bias.",
    nt("A new student joins the class and sits with the group that talks cricket all day.",
       "Without asking, most of us guess: this student likes cricket too.",
       "That guess uses an assumption: people who sit together are alike. It can be wrong.",
       "Every learner makes such an assumption. Today we name it."));
  H.trans(S, "From Lecture 6: two rules fit, so who chooses?", "Last time (Lecture 6)",
    "Two umbrella rules fit all three days.", "Today (Lecture 7)", "A built-in preference picks one.",
    nt(`Last time 16 rules shrank to ${N.L6.ok.length}. The data could not choose between them.`,
       "Yet a learner must give one answer for the unseen day.",
       "What it prefers, beyond the data, is its inductive bias (its built-in assumption).",
       "Without some bias, a learner could never answer anything it has not seen."),
    "Why this matters.");
  H.cards(S, "Why inductive bias matters", [["No bias, no learning", "Unseen cases stay open."], ["Bias decides answers", "Same data, different guesses."]],
    nt("Without an assumption, the unseen umbrella day is a coin toss. Learning needs some bias.",
       "Different learners carry different biases, so they answer new cases differently.",
       "A good bias matches the real world. A wrong bias fails however much data we add.",
       "Choosing a learner is choosing a bias."),
    "The definition.", { hot: 0 });
  H.definition(S, "Definition: inductive bias",
    "Inductive bias: what a learner assumes to answer unseen examples.",
    "Input", `new flower: sepal ${f1(L.q[0])} × ${L.q[1]} cm`, "3 learners", "Output", `KNN: ${L.knn_says}; others: ${L.tree_says}`,
    nt(`One input: a new flower with sepal length ${f1(L.q[0])} cm and sepal width ${L.q[1]} cm.`,
       "Three learners trained on the same iris data: KNN, a decision tree, a linear model.",
       `Output: KNN says ${L.knn_says}; the tree says ${L.tree_says}; the linear model says ${L.lin_says}.`,
       "Same data, different answers. The difference is each learner's bias."));
  H.outcomes(S, ["Name each learner's bias", "KNN, tree, linear model."], ["Predict where it fails", "Ring, diagonal, staircase."], "1.8", "CO1");
  mapSlide(S, 6, nt("Lecture 7 of eight.", "Lecture 6: the menu. Today: each learner's taste in the menu.",
    "KNN returns in Lectures 15 and 16, trees in 13 and 14, linear models in 9 to 12.", "Lecture 8: run them in scikit-learn."), "Three learners, one dataset.");
  H.picture(S, "1-7-three-learners.png", "Same 105 flowers, three learners, three different borders",
    nt("Same 105 training flowers (sepal length and width), three learners. Colour shows each learner's answer everywhere.",
       `KNN with k = 5: wiggly borders that follow local dots. Test accuracy ${L.acc.knn}%.`,
       `Tree, depth 3: only horizontal and vertical cuts, a box shape. Test accuracy ${L.acc.tree}%.`,
       `Linear model: straight borders only. Test accuracy ${L.acc.linear}%. Sepal size alone overlaps, so all three struggle.`));
  H.cards(S, "Three learners, three assumptions", [["KNN", "Near means alike."], ["Decision tree", "Cut one feature at a time."],
    ["Linear model", "Classes split by a line."]],
    nt("KNN (k nearest neighbours): a new point takes the majority answer of its k closest training points.",
       "Decision tree: asks yes/no questions, each on one feature: 'sepal length > 6.1?'. Borders are axis-aligned (parallel to the axes).",
       "Linear model: assumes a straight line (or flat plane) separates the classes.",
       "Next: one KNN answer worked by hand."),
    "KNN by hand.", { num: true, hot: 0 });
  H.table(S, "Worked example: the 5 nearest flowers", [["Rank", "Sepal length", "Sepal width", "Distance", "Kind"],
    ...nr.map((r, i) => [String(i + 1), f1(r[0]), f1(r[1]), f2(r[2]), r[3]])],
    nt(`New flower: (${f1(L.q[0])}, ${L.q[1]}). These are its 5 nearest flowers among all 150.`,
       `Rank 1: d = √((5.9 − 5.9)² + (3.0 − 2.95)²) = √0.0025 = 0.05. Rank 5: √(0.1² + 0.15²) = ${f2(nr[4][2])}.`,
       `Votes: virginica ${L.vote[2]}, versicolor ${L.vote[1]}. KNN answers ${L.knn_says}.`,
       "Note ranks 1 and 2: two flowers with the same size but different kinds. Real data overlaps."),
    `Vote: virginica ${L.vote[2]}, versicolor ${L.vote[1]}  →  ${L.knn_says}.`, { rowH: 0.48 });
  assert(L.vote[2] === 3 && L.vote[1] === 2, "KNN vote");
  H.mathRows(S, "Worked example: one distance by hand", [
    ["new flower", `(${f1(L.q[0])}, ${L.q[1]})`],
    ["neighbour 3", `(${f1(nr[2][0])}, ${f1(nr[2][1])})`],
    ["differences", `${f1(nr[2][0])} − ${f1(L.q[0])} = 0.1,   ${f1(nr[2][1])} − ${L.q[1]} = 0.05`],
    ["distance", `√(0.1² + 0.05²) = √0.0125 = ${f2(nr[2][2])}`, 20, true]],
    nt("This is Euclidean distance (straight-line distance): square the differences, add, take the square root.",
       `0.1² = 0.01, 0.05² = 0.0025, total 0.0125, square root ${f2(nr[2][2])}.`,
       "KNN computes this for every training flower, sorts, and keeps the k smallest.",
       "Lecture 15 adds other distance measures and how to choose k."),
    "Now the tree's habit.");
  H.picture(S, "1-7-staircase.png", "A tree draws a diagonal border as a staircase",
    nt("An example: the class is 'y above x', so the true border is the red diagonal line. 200 training points.",
       `A depth-2 tree can only cut parallel to the axes: a rough staircase, ${L.stair["2"]}% on test.`,
       `Depth 6 makes a finer staircase, ${L.stair["6"]}%. The linear model matches the diagonal at once, ${L.stair_lin}%.`,
       "The tree's bias (one feature per question) fits boxes well and diagonals badly."));
  H.picture(S, "1-7-circles.png", `A straight-line learner cannot draw a ring: ${L.circ_lin}% vs KNN's ${L.circ_knn}%`,
    nt("Failure case: points inside a ring belong to one class, outside to the other (300 generated points).",
       `The linear model's bias says 'a line splits the classes'. No line can draw a ring: ${L.circ_lin}% on test, worse than tossing a coin.`,
       `KNN's bias, 'near means alike', suits a ring: ${L.circ_knn}% on test.`,
       "A wrong bias fails even with plenty of data."));
  H.codeSlide(S, "Python: three learners on the same flowers", N.L7.py,
    nt("Real output, captured by running this code.",
       "X[:, :2] keeps only sepal length and width, so the three learners face overlapping data.",
       "The same split and the same data go to all three; only the learner changes.",
       `KNN ${L.acc.knn}%, tree ${L.acc.tree}%, linear ${L.acc.linear}%: their biases give different results.`));
  H.table(S, "Which bias suits which data?", [["Learner", "Assumes", "Good for", "Bad for"],
    ["KNN", "near means alike", "curved, local shapes", "many features (Lecture 16)"],
    ["Decision tree", "one feature per cut", "box-shaped areas", "diagonal borders"],
    ["Linear model", "a straight border", "line-like splits", "rings, XOR"]],
    nt("Read across each row: assumption, where it shines, where it fails.",
       "KNN fails with many features because 'near' loses meaning there (curse of dimensionality, Lecture 16).",
       "Trees need many cuts for a diagonal; linear models cannot bend at all.",
       "In practice we try a few learners and compare their test scores."),
    "No learner wins everywhere.", { rowH: 0.55, colW: [1.8, 2.3, 2.4, 2.5] });
  H.cards(S, "No single best learner", [["Every learner has a bias", "Some assumption is needed."], ["Match bias to data", "Look first, then choose."],
    ["Test decides", "Compare on unseen data."]],
    nt("Every learner must assume something; otherwise it cannot answer new cases.",
       "A bias that matches the data's shape wins; the same bias loses on another shape.",
       "So we look at the data first, try several learners and let the test score decide.",
       "Formal name: the no free lunch idea (no learner is best on every problem)."),
    null, { num: true, hot: 0 });
  H.bridge(S, "Lecture 8: Your first model in scikit-learn", "We have the ideas. Next: load, split, train, predict and score in a few lines of Python.",
    nt("Next lecture is hands-on: scikit-learn, the library used for most of this course.",
       "We put the whole unit together: data, split, a learner, its test score.",
       "Bring a laptop if you can; the code runs in a few seconds on any computer.",
       "Homework: think of data shaped like a ring. Which learner would you pick?"));
  H.threeThings(S, [["Bias = assumption", "Needed to answer new cases."], ["Three habits", "Near, axis cuts, a line."],
    ["Wrong bias fails", `Line on a ring: ${L.circ_lin}%.`]],
    nt("1: inductive bias is what a learner assumes beyond the data; without it there is no learning.",
       "2: KNN: near means alike. Tree: one feature per cut. Linear: a straight border.",
       `3: the linear model scored ${L.circ_lin}% on the ring while KNN scored ${L.circ_knn}%.`,
       "Ask: which learner's bias would you choose for a diagonal border?"));
  Q(S, 1, "KNN's inductive bias is…", ["near points have the same class", "a straight line splits classes", "one feature per question", "all rules are equally likely"], 0,
    nt("Answer: A. KNN assumes points that are close together share a class.",
       "B is the linear model's bias.",
       "C is the decision tree's bias.",
       "D is no bias at all; such a learner could not answer new cases."));
  Q(S, 2, `5 neighbours: 3 virginica, 2 versicolor. KNN with k = 5 says…`, ["versicolor", "virginica", "setosa", "no answer"], 1,
    nt("Answer: B. The majority of the 5 votes (3 of 5) is virginica.",
       "A: versicolor has only 2 votes.",
       "C: no neighbour was setosa.",
       "D: with an odd k and two classes, there is always a majority."));
  Q(S, 3, "A decision tree draws a diagonal border as a staircase because…", ["it has too little data", "it uses distances", "it draws straight lines", "each cut uses one feature"], 3,
    nt("Answer: D. Each question tests one feature, so every border piece is parallel to an axis.",
       "A: more data gives a finer staircase, still a staircase.",
       "B: KNN uses distances; trees do not.",
       "C: the linear model draws one tilted straight line; trees cannot tilt."));
  H.readMore(S, [["Mitchell", BOOKS.mitchell + ", Ch. 2.7 and 3.6"], ["Géron", BOOKS.geron + ", Ch. 1"],
    ["Chopra", BOOKS.chopra + ", Ch. 2"]], `${DATA.iris}. The ring and diagonal points are generated with scikit-learn and numpy for teaching.`,
    nt("Mitchell section 2.7 explains why a learner without bias cannot generalise; 3.6 gives the tree's bias.",
       "Géron Chapter 1 compares model-based and instance-based learning (KNN).",
       "Chopra Chapter 2 is the course text for this part.",
       "Data: iris from scikit-learn; ring and diagonal are generated examples."));
});

// ======================================================================= Lecture 8
decks[8] = () => H.build("lecture-08-first-model-sklearn", "Lecture 8: First model in scikit-learn", () => {
  const L = N.L8, S = "Lecture 8";
  const cm = L.cm;
  H.titleSlide(S, "Your first model in scikit-learn, and Unit 1 wrap-up", 8,
    nt("Lecture 8, the last of Unit 1. Topic: Python and scikit-learn orientation, then a wrap-up.",
       "We run the full chain from Lecture 1: data, split, learn, predict, check.",
       "Real data: iris, all 150 flowers and all 4 measurements.",
       "The session plan names Boston housing here; it was removed from scikit-learn, so we use iris."));
  H.hook(S, "Six steps, one working flower classifier", "6 steps", "load, split, choose, fit, predict, score",
    [["load, split"], ["fit"], ["score", "hot"]],
    `Thirteen lines of Python. Test accuracy: ${L.knn_acc}% on flowers it never saw.`,
    nt("A promise for today: in thirteen lines of code, a model that names iris flowers it has never seen.",
       `It will be right on ${L.right} of ${L.n_test} test flowers.`,
       "Every model in this course, from trees to neural networks, follows the same six steps.",
       "Learn the steps once; reuse them for 38 more lectures."));
  H.trans(S, "From Lectures 1–7: ideas to code", "Lectures 1–7",
    "Classify, split, overfit, bias: all on paper.", "Today (Lecture 8)", "All of it in scikit-learn.",
    nt("Seven lectures of ideas: what ML is, three problem types, train vs test, hypothesis spaces, bias.",
       "Today we turn them into working code with one library.",
       "Each idea has a line: train_test_split is Lecture 5; KNN's bias is Lecture 7; score is accuracy from Lecture 2.",
       "Then we wrap up the unit on one picture."),
    "Why scikit-learn?");
  H.cards(S, "Why scikit-learn", [["Same three calls", "fit, predict, score."], ["Free and open", "Runs on any laptop."],
    ["Data included", "Iris, digits, more."]],
    nt("Every scikit-learn model has the same methods: fit (learn), predict (answer), score (check).",
       "So swapping KNN for a tree is a one-line change.",
       "It is free, open source, and runs on any laptop without a GPU.",
       "Real datasets (iris, digits, wine, diabetes, breast cancer) come built in."),
    "The definition.", { num: true, hot: 0 });
  H.definition(S, "Definition: a model in scikit-learn",
    "A scikit-learn model learns with fit() and answers with predict().",
    "Input", "150 flowers × 4 numbers", "KNN, k = 5", "Output", `test accuracy ${L.knn_acc}%`,
    nt(`One input: all ${L.shape[0]} iris flowers, ${L.shape[1]} measurements each, with their kinds.`,
       `Method: KNeighborsClassifier with k = 5, trained on ${L.n_train} flowers.`,
       `Output: ${L.right} of ${L.n_test} test flowers named right, accuracy ${L.knn_acc}%.`,
       "Formal name: an estimator, scikit-learn's word for any object with fit()."));
  H.outcomes(S, ["Run the six steps", "Load, split, choose, fit, predict, score."], ["Summarise Unit 1", "One picture, eight ideas."], "1.9", "CO1");
  mapSlide(S, 7, nt("Lecture 8 of eight: the last of Unit 1.", "All earlier lectures are grey: done.",
    "After today, Unit 2 opens each learner in depth.", "Lecture 46 ends the course with a full pipeline, using today's same six steps."), "Step 0: look at the data.");
  H.picture(S, "1-8-iris-look.png", "Look first: petals separate the 3 kinds better than sepals",
    nt("Before any model, draw the data. Left: sepal length vs width. The kinds mix.",
       "Right: petal length vs width. The kinds sit apart; setosa is far away.",
       "Looking first tells us the problem is easy with petals and harder with sepals (Lecture 7's result).",
       "Formal name: exploratory data analysis."));
  H.table(S, "The six steps and their code", [["Step", "Code", "Lecture"],
    ["1. load", "load_iris(return_X_y=True)", "1, 2"], ["2. split", "train_test_split(..., test_size=0.2)", "5"],
    ["3. choose", "KNeighborsClassifier(n_neighbors=5)", "7"], ["4. fit", "model.fit(X_tr, y_tr)", "1"],
    ["5. predict", "model.predict(X_te)", "2"], ["6. score", "model.score(X_te, y_te)", "2, 5"]],
    nt("Every step links back to a lecture: the right column says which.",
       "X is the feature table (150 × 4); y is the label list (0 = setosa, 1 = versicolor, 2 = virginica).",
       "fit learns only from the training part; predict and score use the test part.",
       "This table is your recipe for every supervised problem."),
    null, { rowH: 0.5, colW: [1.6, 5.6, 1.8] });
  H.codeSlide(S, "Python: the whole chain on iris", N.L8.py,
    nt("Real output, captured by running this code.",
       `X.shape is (${L.shape.join(", ")}): 150 flowers, 4 numbers. The split gives ${L.n_train} train and ${L.n_test} test, ${L.test_counts[0]} of each kind.`,
       "The first five guesses match the first five answers: 2, 0, 1, 0, 0.",
       `Test accuracy ${(L.knn_acc / 100).toFixed(3)}: ${L.right} of ${L.n_test}.`));
  H.table(S, "Five test flowers: guess vs answer", [["Sepal L", "Sepal W", "Petal L", "Petal W", "Real kind", "Model says"],
    ...L.first5.map((r) => [f1(r[0]), f1(r[1]), f1(r[2]), f1(r[3]), r[4], r[5]])],
    nt("The first five test flowers, with real measurements in cm.",
       "The model names all five right. Setosa, with its tiny petals, is the easiest.",
       "Ask: which row would a single petal-length cut at 2.45 cm call setosa? (Rows 2, 4, 5.)",
       "Next: the one flower it got wrong."),
    null, { rowH: 0.5 });
  H.picture(S, "1-8-confusion.png", `${L.right} of ${L.n_test} test flowers named right; one virginica called versicolor`,
    nt("A confusion table: rows are the real kind, columns are the model's guess.",
       `The diagonal (navy) counts right answers: ${cm[0][0]} + ${cm[1][1]} + ${cm[2][2]} = ${L.right}.`,
       `The one red cell: a virginica (petal ${f1(L.miss[0][2])} × ${f1(L.miss[0][3])} cm) called versicolor, where the two kinds overlap.`,
       "Lecture 42 builds precision and recall from this table."));
  H.mathRows(S, "Worked example: accuracy from the table", [
    ["diagonal", `${cm[0][0]} + ${cm[1][1]} + ${cm[2][2]} = ${L.right}`],
    ["all test", `${L.test_counts.join(" + ")} = ${L.n_test}`],
    ["accuracy", `${L.right} ÷ ${L.n_test} = ${(L.right / L.n_test).toFixed(3)}`, 20, true]],
    nt("Accuracy = right ÷ total, from Lecture 2. The diagonal of the confusion table holds the right answers.",
       `${L.right} ÷ ${L.n_test} = ${(L.right / L.n_test).toFixed(3)}, matching scikit-learn's score().`,
       "Students check: if two flowers were wrong, accuracy would be 28 ÷ 30 = 0.933.",
       "One test flower is worth 3.3 percentage points here: the test set is small."),
    "Is 96.7% the true quality? Try other splits.");
  assert(L.right === cm[0][0] + cm[1][1] + cm[2][2], "confusion diagonal");
  H.table(S, "Failure: five splits, five different scores", [["random_state", "0", "1", "2", "3", "4"],
    ["test accuracy (%)", ...L.seed_range.map(f1)]],
    nt("Failure case from Lecture 5, now on iris: same model, same data, five different random splits.",
       `Scores run from ${f1(Math.min(...L.seed_range))}% to ${f1(Math.max(...L.seed_range))}%. Each flower is ${f1(100 / L.n_test)} points.`,
       `Also: a 1-nearest-neighbour model scores ${L.one_train}% on training data but ${L.one_test}% on test. Training score flatters.`,
       "Report the test score, and better, an average over many splits (Lecture 43)."),
    `A 1-NN model: ${L.one_train}% on training data, ${L.one_test}% on test.`, { rowH: 0.7, colW: [2.5, 1.3, 1.3, 1.3, 1.3, 1.3], fs: 18 });
  H.cards(S, "Where this is used today", [["scikit-learn", "Pedregosa et al., JMLR, 2011."], ["Same API everywhere", "fit, predict, score."]],
    nt("scikit-learn was described in the paper 'Scikit-learn: Machine Learning in Python', Pedregosa et al., Journal of Machine Learning Research, 2011.",
       "It is open source and widely used in teaching, research and industry for classic ML.",
       "Its fit / predict / score pattern was copied by many later libraries.",
       "In this course every Unit 2, 3 and 5 lecture uses it."),
    "Now, the whole unit on one picture.", { hot: 0 });
  H.picture(S, "1-8-unit-chain.png", "Unit 1 in one line: from 'what is ML' to your first model",
    nt("Unit 1 wrap-up. Walk the line left to right; ask a student to give one sentence per bubble.",
       "1 rules from data; 2 classify; 3 regress; 4 no labels: group, shrink, how common.",
       "5 test on unseen data; 6 the menu H and the version space; 7 each learner's bias; 8 the six steps.",
       "Unit 2 opens the learner box, starting with linear regression."));
  H.bridge(S, "Lecture 9 (Unit 2): Linear regression", "Lecture 3 used a ready-made line. Next: how the best line is found, and how we measure its error.",
    nt("Unit 2, supervised learning, starts next lecture.",
       "Lecture 9: linear regression, its hypothesis and its error measure (mean squared error).",
       "We return to the diabetes patients from Lecture 3 and find a and b ourselves.",
       "Homework: run today's code with n_neighbors = 1, 5 and 15; write the three test accuracies."));
  H.threeThings(S, [["Six steps", "Load, split, choose, fit, predict, score."], ["Confusion table", "Diagonal = right answers."],
    ["Splits vary", "Average, do not trust one."]],
    nt("1: every scikit-learn model follows load, split, choose, fit, predict, score.",
       `2: the confusion table shows which kinds get mixed; its diagonal gives accuracy (${L.right} ÷ ${L.n_test}).`,
       `3: one split gave ${L.knn_acc}%, but five splits ranged ${f1(Math.min(...L.seed_range))}% to ${f1(Math.max(...L.seed_range))}%.`,
       "Ask: which step must never see the test set? (fit, and every choice before it.)"));
  Q(S, 1, "In scikit-learn, which call learns from the training data?", ["model.predict(X_te)", "model.score(X_te, y_te)", "load_iris()", "model.fit(X_tr, y_tr)"], 3,
    nt("Answer: D. fit() learns the model from training features and labels.",
       "A: predict() gives answers for new data; it learns nothing.",
       "B: score() checks accuracy on test data.",
       "C: load_iris() only loads the data."));
  Q(S, 2, "A confusion table has 29 on the diagonal, 30 in total. Accuracy is…", ["0.29", "1.000", "0.967", "0.033"], 2,
    nt("Answer: C. 29 ÷ 30 = 0.967.",
       "A divides by 100 instead of 30.",
       "B would need all 30 right.",
       "D is the error rate, 1 ÷ 30."));
  Q(S, 3, "A 1-NN model scores 100% on training data. This shows…", ["it is the best model", "it memorised the training set", "the test set is wrong", "k must be 0"], 1,
    nt("Answer: B. 1-NN finds each training flower itself as its nearest neighbour, so training accuracy is always 100%.",
       `A: its test accuracy (${L.one_test}%) is what matters.`,
       "C: the test set is fine; training scores flatter.",
       "D: k = 0 neighbours makes no sense; KNN needs at least one."));
  H.readMore(S, [["Géron", BOOKS.geron + ", Ch. 2 and 3"], ["Murphy", BOOKS.murphy + ", Ch. 1"],
    ["Chopra", BOOKS.chopra + ", Ch. 1–2"]], `${DATA.iris}. scikit-learn: Pedregosa et al., JMLR 12 (2011).`,
    nt("Géron Chapter 2 is a full end-to-end project; Chapter 3 is classification in scikit-learn.",
       "Murphy Chapter 1 revises every idea of Unit 1.",
       "Chopra Chapters 1 and 2 are the course text for Unit 1.",
       "Also read scikit-learn's own 'Getting started' page, offline copy in the lab."));
});

module.exports = { decks };
if (require.main === module) {
  (async () => {
    const want = process.argv.slice(2).map(Number);
    const all = Object.keys(decks).map(Number);
    const ans = {};
    for (const k of (want.length ? want : all)) ans[k] = await decks[k]();
    console.log(JSON.stringify(ans));
  })().catch((e) => { console.error(e); process.exit(1); });
}
