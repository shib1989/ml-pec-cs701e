// make_slides.js — Machine Learning (PEC-CS701E) Unit 5 "Scalable ML and evaluation", Lectures 40-46.
// Uses the shared helpers in shared/ml_base.js. Every number comes from u5_numbers.json (make_numbers.py) and every
// code output from snippets_out.json (run_snippets.py). Pictures come from make_figs.py.
// Run: NODE_PATH=/tmp/pg/node_modules node make_slides.js [40 41 ...]
const path = require("path");
const fs = require("fs");
const B = require("/mnt/project-files/course-materials/machine-learning-v2/shared/ml_base.js");
const UNIT = path.resolve(__dirname, "..", "..");
const H = B.init({ unit: 5, unitTitle: "Scalable ML and evaluation", unitDir: UNIT,
  steps: [["40", "Online"], ["41", "Distributed"], ["42", "Metrics"], ["43", "Cross-validation"], ["44", "Tuning"], ["45", "Model selection"], ["46", "Pipeline"]] });
const { nt, assert } = H;
const { BOOKS, DATA } = B;
const N = JSON.parse(fs.readFileSync(path.join(__dirname, "u5_numbers.json")));
const V2 = JSON.parse(fs.readFileSync(path.join(__dirname, "v2_numbers.json")));
// L46's evidence table also reads the experiments of Lecture 20 (Unit 2) and of Unit 3's "It fails here" slides
const U2B = JSON.parse(fs.readFileSync(path.join(UNIT, "..", "unit-2-supervised-learning", "04_visuals", "code", "numbers_b.json")));
const U3V = JSON.parse(fs.readFileSync(path.join(UNIT, "..", "unit-3-unsupervised-and-ensembles", "04_visuals", "code", "v2_numbers.json")));   // v2 additions (make by v2_numbers.py)
const PY = JSON.parse(fs.readFileSync(path.join(__dirname, "snippets_out.json")));
const f3 = (v) => Number(v).toFixed(3), f2 = (v) => Number(v).toFixed(2), f4 = (v) => Number(v).toFixed(4);
const near = (a, b, tol = 0.0015) => assert(Math.abs(a - b) <= tol, `number check failed: ${a} vs ${b}`);
const ONLY = process.argv.slice(2);
const want = (l) => !ONLY.length || ONLY.includes(String(l));
const ALL = [];
const MAPT = "Unit 5: check models, then scale them";

// =====================================================================
// LECTURE 40: Online learning (ILO 5.1)
// =====================================================================
async function lecture40() {
  const L = N.L40, S = "Lecture 40 · Online learning", st = L.stream, hd = L.hand, D = L.drift;
  // hand-worked SGD step, checked against the numbers script
  const yhat = 0 * hd.x + 0, err = yhat - hd.y, gw = err * hd.x, gb = err;
  near(gw, hd.gw, 1e-9); near(gb, hd.gb, 1e-9); near(0 - hd.alpha * gw, hd.w1, 1e-4); near(0 - hd.alpha * gb, hd.b1, 1e-4);
  assert(PY.l40_stream.out.includes(f3(st.acc[st.n_batches - 1])) && PY.l40_stream.out.includes(f3(st.acc[0])));
  ALL.push(await H.build("lecture-40-online-learning", "Lecture 40: Online learning", () => {
    H.titleSlide(S, "Online learning: a model that keeps learning", 40,
      nt("Welcome to Unit 5, the last unit: scalable machine learning and evaluation.",
         "Units 1 to 4 trained a model once, on all the data, then stopped.",
         "Today the data never stops arriving. The model must learn a little at a time.",
         "One real data set runs all hour: 1,797 handwritten digit images from scikit-learn."));
    H.hook(S, "UPI payments never stop arriving", "24 × 7", "new payments every second, all day",
      [["no 'end of data'"], ["no time to retrain"], ["habits change", "hot"]],
      "A fraud checker cannot wait for 'all' the data.",
      nt("Ask: how many of you paid by UPI this week? At a tea stall, a bus, a shop?",
         "Payments arrive day and night. There is never a moment when 'all the data' is in.",
         "A model that checks payments must keep learning from the newest ones.",
         "And people's habits change: Puja shopping, Diwali, exam fees. The model must follow."),
      "So it learns as data comes.");
    H.trans(S, "From Unit 4: training once → training forever", "Last time (Lectures 36–39)",
      "Gradient steps on a fixed data set.", "Today (Lecture 40)", "Same steps, endless data.",
      nt("Recall Lecture 37: SGD (stochastic gradient descent) takes a step using a small batch, not all rows.",
         "That idea is exactly what online learning needs: one batch in, one step, then wait.",
         "Units 1 to 4 always had a fixed table of data. Unit 5 asks what changes when data is huge or endless.",
         "Lectures 40 and 41 are about scale. Lectures 42 to 46 are about checking models honestly."),
      "Why this matters.");
    H.cards(S, "Why learn online?", [["Data never ends", "Payments, clicks, sensors."], ["Too big for memory", "Keep only one batch."],
      ["The world changes", "Old patterns fade."]],
      nt("Three reasons. First, many data sources never stop: payments, clicks, GPS points, sensor readings.",
         "Second, the data may be too big to hold in memory. Online learning keeps only the current batch.",
         "Third, the world changes. A model trained last year may be wrong today. Online learning follows the change.",
         "Formal name: online learning (also incremental learning)."),
      "One picture.", { num: true, hot: 2 });
    H.picture(S, "5-40-definition.png", "One batch of 50 real digit images in; a model that improves after each batch out",
      nt("Definition with one input and one output. Input: the next batch, 50 real digit images.",
         "Method: partial_fit, which takes one learning step on that batch and keeps the model.",
         `Output: an updated model. Its test accuracy grows from ${f3(st.acc[0])} after batch 1 to ${f3(st.acc[st.n_batches - 1])} after batch ${st.n_batches}.`,
         "Online learning: the model is updated each time new data arrives, without starting again from zero."));
    H.outcomes(S, ["Explain online learning", "Batch, mini-batch, SGD; streams."], ["Spot concept drift", "And keep the model up to date."], "5.1", "CO5");
    H.unitMap(S, MAPT, 0,
      nt("Unit 5 has seven lectures, all under CO5.",
         "Lectures 40 and 41: scale. Learn from endless data, and share the work across machines.",
         "Lectures 42 to 45: check. Metrics, cross-validation, tuning, choosing a model.",
         "Lecture 46 puts it all in one pipeline and wraps up the whole course."),
      "Today: learning from a stream.");
    H.cards(S, "Batch learning vs online learning", [["Batch (offline)", "All data at once; retrain."],
      ["Online", "One batch at a time. Update the same model."]],
      nt("Batch learning, also called offline learning: collect everything, train once, use the model. New data means retrain from zero.",
         "Online learning: take one batch, take one step, throw the batch away, wait for the next.",
         "Here 'batch learning' is the old way; do not mix it up with 'batch gradient descent' on the next slide.",
         "Ask: which one suits an app with new data every second?"),
      "How many rows per step?", { hot: 1 });
    H.picture(S, "5-40-gd-recall.png", "Recall of Lecture 37: batch, mini-batch and SGD paths on real diabetes data; online learning is SGD on arriving rows",
      nt("Recall Lecture 37: three ways down the same hill. Watch the video from Lecture 37 again if you need it; we do not replay it here.",
         "The hill is the loss of a line y = w·x + b on real diabetes data; w = slope, b = intercept, the star = the best line.",
         `Batch uses all 442 rows per step (smooth). Mini-batch uses 32 (a little wobbly). SGD uses 1 row (zig-zag). Loss after 25 steps: ${f3(L.loss_end.batch)}, ${f3(L.loss_end.mini)}, ${f3(L.loss_end.sgd)}.`,
         "The link to today: online learning IS the right-hand picture, live. A row arrives, one SGD step, the row is thrown away, wait for the next."));
    H.mathRows(S, "One SGD step by hand: one real patient", [
      ["one row", `x = ${f2(hd.x)}, y = ${f2(hd.y)}`],
      ["start", `w = 0, b = 0, α = ${hd.alpha}`],
      ["predict", `ŷ = w·x + b = 0;  error = ŷ − y = ${f2(err)}`],
      ["gradients", `error·x = ${f4(gw)};  error = ${f2(gb)}`],
      ["update", `w = 0 − ${hd.alpha}×(${f4(gw)}) = ${f4(hd.w1)};  b = ${f4(hd.b1)}`, 18, true]],
      nt(`One real diabetes patient (row ${hd.row}): x = scaled body-mass index, y = scaled disease score.`,
         "ŷ (y-hat) = the model's guess. α (alpha) = the step size, also called the learning rate.",
         "The update rule from Lecture 10: new weight = old weight − α × gradient. Gradient of w is error × x; of b is error.",
         "Both weights move toward this patient. The next row moves them again. That is online learning."),
      "Do this for every row that arrives.", { lw: 1.6, step: 0.62, fs: 18 });
    H.picture(S, "5-40-stream-accuracy.png", "Stream accuracy after each batch of 50 digit images, near the all-at-once model",
      nt(`Real digits, sent 50 at a time: ${st.n_batches} batches, ${st.n_stream.toLocaleString("en-IN")} training images. Each image is seen once.`,
         `Accuracy on ${st.n_test} test images climbs fast: ${f3(st.acc[0])} after batch 1, ${f3(st.acc[5])} after batch 6.`,
         `After the last batch it is ${f3(st.acc[st.n_batches - 1])}. A model trained on everything at once gets ${f3(st.full_acc)}.`,
         "So online learning gives up a little accuracy to save memory and to stay up to date."));
    H.bigStat(S, "Memory needed: one batch, not the whole data", "50 rows", `not ${st.n_stream.toLocaleString("en-IN")}; the batch is thrown away after its step`,
      "Endless data, same memory.",
      nt(`The online model only ever holds 50 images at a time, not all ${st.n_stream.toLocaleString("en-IN")}.`,
         "This is why online learning works for data that is too big for one computer's memory.",
         "Real systems read from a stream (a never-ending flow of records), for example payments or clicks.",
         "Next: what happens when the meaning of the data changes."),
      "But what if the world changes?");
    H.cards(S, "Concept drift: the rule itself changes", [["Before", "Puja week traffic: one pattern."], ["After", "Normal days: a different pattern."],
      ["Result", "Old model gives wrong answers."]],
      nt("Concept drift (the meaning of the data changes): the link between input and answer is not fixed.",
         "Example: a travel-time model for Kolkata learned in Puja week is wrong in normal weeks. Roads, crowds and timings change.",
         "Fraud tricks change too. A model that stopped learning slowly becomes wrong.",
         "We now simulate drift on real digits by changing the question halfway."),
      "Now, on purpose.", { num: true, hot: 2 });
    H.picture(S, "5-40-drift.png", "Simulated drift on real digits: the frozen model falls, the online model recovers",
      nt("This is SIMULATED drift on real digit images. Up to batch 13 the question is: is the digit 5 or more?",
         "From batch 14 the question changes: is the digit even? The images are the same; the meaning changed.",
         `A model frozen after batch 13 falls to ${f3(D.frozen[D.frozen.length - 1])}. It keeps answering the old question.`,
         `The online model keeps learning and climbs back to ${f3(D.live[D.live.length - 1])} by the last batch.`));
    H.cards(S, "Three ways to live with drift", [["Keep learning", "Update on every new batch."], ["Watch accuracy", "Alarm when it drops."],
      ["Forget slowly", "Give recent data more weight."]],
      nt("Keep learning: exactly what partial_fit does.",
         "Watch accuracy on fresh labelled data; when it drops suddenly, raise an alarm and look.",
         "Forget slowly: newer rows count more, older rows count less (for example a sliding window of recent data).",
         "These are ideas only; the course does not go into special drift detectors."),
      "Now in Python.", { num: true, hot: 0 });
    H.codeSlide(S, "A stream of digits, 50 at a time, in Python", PY.l40_stream,
      nt("The loop is the stream: each pass hands 50 new images to partial_fit and then moves on.",
         "classes=np.arange(10) tells the model all ten digits on the first call, because batch 1 may not contain every digit.",
         "average=True keeps a running average of the weights; it makes the curve smoother.",
         "Output: the real accuracy after batches 1, 6 and 26. Same numbers as the picture."));
    H.picture(S, "5-40-failure-sorted.png", "Sorted stream: the model says the last-seen digits far too often",
      nt("When it fails: feed the stream sorted, all the 0s first, then all the 1s, and so on.",
         `Accuracy drops to ${f3(L.sorted.acc)} instead of ${f3(L.sorted.shuffled_acc)}. The model says 9 for ${L.sorted.pred_counts[9]} test images.`,
         "Formal name: catastrophic forgetting. The newest batches push out what was learned earlier.",
         "Fix: shuffle, or mix old and new data in each batch. Real streams are not always shuffled, so watch for it."));
    H.bridge(S, "Lecture 41: Distributed learning", "One machine is too slow or too small. How do many machines share one learning job?",
      nt("Online learning handles endless data on one machine.",
         "But some jobs are too big even for that: billions of rows, or a model too big for one memory.",
         "Next time: split the data or split the model across machines, MapReduce, and federated learning.",
         "Homework: why is the average of averages not always the average? Try 2, 4 and 9 split as (2) and (4, 9)."));
    H.threeThings(S, [["Learn as it comes", "One batch, one step."], ["Batch, mini, SGD", "All, some, one row."],
      ["Watch for drift", "Keep learning; shuffle the stream."]],
      nt("Ask three students to say one each in their own words.",
         "1: online learning updates the same model with each new batch and never starts from zero.",
         "2: batch gradient descent uses all rows per step; mini-batch uses some; SGD uses one.",
         "3: concept drift breaks frozen models; a sorted stream causes forgetting."));
    H.mcq(S, 1, "An online model receives a new batch of 50 rows. What does it do?",
      ["Retrains from zero on all data", "Takes a learning step on those 50 rows", "Ignores them until a full retrain", "Deletes the old model"], 1,
      nt("Answer: B. partial_fit takes one step using the new batch and keeps the model.",
         "A is batch (offline) learning, the opposite of online.",
         "C wastes the newest data.",
         "D throws away everything learned so far."));
    H.mcq(S, 2, "Which update uses exactly ONE row per step?", ["Batch gradient descent", "Mini-batch gradient descent", "The normal equation", "SGD"], 3,
      nt("Answer: D. Stochastic gradient descent uses one row per step.",
         "A uses all rows per step.",
         "B uses a small group, for example 32 rows.",
         "C is not a step method at all: it solves for the weights in one go (Lecture 10)."));
    H.mcq(S, 3, "A model is frozen in March. In October its accuracy drops sharply. Most likely cause?",
      ["Concept drift", "Too many test images", "The learning rate α", "Too few classes"], 0,
      nt("Answer: A. The world changed after the model stopped learning: concept drift.",
         "B: the size of the test set does not change what the model knows.",
         "C: α matters only while the model is learning; a frozen model does not learn.",
         "D: the classes did not change; their meaning did."));
    H.readMore(S, [["Main", BOOKS.geron + ", Ch. 4"], ["Theory", BOOKS.murphy + ", Sec. 8.5"],
      ["Also", BOOKS.bishop + ", Sec. 3.1.3"]],
      `${DATA.digits}. ${DATA.diabetes}. Drift is simulated on the real digits.`,
      nt("Géron Chapter 4 explains batch, mini-batch and stochastic gradient descent with clear pictures.",
         "Murphy Section 8.5 covers online learning and stochastic optimisation.",
         "Bishop Section 3.1.3 shows sequential (one row at a time) learning for linear regression."));
  }));
}

// =====================================================================
// LECTURE 41: Distributed learning (ILO 5.2)
// =====================================================================
async function lecture41() {
  const L = N.L41, S = "Lecture 41 · Distributed learning", mr = L.mr, F = L.fed;
  const sums = mr.workers.map((w) => w.reduce((a, b) => a + b, 0));
  sums.forEach((s, i) => near(s, mr.maps[i][0], 0.006));
  near(mr.S / mr.C, mr.mean, 0.005);
  near(mr.worker_means.reduce((a, b) => a + b, 0) / 3, mr.mean_of_means, 0.006);
  assert(PY.l41_mapreduce_gradient.out.includes("True"));
  ALL.push(await H.build("lecture-41-distributed-learning", "Lecture 41: Distributed learning", () => {
    H.titleSlide(S, "Distributed learning: many machines, one model", 41,
      nt("Last time one machine learned from an endless stream.",
         "Today the job is too big for one machine. We share it across many.",
         "Three ideas: split the data or split the model, MapReduce, and federated learning.",
         "Small real numbers all hour: six patients from the Breast Cancer Wisconsin data."));
    H.hook(S, "Durga Puja bhog for 5,000 people", "10 cooks", "one kitchen, one menu, one deadline",
      [["same dish, split crowd"], ["one step each"], ["combine at the end", "hot"]],
      "Many cooks finish what one cook cannot.",
      nt("Ask: who has helped cook bhog at a para Puja? One cook cannot feed thousands in time.",
         "Way 1: every cook makes the same khichuri for a part of the crowd. That is data parallel.",
         "Way 2: one cook cuts, one fries, one stirs. Each does one part of the recipe. That is model parallel.",
         "Either way, someone must combine the work at the end."),
      "Computers share learning the same two ways.");
    H.trans(S, "From one machine to many", "Last time (Lecture 40)", "One machine learns batch by batch.",
      "Today (Lecture 41)", "Many machines learn together.",
      nt("Lecture 40: online learning on one machine, one batch at a time.",
         "Today: what if one batch step is still too slow, or the model does not fit in one memory?",
         "We use many machines, called workers, and a way to combine their results.",
         "Key rule we will meet: combine sums and counts, never ready-made averages."),
      "Why one machine is not enough.");
    H.cards(S, "Why one machine is not enough", [["Too much data", "Rows do not fit."], ["Too big a model", "Weights do not fit."],
      ["Too slow", "One step takes hours."]],
      nt("Too much data: modern data sets have billions of rows.",
         "Too big a model: large neural networks have more weights than one graphics card can hold.",
         "Too slow: even if it fits, training may take weeks on one machine.",
         "Formal name: distributed learning. Several machines share one learning job."),
      "One picture.", { num: true, hot: 0 });
    H.picture(S, "5-41-definition.png", "Six patients' values split across three workers, combined into one mean",
      nt("Definition with one input and one output. Input: six real values (mean radius of six patients).",
         "Method: split the rows to three workers, each works on its part, one machine combines.",
         `Output: one answer, the mean ${f2(mr.mean)}, exactly what one machine would get.`,
         "Distributed learning: split the work, do the parts at the same time, combine the results."));
    H.outcomes(S, ["Compare data and model parallel", "Split rows or split the model."], ["Combine results correctly", "MapReduce; federated averaging."], "5.2", "CO5");
    H.unitMap(S, MAPT, 1,
      nt("We are in the scale part of Unit 5.",
         "Lecture 40 handled endless data on one machine. Today: many machines.",
         "From Lecture 42 we turn to checking models honestly.",
         "Lecture 46 joins everything in one pipeline."),
      "Today: sharing the work.");
    H.picture(S, "5-41-data-vs-model-parallel.png", "Data parallel copies the model and splits rows; model parallel splits the layers",
      nt("Data parallelism: every machine holds a full copy of the model and a different part of the rows.",
         "Each computes a gradient on its rows; the gradients are averaged; every copy takes the same step.",
         "Model parallelism: the model is cut into parts, for example layers 1 to 4 on machine 1, and so on.",
         "One batch flows through the machines in order. Used when the model is too big for one machine."));
    H.cards(S, "Data parallel in four steps", [["Copy", "Same model everywhere."], ["Split", "Each worker gets rows."],
      ["Compute", "Each finds its gradient."], ["Combine", "Average; all copies step."]],
      nt("Step 1: copy the same weights to every worker.",
         "Step 2: split the rows of the batch among the workers.",
         "Step 3: each worker computes the gradient on its own rows, all at the same time.",
         "Step 4: add the gradients (weighted by rows), update, and send the new weights back to every copy."),
      "Combine safely: MapReduce.", { num: true, hot: 3 });
    H.picture(S, "5-41-mapreduce-mean.png", "Map sends sum and count; reduce adds them; averaging the means is wrong",
      nt("MapReduce: map = each worker turns its rows into a small summary; reduce = one machine combines the summaries.",
         "For a mean, the summary is the pair (sum, count). Reduce adds the sums and the counts, then divides.",
         `Correct: ${f2(mr.S)} ÷ ${mr.C} = ${f2(mr.mean)}. Wrong: the average of the three worker means gives ${f2(mr.mean_of_means)}.`,
         "MapReduce was made popular by Google for huge data (Dean and Ghemawat, 2004)."));
    H.mathRows(S, "MapReduce for a mean, by hand", [
      ["worker 1", `${mr.workers[0].join(" ")}  →  (${f2(mr.maps[0][0])}, 1)`],
      ["worker 2", `${mr.workers[1].join(" + ")}  →  (${f2(mr.maps[1][0])}, 2)`],
      ["worker 3", `${mr.workers[2].join(" + ")}  →  (${f2(mr.maps[2][0])}, 3)`],
      ["reduce", `sum = ${f2(mr.S)}, count = ${mr.C}`],
      ["mean", `${f2(mr.S)} ÷ ${mr.C} = ${f2(mr.mean)}`, 20, true]],
      nt("The six values are the mean radius of the first six real patients in the data.",
         "Map: each worker adds its own values and counts its rows. It sends only two numbers.",
         "Reduce: add the three sums, add the three counts, divide once.",
         "Students check worker 3 on paper: 11.42 + 20.29 + 12.45."),
      "A gradient is a sum too.", { lw: 1.6, step: 0.62, fs: 18 });
    H.mathRows(S, "A gradient is also a sum: same trick", [
      ["one machine", "g = (1/n) × Σ (pᵢ − yᵢ) xᵢ"],
      ["map", "each worker: (its sum, its count)"],
      ["reduce", "g = (all sums) ÷ (all counts)"],
      ["real check", "569 rows, 4 workers: same g", 20, true]],
      nt("Logistic regression's gradient (Lecture 11) is an average over rows: g = (1/n) Σ (pᵢ − yᵢ) xᵢ.",
         "pᵢ = the model's chance for row i; yᵢ = the true label; xᵢ = row i's measurements; n = number of rows.",
         "Because it is a sum, map can compute part-sums and reduce can add them. No row moves between machines.",
         `Our real check on all 569 patients: largest difference from one machine is ${L.grad_maxdiff.toExponential(1)}, just rounding.`),
      "In Python.", { lw: 1.8 });
    H.codeSlide(S, "A gradient by MapReduce, in Python", PY.l41_mapreduce_gradient,
      nt("grad_part is the map step: one worker, its own rows, returns (sum of gradients, row count).",
         "The four workers hold 100, 150, 150 and 169 rows: unequal on purpose.",
         "The reduce line adds the sums and divides by the total count.",
         "Output: True. The distributed gradient equals the one-machine gradient."));
    H.cards(S, "Federated learning: the data stays at home", [["Train on the phone", "Learns locally."],
      ["Send the model", "Only numbers, no photos."], ["Server averages", "Weighted by data size."]],
      nt("Federated learning (training where the data lives): private data never leaves the phone.",
         "Each phone trains a copy of the model on its own data for a short while.",
         "The phones send only their model weights. The server averages them, weighted by how much data each phone has.",
         "The averaged model goes back to all phones. Repeat for many rounds. Formal name: federated averaging."),
      "Does it work?", { num: true, hot: 1 });
    H.picture(S, "5-41-federated.png", "Five simulated phones: federated model reaches the all-in-one-place accuracy",
      nt("SIMULATED: we split the real digits training set into 5 parts and pretend each is a phone.",
         `After ${F.rounds} rounds the federated model scores ${f3(F.acc[F.rounds - 1])}, the same as all data on one server (${f3(F.central)}).`,
         `One phone alone, with only its own ${F.rows_per_phone[0]} images, gets ${f3(F.alone)}.`,
         "So sharing models, not data, gets most of the benefit of sharing data."));
    H.cards(S, "Where this is used today", [["Phone keyboards", "Next-word guesses learned on phones."],
      ["What moves", "Model updates only."], ["What stays", "What you type."]],
      nt("A well-known real use: Google's Gboard keyboard trained next-word prediction with federated learning.",
         "Paper: Hard et al., 'Federated Learning for Mobile Keyboard Prediction', 2018.",
         "The typing stays on the phone. Only model updates are sent and averaged.",
         "The method they built on is federated averaging (McMahan et al., 2017)."),
      "But distributed learning has traps.", { hot: 0 });
    H.mathRows(S, "When it fails: averaging the averages", [
      ["worker means", `${f2(mr.worker_means[0])}   ${f2(mr.worker_means[1])}   ${f2(mr.worker_means[2])}`],
      ["mean of means", `(${f2(mr.worker_means[0])} + ${f2(mr.worker_means[1])} + ${f2(mr.worker_means[2])}) ÷ 3 = ${f2(mr.mean_of_means)}`, 18, true],
      ["true mean", `${f2(mr.S)} ÷ ${mr.C} = ${f2(mr.mean)}`],
      ["why", "workers hold 1, 2 and 3 rows: unequal"]],
      nt("If each worker sends its own mean, and reduce averages them, the answer is wrong whenever workers hold unequal rows.",
         "Worker 1's single value counts as much as worker 3's three values. That is not fair to the data.",
         "The same mistake in federated learning: averaging phone models without weighting by data size.",
         "Other real failures: a slow worker holds everyone up (a straggler), and sending weights over the network costs time."),
      "Send sums and counts, never means.", { lw: 2.0, fs: 18 });
    H.bridge(S, "Lecture 42: Evaluation metrics", "We can now train big models. But how do we know a model is any good? Accuracy alone can lie.",
      nt("Lectures 40 and 41 made training scale. From now on we check models honestly.",
         "Next time: the confusion matrix, precision, recall, F1 and ROC-AUC, on real cancer test data.",
         "We will see a model with high accuracy that catches no cancer at all.",
         "Homework: if 90 of 100 patients are healthy, what accuracy does 'everyone is healthy' get?"));
    H.threeThings(S, [["Split data or model", "Data parallel, model parallel."], ["Map, then reduce", "Send sums and counts."],
      ["Federated", "Share models, not data."]],
      nt("Ask three students to say one each.",
         "1: data parallel copies the model and splits rows; model parallel splits the model itself.",
         "2: MapReduce: workers summarise their rows; one machine combines the summaries.",
         "3: federated learning keeps private data on devices and averages models, weighted by data size."));
    H.mcq(S, 1, "A model is too big for one machine's memory. Which split helps?",
      ["Data parallel", "More rows per worker", "Model parallel", "A bigger batch"], 2,
      nt("Answer: C. Model parallelism puts different parts of the model on different machines.",
         "A: data parallel still needs a full model copy on each machine.",
         "B and D make memory use worse, not better.",
         "Recall the cooks: one cook per step of the recipe."));
    H.mcq(S, 2, "Worker 1 sends (sum 30, count 3); worker 2 sends (sum 20, count 1). What is the true mean?",
      ["12.5", "15", "25", "50"], 0,
      nt("Answer: A. Total sum 30 + 20 = 50; total count 3 + 1 = 4; mean = 50 ÷ 4 = 12.5.",
         "B is the trap: worker means are 10 and 20, and their average is 15.",
         "C divides 50 by 2 workers instead of 4 rows.",
         "D forgets to divide at all."));
    H.mcq(S, 3, "In federated learning, what leaves the phone?", ["The user's photos", "The typed messages", "The raw data, encrypted", "Model updates only"], 3,
      nt("Answer: D. Only the model's weights or updates are sent to the server.",
         "A and B: private data stays on the phone. That is the whole point.",
         "C: even encrypted raw data does not leave in plain federated learning.",
         "The server averages the updates, weighted by how much data each phone has."));
    H.readMore(S, [["Main", BOOKS.geron + ", Ch. 19"], ["Paper", "Dean & Ghemawat, MapReduce, OSDI 2004"],
      ["Paper", "McMahan et al., Federated averaging, AISTATS 2017"], ["Use", "Hard et al., Federated keyboard prediction, 2018"]],
      `${DATA.cancer}. ${DATA.digits}. Phones are simulated.`,
      nt("Géron Chapter 19 covers training at scale: data parallelism and model parallelism.",
         "Dean and Ghemawat introduced MapReduce for huge data at Google.",
         "McMahan et al. proposed federated averaging; Hard et al. used it for a phone keyboard.",
         "The flow diagram of today's MapReduce example is also saved as a draw.io file (5-41-mapreduce-flow.drawio)."));
  }));
}

// =====================================================================
// LECTURE 42: Evaluation metrics (ILO 5.3)
// =====================================================================
async function lecture42() {
  const L = N.L42, S = "Lecture 42 · Evaluation metrics", E = L.eight;
  const acc = (L.tp + L.tn) / L.n_test, prec = L.tp / (L.tp + L.fp), rec = L.tp / (L.tp + L.fn), f1 = 2 * prec * rec / (prec + rec);
  near(acc, L.acc); near(prec, L.prec); near(rec, L.rec); near(f1, L.f1);
  assert(L.tp + L.fn === L.pos_test && L.fp + L.tn === L.neg_test);
  assert(PY.l42_metrics.out.includes(`[[${L.tp} ${L.fn}]`) && PY.l42_metrics.out.includes(f3(L.auc)));
  near(E.pairs_ok / 16, E.auc, 1e-9);
  ALL.push(await H.build("lecture-42-evaluation-metrics", "Lecture 42: Evaluation metrics", () => {
    H.titleSlide(S, "Evaluation metrics: is the model any good?", 42,
      nt("Lectures 40 and 41 made training big. From today we check models honestly.",
         "Today: the confusion matrix and the numbers built from it: accuracy, precision, recall, F1, ROC-AUC.",
         "One real example all hour: a quick cancer screen on the Breast Cancer Wisconsin test set, 143 patients.",
         "The screen uses only 2 of the 30 measurements, so it makes real mistakes we can count."));
    H.hook(S, "A cricket umpire can be wrong in two ways", "4 outcomes", "every LBW appeal ends in one of four",
      [["out, given out"], ["not out, not given"], ["not out, given out", "hot"], ["out, not given", "hot"]],
      "Two kinds of mistake, and they hurt differently.",
      nt("Ask: who watched the last India match? What does DRS check?",
         "An umpire's decision has four outcomes: two right, two wrong.",
         "Giving a batter out who was not out is one mistake. Missing a real out is another.",
         "A classifier is the same: we must count each kind of mistake separately."),
      "A model faces the same four boxes.");
    H.trans(S, "From training at scale to checking honestly", "Last time (Lecture 41)", "Many machines train one big model.",
      "Today (Lecture 42)", "Count right and wrong answers.",
      nt("Lecture 41: we can train on huge data with many machines.",
         "A big model is worth nothing if we cannot say how good it is.",
         "In Lecture 8 we used accuracy: the share of right answers. Today we see why accuracy alone is not enough.",
         "Lectures 42 to 45 are the 'check' part of the course chain: data, learn, predict, check, scale."),
      "Why accuracy is not enough.");
    H.cards(S, "Why we need more than accuracy", [["Rare classes", "Accuracy hides them."], ["Mistakes differ", "A miss is not a false alarm."],
      ["Fair comparison", "Same numbers for every model."]],
      nt("Rare classes: if 9 in 10 are healthy, saying 'healthy' always is 90% accurate and useless.",
         "Mistakes differ: missing a cancer is far worse than one extra test.",
         "Fair comparison: we need numbers that mean the same thing for every model.",
         "All of these come from one small table: the confusion matrix."),
      "One picture.", { num: true, hot: 0 });
    H.picture(S, "5-42-definition.png", "Truth and model answers for test patients in; a 2 by 2 confusion matrix out",
      nt("Definition with one input and one output. Input: for each test patient, the truth and the model's answer.",
         "Method: count how many fall in each of four boxes.",
         `Output: the confusion matrix: ${L.tp} caught, ${L.fn} missed, ${L.fp} false alarms, ${L.tn} rightly cleared.`,
         "Positive class here = malignant (the thing we look for). Patient 5 is a false alarm."));
    H.outcomes(S, ["Build a confusion matrix", "Then precision, recall, F1."], ["Read a ROC curve", "Find AUC by hand."], "5.3", "CO5");
    H.unitMap(S, MAPT, 2,
      nt("Lectures 40 and 41 (grey) were about scale.",
         "Today starts the checking part: metrics.",
         "Lecture 43 makes the score fair with cross-validation; Lecture 44 tunes settings; Lecture 45 chooses a model.",
         "Lecture 46 joins it all in one pipeline."),
      "Today: how to score a classifier.");
    H.picture(S, "5-42-cm-plain-names.png", `The four boxes with plain names: ${L.tp} caught, ${L.fn} missed, ${L.fp} false alarms, ${L.tn} rightly cleared`,
      nt("Four boxes, four plain names. Rows are the truth; columns are what the test said.",
         "Think of a rapid Covid test. Caught: sick and the test says sick. Missed: sick but the test says fine, so the person goes home and spreads it.",
         "False alarm: healthy but the test says sick, so needless worry and a second test. Rightly cleared: healthy and the test says fine.",
         "Formal names, small: TP true positive, FN false negative, FP false positive, TN true negative. Positive = the thing we look for."));
    H.picture(S, "5-42-confusion-matrix.png", "The real confusion matrix with accuracy, precision, recall and F1",
      nt(`Real test set: ${L.n_test} patients, ${L.pos_test} malignant and ${L.neg_test} benign. Threshold 0.5.`,
         "Navy boxes are right answers; red boxes are mistakes.",
         "Read the formulas from the boxes: every metric is a ratio of these four counts.",
         "We now work them out by hand."));
    H.picture(S, "5-42-precision-recall-divide.png", `Precision ${f3(prec)} divides by the 'says malignant' column; recall ${f3(rec)} by the 'truly malignant' row`,
      nt("The one picture that ends the confusion: both use TP on top. Only the bottom changes.",
         `Precision: divide by the COLUMN 'says malignant' (TP + FP = ${L.tp + L.fp}). Question: when the test says yes, is it right?`,
         `Recall: divide by the ROW 'truly malignant' (TP + FN = ${L.tp + L.fn}). Question: of the real cancers, how many did it catch?`,
         "Memory trick: Precision looks at what the model Predicted; Recall looks at what was Really there."));
    H.mathRows(S, "All four metrics, by hand", [
      ["counts", `TP = ${L.tp}, FP = ${L.fp}, FN = ${L.fn}, TN = ${L.tn}`, 18],
      ["accuracy", `(${L.tp} + ${L.tn}) ÷ ${L.n_test} = ${f3(acc)}`, 18],
      ["precision", `${L.tp} ÷ (${L.tp} + ${L.fp}) = ${f3(prec)}`, 18, true],
      ["recall", `${L.tp} ÷ (${L.tp} + ${L.fn}) = ${f3(rec)}`, 18, true],
      ["F1", `2 × ${f3(prec)} × ${f3(rec)} ÷ ${f3(prec + rec)} = ${f3(f1)}`, 18]],
      nt(`Accuracy: all right answers over all patients: ${L.tp + L.tn} of ${L.n_test}.`,
         `Precision: of the ${L.tp + L.fp} called malignant, ${L.tp} really are: one in three alarms is false. Recall: of ${L.pos_test} real cancers, ${L.tp} caught, ${L.fn} missed.`,
         "F1 = 2 × P × R ÷ (P + R), the harmonic mean (an average that punishes a low value): a bad recall cannot hide behind a good precision.",
         "Students do the division on paper; the answers match the Python output later. Recall is also called sensitivity."),
      "Which one should we watch?", { lw: 1.6, step: 0.62 });
    H.cards(S, "Which metric when?", [["Spam filter", "Precision: keep real mail."], ["Cancer screen", "Recall: miss no cancer."],
      ["Balanced classes", "Accuracy is fine."], ["Need one number", "F1."]],
      nt("Spam filter: a false alarm puts a real mail (an exam notice!) in spam. Watch precision.",
         "Cancer screen: a miss can cost a life; one extra test costs little. Watch recall.",
         "When the classes are about equal in size and mistakes cost the same, accuracy is fine.",
         "When you need one number that respects both precision and recall, use F1."),
      null, { hot: 1 });
    H.picture(S, "5-42-threshold.png", "Lowering the threshold raises recall and false alarms on the real test scores",
      nt("The model gives each patient a score between 0 and 1. We said 'malignant' when the score is 0.5 or more.",
         `At threshold 0.3 we catch ${L.thr["0.3"].tp} (recall ${f3(L.thr["0.3"].rec)}) but raise ${L.thr["0.3"].fp} false alarms.`,
         `At 0.7 only ${L.thr["0.7"].fp} false alarms (precision ${f3(L.thr["0.7"].prec)}), but recall falls to ${f3(L.thr["0.7"].rec)}.`,
         "No threshold wins both. Next: the three matrices side by side."));
    H.picture(S, "5-42-three-thresholds.png", "Three confusion matrices for thresholds 0.3, 0.5 and 0.7 on the same 143 patients",
      nt("Same model, same 143 patients. Only the threshold t moves.",
         `t = 0.3: ${L.thr["0.3"].tp} caught, ${L.thr["0.3"].fp} false alarms. t = 0.7: ${L.thr["0.7"].tp} caught, ${L.thr["0.7"].fp} false alarms.`,
         "Boxes move in pairs: what leaves 'missed' goes to 'caught'; what leaves 'rightly cleared' goes to 'false alarm'.",
         "Ask: for a cancer screen, which t would you pick, and why? The ROC curve shows every t at once."));
    H.picture(S, "5-42-roc.png", "ROC curves: 2 measurements AUC 0.851, all 30 measurements AUC 0.996",
      nt("ROC curve: for every threshold, plot recall (up) against false-alarm rate (across).",
         "The three red points are thresholds 0.3, 0.5 and 0.7 from the last slide.",
         `AUC = area under the curve: ${f3(L.auc)} for the quick screen, ${f3(L.auc_full)} with all 30 measurements. 0.5 is a coin toss; 1.0 is perfect.`,
         "AUC does not depend on the threshold: it scores the ranking of the patients."));
    H.picture(S, "5-42-roc-hand.png", "AUC by hand: 14 of 16 malignant-benign pairs ranked right, AUC 0.875",
      nt("AUC has a simple meaning: pick one malignant and one benign patient at random. AUC = chance the malignant one scores higher.",
         "Here 8 real test patients: 4 malignant (M), 4 benign (B). That makes 4 × 4 = 16 pairs.",
         `Count the pairs where M scores higher: ${E.pairs_ok}. AUC = ${E.pairs_ok} ÷ 16 = ${f3(E.auc)}.`,
         "The two crosses: the benign patient with 0.79 beats two malignant patients (0.60 and 0.23)."));
    H.picture(S, "5-42-threshold-interactive-preview.png", "Picture of the threshold slider page: matrix, metrics and ROC point",
      nt("File: 5-42-threshold-interactive.html in 04_visuals. Open it in any browser; it needs no internet.",
         "Slide the threshold. The four boxes, precision, recall and the red ROC point move together.",
         "It uses the same 143 real test scores as the slides and the Python code.",
         "Class task: find the lowest threshold that keeps precision above 0.6. What is the recall there?"));
    H.codeSlide(S, "All the metrics in Python", PY.l42_metrics,
      nt("Columns 1 and 5 of the data are mean texture and mean compactness: the quick 2-measurement screen.",
         "y = 1 − target makes malignant the positive class (1).",
         "confusion_matrix with labels=[1, 0] prints [[TP FN] [FP TN]], same layout as our slides.",
         "roc_auc_score needs the scores, not the 0/1 predictions."));
    H.picture(S, "5-42-accuracy-trap.png", "A lazy always-benign model gets 0.90 accuracy and 0 recall",
      nt("When it fails: accuracy on rare classes. We keep all 90 benign test patients and only 10 malignant.",
         `The lazy model says 'benign' for everyone: accuracy ${f3(L.trap.lazy_acc)}, recall 0. It catches nobody.`,
         `Our real screen has lower accuracy (${f3(L.trap.model_acc)}) but recall ${f3(L.trap.model_rec)}: it catches 7 of 10.`,
         "Rule: with a rare class, never trust accuracy alone. Look at the confusion matrix and recall."));
    { const W = V2.L42, T3 = W.three;
      H.picture(S, "5-42-loss-vs-error.png", `Loss vs error on three real malignant patients: losses ${T3.map((p) => f2(p.loss)).join(", ")}; errors ${T3.map((p) => p.error).join(", ")}`,
        nt("Loss and error are not the same word. The model TRAINS on a loss; we REPORT errors and metrics.",
           `Three real malignant patients with chances ${T3.map((p) => f2(p.p)).join(", ")}. Error: ${T3[0].error}, ${T3[1].error}, ${T3[2].error} (right, right, wrong). Log loss −log(chance): ${T3.map((p) => f2(p.loss)).join(", ")}.`,
           `Error cannot tell 'sure and right' from 'barely right'; loss can, and it has a slope for gradient descent (Lecture 11).`,
           `On all 143 patients: moving t changes the error (${f3(W.thr["0.3"].error)}, ${f3(W.thr["0.5"].error)}, ${f3(W.thr["0.7"].error)}) but not the log loss (${f3(W.logloss)}).`)); }
    H.bridge(S, "Lecture 43: Cross-validation", "Our scores came from one split of the data. Would another split give the same numbers?",
      nt("Today every number came from one train/test split: 426 to train, 143 to test.",
         "A different split could give a different accuracy. How much different?",
         "Next time: k-fold, stratified, leave-one-out and nested cross-validation.",
         "Homework: you have 5 test scores. How would you report them in one line?"));
    H.threeThings(S, [["Four boxes", "Caught, missed, false alarm, cleared."], ["Column vs row", "Precision ÷ column; recall ÷ row."],
      ["Loss vs metric", "Train on loss; report metrics."]],
      nt("Ask three students to say one each.",
         "1: every metric is built from the confusion matrix's four counts (TP, FN, FP, TN).",
         "2: precision = TP ÷ the 'says yes' column; recall = TP ÷ the 'truly yes' row; F1 joins them.",
         "3: the model trains on log loss (smooth, has a slope); we report errors and metrics from the matrix. ROC-AUC scores all thresholds at once."));
    H.mcq(S, 1, "Recall divides TP by the sum of which cells?", ["the 'truly malignant' row", "the 'says malignant' column", "all four cells", "the two right answers"], 0,
      nt("Answer: A. Recall = TP ÷ (TP + FN): the row of everything that is truly malignant.",
         "B is precision: TP ÷ (TP + FP), the 'says malignant' column.",
         "C gives TP ÷ all, which is not a standard metric.",
         "D, (TP + TN), is the top of accuracy, not a bottom for recall."));
    H.mcq(S, 2, "A cancer screen must miss as few cancers as possible. Which metric matters most?",
      ["Precision", "Accuracy", "Recall", "Training time"], 2,
      nt("Answer: C. Recall counts how many real cancers were caught.",
         "A: precision counts how many alarms were right; it can be high while many cancers are missed.",
         "B: accuracy can be high even when every cancer is missed (the lazy model).",
         "D: speed does not measure mistakes at all."));
    H.mcq(S, 3, "A model's ROC-AUC is 0.5. What does it mean?",
      ["Perfect ranking", "No better than a coin toss", "Half the patients are sick", "The threshold is 0.5"], 1,
      nt("Answer: B. AUC 0.5 means a random positive outscores a random negative only half the time: chance.",
         "A: perfect ranking is AUC 1.0.",
         "C: AUC does not depend on how many patients are sick.",
         "D: AUC covers all thresholds, not one."));
    H.readMore(S, [["Main", BOOKS.geron + ", Ch. 3"], ["Theory", BOOKS.murphy + ", Sec. 5.7.2"],
      ["Also", BOOKS.mitchell + ", Ch. 5"]],
      `${DATA.cancer}. Interactive: 5-42-threshold-interactive.html (same data).`,
      nt("Géron Chapter 3 is the best first read: confusion matrix, precision, recall, the trade-off and ROC on digit data.",
         "Murphy Section 5.7.2 gives the ROC curve and related ideas in more formal terms.",
         "Mitchell Chapter 5 is about evaluating hypotheses: how far to trust an accuracy figure."));
  }));
}

// =====================================================================
// LECTURE 43: Cross-validation (ILO 5.4)
// =====================================================================
async function lecture43() {
  const L = N.L43, S = "Lecture 43 · Cross-validation", K = L.k5, Nn = L.nested;
  const m = K.scores.reduce((a, b) => a + b, 0) / 5, sd = Math.sqrt(K.scores.reduce((a, b) => a + (b - m) ** 2, 0) / 5);
  near(m, K.mean); near(sd, K.std);
  near((150 - L.loo.wrong) / 150, L.loo.mean);
  assert(Nn.fits === 5 * (16 * 5 + 1));
  const cancerPos = N.L42.pos_all, cancerN = N.L42.pos_all + N.L42.neg_all, pct = Math.round(100 * cancerPos / cancerN);
  assert(PY.l43_cv.out.includes("[0. 0. 0.]"));
  ALL.push(await H.build("lecture-43-cross-validation", "Lecture 43: Cross-validation", () => {
    H.titleSlide(S, "Cross-validation: a fair exam for a model", 43,
      nt("Last time we scored a model on one test set. Today we ask: was that score luck?",
         "Cross-validation tests the model on many different parts of the data and reports the average and the spread.",
         "Four kinds today: k-fold, stratified, leave-one-out, nested.",
         "Real data: Breast Cancer Wisconsin and the iris flowers."));
    H.hook(S, "One mock test can be luck", "5 mocks", "the average of five tells more than one",
      [["one paper: luck"], ["many papers: skill"], ["report the spread", "hot"]],
      "A teacher trusts five class tests more than one.",
      nt("Ask: have you ever scored much higher or lower than usual in one class test?",
         "Maybe the questions happened to suit you. One paper is partly luck.",
         "A teacher who averages five tests knows your level better, and also how steady you are.",
         "A model's test score is the same: one split can be lucky or unlucky."),
      "Models need many tests too.");
    H.trans(S, "From one score to a fair score", "Last time (Lecture 42)", "Metrics from one test split.",
      "Today (Lecture 43)", "Many splits; mean ± spread.",
      nt(`Lecture 42: accuracy ${f3(N.L42.acc)} from one split of 143 test patients.`,
         "Today we repeat the test on many different splits and look at all the scores.",
         "The metric stays the same: we change how the data is split.",
         "Formal name: cross-validation (rotate which part is the test set)."),
      "Why one split is not enough.");
    H.cards(S, "Why one split is not enough", [["Luck", "Easy or hard test rows."], ["Waste", "Test rows never train."],
      ["No spread", "One number, no error bar."]],
      nt("Luck: a split may put easy patients in the test set by chance.",
         "Waste: with a 75/25 split, a quarter of the data never helps training.",
         "No spread: one number cannot tell us how steady the model is.",
         "Cross-validation fixes all three: every row is tested once and trains the rest of the time."),
      "The idea in one picture.", { num: true, hot: 0 });
    H.picture(S, "5-43-definition.png", "569 patients in; five runs each test a different part; mean and spread out",
      nt("Definition with one input and one output. Input: all 569 patients.",
         "Method: 5-fold cross-validation. Cut the data into 5 parts. Each run tests on one part (red) and trains on the other four.",
         `Output: five scores, reported as mean ± standard deviation: ${f3(K.mean)} ± ${f3(K.std)}.`,
         "Every patient is tested exactly once."));
    H.outcomes(S, ["Run k-fold by hand", "Mean ± std of k scores."], ["Pick the right CV", "Stratified, LOO, nested."], "5.4", "CO5");
    H.unitMap(S, MAPT, 3,
      nt("Lecture 42 gave us the metrics.",
         "Today: a fair way to measure them, cross-validation.",
         "Lecture 44 uses cross-validation to tune settings; Lecture 45 uses it to choose between models.",
         "So today's idea is used in every lecture that follows."),
      "Today: fair testing.");
    H.picture(S, "5-43-one-split-luck.png", "50 random splits of the same data give accuracies from 0.748 to 0.881",
      nt("We split the same 569 real patients 50 different ways, 75% train and 25% test, and trained the same model each time.",
         `The test accuracy ranged from ${f3(L.splits.min)} to ${f3(L.splits.max)}. Same model, same data!`,
         `Our Lecture 42 split happened to give ${f3(N.L42.acc)}: the unluckiest of the 50.`,
         "So one split's score is partly luck. We need many tests."));
    H.cards(S, "k-fold cross-validation in three steps", [["Split", "Cut data into k parts."], ["Rotate", "Test 1, train k − 1."],
      ["Report", "Mean ± std of k scores."]],
      nt("k = number of parts (folds). Common choices: k = 5 or k = 10.",
         "Each fold is the test set once. So the model is trained k times.",
         "Report the mean of the k scores and their spread (standard deviation, std).",
         "Shuffle the rows before cutting, unless the order matters (for example time series)."),
      "By hand.", { num: true, hot: 1 });
    H.mathRows(S, "5-fold by hand: mean ± std", [
      ["5 scores", K.scores.map(f3).join("  ")],
      ["mean", `sum ÷ 5 = ${f3(K.scores.reduce((a, b) => a + b, 0))} ÷ 5 = ${f3(m)}`],
      ["std", "√( average of (score − mean)² )"],
      ["", `= ${f3(sd)}`],
      ["report", `${f3(m)} ± ${f3(sd)}`, 22, true]],
      nt("The five real fold scores of the 2-measurement screen on all 569 patients.",
         `Mean: add the five and divide by 5. Std (standard deviation) measures how far scores sit from the mean.`,
         "Here std divides by 5, as numpy does by default. Some books divide by 4; say which you use.",
         "A small std means the model is steady across folds."),
      "How to say it in one line.", { lw: 1.6, step: 0.64 });
    H.bigStat(S, "How to report a model's score", `${f3(K.mean)} ± ${f3(K.std)}`, "5-fold CV accuracy, 2-measurement screen",
      "Mean tells the level; ± tells how steady.",
      nt("This is how papers and reports state a score: mean ± standard deviation, with k given.",
         "Compare with the 50-split picture: one split could have said anything from 0.748 to 0.881.",
         "If two models' ranges overlap a lot, we cannot yet say one is better. Lecture 45 tests that properly.",
         "Next: making each fold fair."),
      "Make each fold fair.", B.NAVY);
    H.cards(S, "Stratified k-fold: keep the class mix", [["Whole data", `${cancerPos} of ${cancerN} malignant (${pct}%).`],
      ["Each fold", `About ${pct}% malignant too.`], ["Why", "Fair test parts."]],
      nt("Stratified means each fold keeps the same share of each class as the whole data.",
         `In the cancer data ${pct}% are malignant. Stratified 5-fold puts about ${pct}% malignant in every fold.`,
         "Without it, a fold could get very few malignant patients and its recall would be meaningless.",
         "For classification, StratifiedKFold is the safe default. cross_val_score already uses it for classifiers when cv is a number."),
      "Tiny data: leave one out.", { num: true, hot: 1 });
    H.mathRows(S, "Leave-one-out (LOO) on 150 iris flowers", [
      ["idea", "k = n: test on 1 row, train on the rest"],
      ["fits", `n = ${L.loo.fits} models trained`],
      ["wrong", `${L.loo.wrong} of 150 flowers`],
      ["accuracy", `${150 - L.loo.wrong} ÷ 150 = ${f3(L.loo.mean)}`, 20, true]],
      nt("Leave-one-out cross-validation: each fold holds exactly one row. n = number of rows.",
         "Good for very small data sets: every model trains on almost all rows.",
         "Cost: n fits. For 150 flowers that is fine; for a million rows it is far too slow.",
         "Model here: KNN with k = 5 neighbours (Lecture 15) on the real iris data."),
      "Tuning needs one more loop.", { lw: 1.6 });
    H.picture(S, "5-43-nested.png", "Nested CV: inner loop tunes, outer loop scores; 0.974 vs hopeful 0.982",
      nt("Preview of Lecture 44: when we pick settings (here SVM's C and γ) using CV, the best CV score is too hopeful.",
         "We chose the best of 16 settings by looking at those very scores. Some of the win is luck.",
         `Nested CV: an inner CV picks the setting; an outer CV scores that choice on data it never saw. Honest: ${f3(Nn.nested_mean)} ± ${f3(Nn.nested_std)}.`,
         `Cost: ${Nn.fits} fits. Use it when you must report an honest score after tuning.`));
    H.table(S, "Which cross-validation when?", [["Method", "Use it when", "Fits"],
      ["k-fold", "Most regression jobs", "k"], ["Stratified k-fold", "Any classification", "k"],
      ["Leave-one-out", "Very small data", "n"], ["Nested", "Tuning + honest score", "k × (settings × k + 1)"]],
      nt("k-fold: the everyday choice. k = 5 or 10.",
         "Stratified: keeps the class mix; use it for every classification problem.",
         "Leave-one-out: only for tiny data, because it needs n fits.",
         "Nested: when you tune and also need an honest final score."),
      "Now in Python.", { colW: [2.4, 3.8, 2.8] });
    H.codeSlide(S, "Plain vs stratified k-fold, in Python", PY.l43_cv,
      nt("KFold(3) without shuffling cuts the rows in stored order.",
         "The iris file is stored sorted: 50 setosa, then 50 versicolor, then 50 virginica.",
         "Output line 1: three zeros. Each test fold holds a flower the model never saw in training.",
         "StratifiedKFold with shuffle fixes it: about 0.95 in every fold."));
    H.picture(S, "5-43-iris-failure.png", "Plain 3-fold on sorted iris scores 0.0; stratified scores 0.96",
      nt("When it fails: plain k-fold on data stored in class order.",
         "Fold 1 tests on setosa only, but trains on versicolor and virginica only. It can never say setosa.",
         "Score 0.00 in every fold, though KNN is a good model for iris.",
         `Stratified 3-fold with shuffle: each test part holds about 17 of each flower; ${f3(L.iris_strat[0])} in every fold.`));
    { const W = V2.L43, z = W.plain_cnt.indexOf(0) + 1;
      H.picture(S, "5-43-fails-use-instead.png", `Rare cancer, plain 10-fold: malignant per fold ${W.plain_cnt.join(", ")}; stratified: ${W.strat_cnt[0]} in every fold`,
        nt(`It fails here → use this instead. Real breast cancer rows, but we keep only ${W.pos} malignant among ${W.n} patients, so cancer is rare.`,
           `Plain KFold, shuffled: the malignant patients land unevenly: ${W.plain_cnt.join(", ")}. Fold ${z} has none, so its recall cannot even be computed.`,
           `Over 20 different shuffles, ${W.zero_folds} of ${W.all_folds} plain folds had no malignant patient at all.`,
           `StratifiedKFold puts exactly ${W.strat_cnt[0]} malignant patients in every fold. With a rare class, always stratify.`)); }
    H.bridge(S, "Lecture 44: Hyperparameter tuning", "SVM has knobs C and γ. Cross-validation can score every setting. Which search finds the best one fastest?",
      nt("Today: cross-validation gives a fair score for one model with fixed settings.",
         "Next time we use it to choose settings: grid search, random search and Bayesian optimisation with Optuna.",
         "Nested CV from today will make sense again there.",
         "Homework: an SVM has C in {0.1, 1, 10} and γ in {0.01, 0.1}. With 5-fold CV, how many fits?"));
    H.threeThings(S, [["One split is luck", "Same model: 0.748 to 0.881."], ["k-fold", "Report mean ± std."],
      ["Pick the right CV", "Stratified, LOO, nested."]],
      nt("Ask three students to say one each.",
         "1: a single train/test split can be lucky or unlucky.",
         "2: k-fold tests every row once; report the mean and the spread of the k scores.",
         "3: stratified for classes, leave-one-out for tiny data, nested after tuning."));
    H.mcq(S, 1, "5-fold scores are 0.80, 0.90, 0.85, 0.85 and 0.85. What is the mean?", ["0.80", "0.90", "4.25", "0.85"], 3,
      nt("Answer: D. Sum = 4.25; 4.25 ÷ 5 = 0.85.",
         "A and B are the lowest and highest folds, not the mean.",
         "C forgets to divide by 5.",
         "Here std is about 0.03, so we report 0.85 ± 0.03."));
    H.mcq(S, 2, "Rows are stored sorted by class. Plain k-fold, no shuffle. What can go wrong?",
      ["Nothing changes", "A test fold holds a class never trained on", "Training becomes faster", "Every fold scores 1.0"], 1,
      nt("Answer: B. Like iris: each test fold held one flower the model never saw. Accuracy 0.",
         "A: the order matters a lot, as we saw.",
         "C: speed is not the problem.",
         "D: the opposite happened; every fold scored 0.0."));
    H.mcq(S, 3, "Leave-one-out on 150 rows needs how many model fits?", ["1", "5", "150", "149"], 2,
      nt("Answer: C. One fit per row: 150 fits.",
         "A is a single split, not LOO.",
         "B is 5-fold CV.",
         "D is the number of training rows in each fit, not the number of fits."));
    H.readMore(S, [["Main", BOOKS.esl + ", Sec. 7.10"], ["Practice", BOOKS.geron + ", Ch. 2"],
      ["Also", BOOKS.murphy + ", Sec. 1.4.8"]],
      `${DATA.cancer}. ${DATA.iris}.`,
      nt("ESL Section 7.10 is the classic on cross-validation, including the wrong and right way to do it.",
         "Géron Chapter 2 uses cross_val_score on a real project.",
         "Murphy Section 1.4.8 introduces model selection with cross-validation."));
  }));
}

// =====================================================================
// LECTURE 44: Hyperparameter tuning (ILO 5.5)
// =====================================================================
async function lecture44() {
  const L = N.L44, S = "Lecture 44 · Hyperparameter tuning", G = L.grid, R = L.random, O = L.optuna;
  assert(G.fits === G.C.length * G.gamma.length * 5 && L.big_grid.fits === 5000);
  const lazy = (v) => v.filter((x) => x < 0.7).length;
  const gLazy = lazy(G.heat.flat()), rLazy = lazy(R.score), oLazy = lazy(O.score);
  assert(PY.l44_optuna.out.includes(f3(O.best_score)));
  const g3 = (v) => Number(v).toPrecision(2);
  ALL.push(await H.build("lecture-44-hyperparameter-tuning", "Lecture 44: Hyperparameter tuning", () => {
    H.titleSlide(S, "Hyperparameter tuning: find the best knob settings", 44,
      nt("Last time cross-validation gave a fair score for one model.",
         "Today we use that fair score to choose a model's settings.",
         "Three searches: grid, random, and Bayesian optimisation with Optuna.",
         "Real data: Breast Cancer Wisconsin, all 30 measurements, an SVM with knobs C and γ."));
    H.hook(S, "The tea seller tunes by tasting", "2 knobs", "sugar and milk: taste, adjust, taste again",
      [["sugar"], ["milk"], ["taste test = CV", "hot"]],
      "Nobody guesses the perfect cup on the first try.",
      nt("Ask: how does your favourite tea stall get the taste just right?",
         "Two knobs: sugar and milk. The seller tries, tastes, adjusts.",
         "A model has knobs too. Cross-validation is our taste test.",
         "Today: smart ways to try settings without wasting cups."),
      "A model has knobs too.");
    H.trans(S, "From a fair score to the best settings", "Last time (Lecture 43)", "CV gives a fair score.",
      "Today (Lecture 44)", "Use that score to pick settings.",
      nt("Lecture 43: k-fold cross-validation scores one model with fixed settings, fairly.",
         "Today: repeat it for many settings and keep the best.",
         "Lecture 18's SVM has two knobs: C (how strict about mistakes) and γ (gamma, how far one point's influence reaches).",
         "We never use the test set for this. Only the training part, with CV."),
      "Why tune at all?");
    H.cards(S, "Why tune at all?", [["Defaults are guesses", "Not made for your data."], ["Settings matter", `Bad γ gives ${f3(L.waste.lazy)}.`],
      ["Fair choice", "Score each with CV."]],
      nt("Library defaults are reasonable guesses, not the best for every data set.",
         `A bad setting can ruin a good model: with γ = 1 the SVM just says 'benign' for everyone, ${f3(L.waste.lazy)} accuracy.`,
         "We must compare settings fairly: same folds, same metric, training data only.",
         "Formal name: hyperparameter tuning (also hyperparameter optimisation)."),
      "One picture.", { num: true, hot: 1 });
    H.picture(S, "5-44-definition.png", "SVM with knobs C and γ in; best setting C = 10, γ = 0.01 out",
      nt("Definition with one input and one output. Input: an SVM with two knobs, and 426 training patients.",
         "Method: try settings; score each one with 5-fold CV on the training patients.",
         `Output: the best setting, C = ${G.best.C}, γ = ${G.best.gamma}, CV accuracy ${f3(G.best_score)}.`,
         `Only then, once, the test set: ${f3(G.test)} on 143 patients kept aside.`));
    H.outcomes(S, ["Run grid and random search", "And count the fits."], ["Explain Bayesian search", "Optuna learns where to look."], "5.5", "CO5");
    H.unitMap(S, MAPT, 4,
      nt("Metrics (42) and cross-validation (43) are done.",
         "Today: tuning, which uses both.",
         "Lecture 45 chooses between whole models; Lecture 46 wraps everything in one pipeline.",
         "Keep asking: which data does each step see?"),
      "Today: choosing settings.");
    H.cards(S, "Parameters vs hyperparameters", [["Parameters", "Learned from data: weights, support vectors."],
      ["Hyperparameters", "Chosen by us: C, γ, k, depth."]],
      nt("Parameters are learned by fit(): the weights w of logistic regression, the support vectors of an SVM.",
         "Hyperparameters are set before fit(): SVM's C and γ, KNN's k, a tree's max_depth, the learning rate α.",
         "fit() cannot learn hyperparameters; we search for them from outside.",
         "Ask: is the number of trees in a random forest a parameter or a hyperparameter? (Hyperparameter.)"),
      "Search 1: try every combination.", { hot: 1 });
    H.picture(S, "5-44-grid-heatmap.png", "Grid search heatmap of 16 settings; best C = 10, γ = 0.01 at 0.981",
      nt("Grid search: list values for each knob and try every combination. Here 4 values of C × 4 values of γ.",
         "Each cell is the mean 5-fold CV accuracy on the 426 training patients.",
         `Best: C = ${G.best.C}, γ = ${G.best.gamma}, ${f3(G.best_score)} (red box). The γ = 1 column is useless: ${f3(L.waste.lazy)}.`,
         "Values go up in powers of 10: we do not know the scale, so we try a wide range first."));
    H.mathRows(S, "Grid search cost, by hand", [
      ["settings", `${G.C.length} values × ${G.gamma.length} values = ${G.C.length * G.gamma.length}`],
      ["fits", `${G.C.length * G.gamma.length} settings × 5 folds = ${G.fits}`],
      ["3 knobs", `10 × 10 × 10 = ${L.big_grid.combos.toLocaleString("en-IN")} settings`],
      ["fits", `${L.big_grid.combos.toLocaleString("en-IN")} × 5 = ${L.big_grid.fits.toLocaleString("en-IN")}`, 20, true]],
      nt("Cost of grid search = (values of knob 1) × (values of knob 2) × … × (number of folds).",
         `Our grid: ${G.fits} fits, a few seconds.`,
         "Add a third knob with 10 values each and the grid has 1,000 settings: 5,000 fits.",
         "The cost multiplies with every knob. Formal name: the curse of dimensionality, again (Lecture 24)."),
      "Search 2: pick at random.", { lw: 1.6 });
    H.cards(S, "Random search: same budget, more variety", [["Pick at random", "From each knob's range."],
      ["Fixed budget", "You choose: 16 tries."], ["Log scale", "0.01 to 1,000 evenly."]],
      nt("Random search: draw each knob's value at random from a range, for a fixed number of tries.",
         "With 16 tries it sees 16 different values of each knob, not 4. Bergstra and Bengio (2012) showed this often wins.",
         "Log scale: values like 0.01, 0.1, 1, 10 are equally likely, because what matters is the power of 10.",
         "Weakness: it never learns from earlier tries. Try 16 is as blind as try 1."),
      "Search 3: learn.", { num: true, hot: 0 });
    H.cards(S, "Bayesian optimisation with Optuna", [["Explore", "First tries at random."], ["Learn", "Model where good scores sit."],
      ["Exploit", "Try the most promising next."]],
      nt("Bayesian optimisation: keep a simple model of 'setting → score' built from the tries so far.",
         "Use that model to pick the next setting most likely to beat the best so far. Then update the model.",
         "Optuna is a Python library that does this; its default method is called TPE (tree-structured Parzen estimator).",
         "Here Optuna starts with 10 random tries, then chooses 6 by itself."),
      "All three, same budget.", { num: true, hot: 2 });
    H.picture(S, "5-44-three-searches.png", "Grid, random and Optuna tries in C-γ space; Optuna wastes none of its last six",
      nt("Each dot is one try, placed by its C (across) and γ (up), both on a log scale.",
         "Red = wasted try (0.627, the 'everyone benign' answer). Diamonds = tries 11 to 16.",
         `Random's last six: ${L.waste.random_last6} wasted. Optuna's last six: ${L.waste.optuna_last6} wasted; it moved to small γ where scores are good.`,
         "Same seed: Optuna's first 10 tries equal random search's first 10. Only the choosing differs."));
    H.table(S, "Same budget, 16 tries each", [["Search", "Best CV", "Wasted tries", "Final test"],
      ["Grid", f3(G.best_score), `${gLazy} of 16`, f3(G.test)], ["Random", f3(R.best_score), `${rLazy} of 16`, f3(R.test)],
      ["Optuna", f3(O.best_score), `${oLazy} of 16`, f3(O.test)]],
      nt("All three find good settings on this data: best CV between 0.979 and 0.981.",
         "Optuna wastes the fewest tries, because it learns from the earlier ones.",
         "Final test numbers come from 143 patients kept aside; differences of 0.02 are 3 patients, so do not over-read them.",
         "On big problems with many knobs and slow fits, wasting fewer tries saves hours."),
      "How much did tuning gain?", { colW: [2.2, 2.0, 2.6, 2.2] });
    H.bigStat(S, "Tuning gives a little, not magic", `${f3(L.default.cv)} → ${f3(G.best_score)}`, "default SVM vs tuned SVM, 5-fold CV",
      "Good features and a sound model matter more.",
      nt(`The default SVM (C = 1, γ = 'scale') already scores ${f3(L.default.cv)} on 5-fold CV.`,
         `Tuning lifts it to ${f3(G.best_score)}: about one more patient right in two hundred.`,
         "Tuning matters most when defaults are badly wrong, like γ = 1 here.",
         "So tune, but first get the data, the features and the model type right."),
      "Now Optuna in Python.", B.NAVY);
    H.codeSlide(S, "Bayesian optimisation with Optuna, in Python", PY.l44_optuna,
      nt("objective(trial) is one try: Optuna suggests C and γ on a log scale, we return the 5-fold CV accuracy.",
         "direction='maximize' because higher accuracy is better. TPESampler(seed=0) makes the run repeatable.",
         `Output: best C ≈ ${g3(O.best.C)}, γ ≈ ${g3(O.best.gamma)}, CV ${f3(O.best_score)}. A different corner from grid's C = 10, γ = 0.01.`,
         "Large C with small γ, and moderate C with moderate γ, both give a smooth boundary: two good answers."));
    { const W = V2.L44, G = W.grid, Rn = W.random, O = W.optuna;
      assert(W.fits === W.settings * 5 && W.values.reduce((x, y) => x * y, 1) === W.settings);
      H.picture(S, "5-44-fails-use-instead.png", `Grid: ${G.tries} settings in ${G.sec} s, CV ${f3(G.cv)}; random: 40 in ${Rn.sec} s, CV ${f3(Rn.cv)}; Optuna: 40 in ${O.sec} s, CV ${f3(O.cv)}`,
        nt(`It fails here → use this instead. A decision tree with 4 knobs on real breast cancer data: ${W.values.join(" × ")} = ${W.settings} settings, ${W.fits.toLocaleString("en-IN")} fits with 5-fold CV.`,
           `Grid search took ${G.sec} s on our computer for a best CV score of ${f3(G.cv)}. Random search (40 settings) took ${Rn.sec} s for ${f3(Rn.cv)}; Optuna (40 trials) ${O.sec} s for ${f3(O.cv)}.`,
           `Almost the same score in about one twentieth of the time. Final test scores: grid ${f3(G.test)}, random ${f3(Rn.test)}, Optuna ${f3(O.test)}: the small CV gap is noise.`,
           "A second failure: tuning on the test set. Then the test score is no longer honest (nested CV, Lecture 43).")); }
    H.cards(S, "Three rules for tuning", [["Training part only", "Tune with CV inside it."], ["Test once", "At the very end."],
      ["Log scale", "For C, γ, α."]],
      nt("Rule 1: tune with cross-validation on the training part only.",
         "Rule 2: open the test set once, after all choices are made.",
         "Rule 3: search knobs like C, γ and the learning rate α on a log scale.",
         "Lecture 46 builds these rules into one pipeline so they cannot be forgotten."),
      null, { num: true, hot: 1 });
    H.bridge(S, "Lecture 45: Model selection", "Tuning picked settings for one model. How do we choose between an SVM, a tree and Naive Bayes, and know the win is real?",
      nt("Today we tuned one model's knobs.",
         "Next time: compare different models with learning curves and validation curves.",
         "Then two tests that tell whether a win is real or luck: the paired t-test and McNemar's test.",
         "Homework: draw what you expect training and validation accuracy to do as a tree gets deeper."));
    H.threeThings(S, [["Hyperparameters", "Chosen, not learned."], ["Grid vs random", "Every combo vs random tries."],
      ["Optuna", "Learns where to look."]],
      nt("Ask three students to say one each.",
         "1: hyperparameters like C and γ are set before training; we search for them with CV.",
         "2: grid tries every combination (cost multiplies); random uses a fixed budget with more variety.",
         "3: Bayesian optimisation (Optuna) uses earlier tries to choose the next."));
    H.mcq(S, 1, "Grid search: C has 3 values, γ has 4 values, with 5-fold CV. How many fits?", ["12", "60", "17", "35"], 1,
      nt("Answer: B. 3 × 4 = 12 settings, × 5 folds = 60 fits.",
         "A forgets the folds.",
         "C adds instead of multiplying (12 + 5).",
         "D adds the knob values (3 + 4) and multiplies by 5."));
    H.mcq(S, 2, "Which of these is a hyperparameter of an SVM?", ["C", "The support vectors", "The learned weights", "The training rows"], 0,
      nt("Answer: A. C is chosen before training.",
         "B and C are learned by fit(): they are parameters.",
         "D is the data, not a setting.",
         "Other hyperparameters: γ, KNN's k, a tree's max_depth."));
    H.mcq(S, 3, "What does Optuna do that random search does not?",
      ["Tries every combination", "Skips cross-validation", "Tunes on the test set", "Uses past tries to pick the next"], 3,
      nt("Answer: D. Bayesian optimisation learns from earlier tries where good settings are.",
         "A is grid search.",
         "B: our objective still used 5-fold CV.",
         "C is a mistake in any search."));
    H.readMore(S, [["Main", BOOKS.geron + ", Ch. 2"], ["Paper", "Bergstra & Bengio, Random search, JMLR 2012"],
      ["Paper", "Akiba et al., Optuna, KDD 2019"]],
      `${DATA.cancer}.`,
      nt("Géron Chapter 2, 'Fine-tune your model', uses GridSearchCV and RandomizedSearchCV on a real project.",
         "Bergstra and Bengio explain why random search beats grid search when only a few knobs matter.",
         "Akiba et al. describe Optuna, the library used today."));
  }));
}

// =====================================================================
// LECTURE 45: Model selection (ILO 5.6)
// =====================================================================
async function lecture45() {
  const L = N.L45, S = "Lecture 45 · Model selection", T = L.ttest, M = L.mcnemar, V = L.vc;
  const dm = T.d.reduce((a, b) => a + b, 0) / 5, s = Math.sqrt(T.d.reduce((a, b) => a + (b - dm) ** 2, 0) / 4), t = dm / (s / Math.sqrt(5));
  near(dm, T.dmean, 1e-4); near(s, T.dsd, 1e-4); near(t, T.t, 0.006);
  const chi = (Math.abs(M.only_a - M.only_b) - 1) ** 2 / (M.only_a + M.only_b);
  near(chi, M.chi2, 0.005);
  assert(PY.l45_mcnemar.out.includes(f3(M.p)));
  ALL.push(await H.build("lecture-45-model-selection", "Lecture 45: Model selection", () => {
    H.titleSlide(S, "Model selection: choose with evidence", 45,
      nt("We can score a model fairly (Lectures 42, 43) and tune it (Lecture 44).",
         "Today: choose between different models, and check that a win is real, not luck.",
         "Tools: learning curves, validation curves, the paired t-test and McNemar's test.",
         "Real data: digits and Breast Cancer Wisconsin."));
    H.hook(S, "Train or bus to Howrah?", "same 5 days", "time both routes on the same days",
      [["route A: local train"], ["route B: bus"], ["compare day by day", "hot"]],
      "Compare on the same days, or the weather decides.",
      nt("Ask: who comes to college from Bandel, Chinsurah or Howrah side? Train or bus?",
         "To compare routes fairly, time both on the same days. A rainy day slows both.",
         "If the train wins on every one of 5 days, that is strong evidence. If it wins once by a minute, maybe luck.",
         "Comparing models works the same way: same folds, same patients, and a test for luck."),
      "Models need the same fair race.");
    H.trans(S, "From tuning one model to choosing among models", "Last time (Lecture 44)", "Best settings for one model.",
      "Today (Lecture 45)", "Pick between different models.",
      nt("Lecture 44: Optuna and grid search found good C and γ for one SVM.",
         "Today the candidates are different models: SVM, Naive Bayes, a decision tree, logistic regression.",
         "Two questions: is a model too simple or too complex? Is model A really better than model B?",
         "Curves answer the first. Statistical tests answer the second."),
      "Three questions to ask.");
    H.cards(S, "Three questions before choosing", [["Too simple?", "Learning curves tell."], ["Too complex?", "Validation curves tell."],
      ["Really better?", "A paired test tells."]],
      nt("Too simple: the model cannot fit even the training data (underfitting, Lecture 5).",
         "Too complex: the model memorises the training data (overfitting).",
         "Really better: a higher score might be luck of the split. A statistical test checks.",
         "Formal name: model selection, choosing one model from several candidates using evidence."),
      "One picture.", { num: true, hot: 2 });
    H.picture(S, "5-45-definition.png", "Three trained candidates in; compare with curves and a fair test; choose the SVM",
      nt("Definition with one input and one output. Input: three candidate models trained on the real digits.",
         "Method: compare with learning curves and a fair test on the same folds.",
         `Output: choose the SVM: validation ${f3(L.lc.val[L.lc.val.length - 1])}, and its training and validation curves sit close together.`,
         "Model selection: pick the model with the best evidence, not the best single lucky number."));
    H.outcomes(S, ["Read learning curves", "Too simple or memorising?"], ["Test if A beats B", "Paired t-test, McNemar."], "5.6", "CO5");
    H.unitMap(S, MAPT, 5,
      nt("Metrics, cross-validation and tuning are done.",
         "Today: choosing between models with evidence.",
         "Next and last: one pipeline for everything, and the whole-course wrap-up.",
         "Today's tests reuse the cross-validation folds from Lecture 43."),
      "Today: choose, with evidence.");
    H.picture(S, "5-45-learning-curves.png", "Learning curves of SVM, Naive Bayes and an unlimited tree on real digits",
      nt("Learning curve: training and validation accuracy as the training set grows. Real digits, 5-fold CV.",
         `SVM: both curves high and close; validation reaches ${f3(L.lc.val[L.lc.val.length - 1])}.`,
         `Naive Bayes: both stop near ${f3(L.lc_nb.val[L.lc_nb.val.length - 1])}: too simple. More data will not help much.`,
         `Unlimited tree: training 1.000, validation ${f3(L.lc_tree.val[L.lc_tree.val.length - 1])}: memorising. More data helps slowly.`));
    H.cards(S, "Reading a learning curve", [["Big gap", "Memorising: more data."], ["Both low", "Too simple: richer model."],
      ["Close and high", "Good: stop here."]],
      nt("Big gap between training and validation: overfitting (memorising). Get more data or limit the model.",
         "Both low and flat: underfitting (too simple). Use a richer model or better features.",
         "Both high and close: the model is right for the data.",
         "This is the bias-variance idea of Lecture 32, seen in a picture."),
      "Now one knob at a time.", { num: true, hot: 0 });
    H.picture(S, "5-45-validation-curve.png", "Validation curve of tree depth: best depth 5, deeper trees memorise",
      nt("Validation curve: score against ONE hyperparameter, here the tree's max_depth, on the real cancer data.",
         "Training accuracy climbs to 1.000 as the tree grows: it memorises.",
         `Validation peaks at depth ${V.best_depth} (${f3(V.val[V.depth.indexOf(V.best_depth)])}) and then stays flat or falls.`,
         "Choose the depth where validation is highest, and prefer the simpler model when scores tie."));
    H.cards(S, "Learning curve vs validation curve", [["Learning curve", "Across: training size."], ["Validation curve", "Across: one knob's value."]],
      nt("Both curves show training and validation scores. They differ only in what goes across.",
         "Learning curve: more and more training rows. Tells too simple vs memorising, and whether more data helps.",
         "Validation curve: one hyperparameter's values. Tells where that knob is best.",
         "Next: is a win between two models real?"),
      "Is A really better than B?", { hot: 1 });
    H.picture(S, "5-45-paired-t.png", "Logistic regression beats a depth-3 tree on all 5 folds; t = 4.20, p = 0.014",
      nt("Two models on the SAME 5 folds of the real cancer data: A = logistic regression, B = decision tree of depth 3.",
         "A wins on every fold. The gaps d are 0.061, 0.018, 0.052, 0.079, 0.026.",
         "Paired means we compare fold by fold, like timing train and bus on the same day.",
         `t = ${f2(T.t)} is bigger than the 5% line ${f2(T.tcrit)}, so p = ${f3(T.p)}: the win is unlikely to be luck.`));
    H.mathRows(S, "Paired t-test, by hand", [
      ["gaps d", T.d.map(f3).join("  ")],
      ["mean d", `sum ÷ 5 = ${f4(dm)}`],
      ["spread s", `√( Σ(d − mean)² ÷ 4 ) = ${f4(s)}`],
      ["t", `${f4(dm)} ÷ (${f4(s)} ÷ √5) = ${f2(t)}`],
      ["decide", `${f2(t)} > ${f2(T.tcrit)}: A is better`, 20, true]],
      nt("d = A's fold score − B's fold score. s = the spread of d; here we divide by 4 (= 5 − 1, called degrees of freedom).",
         "t = mean ÷ (s ÷ √k), with k = 5 folds. A large t means the gaps are big and steady.",
         `The 5% line for 4 degrees of freedom is ${f2(T.tcrit)} (from a t-table). ${f2(t)} is beyond it.`,
         "Note: CV folds share training rows, so this test is a little too hopeful. Dietterich (1998) discusses this."),
      "A test on one test set.", { lw: 1.6, step: 0.64, fs: 18 });
    H.picture(S, "5-45-mcnemar.png", "McNemar table: 136 both right, 5 only A, 1 only B; chi-square 1.50 below 3.84",
      nt(`McNemar's test uses one test set (${M.n} patients) and counts where the two models disagree.`,
         `Both right: ${M.both}. Only A right: ${M.only_a}. Only B right: ${M.only_b}. Both wrong: ${M.none}.`,
         "Only the disagreements matter: if the models were equal, 'only A' and 'only B' would be about the same size.",
         `5 against 1 looks like a win, but 6 patients is too few to be sure: p = ${f3(M.p)}.`));
    H.mathRows(S, "McNemar's test, by hand", [
      ["b, c", `only A right b = ${M.only_a};  only B right c = ${M.only_b}`],
      ["χ²", `(|b − c| − 1)² ÷ (b + c)`],
      ["", `(|${M.only_a} − ${M.only_b}| − 1)² ÷ ${M.only_a + M.only_b} = ${f2(chi)}`],
      ["decide", `${f2(chi)} < ${f2(M.crit)}: no proven difference`, 20, true]],
      nt("χ² (chi-square) measures how uneven b and c are. The −1 is a small correction for small counts.",
         `(|5 − 1| − 1)² = 9; 9 ÷ 6 = ${f2(chi)}.`,
         `The 5% line for χ² with 1 degree of freedom is ${f2(M.crit)}. Our ${f2(chi)} is below it, so p = ${f3(M.p)}.`,
         "We cannot say A is better on this test set. We need more disagreements, so more test patients."),
      "In Python.", { lw: 1.6 });
    H.codeSlide(S, "McNemar's test in Python", PY.l45_mcnemar,
      nt("ok_a and ok_b mark, patient by patient, whether each model was right.",
         "The list comprehension builds the 2 × 2 table: both right, only A, only B, both wrong.",
         "mcnemar(..., exact=False, correction=True) uses the same formula as our hand working, with the −1.",
         `Output: b = ${M.only_a}, c = ${M.only_b}, p = ${f3(M.p)}. Same as by hand.`));
    { const W = V2.L45;
      H.picture(S, "5-45-fails-use-instead.png", `Over ${W.splits} single splits KNN 'wins' ${W.a_wins} times, the forest ${W.b_wins}; 10-fold paired t-test p = ${f3(W.p)}`,
        nt(`It fails here → use this instead. KNN against a random forest on real breast cancer data, ${W.splits} different random 75/25 splits.`,
           `On one split, the 'winner' depends on luck: KNN wins ${W.a_wins} times, the forest ${W.b_wins} times, ${W.ties} ties.`,
           `Use instead: 10-fold CV on the same folds for both (KNN ${f3(W.cv_a)}, forest ${f3(W.cv_b)}) and a paired t-test: t = ${f2(W.t)}, p = ${f3(W.p)}.`,
           "p is above 0.05, so there is no real difference. Choose the simpler or faster model, and say so honestly.")); }
    H.bigStat(S, "When it fails: too few disagreements", `${M.only_a + M.only_b} patients`, `decide the whole McNemar test (of ${M.n})`,
      `Folds: p = ${f3(T.p)}. Test set: p = ${f3(M.p)}.`,
      nt("When it fails: a test can only see what the data shows. Here the two models disagree on just 6 test patients.",
         `The paired t-test over 5 folds (all 569 patients) says A is better (p = ${f3(T.p)}). McNemar on 143 patients cannot tell (p = ${f3(M.p)}).`,
         "Both are honest. 'No proven difference' is not 'no difference'; it means not enough evidence.",
         "Fix: more test data, or repeated cross-validation. Report the test you used and its p-value."),
      "Report the test and its p.");
    H.bridge(S, "Lecture 46: End-to-end pipeline and course wrap-up", "Scale, metrics, CV, tuning, choice: how do we join them so no step leaks?",
      nt("Today: choose models with curves, and check wins with paired tests.",
         "Last lecture: one scikit-learn Pipeline that holds every step, so nothing leaks from the test set.",
         "Then the whole course on one page, and how to revise.",
         "Homework: list every step from raw data to a final test score."));
    H.threeThings(S, [["Learning curve", "Gap or both low?"], ["Validation curve", "Best value of one knob."],
      ["Paired tests", "Same folds or same patients."]],
      nt("Ask three students to say one each.",
         "1: a big gap means memorising; both low means too simple.",
         "2: a validation curve finds the best value of one hyperparameter.",
         "3: compare models on the same folds (paired t-test) or the same test patients (McNemar)."));
    H.mcq(S, 1, "Training accuracy 1.00, validation 0.85, and the gap stays big. What is wrong?",
      ["Too simple", "Nothing, it is perfect", "Memorising (overfitting)", "Wrong metric"], 2,
      nt("Answer: C. A big gap between training and validation means the model memorises.",
         "A: a too-simple model has both scores low and close.",
         "B: a perfect model would also score high on validation.",
         "D: the metric is fine; the model is the problem."));
    H.mcq(S, 2, "Why use a PAIRED t-test to compare two models?",
      ["It needs fewer models", "It ignores the folds", "It uses the test set twice", "Both are scored on the same folds"], 3,
      nt("Answer: D. Pairing compares fold by fold, so a hard fold is hard for both.",
         "A: it compares exactly two models, like any two-sample test.",
         "B: the opposite; the folds are the pairs.",
         "C: the test set is never used twice for a fair test."));
    H.mcq(S, 3, "McNemar's test looks only at the patients where…",
      ["exactly one model is right", "both models are right", "both models are wrong", "the score is near 0.5"], 0,
      nt("Answer: A. Only disagreements (b and c) enter the formula.",
         "B and C: agreements say nothing about which model is better.",
         "D: McNemar uses right/wrong answers, not scores.",
         `Here b + c = ${M.only_a + M.only_b}.`));
    H.readMore(S, [["Main", BOOKS.mitchell + ", Ch. 5"], ["Practice", BOOKS.geron + ", Ch. 4"],
      ["Paper", "Dietterich, Statistical tests for comparing classifiers, Neural Computation 1998"]],
      `${DATA.digits}. ${DATA.cancer}.`,
      nt("Mitchell Chapter 5 explains confidence in accuracy and comparing two learning methods (paired t-test).",
         "Géron Chapter 4 shows learning curves for under- and overfitting.",
         "Dietterich (1998) compares McNemar's test and the paired t-test and warns about their limits."));
  }));
}

// =====================================================================
// LECTURE 46: End-to-end pipeline and course wrap-up (ILO 5.7)
// =====================================================================
async function lecture46() {
  const L = N.L46, S = "Lecture 46 · Pipeline and wrap-up", E = L.e2e, K = L.leak;
  assert(PY.l46_pipeline.out.includes(f3(E.test)) && PY.l46_pipeline.out.includes(f3(E.cv)));
  ALL.push(await H.build("lecture-46-pipeline-and-course-wrap-up", "Lecture 46: Pipeline and course wrap-up", () => {
    H.titleSlide(S, "End-to-end pipeline, and the whole course", 46,
      nt("The last lecture of the course.",
         "First half: one scikit-learn Pipeline that joins scaling, the model, tuning and testing, with no leakage.",
         "Second half: the whole course on one page, and how to revise for the exam.",
         "Real data: Breast Cancer Wisconsin, all 30 measurements."));
    H.hook(S, "One tap, a whole chain", "1 tap", "order on Swiggy: kitchen, packing, rider, your door",
      [["kitchen"], ["rider"], ["your door", "hot"]],
      "The same steps, in the same order, every time.",
      nt("Ask: what happens after you tap 'Place order'?",
         "The kitchen cooks, someone packs, a rider picks up, it reaches your door. Same order, every time.",
         "Nobody skips packing, and nobody sends the rider before the food is ready.",
         "A machine learning pipeline is the same: fixed steps, fixed order, one button."),
      "A model needs a chain too.");
    H.trans(S, "From choosing a model to shipping it", "Last time (Lecture 45)", "Choose a model with evidence.",
      "Today (Lecture 46)", "Join all steps into one object.",
      nt("Lecture 45: curves and tests helped us choose a model.",
         "But a model needs steps around it: scaling before, tuning around, testing after.",
         "If we do these by hand, one wrong order leaks test data into training.",
         "Today: scikit-learn's Pipeline does them in order, every time."),
      "Why a pipeline?");
    H.cards(S, "Why a pipeline?", [["No forgotten step", "Same steps every time."], ["No leakage", "Refit inside each fold."],
      ["One object", "Fit, tune, save, predict."]],
      nt("No forgotten step: new data goes through exactly the same scaling as training data.",
         "No leakage: during cross-validation the scaler is refitted on each training part only.",
         "One object: you can tune it, save it, load it and call predict on it.",
         "Formal name: Pipeline (a chain of transformers ending in a model)."),
      "One picture.", { num: true, hot: 1 });
    H.picture(S, "5-46-definition.png", "One patient's 30 raw measurements in; Pipeline scales then classifies; label out",
      nt("Definition with one input and one output. Input: one patient's 30 raw measurements.",
         "Method: a Pipeline with two steps: StandardScaler, then an SVM.",
         `Output: 'malignant' or 'benign'. On the 114 locked-away test patients the pipeline scores ${f3(E.test)}.`,
         "End-to-end means from raw input to final answer, with every step inside."));
    H.outcomes(S, ["Build a Pipeline", "Scale, model, tune, test."], ["Avoid data leakage", "Keep test rows out."], "5.7", "CO5");
    H.unitMap(S, MAPT, 6,
      nt("The last stop of Unit 5, and of the course.",
         "Every Unit 5 idea appears today: metrics, cross-validation, tuning, selection.",
         "Online and distributed learning appear at the end of a project: deploy and keep learning.",
         "Then the whole course on one page."),
      "Today: everything in one chain.");
    H.picture(S, "5-46-pipeline-flow.png", "fit learns each step from training rows; predict reuses the learned values",
      nt("pipe.fit: the scaler learns each column's mean and spread from the training rows, scales them, and the SVM trains.",
         "pipe.predict: the scaler REUSES the training mean and spread on the new row. It never learns from new rows.",
         "Inside GridSearchCV, this whole chain is refitted for every fold and every setting.",
         "So the validation part of each fold never touches the scaler. That is the point."));
    H.mathRows(S, "The pipeline in three key lines", [
      ["build", 'pipe = Pipeline([("scale", StandardScaler()), ("model", SVC())])', 14],
      ["knobs", 'grid = {"model__C": [0.1, 1, 10], "model__gamma": [...]}', 15],
      ["tune", "search = GridSearchCV(pipe, grid, cv=5).fit(X_tr, y_tr)", 15],
      ["test once", "search.score(X_te, y_te)", 18, true]],
      nt("Each step has a name: 'scale' and 'model'.",
         "To tune a step's knob, write step name + two underscores + knob: model__C means C of the step called model.",
         "GridSearchCV treats the whole pipeline as one model, so every fold refits the scaler too.",
         "score on the test set is the last line, run once."),
      "The full run in Python.", { lw: 1.4, step: 0.68 });
    H.codeSlide(S, "Scale, tune and test in one pipeline, in Python", PY.l46_pipeline,
      nt(`80/20 split: ${E.n_train} patients for training and tuning, ${E.n_test} locked away.`,
         "GridSearchCV tries 3 × 3 = 9 settings with stratified 5-fold CV: 45 fits, each with its own scaler.",
         `Best: C = ${E.best.C}, γ = ${E.best.gamma}. CV ${f3(E.cv)}; final test ${f3(E.test)}.`,
         "The test score is close to the CV score: a sign that nothing leaked."));
    H.cards(S, "Three ways data leaks", [["Scale before split", "Test rows shape the mean."], ["Select on all rows", "Test rows pick columns."],
      ["Tune on test", "No longer unseen."]],
      nt("Data leakage: information from the test rows sneaks into training. The score then looks better than the truth.",
         "1: fitting the scaler on all rows lets test rows shift the mean and spread.",
         "2: choosing 'best' columns using all rows lets test rows choose the features.",
         "3: trying settings on the test set turns it into training data."),
      null, { num: true, hot: 1 });
    H.picture(S, "5-46-leakage.png", "On random numbers, leaky selection claims 0.87; the honest pipeline gives 0.50",
      nt(`When it fails: we made ${K.rows} rows of ${K.cols.toLocaleString("en-IN")} PURE RANDOM numbers with random labels. There is nothing to learn.`,
         `Leaky: choose the ${K.k} columns most linked to the labels using ALL rows, then cross-validate. Claimed accuracy ${f2(K.leak)}.`,
         `Honest: put the selection inside the pipeline, so each fold chooses from its own training rows. Accuracy ${f2(K.safe)}: a coin toss.`,
         "ESL Section 7.10.2 calls this 'the wrong and the right way to do cross-validation'."));
    H.bigStat(S, "The test set, opened once", f3(E.test), `final test accuracy, ${E.n_test} patients never seen before`,
      `CV said ${f3(E.cv)}; the test agrees.`,
      nt("The test set was locked away at the very start and used once, at the very end.",
         `CV on the training part said ${f3(E.cv)}. The test says ${f3(E.test)}. Close: the workflow is honest.`,
         "If the test score had been far below CV, we would suspect leakage or overfitting to the folds.",
         "Now step back: where does this pipeline sit in the whole course?"),
      "The whole project, step by step.", B.NAVY);
    H.picture(S, "5-46-project-steps.png", "A real project: question, data, pipeline, tune, choose, test once, deploy",
      nt("A real project in seven steps, each with the lectures to revise.",
         "Question and data types: Lectures 1 to 4. Split and first classifier: Lectures 5 and 8.",
         "Pipeline (46), tuning with CV (43, 44), choosing (45), testing once with the right metric (42).",
         "After deployment, keep learning and watch for drift (40); share the work if it is big (41)."));
    H.picture(S, "5-46-course-map.png", "The whole course: five units on the chain data, learn, predict or group, check, scale",
      nt("The nutshell slide of Lecture 1 promised this chain: data, learn a model, predict or group, check, scale.",
         "Unit 1 set up the words. Unit 2 learned with labels. Unit 3 grouped, shrank and combined models.",
         "Unit 4 gave the theory, time series and neural networks. Unit 5 checked models and scaled them.",
         "Ask: which unit would you open for a question on ROC-AUC? On PCA? On backpropagation?"));
    { const B20 = U2B.v2 && U2B.v2.L20; assert(B20 && B20.few && B20.grid, "Lecture 20 experiments missing in numbers_b.json");
      const few = B20.few[0], iK = B20.models.indexOf("KNN"), iT = B20.models.findIndex((m) => m.startsWith("Tree")), dN = B20.datasets.indexOf("iris + 200 random");
      assert(iK >= 0 && iT >= 0 && dN >= 0);
      const G = B20.grid[dN], u = U3V;
      H.picture(S, "5-46-which-model-map.png", "Which model first for a label, when it fails, and what to switch to",
        nt("The whole course in one decision page, for a LABEL (classification). Read each row left to right.",
           "If your data is like this, try this model first. It fails when this happens; then switch to that model.",
           "Every red 'fails when' was shown with a real experiment in the lecture named on the row (Lecture 20 has the comparison of all of them).",
           "It is a starting guide, not a law. Always check the choice with cross-validation (Lecture 43) and learning curves (Lecture 45)."));
      H.picture(S, "5-46-which-model-map-2.png", "Which model first for a number, for groups and for too many columns, and what to switch to",
        nt("The same idea for the other jobs: a NUMBER (regression), GROUPS (clustering) and FEWER COLUMNS.",
           "Linear regression first; if the shape is curved, a tree or a forest. For values over time, ARIMA; if the series is not stationary, difference it first.",
           "K-Means for round groups and many rows; single linkage for bent groups; hierarchical only up to a few thousand rows.",
           "PCA (scaled) for many columns; if the data is curved or the label hides in a small spread, select columns instead."));
      H.table(S, "It fails here → this wins: the evidence", [["It fails here", "Use this instead", "Accuracy", "Lecture"],
        [`Logistic, ${few.n} rows`, "Naive Bayes", `${f3(few.lr)} → ${f3(few.nb)}`, "20"],
        ["KNN + 200 junk columns", "Decision tree", `${f3(G[iK])} → ${f3(G[iT])}`, "20"],
        ["One deep tree", "Bagging", `${f3(u.L27.tree_mean)} → ${f3(u.L27.bag_mean)}`, "27"],
        ["Bagging (alike trees)", "Random forest", `${f3(u.L28.bag_mean)} → ${f3(u.L28.rf_mean)}`, "28"],
        ["Bagging stumps", "AdaBoost", `${f3(u.L29.clean.bag)} → ${f3(u.L29.clean.ada)}`, "29"],
        ["Boosting, noisy labels", "Random forest", `${f3(u.L29.noisy.gb)} → ${f3(u.L29.noisy.rf)}`, "29"],
        ["K-Means, bent moons", "Single linkage", `${f3(u.L22.km_acc)} → ${f3(u.L22.sl_acc)}`, "22"],
        ["PCA loses the label", "Select columns", `${f3(u.L26.pca1)} → ${f3(u.L26.sel1)}`, "26"]],
        nt("Every row is a real experiment run for this course; open the lecture to see the picture.",
           `Lecture 20: with only ${few.n} training digits, Naive Bayes beats logistic regression; with 200 junk columns on iris, KNN falls and a tree holds.`,
           "Lectures 27 to 29: bagging cuts variance, a forest cuts it more, boosting cuts bias but chases noisy labels.",
           "Lectures 22 and 26: K-Means fails on bent shapes; PCA can throw away the label. The moons and the PCA case use synthetic data."),
        null, { colW: [3.0, 2.4, 2.4, 1.2], rowH: 0.38, fs: 14, y: 1.15 });
      H.picture(S, "5-46-loss-error-metric.png", "Loss, error and metric: what each means, with numbers from Lecture 42",
        nt("Three words students mix up. LOSS is what the model minimises while training: MSE, log loss, hinge.",
           `ERROR counts how often (or how much) the answer is wrong: on Lecture 42's screen, test error ${f3(V2.L42.thr["0.5"].error)}.`,
           `METRIC is what we report and choose by: accuracy, precision, recall (${f3(N.L42.rec)} here), F1, ROC-AUC; RMSE or R² for numbers.`,
           `Same model, three numbers: log loss ${f3(V2.L42.logloss)}, error ${f3(V2.L42.thr["0.5"].error)}, recall ${f3(N.L42.rec)}. Train on a loss; report the metric that fits the cost of a mistake.`));
      H.picture(S, "5-46-bias-variance-recap.png", `Bias–variance recap on a real validation curve: best tree depth ${N.L45.vc.best_depth}`,
        nt("One page for bias and variance. The curve is Lecture 45's real validation curve: tree depth on breast cancer data.",
           "Left zone, too simple: training and validation scores are both low. That is high bias (underfit).",
           `Right zone, too complex: training is 1.00 but validation drops. That is high variance (overfit). Best depth here: ${N.L45.vc.best_depth}.`,
           "Fixes: high bias → richer model or boosting; high variance → more data, bagging or a forest, L1/L2, pruning, dropout. Test error = bias² + variance + noise (Lecture 32).")); }
    H.table(S, "Unit 5 in one table", [["Lecture", "Big idea"],
      ["40 Online", "Learn batch by batch; watch for drift."], ["41 Distributed", "Split data or model; send sums and counts."],
      ["42 Metrics", "Precision, recall, F1, ROC-AUC."], ["43 Cross-validation", "Mean ± std over k folds."],
      ["44 Tuning", "Grid, random, Optuna."], ["45 Selection", "Curves and paired tests."], ["46 Pipeline", "Every step inside; no leakage."]],
      nt("One line per lecture: a revision sheet for Unit 5.",
         "Each line has a worked example in its deck: the SGD step, MapReduce mean, metrics by hand, 5-fold mean ± std, grid cost, t and χ².",
         "Practise those hand calculations: they are the likely exam questions.",
         "The Python outputs are real; know what each line of code does."),
      null, { colW: [2.6, 6.4], rowH: 0.42 });
    H.bridge(S, "End-semester exam", "No new lecture. Revise unit by unit: one picture, one worked example and one code output per lecture.",
      nt("This is the last lecture. The next event is the end-semester exam.",
         "Revise one unit at a time. For each lecture: redraw its key picture, redo its worked example, explain its code output.",
         "Redo every 'Check yourself' question; each one has a reason for every wrong option in the notes.",
         "Bring questions to the doubt-clearing class. Good luck!"));
    H.threeThings(S, [["Pipeline", "Every step inside, in order."], ["No leakage", "Test rows never train."],
      ["Test once", "At the very end."]],
      nt("Ask three students to say one each.",
         "1: a Pipeline chains preprocessing and the model so they are fitted and used together.",
         "2: leakage makes scores lie; random data scored 0.87 with leakage, 0.50 without.",
         "3: the test set is opened once, after every choice is made."));
    H.mcq(S, 1, "In a Pipeline, StandardScaler learns the mean and spread from…",
      ["the training rows only", "all rows", "the test rows", "each new row at predict time"], 0,
      nt("Answer: A. fit learns from training rows; predict reuses those values.",
         "B leaks the test rows into training.",
         "C is the worst leak: the test set shapes the model.",
         "D would scale each new row by itself, which makes no sense for one row."));
    H.mcq(S, 2, "Labels are noisy and gradient boosting overfits them. What should you try instead?",
      ["more boosting rounds", "a random forest", "a deeper boosting tree", "one deep tree"], 1,
      nt("Answer: B. A forest averages many different trees, which cuts variance; on 20% flipped labels it scored higher than boosting (Lecture 29).",
         "A: more rounds chase the wrong labels even harder.",
         "C: deeper trees in boosting overfit the noise faster.",
         "D: one deep tree has the highest variance of all (Lecture 27)."));
    H.mcq(S, 3, "On pure random numbers a leaky workflow scored 0.87. An honest one scores about…",
      ["0.87", "1.00", "0.50", "0.00"], 2,
      nt("Answer: C. With nothing to learn and two balanced classes, an honest model is a coin toss: about 0.50.",
         "A is the leaky score.",
         "B: perfect accuracy is impossible on random labels.",
         "D: always wrong would also need real knowledge, just reversed."));
    H.readMore(S, [["Main", BOOKS.geron + ", Ch. 2"], ["Theory", BOOKS.esl + ", Sec. 7.10.2"],
      ["Course", BOOKS.murphy]],
      `${DATA.cancer}; ${DATA.digits}; ${DATA.iris}. Leakage demo: random numbers (numpy, seed 0). Moons and the PCA label case: synthetic.`,
      nt("Géron Chapter 2 builds an end-to-end project with Pipelines and ColumnTransformer.",
         "ESL Section 7.10.2: the wrong and the right way to do cross-validation, the leakage story of today.",
         "Murphy is the main course book for revision across all units."));
  }));
}

// =====================================================================
(async () => {
  const L = { 40: lecture40, 41: lecture41, 42: typeof lecture42 !== "undefined" ? lecture42 : null, 43: typeof lecture43 !== "undefined" ? lecture43 : null,
    44: typeof lecture44 !== "undefined" ? lecture44 : null, 45: typeof lecture45 !== "undefined" ? lecture45 : null, 46: typeof lecture46 !== "undefined" ? lecture46 : null };
  for (const k of Object.keys(L)) if (L[k] && want(k)) await L[k]();
  console.log("MCQ answers:", ALL.map((a) => a.join("")).join(" | "));
})().catch((e) => { console.error(e); process.exit(1); });
