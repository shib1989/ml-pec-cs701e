// ml_base.js
// Shared slide helpers for Machine Learning (PEC-CS701E) decks. Built from the Computer Vision Unit 5
// make_slides.js (same masters, same look), turned into a module so every ML unit looks the same.
//
// Use in a unit script:
//   const B = require("/mnt/project-files/course-materials/machine-learning-v2/shared/ml_base.js");
//   const H = B.init({ unit: 2, unitTitle: "Supervised learning", unitDir: UNIT,
//                      steps: [["9","Linear reg."], ...] });          // lecture bubbles for the unit map
//   await H.build("lecture-09-linear-regression-mse", "Lecture 9: Linear regression", () => { ... slides ... });
// Run with: NODE_PATH=/tmp/pg/node_modules node make_slides.js
// After building: python3 shared/post_reveal.py deck.pptx ; soffice → PDF ; python3 shared/check_slides.py deck.pptx

const path = require("path");
const fs = require("fs");
const assert = require("assert");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/mnt/skills/public/pptx/scripts/apply_theme.js");

const NAVY = "1B2A4A", RED = "CC2027", WHITE = "FFFFFF";
const GREY = "6B7280", LIGHT = "F3F4F6", LINE = "D1D5DB", INK = "111827", PINK = "FBE3E4", GREEN = "15803D";
const MONO = "Courier New";
const THEME = {
  name: "SKF ML", headFontFace: "Calibri", bodyFontFace: "Calibri",
  colors: { dk1: INK, lt1: WHITE, dk2: NAVY, lt2: LIGHT, accent1: NAVY, accent2: RED, accent3: GREY,
    accent4: LINE, accent5: "2563EB", accent6: "059669", hlink: "1D4ED8", folHlink: "6D28D9" },
};
const SUBJECT = "Machine Learning (PEC-CS701E)";

// Books as named in the session plan (chapter numbers are written from memory: list them in the corrections note).
const BOOKS = {
  murphy: "Murphy, Machine Learning: A Probabilistic Perspective, 1st ed. (MIT Press, 2012)",
  esl: "Hastie, Tibshirani & Friedman, The Elements of Statistical Learning, 2nd ed. (Springer, 2009)",
  bishop: "Bishop, Pattern Recognition and Machine Learning, 1st ed. (Springer, 2006)",
  chopra: "Chopra, Machine Learning, 1st ed. (Khanna, 2018)",
  geron: "Géron, Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow, 3rd ed. (O'Reilly, 2022)",
  goodfellow: "Goodfellow, Bengio & Courville, Deep Learning, 1st ed. (MIT Press, 2016)",
  mitchell: "Mitchell, Machine Learning, 1st ed. (McGraw-Hill, 1997)",
  hyndman: "Hyndman & Athanasopoulos, Forecasting: Principles and Practice, 3rd ed. (OTexts, 2021)",
};

// Real datasets and their licences (use these exact lines in Read more and 07_sources.md).
const DATA = {
  iris: "Iris: R. A. Fisher (1936), UCI Machine Learning Repository via scikit-learn, CC BY 4.0",
  wine: "Wine: UCI Machine Learning Repository via scikit-learn, CC BY 4.0",
  cancer: "Breast Cancer Wisconsin (Diagnostic): UCI via scikit-learn, CC BY 4.0",
  digits: "Handwritten digits (8×8): UCI optdigits via scikit-learn, CC BY 4.0",
  diabetes: "Diabetes: Efron et al. (2004), via scikit-learn",
  co2: "Mauna Loa CO2: NOAA / Scripps, public domain, via statsmodels",
  tennis: "Play-tennis table: Mitchell (1997), Table 3.2, a 14-row teaching example",
};

function init(cfg) {
  const UNIT = cfg.unitDir;
  const VIS = path.join(UNIT, "04_visuals");
  const OUTDIR = path.join(UNIT, "02_slides");
  const FOOT = `${SUBJECT} · Unit ${cfg.unit} · SKF`;
  const STEPS = cfg.steps || [];
  let pres, C, ANSWERS = [], SECTIONS = new Set();
  function sec(S) { if (!SECTIONS.has(S)) { pres.addSection({ title: S }); SECTIONS.add(S); } }

  function makePres(title) {
    pres = new pptxgen();
    SECTIONS = new Set();
    pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
    pres.author = "Shibdas Bhattacharya";
    pres.title = title;
    pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
    C = pres.SchemeColor;
    pres.defineSlideMaster({
      title: "SKF_TITLE", background: { color: NAVY },
      objects: [
        { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.0, w: 8.8, h: 1.75,
            fontSize: 40, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
        { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 3.0, w: 8.8, h: 0.9,
            fontSize: 20, color: C.background1, valign: "top", align: "left", margin: 0 }, text: "" } },
        { text: { text: "Supreme Knowledge Foundation Group of Institutions · B.Tech CSE, 7th semester",
            options: { x: 0.6, y: 4.75, w: 8.8, h: 0.35, fontSize: 12, color: "C9D1E3", margin: 0 } } },
      ],
    });
    pres.defineSlideMaster({
      title: "SKF_CONTENT", background: { color: WHITE }, margin: [0.4, 0.5, 0.5, 0.5],
      objects: [
        { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9.0, h: 0.75,
            fontSize: 30, bold: true, color: C.text2, valign: "middle", align: "left", margin: 0 }, text: "" } },
        { text: { text: FOOT, options: { x: 0.5, y: 5.2, w: 6.5, h: 0.25, fontSize: 10, color: GREY, margin: 0 } } },
      ],
      slideNumber: { x: 9.0, y: 5.2, w: 0.5, h: 0.25, fontSize: 10, color: GREY, align: "right" },
    });
    pres.defineSlideMaster({ title: "SKF_PICTURE", background: { color: WHITE }, objects: [] });
  }

  // ---------- basic helpers ----------
  const CH = 0.15; // Courier New width per char at 18pt, inches
  function chip(slide, x, y, text, kind = "match", size = 18) {
    const w = text.length * CH * (size / 18) + 0.3, h = 0.48 * (size / 18) + 0.02;
    assert(x + w <= 9.6, `chip "${text}" runs off the slide`);
    const o = { x, y, w, h, shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.06, fontFace: MONO, fontSize: size,
      align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: `chip ${text}` };
    if (kind === "match") Object.assign(o, { fill: { color: NAVY }, color: WHITE, bold: true });
    else if (kind === "hot") Object.assign(o, { fill: { color: RED }, color: WHITE, bold: true });
    else if (kind === "pattern") Object.assign(o, { fill: { color: LIGHT }, color: INK, line: { color: LINE, width: 1 }, bold: true });
    else Object.assign(o, { fill: { color: WHITE }, color: RED, line: { color: RED, width: 1.25, dashType: "dash" } });
    slide.addText(text, o);
    return x + w;
  }
  function txt(slide, text, o) {
    // objectName "label ..." marks figure labels (not counted as body words by check_slides.py)
    assert(o.x + o.w <= 10.01 && o.y + o.h <= 5.63, `text box off the slide: ${String(text).slice(0, 30)}`);
    slide.addText(text, Object.assign({ isTextBox: true, margin: 0, fontSize: 18, color: INK, valign: "top" }, o));
  }
  function small(slide, text, o) { txt(slide, text, Object.assign({ fontSize: 13, color: GREY }, o)); }
  function card(slide, x, y, w, h, head, body, opts = {}) {
    slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08,
      fill: { color: opts.fill || LIGHT }, line: { color: opts.fill || LIGHT }, objectName: `card ${head}` });
    if (opts.num) {
      slide.addShape(pres.shapes.OVAL, { x: x + 0.25, y: y + 0.25, w: 0.5, h: 0.5, fill: { color: opts.numColor || NAVY }, objectName: `badge ${opts.num}` });
      txt(slide, opts.num, { objectName: "label badge", x: x + 0.25, y: y + 0.25, w: 0.5, h: 0.5, fontSize: 18, bold: true, color: WHITE, align: "center", valign: "middle" });
    }
    const top = opts.num ? y + 0.9 : y + 0.25, hh = opts.headH || 0.45;
    txt(slide, head, { x: x + 0.25, y: top, w: w - 0.5, h: hh, fontSize: opts.headSize || 20, bold: true, color: NAVY });
    txt(slide, body, { x: x + 0.25, y: top + hh + 0.1, w: w - 0.5, h: h - (top - y) - hh - 0.2, fontSize: opts.bodySize || 16, color: INK,
      fontFace: opts.mono ? MONO : undefined });
  }
  // the transition line at the bottom of a slide (counted as body words)
  function next(slide, text) {
    txt(slide, "\u2192 " + text, { objectName: "next line", x: 0.5, y: 4.72, w: 9, h: 0.38, fontSize: 15, italic: true, color: NAVY });
  }
  function content(section, title, notes) {
    assert(title.length <= 52, `title too long for one line: ${title}`);
    sec(section);
    const s = pres.addSlide({ masterName: "SKF_CONTENT", sectionTitle: section });
    s.addText(title, { placeholder: "title" });
    s.addNotes(notes);
    return s;
  }
  // full-bleed picture (a 1920x1080 PNG made by the unit's figure script; it carries its own title and footer)
  function picture(section, file, alt, notes) {
    const f = path.join(VIS, file);
    assert(fs.existsSync(f), `missing picture ${file}`);
    sec(section);
    const s = pres.addSlide({ masterName: "SKF_PICTURE", sectionTitle: section });
    s.addImage({ path: f, x: 0, y: 0, w: 10, h: 5.625, altText: alt });
    s.addNotes(notes);
    return s;
  }
  // a picture inside a content slide, under the title
  function figure(section, title, file, alt, notes, nextT, o = {}) {
    const s = content(section, title, notes);
    const f = path.join(VIS, file);
    assert(fs.existsSync(f), `missing picture ${file}`);
    const h = o.h || (nextT ? 3.55 : 3.95), w = h * (o.aspect || 16 / 9);
    s.addImage({ path: f, x: o.x ?? (10 - w) / 2, y: o.y || 1.1, w, h, altText: alt });
    if (nextT) next(s, nextT);
    return s;
  }
  // an animation: video with a cover frame (the PDF shows the cover)
  function video(section, title, mp4, cover, notes) {
    const s = content(section, title, notes);
    const f = path.join(VIS, mp4), c = path.join(VIS, cover);
    assert(fs.existsSync(f) && fs.existsSync(c), `missing video or cover ${mp4}`);
    const cov = "data:image/png;base64," + fs.readFileSync(c).toString("base64"); // pptxgenjs needs base64 here
    s.addMedia({ type: "video", path: f, cover: cov, x: 1.4, y: 1.1, w: 7.2, h: 4.05 });
    return s;
  }
  function mcq(section, n, q, opts, answer, notes, mono = false) {
    const s = content(section, `Check yourself ${n} of 3`, notes);
    q = q.replace(/\s{2,}/g, " ");
    assert(q.split(/\s+/).length <= 25, `MCQ ${n} question too long`);
    txt(s, q, { x: 0.5, y: 1.25, w: 9, h: 0.8, fontSize: 22, bold: true, color: INK });
    opts.forEach((o, i) => {
      const col = i % 2, row = Math.floor(i / 2), x = 0.5 + col * 4.6, y = 2.25 + row * 1.25;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 4.4, h: 1.0, rectRadius: 0.08,
        fill: { color: LIGHT }, line: { color: LINE, width: 1 }, objectName: `option ${"ABCD"[i]}` });
      txt(s, "ABCD"[i], { objectName: "label letter", x: x + 0.25, y, w: 0.5, h: 1.0, fontSize: 22, bold: true, color: RED, valign: "middle" });
      txt(s, o, { objectName: "label option", x: x + 0.8, y, w: 3.45, h: 1.0, fontSize: mono ? 20 : 17, fontFace: mono ? MONO : undefined, valign: "middle", color: INK });
    });
    ANSWERS.push("ABCD"[answer]);
    assert(notes.startsWith(`Answer: ${"ABCD"[answer]}`), `MCQ ${n} notes must start with its answer letter`);
    return s;
  }
  function threeThings(section, items, notes) {
    const s = content(section, "3 things to remember", notes);
    items.forEach((it, i) => card(s, 0.5 + i * 3.05, 1.35, 2.85, 2.8, it[0], it[1], { num: String(i + 1), numColor: i === 0 ? RED : NAVY, headH: 0.75, mono: it[2] }));
    return s;
  }
  const nt = (...lines) => { assert(lines.length >= 3 && lines.length <= 5, "notes need 3-5 lines: " + lines[0]); return lines.join("\n"); };

  function titleSlide(S, title, lec, notes) {
    sec(S);
    const s = pres.addSlide({ masterName: "SKF_TITLE", sectionTitle: S });
    s.addText(title, { placeholder: "title" });
    s.addText(`${SUBJECT} · Unit ${cfg.unit} · Lecture ${lec}\nShibdas Bhattacharya, Assistant Professor`, { placeholder: "body" });
    s.addNotes(notes);
    return s;
  }
  // slide 2: a big stat or phrase on the left, chips on the right, one plain line under it
  function hook(S, title, big, bigSub, chips, line, notes, nextT) {
    const s = content(S, title, notes);
    const fs_ = big.length <= 6 ? 80 : big.length <= 10 ? 60 : 44;
    txt(s, big, { objectName: "label stat", x: 0.5, y: 1.2, w: 4.6, h: 1.6, fontSize: fs_, bold: true, color: NAVY, valign: "middle" });
    small(s, bigSub, { x: 0.55, y: 2.85, w: 4.5, h: 0.6, fontSize: 16 });
    chips.forEach((c, i) => { assert(Array.isArray(c), "hook chip must be an array"); chip(s, 5.4, 1.35 + i * 0.7, c[0], c[1] || "match", 20); });
    if (line) small(s, line, { x: 0.5, y: 3.75, w: 9, h: 0.7, fontSize: 18, color: INK });
    if (nextT) next(s, nextT);
    return s;
  }
  // the transition slide: last lecture -> today (the "smooth transition")
  function trans(S, title, lastHead, lastBody, todayHead, todayBody, notes, nextT) {
    const s = content(S, title, notes);
    card(s, 0.5, 1.3, 4.0, 2.9, lastHead, lastBody, { headH: 0.8 });
    s.addShape(pres.shapes.RIGHT_ARROW, { x: 4.62, y: 2.45, w: 0.75, h: 0.6, fill: { color: RED }, line: { color: RED }, objectName: "arrow" });
    card(s, 5.5, 1.3, 4.0, 2.9, todayHead, todayBody, { headH: 0.8, fill: PINK });
    if (nextT) next(s, nextT);
    return s;
  }
  // the definition slide: one input -> the method -> one output (his rule for every lecture)
  function definition(S, title, defText, inHead, inBody, method, outHead, outBody, notes, o = {}) {
    const s = content(S, title, notes);
    txt(s, defText, { x: 0.5, y: 1.1, w: 9, h: 0.75, fontSize: 19, bold: true, color: NAVY });
    card(s, 0.5, 2.0, 3.3, 2.5, inHead, inBody, { headH: 0.5, mono: o.monoIn, bodySize: o.bodySize || 15 });
    s.addShape(pres.shapes.RIGHT_ARROW, { x: 3.9, y: 2.85, w: 0.5, h: 0.5, fill: { color: RED }, line: { color: RED }, objectName: "arrow in" });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 4.5, y: 2.6, w: 1.6, h: 1.0, rectRadius: 0.08, fill: { color: NAVY }, line: { color: NAVY }, objectName: "card method" });
    txt(s, method, { objectName: "label method", x: 4.5, y: 2.6, w: 1.6, h: 1.0, fontSize: 15, bold: true, color: WHITE, align: "center", valign: "middle" });
    s.addShape(pres.shapes.RIGHT_ARROW, { x: 6.2, y: 2.85, w: 0.5, h: 0.5, fill: { color: RED }, line: { color: RED }, objectName: "arrow out" });
    card(s, 6.8, 2.0, 2.7, 2.5, outHead, outBody, { headH: 0.5, fill: PINK, mono: o.monoOut, bodySize: o.bodySize || 15 });
    return s;
  }
  // 2 to 4 cards in a row, optional numbers
  function cards(S, title, items, notes, nextT, o = {}) {
    const s = content(S, title, notes);
    const n = items.length, gap = 0.2, w = (9 - gap * (n - 1)) / n, h = o.h || 2.8;
    items.forEach((it, i) => card(s, 0.5 + i * (w + gap), 1.3, w, h, it[0], it[1],
      { num: o.num ? String(i + 1) : undefined, numColor: i === (o.hot ?? -1) ? RED : NAVY, headH: o.headH || 0.75, mono: it[2],
        headSize: n === 4 ? 18 : 20, bodySize: n === 4 ? 15 : 16, fill: i === o.pink ? PINK : undefined }));
    if (o.foot) small(s, o.foot, { x: 0.5, y: 1.3 + h + 0.15, w: 9, h: 0.4, fontSize: 16, color: INK });
    if (nextT) next(s, nextT);
    return s;
  }
  function outcomes(S, a, b, ilo, co) {
    const s = content(S, "By the end of this hour you can",
      nt(`Read the two outcomes aloud. Together they are ILO ${ilo} of the session plan (${co}).`,
         `Outcome 1: ${a[0].toLowerCase()}. ${a[1]}`,
         `Outcome 2: ${b[0].toLowerCase()}. ${b[1]}`,
         "We check both at the end with three quick questions."));
    card(s, 0.5, 1.3, 4.4, 2.6, a[0], a[1], { num: "1", numColor: RED });
    card(s, 5.1, 1.3, 4.4, 2.6, b[0], b[1], { num: "2" });
    return s;
  }
  // unit map: lecture bubbles, up to 6 per row (2 rows)
  function unitMap(S, mapTitle, cur, notes, nextT) {
    const s = content(S, mapTitle, notes);
    const per = STEPS.length <= 6 ? STEPS.length : Math.ceil(STEPS.length / 2);
    const gapX = 9 / per;
    STEPS.forEach((st, i) => {
      const row = i < per ? 0 : 1, k = row ? i - per : i;
      const x = 0.5 + k * gapX, y = row ? 2.85 : 1.35, on = i === cur, d = 0.7;
      const cx = x + gapX / 2 - d / 2;
      s.addShape(pres.shapes.OVAL, { x: cx, y, w: d, h: d, fill: { color: on ? RED : (i < cur ? "9CA3AF" : NAVY) }, objectName: `step ${st[0]}` });
      txt(s, st[0], { objectName: "label step", x: cx, y, w: d, h: d, fontSize: 20, bold: true, color: WHITE, align: "center", valign: "middle" });
      txt(s, st[1], { objectName: "label step", x: x + 0.05, y: y + 0.78, w: gapX - 0.1, h: 0.55, fontSize: 13, color: on ? RED : INK, bold: on, align: "center" });
      const last = row ? i === STEPS.length - 1 : i === per - 1;
      if (!last && i < STEPS.length - 1) s.addShape(pres.shapes.LINE, { x: cx + d, y: y + d / 2, w: gapX - d, h: 0, line: { color: LINE, width: 1.5 }, objectName: `link ${i}` });
    });
    small(s, "Numbers are lecture numbers. Grey: done. Red: today.", { objectName: "label map", x: 0.5, y: 4.2, w: 9, h: 0.35, fontSize: 14 });
    if (nextT) next(s, nextT);
    return s;
  }
  // rows of worked maths: a red label on the left, monospace working on the right
  function mathRows(S, title, rows, notes, nextT, o = {}) {
    const s = content(S, title, notes);
    const lw = o.lw ?? 2.1, step = o.step || 0.72, fsz = o.fs || 20;
    rows.forEach((r, i) => {
      const y = (o.y || 1.3) + i * step;
      assert(y + step - 0.1 <= (nextT ? 4.7 : 5.15), `mathRows "${title}": too many rows`);
      if (r[0]) small(s, r[0], { objectName: "label step", x: 0.5, y, w: lw - 0.1, h: step - 0.1, fontSize: 15, bold: true, color: RED, valign: "middle" });
      txt(s, r[1], { objectName: "label math", x: 0.5 + lw, y, w: 9 - lw, h: step - 0.1, fontSize: r[2] || fsz, fontFace: MONO,
        color: r[3] ? RED : INK, bold: !!r[3], valign: "middle" });
    });
    if (o.foot) small(s, o.foot, { x: 0.5, y: o.footY || 4.15, w: 9, h: 0.45, fontSize: 16, color: NAVY, bold: true });
    if (nextT) next(s, nextT);
    return s;
  }
  // the Python slide: code (<= 15 lines) and its REAL output (captured by running the code), font fitted
  function codeSlide(S, title, py, notes) {
    const s = content(S, title, notes);
    const code = py.code.trimEnd(), out = py.out.trimEnd();
    const cl = code.split("\n"), ol = out.split("\n");
    assert(cl.length <= 15, `${title}: code has ${cl.length} lines`);
    const maxlen = Math.max(...cl.map((l) => l.length), ...ol.map((l) => l.length + 9));
    let pt = Math.min(16, 8.5 * 72 / (0.6 * maxlen), 3.5 * 72 / (1.2 * (cl.length + ol.length)));
    pt = Math.floor(pt * 2) / 2;
    assert(pt >= 11, `${title}: code font ${pt} pt too small`);
    const lh = pt * 1.2 / 72, codeH = cl.length * lh + 0.16;
    s.addShape(pres.shapes.RECTANGLE, { x: 0.5, y: 1.12, w: 9, h: codeH, fill: { color: LIGHT }, line: { color: LINE, width: 1 }, objectName: "code panel" });
    txt(s, code, { objectName: "label code", x: 0.6, y: 1.2, w: 8.8, h: codeH - 0.12, fontFace: MONO, fontSize: pt, color: INK, valign: "top", lineSpacing: pt * 1.2 });
    const oy = 1.12 + codeH + 0.12;
    small(s, "Output:", { x: 0.5, y: oy, w: 1, h: 0.3, fontSize: 13, bold: true, color: NAVY });
    assert(oy + ol.length * lh + 0.1 <= 5.12, `${title}: code slide runs into the footer`);
    txt(s, out, { objectName: "label output", x: 1.5, y: oy, w: 8, h: ol.length * lh + 0.1, fontFace: MONO, fontSize: pt, color: RED, bold: true, lineSpacing: pt * 1.2 });
    return s;
  }
  function bridge(S, nextTitle, line, notes) {
    const s = content(S, "Next lecture", notes);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.5, y: 1.4, w: 9, h: 1.3, rectRadius: 0.1, fill: { color: NAVY }, line: { color: NAVY }, objectName: "card next" });
    txt(s, nextTitle, { objectName: "label next", x: 0.8, y: 1.4, w: 8.4, h: 1.3, fontSize: 28, bold: true, color: WHITE, valign: "middle" });
    txt(s, line, { x: 0.5, y: 3.0, w: 9, h: 1.2, fontSize: 20, color: INK });
    return s;
  }
  function bigStat(S, title, big, sub, line, notes, nextT, col = RED) {
    const s = content(S, title, notes);
    txt(s, big, { objectName: "label stat", x: 0.5, y: 1.2, w: 9, h: 1.5, fontSize: big.length <= 8 ? 80 : 54, bold: true, color: col, valign: "middle" });
    small(s, sub, { x: 0.5, y: 2.75, w: 9, h: 0.5, fontSize: 18 });
    if (line) txt(s, line, { x: 0.5, y: 3.45, w: 9, h: 1.0, fontSize: 20, color: INK });
    if (nextT) next(s, nextT);
    return s;
  }
  function table(S, title, rows, notes, nextT, o = {}) {
    const s = content(S, title, notes);
    const head = rows[0].map((t) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: NAVY } } }));
    const body = rows.slice(1).map((r, i) => r.map((t, j) => ({ text: t, options: { bold: j === 0, color: j === 0 ? NAVY : INK, fill: { color: i % 2 ? WHITE : LIGHT } } })));
    const rowH = o.rowH || 0.42;
    assert((o.y || 1.25) + rows.length * rowH <= (nextT ? 4.7 : 5.15), `table "${title}" too tall`);
    s.addTable([head, ...body], { x: 0.5, y: o.y || 1.25, w: 9, colW: o.colW, fontSize: o.fs || 15, fontFace: "Calibri",
      border: { type: "solid", pt: 0.75, color: LINE }, rowH, valign: "middle", margin: 0.06 });
    if (nextT) next(s, nextT);
    return s;
  }
  function readMore(S, rows, sources, notes) {
    const s = content(S, "Read more", notes);
    assert(rows.some((r) => / ed\./.test(r[1])), "Read more must name a book edition");
    rows.forEach((r, i) => {
      txt(s, r[0], { x: 0.5, y: 1.25 + i * 0.7, w: 1.9, h: 0.55, fontSize: 18, bold: true, color: i === 0 ? RED : NAVY, valign: "middle" });
      txt(s, r[1], { objectName: "label book", x: 2.5, y: 1.25 + i * 0.7, w: 7.0, h: 0.55, fontSize: 14, color: INK, valign: "middle" });
    });
    small(s, "Sources: " + sources, { objectName: "label sources", x: 0.5, y: 1.35 + rows.length * 0.7, w: 9, h: 0.75, fontSize: 11 });
    return s;
  }

  // build one deck: fn() adds the slides; checks MCQ count and shuffle, writes and themes the PPTX
  async function build(name, title, fn) {
    makePres(`${SUBJECT} · Unit ${cfg.unit} · ${title}`);
    ANSWERS = [];
    fn();
    assert(ANSWERS.length === 3, `${name}: ${ANSWERS.length} MCQs (need 3)`);
    assert(new Set(ANSWERS).size >= 2, `${name}: MCQ answers not shuffled (${ANSWERS.join("")})`);
    fs.mkdirSync(OUTDIR, { recursive: true });
    const out = path.join(OUTDIR, name + ".pptx");
    await pres.writeFile({ fileName: out });
    await applyTheme(out, THEME);
    console.log("wrote", name, "answers", ANSWERS.join(", "));
    return ANSWERS.slice();
  }

  return { pres: () => pres, VIS, OUTDIR, FOOT, chip, txt, small, card, next, content, picture, figure, video, mcq,
    threeThings, nt, titleSlide, hook, trans, definition, cards, outcomes, unitMap, mathRows, codeSlide, bridge,
    bigStat, table, readMore, build, assert };
}

module.exports = { init, BOOKS, DATA, NAVY, RED, WHITE, GREY, LIGHT, LINE, INK, PINK, GREEN, MONO, SUBJECT };
