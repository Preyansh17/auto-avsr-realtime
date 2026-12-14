// Build semester_update_2026-12.pptx from slides.json (text, notes) and numbers.json (sources).
// Usage: NODE_PATH=<dir with pptxgenjs> node build_deck.js
const fs = require("fs");
const path = require("path");
const PptxGenJS = require("pptxgenjs");

const DIR = __dirname;
const S = JSON.parse(fs.readFileSync(path.join(DIR, "slides.json"), "utf8"));
const N = JSON.parse(fs.readFileSync(path.join(DIR, "numbers.json"), "utf8"));

const C = { navy: "1B2A41", accent: "0F8B8D", green: "2E9E5B", grey: "A3ACB9", light: "F3F5F8", text: "2B2F36", mid: "5B6573", white: "FFFFFF" };
const col = (k) => C[k] || k;
const FONT = "Calibri";
const W = 10, H = 5.625;

const pptx = new PptxGenJS();
pptx.layout = "LAYOUT_16x9";
pptx.title = "Semester update, September to December 2026";

let mainCount = S.filter((s) => !s.backup).length;

function header(slide, s, n) {
  if (s.section) slide.addText(s.section.toUpperCase(), { x: 0.45, y: 0.22, w: 6.5, h: 0.25, fontFace: FONT, fontSize: 10, bold: true, color: C.accent, charSpacing: 1 });
  slide.addText(s.title, { x: 0.45, y: s.section ? 0.45 : 0.3, w: s.win ? 8.0 : 9.1, h: 0.62, fontFace: FONT, fontSize: 21, bold: true, color: C.navy, valign: "top", fit: "shrink" });
  if (s.win) {
    slide.addShape(pptx.ShapeType.roundRect, { x: 8.65, y: 0.3, w: 0.95, h: 0.34, fill: { color: C.green }, line: { color: C.green }, rectRadius: 0.08 });
    slide.addText("WIN", { x: 8.65, y: 0.3, w: 0.95, h: 0.34, fontFace: FONT, fontSize: 12, bold: true, color: C.white, align: "center", valign: "middle" });
  }
  if (s.backup) {
    slide.addText("BACKUP", { x: 8.55, y: 0.3, w: 1.05, h: 0.3, fontFace: FONT, fontSize: 10, bold: true, color: C.mid, align: "right" });
  }
  slide.addText(`${n}`, { x: 9.2, y: 5.33, w: 0.5, h: 0.22, fontFace: FONT, fontSize: 8, color: C.mid, align: "right" });
}

function terms(slide, s) {
  if (!s.terms || !s.terms.length) return;
  const y = 4.72, h = 0.58;
  slide.addShape(pptx.ShapeType.rect, { x: 0.45, y, w: 9.1, h, fill: { color: C.light }, line: { color: "DDE2E8", width: 0.75 } });
  slide.addText("TERMS", { x: 0.55, y, w: 0.7, h, fontFace: FONT, fontSize: 9, bold: true, color: C.accent, valign: "middle" });
  const runs = [];
  s.terms.forEach(([t, d], i) => {
    runs.push({ text: t + ": ", options: { bold: true, color: C.navy } });
    runs.push({ text: d + (i < s.terms.length - 1 ? "   " : ""), options: { color: C.text } });
  });
  slide.addText(runs, { x: 1.25, y: y + 0.02, w: 8.2, h: h - 0.04, fontFace: FONT, fontSize: 9.5, valign: "middle", fit: "shrink" });
}

function bullets(slide, arr, box, size = 14) {
  slide.addText(
    arr.map((b) => ({ text: b, options: { bullet: { code: "25A0" }, paraSpaceAfter: 6 } })),
    { ...box, fontFace: FONT, fontSize: size, color: C.text, valign: "top", fit: "shrink" }
  );
}

// Single-series bars drawn as shapes (one colour per bar), with value labels.
function barChart(slide, ch, box) {
  const { x, y, w, h } = box;
  slide.addText(ch.title, { x, y, w, h: 0.3, fontFace: FONT, fontSize: 10.5, bold: true, color: C.mid });
  const top = y + 0.4, base = y + h - 0.55, plotH = base - top;
  const n = ch.values.length, gap = 0.18, bw = (w - gap * (n + 1)) / n;
  slide.addShape(pptx.ShapeType.line, { x, y: base, w, h: 0, line: { color: C.grey, width: 1 } });
  ch.values.forEach((v, i) => {
    const bh = Math.max(0.02, (v / ch.max) * plotH);
    const bx = x + gap + i * (bw + gap);
    slide.addShape(pptx.ShapeType.rect, { x: bx, y: base - bh, w: bw, h: bh, fill: { color: col(ch.colors[i]) }, line: { color: col(ch.colors[i]) } });
    const label = ch.fmt === "0" ? String(Math.round(v)) : ch.fmt === "0.0" ? v.toFixed(1) : v.toFixed(2);
    slide.addText(label, { x: bx - 0.1, y: base - bh - 0.28, w: bw + 0.2, h: 0.26, fontFace: FONT, fontSize: 11, bold: true, color: C.navy, align: "center" });
    slide.addText(ch.labels[i], { x: bx - 0.08, y: base + 0.04, w: bw + 0.16, h: 0.48, fontFace: FONT, fontSize: 8.5, color: C.text, align: "center", valign: "top", fit: "shrink" });
  });
}

function groupedChart(slide, ch, box) {
  const data = ch.series.map((s) => ({ name: s.name, labels: ch.labels, values: s.values }));
  slide.addText(ch.title, { x: box.x, y: box.y, w: box.w, h: 0.3, fontFace: FONT, fontSize: 10.5, bold: true, color: C.mid });
  slide.addChart(pptx.ChartType.bar, data, {
    x: box.x, y: box.y + 0.3, w: box.w, h: box.h - 0.3,
    barDir: "col", barGrouping: "clustered", barGapWidthPct: 60,
    chartColors: ch.series.map((s) => col(s.color)),
    showValue: true, dataLabelFormatCode: ch.fmt === "0" ? "0" : "0.0", dataLabelFontSize: 9, dataLabelColor: C.navy,
    catAxisLabelFontSize: 8.5, catAxisLabelColor: C.text, catAxisLabelFontFace: FONT,
    valAxisHidden: true, valGridLine: { style: "none" }, valAxisMaxVal: ch.max, valAxisMinVal: 0,
    showLegend: true, legendPos: "b", legendFontSize: 9, legendFontFace: FONT,
  });
}

function similarityDiagram(slide, box) {
  const { x, y, w } = box;
  slide.addText("Similarity scorecard (gap position: 0 = real vs real, 1 = old zero-shot generator)", { x, y, w, h: 0.45, fontFace: FONT, fontSize: 10.5, bold: true, color: C.mid, fit: "shrink" });
  const f = [["Mouth appearance", "F1"], ["Mouth opening", "F2"], ["Timing", "F3"]];
  f.forEach(([name, tag], i) => {
    const by = y + 0.55 + i * 0.62;
    slide.addShape(pptx.ShapeType.roundRect, { x, y: by, w: 1.55, h: 0.48, fill: { color: i === 1 ? C.accent : C.navy }, line: { color: C.white }, rectRadius: 0.06 });
    slide.addText(`${tag}  ${name}`, { x, y: by, w: 1.55, h: 0.48, fontFace: FONT, fontSize: 9.5, bold: true, color: C.white, align: "center", valign: "middle" });
    slide.addShape(pptx.ShapeType.line, { x: x + 1.7, y: by + 0.24, w: w - 1.85, h: 0, line: { color: C.grey, width: 2 } });
    slide.addText("0 real", { x: x + 1.6, y: by - 0.02, w: 0.6, h: 0.2, fontFace: FONT, fontSize: 7.5, color: C.green });
    slide.addText("1 zero-shot", { x: x + w - 0.95, y: by - 0.02, w: 0.9, h: 0.2, fontFace: FONT, fontSize: 7.5, color: C.mid, align: "right" });
  });
  slide.addShape(pptx.ShapeType.roundRect, { x, y: y + 2.5, w, h: 0.55, fill: { color: C.light }, line: { color: C.accent, width: 1 }, rectRadius: 0.06 });
  slide.addText([
    { text: "ICC 0.917", options: { bold: true, color: C.green } },
    { text: "  manual vs automatic lip points (62 frames)", options: { color: C.text } },
  ], { x: x + 0.1, y: y + 2.5, w: w - 0.2, h: 0.55, fontFace: FONT, fontSize: 10.5, valign: "middle" });
}

function table(slide, t, box, size = 11) {
  const rows = [t.head.map((h) => ({ text: h, options: { bold: true, color: C.white, fill: { color: C.navy } } }))];
  t.rows.forEach((r, i) => rows.push(r.map((c) => ({ text: c, options: { color: C.text, fill: { color: i % 2 ? C.white : C.light } } }))));
  slide.addTable(rows, { ...box, fontFace: FONT, fontSize: size, border: { type: "solid", color: "DDE2E8", pt: 0.5 }, colW: box.colW, valign: "middle", margin: 0.05 });
}

let n = 0;
for (const s of S) {
  n += 1;
  const slide = pptx.addSlide();
  slide.background = { color: C.white };

  if (s.layout === "title") {
    slide.background = { color: C.navy };
    slide.addShape(pptx.ShapeType.rect, { x: 0, y: 3.55, w: W, h: 0.06, fill: { color: C.accent }, line: { color: C.accent } });
    slide.addText(s.title, { x: 0.7, y: 1.2, w: 8.6, h: 1.6, fontFace: FONT, fontSize: 32, bold: true, color: C.white, valign: "bottom", fit: "shrink" });
    slide.addText(s.subtitle, { x: 0.7, y: 2.9, w: 8.6, h: 0.5, fontFace: FONT, fontSize: 16, color: "C9D3DF" });
    slide.addText("semg1 · semg2 · semg3", { x: 0.7, y: 3.8, w: 8.6, h: 0.4, fontFace: FONT, fontSize: 13, color: C.accent, bold: true });
    slide.addNotes(s.notes);
    continue;
  }

  header(slide, s, n);
  const top = 1.2;

  if (s.layout === "cards") {
    slide.addText(s.lead, { x: 0.45, y: top - 0.1, w: 9.1, h: 0.45, fontFace: FONT, fontSize: 14, color: C.text });
    s.cards.forEach((c, i) => {
      const cx = 0.45 + i * 3.1;
      slide.addShape(pptx.ShapeType.roundRect, { x: cx, y: top + 0.5, w: 2.9, h: 2.75, fill: { color: C.light }, line: { color: "DDE2E8" }, rectRadius: 0.08 });
      slide.addShape(pptx.ShapeType.rect, { x: cx, y: top + 0.5, w: 2.9, h: 0.08, fill: { color: [C.navy, C.accent, C.green][i] }, line: { color: [C.navy, C.accent, C.green][i] } });
      slide.addText(c.head, { x: cx + 0.2, y: top + 0.7, w: 2.5, h: 0.45, fontFace: FONT, fontSize: 20, bold: true, color: C.navy });
      slide.addText(c.body, { x: cx + 0.2, y: top + 1.2, w: 2.5, h: 1.9, fontFace: FONT, fontSize: 13, color: C.text, valign: "top", paraSpaceAfter: 8 });
    });
  } else if (s.layout === "timeline") {
    const y0 = top + 0.2;
    slide.addShape(pptx.ShapeType.line, { x: 0.6, y: y0 + 0.45, w: 8.8, h: 0, line: { color: C.grey, width: 2 } });
    s.phases.forEach((p, i) => {
      const px = 0.45 + i * 1.84;
      const c = i < 2 ? C.navy : i === 2 ? C.accent : C.green;
      slide.addShape(pptx.ShapeType.ellipse, { x: px + 0.72, y: y0 + 0.33, w: 0.24, h: 0.24, fill: { color: c }, line: { color: C.white, width: 1.5 } });
      slide.addText(p.when, { x: px, y: y0 - 0.1, w: 1.7, h: 0.35, fontFace: FONT, fontSize: 12, bold: true, color: c, align: "center", fit: "shrink" });
      slide.addShape(pptx.ShapeType.roundRect, { x: px, y: y0 + 0.75, w: 1.7, h: 2.35, fill: { color: C.light }, line: { color: "DDE2E8" }, rectRadius: 0.06 });
      slide.addText(p.patient, { x: px + 0.08, y: y0 + 0.82, w: 1.54, h: 0.35, fontFace: FONT, fontSize: 11, bold: true, color: c });
      slide.addText(p.what, { x: px + 0.08, y: y0 + 1.18, w: 1.54, h: 1.85, fontFace: FONT, fontSize: 11.5, color: C.text, valign: "top", fit: "shrink" });
    });
  } else if (s.layout === "bullets_icon") {
    bullets(slide, s.bullets, { x: 0.45, y: top, w: 6.0, h: 3.3 }, 15);
    slide.addShape(pptx.ShapeType.roundRect, { x: 6.8, y: top + 0.3, w: 2.75, h: 2.4, fill: { color: C.navy }, line: { color: C.navy }, rectRadius: 0.1 });
    slide.addText(s.callout, { x: 6.95, y: top + 0.3, w: 2.45, h: 2.4, fontFace: FONT, fontSize: 18, bold: true, color: C.white, align: "center", valign: "middle", fit: "shrink" });
  } else if (s.layout === "chart_right") {
    bullets(slide, s.bullets, { x: 0.45, y: top, w: 4.6, h: s.result ? 2.85 : 3.35 }, 13);
    if (s.result) {
      slide.addShape(pptx.ShapeType.roundRect, { x: 0.45, y: top + 2.95, w: 4.6, h: 0.42, fill: { color: C.light }, line: { color: C.accent }, rectRadius: 0.06 });
      slide.addText(s.result, { x: 0.55, y: top + 2.95, w: 4.4, h: 0.42, fontFace: FONT, fontSize: 12, bold: true, color: C.navy, valign: "middle" });
    }
    const box = { x: 5.3, y: top - 0.05, w: 4.25, h: 3.45 };
    if (s.chart.type === "bar") barChart(slide, s.chart, box);
    else if (s.chart.type === "grouped") groupedChart(slide, s.chart, box);
    else if (s.chart.type === "diagram") similarityDiagram(slide, box);
  } else if (s.layout === "two_col") {
    [[s.left_head, s.left, 0.45, C.grey], [s.right_head, s.right, 5.05, C.green]].forEach(([hd, arr, x, c]) => {
      slide.addShape(pptx.ShapeType.rect, { x, y: top, w: 4.5, h: 0.45, fill: { color: c }, line: { color: c } });
      slide.addText(hd, { x: x + 0.1, y: top, w: 4.3, h: 0.45, fontFace: FONT, fontSize: 13, bold: true, color: C.white, valign: "middle" });
      bullets(slide, arr, { x, y: top + 0.55, w: 4.5, h: 2.8 }, 13);
    });
  } else if (s.layout === "table") {
    let y = top - 0.05;
    if (s.lead) { slide.addText(s.lead, { x: 0.45, y, w: 9.1, h: 0.4, fontFace: FONT, fontSize: 12, color: C.text, fit: "shrink" }); y += 0.45; }
    table(slide, s.table, { x: 0.45, y, w: 9.1, colW: [5.2, 3.9] }, s.backup ? 10.5 : 11);
    if (s.why) slide.addText(s.why, { x: 0.45, y: 4.3, w: 9.1, h: 0.36, fontFace: FONT, fontSize: 11.5, italic: true, color: C.navy, fit: "shrink" });
  } else if (s.layout === "scoreboard") {
    slide.addText("Improved (my baseline → my best)", { x: 0.45, y: top - 0.15, w: 5.6, h: 0.3, fontFace: FONT, fontSize: 11, bold: true, color: C.green });
    table(slide, { head: ["Patient", "Result", "Before → after"], rows: s.wins }, { x: 0.45, y: top + 0.15, w: 5.6, colW: [0.7, 3.2, 1.7] }, 8.5);
    slide.addText("Did not help (reason)", { x: 6.25, y: top - 0.15, w: 3.3, h: 0.3, fontFace: FONT, fontSize: 11, bold: true, color: C.mid });
    table(slide, { head: ["Idea", "Reason"], rows: s.nulls }, { x: 6.25, y: top + 0.15, w: 3.3, colW: [2.0, 1.3] }, 8.5);
  } else if (s.layout === "glossary") {
    const half = Math.ceil(s.glossary.length / 2);
    [s.glossary.slice(0, half), s.glossary.slice(half)].forEach((g, i) => {
      slide.addText(g.map(([t, d]) => ({ text: `${t}: `, options: { bold: true, color: C.navy, breakLine: false } })).flatMap((r, j) => [r, { text: g[j][1], options: { color: C.text, breakLine: true } }]),
        { x: 0.45 + i * 4.6, y: top, w: 4.4, h: 3.9, fontFace: FONT, fontSize: 11, valign: "top", paraSpaceAfter: 5, fit: "shrink" });
    });
  } else if (s.layout === "sources") {
    const rows = Object.entries(N).filter(([k]) => !k.startsWith("_")).map(([k, v]) => [k.split("_")[0], v.source]);
    table(slide, { head: ["Ref", "Source (Torch = /scratch/pa2753)"], rows }, { x: 0.45, y: top - 0.1, w: 9.1, colW: [0.6, 8.5] }, 6.5);
  }

  terms(slide, s);
  slide.addNotes(s.notes);
}

const out = path.join(DIR, "semester_update_2026-12.pptx");
pptx.writeFile({ fileName: out }).then(() => console.log("wrote", out));
