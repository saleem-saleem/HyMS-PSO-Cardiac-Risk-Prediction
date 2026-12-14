// Build the Response-to-Reviewers .docx from response.json
const fs = require("fs");
const { Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, LevelFormat, ShadingType, BorderStyle, Footer, PageNumber } = require("docx");
const B = JSON.parse(fs.readFileSync("/home/claude/rev/response.json", "utf8"));
const FONT = "Times New Roman";
const kids = [];
const run = (t, o = {}) => new TextRun({ text: t, font: FONT, size: 22, ...o });
for (const b of B) {
  if (b.t === "title") kids.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 }, children: [run(b.x, { bold: true, size: 30 })] }));
  else if (b.t === "meta") kids.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 80 }, children: [run(b.x, { italics: true })] }));
  else if (b.t === "h1") kids.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [run(b.x, { bold: true, size: 28, color: "1F3864" })] }));
  else if (b.t === "h2") kids.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: [run(b.x, { bold: true, size: 24, color: "2E74B5" })] }));
  else if (b.t === "p") kids.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 120, line: 276 }, children: [run(b.x)] }));
  else if (b.t === "bullet") kids.push(new Paragraph({ numbering: { reference: "bul", level: 0 }, alignment: AlignmentType.JUSTIFIED, spacing: { after: 80, line: 276 }, children: [run(b.x)] }));
  else if (b.t === "comment") kids.push(new Paragraph({
      alignment: AlignmentType.JUSTIFIED, spacing: { before: 60, after: 120, line: 276 },
      shading: { type: ShadingType.CLEAR, color: "auto", fill: "EDEDED" },
      border: { left: { style: BorderStyle.SINGLE, size: 18, color: "7F7F7F", space: 6 } },
      indent: { left: 200 },
      children: [run("Reviewer comment: ", { bold: true, italics: true }), run(b.x, { italics: true })] }));
  else if (b.t === "label") kids.push(new Paragraph({ spacing: { before: 100, after: 60 }, keepNext: true, children: [run(b.x, { bold: true, color: "1F3864" })] }));
  else if (b.t === "change") kids.push(new Paragraph({
      numbering: { reference: "chg", level: 0 }, alignment: AlignmentType.JUSTIFIED, spacing: { after: 80, line: 276 },
      children: [run(b.loc + (b.page ? ` (p. ${b.page})` : "") + ": ", { bold: true }), run(b.x)] }));
  else if (b.t === "spec") kids.push(new Paragraph({
      numbering: { reference: "chg", level: 0 }, alignment: AlignmentType.JUSTIFIED, spacing: { after: 80, line: 276 },
      children: [run(b.loc + " ", { bold: true }), run("Response: ", { italics: true }), run(b.x)] }));
}
const doc = new Document({
  styles: { default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 28, bold: true }, paragraph: { spacing: { before: 360, after: 160 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 24, bold: true }, paragraph: { spacing: { before: 240, after: 100 }, keepNext: true, outlineLevel: 1 } }] },
  numbering: { config: [
    { reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
    { reference: "chg", levels: [{ level: 0, format: LevelFormat.BULLET, text: "▪", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{ properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1134, right: 1134, bottom: 1134, left: 1134 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 18 })] })] }) },
    children: kids }]
});
Packer.toBuffer(doc).then(buf => { fs.writeFileSync(process.argv[2] || "/home/claude/rev/Response_to_Reviewers.docx", buf); console.log("ok"); });
