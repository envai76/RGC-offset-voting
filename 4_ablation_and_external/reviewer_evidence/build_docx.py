import json
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
j = json.load(open('external_dots_vs_manual_counts.json'))
doc = Document()
sec = doc.sections[0]; sec.page_width = Inches(8.5); sec.page_height = Inches(11)
for m in ('left_margin', 'right_margin', 'top_margin', 'bottom_margin'): setattr(sec, m, Inches(1))
st = doc.styles['Normal']; st.font.name = 'Arial'; st.font.size = Pt(11)
st.element.rPr.rFonts.set(qn('w:eastAsia'), 'Arial')
for n, s in (('Title', 17), ('Heading 1', 14), ('Heading 2', 12)):
    x = doc.styles[n]; x.font.name = 'Arial'; x.font.size = Pt(s); x.font.bold = True
    x.element.rPr.rFonts.set(qn('w:ascii'), 'Arial'); x.element.rPr.rFonts.set(qn('w:hAnsi'), 'Arial')
    from docx.shared import RGBColor; x.font.color.rgb = RGBColor(0, 0, 0)
pct = lambda a, b: f'{100*a/b:.1f}%'
def shade(c):
    tcPr = c._tc.get_or_add_tcPr(); s = OxmlElement('w:shd'); s.set(qn('w:val'), 'clear'); s.set(qn('w:color'), 'auto'); s.set(qn('w:fill'), 'E8E8E8'); tcPr.append(s)
def table(rows, widths):
    t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = 'Table Grid'; t.autofit = False
    for i, r in enumerate(rows):
        for k, v in enumerate(r):
            c = t.cell(i, k); c.width = Inches(widths[k]); c.text = ''
            run = c.paragraphs[0].add_run(str(v)); run.font.size = Pt(10); run.bold = (i == 0)
            if i == 0: shade(c)
    doc.add_paragraph()
def bullets(items):
    for b in items: doc.add_paragraph(b, style='List Bullet')
doc.add_heading('Evidence note: dot counts versus manual counts on the external data set', 0)
p = doc.add_paragraph('Internal file for answering a reviewer question. Not for submission. Prepared from files already in the project; nothing was re-annotated.'); p.runs[0].italic = True
doc.add_heading('1. Statement in the paper', 1)
doc.add_paragraph('In the section on the external data set the manuscript says: "The dots differ from the manual counts in 500 of 893 frames (34 by more than five cells), so this reference has its own error."')
doc.add_heading('2. What was compared', 1)
bullets(['Manual count: the number entered for each frame in the table of the external data set (column manual_count).',
 'Dot count: the number of annotated cell centres of the same frame (column dot_count). This is the reference that the networks and the ruler use.',
 '893 frames from 41 animals have both numbers. A further 30 frames (split "eval") have a manual count but no dot file and are not part of the 893.',
 'Source file: artifacts/external_xgb_metrics/frames.csv (one row per frame and decoder; the decoder-independent columns were read once per frame). Script: reviewer_evidence/external_dots_vs_manual_counts.py; it only reads the file.'])
doc.add_heading('3. Result', 1)
f = j['frames']
table([['Quantity', 'Value', 'Share of 893 frames'],
 ['Frames with both counts', f, '100%'],
 ['Frames where dots = manual count', f - j['differ'], pct(f - j['differ'], f)],
 ['Frames that differ', j['differ'], pct(j['differ'], f)],
 ['   by 1 or 2 cells', j['d1_2'], pct(j['d1_2'], f)],
 ['   by 3 to 5 cells', j['d3_5'], pct(j['d3_5'], f)],
 ['   by more than 5 cells', j['gt5'], pct(j['gt5'], f)],
 ['   by more than 10 cells', j['gt10'], pct(j['gt10'], f)],
 ['Largest difference (cells)', int(j['maxabs']), '']], [3.3, 1.2, 2.0])
table([['Quantity', 'Value'],
 ['Total manual count / total dots', f"{j['manual']:,} / {j['dots']:,}"],
 ['Net difference (dots minus manual)', f"{j['net']} cells ({j['net_pct']:.2f}%)"],
 ['Frames with fewer dots / more dots than manual count', f"{j['dots_lt']} / {j['dots_gt']}"],
 ['Mean absolute difference per frame', f"{j['mean_abs_pct']:.2f}% of the manual count (median {j['median_abs_pct']:.2f}%)"],
 ['Frames differing by more than 1% / 2% / 5%', f"{j['gt1pct']} / {j['gt2pct']} / {j['gt5pct']}"]], [3.6, 2.9])
doc.add_heading('Frames with the largest differences', 2)
table([['Frame', 'Animal', 'Manual count', 'Dot count']] + [[t['image'], t['animal'], t['manual'], t['dots']] for t in j['top']], [1.6, 1.2, 1.8, 1.8])
doc.add_heading('Per split of the published protocol', 2)
table([['Split', 'Frames', 'Frames that differ']] + [[k, v['n'], f"{v['differ']} ({pct(v['differ'], v['n'])})"] for k, v in j['per_split'].items()], [2.0, 2.0, 2.5])
doc.add_heading('4. How to read it', 1)
bullets(['The two counts agree exactly in 44% of the frames and differ by one or two cells in another 40%. The difference is small for almost every frame: mean 0.42% of the count, and one frame in 893 above 5%.',
 'The dots are slightly lower than the manual counts overall (402 frames with fewer dots against 98 with more; net -848 cells, -0.28%).',
 'The largest difference (frame 8rr3: manual 251, dots 174, 77 cells) is a single frame; every other difference is at most 14 cells.',
 'The wording "has its own error" is accurate but should not be stretched: this reference noise is a fraction of a percent on average, far below the 4.9% mean absolute percentage error of the detectors against the manual counts (external data table). It does not explain that error; it only shows that the manual count is not a perfect gold standard either.',
 'The laboratory notes that manual counts were typed in by hand, so transposed digits or a wrong recorder entry are expected sources of single-frame differences; this explanation comes from the experts and cannot be tested from the table.'])
doc.add_heading('5. Open points', 1)
bullets(['The 30 frames of the "eval" split have no dot file; they are excluded from every dot-based number of the paper, which is why it reports 893 and not 923 frames.',
 'If a reviewer asks for the cause of the largest differences, the frames above can be sent to the annotators for checking.'])
doc.save('Evidence_external_dots_vs_manual_counts.docx')
