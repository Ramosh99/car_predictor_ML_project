"""
Converts report/report.md into report/report.docx using python-docx + markdown.
Run from project root:
    python report/convert_to_word.py
"""
import re
import os
from docx import Document
from docx.shared import Pt, RGBColor, Inches, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

MD_PATH   = 'report/report.md'
OUT_PATH  = 'report/report.docx'
PLOT_DIR  = 'src/plots'

# ── Helpers ────────────────────────────────────────────────────────────────────

def set_heading_style(para, level):
    """Map heading level to Word built-in heading styles."""
    style_map = {1: 'Heading 1', 2: 'Heading 2', 3: 'Heading 3', 4: 'Heading 4'}
    para.style = style_map.get(level, 'Heading 4')

def add_horizontal_rule(doc):
    p = doc.add_paragraph()
    pPr = p._p.get_or_add_pPr()
    pBdr = OxmlElement('w:pBdr')
    bottom = OxmlElement('w:bottom')
    bottom.set(qn('w:val'), 'single')
    bottom.set(qn('w:sz'), '6')
    bottom.set(qn('w:space'), '1')
    bottom.set(qn('w:color'), 'AAAAAA')
    pBdr.append(bottom)
    pPr.append(pBdr)
    return p

def parse_inline(run_text, para):
    """Handle **bold** and `code` inline within a paragraph."""
    # Split by bold (**text**) and inline code (`text`)
    pattern = re.compile(r'(\*\*.*?\*\*|`[^`]+`)')
    parts = pattern.split(run_text)
    for part in parts:
        if part.startswith('**') and part.endswith('**'):
            run = para.add_run(part[2:-2])
            run.bold = True
        elif part.startswith('`') and part.endswith('`'):
            run = para.add_run(part[1:-1])
            run.font.name = 'Courier New'
            run.font.size = Pt(9)
        else:
            if part:
                para.add_run(part)

def add_table(doc, lines):
    """Parse a markdown table and add it as a Word table."""
    rows = [l.strip() for l in lines if l.strip() and not re.match(r'^[\|\-\: ]+$', l.strip())]
    if not rows:
        return

    parsed = []
    for row in rows:
        cells = [c.strip() for c in row.strip('|').split('|')]
        parsed.append(cells)

    if not parsed:
        return

    num_cols = max(len(r) for r in parsed)
    table = doc.add_table(rows=len(parsed), cols=num_cols)
    table.style = 'Table Grid'

    for i, row_data in enumerate(parsed):
        row = table.rows[i]
        for j, cell_text in enumerate(row_data):
            if j >= len(row.cells):
                break
            cell = row.cells[j]
            cell.text = ''
            para = cell.paragraphs[0]
            # Header row bold
            run = para.add_run(cell_text)
            if i == 0:
                run.bold = True
            para.paragraph_format.space_after = Pt(2)
            para.paragraph_format.space_before = Pt(2)

def add_image_if_exists(doc, label):
    """Try to insert a plot image based on its label."""
    name_map = {
        'residual_plot': 'residual_plot.png',
        'residual_distribution': 'residual_distribution.png',
        'feature_importance': 'feature_importance.png',
        'shap_summary': 'shap_summary.png',
        'shap_bar': 'shap_bar.png',
        'partial_dependence': 'partial_dependence.png',
    }
    for key, fname in name_map.items():
        if key in label.lower():
            path = os.path.join(PLOT_DIR, fname)
            if os.path.exists(path):
                try:
                    doc.add_picture(path, width=Inches(5.5))
                    cap = doc.add_paragraph(f'Figure: {fname}')
                    cap.style = 'Caption' if 'Caption' in [s.name for s in doc.styles] else 'Normal'
                    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                except Exception as e:
                    doc.add_paragraph(f'[Image: {path}]')
            break

# ── Main Conversion ───────────────────────────────────────────────────────────

def convert(md_path, out_path):
    doc = Document()

    # Page margins
    for section in doc.sections:
        section.top_margin    = Cm(2.5)
        section.bottom_margin = Cm(2.5)
        section.left_margin   = Cm(3.0)
        section.right_margin  = Cm(2.5)

    # Default body font
    style = doc.styles['Normal']
    style.font.name = 'Calibri'
    style.font.size = Pt(11)

    with open(md_path, encoding='utf-8') as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        line = lines[i].rstrip('\n')

        # ── Horizontal rule ──────────────────────────────────────────────────
        if re.match(r'^---+$', line.strip()):
            add_horizontal_rule(doc)
            i += 1
            continue

        # ── Headings ─────────────────────────────────────────────────────────
        heading_match = re.match(r'^(#{1,4})\s+(.*)', line)
        if heading_match:
            level = len(heading_match.group(1))
            text  = heading_match.group(2)
            para  = doc.add_paragraph()
            set_heading_style(para, level)
            parse_inline(text, para)
            i += 1
            continue

        # ── Markdown table ───────────────────────────────────────────────────
        if line.strip().startswith('|'):
            table_lines = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                table_lines.append(lines[i])
                i += 1
            add_table(doc, table_lines)
            doc.add_paragraph()
            continue

        # ── Fenced code block ────────────────────────────────────────────────
        if line.strip().startswith('```'):
            i += 1
            code_lines = []
            while i < len(lines) and not lines[i].strip().startswith('```'):
                code_lines.append(lines[i].rstrip('\n'))
                i += 1
            i += 1  # closing ```
            para = doc.add_paragraph('\n'.join(code_lines))
            para.style = 'Normal'
            for run in para.runs:
                run.font.name = 'Courier New'
                run.font.size = Pt(9)
            # Light grey background shading
            pPr = para._p.get_or_add_pPr()
            shd = OxmlElement('w:shd')
            shd.set(qn('w:val'), 'clear')
            shd.set(qn('w:color'), 'auto')
            shd.set(qn('w:fill'), 'F2F2F2')
            pPr.append(shd)
            continue

        # ── Bullet / list items ──────────────────────────────────────────────
        bullet_match = re.match(r'^(\s*)[*\-]\s+(.*)', line)
        if bullet_match:
            indent = len(bullet_match.group(1)) // 2
            text   = bullet_match.group(2)
            style  = 'List Bullet 2' if indent > 0 else 'List Bullet'
            para   = doc.add_paragraph(style=style)
            parse_inline(text, para)
            i += 1
            continue

        # ── Bold-only line (used as mini-headers) ────────────────────────────
        bold_line = re.match(r'^\*\*(.+)\*\*:?\s*$', line.strip())
        if bold_line:
            para = doc.add_paragraph()
            run  = para.add_run(bold_line.group(1))
            run.bold = True
            i += 1
            continue

        # ── Figure reference lines (insert image) ────────────────────────────
        if line.strip().startswith('*(src/plots/') or 'src/plots/' in line:
            add_image_if_exists(doc, line)
            i += 1
            continue

        # ── Blank line ───────────────────────────────────────────────────────
        if not line.strip():
            i += 1
            continue

        # ── Normal paragraph ─────────────────────────────────────────────────
        para = doc.add_paragraph()
        para.paragraph_format.space_after = Pt(6)
        parse_inline(line.strip(), para)
        i += 1

    doc.save(out_path)
    print(f'Word document saved: {out_path}')


if __name__ == '__main__':
    convert(MD_PATH, OUT_PATH)
