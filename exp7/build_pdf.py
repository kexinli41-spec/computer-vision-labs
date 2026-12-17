"""把同目录中的 Markdown 报告及窗口截图排成 A4 PDF。"""
from pathlib import Path
import re
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.lib.utils import ImageReader

ROOT = Path(__file__).resolve().parent
DEST = ROOT / 'output/pdf/实验七报告.pdf'
DEST.parent.mkdir(parents=True, exist_ok=True)
FONT = Path('C:/Windows/Fonts')
for name, file in [('Ya', 'msyh.ttc'), ('YaB', 'msyhbd.ttc')]:
    pdfmetrics.registerFont(TTFont(name, str(FONT / file), subfontIndex=0))
W, H = A4
L = 48
R = W - L
WIDTH = R - L
NAVY, INK, TEAL, SUB, RULE = map(HexColor, ['#183750','#24394a','#00756c','#4d6677','#c2d4df'])
SIZES = [331, 382, WIDTH, 472, WIDTH, 390, WIDTH]
doc = Canvas(str(DEST), pagesize=A4)
doc.setAuthor('王泽同')
doc.setTitle('实验七　ResNet-18 残差网络与迁移学习')


def text(x, y, s, size, color=INK, font='Ya', align='left'):
    doc.setFillColor(color)
    doc.setFont(font, size)
    {'left': doc.drawString, 'center': doc.drawCentredString, 'right': doc.drawRightString}[align](x, y, s)


def rule(y, color=RULE):
    doc.setStrokeColor(color)
    doc.setLineWidth(.55)
    doc.line(L, y, R, y)


def page_start(i, total):
    text(L, H-33, '计算机视觉   /   实验报告', 9.2, TEAL, 'YaB')
    text(R, H-33, 'Fashion-MNIST      /      ResNet-18', 9.2, SUB, align='right')
    rule(H-43)
    rule(44)
    text(L, 26, '人工智能241      王泽同      202410315010', 9, SUB)
    text(R, 26, f'{i:02}    /    {total:02}', 9, TEAL, 'YaB', 'right')
    return H - 58


def table(block, y):
    data = [line.strip('|').split('|') for line in block.splitlines() if '---' not in line]
    widths = [88, 111, 100, 100, WIDTH-399]
    for i, row in enumerate(data):
        doc.setFillColor(HexColor('#e3eff1' if i == 0 else '#f5f8fa' if i % 2 == 0 else '#ffffff'))
        doc.rect(L, y-20, WIDTH, 20, fill=True, stroke=False)
        x = L
        for w, val in zip(widths, row):
            text(x + w/2, y-14, val.strip(), 10, NAVY, 'YaB' if i == 0 else 'Ya', 'center')
            x += w
        y -= 20
    rule(y)
    return y - 9


def paragraph(s, y):
    s = re.sub(r'\[([^]]+)\]\([^)]+\)', r'\1', s).replace('`','')
    sty = ParagraphStyle('p', fontName='Ya', fontSize=10.6, textColor=INK,
                         leading=17.6, wordWrap='CJK', alignment=4)
    p = Paragraph(s, sty)
    _, h = p.wrap(WIDTH, H)
    p.drawOn(doc, L, y-h)
    return y-h-8


def render(blocks, index, total):
    y = page_start(index, total)
    for n, block in enumerate(blocks):
        if block.startswith('# '):
            text(L, y-21, block[2:], 21, NAVY, 'YaB')
            y -= 33
        elif index == 1 and n == 1:
            text(L, y-10, block, 10.5, SUB)
            y -= 23
        elif block.startswith('## '):
            s = block[3:]
            doc.bookmarkPage(s)
            doc.addOutlineEntry(s, s, level=0)
            text(L, y-16, s, 14.6, TEAL, 'YaB')
            y -= 25
        elif block.startswith('### '):
            text(L, y-13, block[4:], 12.3, NAVY, 'YaB')
            y -= 22
        elif block.startswith('|'):
            y = table(block, y)
        elif block.startswith('!['):
            name = re.search(r'\((.+)\)', block).group(1)
            im = ImageReader(str(ROOT / name))
            iw, ih = im.getSize()
            w = SIZES[int(Path(name).stem[:2])-1]
            h = w * ih / iw
            doc.drawImage(im, (W-w)/2, y-h-2, w, h)
            y -= h+4
        elif block.startswith('*') and block.endswith('*'):
            text(W/2, y-11, block[1:-1], 9.1, SUB, 'Ya', 'center')
            y -= 24
        else:
            y = paragraph(block, y)
    print('page', index, 'bottom margin (pt)', round(y+8,1))
    assert y >= 44, f'第 {index} 页超出排版区域'
    doc.showPage()


source = (ROOT / '实验七报告.md').read_text(encoding='utf-8-sig').strip()
source = source.split('## 附录')[0].strip()
pages = source.split('\n\n---\n\n')
for i, page in enumerate(pages, 1):
    render(page.strip().split('\n\n'), i, len(pages))
doc.save()




