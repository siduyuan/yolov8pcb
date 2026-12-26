# -*- coding: utf-8 -*-
"""生成《基于 YOLOv8 的 PCB 六类缺陷检测系统》16 页终稿 DOCX。

作者：思渡鸢（孙德勇，2023203754）
运行环境：python-docx、Pillow（构建 DOCX）；PDF 由办公套件转换得到。
用法：python report/build_report_brief.py
说明：终稿采用连续排版，无目录域；图表素材在 report/assets/。
"""
import json, os, re, sys
from pathlib import Path
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_TAB_ALIGNMENT, WD_TAB_LEADER, WD_BREAK
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"
ASSETS = REPORT / "assets"
DOCX_PATH = REPORT / "基于YOLOv8的PCB六类缺陷检测系统结项报告-孙德勇-2023203754-终稿.docx"
PDF_PATH = DOCX_PATH.with_suffix(".pdf")
PAGE_MAP_PATH = REPORT / "page_map.json"
TOC_ENTRIES_PATH = REPORT / "toc_entries.json"
PAGE_MAP = json.loads(PAGE_MAP_PATH.read_text(encoding="utf-8")) if PAGE_MAP_PATH.exists() else {}

# palette
INK = RGBColor(0x16, 0x2E, 0x38)
NAVY = RGBColor(0x10, 0x3F, 0x4A)
TEAL = RGBColor(0x0E, 0x7C, 0x77)
TEAL_DARK = RGBColor(0x0B, 0x5F, 0x5D)
MUTED = RGBColor(0x5E, 0x75, 0x7C)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BLACK = RGBColor(0x1A, 0x1A, 0x1A)
BODY_PT = 10.5
BODY_FONT_CN = "宋体"
HEAD_FONT_CN = "微软雅黑"
LATIN = "Times New Roman"
CONTENT_W = 15.6
ONLINE_URL = "https://ssw.sdy20h.cn/yolov8/"
GITHUB_URL = "https://github.com/siduyuan/yolov8pcb"
AUTHOR_LINE = "思渡鸢（孙德勇，2023203754）"

toc_entries = []


# --------------------------------------------------------------------------- low-level helpers
def set_run_fonts(run, cn=BODY_FONT_CN, latin=LATIN, size=None, bold=None, color=None):
    run.font.name = latin
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts"); rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), latin); rfonts.set(qn("w:hAnsi"), latin)
    rfonts.set(qn("w:eastAsia"), cn); rfonts.set(qn("w:cs"), latin)
    if size is not None: run.font.size = Pt(size)
    if bold is not None: run.bold = bold
    if color is not None: run.font.color.rgb = color


def set_style_font(style, cn, latin=LATIN, size=None, bold=None, color=None):
    style.font.name = latin
    if size is not None: style.font.size = Pt(size)
    if bold is not None: style.font.bold = bold
    if color is not None: style.font.color.rgb = color
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts"); rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), latin); rfonts.set(qn("w:hAnsi"), latin)
    rfonts.set(qn("w:eastAsia"), cn); rfonts.set(qn("w:cs"), latin)


def shade_cell(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    for e in tcPr.findall(qn("w:shd")):
        tcPr.remove(e)
    shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def set_cell_margins(cell, top=55, bottom=55, left=95, right=95):
    tcPr = cell._tc.get_or_add_tcPr()
    mar = OxmlElement("w:tcMar")
    for k, v in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        el = OxmlElement("w:" + k); el.set(qn("w:w"), str(v)); el.set(qn("w:type"), "dxa"); mar.append(el)
    tcPr.append(mar)


def set_table_borders(table, color="B8D2D8", sz="4"):
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement("w:" + edge); el.set(qn("w:val"), "single"); el.set(qn("w:sz"), sz); el.set(qn("w:space"), "0"); el.set(qn("w:color"), color)
        borders.append(el)
    tblPr.append(borders)


def row_no_split(row, header=False):
    trPr = row._tr.get_or_add_trPr()
    cs = OxmlElement("w:cantSplit"); cs.set(qn("w:val"), "true"); trPr.append(cs)
    if header:
        th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true"); trPr.append(th)


def para_bottom_border(p, color="138A85", sz="14", space="6"):
    pPr = p._p.get_or_add_pPr()
    pbdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom"); bottom.set(qn("w:val"), "single"); bottom.set(qn("w:sz"), sz); bottom.set(qn("w:space"), space); bottom.set(qn("w:color"), color)
    pbdr.append(bottom); pPr.append(pbdr)


def add_field(paragraph, instruction, placeholder="1"):
    run = paragraph.add_run()
    fc1 = OxmlElement("w:fldChar"); fc1.set(qn("w:fldCharType"), "begin")
    it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = " " + instruction + " "
    fc2 = OxmlElement("w:fldChar"); fc2.set(qn("w:fldCharType"), "separate")
    tx = OxmlElement("w:t"); tx.text = placeholder
    fc3 = OxmlElement("w:fldChar"); fc3.set(qn("w:fldCharType"), "end")
    run._r.append(fc1); run._r.append(it); run._r.append(fc2); run._r.append(tx); run._r.append(fc3)
    return run


RICH_RE = re.compile(r"(\*\*.*?\*\*|`[^`]+`)")


def add_rich(paragraph, text, size=None, color=None, cn=BODY_FONT_CN, latin=LATIN):
    for tok in RICH_RE.split(text):
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            r = paragraph.add_run(tok[2:-2]); set_run_fonts(r, cn=cn, latin=latin, size=size, bold=True, color=color)
        elif tok.startswith("`") and tok.endswith("`"):
            r = paragraph.add_run(tok[1:-1]); set_run_fonts(r, cn="微软雅黑", latin="Consolas", size=(size or BODY_PT) - 1.2, color=TEAL_DARK)
        else:
            r = paragraph.add_run(tok); set_run_fonts(r, cn=cn, latin=latin, size=size, color=color)
    return paragraph


def add_link(paragraph, text, url, size=None):
    """在段落中插入真正可点击的外部超链接；后面另用普通文字给出网址。"""
    r = paragraph.add_run(text)
    set_run_fonts(r, cn=HEAD_FONT_CN, latin=LATIN, size=size or BODY_PT, color=TEAL_DARK)
    r.font.underline = True
    rid = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
    hl = OxmlElement("w:hyperlink")
    hl.set(qn("r:id"), rid)
    r._r.addprevious(hl)
    hl.append(r._r)
    return r


def P(text="", indent=True, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=None, color=None, bold=False, before=None, after=None, line=None, keep=False):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.first_line_indent = Pt(BODY_PT * 2) if indent else Pt(0)
    if before is not None: pf.space_before = Pt(before)
    if after is not None: pf.space_after = Pt(after)
    if line is not None: pf.line_spacing = line
    if keep: pf.keep_with_next = True
    if text:
        add_rich(p, text, size=size, color=color)
        if bold:
            for r in p.runs: r.bold = True
    return p


def center(text, size=12, color=INK, bold=False, before=0, after=0, cn=HEAD_FONT_CN, latin=LATIN, italic=False):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format; pf.first_line_indent = Pt(0); pf.space_before = Pt(before); pf.space_after = Pt(after)
    r = p.add_run(text); set_run_fonts(r, cn=cn, latin=latin, size=size, bold=bold, color=color); r.italic = italic
    return p


def register(level, text):
    toc_entries.append({"level": level, "text": text})


def H1(text):
    p = doc.add_heading(text, level=1); register(1, text)
    para_bottom_border(p, color="138A85", sz="10", space="5")
    return p


def H2(text):
    p = doc.add_heading(text, level=2); register(2, text); return p


def H3(text):
    return doc.add_heading(text, level=3)


def bullet(text, marker="•"):
    p = P("", indent=False, after=1)
    p.paragraph_format.left_indent = Cm(0.74); p.paragraph_format.first_line_indent = Cm(-0.4)
    r = p.add_run(marker + " "); set_run_fonts(r, size=BODY_PT, color=TEAL_DARK, bold=True)
    add_rich(p, text)
    return p


TABLE_NO = 0
FIG_NO = 0
CHAPTER = 0


def table_caption(title):
    global TABLE_NO
    TABLE_NO += 1
    label = "表 %d-%d　%s" % (CHAPTER, TABLE_NO, title)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0); p.paragraph_format.space_before = Pt(5); p.paragraph_format.space_after = Pt(3); p.paragraph_format.keep_with_next = True
    r = p.add_run(label); set_run_fonts(r, cn=HEAD_FONT_CN, latin=HEAD_FONT_CN, size=10, bold=True, color=NAVY)
    return p


def add_table(title, headers, rows, widths=None, font_size=9.4, first_left=True, highlight=None, note=None, keep_together=True):
    table_caption(title)
    highlight = set(highlight or [])
    t = doc.add_table(rows=1, cols=len(headers)); t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    set_table_borders(t)
    hdr = t.rows[0]; row_no_split(hdr, header=True)
    for i, h in enumerate(headers):
        c = hdr.cells[i]; shade_cell(c, "135F66"); set_cell_margins(c); c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        if widths: c.width = Cm(widths[i])
        p = c.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Pt(0); p.paragraph_format.space_after = Pt(0); p.paragraph_format.space_before = Pt(0); p.paragraph_format.line_spacing = 1.08
        r = p.add_run(h); set_run_fonts(r, cn=HEAD_FONT_CN, latin=HEAD_FONT_CN, size=font_size, bold=True, color=WHITE)
    for ri, row in enumerate(rows):
        tr = t.add_row(); row_no_split(tr)
        for ci, val in enumerate(row):
            c = tr.cells[ci]; set_cell_margins(c); c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if widths: c.width = Cm(widths[ci])
            if ri in highlight: shade_cell(c, "E5F4F1")
            elif ri % 2 == 1: shade_cell(c, "F4F9FA")
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (ci == 0 and first_left) else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Pt(0); p.paragraph_format.space_after = Pt(0); p.paragraph_format.space_before = Pt(0); p.paragraph_format.line_spacing = 1.08
            r = p.add_run(str(val)); set_run_fonts(r, cn=HEAD_FONT_CN if ri in highlight else BODY_FONT_CN, latin="Consolas" if re.fullmatch(r"[0-9.,%+ /×ms\-]+", str(val)) else LATIN, size=font_size, bold=(ri in highlight), color=BLACK)
    if widths:
        for i, w in enumerate(widths): t.columns[i].width = Cm(w)
    if keep_together:
        # Keep all rows on one page: every row except the last asks to stay with the next row.
        for tr in t.rows[:-1]:
            for c in tr.cells:
                for pp in c.paragraphs:
                    pp.paragraph_format.keep_with_next = True
    if note:
        if keep_together:
            # 表后注释与表格最后一行同页，避免注释被单独挤到下一页。
            for c in t.rows[-1].cells:
                for pp in c.paragraphs:
                    pp.paragraph_format.keep_with_next = True
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.first_line_indent = Pt(0); p.paragraph_format.space_before = Pt(2); p.paragraph_format.space_after = Pt(4); p.paragraph_format.line_spacing = 1.15
        r = p.add_run(note); set_run_fonts(r, cn=BODY_FONT_CN, latin=LATIN, size=8.6, color=MUTED)
    else:
        doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return t


def figure(path, title, width_cm=15.0, note=None):
    global FIG_NO
    FIG_NO += 1
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format; pf.first_line_indent = Pt(0); pf.space_before = Pt(5); pf.space_after = Pt(2); pf.keep_with_next = True
    run = p.add_run(); run.add_picture(str(ASSETS / path), width=Cm(width_cm))
    cp = doc.add_paragraph(); cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.first_line_indent = Pt(0); cp.paragraph_format.space_before = Pt(1); cp.paragraph_format.space_after = Pt(3)
    r = cp.add_run("图 %d-%d　%s" % (CHAPTER, FIG_NO, title)); set_run_fonts(r, cn=HEAD_FONT_CN, latin=HEAD_FONT_CN, size=10, bold=True, color=NAVY)
    if note:
        np_ = doc.add_paragraph(); np_.alignment = WD_ALIGN_PARAGRAPH.CENTER
        np_.paragraph_format.first_line_indent = Pt(0); np_.paragraph_format.space_after = Pt(5)
        rr = np_.add_run(note); set_run_fonts(rr, cn=BODY_FONT_CN, latin=LATIN, size=8.6, color=MUTED)
    return p


def chapter(n, title):
    global CHAPTER, TABLE_NO, FIG_NO
    CHAPTER = n; TABLE_NO = 0; FIG_NO = 0
    return H1("第%d章　%s" % (n, title))


doc = Document()
# ---------------------------------------------------------------- global document setup
sec = doc.sections[0]
sec.page_width = Cm(21.0); sec.page_height = Cm(29.7)
sec.top_margin = Cm(2.45); sec.bottom_margin = Cm(2.25); sec.left_margin = Cm(2.7); sec.right_margin = Cm(2.7)
sec.header_distance = Cm(1.15); sec.footer_distance = Cm(1.05)
sec.different_first_page_header_footer = True

# Normal body style
normal = doc.styles["Normal"]
set_style_font(normal, BODY_FONT_CN, LATIN, BODY_PT, color=BLACK)
npf = normal.paragraph_format
npf.line_spacing = 1.5; npf.space_before = Pt(0); npf.space_after = Pt(2); npf.first_line_indent = Pt(BODY_PT * 2)
npf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

# Heading styles
for name, size, before, after, color in (("Heading 1", 16, 2, 12, NAVY), ("Heading 2", 12.5, 11, 5, TEAL_DARK), ("Heading 3", 11, 8, 3, INK)):
    st = doc.styles[name]
    set_style_font(st, HEAD_FONT_CN, "Arial", size, True, color)
    pf = st.paragraph_format; pf.first_line_indent = Pt(0); pf.space_before = Pt(before); pf.space_after = Pt(after); pf.line_spacing = 1.3; pf.keep_with_next = True
    if name == "Heading 1":
        pf.page_break_before = True
        # bottom rule through paragraph border on each heading instance later
    st.font.italic = False

# Custom styles
st_toc1 = doc.styles.add_style("TOC Entry 1", WD_STYLE_TYPE.PARAGRAPH)
set_style_font(st_toc1, HEAD_FONT_CN, "Arial", 10.8, True, NAVY)
st_toc1.paragraph_format.first_line_indent = Pt(0); st_toc1.paragraph_format.space_before = Pt(3.5); st_toc1.paragraph_format.space_after = Pt(0); st_toc1.paragraph_format.line_spacing = 1.22
st_toc2 = doc.styles.add_style("TOC Entry 2", WD_STYLE_TYPE.PARAGRAPH)
set_style_font(st_toc2, BODY_FONT_CN, LATIN, 10.2, False, BLACK)
st_toc2.paragraph_format.first_line_indent = Pt(0); st_toc2.paragraph_format.left_indent = Cm(0.72); st_toc2.paragraph_format.space_before = Pt(0); st_toc2.paragraph_format.space_after = Pt(0); st_toc2.paragraph_format.line_spacing = 1.24

# Header / footer for pages after the cover
hdr = sec.header
hp = hdr.paragraphs[0]; hp.text = ""
hp.paragraph_format.tab_stops.add_tab_stop(Cm(CONTENT_W), WD_TAB_ALIGNMENT.RIGHT)
hp.paragraph_format.first_line_indent = Pt(0); hp.paragraph_format.space_after = Pt(2)
r = hp.add_run("基于 YOLOv8 的 PCB 六类缺陷检测系统"); set_run_fonts(r, cn=HEAD_FONT_CN, latin=HEAD_FONT_CN, size=8.5, color=MUTED)
r = hp.add_run("\t课程设计结项报告"); set_run_fonts(r, cn=HEAD_FONT_CN, latin=HEAD_FONT_CN, size=8.5, color=MUTED)
para_bottom_border(hp, color="B8D2D8", sz="4", space="2")
ftr = sec.footer
fp = ftr.paragraphs[0]; fp.text = ""; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
fp.paragraph_format.first_line_indent = Pt(0)
r = fp.add_run("—  "); set_run_fonts(r, cn=BODY_FONT_CN, latin=LATIN, size=9, color=MUTED)
r = add_field(fp, " PAGE ", "2"); set_run_fonts(r, cn=BODY_FONT_CN, latin=LATIN, size=9, color=MUTED)
r = fp.add_run("  —"); set_run_fonts(r, cn=BODY_FONT_CN, latin=LATIN, size=9, color=MUTED)

cp = doc.core_properties
cp.title = "基于 YOLOv8 的 PCB 六类缺陷检测系统设计与实现——课程设计结项报告"
cp.author = AUTHOR_LINE; cp.last_modified_by = AUTHOR_LINE; cp.subject = "课程设计（项目二）结项报告终稿"; cp.keywords = "YOLOv8, PCB缺陷检测, DeepPCB, 推理分辨率, ONNX Runtime, 思渡鸢"
cp.comments = "终稿，2026-12-26。作者：思渡鸢（孙德勇，2023203754）。数值来自本项目真实训练日志、独立复测与浏览器端到端测试。"
cp.category = "课程结项报告"




# =========================================================================== 精简版正文
# 本文件由 build_report_brief.py 在精简版构建时追加；定位为小专业课结项作业，不写目录/长附录。
doc.styles["Heading 1"].paragraph_format.page_break_before = False
doc.styles["Heading 1"].paragraph_format.space_before = Pt(16)
doc.styles["Heading 1"].paragraph_format.space_after = Pt(8)


def sec(n, title):
    global CHAPTER, TABLE_NO, FIG_NO
    CHAPTER = n; TABLE_NO = 0; FIG_NO = 0
    return H1("%d　%s" % (n, title))


# --------------------------------------------------------------------------- 封面（简洁）
center("青岛大学 · 电子信息学院", 13, TEAL_DARK, True, before=54, after=4)
center("课 程 设 计（项目二）· 结 项 报 告", 10.5, MUTED, False, before=0, after=0)
for _ in range(3):
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
center("基于 YOLOv8 的", 24, INK, True, before=18, after=8, cn=HEAD_FONT_CN, latin="Arial")
center("PCB 六类缺陷检测系统", 30, NAVY, True, before=0, after=8, cn=HEAD_FONT_CN, latin="Arial")
center("设计与实现", 24, INK, True, before=0, after=14, cn=HEAD_FONT_CN, latin="Arial")
center("数据集处理  ·  模型训练与评估  ·  Web 检测演示", 11.5, TEAL_DARK, False, before=0, after=6)
sp = doc.add_paragraph(); sp.paragraph_format.space_after = Pt(0)
info = [("作者署名", "思渡鸢（孙德勇）"), ("学　　号", "2023203754"), ("学　　院", "电子信息学院"), ("指导教师", "徐　滨"), ("完成日期", "2026 年 12 月")]
t = doc.add_table(rows=0, cols=2); t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
for label, value in info:
    row = t.add_row(); row_no_split(row); c0, c1 = row.cells; c0.width = Cm(4.2); c1.width = Cm(7.2)
    for c, txt, is_label in ((c0, label, True), (c1, value, False)):
        set_cell_margins(c, top=78, bottom=78, left=80, right=80)
        pp = c.paragraphs[0]; pp.paragraph_format.first_line_indent = Pt(0); pp.paragraph_format.space_after = Pt(0); pp.paragraph_format.line_spacing = 1.15
        pp.alignment = WD_ALIGN_PARAGRAPH.RIGHT if is_label else WD_ALIGN_PARAGRAPH.CENTER
        rr = pp.add_run(txt); set_run_fonts(rr, cn=HEAD_FONT_CN, latin="Arial", size=11.2 if is_label else 12.5, bold=not is_label, color=MUTED if is_label else INK)
        if not is_label:
            tcPr = c._tc.get_or_add_tcPr(); bd = OxmlElement("w:tcBorders"); bt = OxmlElement("w:bottom")
            bt.set(qn("w:val"), "single"); bt.set(qn("w:sz"), "4"); bt.set(qn("w:space"), "0"); bt.set(qn("w:color"), "C3D9DD"); bd.append(bt); tcPr.append(bd)
doc.add_page_break()


# --------------------------------------------------------------------------- 摘要与关键词
center("基于 YOLOv8 的 PCB 六类缺陷检测系统", 18, NAVY, True, before=0, after=2, cn=HEAD_FONT_CN, latin="Arial")
center("课程设计（项目二）结项报告", 11, MUTED, False, before=0, after=12)
p = center("摘　要", 14, TEAL_DARK, True, before=0, after=6)
P("本项目使用 YOLOv8s 对 DeepPCB 电路板图像中的开路、短路、鼠咬、毛刺、杂铜、针孔六类缺陷进行检测与定位。主要完成了数据转换与划分、模型训练与测试、推理分辨率实验，以及离线单文件和在线服务端两种 Web 演示。最终权重在 640 输入下测试 mAP50 为 0.9816、mAP50-95 为 0.6976；仅将推理输入提高到 768（不重新训练）后，测试 mAP50 达到 0.9912、mAP50-95 达到 0.8013。在线页面使用 sdyserver 原生 ONNX Runtime CPU 推理，首屏约 0.5 秒、单张约 0.6 秒，并坚持原图无损上传。")
p = doc.add_paragraph(); p.paragraph_format.first_line_indent = Pt(0); p.paragraph_format.space_before = Pt(4)
r = p.add_run("关键词："); set_run_fonts(r, cn=HEAD_FONT_CN, latin=HEAD_FONT_CN, size=10.5, bold=True, color=TEAL_DARK)
r = p.add_run("PCB 缺陷检测；YOLOv8s；DeepPCB；迁移学习；Web 演示"); set_run_fonts(r, size=10.5, color=INK)


# --------------------------------------------------------------------------- 1 项目概述
sec(1, "项目概述")
P("印制电路板（PCB）在生产中可能出现开路、短路、鼠咬、毛刺、残铜和针孔等缺陷，这些缺陷会降低连接可靠性甚至导致整板报废。人工目检速度慢、标准不易统一；传统模板比对方法对光照、配准和板型较敏感。YOLOv8 一次前向即可输出缺陷类别、位置和置信度，适合作为本课程的检测算法。")
P("本文的任务是**目标检测**：输入一张 PCB 图像，输出每个缺陷的类别、置信度及边界框。完成的主要工作包括：① 将 DeepPCB 原始标注转换为 YOLO 格式，按 7:2:1 划分训练、验证、测试集；② 在纯 CPU 环境完成 YOLOv8s 迁移训练，并与 40 轮增强对照比较；③ 通过验证集筛选、测试集确认，发现提高推理输入至 768 能显著改善严格 IoU 定位精度；④ 将最佳权重导出为 ONNX，实现离线单文件和部署在自有服务器上的在线检测页面。")
pl = doc.add_paragraph(); pl.alignment = WD_ALIGN_PARAGRAPH.LEFT
pl.paragraph_format.first_line_indent = Pt(0); pl.paragraph_format.left_indent = Cm(0.25)
pl.paragraph_format.space_before = Pt(3); pl.paragraph_format.space_after = Pt(3); pl.paragraph_format.line_spacing = 1.3
add_rich(pl, "**项目链接：**　在线检测：")
add_link(pl, "在线检测工作台", ONLINE_URL)
add_rich(pl, "（" + ONLINE_URL + "）　｜　GitHub 仓库：")
add_link(pl, "GitHub 源码仓库", GITHUB_URL)
add_rich(pl, "（" + GITHUB_URL + "）")


# --------------------------------------------------------------------------- 2 相关技术简述
sec(2, "相关技术简述")
H2("2.1　YOLOv8s 与迁移学习")
P("YOLOv8s 由主干网络（Backbone）、特征融合颈部（Neck）和解耦检测头（Head）组成。主干通过卷积、C2f 模块和 SPPF 提取多尺度特征；颈部采用 PAN-FPN 融合，检测头为 Anchor-Free 结构。训练损失由分类二元交叉熵、CIoU 边界框损失和分布焦点损失 DFL 三部分加权组成。本文使用 COCO 预训练的 YOLOv8s 进行全参数迁移学习，输出层改为六类。")
H2("2.2　检测指标")
P("评测以预测框与标注框的 IoU 判断匹配：正确预测为 TP，误报为 FP，漏检为 FN。Precision=TP/(TP+FP)，Recall=TP/(TP+FN)，F1 为其调和平均。AP 是 P–R 曲线下面积，六类平均为 mAP。mAP@0.5 主要反映能否检出，mAP@0.50:0.95 在十个 IoU 阈值上平均，更强调边界框贴合精度。")
H2("2.3　推理流程")
P("一张图像进入模型前先转为 RGB，按比例缩放并用像素值 114 填充到正方形，再转为 [1,3,H,W] 的 float32 张量。网络一次前向输出各尺度、各位置的类别分数与边界框。后处理先以置信度阈值过滤低分候选，再按类别做非极大值抑制（NMS）：同类别中与高分框 IoU 超过阈值的重叠框被抑制，其余框还原到原图坐标。本文精度评测采用 conf=0.001 以计算完整的 P–R 曲线；Web 演示默认 conf=0.25、NMS IoU=0.70，用户可在界面上调整。")


# --------------------------------------------------------------------------- 3 数据集与预处理
sec(3, "数据集与预处理")
H2("3.1　数据来源与标注")
P("使用公开的 DeepPCB 数据集。原图经过二值化并裁剪为 640×640，带缺陷的图像均配有像素坐标标注。六类依次为 open（开路）、short（短路）、mousebite（鼠咬）、spur（毛刺）、copper（杂铜）、pin-hole（针孔），含义见表 3-1。")
add_table("DeepPCB 六类缺陷及编号映射", ["YOLO 编号", "英文名", "中文名", "典型形态与危害"], [
    ["0", "open", "开路", "走线断裂或缺失，导致电气连接中断"],
    ["1", "short", "短路", "相邻走线被多余铜桥接，造成信号串扰"],
    ["2", "mousebite", "鼠咬", "走线边缘局部蚀刻缺口，削弱载流面积"],
    ["3", "spur", "毛刺", "走线边缘突出的细小铜刺，可能引发电气隐患"],
    ["4", "copper", "杂铜 / 残铜", "应蚀刻去除却残留的孤立铜箔块，可能造成桥连"],
    ["5", "pin-hole", "针孔 / 缺孔", "铜箔或镀层中的微小孔洞，影响绝缘与焊接可靠性"],
], widths=[2.1, 2.45, 2.35, 8.7], font_size=9.0, note="注：DeepPCB 原始类别编号为 1..6，依次对应上表六类；代码统一减 1 转为 YOLO 0..5。")
P("原始标注每行形如 `x1,y1,x2,y2,type`，坐标为左上/右下像素位置。工程将类别减 1，并按下列公式转换为 YOLO 的归一化中心点与宽高（W=H=640）：")
center("cx = (x1 + x2) / (2W)　　cy = (y1 + y2) / (2H)　　w = (x2 − x1) / W　　h = (y2 − y1) / H", 9.6, INK, False, before=2, after=2)
P("转换后按 `class cx cy w h` 保存为与图像同名的 txt 文件，目录为 `dataset/images/{train,val,test}` 与 `dataset/labels/{train,val,test}`，六类名称写入 `dataset/data.yaml`。")
H2("3.2　数据质量检查与划分")
P("处理后共 1500 张带缺陷图像、10013 个标注框。逐张检查确认图像与标签一一对应，无缺失、空标签、越界坐标或重复文件，六类实例总数与原始标注一致。各训练、验证、测试集只包含带缺陷图像，原始无缺陷模板未参与训练和常规测试。数据划分及各类实例数见表 3-2、表 3-3。")
add_table("DeepPCB 处理后数据划分", ["子集", "图像数", "标注框数", "平均框数/图", "含有的板组数"], [
    ["训练集 train", "1050", "6975", "6.64", "11 / 11"],
    ["验证集 val", "300", "2034", "6.78", "11 / 11"],
    ["测试集 test", "150", "1004", "6.69", "11 / 11"],
    ["合计", "1500", "10013", "6.68", "11"],
], widths=[3.2, 2.7, 2.7, 3.0, 3.4], font_size=9.4, highlight={3}, note="注：由 dataset 独立统计；训练/验证/测试仅使用带缺陷图像，原始1501张无缺陷模板另用于误报测试。")
add_table("各子集六类缺陷实例数", ["类别", "训练集", "验证集", "测试集", "合计"], [
    ["open 开路", "1353", "385", "204", "1942"],
    ["short 短路", "1053", "311", "142", "1506"],
    ["mousebite 鼠咬", "1377", "381", "207", "1965"],
    ["spur 毛刺", "1126", "340", "159", "1625"],
    ["copper 杂铜", "1029", "308", "137", "1474"],
    ["pin-hole 针孔", "1037", "309", "155", "1501"],
    ["合计", "6975", "2034", "1004", "10013"],
], widths=[3.6, 2.7, 2.7, 2.7, 2.7], font_size=9.2, highlight={6}, note="注：六类在三子集中的分布总体均衡；测试集中 mousebite 与 open 的实例最多，short 较少。")
P("**划分与局限。** `prepare_dataset.py` 用固定随机种子 42 按图像随机打乱后 7:2:1 划分。按文件名前 5 位可识别出 11 个源板组，但三个子集都包含全部 11 个板组：150 张测试图的源板组在训练中出现过。虽然不存在完全重复的图像文件，同板走线结构相近，会使测试分数偏乐观。因此本文指标只表示同来源图像上的检测效果，不宣称对新板型的泛化能力；严格跨板评估需要按板组整组划分并从零重训。", indent=True)
H2("3.3　数据增强与推理预处理")
P("主实验训练时开启 mosaic=1.0 并在最后 10 轮关闭（close_mosaic=10），随机缩放 scale=0.5、平移 0.1、水平翻转 0.5、亮度扰动 hsv_v=0.3 和 Random Erasing 0.4；其余几何变换关闭。mosaic 将多张图拼接，增加小目标所在上下文的变化；Random Erasing 随机遮挡局部区域，促使模型不依赖单一纹理。验证与测试不使用随机增强。")
P("推理时只做确定性预处理：把图像等比缩放为目标尺寸并在四周填充，对本文 640×640 的正方形测试图，输入 640 时无需填充，输入 768 时相当于整图放大 1.2 倍。随后转为 RGB/255 的 float32 NCHW 张量。本文分别测试 640、768、960 三种推理尺寸。")


# --------------------------------------------------------------------------- 4 模型训练
sec(4, "模型训练")
H2("4.1　实验环境与训练设置")
P("课程建议 YOLOv8s 兼顾速度与精度。该模型约 11.1 M 参数，640 输入计算量约 28.4 GFLOPs，比 v8n 表达能力更强，又比 v8m 更适合纯 CPU 训练。初始权重为 COCO 预训练 `yolov8s.pt`，替换检测头为六类后全部参数微调，不使用冻结主干。实验环境见表 4-1。")
add_table("训练与推理实验环境", ["项目", "配置"], [
    ["处理器 / 训练设备", "Intel Core i5-13500H（16 逻辑线程）；纯 CPU，无独立 GPU"],
    ["软件版本", "Windows 11；Python 3.10.8；PyTorch 2.14.0+cpu；Ultralytics 8.4.193"],
    ["数据加载", "cache=ram；workers=0"],
    ["离线演示环境", "Chrome 159；ONNX Runtime Web 1.23.2（WASM 单线程）"],
    ["在线推理环境", "sdyserver：AMD Ryzen 5 2400G（4 核 8 线程）、Python 3.12.3；onnxruntime 1.23.2 CPUExecutionProvider，6 线程"],
], widths=[3.5, 12.1], font_size=8.9, note="注：训练环境与 args.yaml、权重 checkpoint 元数据一致；在线版推理在 sdyserver 的 ssw 进程内完成，离线版在浏览器内完成。")
P("主要超参数：输入 640×640，batch=8，共 100 轮；优化器 AdamW，初始学习率 lr0=0.001，线性退火到初始值的约 1%（lrf=0.01），权重衰减 0.0005，预热 3 轮，随机种子 0，确定性训练。训练分多次断点续训完成，累计约 17～18 小时，单轮约 10.7 分钟。")
H2("4.2　训练过程与最佳权重")
P("`runs/pcb_v8s_100/results.csv` 保留了完整的 1–100 轮记录，图 4-1 给出训练/验证损失和验证集 P、R、mAP 曲线。训练 box、cls、dfl 损失持续下降，说明模型在不断拟合；验证 P、R 与 mAP50 在前 20～30 轮快速升高后趋于饱和。但严格 IoU 下的 mAP50-95 与验证框损失波动明显，第 **79** 轮达到最高 0.6903，之后又回落，说明边界框的精细贴合程度并没有随训练损失下降而单调改善。")
figure("fig_training_curves.png", "100 轮主实验训练与验证曲线（Ultralytics 输出）", 15.0)
P("第 79 轮权重在验证集上 P=0.9818、R=0.9557、mAP50=0.9851、mAP50-95=0.6903。独立复测同权重在 640 验证集上 mAP50-95 为 0.6911，与训练记录仅差 0.0008，属于数值波动。该权重原样作为 `delivery/best.pt`，并在测试集上复测（见第 5 节）。")
H2("4.3　补充对照实验")
P("另外做了几组不改变主结论的补充实验。10 轮基线在测试集上 mAP50/mAP50-95 为 0.9614/0.6883，说明短训练即可学会大部分缺陷形态，但严格定位并不理想。40 轮对照关闭 mosaic 与 Random Erasing，从预训练权重重训；其最佳验证 mAP50-95 为 0.6899，与主实验 0.6903 几乎相同，训练曲线更平稳，但峰值没有提高。核对保存的 train_args 发现，该组 optimizer=auto 实际仍解析为 AdamW、lr0=0.001，并非代码注释中写的 0.0005，因此不能把稳定性改善归因于“降低学习率”。两种模型的关键结果见表 4-2。")
add_table("100 轮主实验与 40 轮增强对照", ["实验（实际生效配置）", "最佳轮", "验证 mAP50-95", "测试640 mAP50-95", "测试768 mAP50-95", "测试768 F1"], [
    ["100 轮：mosaic=1、erasing=0.4", "79", "0.6903", "0.6976", "0.8013", "0.9765"],
    ["40 轮：mosaic=0、erasing=0", "21", "0.6899", "0.7007", "0.7783", "0.9606"],
], widths=[5.6, 1.3, 2.05, 2.25, 2.25, 1.85], font_size=8.6, highlight={0}, note="注：两组实际均为 AdamW lr0=0.001；40 轮模型在 768 下 P=0.9550、R=0.9662、mAP50=0.9863，整体低于主模型的 0.9751/0.9779/0.9912。综合验证与测试结果，最终仍选 100 轮主模型。")
P("早期还在 640 输入下测试过 TTA（多尺度/翻转等增强推理后融合）与置信度阈值扫描。TTA 虽将 mAP50-95 从 0.6976 提高到 0.7279，但 P 从 0.9750 降到 0.9219、F1 从 0.9695 降到 0.9398，且推理要多遍前向，因此没有采用。阈值扫描中 conf 从 0.05 提高到 0.50，P 从 0.9750 升至 0.9841、R 从 0.9640 降至 0.9472；最佳 F1 0.9709 只比默认高 0.0014，说明单靠调阈值收益有限。最终主方案是普通推理、输入 768。")


# --------------------------------------------------------------------------- 5 实验结果与分析
sec(5, "实验结果与分析")
H2("5.1　推理输入分辨率实验")
P("固定使用同一份 100 轮最佳权重，不重新训练，仅改变推理时的 imgsz。先以验证集选择，再在测试集确认一次；不启用 TTA，AP 计算采用 conf=0.001、NMS IoU=0.7。结果见表 5-1。")
add_table("同一权重在不同推理尺寸下的整体指标", ["数据集", "输入", "P", "R", "mAP50", "mAP50-95", "F1", "CPU ms/张"], [
    ["验证集", "640", "0.9817", "0.9557", "0.9851", "0.6911", "0.9685", "139.1"],
    ["验证集", "768", "0.9796", "0.9774", "0.9868", "0.7942", "0.9785", "197.2"],
    ["验证集", "960", "0.9821", "0.9673", "0.9869", "0.7960", "0.9746", "300.9"],
    ["测试集", "640", "0.9750", "0.9640", "0.9816", "0.6976", "0.9695", "138.4"],
    ["测试集", "768", "0.9751", "0.9779", "0.9912", "0.8013", "0.9765", "192.8"],
    ["测试集", "960", "0.9639", "0.9686", "0.9902", "0.8045", "0.9662", "303.6"],
], widths=[2.0, 1.25, 1.55, 1.55, 1.65, 2.0, 1.55, 2.05], font_size=9.0, highlight={4}, keep_together=True, note="注：普通推理；640 的验证集训练记录为0.9851/0.6903，本表为独立复测0.9851/0.6911，差0.0008。耗时来自 Ultralytics 日志的推理阶段（不含预处理），随机器负载小幅波动。")
figure("fig_resolution_comparison.png", "推理分辨率对严格定位精度与 CPU 推理耗时的影响（同一权重）", 15.0)
P("从表 5-1 可见，**只把推理输入从 640 提高到 768，测试 mAP50-95 提高了 0.1037，mAP50 从 0.9816 提高到 0.9912，P 基本不变，R 和 F1 也上升，而单张 CPU 推理耗时只从约 139 ms 增至 197 ms。** 提高输入分辨率相当于让检测头在更细的空间网格上回归边界，因此 mAP50 已接近饱和时，严格 IoU 定位仍有很大提升空间。960 的 mAP50-95 只比 768 再高 0.0032，但 P、F1 下降且耗时增加约 1.5 倍，因此最终选择 **768**。原“0.69 是精度上限”的判断被该实验否定：它只是 640 推理下的验证峰值；同时这一提升不改变 3 节所述的数据划分局限。")
H2("5.2　逐类结果与误差分析")
P("测试集六类在 640 与 768 下的 AP 见表 5-2。")
add_table("测试集逐类 AP：640 与 768 推理对比", ["类别", "AP50@640", "AP50-95@640", "AP50@768", "AP50-95@768", "提升"], [
    ["open 开路", "0.9848", "0.6508", "0.9944", "0.7518", "+0.1010"],
    ["short 短路", "0.9813", "0.6570", "0.9927", "0.7217", "+0.0647"],
    ["mousebite 鼠咬", "0.9765", "0.6768", "0.9841", "0.7836", "+0.1068"],
    ["spur 毛刺", "0.9788", "0.6541", "0.9907", "0.7704", "+0.1163"],
    ["copper 杂铜", "0.9841", "0.7968", "0.9909", "0.8936", "+0.0968"],
    ["pin-hole 针孔", "0.9842", "0.7503", "0.9943", "0.8867", "+0.1364"],
    ["六类均值 mAP", "0.9816", "0.6976", "0.9912", "0.8013", "+0.1037"],
], widths=[3.2, 2.1, 2.3, 2.1, 2.3, 2.3], font_size=9.1, highlight={6})
P("六类 AP50-95 全部提升。768 下铜箔与针孔表现最好（0.8936、0.8867），鼠咬与毛刺次之，开路与短路较低（0.7518、0.7217）；短路仍是严格定位最弱的类别。类别之间相互混淆较少，但背景被误判为缺陷的情况更值得注意。")
figure("fig_test768_confusion_normalized.png", "768 测试推理下的归一化混淆矩阵（横轴为真实类别，纵轴为预测类别）", 12.4)
P("从图 5-2 可见，六类之间相互混淆很少，对角线大多在 0.97～1.00；但最右列背景被误判为缺陷的比例约 0.11～0.21，即相当一部分背景/正常结构实例被分成某一缺陷。这与后文无缺陷模板上出现误报相互印证：模型识别已知缺陷类型的能力较强，更突出的问题是把正常走线或背景判成缺陷。")
figure("fig_test768_pr_curve.png", "768 测试推理下六类的 Precision–Recall 曲线（AP 为曲线下面积）", 13.0)
P("图 5-3 的 P–R 曲线整体靠近右上角，说明在高召回时仍能保持较高精确率；严格 AP 相对较低的 short、open 等类别在召回继续提高时曲线下降更快，反映其边界更小或更模糊，低置信度候选框中定位较差的预测更多。")
figure("fig_test768_pred_batch.jpg", "768 测试推理的可视化样例：真实标注与预测框批量对照（Ultralytics 验证输出）", 13.2, note="注：测试图由 Ultralytics 自动排版，每格叠加真实框/预测框与类别置信度；可直观看到小目标定位与背景误报情况，数字较小不影响趋势判断。")
P("图 5-4 给出了若干测试图的标注框与预测框对照。大多数缺陷位置和类别都能对应，说明前面的高 AP 并非只来自统计巧合；同时也能观察到小缺陷的框边缘差异及少量背景误报。下面进一步用不含缺陷的干净模板专门检查误报。")
H2("5.3　无缺陷模板误报测试")
P("mAP 只在带缺陷图像上计算，不能反映“好板是否误报”。为此另外用 DeepPCB 原始无缺陷模板做压力测试：从 1501 张模板中固定种子随机抽 300 张，模型只要输出至少一个框就视为该图误报。该抽样只反映同源模板上的表现，不等同于未知现场的误报率。不同输入尺寸和置信度阈值下的结果见表 5-3。")
add_table("无缺陷模板抽样（n=300）上的误报观察", ["输入", "置信度条件", "出现至少一个框的图像", "比例", "输出框总数"], [
    ["640", "conf ≥ 0.25（默认）", "89 / 300", "29.67%", "136"],
    ["640", "conf ≥ 0.50", "42 / 300", "14.00%", "52"],
    ["768", "conf ≥ 0.25（默认）", "70 / 300", "23.33%", "97"],
    ["768", "conf ≥ 0.50", "29 / 300", "9.67%", "34"],
    ["768", "conf ≥ 0.80", "8 / 300", "2.67%", "—"],
], widths=[1.5, 4.2, 4.4, 2.4, 2.6], font_size=9.0, highlight={2, 3}, note="注：固定权重 best.pt；NMS IoU=0.70。640输入时conf=0.25误报图像89张；提高到768后同一默认阈值降到70张，但仍有23.33%。")
figure("fig_clean_template_false_alarms.png", "无缺陷模板抽样上的误报图像比例：提高输入分辨率可减少误报，但默认阈值下仍不低", 14.2)
P("可见提高分辨率后，768 的误报图像比例和总框数均低于 640（29.67%→23.33%，136→97），再次说明 768 在正样本精度与这张负样本抽样上都更好。但默认 conf=0.25 时仍有 70/300（23.33%）干净模板被画出至少一个框；把阈值提高到 0.50 降为 29/300（9.67%），提高到 0.80 才降至 8/300（2.67%）。因此模型适合作为“带缺陷图像上的定位与分类辅助工具”，不能直接当整板合格判定器。提高阈值能减少误报，却会同步降低真实缺陷召回；要根本改善，需要在训练中引入无缺陷/困难负样本，这不属于本次已完成工作。")
P("**局限性小结：** 当前为图像级随机划分，存在板组重叠，指标不能外推新板；训练与常规测试没有负样本；主要实验为单次训练、150 张测试集和单一种子，细小差异（如 768 与 960）不宜过度解读。")


# --------------------------------------------------------------------------- 6 Web 检测系统
sec(6, "Web 检测系统")
H2("6.1　总体实现")
P("为便于演示，将最佳权重导出为 ONNX（opset 12，静态输入 [1,3,768,768]，输出 [1,10,12096]，约 42.7 MB），实现了两种形态：")
bullet("**离线单文件版**：将 ONNX 模型、ONNX Runtime Web 的 WASM 运行时、界面和 4 个样例全部内嵌到一个约 72.5 MB 的 HTML 文件。用 Chrome/Edge 双击打开即可在本机浏览器内推理，无需联网或启动服务。")
_p = bullet("**在线版**：部署于 ")
add_link(_p, "在线检测工作台", ONLINE_URL)
add_rich(_p, "（" + ONLINE_URL + "）。第一版与离线版一样在浏览器内推理，需要下载模型和 WASM，首屏约 8.87 s、单张约 1.2 s。后来改为在 sdyserver 的 ssw 服务中运行原生 ONNX Runtime 1.23.2 CPU（6 线程）推理，页面只负责上传、绘制和交互：启动查询 `/yolov8/api/health`，上传图像后 POST 到 `/yolov8/api/detect`。服务器只加载同一份 ONNX，模型与执行进程常驻约 270–390 MB。")
P("页面支持点击/拖拽/粘贴上传（单张≤20 MB）、四个内置样例、置信度 conf 与 NMS IoU 滑块实时重检、六类着色框与置信度、六类计数、逐缺陷明细表、下载标注 PNG 和导出 JSON。离线版用浏览器 Canvas 与 WASM 绘制和推理；在线版由服务端返回检测框，浏览器只绘制与统计。")
figure("fig_system_architecture.png", "检测工作台总体架构：离线单文件在浏览器内推理（A）；在线版由 sdyserver 原生 CPU 推理（B）", 15.2)
figure("fig_web_offline.png", "离线单文件版在真实 Chrome 中运行：模型与 WASM 内嵌，六类综合样例输出 6 框", 14.8, note="注：离线版由 file:// 直接打开，无网络请求；此截图来自自动化真实 Chrome 回归。在线版的真实可见桌面操作截图见 6.4 节。")
H2("6.2　在线性能实测与无损上传")
add_table("在线版服务端加速前后对比（真实 Chrome）", ["指标", "旧版：浏览器 WASM", "现版：sdyserver 原生 CPU"], [
    ["首屏/页面就绪", "约 8.87 s（含下载模型与 WASM）", "约 0.48–0.58 s（3 次中位 0.498 s，约 18 倍）"],
    ["单张端到端", "约 1.2 s（受客户端 CPU 影响）", "0.57–0.67 s（服务端纯处理 0.44–0.49 s）"],
    ["首屏大文件下载", "ONNX 42.7 MB + WASM/JS 约 12 MB", "无；只需约 378 KB 页面和健康检查"],
    ["推理位置", "访问者浏览器（WASM 单线程）", "sdyserver 服务端（CPU 6 线程）"],
], widths=[2.6, 5.7, 7.1], font_size=8.8, highlight={1, 2}, note="注：测试环境 Windows 11、Chrome 159；网络经公网 HTTPS/CDN，延迟随网络与服务端负载略有波动。")
P("**原图无损上传。** Nginx 默认单请求上限约 1 MB，本次未改 Nginx 配置。页面不压缩、不缩放：≤650 KB 的图像原字节直接 POST；更大的原图由浏览器仅按 768 KB（786,432 B）切片，以同一上传 ID 逐片发送到 `/yolov8/api/detect`，每片低于 1 MB。服务端在内存中按索引重组原始字节，收齐全部分片后才检测；单张上限 20 MB、最多 64 片、120 s 过期，不落盘。实测 1,449,900 B PNG 被切成 786,432 B 与 663,468 B 两片，服务端返回 `uploadMode=chunked-lossless`、`uploadBytes=1,449,900`、`uploadChunks=2`，宽高与原图一致，端到端 1.339 s。")
P("**真实性验证。** Playwright 自动化对在线版完成首屏、四样例推理（输出 6/11/11/3 框）、难例调阈值（11→8 框）、大图两片无损上传、PNG/JSON 下载、移动端无横向溢出等回归；对重建后的离线版也在真实 Chrome 中验证了上传、滑条重检与导出。下表进一步说明压缩影响。")
H2("6.3　压缩对检测的影响")
P("旧版对 >650 KB 大图曾做等比缩放并 JPEG q90 压缩到≤650 KB。为判断是否影响检测，使用同一服务端与权重，对全部 150 张测试图模拟 JPEG 重编码，并对 1920×1920 无损 PNG 中 >650 KB 的 31 张按旧规则压缩（q90 后均≤650 KB，中位约369 KB）。以对应未压缩输入的检测框为参考，按同类且 IoU≥0.5 匹配，结果如下。")
add_table("JPEG 压缩对检测输出的影响（参考为未压缩输入预测）", ["情景", "样本", "框保留率", "匹配框 IoU", "置信度平均差", "坐标偏移"], [
    ["原图640 → JPEG q90 重编码", "150", "99.43%", "0.9915", "0.0029", "0.081 px"],
    ["原图640 → JPEG q50 强压缩", "150", "97.83%", "0.9155", "0.0162", "0.850 px"],
    ["1920无损PNG → 旧规则 q90（>650KB子集）", "31", "99.62%", "0.9974", "0.0012", "0.071 px"],
], widths=[5.3, 1.4, 2.2, 2.2, 2.4, 2.0], font_size=8.8, highlight={2}, note="注：保留率=与参考框匹配上的数量/参考框数；参考框总数分别为1058、1058、261。q90压缩后框数完全不变的图像为143/150、高分辨率子集30/31；q50为119/150。")
P("可见旧版实际采用的高质量 q90 对检测影响很小：参考框保留率约 99.4%～99.6%，匹配框 IoU 0.9915～0.9974，置信度平均变化不到 0.003，坐标平均偏移不到 0.1 像素。更强压缩 q50 则会使保留率降到 97.83%、IoU 降到 0.9155、置信度平均变化 0.016，产生可测但有限的退化。原始测试集 150 张文件本身全部≤650 KB（中位28.4 KB、最大130.2 KB），此前也是原样直传，所以已有 mAP 不受上传压缩影响。最终版已彻底移除压缩、改为原图分片无损上传，从源头消除该风险。")
H2("6.4　本机真实桌面操作与截图")
P("除自动化测试外，还在用户本机可见的 Microsoft Edge 中打开在线版，用桌面模拟鼠标点击内置「六类综合」样例完成一次真实操作并截取当前窗口。页面显示：输出 6 个框、六类各 1 个，平均置信度 88.1%；浏览器端到端 649 ms，其中预处理 21 ms、服务端 ONNX 推理 417 ms、解码+NMS 1 ms；推理后端为“服务端 CPU · 6 线程”。")
figure("fig_edge_live_top.png", "本机 Microsoft Edge 实测：点击「六类综合」样例，输出 6 框，端到端 649 ms", 15.2)
figure("fig_edge_live_details.png", "同一实测页面向下滚动：六类统计、置信度明细与分项耗时", 15.2, note="注：桌面实测截图取自用户的可见 Edge 窗口；顶部 mAP 为同权重 PyTorch 测试结果，推理在 sdyserver 服务端执行，后端标识为“服务端 CPU · 6 线程”。")


# --------------------------------------------------------------------------- 7 总结与展望
sec(7, "总结与展望")
P("本项目完成了基于 YOLOv8s 的 PCB 六类缺陷检测从数据到演示的完整流程：构建了 1500 张图像、10013 个框的数据集；在纯 CPU 下训练 100 轮，最佳权重测试 mAP50 为 0.9816、mAP50-95 为 0.6976。进一步发现，不重新训练，只将推理尺寸由 640 调到 768，mAP50 即达 0.9912、mAP50-95 达 0.8013，P/R/F1 为 0.9751/0.9779/0.9765，且耗时仅约 193 ms/张。")
P("工程上实现了离线单 HTML（内置 ONNX Runtime Web WASM）与在线网页（sdyserver 原生 ONNX Runtime CPU）两种演示。在线版首屏由 8.87 s 优化到约 0.5 s，单张约 0.6 s，支持上传、样例、滑条重检、统计明细与导出；采用原图无损分片上传，并通过自动化 Chrome 与本机真实 Edge 操作验证。")
P("不足主要是数据按图像随机划分、板组在子集间重叠，尚无新板泛化验证；训练与常规测试缺乏无缺陷负样本，默认阈值下无缺陷模板仍有 23.33% 出现误报；对比实验为单次训练、小测试集。后续可先按板组隔离重训并引入干净/困难负样本，再考虑更高分辨率训练、轻量化部署或更多浏览器与并发测试。")


# --------------------------------------------------------------------------- 参考资料
H1("参考资料")
refs = [
    "[1] Redmon J, Divvala S, Girshick R, Farhadi A. You Only Look Once: Unified, Real-Time Object Detection[C]// CVPR, 2016: 779–788.",
    "[2] Jocher G, Chaurasia A, Qiu J. Ultralytics YOLOv8（v8.4.193）[CP/OL]. https://github.com/ultralytics/ultralytics, 2023.",
    "[3] Tang S, He F, Huang X, Yang J. Online PCB Defect Detector On A New PCB Defect Dataset[J/OL]. arXiv:1902.06197, 2019.",
    "[4] Zheng Z, Wang P, Liu W, Li J, Ye R, Ren D. Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression[C]// AAAI, 2020.",
    "[5] ONNX Runtime Web 1.23.2 [CP/OL]. Microsoft, https://github.com/microsoft/onnxruntime/tree/main/js/web.",
]
for ref in refs:
    pp = doc.add_paragraph(); pp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pp.paragraph_format.first_line_indent = Pt(0); pp.paragraph_format.left_indent = Cm(0.6); pp.paragraph_format.first_line_indent = Cm(-0.6)
    pp.paragraph_format.line_spacing = 1.22; pp.paragraph_format.space_after = Pt(3)
    rr = pp.add_run(ref); set_run_fonts(rr, cn=BODY_FONT_CN, latin=LATIN, size=9.3, color=BLACK)

H2("演示入口与文件")
_p = bullet("**在线版**：")
add_link(_p, "在线检测工作台", ONLINE_URL)
add_rich(_p, "（" + ONLINE_URL + "），手机和电脑浏览器均可直接打开。**离线版**：`web/offline/PCB缺陷检测工作台-离线版.html`（约72.5 MB，双击打开）。")
_p = bullet("**GitHub 仓库**：")
add_link(_p, "GitHub 源码仓库", GITHUB_URL)
add_rich(_p, "（" + GITHUB_URL + "）。")
bullet("源码与实测记录：`web/src/`、`web/server/yolov8_api.py`、`web/e2e-test-report.json`、`web/README.md`；正式报告及图表：`report/`；压缩影响原始数据：`report/compression-study.json`。")

doc.save(str(DOCX_PATH))
print("saved brief report", DOCX_PATH, DOCX_PATH.stat().st_size, "bytes")
