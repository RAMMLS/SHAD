#!/usr/bin/env python3
"""Build the Russian Parallel-R1 translation PDF from the Obsidian Markdown note."""

from __future__ import annotations

import html
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    XPreformatted,
)
from reportlab.platypus.tableofcontents import TableOfContents
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont


ROOT = Path("/Users/rammls/Projects/SHAD")
SOURCE = ROOT / "interview_parallel_reasoning_demo/research/Parallel_R1_2509.07980v2_полный_перевод_RU.md"
OUTPUT = ROOT / "output/pdf/Parallel_R1_2509.07980v2_полный_перевод_RU.pdf"
FIGURE_DIR = ROOT / "interview_parallel_reasoning_demo/research/assets/parallel_r1_figures"

PAGE_WIDTH, PAGE_HEIGHT = A4
LEFT = 20 * mm
RIGHT = 18 * mm
TOP = 19 * mm
BOTTOM = 18 * mm
FRAME_WIDTH = PAGE_WIDTH - LEFT - RIGHT


def normalize(text: str) -> str:
    """Keep PDF source typography predictable and use ASCII hyphens."""
    return (
        text.replace("\u2010", "-")
        .replace("\u2011", "-")
        .replace("\u2012", "-")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2212", "-")
        .replace("\u00a0", " ")
    )


def register_fonts() -> None:
    font_dir = Path("/System/Library/Fonts/Supplemental")
    pdfmetrics.registerFont(TTFont("TimesNewRoman", str(font_dir / "Times New Roman.ttf")))
    pdfmetrics.registerFont(TTFont("TimesNewRomanBold", str(font_dir / "Times New Roman Bold.ttf")))
    pdfmetrics.registerFont(TTFont("TimesNewRomanItalic", str(font_dir / "Times New Roman Italic.ttf")))
    pdfmetrics.registerFont(
        TTFont("TimesNewRomanBoldItalic", str(font_dir / "Times New Roman Bold Italic.ttf"))
    )
    pdfmetrics.registerFont(TTFont("Arial", str(font_dir / "Arial.ttf")))
    pdfmetrics.registerFont(TTFont("ArialBold", str(font_dir / "Arial Bold.ttf")))
    pdfmetrics.registerFont(TTFont("CourierNew", str(font_dir / "Courier New.ttf")))
    pdfmetrics.registerFontFamily(
        "TimesNewRoman",
        normal="TimesNewRoman",
        bold="TimesNewRomanBold",
        italic="TimesNewRomanItalic",
        boldItalic="TimesNewRomanBoldItalic",
    )


def make_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "TitleRu",
            parent=base["Title"],
            fontName="ArialBold",
            fontSize=25,
            leading=30,
            textColor=colors.HexColor("#111827"),
            alignment=TA_LEFT,
            spaceAfter=12 * mm,
        ),
        "subtitle": ParagraphStyle(
            "SubtitleRu",
            fontName="Arial",
            fontSize=12,
            leading=17,
            textColor=colors.HexColor("#475569"),
            alignment=TA_LEFT,
            spaceAfter=5 * mm,
        ),
        "meta": ParagraphStyle(
            "MetaRu",
            fontName="TimesNewRoman",
            fontSize=10,
            leading=15,
            textColor=colors.HexColor("#334155"),
            alignment=TA_LEFT,
            spaceAfter=2.5 * mm,
        ),
        "h1": ParagraphStyle(
            "Heading1Ru",
            fontName="ArialBold",
            fontSize=18,
            leading=22,
            textColor=colors.HexColor("#0f172a"),
            spaceBefore=5 * mm,
            spaceAfter=3 * mm,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "Heading2Ru",
            fontName="ArialBold",
            fontSize=14,
            leading=18,
            textColor=colors.HexColor("#1d4ed8"),
            spaceBefore=4 * mm,
            spaceAfter=2.2 * mm,
            keepWithNext=True,
        ),
        "h3": ParagraphStyle(
            "Heading3Ru",
            fontName="ArialBold",
            fontSize=11.5,
            leading=15,
            textColor=colors.HexColor("#0f172a"),
            spaceBefore=3 * mm,
            spaceAfter=1.7 * mm,
            keepWithNext=True,
        ),
        "h4": ParagraphStyle(
            "Heading4Ru",
            fontName="ArialBold",
            fontSize=10.3,
            leading=13.5,
            textColor=colors.HexColor("#334155"),
            spaceBefore=2.4 * mm,
            spaceAfter=1.2 * mm,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "BodyRu",
            fontName="TimesNewRoman",
            fontSize=9.6,
            leading=13.4,
            alignment=TA_JUSTIFY,
            textColor=colors.HexColor("#111827"),
            spaceAfter=2.1 * mm,
            splitLongWords=True,
        ),
        "bullet": ParagraphStyle(
            "BulletRu",
            fontName="TimesNewRoman",
            fontSize=9.5,
            leading=13.1,
            leftIndent=6 * mm,
            firstLineIndent=-3.5 * mm,
            bulletIndent=1.5 * mm,
            spaceAfter=1.1 * mm,
        ),
        "quote": ParagraphStyle(
            "QuoteRu",
            fontName="TimesNewRomanItalic",
            fontSize=9.6,
            leading=13.4,
            leftIndent=6 * mm,
            rightIndent=4 * mm,
            borderColor=colors.HexColor("#3b82f6"),
            borderWidth=1.2,
            borderPadding=(5, 7, 5, 9),
            backColor=colors.HexColor("#eff6ff"),
            spaceBefore=1.5 * mm,
            spaceAfter=3 * mm,
        ),
        "code": ParagraphStyle(
            "CodeRu",
            fontName="CourierNew",
            fontSize=7.4,
            leading=10.2,
            leftIndent=4 * mm,
            rightIndent=3 * mm,
            borderColor=colors.HexColor("#cbd5e1"),
            borderWidth=0.5,
            borderPadding=6,
            backColor=colors.HexColor("#f8fafc"),
            spaceBefore=1.5 * mm,
            spaceAfter=3 * mm,
            splitLongWords=True,
        ),
        "equation": ParagraphStyle(
            "EquationRu",
            fontName="CourierNew",
            fontSize=7.1,
            leading=10,
            leftIndent=5 * mm,
            rightIndent=5 * mm,
            alignment=TA_CENTER,
            backColor=colors.HexColor("#f8fafc"),
            borderPadding=5,
            spaceBefore=1 * mm,
            spaceAfter=2.5 * mm,
        ),
        "caption": ParagraphStyle(
            "CaptionRu",
            fontName="TimesNewRomanItalic",
            fontSize=8.4,
            leading=11,
            alignment=TA_LEFT,
            textColor=colors.HexColor("#475569"),
            spaceAfter=3 * mm,
        ),
        "small": ParagraphStyle(
            "SmallRu",
            fontName="TimesNewRoman",
            fontSize=7.4,
            leading=9.5,
            textColor=colors.HexColor("#334155"),
        ),
        "toc_title": ParagraphStyle(
            "TocTitleRu",
            fontName="ArialBold",
            fontSize=18,
            leading=22,
            textColor=colors.HexColor("#0f172a"),
            spaceAfter=6 * mm,
        ),
    }


def inline_markup(text: str) -> str:
    text = normalize(text.strip())
    escaped = html.escape(text, quote=False)
    escaped = re.sub(
        r"\[([^\]]+)\]\((https?://[^)]+)\)",
        r'<link href="\2" color="#1d4ed8">\1</link>',
        escaped,
    )
    escaped = re.sub(r"&lt;(https?://[^&]+)&gt;", r'<link href="\1" color="#1d4ed8">\1</link>', escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", escaped)
    escaped = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", escaped)
    escaped = re.sub(r"`([^`]+)`", r'<font name="CourierNew" size="8">\1</font>', escaped)
    return escaped


def paragraph(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(inline_markup(text), style)


class TranslationDocTemplate(BaseDocTemplate):
    def __init__(self, filename: str, styles: dict[str, ParagraphStyle]):
        super().__init__(
            filename,
            pagesize=A4,
            leftMargin=LEFT,
            rightMargin=RIGHT,
            topMargin=TOP,
            bottomMargin=BOTTOM,
            title="Parallel-R1 - полный перевод на русский язык",
            author="Tong Zheng et al.; русский перевод для подготовки к собеседованию",
            subject="Russian translation of arXiv:2509.07980v2",
            invariant=True,
        )
        self.styles = styles
        frame = Frame(LEFT, BOTTOM, FRAME_WIDTH, PAGE_HEIGHT - TOP - BOTTOM, id="body")
        self.addPageTemplates([PageTemplate(id="normal", frames=[frame], onPage=self._page)])

    def _page(self, canvas, doc):
        if doc.page == 1:
            return
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#cbd5e1"))
        canvas.setLineWidth(0.4)
        canvas.line(LEFT, PAGE_HEIGHT - 12 * mm, PAGE_WIDTH - RIGHT, PAGE_HEIGHT - 12 * mm)
        canvas.setFont("Arial", 7.5)
        canvas.setFillColor(colors.HexColor("#64748b"))
        canvas.drawString(LEFT, PAGE_HEIGHT - 9.2 * mm, "PARALLEL-R1 | РУССКИЙ ПЕРЕВОД")
        canvas.drawRightString(PAGE_WIDTH - RIGHT, PAGE_HEIGHT - 9.2 * mm, "arXiv:2509.07980v2")
        canvas.drawString(LEFT, 9 * mm, "Структура, формулы, таблицы и приложения сохранены")
        canvas.drawRightString(PAGE_WIDTH - RIGHT, 9 * mm, str(doc.page))
        canvas.restoreState()

    def afterFlowable(self, flowable):
        if self.page == 1:
            return
        if isinstance(flowable, Paragraph):
            style_name = flowable.style.name
            if style_name in {"Heading1Ru", "Heading2Ru", "Heading3Ru"}:
                level = {"Heading1Ru": 0, "Heading2Ru": 1, "Heading3Ru": 2}[style_name]
                text = flowable.getPlainText()
                key = f"heading-{level}-{self.seq.nextf('heading')}"
                self.canv.bookmarkPage(key)
                self.canv.addOutlineEntry(text, key, level=level, closed=False)
                self.notify("TOCEntry", (level, text, self.page, key))


def table_flowable(rows: list[list[str]], styles: dict[str, ParagraphStyle]) -> Table:
    column_count = max(len(row) for row in rows)
    rows = [row + [""] * (column_count - len(row)) for row in rows]
    first_width = 42 * mm if column_count <= 6 else 34 * mm
    other_width = (FRAME_WIDTH - first_width) / max(column_count - 1, 1)
    widths = [first_width] + [other_width] * (column_count - 1)
    font_size = 7.1 if column_count <= 6 else 5.45
    leading = 9.0 if column_count <= 6 else 6.7
    cell_style = ParagraphStyle(
        "TableCellRu",
        fontName="Arial",
        fontSize=font_size,
        leading=leading,
        textColor=colors.HexColor("#111827"),
        alignment=TA_LEFT,
    )
    header_style = ParagraphStyle(
        "TableHeadRu",
        parent=cell_style,
        fontName="ArialBold",
        textColor=colors.white,
    )
    data = []
    for row_index, row in enumerate(rows):
        data.append(
            [Paragraph(inline_markup(cell), header_style if row_index == 0 else cell_style) for cell in row]
        )
    table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    commands = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#94a3b8")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
        ("TOPPADDING", (0, 0), (-1, -1), 3.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
    ]
    for row_index in range(1, len(data)):
        if row_index % 2 == 0:
            commands.append(("BACKGROUND", (0, row_index), (-1, row_index), colors.HexColor("#f1f5f9")))
    table.setStyle(TableStyle(commands))
    return table


def add_figure(story: list, figure_path: Path, max_width: float, max_height: float) -> None:
    if not figure_path.exists():
        return
    img = Image(str(figure_path))
    scale = min(max_width / img.imageWidth, max_height / img.imageHeight)
    img.drawWidth = img.imageWidth * scale
    img.drawHeight = img.imageHeight * scale
    img.hAlign = "CENTER"
    story.extend([Spacer(1, 1.5 * mm), img, Spacer(1, 2 * mm)])


FIGURES = {
    "Рисунок 1. Общая схема Parallel-R1": (FIGURE_DIR / "figure-1.png", 168 * mm, 96 * mm),
    "Рисунок 2. Структурная маска внимания и позиции": (FIGURE_DIR / "figure-2.png", 75 * mm, 70 * mm),
    "Рисунок 3. Положение `<Parallel>` в ходе обучения": (FIGURE_DIR / "figure-3.png", 94 * mm, 74 * mm),
    "Рисунок 4. Двухстадийное обучение с временной параллельной опорой": (
        FIGURE_DIR / "figure-4.png",
        170 * mm,
        98 * mm,
    ),
}


MAJOR_PAGE_BREAKS = {
    "1. Введение",
    "2. Связанные работы",
    "3. Обучение параллельному мышлению с помощью RL",
    "4. Эксперименты",
    "5. Заключение",
    "Литература",
    "Приложение A. Промпты",
    "Приложение B. Примеры поведения модели",
    "Примечания к переводу",
}

FORCED_PAGE_BREAKS = {
    "Таблица 4. Абляция награды для Parallel-R1-Unseen",
}


def parse_markdown(lines: list[str], styles: dict[str, ParagraphStyle]) -> list:
    story: list = []
    index = 0
    paragraph_buffer: list[str] = []

    def flush_paragraph() -> None:
        if paragraph_buffer:
            story.append(paragraph(" ".join(part.strip() for part in paragraph_buffer), styles["body"]))
            paragraph_buffer.clear()

    while index < len(lines):
        raw = normalize(lines[index].rstrip("\n"))
        stripped = raw.strip()

        if not stripped:
            flush_paragraph()
            index += 1
            continue

        if stripped.startswith("```"):
            flush_paragraph()
            code_lines: list[str] = []
            index += 1
            while index < len(lines) and not lines[index].strip().startswith("```"):
                code_lines.append(normalize(lines[index].rstrip("\n")))
                index += 1
            index += 1
            story.append(XPreformatted(html.escape("\n".join(code_lines)), styles["code"]))
            continue

        if stripped == "$$":
            flush_paragraph()
            equation_lines: list[str] = []
            index += 1
            while index < len(lines) and lines[index].strip() != "$$":
                equation_lines.append(normalize(lines[index].rstrip("\n")))
                index += 1
            index += 1
            story.append(XPreformatted(html.escape("\n".join(equation_lines)), styles["equation"]))
            continue

        heading = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if heading:
            flush_paragraph()
            level = len(heading.group(1))
            title = heading.group(2)
            if level == 1:
                index += 1
                continue
            pdf_level = min(level - 1, 4)
            if ((pdf_level == 1 and title in MAJOR_PAGE_BREAKS) or title in FORCED_PAGE_BREAKS) and story:
                story.append(PageBreak())
            heading_flowable = paragraph(title, styles[f"h{pdf_level}"])
            story.append(heading_flowable)
            if title in FIGURES:
                path, width, height = FIGURES[title]
                add_figure(story, path, width, height)
            index += 1
            continue

        if stripped.startswith("|") and stripped.endswith("|"):
            flush_paragraph()
            rows: list[list[str]] = []
            while index < len(lines):
                candidate = normalize(lines[index].strip())
                if not (candidate.startswith("|") and candidate.endswith("|")):
                    break
                cells = [cell.strip() for cell in candidate.strip("|").split("|")]
                if not all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in cells):
                    rows.append(cells)
                index += 1
            if rows:
                story.extend([Spacer(1, 1.5 * mm), table_flowable(rows, styles), Spacer(1, 3 * mm)])
            continue

        if stripped.startswith(">"):
            flush_paragraph()
            quote_lines: list[str] = []
            while index < len(lines) and lines[index].strip().startswith(">"):
                quote_lines.append(lines[index].strip()[1:].strip())
                index += 1
            story.append(paragraph(" ".join(quote_lines), styles["quote"]))
            continue

        bullet = re.match(r"^[-*]\s+(.+)$", stripped)
        numbered = re.match(r"^(\d+)\.\s+(.+)$", stripped)
        if bullet or numbered:
            flush_paragraph()
            if bullet:
                story.append(Paragraph(inline_markup(bullet.group(1)), styles["bullet"], bulletText="-"))
            else:
                story.append(
                    Paragraph(
                        inline_markup(numbered.group(2)),
                        styles["bullet"],
                        bulletText=f"{numbered.group(1)}.",
                    )
                )
            index += 1
            continue

        paragraph_buffer.append(stripped)
        index += 1

    flush_paragraph()
    return story


def build() -> None:
    register_fonts()
    styles = make_styles()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    lines = SOURCE.read_text(encoding="utf-8").splitlines()

    story: list = [
        Spacer(1, 30 * mm),
        Paragraph("PARALLEL-R1", styles["title"]),
        Paragraph(
            "К параллельному мышлению с помощью обучения с подкреплением",
            styles["subtitle"],
        ),
        Spacer(1, 6 * mm),
        Paragraph("Полный перевод на русский язык", styles["h2"]),
        Paragraph("Источник: arXiv:2509.07980v2, Technical Report, 20 страниц", styles["meta"]),
        Paragraph("Авторы: Tong Zheng, Hongming Zhang, Wenhao Yu и соавторы", styles["meta"]),
        Paragraph("Дата подготовки перевода: 23 августа 2026 года", styles["meta"]),
        Spacer(1, 18 * mm),
        Table(
            [[Paragraph(
                "Сохранены структура разделов, формулы, численные результаты, таблицы, подписи к рисункам, промпты, алгоритм проверки формата и оба разбора поведения модели.",
                styles["quote"],
            )]],
            colWidths=[FRAME_WIDTH],
        ),
        Spacer(1, 22 * mm),
        Paragraph(
            "Служебные поля &lt;Parallel&gt;, &lt;Path&gt;, &lt;Summary&gt; и Final Answer: оставлены в исходном виде, потому что являются частью протокола статьи.",
            styles["meta"],
        ),
        PageBreak(),
        Paragraph("Содержание", styles["toc_title"]),
    ]

    toc = TableOfContents()
    toc.levelStyles = [
        ParagraphStyle(
            "TOCLevel1Ru", fontName="ArialBold", fontSize=10, leading=14, leftIndent=0, firstLineIndent=0,
            textColor=colors.HexColor("#0f172a"), spaceBefore=2,
        ),
        ParagraphStyle(
            "TOCLevel2Ru", fontName="TimesNewRoman", fontSize=9, leading=12, leftIndent=10 * mm,
            firstLineIndent=-4 * mm, textColor=colors.HexColor("#334155"),
        ),
        ParagraphStyle(
            "TOCLevel3Ru", fontName="TimesNewRoman", fontSize=8.2, leading=10.5, leftIndent=18 * mm,
            firstLineIndent=-4 * mm, textColor=colors.HexColor("#64748b"),
        ),
    ]
    story.extend([toc, PageBreak()])

    start = next(i for i, line in enumerate(lines) if line.strip() == "## Аннотация")
    end = next(i for i, line in enumerate(lines) if line.strip() == "**Файлы:**")
    story.extend(parse_markdown(lines[start:end], styles))

    doc = TranslationDocTemplate(str(OUTPUT), styles)
    doc.multiBuild(story)
    print(OUTPUT)


if __name__ == "__main__":
    build()
