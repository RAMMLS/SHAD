from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output" / "pdf" / "F_EAGLE3_analytical_review.pdf"

NAVY = colors.HexColor("#17223B")
BLUE = colors.HexColor("#2563EB")
CYAN = colors.HexColor("#0E7490")
TEXT = colors.HexColor("#1F2937")
MUTED = colors.HexColor("#5B6474")
LINE = colors.HexColor("#DCE3EC")
PALE_BLUE = colors.HexColor("#EEF4FF")
PALE_CYAN = colors.HexColor("#ECFEFF")
PALE_GRAY = colors.HexColor("#F7F9FC")


def register_fonts() -> None:
    font_dir = Path("/System/Library/Fonts/Supplemental")
    pdfmetrics.registerFont(TTFont("ArialCustom", str(font_dir / "Arial.ttf")))
    pdfmetrics.registerFont(TTFont("ArialCustom-Bold", str(font_dir / "Arial Bold.ttf")))
    pdfmetrics.registerFont(TTFont("ArialCustom-Italic", str(font_dir / "Arial Italic.ttf")))
    pdfmetrics.registerFontFamily(
        "ArialCustom",
        normal="ArialCustom",
        bold="ArialCustom-Bold",
        italic="ArialCustom-Italic",
        boldItalic="ArialCustom-Bold",
    )


def make_styles() -> dict[str, ParagraphStyle]:
    styles = getSampleStyleSheet()
    return {
        "kicker": ParagraphStyle(
            "Kicker",
            parent=styles["Normal"],
            fontName="ArialCustom-Bold",
            fontSize=7.5,
            leading=9,
            textColor=BLUE,
            tracking=0.7,
            spaceAfter=3,
        ),
        "title": ParagraphStyle(
            "Title",
            parent=styles["Title"],
            fontName="ArialCustom-Bold",
            fontSize=20,
            leading=23,
            alignment=TA_LEFT,
            textColor=NAVY,
            spaceAfter=4,
        ),
        "subtitle": ParagraphStyle(
            "Subtitle",
            parent=styles["Normal"],
            fontName="ArialCustom",
            fontSize=8.2,
            leading=10.2,
            textColor=MUTED,
            spaceAfter=9,
        ),
        "section": ParagraphStyle(
            "Section",
            parent=styles["Heading2"],
            fontName="ArialCustom-Bold",
            fontSize=12.2,
            leading=14.5,
            textColor=NAVY,
            spaceBefore=7,
            spaceAfter=4,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=styles["BodyText"],
            fontName="ArialCustom",
            fontSize=8.8,
            leading=11.35,
            textColor=TEXT,
            alignment=TA_LEFT,
            spaceAfter=4.5,
            splitLongWords=False,
        ),
        "body_compact": ParagraphStyle(
            "BodyCompact",
            parent=styles["BodyText"],
            fontName="ArialCustom",
            fontSize=8.3,
            leading=10.4,
            textColor=TEXT,
            alignment=TA_LEFT,
            spaceAfter=2.5,
        ),
        "callout": ParagraphStyle(
            "Callout",
            parent=styles["BodyText"],
            fontName="ArialCustom",
            fontSize=8.4,
            leading=10.6,
            textColor=NAVY,
        ),
        "callout_title": ParagraphStyle(
            "CalloutTitle",
            parent=styles["BodyText"],
            fontName="ArialCustom-Bold",
            fontSize=8.5,
            leading=10.5,
            textColor=BLUE,
            spaceAfter=2,
        ),
        "table_header": ParagraphStyle(
            "TableHeader",
            parent=styles["Normal"],
            fontName="ArialCustom-Bold",
            fontSize=7.5,
            leading=9,
            textColor=colors.white,
            alignment=TA_CENTER,
        ),
        "table_cell": ParagraphStyle(
            "TableCell",
            parent=styles["Normal"],
            fontName="ArialCustom",
            fontSize=7.6,
            leading=9.1,
            textColor=TEXT,
        ),
        "table_cell_center": ParagraphStyle(
            "TableCellCenter",
            parent=styles["Normal"],
            fontName="ArialCustom",
            fontSize=7.6,
            leading=9.1,
            alignment=TA_CENTER,
            textColor=TEXT,
        ),
        "step_number": ParagraphStyle(
            "StepNumber",
            parent=styles["Normal"],
            fontName="ArialCustom-Bold",
            fontSize=8,
            leading=10,
            alignment=TA_CENTER,
            textColor=colors.white,
        ),
        "step": ParagraphStyle(
            "Step",
            parent=styles["BodyText"],
            fontName="ArialCustom",
            fontSize=8.25,
            leading=10.25,
            textColor=TEXT,
            spaceAfter=0,
        ),
        "risk": ParagraphStyle(
            "Risk",
            parent=styles["BodyText"],
            fontName="ArialCustom",
            fontSize=7.9,
            leading=9.85,
            textColor=TEXT,
        ),
        "source": ParagraphStyle(
            "Source",
            parent=styles["BodyText"],
            fontName="ArialCustom",
            fontSize=6.8,
            leading=8.2,
            textColor=MUTED,
            wordWrap="CJK",
            spaceAfter=1.5,
        ),
        "footer": ParagraphStyle(
            "Footer",
            parent=styles["Normal"],
            fontName="ArialCustom",
            fontSize=6.8,
            leading=8,
            textColor=MUTED,
        ),
    }


def P(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(text, style)


def section(label: str, title: str, s: dict[str, ParagraphStyle]) -> Paragraph:
    return P(f'<font color="#2563EB">{label}</font>  {title}', s["section"])


def callout(title: str, text: str, s: dict[str, ParagraphStyle], color=PALE_BLUE) -> Table:
    cell = [P(title, s["callout_title"]), P(text, s["callout"])]
    table = Table([[cell]], colWidths=[171 * mm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), color),
                ("BOX", (0, 0), (-1, -1), 0.7, LINE),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return table


def step(number: int, text: str, s: dict[str, ParagraphStyle]) -> Table:
    table = Table(
        [[P(str(number), s["step_number"]), P(text, s["step"])]],
        colWidths=[7 * mm, 164 * mm],
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, 0), BLUE),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (0, 0), 1),
                ("RIGHTPADDING", (0, 0), (0, 0), 1),
                ("TOPPADDING", (0, 0), (0, 0), 2),
                ("BOTTOMPADDING", (0, 0), (0, 0), 2),
                ("LEFTPADDING", (1, 0), (1, 0), 6),
                ("RIGHTPADDING", (1, 0), (1, 0), 0),
                ("TOPPADDING", (1, 0), (1, 0), 0),
                ("BOTTOMPADDING", (1, 0), (1, 0), 4),
            ]
        )
    )
    return table


def draw_page(canvas, doc) -> None:
    canvas.saveState()
    width, height = A4
    canvas.setStrokeColor(LINE)
    canvas.setLineWidth(0.6)
    canvas.line(20 * mm, height - 14 * mm, width - 20 * mm, height - 14 * mm)
    canvas.setFont("ArialCustom-Bold", 6.8)
    canvas.setFillColor(BLUE)
    canvas.drawString(20 * mm, height - 11 * mm, "SHAD / ЗАДАЧА F / DEEP LEARNING")
    canvas.setFont("ArialCustom", 6.8)
    canvas.setFillColor(MUTED)
    canvas.drawRightString(width - 20 * mm, height - 11 * mm, "EAGLE-3 / аналитический разбор")
    canvas.line(20 * mm, 13 * mm, width - 20 * mm, 13 * mm)
    canvas.setFont("ArialCustom", 6.8)
    canvas.drawString(20 * mm, 9 * mm, "14 августа 2026")
    canvas.drawRightString(width - 20 * mm, 9 * mm, f"{doc.page}")
    canvas.restoreState()


def build_pdf() -> None:
    register_fonts()
    s = make_styles()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    doc = BaseDocTemplate(
        str(OUTPUT),
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=20 * mm,
        bottomMargin=18 * mm,
        title="Аналитический разбор EAGLE-3",
        author="SHAD, задача F",
        subject="Суть метода, план воспроизведения, риски и практическая польза",
    )
    frame = Frame(
        doc.leftMargin,
        doc.bottomMargin,
        doc.width,
        doc.height,
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )
    doc.addPageTemplates([PageTemplate(id="report", frames=[frame], onPage=draw_page)])

    story = []
    story.append(P("АНАЛИТИЧЕСКИЙ РАЗБОР НАУЧНОЙ СТАТЬИ", s["kicker"]))
    story.append(P("EAGLE-3: ускорение LLM через training-time test", s["title"]))
    story.append(
        P(
            "Y. Li, F. Wei, C. Zhang, H. Zhang. <i>EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test</i>, arXiv:2503.01840v3, 2025 [1].",
            s["subtitle"],
        )
    )
    story.append(
        callout(
            "Почему выбрана эта статья",
            "Из семи предложенных работ EAGLE-3 дает наиболее проверяемый эксперимент: опубликованы код, официальные draft-веса и открытые тестовые наборы, а главный результат измеряется напрямую. Базовую гипотезу можно проверить на одном сервере без повторения дорогого обучения draft-модели.",
            s,
        )
    )

    story.append(section("01", "Суть метода и новизна", s))
    story.append(
        P(
            "<b>Проблема.</b> Авторегрессионная LLM выдает токены последовательно; при малом batch декодирование ограничено переносом весов из памяти GPU. Спекулятивное декодирование сначала дешево строит дерево кандидатов draft-моделью, затем целевая LLM проверяет несколько токенов одним проходом. Строгое правило принятия сохраняет распределение целевой модели, однако ускорение зависит от длины принятой цепочки <i>τ</i>.",
            s["body"],
        )
    )
    story.append(
        P(
            "<b>Ограничение EAGLE-1/2.</b> Draft-модель предсказывает скрытый вектор верхнего слоя target-LLM и обучается приближать этот вектор. Авторы показывают, что такая feature-регрессия ограничивает выразительность: ошибка накапливается при подаче собственных прогнозов, а увеличение обучающих данных почти не улучшает acceptance.",
            s["body"],
        )
    )
    story.append(
        P(
            "<b>Новизна EAGLE-3 состоит из двух частей.</b> (1) Feature-loss удален: draft-голова напрямую предсказывает токены и во время обучения несколько раз получает собственные выходы - это training-time test, реализованный специальной маской внимания. (2) Вместо одного верхнего слоя объединяются низкие, средние и высокие признаки target-LLM. Так draft получает синтаксические и семантические сигналы, но итог по-прежнему проверяет неизмененная target-LLM; ускорение заявлено как lossless при строгом acceptance.",
            s["body"],
        )
    )

    results = [
        [
            P("Проверка", s["table_header"]),
            P("EAGLE-2", s["table_header"]),
            P("EAGLE-3", s["table_header"]),
            P("Что важно", s["table_header"]),
        ],
        [
            P("Llama-3.1-8B, MT-Bench, T=0", s["table_cell"]),
            P("3,16x; τ=4,05", s["table_cell_center"]),
            P("4,40x; τ=6,13", s["table_cell_center"]),
            P("чистая абляция метода", s["table_cell"]),
        ],
        [
            P("Среднее по 5 задачам, T=0", s["table_cell"]),
            P("3,23x; τ=4,11", s["table_cell_center"]),
            P("4,44x; τ=6,23", s["table_cell_center"]),
            P("устойчивость по доменам", s["table_cell"]),
        ],
        [
            P("SGLang 0.4.4, H100, batch=1", s["table_cell"]),
            P("244,10 ток/с", s["table_cell_center"]),
            P("373,25 ток/с", s["table_cell_center"]),
            P("vanilla: 158,34 ток/с", s["table_cell"]),
        ],
    ]
    table = Table(results, colWidths=[51 * mm, 31 * mm, 31 * mm, 58 * mm], repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE_GRAY]),
                ("GRID", (0, 0), (-1, -1), 0.45, LINE),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(Spacer(1, 2))
    story.append(table)
    story.append(P("Числа из табл. 1, 2 и 4 статьи [1]. Speedup зависит от железа, поэтому <i>τ</i> - ключевая аппаратно-независимая контрольная метрика.", s["source"]))

    story.append(section("02", "Ресурсы и данные", s))
    resources = [
        [P("Вычисления", s["table_header"]), P("Окружение", s["table_header"]), P("Открытые данные", s["table_header"])],
        [
            P("Основной вариант: 1x H100/A100 80 ГБ. Доступная альтернатива: 2x RTX 3090 24 ГБ с device_map. CPU 16+ ядер, RAM 64+ ГБ, диск около 60 ГБ.", s["table_cell"]),
            P("Ubuntu 22.04; CUDA 12.x; Python 3.10; PyTorch 2.6.0; Transformers 4.53.1; Accelerate 0.26.0; FastChat 0.2.31. Зафиксировать commit cb7e084 репозитория [2].", s["table_cell"]),
            P("MT-Bench - 80 двухходовых вопросов; вторичная проверка - GSM8K и HumanEval, по 80 примеров в репозитории. Target: Llama-3.1-8B-Instruct; draft: официальный EAGLE-3 checkpoint [3].", s["table_cell"]),
        ],
    ]
    resources_table = Table(resources, colWidths=[57 * mm, 57 * mm, 57 * mm], repeatRows=1)
    resources_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), CYAN),
                ("BACKGROUND", (0, 1), (-1, 1), PALE_CYAN),
                ("GRID", (0, 0), (-1, -1), 0.45, LINE),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(resources_table)

    story.append(section("03", "Практическая польза", s))
    story.append(
        P(
            "Наибольший выигрыш ожидается в интерактивных чатах, coding assistants, reasoning-агентах и локальном serving, где ответы длинные, batch мал, а задержка target-LLM важнее максимальной загрузки GPU. Метод сохраняет качество базовой модели и совместим с serving-фреймворками, поэтому снижает latency без замены target-весов. Ограничения продукта: отдельный draft-checkpoint для каждой версии target-LLM, дополнительная память и уменьшающийся эффект при большом batch. Следовательно, решение стоит внедрять после A/B-профилирования на реальном распределении длины запросов, а не по максимальным 6,5x из статьи.",
            s["body_compact"],
        )
    )

    story.append(PageBreak())

    story.append(P("ПЛАН ВОСПРОИЗВЕДЕНИЯ", s["kicker"]))
    story.append(P("Проверка ускорения, lossless-свойства и причин эффекта", s["title"]))
    story.append(
        callout(
            "Основная проверяемая гипотеза",
            "На одинаковой target-LLM и одинаковых запросах EAGLE-3 принимает более длинные цепочки, чем EAGLE-2, поэтому быстрее vanilla и EAGLE-2 без изменения жадного вывода. Не требуется доверять оценке качества от LLM-судьи: проверяются токены, время и acceptance.",
            s,
            color=PALE_CYAN,
        )
    )
    story.append(section("04", "Пошаговый эксперимент", s))
    story.extend(
        [
            step(1, "<b>Зафиксировать среду.</b> Сохранить commit, Docker image, версии CUDA/драйвера, точную модель GPU, power limit, precision и SHA файлов весов. Получить доступ к gated-весам Llama по лицензии Meta.", s),
            step(2, "<b>Собрать три режима:</b> vanilla autoregressive, официальный EAGLE-2 и официальный EAGLE-3 на одной Llama-3.1-8B-Instruct. Для обоих draft-режимов записать <i>total_token</i>, depth, top-k и chat template; не смешивать настройки из разных версий репозитория.", s),
            step(3, "<b>Sanity-check lossless.</b> На 20 коротких запросах при temperature=0 сравнить последовательности token-id до первого EOS. Любое расхождение останавливает speed-тест: вероятны другая точность logits, шаблон чата или нестрогое правило acceptance.", s),
            step(4, "<b>Основной прогон.</b> Все 80 вопросов MT-Bench, temperature=0, max_new_tokens=1024, batch=1. Три warm-up генерации, затем 5 повторов каждого режима; порядок режимов чередовать. Перед каждым замером синхронизировать CUDA, не включать загрузку весов и токенизацию во время.", s),
            step(5, "<b>Единый подсчет.</b> Для всех режимов считать сгенерированные token-id одним кодом. Метрики: aggregate tokens/s, S=T<sub>vanilla</sub>/T<sub>method</sub>, средняя accepted length <i>τ</i>, p50/p95 latency, peak VRAM. Дать bootstrap 95% CI по вопросам; приложить сырые JSONL.", s),
            step(6, "<b>Репликация считается сильной,</b> если жадные ответы идентичны, нижняя граница CI для S выше 1, EAGLE-3 быстрее EAGLE-2 не менее чем на 20%, а <i>τ</i> находится в пределах 10% от 6,13. Совпадение S=4,40x проверять с допуском 15%, так как оно аппаратно зависимо.", s),
            step(7, "<b>Проверка переноса.</b> Повторить сокращенный прогон на GSM8K и HumanEval и на 20 собственных длинных запросах. Отдельно построить кривую batch={1, 8, 32, 64}: статья сама показывает падение выигрыша до 1,38x при batch=64.", s),
        ]
    )

    story.append(section("05", "Риски воспроизведения и контроль", s))
    risk_cells = [
        [
            P("<b>1. Некорректный тайминг.</b> В текущем <i>speed.py</i> baseline ретокенизируется, EAGLE берет внутренний счетчик, затем усредняются скорости по вопросам. Это может смещать итог. Нужны единый счетчик и отношение суммарных tokens/time.", s["risk"]),
            P("<b>2. Железо описано неоднозначно.</b> В §4.4 текст статьи называет RTX 3090, подпись табл. 5 - A100. Kernel, clocks, KV-cache и precision сильно меняют S. Публиковать фактическую конфигурацию и <i>τ</i>, а не только speedup.", s["risk"]),
        ],
        [
            P("<b>3. Дрейф кода и настроек.</b> Репозиторий развивался после статьи; дефолтные depth/total_token и зависимости могли измениться. Решение: commit+container+SHA весов, никаких плавающих версий <i>transformers&gt;=...</i>.", s["risk"]),
            P("<b>4. Lossless имеет условия.</b> Гарантия относится к строгому speculative acceptance. Quantization, relaxed acceptance, различия logits между fp16/bf16 и иная обработка EOS способны менять вывод. Сначала token-level sanity-check.", s["risk"]),
        ],
        [
            P("<b>5. Checkpoint не доказывает причинность.</b> Инференс подтверждает эффект готовой модели, но не вклад каждого новшества. Полная абляция требует обучить EAGLE-2, вариант без feature-loss и вариант с fusion на одинаковых ShareGPT+UltraChat - это уже многосуточный multi-GPU этап.", s["risk"]),
            P("<b>6. Выигрыш не универсален.</b> На коротких ответах overhead draft-прохода заметнее; при большом batch target-GPU уже загружена. Нужны разрезы по длине и batch, иначе 4,40x нельзя переносить на production throughput.", s["risk"]),
        ],
    ]
    risks = Table(risk_cells, colWidths=[84.5 * mm, 84.5 * mm])
    risks.setStyle(
        TableStyle(
            [
                ("ROWBACKGROUNDS", (0, 0), (-1, -1), [PALE_GRAY, colors.white, PALE_GRAY]),
                ("GRID", (0, 0), (-1, -1), 0.45, LINE),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(risks)

    story.append(section("Источники", "", s))
    sources = [
        "[1] Li et al. EAGLE-3, arXiv:2503.01840v3, 23.04.2025: https://arxiv.org/abs/2503.01840",
        "[2] Официальный код и протокол оценки, commit cb7e084: https://github.com/SafeAILab/EAGLE",
        "[3] Официальный draft-checkpoint: https://huggingface.co/yuhuili/EAGLE3-LLaMA3.1-Instruct-8B",
        "[4] MT-Bench / Chatbot Arena: Zheng et al., arXiv:2306.05685; 80 вопросов включены в [2].",
    ]
    for item in sources:
        story.append(P(item, s["source"]))

    doc.build(story)
    print(OUTPUT)


if __name__ == "__main__":
    build_pdf()
