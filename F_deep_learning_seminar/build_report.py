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
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output" / "pdf" / "F_EAGLE3_analytical_review.pdf"

BLACK = colors.HexColor("#111111")
DARK_GRAY = colors.HexColor("#444444")
MID_GRAY = colors.HexColor("#777777")
LIGHT_GRAY = colors.HexColor("#D9D9D9")
TABLE_GRAY = colors.HexColor("#F1F1F1")


def register_fonts() -> None:
    font_dir = Path("/System/Library/Fonts/Supplemental")
    pdfmetrics.registerFont(TTFont("TimesCustom", str(font_dir / "Times New Roman.ttf")))
    pdfmetrics.registerFont(TTFont("TimesCustom-Bold", str(font_dir / "Times New Roman Bold.ttf")))
    pdfmetrics.registerFont(TTFont("TimesCustom-Italic", str(font_dir / "Times New Roman Italic.ttf")))
    pdfmetrics.registerFont(
        TTFont("TimesCustom-BoldItalic", str(font_dir / "Times New Roman Bold Italic.ttf"))
    )
    pdfmetrics.registerFontFamily(
        "TimesCustom",
        normal="TimesCustom",
        bold="TimesCustom-Bold",
        italic="TimesCustom-Italic",
        boldItalic="TimesCustom-BoldItalic",
    )


def make_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "task": ParagraphStyle(
            "Task",
            parent=base["Normal"],
            fontName="TimesCustom",
            fontSize=9.2,
            leading=11,
            textColor=DARK_GRAY,
            alignment=TA_LEFT,
            spaceAfter=4,
        ),
        "title": ParagraphStyle(
            "Title",
            parent=base["Title"],
            fontName="TimesCustom-Bold",
            fontSize=16.5,
            leading=19.5,
            textColor=BLACK,
            alignment=TA_LEFT,
            spaceAfter=5,
        ),
        "paper": ParagraphStyle(
            "Paper",
            parent=base["Normal"],
            fontName="TimesCustom-Italic",
            fontSize=9.1,
            leading=11.2,
            textColor=DARK_GRAY,
            spaceAfter=10,
        ),
        "section": ParagraphStyle(
            "Section",
            parent=base["Heading2"],
            fontName="TimesCustom-Bold",
            fontSize=12.2,
            leading=14.4,
            textColor=BLACK,
            spaceBefore=7,
            spaceAfter=3,
            keepWithNext=True,
        ),
        "subsection": ParagraphStyle(
            "Subsection",
            parent=base["Heading3"],
            fontName="TimesCustom-Bold",
            fontSize=10.2,
            leading=12.2,
            textColor=BLACK,
            spaceBefore=5,
            spaceAfter=2,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["BodyText"],
            fontName="TimesCustom",
            fontSize=9.65,
            leading=12.15,
            textColor=BLACK,
            alignment=TA_LEFT,
            spaceAfter=5,
            splitLongWords=False,
        ),
        "list": ParagraphStyle(
            "List",
            parent=base["BodyText"],
            fontName="TimesCustom",
            fontSize=9.35,
            leading=11.7,
            textColor=BLACK,
            leftIndent=7 * mm,
            firstLineIndent=-4 * mm,
            spaceAfter=3.2,
        ),
        "table_header": ParagraphStyle(
            "TableHeader",
            parent=base["Normal"],
            fontName="TimesCustom-Bold",
            fontSize=8.6,
            leading=10.2,
            textColor=BLACK,
            alignment=TA_CENTER,
        ),
        "table_cell": ParagraphStyle(
            "TableCell",
            parent=base["Normal"],
            fontName="TimesCustom",
            fontSize=8.45,
            leading=10.1,
            textColor=BLACK,
        ),
        "table_center": ParagraphStyle(
            "TableCenter",
            parent=base["Normal"],
            fontName="TimesCustom",
            fontSize=8.45,
            leading=10.1,
            textColor=BLACK,
            alignment=TA_CENTER,
        ),
        "note": ParagraphStyle(
            "Note",
            parent=base["BodyText"],
            fontName="TimesCustom-Italic",
            fontSize=8.2,
            leading=10,
            textColor=DARK_GRAY,
            spaceBefore=2,
            spaceAfter=4,
        ),
        "source": ParagraphStyle(
            "Source",
            parent=base["BodyText"],
            fontName="TimesCustom",
            fontSize=7.3,
            leading=8.8,
            textColor=DARK_GRAY,
            wordWrap="CJK",
            spaceAfter=1.5,
        ),
    }


def P(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(text, style)


def numbered_item(number: int, text: str, style: ParagraphStyle) -> Paragraph:
    return P(f"<b>{number}.</b> {text}", style)


def draw_page(canvas, doc) -> None:
    canvas.saveState()
    width, height = A4
    canvas.setStrokeColor(LIGHT_GRAY)
    canvas.setLineWidth(0.45)
    canvas.line(22 * mm, height - 15 * mm, width - 22 * mm, height - 15 * mm)
    canvas.setFillColor(MID_GRAY)
    canvas.setFont("TimesCustom", 8)
    canvas.drawString(22 * mm, height - 12 * mm, "Задача F. Семинар Deep Learning")
    canvas.line(22 * mm, 14 * mm, width - 22 * mm, 14 * mm)
    canvas.drawRightString(width - 22 * mm, 9.5 * mm, str(doc.page))
    canvas.restoreState()


def results_table(s: dict[str, ParagraphStyle]) -> Table:
    rows = [
        [
            P("Эксперимент", s["table_header"]),
            P("EAGLE-2", s["table_header"]),
            P("EAGLE-3", s["table_header"]),
        ],
        [
            P("Llama-3.1-8B, MT-Bench, T=0", s["table_cell"]),
            P("3,16x; τ=4,05", s["table_center"]),
            P("4,40x; τ=6,13", s["table_center"]),
        ],
        [
            P("Среднее по пяти задачам, T=0", s["table_cell"]),
            P("3,23x; τ=4,11", s["table_center"]),
            P("4,44x; τ=6,23", s["table_center"]),
        ],
        [
            P("SGLang 0.4.4, H100, batch=1", s["table_cell"]),
            P("244,10 ток/с", s["table_center"]),
            P("373,25 ток/с", s["table_center"]),
        ],
    ]
    table = Table(rows, colWidths=[88 * mm, 39 * mm, 39 * mm], repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), TABLE_GRAY),
                ("LINEABOVE", (0, 0), (-1, 0), 0.7, BLACK),
                ("LINEBELOW", (0, 0), (-1, 0), 0.5, BLACK),
                ("LINEBELOW", (0, -1), (-1, -1), 0.7, BLACK),
                ("INNERGRID", (0, 1), (-1, -1), 0.25, LIGHT_GRAY),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def resources_table(s: dict[str, ParagraphStyle]) -> Table:
    rows = [
        [P("Что нужно", s["table_header"]), P("Конкретная конфигурация", s["table_header"])],
        [
            P("Железо", s["table_cell"]),
            P("1x H100/A100 80 ГБ; как более доступный вариант - 2x RTX 3090 24 ГБ. RAM от 64 ГБ, около 60 ГБ на веса и результаты.", s["table_cell"]),
        ],
        [
            P("Окружение", s["table_cell"]),
            P("Ubuntu 22.04, CUDA 12.x, Python 3.10, PyTorch 2.6.0, Transformers 4.53.1, Accelerate 0.26.0, FastChat 0.2.31. Код фиксируется на commit cb7e084 [2].", s["table_cell"]),
        ],
        [
            P("Данные и модели", s["table_cell"]),
            P("80 вопросов MT-Bench из репозитория; дополнительно GSM8K и HumanEval. Target - Llama-3.1-8B-Instruct, draft - официальные веса EAGLE-2 и EAGLE-3 [3].", s["table_cell"]),
        ],
    ]
    table = Table(rows, colWidths=[34 * mm, 132 * mm], repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), TABLE_GRAY),
                ("LINEABOVE", (0, 0), (-1, 0), 0.7, BLACK),
                ("LINEBELOW", (0, 0), (-1, 0), 0.5, BLACK),
                ("LINEBELOW", (0, -1), (-1, -1), 0.7, BLACK),
                ("INNERGRID", (0, 1), (-1, -1), 0.25, LIGHT_GRAY),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def build_pdf() -> None:
    register_fonts()
    s = make_styles()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    doc = BaseDocTemplate(
        str(OUTPUT),
        pagesize=A4,
        leftMargin=22 * mm,
        rightMargin=22 * mm,
        topMargin=21 * mm,
        bottomMargin=19 * mm,
        title="Разбор статьи EAGLE-3",
        author="SHAD, задача F",
        subject="Семинар Deep Learning",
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

    story = [
        P("Задача F. Аналитический разбор статьи", s["task"]),
        P("EAGLE-3: ускорение генерации больших языковых моделей", s["title"]),
        P(
            "Y. Li, F. Wei, C. Zhang, H. Zhang. <i>EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test</i>. arXiv:2503.01840v3, 2025 [1].",
            s["paper"],
        ),
        P(
            "Из предложенного списка я выбрал EAGLE-3. Причина не только в заявленном ускорении до 6,5 раза. У этой работы есть официальный код, готовые веса и понятный измеримый результат, поэтому основной эксперимент можно повторить, не обучая большую модель с нуля. Для небольшого исследовательского проекта это выглядит реалистичнее остальных вариантов.",
            s["body"],
        ),
        P("1. Суть метода", s["section"]),
        P(
            "Обычная языковая модель генерирует текст по одному токену. На небольшом batch ее скорость часто ограничена не вычислениями, а постоянным чтением весов из памяти GPU. Спекулятивное декодирование пытается обойти это ограничение: маленькая draft-модель быстро предлагает несколько продолжений, а основная модель проверяет их за один проход. Если правило принятия реализовано строго, распределение ответов основной модели не меняется.",
            s["body"],
        ),
        P(
            "В EAGLE-1 и EAGLE-2 draft-модель должна была предсказывать внутренние признаки верхнего слоя основной LLM. Авторы EAGLE-3 считают это лишним ограничением: ошибка в признаках накапливается, когда draft-модель начинает подавать на вход собственные прогнозы, а добавление обучающих данных почти не помогает.",
            s["body"],
        ),
        P(
            "В EAGLE-3 сделаны две основные правки. Во-первых, draft-голова сразу предсказывает токены, без отдельной ошибки на совпадение скрытых признаков. Во время обучения она несколько шагов работает на собственных выходах, то есть заранее попадает в тот же режим, что и на инференсе. Авторы называют это <i>training-time test</i>. Во-вторых, на вход draft-голове идут признаки не одного, а трех уровней основной модели: нижнего, среднего и верхнего. Итоговые токены все равно проверяет неизмененная target-модель, поэтому ускорение остается lossless при строгом правиле acceptance.",
            s["body"],
        ),
        results_table(s),
        P(
            "В таблице приведены результаты статьи [1]. Для меня важна не максимальная цифра 6,5x, а одновременный рост скорости и средней длины принятой цепочки τ. Последняя метрика меньше зависит от конкретной видеокарты.",
            s["note"],
        ),
        P("2. План воспроизведения", s["section"]),
        P(
            "Я бы начал с минимального эксперимента на готовых checkpoints. Он не докажет вклад каждого решения при обучении, зато позволит проверить главный практический вывод: EAGLE-3 действительно принимает более длинные цепочки и быстрее EAGLE-2 на той же основной модели. В качестве основной точки сравнения беру строку Llama-3.1-8B + MT-Bench при temperature=0: 4,40x и τ=6,13.",
            s["body"],
        ),
        resources_table(s),
        PageBreak(),
        P("Ход эксперимента", s["subsection"]),
        numbered_item(
            1,
            "Сохранить точные версии репозитория, драйвера и библиотек, модель GPU, precision, параметры дерева draft-токенов и SHA файлов весов. Это важно, потому что репозиторий обновлялся уже после публикации статьи.",
            s["list"],
        ),
        numbered_item(
            2,
            "Запустить три режима на одной Llama-3.1-8B-Instruct: обычную авторегрессию, EAGLE-2 и EAGLE-3. Chat template, max_new_tokens и порядок вопросов должны быть одинаковыми. Основной режим - temperature=0 и batch=1.",
            s["list"],
        ),
        numbered_item(
            3,
            "Сначала взять 20 коротких запросов и сравнить последовательности token-id. При жадной генерации ответы vanilla и EAGLE должны совпадать полностью. Если есть расхождение, измерять ускорение рано: скорее всего, отличаются logits, шаблон чата или правило acceptance.",
            s["list"],
        ),
        numbered_item(
            4,
            "После трех прогревочных генераций прогнать все 80 вопросов MT-Bench. Каждый режим повторить пять раз, чередуя порядок запусков. В замер не включать загрузку весов и токенизацию; перед стартом и остановкой таймера вызывать CUDA synchronize.",
            s["list"],
        ),
        numbered_item(
            5,
            "Считать сгенерированные токены одним и тем же кодом во всех режимах. Основные метрики: суммарные tokens/s, отношение времени vanilla к времени метода, средняя accepted length τ, p50/p95 задержки и peak VRAM. Доверительный интервал можно получить bootstrap по вопросам.",
            s["list"],
        ),
        numbered_item(
            6,
            "В конце повторить сокращенный тест на GSM8K и HumanEval, а также проверить batch 1, 8, 32 и 64. Это покажет, сохраняется ли выигрыш вне MT-Bench и насколько быстро он исчезает при росте batch.",
            s["list"],
        ),
        P(
            "Результат я бы считал убедительным, если жадные ответы совпадут, EAGLE-3 окажется быстрее EAGLE-2 во всех повторах, а τ будет близка к 6,13. Точное совпадение speedup с 4,40x необязательно: эта величина заметно зависит от GPU и реализаций CUDA kernels.",
            s["body"],
        ),
        P("3. Риски воспроизведения", s["section"]),
        P(
            "<b>Неоднозначное описание железа.</b> В разделе 4.4 текст статьи говорит про RTX 3090, а подпись к таблице 5 - про A100. Поэтому сравнивать только итоговый speedup без τ и точной конфигурации нельзя.",
            s["body"],
        ),
        P(
            "<b>Подсчет скорости в открытом коде.</b> В текущем <i>speed.py</i> число токенов для baseline получается повторной токенизацией текста, а для EAGLE берется внутренний счетчик. Кроме того, усредняются скорости отдельных вопросов. Я бы заменил это отношением общего числа token-id к общему GPU-времени.",
            s["body"],
        ),
        P(
            "<b>Дрейф кода и параметров.</b> Значения depth, total_token, версии Transformers и интеграции с SGLang менялись. Без фиксации commit и весов можно случайно проверить уже другую систему.",
            s["body"],
        ),
        P(
            "<b>Граница lossless-гарантии.</b> Она относится к строгому speculative acceptance. Квантизация, relaxed acceptance, разные fp16/bf16 logits или другая обработка EOS могут изменить ответ. Поэтому проверка token-id должна идти до теста скорости.",
            s["body"],
        ),
        P(
            "<b>Готовый checkpoint не заменяет абляцию.</b> Такой опыт подтверждает работу опубликованной модели, но не доказывает, что выигрыш дали именно удаление feature-loss и fusion трех слоев. Для причинной проверки придется обучить три варианта на одинаковых ShareGPT и UltraChat; это уже отдельный multi-GPU эксперимент. Еще один практический барьер - gated-доступ и лицензия весов Llama.",
            s["body"],
        ),
        P("4. Практическая польза", s["section"]),
        P(
            "EAGLE-3 особенно полезен для интерактивных чатов, помощников программиста и reasoning-агентов, где ответы длинные, batch небольшой, а задержка заметна пользователю. Для сервера с большим постоянным batch эффект слабее: основная GPU и так хорошо загружена, а draft-проход добавляет работу. Кроме того, под каждую версию target-модели нужен свой draft-checkpoint. Поэтому перед внедрением я бы профилировал метод на реальном распределении запросов, а не ориентировался на максимальные 6,5x из статьи.",
            s["body"],
        ),
        P("Источники", s["section"]),
    ]

    sources = [
        "[1] Li Y., Wei F., Zhang C., Zhang H. EAGLE-3. arXiv:2503.01840v3, 2025. https://arxiv.org/abs/2503.01840",
        "[2] Официальный репозиторий и код оценки: https://github.com/SafeAILab/EAGLE (commit cb7e084).",
        "[3] Официальные веса EAGLE-3 для Llama-3.1-8B-Instruct: https://huggingface.co/yuhuili/EAGLE3-LLaMA3.1-Instruct-8B",
        "[4] Zheng L. et al. Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. arXiv:2306.05685.",
    ]
    story.extend(P(item, s["source"]) for item in sources)

    doc.build(story)
    print(OUTPUT)


if __name__ == "__main__":
    build_pdf()
