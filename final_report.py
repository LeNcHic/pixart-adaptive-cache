"""Typeset the final paper from the release measurements, matching PNGs and visual observations.

The narrative describes the archived M4 Pro run. Re-evaluate the interpretations after a rerun.
"""

import csv
import json
import os
from pathlib import Path

import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.pdfgen import canvas

import report as page
from report import (
    A4,
    DARK,
    GRAY,
    LINE,
    ORANGE,
    REPO,
    TEAL,
    WIDTH,
    H,
    L,
    R,
    block_strip,
    finish,
    formula,
    line,
    links,
    note,
    num,
    para,
    rect,
    sub,
    table,
    text,
)

DIR = Path("results/stage2")
DEST = Path("output/final/pixart-final.pdf")
AUTHOR = os.environ.get("REPORT_AUTHOR", "")
BASE = "baseline"
FAMILIES = ["baseline", "fixed", "single", "dual"]
LABEL = {
    "baseline": "Без кэша",
    "fixed": "По расписанию",
    "single": "Один порог",
    "dual": "Два порога",
}


def load(path):
    return Path(path).read_text(encoding="utf-8")


def csv_rows(path):
    with Path(path).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def metrics(name, split):
    path = Path("results/metrics.csv") if name == BASE else DIR / split / (name + ".csv")
    return {r["caption_id"]: r for r in csv_rows(path) if r["split"] == split}


def path_for(name, key, split="test"):
    folder = Path("runs/baseline/images") if name == BASE else Path("runs/stage2") / split / name
    return folder / (key + ".png")


def head(n, section, title=None):
    c.bookmarkPage(f"p{n}")
    c.addOutlineEntry(title or section, f"p{n}")
    text(L, 38, "PIXART-α     /     ИТОГОВЫЙ ПРОЕКТ", 9, "Bold", TEAL)
    text(R, 38, section.upper(), 9, "Bold", GRAY, "right")
    line(L, 50, R)
    if title:
        text(L, 91, title, 21.5, "Title", DARK)
    line(L, H - 48, R)
    text(L, H - 29, AUTHOR or "PixArt-α XL/2 [2]", 9, "Body", GRAY)
    text(R - 62, H - 29, REPO[8:], 9, "Body", TEAL, "right")
    c.linkURL(REPO, (R - 248, 24, R - 60, 41), relative=0, thickness=0)
    text(R, H - 29, f"{n:02}   /   12", 9, "Bold", TEAL, "right")
    return 112


def small(y, s):
    return para(y, s, size=9.9, lead=13.8, color=GRAY)


def images(y, key, items, split="test", gap=9):
    side = (WIDTH - gap * (len(items) - 1)) / len(items)
    for i, (name, label) in enumerate(items):
        x = L + i * (side + gap)
        c.drawImage(str(path_for(name, key, split)), x, H - y - side, side, side)
        text(x, y + side + 15, label, 10, "Bold", DARK)
        r = metrics(name, split)[key]
        text(
            x,
            y + side + 29,
            f"{num(r['seconds'], 2)} с   /   LPIPS {num(r.get('lpips', 0), 3)}",
            8.9,
            "Body",
            GRAY,
        )
    return y + side + 41


def summary_table(y, items, stats):
    rows = []
    for name, title in items:
        t = stats[name]
        rows.append(
            [
                title,
                num(t["seconds"], 3),
                num(t["speed"], 3) + "×",
                num(t["peak"], 3),
                num(t["lpips"], 3),
                num(t["clip"], 2),
                num(t["skips"], 1),
            ]
        )
    return table(
        y,
        [101, 63, 68, 68, 64, 70, WIDTH - 434],
        ["Вариант", "Время, с", "Ускорение", "Пик, ГиБ", "LPIPS ↓", "CLIPScore", "Пропуски"],
        rows,
        size=9.4,
        lead=11.8,
    )


def data_page():
    y = head(2, "Условия сравнения", "Данные и протокол измерений")
    y = para(
        y,
        "В COCO val2017 [1] 25 014 подписей к 5 000 фотографиям. Для каждого снимка я взял подпись "
        "с наименьшим ID, убрал лишние пробелы и повторы без учёта регистра. Из оставшихся подписей "
        "случайно выбрал 250 (seed 20261214).",
    )
    y = table(
        y + 13,
        [105, 82, WIDTH - 187],
        ["Выборка", "Запросов", "Назначение"],
        [
            ["tune.csv", "50", "Выбор блоков, интервала и порогов"],
            ["test.csv", "200", "Сравнение трёх выбранных стратегий с эталоном"],
        ],
    )
    y = small(
        y + 9,
        "Выборки не пересекаются по текстам и ID фотографий. Из COCO я взял только "
        "подписи (CC BY 4.0). Изображения в отчёте сгенерированы PixArt-α.",
    )
    y = sub(y + 18, "Модель и параметры генерации")
    y = para(
        y,
        "При разрешении 256×256 трансформер обрабатывает 256 токенов изображения за шаг. "
        "Каждый токен соответствует участку 2×2 в латентном пространстве.",
    )
    y = table(
        y + 12,
        [114, WIDTH - 114],
        ["Компонент", "Конфигурация"],
        [
            [
                "PixArt-α XL/2 [2]",
                "28 блоков трансформера, 610,9 млн параметров. Лицензия CreativeML Open RAIL++-M.",
            ],
            [
                "T5-XXL и VAE",
                "В репозитории модели 256×256 опубликован только трансформер. Остальные компоненты взяты из версии 512×512 [3] с той же лицензией.",
            ],
            [
                "Генерация",
                "Apple M4 Pro, 24 ГБ, PyTorch 2.8.0, MPS, Diffusers 0.35.2. FP16, батч 1, CFG 4,5. DPM-Solver++ второго порядка, 20 шагов.",
            ],
        ],
    )
    y = sub(y + 18, "Одинаковые входы для каждой пары")
    y = para(
        y,
        "T5-XXL кодирует подпись и пустую строку. Для каждого текста я сохранил эмбеддинг "
        "размера 1×120×4096 и маску, затем выгрузил T5. По seed каждой подписи создал на CPU "
        "тензор начального шума 1×4×32×32. Все методы получали одни и те же сохранённые тензоры.",
        size=10.7,
        lead=15.0,
    )
    y = sub(y + 18, "Что входит в замер")
    y = para(
        y,
        "После трёх прогревов я измерил время одного запуска на запрос. Перед стартом и остановкой "
        "таймера синхронизировал GPU. В замер вошли 20 шагов диффузии, работа с кэшем и декодирование "
        "VAE. Чтение входов, T5, запись PNG и расчёт метрик выполнялись отдельно.",
        size=10.7,
        lead=15,
    )
    y = small(
        y + 12,
        "Пик памяти — максимальный объём активных тензоров по счётчику MPS. "
        "При паузе 2 мс между опросами можно пропустить короткий пик.",
    )
    finish(y)


def method_page():
    y = head(3, "Реализация", "Что хранится в кэше")
    y = para(
        y,
        "На соседних шагах текст остаётся прежним, а зашумлённое изображение постепенно меняется. "
        "Если вклад группы блоков изменился мало, его можно использовать повторно.",
    )
    y = sub(y + 17, "Выбор блоков")
    y = para(
        y,
        "Я сравнил две центральные группы [4]. На длинном участке один пропуск экономит больше "
        "вычислений. На коротком больше блоков обрабатывают текущий вход заново.",
    )
    block_strip(y + 15, 4, 24)
    block_strip(y + 40, 8, 20)
    y = small(
        y + 68,
        "Нумерация начинается с нуля. Зелёным выделены группы из 20 и 12 блоков. Серые блоки, входная "
        "и выходная проекции и шаг решателя выполняются всегда.",
    )
    y = sub(y + 16, "Как работает пропуск")
    y = para(
        y,
        "Пусть h — вход группы, F(h) — её выход. Размерности совпадают, поэтому вклад группы можно "
        "сохранить как разность r. При пропуске эта поправка прибавляется к текущему входу.",
    )
    y = formula(y + 11, "Обновление     r = F(h) − h                     Пропуск     y = h + r")
    y = para(
        y + 10,
        "При classifier-free guidance (CFG) ветви с текстом и без него получают отдельные поправки. Они занимают 1,125 МиБ "
        "(2 × 256 × 1 152 чисел FP16). Адаптивная схема хранит ещё и предыдущий сигнал. "
        "Новый запрос всегда начинается с пустого кэша.",
        size=10.6,
        lead=14.8,
    )
    y = sub(y + 16, "Сколько времени занимает проверка")
    costs = json.loads(load("results/cost.json"))
    vals = []
    for label, span in [("4–23", "4:24"), ("8–19", "8:20")]:
        m = costs[span]
        vals.append(
            [
                label,
                num(m["full_ms"], 3),
                num(m["check_ms"], 3),
                num(m["add_ms"], 3),
                num((m["check_ms"] + m["add_ms"]) / m["full_ms"] * 100, 1) + " %",
            ]
        )
    y = table(
        y,
        [67, 121, 107, 111, WIDTH - 406],
        ["Группа", "Вся группа, мс", "Проверка, мс", "Сложение, мс", "Доля затрат"],
        vals,
    )
    y = small(
        y + 9,
        "Медианы 20 замеров на шаге 10 первого запроса после трёх прогревов. Доля затрат показывает "
        "отношение времени проверки и сложения к времени группы. Проверка включает чтение сигнала на CPU.",
    )
    y = note(
        y + 12,
        "При пересчёте на каждом шаге (k = 1) обе схемы точно воспроизвели эталон COCO 225382. "
        "На всех 50 запросах калибровки сбор сигнала без пропусков "
        "также не изменил ни одного пикселя.",
    )
    finish(y)


def fixed_page():
    y = head(4, "Настройка на 50 запросах", "Фиксированный интервал")
    y = para(
        y,
        "Кэш обновляется на шагах 1, 1 + k, 1 + 2k и далее. Шаг 20 всегда полный. "
        "При k = 2, 3 и 4 группа пропускается соответственно 9, 12 и 14 раз.",
    )
    y = sub(y + 17, "Сравнение двух групп блоков")
    items = [(BASE, "Без кэша")] + [
        (f"f{a}_k{k}", f"{a}–{b}, k = {k}") for a, b in [(4, 23), (8, 19)] for k in (2, 3, 4)
    ]
    y = summary_table(y + 1, items, tune)
    y = small(
        y + 9,
        "Ускорение — отношение среднего времени без кэша к среднему времени с кэшем. "
        "Пропуски указаны в среднем на один запрос, пик памяти — за всю серию.",
    )
    y = para(
        y + 16,
        "Только при k = 2 средний LPIPS уложился в 0,15 на обоих участках. "
        "Для теста я выбрал <b>блоки 4–23</b>. При близком LPIPS (0,131 против 0,128) "
        "они сэкономили ещё 0,350 с на изображение по сравнению с блоками 8–19.",
    )
    y = sub(y + 17, "Как интервал влияет на форму кабины")
    y = images(
        y + 2,
        "801706",
        [(BASE, "Без кэша"), ("f4_k2", "k = 2"), ("f4_k3", "k = 3"), ("f4_k4", "k = 4")],
        "tune",
    )
    y = small(
        y,
        "COCO 801706, seed 20261263. Для блоков 4–23 этот пример показал наибольший рост LPIPS "
        "при переходе от k = 2 к k = 4 среди 50 запросов.",
    )
    y = para(
        y + 12,
        "При k = 4 изменились форма кабины и расположение рельсов. "
        "В подписи указаны только красно-жёлтый поезд и пути. CLIPScore у эталона равен 30,07, "
        "у варианта с k = 4 — 30,32, хотя LPIPS достиг 0,405.",
        size=10.6,
        lead=14.7,
    )
    finish(y)


def signal_graph(y):
    rows = csv_rows(DIR / "calibration.csv")
    left = L + 35
    dx = (WIDTH - 48) / 18
    top = 0.30
    text(left, y + 9, "Блоки 4–23", 9.7, "Bold", TEAL)
    text(left + 103, y + 9, "Блоки 8–19", 9.7, "Bold", ORANGE)
    text(R, y + 9, "Медиана относительного изменения d", 9.3, "Body", GRAY, "right")

    def pos(v):
        return y + 138 - 108 * v / top

    for v in (0, 0.1, 0.2, 0.3):
        line(left, pos(v), left + 18 * dx, color=LINE, width=0.55)
        text(left - 6, pos(v) + 3, num(v, 1), 8.5, "Body", GRAY, "right")
    for i in range(19):
        text(left + i * dx, y + 151, i + 2, 8.5, "Body", GRAY, "center")
    line(left + 8.5 * dx, y + 25, left + 8.5 * dx, y + 138, color=GRAY, width=0.7)
    for a, color in [(4, TEAL), (8, ORANGE)]:
        values = [
            np.median([float(r[f"d{a}"]) for r in rows if int(r["step"]) == step])
            for step in range(2, 21)
        ]
        for i in range(18):
            line(
                left + i * dx,
                pos(values[i]),
                left + (i + 1) * dx,
                pos(values[i + 1]),
                color=color,
                width=1.7,
            )
        c.setFillColor(HexColor(color))
        for i, v in enumerate(values):
            c.circle(left + i * dx, H - pos(v), 1.9, stroke=0, fill=1)
    return y + 164


def adaptive_page():
    y = head(5, "Адаптация TeaCache", "Когда пересчитывать блоки")
    y = para(
        y,
        "Если сначала вычислить новую поправку, сэкономить на этом шаге уже нельзя. Поэтому я "
        "принимаю решение до слоя внимания первого блока группы. В TeaCache [5] авторы предсказывают "
        "изменение выхода по модулированному входу и уточняют прогноз полиномом.",
    )
    y = sub(y + 17, "Сигнал на входе группы")
    y = para(
        y,
        "Я использую нормализованный вход h с масштабом и сдвигом, зависящими от шага диффузии. "
        "Для каждой ветви CFG сравниваю текущий сигнал u с предыдущим v. В сумму идёт большее "
        "из двух относительных изменений.",
    )
    y = formula(
        y + 11,
        "u = LayerNorm(h) × (1 + scale) + shift        d = max по ветвям  L1(u − v) / (L1(v) + ε)",
    )
    y = small(
        y + 9,
        "L1 — среднее абсолютных значений по токенам и каналам, ε = 0,000001. Вычитание и усреднение "
        "выполняются в FP32. Сигнал v обновляется даже при пропуске.",
    )
    y = para(
        y + 14,
        "Я складываю значения d без полинома. Когда сумма достигает порога τ, пересчитываю группу "
        "и обнуляю сумму. Иначе беру поправку из кэша. Первый и последний шаги всегда полные, "
        "как и шаг после трёх пропусков подряд.",
    )
    y = sub(y + 16, "Как сигнал меняется за 20 шагов")
    y = signal_graph(y + 4)
    y = small(
        y,
        "По горизонтали — шаги со 2-го по 20-й. Каждая точка — медиана по 50 запросам без кэша. "
        "Вертикальная линия отмечает смену порога между шагами 10 и 11 в схеме с двумя порогами.",
    )
    y = para(
        y + 13,
        "Для каждого участка я вычислил медиану q по 950 переходам (50 × 19). "
        "У блоков 4–23 она равна <b>0,1342</b>, у блоков 8–19 — <b>0,2142</b>. "
        "Чтобы учесть разницу в масштабе сигнала, я проверил пороги q, 2q и 3q на каждом участке.",
    )
    finish(y)


def interval(t, k, digits):
    a, b = t[k + "_ci"]
    return num(a, digits) + " … " + num(b, digits)


def get_stats():
    global selection, winners, tune, test, rows, ids, prompts
    selection = json.loads(load(DIR / "selection.json"))
    winners = {BASE: BASE, **selection["winners"]}
    tune = selection["tune"]
    test = json.loads(load(DIR / "test.json"))
    rows = {k: metrics(n, "test") for k, n in winners.items()}
    prompts = {r["caption_id"]: r for r in csv_rows("data/test.csv")}
    order = sorted(rows["dual"], key=lambda k: float(rows["dual"][k]["lpips"]))
    ids = [order[i] for i in (0, 99, 179, 199)]


def labels(group=FAMILIES):
    return [(winners[k], LABEL[k]) for k in group]


def test_stat(k):
    return test[winners[k]]


def missed(k):
    return sum(float(r["lpips"]) > 0.15 for r in rows[k].values())


def sensitivity(y):
    # Each column is a solver step. Darker cells mean more skipped calls.
    x = L + 102
    dx = (WIDTH - 102) / 20
    for i in range(20):
        text(x + (i + 0.5) * dx - 1, y + 11, i + 1, 8.5, "Body", GRAY, "center")
    y += 17
    for k in FAMILIES[1:]:
        text(L, y + 13, LABEL[k], 9.6, "Bold", DARK)
        for i in range(20):
            rate = sum(r["mask"][i] == "0" for r in rows[k].values()) / 200
            col = ("#F0F4F5", "#CDEAE5", "#8BCBC1", "#3D9489", "#006C65")[min(4, int(rate * 5))]
            rect(x + i * dx, y, dx - 1, 19, col)
            text(
                x + (i + 0.5) * dx - 0.5,
                y + 12,
                str(round(rate * 100)),
                7.4,
                "Bold",
                DARK if rate < 0.6 else "#FFFFFF",
                "center",
            )
        y += 21
    return y + 6


def visuals_page(number, title, cases):
    y = head(number, "Разбор примеров", title)
    for j, (i, rank, description) in enumerate(cases):
        key = ids[i]
        item = prompts[key]
        y = sub(
            y + (17 if j else 0), rank + "     /     LPIPS " + num(rows["dual"][key]["lpips"], 3)
        )
        y = small(y, f"COCO {key}   ·   seed {item['seed']}   ·   " + item["prompt"])
        y = images(y + 11, key, labels())
        y = para(y + 3, description, size=10.9, lead=15.2)
    y = note(
        y + 17,
        "Номер примера — его место среди 200 тестовых пар по возрастанию LPIPS с двумя порогами. "
        "Пара № 1 ближе всего к эталону, № 200 отличается сильнее всего."
        if number == 9
        else "В обоих примерах при двух порогах кэш сработал на шагах 2, 4, 6, 11, 13, 15, 17 и 19. "
        "У автобуса изменились детали, у игрока — ракурс.",
    )
    finish(y)


def appendix():
    y = head(12, "Приложение", "Как повторить эксперимент")
    y = para(
        y,
        "Команда python verify_stage2.py проверяет опубликованные таблицы без загрузки моделей. "
        "Для неё нужны Python 3.12 и NumPy. Для генерации я использовал "
        "MPS на Apple M4 Pro. Весам нужно около 13 ГБ на диске.",
    )
    y = sub(y + 16, "Порядок запуска из корня проекта")
    y = table(
        y,
        [128, WIDTH - 128],
        ["Задача", "Команды или скрипты в порядке выполнения"],
        [
            [
                "Установка",
                "python3.12 -m venv .venv<br/>source .venv/bin/activate<br/>python -m pip install -r requirements.txt",
            ],
            [
                "Эталон",
                "python weights.py<br/>python inputs.py<br/>python baseline.py<br/>python score.py<br/>python probe.py",
            ],
            [
                "Кэш и проверка",
                "python experiment.py<br/>python verify_stage2.py<br/>python -m unittest -v",
            ],
            ["Демонстрация", "python demo.py --open"],
        ],
        size=10.2,
        lead=13.4,
    )
    y = small(
        y + 10,
        "При первой загрузке моделей нужен интернет. Для демо достаточно установки зависимостей, "
        "weights.py и inputs.py. Сохранённые примеры можно посмотреть без Python в demo-offline.html из архива.",
    )
    y = sub(y + 18, "Как прочитать журнал")
    y = para(
        y,
        "Параметры указаны в results/stage2/selection.json. Замеры лежат в results/stage2/test/. "
        "Поля caption_id и seed связывают строки с эталоном results/metrics.csv. В mask единица означает "
        "полный расчёт, ноль — пропуск. У адаптивных методов changes содержит 20 значений d. Первое равно нулю.",
        size=10.7,
        lead=14.8,
    )
    y = sub(y + 16, "Источники и код")
    y = links(
        y + 1,
        [
            (
                "[1] COCO Consortium. Условия использования аннотаций, CC BY 4.0",
                "https://cocodataset.org/#termsofuse",
            ),
            (
                "[2] PixArt-α XL/2, 256×256. Веса трансформера",
                "https://huggingface.co/PixArt-alpha/PixArt-XL-2-256x256",
            ),
            (
                "[3] PixArt-α XL/2, 512×512. Текстовый энкодер, VAE и планировщик",
                "https://huggingface.co/PixArt-alpha/PixArt-XL-2-512x512",
            ),
            (
                "[4] Diffusers 0.35.2. Реализация PixArtTransformer2DModel",
                "https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/models/transformers/pixart_transformer_2d.py",
            ),
            (
                "[5] Liu et al. Timestep Embedding Tells. It’s Time to Cache for Video Diffusion (TeaCache), 2024",
                "https://arxiv.org/abs/2411.19108",
            ),
            (
                "[6] Zhang et al. The Unreasonable Effectiveness of Deep Features as a Perceptual Metric, 2018",
                "https://arxiv.org/abs/1801.03924",
            ),
            ("[7] OpenAI. CLIP ViT-B/32", "https://huggingface.co/openai/clip-vit-base-patch32"),
            (
                "[8] TorchMetrics. Формула CLIPScore",
                "https://lightning.ai/docs/torchmetrics/stable/multimodal/clip_score.html",
            ),
            ("Репозиторий проекта и инструкция по запуску", REPO),
        ],
    )
    finish(y)


def selection_page():
    y = head(6, "Настройка на 50 запросах", "Выбор порогов")
    y = para(
        y,
        "Для каждой стратегии я выбрал самый быстрый вариант со средним LPIPS не выше 0,15 "
        "и потерей не более одного балла CLIPScore.",
    )
    y = sub(y + 14, "Один порог на все шаги")
    y = summary_table(
        y,
        [
            (f"a{a}_q{n}", f"{a}–{b}, " + ("q" if n == 1 else str(n) + "q"))
            for a, b in [(4, 23), (8, 19)]
            for n in (1, 2, 3)
        ],
        tune,
    )
    y = para(
        y + 10,
        "На блоках 4–23 требованиям отвечал только q. На блоках 8–19 подошли q и 2q. "
        "Из этих трёх вариантов самым быстрым оказался <b>2q на блоках 8–19</b> (2,247 с).",
        size=10.6,
        lead=14.6,
    )
    y = sub(y + 15, "Разные пороги для шагов 1–10 и 11–20")
    y = para(
        y,
        "Ранние ошибки могут изменить композицию, а поздние сложнее исправить за оставшиеся шаги. "
        "Для каждого участка я вдвое снижал выбранный порог либо в начале, либо в конце. "
        "На шаге 11 сумма предыдущих изменений сохранялась.",
        size=10.6,
        lead=14.6,
    )
    y = summary_table(
        y + 10,
        [
            ("d4_early", "4–23, q/2 и q"),
            ("d4_late", "4–23, q и q/2"),
            ("d8_early", "8–19, q и 2q"),
            ("d8_late", "8–19, 2q и q"),
        ],
        tune,
    )
    y = para(
        y + 12,
        "Для теста я выбрал <b>0,2142 на шагах 1–10 и 0,4285 на шагах 11–20</b>. На блоках 8–19 "
        "такой порядок дал меньший LPIPS (0,106 против 0,134) и меньшее время (2,375 против 2,418 с). "
        "На блоках 4–23 обе пары порогов позволили пропустить меньше трёх пересчётов из 20 в среднем.",
        size=10.6,
        lead=14.6,
    )
    y = note(
        y + 12,
        "На 22 запросах расписание с k = 2 и схема с двумя порогами дали по 9 пропусков блоков 8–19. "
        "Средний LPIPS составил 0,110 и 0,102 соответственно. "
        "Разница во времени — 0,001 с. Эти 22 запроса я отобрал после настройки.",
    )
    finish(y)


def test_page():
    y = head(7, "Тест на 200 запросах", "Сравнение с генерацией без кэша")
    y = para(
        y,
        "До теста я зафиксировал три конфигурации в selection.json. Для каждой сгенерировал 200 "
        "изображений и попарно сравнил их с эталонами без кэша.",
    )
    y = summary_table(y + 14, labels(), test)
    y = small(
        y + 9,
        "Расписание — блоки 4–23, k = 2. Один порог — блоки 8–19, τ = 0,4285. "
        "Два порога — те же блоки, τ = 0,2142 на шагах 1–10 и τ = 0,4285 на шагах 11–20.",
    )
    y = sub(y + 17, "Разброс времени и числа пропусков")
    series = []
    series = []
    for k in FAMILIES:
        t = test_stat(k)
        lo, hi = t["skip_min"], t["skip_max"]
        series.append(
            [
                LABEL[k],
                num(t["median_s"], 3),
                num(t["p95_s"], 3),
                num(t["skips"] * 5, 1) + " %",
                str(lo) if lo == hi else f"{lo}–{hi}",
            ]
        )
    y = table(
        y,
        [119, 93, 74, 106, WIDTH - 392],
        ["Вариант", "Медиана, с", "P95, с", "Доля пропусков", "Пропусков из 20"],
        series,
        size=9.5,
        lead=12,
    )
    y = small(
        y + 8,
        "P95 — время, за которое завершились 95 % генераций. В последней колонке указан диапазон "
        "числа пропусков на запрос.",
    )
    y = sub(y + 15, "На каких шагах сработал кэш")
    y = sensitivity(y + 1)
    y = small(
        y,
        "Числа в ячейках — процент запросов, на которых группа пропущена на данном шаге. "
        "Насыщенность цвета растёт с долей пропусков.",
    )
    early, late = [
        np.mean([r["mask"][j : j + 10].count("0") for r in rows["dual"].values()]) for j in (0, 10)
    ]
    y = para(
        y + 12,
        f"С двумя порогами на шаги 1–10 приходится в среднем {num(early)} пропуска, на шаги 11–20 — "
        f"{num(late)}. При одном пороге на шаге 3 кэш сработал во всех 200 запусках. "
        "При двух порогах на этом же шаге модель каждый раз пересчитывала группу.",
        size=10.7,
        lead=14.7,
    )
    finish(y)


def uncertainty_page():
    y = head(8, "Оценка качества", "Разброс метрик на тестовой выборке")
    y = para(
        y,
        "<b>LPIPS [6].</b> Я сравнивал изображения с кэшем и без него при одинаковом начальном "
        "шуме. Для LPIPS v0.1 с AlexNet привёл значения RGB из PNG к диапазону от −1 до 1. "
        "Чем ниже расстояние, тем ближе изображение к эталону.",
    )
    y = para(
        y + 11,
        "<b>CLIPScore [7, 8].</b> Для изображения и подписи я вычислил эмбеддинги CLIP ViT-B/32. "
        "Оценка равна 100 × max(0, cos(v, t)), где v и t — векторы изображения и текста. "
        "Обе метрики рассчитаны на CPU в FP32.",
    )
    y = sub(y + 18, "95%-е доверительные интервалы")
    values = []
    for k in FAMILIES[1:]:
        t = test_stat(k)
        values.append(
            [
                LABEL[k],
                interval(t, "speed", 3),
                interval(t, "lpips", 3),
                num(t["clip_delta"], 3),
                interval(t, "clip_delta", 3),
            ]
        )
    y = table(
        y,
        [105, 99, 104, 75, WIDTH - 383],
        ["Вариант", "Ускорение, ×", "LPIPS", "ΔCLIP", "Интервал ΔCLIP"],
        values,
        size=9.7,
        lead=12.5,
    )
    y = small(
        y + 10,
        "ΔCLIP — разность средних CLIPScore с кэшем и без него. Для парного бутстрэпа я 1 000 раз "
        "выбирал по 200 запросов с возвращением. В каждой выборке сопоставлял одни и те же запросы "
        "для всех методов. Границы интервалов — процентили 2,5 и 97,5.",
    )
    y = para(
        y + 12,
        "Во всех трёх случаях интервал ΔCLIP включает ноль. При одном пороге средний LPIPS "
        "уложился в 0,15, но верхняя граница интервала равна 0,157. При двух порогах даже верхняя "
        "граница ускорения (1,197×) ниже цели 1,20×.",
        size=10.7,
        lead=14.8,
    )
    y = sub(y + 17, "LPIPS по отдельным запросам")
    vals = []
    for k in FAMILIES[1:]:
        t = test_stat(k)
        values = [float(r["lpips"]) for r in rows[k].values()]
        vals.append(
            [
                LABEL[k],
                num(np.median(values), 3),
                num(t["p95_lpips"], 3),
                num(max(values), 3),
                f"{missed(k)} из 200 ({num(missed(k) / 2, 1)} %)",
            ]
        )
    y = table(
        y,
        [114, 84, 70, 89, WIDTH - 357],
        ["Вариант", "Медиана", "P95", "Максимум", "LPIPS выше 0,15"],
        vals,
    )
    y = small(
        y + 9,
        "Критерий 0,15 относится к среднему LPIPS. Последняя колонка показывает, как часто отдельные "
        "пары превышали это значение. Оно не определяет, заметит ли человек разницу.",
    )
    smaller = sum(
        float(r["lpips"]) < float(rows["single"][k]["lpips"]) for k, r in rows["dual"].items()
    )
    loss = test_stat("dual")["seconds"] - test_stat("single")["seconds"]
    y = note(
        y + 12,
        f"При переходе с одного порога на два LPIPS снизился для <b>{smaller} из 200</b> запросов. "
        f"Среднее время генерации при этом выросло на "
        f"{num(loss, 3)} с на изображение.",
    )
    finish(y)


def overview():
    head(1, "Постановка задачи")
    text(L, 103, "Ускорение PixArt-α", 26, "Title", DARK)
    text(L, 138, "с адаптивным кэшированием", 26, "Title", DARK)
    y = para(
        164,
        "Без кэша PixArt-α на каждом из 20 шагов заново выполняет 28 блоков трансформера. "
        "Я проверил, как изменятся время генерации и само изображение, если часть блоков "
        "заменить поправкой с предыдущего полного шага.",
        size=11.7,
        lead=16.3,
    )
    y = images(y + 22, "416947", labels(["baseline", "single", "dual"]))
    y = small(
        y,
        "Первый тестовый запрос, COCO 416947, seed 20261264. Человек с фрисби. "
        "При одном пороге изменились поза и цвет диска. При двух порогах сохранились "
        "оранжевый обод и фигура в полный рост.",
    )
    y = sub(y + 21, "Критерии успеха")
    y = para(
        y,
        "Цель — ускорить генерацию минимум в <b>1,20 раза</b>. На 200 тестовых запросах среднее "
        "отклонение от эталона без кэша (LPIPS) должно быть не выше <b>0,15</b>. Допустимое снижение "
        "средней оценки соответствия тексту (CLIPScore) — <b>1 балл</b>.",
    )
    y = sub(y + 20, "Результат на Apple M4 Pro")
    y = para(
        y,
        "С одним порогом я выполнил все три условия. Среднее время сократилось с <b>2,840 до 2,233 с</b>. "
        "Ускорение составило <b>1,272×</b>, LPIPS — <b>0,145</b>. Средний CLIPScore вырос на 0,086 балла.",
    )
    y = note(
        y + 16,
        "Самым быстрым оказалось обновление через шаг (<b>1,441×</b>). "
        "Два порога дали наименьшее среднее отклонение от эталона (<b>LPIPS 0,099</b>), "
        "но ускорение <b>1,193×</b> оказалось ниже цели.",
    )
    finish(y)


def examples():
    visuals_page(
        9,
        "Где сохраняется композиция",
        [
            (
                0,
                "Скамейка у воды · № 1",
                (
                    "Во всех четырёх кадрах совпадают линия горизонта, положение скамейки и тень от ножек. "
                    "Различия видны в ряби у берега и на земле перед скамейкой. У всех методов LPIPS &lt; 0,03."
                ),
            ),
            (
                1,
                "Две фигуры на воде · № 100",
                (
                    "Сохранились две фигуры и дуга пены. При двух порогах под ближней фигурой появилась "
                    "красноватая полоса. Кайты, которые можно ожидать по запросу, не видны и в эталоне."
                ),
            ),
        ],
    )
    visuals_page(
        10,
        "Где меняются детали и ракурс",
        [
            (
                2,
                "Двухэтажный автобус · № 180",
                (
                    "При одном пороге изменились окна второго этажа и решётка радиатора. При этом цвет и тип "
                    "автобуса соответствуют подписи, а CLIPScore вырос с 30,84 до 32,48."
                ),
            ),
            (
                3,
                "Бейсболист · № 200",
                (
                    "В эталоне игрок стоит спиной и виден в полный рост. Во всех вариантах с кэшем он показан "
                    "крупнее, лицом к зрителю или вполоборота. При двух порогах CLIPScore вырос с 28,51 до 30,99. "
                    "В запросе есть игрок, бита и поле, но ракурс не задан."
                ),
            ),
        ],
    )


def conclusions():
    y = head(11, "Выводы и ограничения", "Сколько вычислений сэкономил кэш")
    y = para(
        y,
        "Из трёх конфигураций условия по скорости и качеству выполнили две. Для этой модели я бы "
        "выбрал <b>обновление через шаг</b>. Оно сократило время на 0,869 с (30,6 %) и дало меньший "
        "средний LPIPS, чем адаптивная схема с одним порогом.",
    )
    y = sub(y + 18, "Вызовы блоков на одно изображение")
    vals = []
    for kind in FAMILIES[1:]:
        policy = selection["policies"][winners[kind]]
        length = policy["stop"] - policy["start"]
        skipped = test_stat(kind)["skips"] * length
        vals.append(
            [
                LABEL[kind],
                str(length),
                num(test_stat(kind)["skips"]),
                num(skipped),
                num(560 - skipped),
            ]
        )
    y = table(
        y,
        [110, 96, 81, 109, WIDTH - 396],
        ["Вариант", "Блоков в группе", "Пропусков", "Пропущено вызовов", "Выполнено вызовов"],
        vals,
        size=9.6,
        lead=12.6,
    )
    y = small(
        y + 9,
        "Без кэша модель выполняет 28 × 20 = 560 вызовов блоков. Число пропущенных вызовов равно "
        "размеру группы, умноженному на среднее число пропусков.",
    )
    y = para(
        y + 14,
        "С одним порогом группа пропускалась чаще, но в ней было на восемь блоков меньше. Поскольку вместе с правилом обновления менялся и размер группы, "
        "вклад каждого фактора в ускорение отдельно оценить нельзя.",
    )
    y = sub(y + 18, "Когда полезны два порога")
    y = para(
        y,
        "У двух порогов минимальный средний LPIPS. На 135 из 200 запросов "
        "изображение оказалось ближе к эталону по LPIPS, чем при обновлении через шаг. "
        "На генерацию в среднем уходило на 0,409 с больше.",
    )
    y = sub(y + 18, "Ограничения")
    y = para(
        y,
        "Я проверил одно разрешение, один ускоритель и один seed на подпись. Методы запускал "
        "последовательно. На время могли повлиять нагрев и фоновая нагрузка. Бутстрэп по запросам "
        "эти факторы не учитывает.",
    )
    y = para(
        y + 11,
        "Пик памяти активных тензоров составил 1,490–1,538 ГиБ. С учётом погрешности опроса MPS "
        "эти замеры не подтверждают экономию памяти. Во время замеров T5 уже был выгружен.",
    )
    y = note(
        y + 14,
        "Следующий эксперимент — сравнить методы на одних блоках при одинаковом числе "
        "пропусков, чередовать порядок запусков и повторить каждый запрос с несколькими seed.",
    )
    finish(y)


if __name__ == "__main__":
    get_stats()
    assert ids == ["227630", "222189", "234516", "811309"], (
        "Revisit visual observations for this run"
    )
    assert rows["dual"][ids[2]]["mask"] == rows["dual"][ids[3]]["mask"]
    assert winners == {BASE: BASE, "fixed": "f4_k2", "single": "a8_q2", "dual": "d8_early"}
    DEST.parent.mkdir(exist_ok=True, parents=True)
    c = page.c = canvas.Canvas(str(DEST), pagesize=A4)
    c.setTitle("Ускорение PixArt-α с адаптивным кэшированием")
    c.setAuthor(AUTHOR or "PixArt-α XL/2")
    c.setCreator("pixart-adaptive-cache / final_report.py")
    for draw in (
        overview,
        data_page,
        method_page,
        fixed_page,
        adaptive_page,
        selection_page,
        test_page,
        uncertainty_page,
        examples,
        conclusions,
        appendix,
    ):
        draw()
    c.save()
