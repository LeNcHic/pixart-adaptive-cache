"""Regenerate the six-page Russian report from the published CSV files and examples."""
import csv
import json
from pathlib import Path
from statistics import median
import os

import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

AUTHOR = os.environ.get("REPORT_AUTHOR", "")
REPO = "https://github.com/LeNcHic/pixart-adaptive-cache"
BASE = Path("results")
PDF = Path("output/pdf/pixart-stage1.pdf")
PDF.parent.mkdir(parents=True, exist_ok=True)
W, H = A4
L = 48
R = W-L
WIDTH = R-L
DARK = "#182E3A"
TEXT = "#233946"
TEAL = "#006C65"
MINT = "#E5F3F0"
GRAY = "#4B636D"
PALE = "#F0F4F5"
LINE = "#CDDCDE"
ORANGE = "#BA502C"

for role, apple, linux in [
        ("Body", "Arial", "DejaVuSans"), ("Bold", "Arial Bold", "DejaVuSans-Bold"),
        ("Title", "Georgia Bold", "DejaVuSerif-Bold")]:
    file = Path("/System/Library/Fonts/Supplemental") / (apple + ".ttf")
    if not file.exists():
        file = Path("/usr/share/fonts/truetype/dejavu") / (linux + ".ttf")
    pdfmetrics.registerFont(TTFont(role, str(file)))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Bold")

def data_csv(name):
    with (BASE/name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))

def num(x, n=2):
    return f"{float(x):.{n}f}".replace(".", ",")

def text(x, y, s, size=10, font="Body", color=TEXT, align="left"):
    c.setFillColor(HexColor(color))
    c.setFont(font, size)
    width = pdfmetrics.stringWidth(str(s), font, size)
    dx = {"left": 0, "right": width, "center": width/2}[align]
    if x-dx < L-2 or x-dx+width > R+2:
        raise ValueError(f"Horizontal overflow: {s}")
    c.drawString(x-dx, H-y, str(s))

def line(x, y, end, yy=None, color=LINE, width=0.8):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.line(x,H-y,end,H-(yy if yy is not None else y))

def rect(x, y, w, h, color):
    c.setFillColor(HexColor(color))
    c.rect(x,H-y-h,w,h,stroke=0,fill=1)

def para(y, content, x=L, w=WIDTH, size=11, lead=15.4, color=TEXT, font="Body"):
    p = Paragraph(content, ParagraphStyle("p", fontName=font, fontSize=size,
                  leading=lead, textColor=HexColor(color), alignment=TA_LEFT,
                  splitLongWords=False))
    _, height = p.wrap(w, H)
    p.drawOn(c,x,H-y-height)
    return y+height

def sub(y, title):
    text(L, y+13, title, 14, "Bold", DARK)
    return y+23

def head(n, title, section):
    c.bookmarkPage(f"p{n}")
    c.addOutlineEntry(section, f"p{n}")
    text(L, 39, "PIXART-α     /     РУБЕЖНЫЙ КОНТРОЛЬ", 9, "Bold", TEAL)
    text(R, 39, section.upper(), 9, "Bold", GRAY, "right")
    line(L,51,R)
    if title:
        text(L, 93, title, 22, "Title", DARK)
    line(L, H-48, R)
    text(L, H-29, (AUTHOR+"     /     " if AUTHOR else "")+"Этап 1", 9, "Body", GRAY)
    text(R-62,H-29,"github.com/LeNcHic/pixart-adaptive-cache",9,"Body",TEAL,"right")
    c.linkURL(REPO,(R-245,25,R-62,40),relative=0,thickness=0)
    text(R, H-29, f"{n:02}   /   06", 9, "Bold", TEAL, "right")
    return 114

def finish(y):
    print("page", c.getPageNumber(), "content ends at", round(y), "of 781")
    if y > 781:
        raise ValueError("Body would overlap footer")
    c.showPage()

def note(y, content):
    rect(L, y, 3, 2, TEAL)
    end = para(y+9, content, L+14, WIDTH-22, size=10.5, lead=14.5, color=DARK)
    rect(L, y+1, 3, end-y+7, TEAL)
    return end+9

def formula(y, s):
    rect(L,y,WIDTH,34,MINT)
    text(L+12,y+22,s,11.2,"Bold",TEAL)
    return y+34

def table(y, widths, headrow, rows, size=10, lead=13):
    assert abs(sum(widths)-WIDTH)<0.01
    for j, row in enumerate([headrow]+rows):
        cells = []
        for w, val in zip(widths,row,strict=True):
            style = ParagraphStyle("cell",fontName="Bold" if not j or len(cells)==0 else "Body",
                     textColor=HexColor("#FFFFFF" if not j else DARK),fontSize=size if j else size-0.3,
                     leading=lead)
            cell = Paragraph(str(val),style)
            cells.append((cell,cell.wrap(w-15,500)[1],w))
        height=max(h for _,h,_ in cells)+13
        rect(L,y,WIDTH,height,DARK if not j else (PALE if j%2 else "#FFFFFF"))
        x=L
        for cell,h,w in cells:
            cell.drawOn(c, x+7.5, H-y-(height+h)/2+1)
            x+=w
        y+=height
    line(L,y,R)
    return y

def links(y, refs):
    line(L,y,R)
    y+=9
    for ref,url in refs:
        text(L,y+9,ref,9,"Body",TEAL)
        c.linkURL(url,(L,H-y-12,L+pdfmetrics.stringWidth(ref,"Body",9),H-y+1),relative=0,thickness=0)
        y+=14
    return y

def correlation(span):
    pairs = np.array([[float(r["input_rel"]),float(r["residual_rel"])] for r in probe if r["span"]==span])
    return np.corrcoef(pairs.T)[0,1]


def page1():
    head(1,None,"Постановка задачи")
    text(L,101,"Ускорение диффузионных",26,"Title",DARK)
    text(L,135,"моделей с адаптивным",26,"Title",DARK)
    text(L,169,"кэшированием",26,"Title",DARK)
    y=para(191,"На каждом из 20 шагов генерации PixArt-α заново выполняет 28 блоков трансформера. "
           "Я проверяю, когда можно пропустить часть блоков и использовать сохранённые признаки "
           "без заметной потери качества.",size=11.8,lead=16.5)
    y+=21
    side=(WIDTH-20)/3
    for i,(id_,title) in enumerate([("225382","Сэндвич и суп"),("640277","Толпа на улице"),("167812","Чистая гостиная")]):
        x=L+i*(side+10)
        c.drawImage(str(BASE/f"examples/{id_}.png"), x, H-y-side, side, side)
        text(x,y+side+16,title,10.2,"Bold",DARK)
        text(x,y+side+30,f"COCO {id_}   /   CLIPScore {num(by_id[id_]['clip_score'],1)}",8.5,"Body",GRAY)
    y+=side+49
    y=para(y,"<b>Рис. 1.</b> Первые три изображения без кэша. В первом запросе упомянуты сэндвич и миска супа. "
           "Супа на картинке нет. Без эталона эту ошибку можно было бы приписать кэшированию.",
           size=10,lead=14,color=GRAY)
    y=sub(y+21,"Результат первого этапа")
    y=para(y,"Я сгенерировал по одному эталонному изображению для 250 подписей COCO. "
           "Для каждого запроса сохранил начальный шум и текстовые признаки. "
           "На втором этапе подам те же данные модели с кэшем и сравню изображения попарно.")
    y=para(y+12,f"На 200 тестовых запросах генерация занимала в среднем <b>{num(test['mean_s'],3)} с</b> "
           f"на изображение. Средний CLIPScore составил <b>{num(test['clip_mean'])}</b>. "
           f"Наблюдаемый пик памяти тензоров — <b>{num(test['peak_gib'],3)} ГиБ</b>.")
    y=note(y+15,"<b>Гипотеза.</b> При близкой доле пропусков обновление по изменению признаков "
           "даст меньше искажений, чем обновление через равные интервалы. Для проверки сравню "
           "расстояния LPIPS до эталонных изображений.")
    finish(y)


def page2():
    y=head(2,"Выборка и модель","Подготовка эксперимента")
    y=para(y,"Из COCO val2017 я взял только текстовые описания. В наборе 25 014 подписей "
           "к 5 000 фотографиям. Лицензия на аннотации COCO Consortium — CC BY 4.0 [1].")
    y=sub(y+19,"Отбор 250 запросов")
    y=para(y,"Для каждого изображения я оставил подпись с наименьшим ID, убрал лишние пробелы "
           "и исключил дубликаты без учёта регистра. Из списка, отсортированного по ID фотографий, "
           "случайно выбрал 250 подписей (seed 20261214).")
    y=table(y+14,[113,89,WIDTH-202],["Файл","Запросов","Назначение"],[
        ["tune.csv","50","Выбор блоков и порогов обновления"],
        ["test.csv","200","Сравнение вариантов после настройки"]])
    y=para(y+11,"Тексты и ID фотографий не повторяются. Для каждой подписи задан свой seed.",
           size=10.4,lead=14.5,color=GRAY)
    y=sub(y+20,"Почему PixArt-α XL/2")
    y=para(y,"Я выбрал версию 256×256 [2] для работы на одном GPU. "
           "При таком разрешении на каждом шаге нужно обработать всего 256 токенов изображения. Все веса оставил без изменений.")
    y=table(y+14,[123,WIDTH-123],["Компонент","Роль в эксперименте"],[
        ["PixArt-α XL/2","Трансформер предсказывает шум на каждом шаге. "
         "В нём 28 блоков и 610,9 млн параметров. Лицензия CreativeML Open RAIL++-M."],
        ["T5-XXL и VAE","В версии 256 опубликован только трансформер. "
         "Текстовый энкодер T5, декодер VAE, токенизатор и планировщик я взял из PixArt-α 512 [3]. "
         "Лицензия та же."],
        ["CLIP ViT-B/32","Оценивает соответствие изображения исходной подписи [4]. "
         "Код OpenAI CLIP доступен по лицензии MIT."]])
    y=sub(y+16,"Текст и начальный шум")
    y=para(y,"Я заранее вычислил эмбеддинги всех подписей и пустого запроса, сохранил их "
           "вместе с масками и выгрузил T5 из памяти GPU. Для каждой подписи записал начальный "
           "шум размером 1 × 4 × 32 × 32. Версии весов указаны в results/config.json.",size=10.6,lead=14.8)
    y=links(y+14,[
        ("[1] COCO Consortium. Условия использования аннотаций, CC BY 4.0","https://cocodataset.org/#termsofuse"),
        ("[2] PixArt-α. Конфигурация XL/2 256×256 и карточка модели","https://huggingface.co/PixArt-alpha/PixArt-XL-2-256x256"),
        ("[3] PixArt-α. Общие компоненты конвейера 512×512","https://huggingface.co/PixArt-alpha/PixArt-XL-2-512x512/tree/main"),
        ("[4] OpenAI. CLIP ViT-B/32, карточка модели","https://huggingface.co/openai/clip-vit-base-patch32")])
    finish(y)

def histogram(x,y,w,values,step,title,color):
    lo = np.floor(min(values)/step) * step
    hi = (np.floor(max(values)/step)+1)*step
    edges = np.linspace(lo,hi,int(round((hi-lo)/step))+1)
    counts,_ = np.histogram(values, bins=edges)
    top = int(np.ceil(max(counts)/10)*10)
    text(x,y+9,title,10,"Bold",DARK)
    width = w-22
    x+=22
    for level in [0,top//2,top]:
        yy=y+110-82*level/top
        line(x,yy,x+width,color=LINE,width=0.5)
        text(x-5,yy+3,str(level),8,"Body",GRAY,"right")
    bar = width/len(counts)
    for i,n in enumerate(counts):
        h=82*n/top
        rect(x+i*bar+0.6,y+110-h,max(0.5,bar-1.2),h,color)
    for j in sorted({0,len(counts)//2,len(counts)}):
        text(x+j*bar,y+123,num(edges[j],2 if step < 1 else 0),8.2,"Body",GRAY,
             "left" if j==0 else "right" if j==len(counts) else "center")

def page3():
    y=head(3,"Генерация без кэша","Результаты первого этапа")
    y=para(y,f"Я запустил PixArt-α на {config['chip']} с 24 ГБ общей памяти "
           f"(PyTorch {config['torch']}, MPS, Diffusers {config['diffusers']}). "
           "Генерировал по одному изображению в FP16 за 20 шагов DPM-Solver++ второго порядка. "
           "На каждом шаге модель объединяла предсказания с текстом и без него с коэффициентом CFG 4,5.")
    y=sub(y+18,"Время, память и соответствие тексту")
    headers=["Набор","Среднее, с","Медиана, с","P95, с","Пик*, ГиБ","CLIPScore"]
    rows=[]
    for name,d in [("Настройка",summary["tune"]),("Тест",test)]:
        rows.append([f"{name} ({d['n']})",num(d['mean_s'],3),num(d['median_s'],3),num(d['p95_s'],3),
                     num(d['peak_gib'],3),num(d['clip_mean'])])
    y=table(y+2,[104,79,81,62,81,WIDTH-407],headers,rows)
    y=para(y+9,"* Максимальный объём памяти активных тензоров за весь прогон. "
           "Между опросами счётчика MPS проходило не менее 2 мс, поэтому короткий пик мог остаться незамеченным.",
           size=9.6,lead=13,color=GRAY)
    values=[r for r in metrics if r["split"]=="test"]
    w=(WIDTH-28)/2
    times=[float(r["seconds"]) for r in values]
    scores=[float(r["clip_score"]) for r in values]
    step=max(0.01,round((max(times)-min(times))/10,2))
    histogram(L,y+20,w,times,step,"Время генерации, с",TEAL)
    histogram(L+w+28,y+20,w,scores,2,"CLIPScore, баллы",ORANGE)
    y=para(y+157,f"<b>Рис. 2.</b> Распределения по 200 тестовым запросам. По вертикали указано число запросов. "
           f"В 95 % случаев генерация заняла не более {num(test['p95_s'],3)} с.",size=10,lead=13.8,color=GRAY)
    y=sub(y+18,"Как я проводил замеры")
    y=para(y,"<b>Время.</b> После трёх прогревов я измерил время генерации один раз для каждого запроса. "
           "Перед запуском и остановкой таймера синхронизировал GPU. Замер охватывает 20 шагов диффузии, "
           "декодирование VAE и подготовку тензора изображения. Кодирование текста, запись PNG и расчёт "
           "CLIPScore выполнялись отдельно.",size=10.8,lead=15.3)
    y=para(y+12,f"<b>Память.</b> С учётом резервов и служебной памяти драйвер Metal выделял на тесте "
           f"до {num(max(int(r['driver_bytes']) for r in values)/2**30,3)} ГиБ. В results/metrics.csv я сохранил "
           "оба показателя — объём памяти тензоров и общий объём выделенной памяти.",size=10.8,lead=15.3)
    y=para(y+12,"<b>CLIPScore.</b> С помощью CLIP в FP32 я получил векторы изображения v и подписи t. "
           "Для каждой пары вычислил 100 × max(0, cos(v, t)) [5] и усреднил оценки по каждому набору.",
           size=10.8,lead=15.3)
    y=links(y+14,[("[5] TorchMetrics. Определение CLIPScore для пары «изображение — текст»","https://lightning.ai/docs/torchmetrics/stable/multimodal/clip_score.html")])
    finish(y)

def block_strip(y,a,b):
    text(L,y+12,f"{a}–{b-1}",10.5,"Bold",DARK)
    x0=L+57
    dx=(WIDTH-57)/28
    for j in range(28):
        x=x0+j*dx
        rect(x,y,dx-1.6,16,TEAL if a<=j<b else "#DCE6E8")
        if j in (0,a,b-1,27):
            text(x+(dx-1.6)/2,y+11,str(j),7.4,"Bold","#FFFFFF" if a<=j<b else GRAY,"center")

def page4():
    y=head(4,"Какие блоки кэшировать","Метод")
    y=para(y,"Между соседними шагами текст остаётся тем же, а представление изображения "
           "обычно меняется плавно. Если группа блоков вносит почти ту же поправку, "
           "что и на прошлом шаге, её можно взять из кэша.")
    y=sub(y+18,"Что хранить в кэше")
    y=para(y,"Обозначим вход группы блоков через h, а её выход через F(h). "
           "Я сохраню разность между выходом и входом. "
           "При пропуске прибавлю её к новому входу.")
    y=formula(y+12,"При обновлении     r = F(h) − h                 При пропуске     y = h + r")
    y=para(y+12,"Например, на шестом шаге к текущему входу можно прибавить поправку с пятого. "
           "Для ветвей с текстом и без текста сохраняются отдельные поправки. "
           "Перед новым запросом кэш очищается.")
    y=sub(y+18,"Два варианта для PixArt-α")
    y=para(y,"Из карты 32 × 32 трансформер получает 256 фрагментов 2 × 2. "
           "Каждому соответствует вектор из 1 152 чисел. Размерность сохраняется во всех "
           "28 блоках [6], поэтому одну схему кэширования можно проверить на двух участках.")
    block_strip(y+15,4,24)
    block_strip(y+40,8,20)
    y=para(y+68,"<b>Рис. 3.</b> Зелёным выделены блоки, которые можно пропустить. "
           "Серые блоки, входная и выходная проекции и шаг решателя выполняются всегда.",
           size=9.8,lead=13.5,color=GRAY)
    y=sub(y+16,"Сколько времени занимают операции")
    rows=[]
    for label in ("4:24","8:20"):
        m=costs[label]
        rows.append(["4–23" if label=="4:24" else "8–19",num(m["full_ms"],3),
                     num(m["check_ms"],3),num(m["add_ms"],3),
                     num(100*(m["check_ms"]+m["add_ms"])/m["full_ms"],1)+" %"])
    y=table(y,[68,117,105,109,WIDTH-399],["Блоки","Весь участок, мс","Проверка, мс","Сложение, мс","Доля затрат"],rows)
    y=para(y+8,"Медианы 20 замеров после трёх прогревов на шаге 10 первого запроса. "
           "Проверка включает чтение сигнала на CPU. Доля затрат = (проверка + сложение) / время расчёта участка.",
           size=9.7,lead=13.4,color=GRAY)
    difference=costs["4:24"]["full_ms"]-costs["8:20"]["full_ms"]
    y=para(y+13,f"На этом шаге расчёт блоков 4–23 занял на <b>{num(difference)} мс</b> больше, "
           "чем расчёт блоков 8–19. Поэтому выгоднее пропускать 20 блоков, если качество одинаково. "
           "Остаётся проверить, изменится ли качество при переходе с 12 блоков на 20.",
           size=10.7,lead=14.8)
    y=links(y+14,[("[6] Diffusers 0.35.2. Реализация PixArtTransformer2DModel",
                  "https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/models/transformers/pixart_transformer_2d.py")])
    finish(y)


def curves(y):
    # Use equal axes so the size of the changes is comparable across the two groups.
    seq=range(2,21)
    spans=("4:24","8:20")
    medians={}
    for span in spans:
        group=[r for r in probe if r["span"]==span]
        medians[span]=[[median(float(r[k]) for r in group if int(r["step"])==i) for i in seq]
                       for k in ("input_rel","residual_rel")]
    top=np.ceil(np.max(list(medians.values()))*10)/10
    width=(WIDTH-23)/2
    text(L,y+9,"Изменение входа",9.4,"Bold",TEAL)
    text(L+172,y+9,"Изменение поправки",9.4,"Bold",ORANGE)
    text(R,y+9,"По горизонтали — шаг",9.0,"Body",GRAY,"right")
    for n,span in enumerate(spans):
        x0=L+n*(width+23)+29
        dx=(width-35)/18
        title="Блоки 4–23" if n==0 else "Блоки 8–19"
        text(x0,y+31,title,10,"Bold",DARK)
        text(x0+18*dx,y+31,f"Корреляция {num(correlation(span))}",9.6,"Bold",DARK,"right")
        def pos(v):
            return y+131-86*v/top
        for v in (0,top/2,top):
            line(x0,pos(v),x0+18*dx,color=LINE,width=0.5)
            text(x0-5,pos(v)+3,num(v),8,"Body",GRAY,"right")
        for i in (2,5,8,11,14,17,20):
            text(x0+(i-2)*dx,y+144,str(i),8.5,"Body",GRAY,"center")
        for arr,color in zip(medians[span],[TEAL,ORANGE]):
            for j in range(18):
                line(x0+j*dx,pos(arr[j]),x0+(j+1)*dx,pos(arr[j+1]),color=color,width=1.5)
            c.setFillColor(HexColor(color))
            for j,v in enumerate(arr):
                c.circle(x0+j*dx,H-pos(v),1.6,stroke=0,fill=1)
    return y+151


def page5():
    y=head(5,"Когда обновлять кэш","Проверка сигнала")
    y=para(y,"Если измерять изменение поправки на выходе, придётся каждый раз выполнять все блоки. "
           "Поэтому я оцениваю его по признакам на входе в первый блок участка.")
    y=sub(y+18,"Критерий обновления")
    y=para(y,"В TeaCache [7] входные признаки преобразуют с учётом номера шага. По их изменению "
           "авторы оценивают изменение выхода с помощью полинома. Эти оценки накапливают "
           "до заданного порога. В PixArt я сначала проверю более простой вариант без полинома.")
    y=para(y+12,"Сигнал u снимаю перед вычислением внимания [8]. Масштаб и сдвиг зависят от шага. "
           "В каждой ветви CFG сравниваю u с предыдущим сигналом v. "
           "Для решения о пропуске беру большее из двух относительных изменений.",size=10.7,lead=14.8)
    y=formula(y+10,"u = LayerNorm(h) × (1 + scale) + shift        d = max по ветвям  L1(u − v) / (L1(v) + ε)")
    y=para(y+11,"L1 — среднее абсолютных значений, ε = 0,000001. "
           "На каждом шаге прибавлю d к сумме изменений и заменю v на u. "
           "Пока сумма меньше τ, возьму поправку из кэша. При достижении порога обновлю кэш "
           "и обнулю сумму.",size=10.7,lead=14.8)
    y=sub(y+17,"Связь сигнала с изменением поправки")
    y=curves(y+4)
    y=para(y+4,"<b>Рис. 4.</b> На графиках показаны медианы по первым пяти запросам из tune.csv. "
           "Коэффициент Пирсона рассчитан по всем 95 переходам между шагами для каждого "
           "участка (5 запросов × 19 переходов).",size=9.8,lead=13.5,color=GRAY)
    y=para(y+14,"На шаге 11 у блоков 4–23 поправка резко меняется, а сигнал почти не реагирует. "
           "У блоков <b>8–19</b> связь сильнее, поэтому с них начну эксперименты. "
           "Вывод предварительный — запросов всего пять, а шаги внутри каждой генерации зависимы.",
           size=10.8,lead=15)
    y=links(y+17,[("[7] Liu et al. Timestep Embedding Tells: It’s Time to Cache for Video Diffusion. CVPR 2025","https://arxiv.org/abs/2411.19108"),
                   ("[8] Diffusers 0.35.2. BasicTransformerBlock, ветка ada_norm_single","https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/models/attention.py")])
    finish(y)


def page6():
    y=head(6,"План экспериментов","Этап 2")
    y=para(y,"Проверю обе группы блоков. Первый и последний шаги выполню полностью. "
           "После трёх пропусков подряд обновлю кэш.")
    y=sub(y+18,"Настройка на 50 запросах")
    y=para(y,"Для каждого участка найду медиану q по 950 значениям d (50 запросов × 19 переходов "
           "без кэша). Чем ниже порог, тем чаще обновляется кэш.")
    y=table(y+13,[114,149,WIDTH-263],["Вариант","Параметры","Что проверю"],[
        ["Контроль","Каждый шаг, k = 1","Совпадает ли результат с эталоном, если ничего не пропускать"],
        ["По расписанию","Интервал k = 2, 3, 4<br/>Начало с шага 1","Как меняются скорость и качество с ростом интервала"],
        ["Один порог","τ = q, 2q или 3q","Уменьшаются ли искажения при близкой доле пропусков"],
        ["Два порога","(τ / 2, τ) и (τ, τ / 2)","На каких шагах важнее снизить порог — 1–10 или 11–20"]],size=10,lead=13.3)
    y=para(y+12,"Снижу лучший единый порог τ вдвое на шагах 1–10, а в отдельном запуске — на шагах 11–20. "
           "Ранняя ошибка может изменить композицию, а на исправление поздней остаётся мало шагов.",
           size=10.6,lead=14.5)
    y=sub(y+17,"Критерии успеха")
    y=para(y,"Отклонение от эталона измерю по LPIPS [9] (AlexNet, RGB от −1 до 1). Чем меньше "
           "LPIPS, тем ближе изображения. Соответствие тексту оценю по CLIPScore.")
    y=note(y+11,"<b>Цель</b> — ускорение хотя бы в 1,2 раза при среднем LPIPS не выше 0,15 "
           "и снижении среднего CLIPScore не более чем на 1 балл. Для каждой стратегии "
           "зафиксирую самый быстрый вариант, который отвечает требованиям к качеству.")
    y=sub(y+13,"Проверка на 200 тестовых запросах")
    y=para(y,"Оставлю те же шумы, эмбеддинги и параметры PixArt. "
           "На том же GPU после трёх прогревов выполню один запуск на запрос. "
           "Разделю среднее время без кэша на среднее время с кэшем, включая проверку порога. "
           "Сравню также P95, пик памяти и долю пропусков.",size=10.6,lead=14.5)
    y=para(y+10,"Построю 95%-е интервалы для ускорения и разницы CLIPScore "
           "парным бутстрэпом (1 000 выборок). Покажу типичные пары "
           "и пары с наибольшим LPIPS. Один seed на запрос не позволяет оценить влияние "
           "смены шума для одного текста.",size=10.6,lead=14.5)
    y=links(y+14,[("[9] Zhang et al. The Unreasonable Effectiveness of Deep Features as a Perceptual Metric. CVPR 2018","https://arxiv.org/abs/1801.03924")])
    finish(y)


if __name__=="__main__":
    summary=json.loads((BASE/"summary.json").read_text())
    test=summary["test"]
    config=json.loads((BASE/"config.json").read_text())
    metrics=data_csv("metrics.csv")
    by_id={r["caption_id"]:r for r in metrics}
    costs=json.loads((BASE/"cost.json").read_text())
    probe=data_csv("probe.csv")
    c=canvas.Canvas(str(PDF),pagesize=A4)
    c.setTitle("Ускорение диффузионных моделей с адаптивным кэшированием")
    c.setAuthor(AUTHOR)
    c.setSubject("PixArt-α XL/2 256×256. Рубежный контроль, этап 1")
    c.setCreator("pixart-adaptive-cache / report.py")
    for fn in (page1,page2,page3,page4,page5,page6):
        fn()
    c.save()
