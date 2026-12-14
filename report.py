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
    y=para(191,"Можно ли пропускать часть блоков PixArt-α во время генерации, сохраняя соответствие изображения запросу? Для ответа нужен эталон без пропусков и способ заранее оценить, когда признаки изменились слишком сильно.",size=12.1,lead=17)
    y+=21
    side=(WIDTH-20)/3
    for i,(id_,title) in enumerate([("225382","Сэндвич и суп"),("640277","Толпа на улице"),("167812","Чистая гостиная")]):
        x=L+i*(side+10)
        c.drawImage(str(BASE/f"examples/{id_}.png"), x, H-y-side, side, side)
        text(x,y+side+16,title,10.2,"Bold",DARK)
        text(x,y+side+30,f"COCO {id_}   /   CLIPScore {num(by_id[id_]['clip_score'],1)}",8.5,"Body",GRAY)
    y+=side+49
    y=para(y,"<b>Рис. 1.</b> Первые три запроса из набора настройки, в порядке CSV. На первом изображении есть сэндвич, но миски супа не видно. Даже при хорошем совпадении основной темы модель может пропустить один из объектов.",size=10,lead=14,color=GRAY)
    y=sub(y+21,"Что измерено на первом этапе")
    y=para(y,f"Для всех 250 подписей COCO сохранены начальный шум, текстовые признаки и изображения без кэша. На 200 тестовых запросах среднее время составило <b>{num(test['mean_s'],3)} с</b> на изображение, наибольший наблюдаемый объём памяти тензоров составил <b>{num(test['peak_gib'],3)} ГиБ</b>, средний CLIPScore равен <b>{num(test['clip_mean'])}</b>.")
    y=para(y+11,f"Первым проверю участок <b>8–19</b>. На пяти запросах настройки корреляция Пирсона между изменениями входного сигнала и поправки составила <b>{num(correlation('8:20'))}</b> для блоков 8–19 и <b>{num(correlation('4:24'))}</b> для блоков 4–23. Это ориентир по 95 переходам для каждого участка. Переходы одной траектории зависимы.")
    y=note(y+15,"<b>Основная гипотеза.</b> При сопоставимом числе пропусков обновление по изменению признаков даст меньшее отклонение от эталона, чем обновление через фиксированный интервал. Проверка этой гипотезы запланирована на второй этап.")
    finish(y)

def page2():
    y=head(2,"Данные и воспроизводимость","Данные и модели")
    y=para(y,"Исходный файл COCO val2017 [1] содержит 25 014 подписей к 5 000 изображениям. Задача состоит в генерации по тексту, поэтому исходные фотографии не загружались. Аннотации принадлежат COCO Consortium и доступны по CC BY 4.0.")
    y=sub(y+17,"Разбиение без пересечений")
    y=para(y,"Для каждого изображения оставлена подпись с минимальным ID. После нормализации пробелов удалены повторы текста без учёта регистра. Из списка по возрастанию ID изображения выбраны 250 строк без возвращения с seed 20261214.")
    y=table(y+13,[102,71,100,WIDTH-273],["Набор","Строк","Слов в среднем","Назначение"],[
        ["tune.csv","50","10,40","Проверка сигнала и выбор порогов"],
        ["test.csv","200","10,26","Оценка фиксированных конфигураций"]])
    y=para(y+10,"Все 250 значений в каждом из полей image_id, caption_id и seed уникальны. Самый длинный запрос содержит 29 токенов T5 при лимите 120.",size=10,lead=14,color=GRAY)
    y=sub(y+18,"Состав модели")
    y=para(y,"Выбран PixArt-α XL/2 256×256 [2]. Низкое разрешение сокращает число токенов изображения и позволяет выполнить эксперимент на одном локальном GPU. Все веса заморожены. Ветви с текстом и без текста обрабатываются совместно для одного изображения.")
    y=table(y+13,[124,WIDTH-124],["Компонент","Назначение и источник"],[
        ["PixArt-α XL/2","Трансформер из версии 256×256. У него 28 блоков и 610,9 млн параметров. Лицензия CreativeML Open RAIL++-M."],
        ["T5-XXL и VAE","Репозиторий 256 содержит только трансформер. Токенизатор, энкодер, декодер и планировщик взяты из PixArt-α 512 [3] с той же лицензией."],
        ["CLIP ViT-B/32","Модель openai/clip-vit-base-patch32 [4] оценивает готовые PNG. Код OpenAI CLIP распространяется по MIT."]])
    y=para(y+14,"Положительный эмбеддинг, маска и исходный шум 1 × 4 × 32 × 32 сохранены для каждой подписи в SafeTensors. Пустой запрос закодирован один раз. Процесс T5 завершён до загрузки PixArt и VAE. Ревизии всех весов записаны в results/config.json.",size=10.5,lead=14.5)
    y=links(y+18,[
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
    y=head(3,"Генерация без кэша","Воспроизведение baseline")
    y=para(y,f"Запуск на {config['chip']} с 24 ГБ объединённой памяти. Использованы PyTorch {config['torch']}, Diffusers {config['diffusers']}, Metal (MPS) и FP16. В каждом из 20 шагов DPM-Solver++ второго порядка выполнялись все 28 блоков. Сила текстового условия (CFG) равна 4,5. Размер батча равен одному изображению.")
    y=sub(y+17,"Результаты одного прогона на запрос")
    headers=["Набор","Среднее, с","Медиана, с","P95, с","Пик*, ГиБ","CLIPScore"]
    rows=[]
    for name,d in [("Настройка",summary["tune"]),("Тест",test)]:
        rows.append([f"{name} ({d['n']})",num(d['mean_s'],3),num(d['median_s'],3),num(d['p95_s'],3),
                     num(d['peak_gib'],3),num(d['clip_mean'])])
    y=table(y+2,[104,79,81,62,81,WIDTH-407],headers,rows)
    y=para(y+9,"* Максимум по всем наблюдениям в наборе. На Metal счётчик опрашивался с паузой 2 мс. Краткий пик между отсчётами мог остаться незамеченным.",size=9.6,lead=13,color=GRAY)
    values=[r for r in metrics if r["split"]=="test"]
    w=(WIDTH-28)/2
    times=[float(r["seconds"]) for r in values]
    scores=[float(r["clip_score"]) for r in values]
    step=max(0.01,round((max(times)-min(times))/10,2))
    histogram(L,y+20,w,times,step,"Время генерации, с",TEAL)
    histogram(L+w+28,y+20,w,scores,2,"Оценка CLIPScore",ORANGE)
    y=para(y+157,f"<b>Рис. 2.</b> Распределения на 200 тестовых запросах. Высота столбца показывает число запросов. Стандартное отклонение времени равно {num(test['std_s'],3)} с, CLIPScore — {num(test['clip_std'],2)} балла.",size=9.7,lead=13.4,color=GRAY)
    y=sub(y+16,"Границы измерения")
    y=para(y,"<b>Время.</b> После трёх прогревочных изображений таймер запускается при готовых входах на GPU. Синхронизация выполняется до старта и перед остановкой таймера. Учтены шаги диффузии, декодирование VAE и обработка тензора. Запись PNG, T5 и CLIP исключены.",size=10.5,lead=14.5)
    y=para(y+9,f"<b>Память.</b> Измерялась память активных тензоров по torch.mps.current_allocated_memory(). Дополнительно записан объём памяти драйвера с учётом резервов. Его наблюдаемый максимум на тесте равен {num(max(int(r['driver_bytes']) for r in values)/2**30,3)} ГиБ.",size=10.5,lead=14.5)
    y=para(y+9,"<b>CLIPScore.</b> Для каждой пары из PNG и исходной подписи вычислено 100 × max(0, cos(v, t)), где v и t — признаки изображения и текста CLIP в FP32 [5]. Итоговая оценка равна среднему по парам. Её нельзя интерпретировать как процент правильных ответов.",size=10.5,lead=14.5)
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
    y=head(4,"Что можно пропустить","Архитектура и метод")
    y=para(y,"Соседние состояния связаны одним шагом численного решателя. Текст остаётся тем же, а по мере уточнения латента многие промежуточные признаки меняются плавно. Шаги различаются по величине, и нелинейные блоки способны усилить малое изменение. Поэтому одинаковый интервал обновления подходит не для всех участков траектории.")
    y=sub(y+18,"Два участка трансформера")
    y=para(y,"Из латента 4 × 32 × 32 формируются 256 патчей размером 2 × 2. Каждый патч представлен вектором длины 1152. Блоки сохраняют форму тензора, поэтому можно заменить целый участок вычислений одной прибавкой на его выходе.")
    block_strip(y+15,4,24)
    block_strip(y+40,8,20)
    y=para(y+69,"<b>Рис. 3.</b> Блоки пронумерованы от 0 до 27. Зелёным выделены кандидаты на пропуск. Крайние блоки выполняются всегда, как и входная проекция, выходная голова и шаг решателя.",size=9.8,lead=13.5,color=GRAY)
    y=para(y+13,"Участок 4–23 охватывает 20 блоков с дорогими вычислениями внимания и полносвязных слоёв. Вариант 8–19 оставляет восемь точных блоков с каждой стороны, что может уменьшить накопление ошибки.")
    y=sub(y+17,"В кэше хранится поправка")
    y=formula(y+1,"Обновление     r = F(h) − h                 Повторное использование     y = h + r")
    y=para(y+11,"Здесь h — текущий вход участка, F — последовательность выбранных блоков. При обновлении возвращается точное F(h). При пропуске к новому h добавляется последняя сохранённая поправка r. Так в следующий блок попадает и текущее состояние. Для ветвей CFG поправки хранятся раздельно и сбрасываются между запросами.")
    y=note(y+13,"Две ветви по 256 × 1152 чисел FP16 занимают 1,125 МиБ для одной поправки. Адаптивному варианту нужен ещё предыдущий сигнал такого же размера. Дополнительные временные тензоры могут повысить пик памяти, даже если время генерации сократится.")
    y=sub(y+15,"Фиксированный интервал")
    y=para(y,"При интервале k полное обновление выполняется на шагах 1, 1 + k, 1 + 2k и далее. Последний шаг всегда точный. Вариант k = 1 должен воспроизвести исходный расчёт и служит проверкой реализации. Для основного сравнения выбраны k = 2, 3 и 4.")
    y=links(y+15,[("[6] Diffusers 0.35.2. Реализация PixArtTransformer2DModel","https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/models/transformers/pixart_transformer_2d.py")])
    finish(y)

def curves(y):
    seq = range(2,21)
    group=[r for r in probe if r["span"]=="4:24"]
    vals=[[median(float(row[k]) for row in group if int(row["step"])==s) for s in seq]
          for k in ("input_rel","residual_rel")]
    top=np.ceil(max(map(max,vals))*10)/10
    x0=L+35
    dx=(WIDTH-51)/18
    text(x0,y+9,"Модулированный вход",9.2,"Bold",TEAL)
    text(x0+160,y+9,"Поправка участка",9.2,"Bold",ORANGE)
    text(R,y+9,"Относительное изменение",8.5,"Body",GRAY,"right")
    def pos(v):
        return y+121-92*v/top
    for v in (0,top/2,top):
        line(x0,pos(v),x0+18*dx,color=LINE,width=0.5)
        text(x0-5,pos(v)+3,num(v),8,"Body",GRAY,"right")
    for s in seq:
        if s%2==0:
            text(x0+(s-2)*dx,y+135,str(s),8.5,"Body",GRAY,"center")
    for arr,color in zip(vals,[TEAL,ORANGE]):
        for j in range(18):
            line(x0+j*dx,pos(arr[j]),x0+(j+1)*dx,pos(arr[j+1]),color=color,width=1.6)
        c.setFillColor(HexColor(color))
        for j,v in enumerate(arr):
            c.circle(x0+j*dx,H-pos(v),2,stroke=0,fill=1)
    return y+142

def page5():
    y=head(5,"Когда обновлять кэш","Адаптивный критерий")
    y=para(y,"TeaCache [7] оценивает изменение выхода по входу, модулированному эмбеддингом шага. Авторы подбирают полином для перевода относительного L1-изменения входа в оценку изменения выхода и суммируют эти оценки. В PixArt кэшируется только часть сети, поэтому готовые коэффициенты от другой модели переносить рискованно.")
    y=sub(y+14,"Сигнал до первого пропускаемого блока")
    y=para(y,"Для входа h беру нормализацию, масштаб и сдвиг из первого блока участка [8]. До вычисления внимания доступны все данные для сравнения сигнала u с предыдущим шагом.",size=10.6,lead=14.5)
    y=formula(y+10,"u = LayerNorm(h) × (1 + scale) + shift     d = max по CFG  L1(u − v) / (L1(v) + ε)")
    y=para(y+9,"L1 — среднее абсолютных значений, ε = 0,000001, v — сигнал предыдущего шага. На каждом шаге сумма A увеличивается на d. При A ≥ τ выполняется пересчёт и A обнуляется. Иначе используется сохранённая поправка. Сигнал v заменяется на u в обоих случаях. Сначала проверю прямую сумму без полинома.",size=10.5,lead=14.5)
    y=curves(y+14)
    y=para(y+5,"<b>Рис. 4.</b> Медианы по первым пяти запросам настройки, блоки 4–23. По горизонтали указан номер шага. Изменение поправки доступно после расчёта блоков и используется только для проверки сигнала.",size=9.6,lead=13,color=GRAY)
    y=sub(y+14,"Сколько стоит решение о пропуске")
    rows=[]
    for label in ("4:24","8:20"):
        m=costs[label]
        rows.append(["4–23" if label=="4:24" else "8–19",num(m["check_ms"],3),
                     num(m["add_ms"],3),num(m["full_ms"],3),
                     num(100*(m["check_ms"]+m["add_ms"])/m["full_ms"],1)+" %"])
    y=table(y,[72,105,112,105,WIDTH-394],["Блоки","Проверка, мс","Сложение, мс","Участок, мс","Доля затрат"],rows)
    y=para(y+9,"Медианы 20 повторов после трёх прогревов на входе шага 10 первого запроса. Проверка включает чтение скаляра на CPU. Доля затрат равна сумме первых двух времён, делённой на третье. Ускорение всей генерации ещё предстоит измерить.",size=9.7,lead=13.4,color=GRAY)
    y=links(y+13,[("[7] Liu et al. Timestep Embedding Tells: It’s Time to Cache for Video Diffusion. CVPR 2025","https://arxiv.org/abs/2411.19108"),
                   ("[8] Diffusers 0.35.2. BasicTransformerBlock, ветка ada_norm_single","https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/models/attention.py")])
    finish(y)

def page6():
    y=head(6,"План экспериментов","Этап 2")
    y=para(y,"Ранние ошибки могут изменить всю композицию. На поздних шагах остаётся мало времени для исправления деталей. Проверю оба направления изменения порога. Первый и последний шаги всегда точные.")
    y=sub(y+16,"Выбор конфигурации на 50 запросах")
    y=table(y+1,[114,163,WIDTH-277],["Стратегия","Параметры","Что проверяется"],[
        ["Без пропусков","Исходная модель и k = 1","Совпадение выхода при отключённых пропусках и накладные расходы"],
        ["Фиксированная","k = 2, 3, 4","Как частота обновлений влияет на время и искажения"],
        ["Один порог","τ = q, 2q или 3q","Эффект адаптации при близкой доле пропусков"],
        ["Два порога","(τ / 2, τ), (τ, τ / 2)","Где полезнее снизить порог, на шагах 1–10 или 11–20"]],size=10,lead=13.3)
    y=para(y+11,"Для каждого участка отдельно q равен медиане d по 50 полным траекториям настройки. Для двух порогов беру лучший единый τ. Чем меньше порог, тем чаще обновляется кэш. Обе схемы ограничу тремя пропусками подряд. Сравню участки 4–23 и 8–19.",size=10.5,lead=14.5)
    y=sub(y+12,"Метрики и правило выбора")
    y=para(y,"Шум, эмбеддинги T5, GPU, точность, CFG и планировщик одинаковы. После трёх прогревов выполняется один запуск на подпись с учётом времени проверки. Ускорение равно отношению средних времён эталона и варианта. Также измерю P95, пик памяти и долю пропусков.")
    y=note(y+10,"<b>Рабочая цель проекта.</b> Ускорение от 1,20× при снижении среднего CLIPScore не более чем на 1 балл и среднем LPIPS не выше 0,15. Это заранее выбранные ориентиры. Если ни один вариант их не достигнет, покажу компромисс между скоростью и качеством.")
    y=para(y+11,"LPIPS [9] с сетью AlexNet сравнит каждое изображение с его версией без кэша в диапазоне RGB от −1 до 1. Меньшее значение означает большее сходство. Среди допустимых настроек в каждой стратегии выберу самую быструю и зафиксирую её до оценки на 200 тестовых запросах.",size=10.5,lead=14.5)
    y=sub(y+12,"Проверка результата и риски")
    y=para(y,"На тесте оценю 95%-е интервалы парным бутстрэпом (1 000 выборок) и покажу типичные и худшие пары по LPIPS. При малом ускорении проверю стоимость синхронизации, при слабом сигнале — его калибровку на 50 запросах. Один seed на подпись ограничивает выводы об устойчивости к шуму.",size=10.5,lead=14.5)
    y=links(y+15,[("[9] Zhang et al. The Unreasonable Effectiveness of Deep Features as a Perceptual Metric. CVPR 2018","https://arxiv.org/abs/1801.03924")])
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
