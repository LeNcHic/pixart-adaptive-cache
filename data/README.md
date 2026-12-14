# Текстовые запросы COCO

Источник — [COCO Consortium, COCO 2017 validation captions](https://cocodataset.org/#download), [условия использования](https://cocodataset.org/#termsofuse), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
В проект входят только подписи. Фотографии COCO не используются.

Файл [captions_val2017.json](https://huggingface.co/datasets/merve/coco/blob/9e50abcdc1361852f34841af4939cbcd2d37c92f/annotations/captions_val2017.json)
содержит 25 014 аннотаций к 5 000 изображениям. Его SHA-256 зафиксирован в `prepare.py`.
Для каждого изображения оставлена подпись с минимальным ID. Пробелы нормализованы, дубли текстов без учёта регистра исключены.
Из упорядоченного по ID изображений списка выбраны 250 подписей через Python 3.12 random.sample с seed 20261214.
Первые 50 попали в tune.csv, следующие 200 — в test.csv. Для каждой строки отдельно задан seed начального шума.
Повторная сборка из корня проекта — `python prepare.py` или `python prepare.py путь/к/captions_val2017.json`.
