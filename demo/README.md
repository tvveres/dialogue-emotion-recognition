# Распознавание эмоций в английских репликах

## Демо без обучения

1. Скачайте [MELD_k5.zip](https://github.com/tvveres/dialogue-emotion-recognition/releases/download/v1.0/MELD_k5.zip). Можно выбрать другое окно в [списке моделей](https://github.com/tvveres/dialogue-emotion-recognition/releases/tag/v1.0).
2. Откройте [демо в Colab](https://colab.research.google.com/github/tvveres/dialogue-emotion-recognition/blob/main/demo/MELD_demo.ipynb). В панели «Файлы» загрузите ZIP без распаковки. Значение k должно совпадать с именем архива.
3. Выполните все ячейки. Для следующего примера измените текст в последней ячейке и запустите только её. Предыдущие сообщения указывайте от старых к новым через вертикальную черту.

Для локального запуска поместите ZIP в каталог рядом с demo.py. Установите зависимости в отдельной среде Python 3.13 и выполните команды из каталога demo.

```bash
python3 -m pip install -r requirements.txt
python3 demo.py --k 5 --history "I have some news. | You got the job!" --text "Are you serious?"
```

Скрипт проверяет контрольную сумму архива. После установки зависимостей модель работает локально. Три числа на выходе показывают оценки softmax для конкретной реплики. Они не измеряют точность на тесте.

## Доступные веса

| Архив | Содержимое | Как использовать |
|---|---|---|
| MELD_k0, MELD_k1, MELD_k3, MELD_k5 | Четыре модели DistilBERT для MELD | Демо в Colab или demo.py |
| DailyDialog_k0 | DistilBERT без истории, DailyDialog | Модель и токенизатор в DailyDialog/k0 после распаковки, см. № 13 |
| NLP_14_weights | Две модели DialogueRNN | Архитектура и замороженный энкодер из № 14 |

Для остальных конфигураций доступны метрики и код обучения в [ноутбуках](../notebooks). [Сохранение моделей MELD](MELD_save_models.ipynb) позволяет повторить обучение и записать результаты на свой Google Диск. Для обычного демо этот шаг не нужен.

Базовая модель [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased) опубликована на условиях [Apache 2.0](Apache-2.0.txt). Мы дообучили её для классификации семи эмоций на MELD и DailyDialog. [Контрольные суммы архивов](SHA256SUMS.txt).
