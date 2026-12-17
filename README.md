# Классификация спама и кликбейта в Telegram-сообщениях

Кейс4: «Классификация спама и кликбейта: распознавание спам-сообщений и
кликбейт-заголовков». Задача разработать систему, которая классифицирует
текстовые сообщения из Telegram на два класса: spam (нежелательные
сообщения - это рекламные, мошеннические,автоматические) и clickbait

Репозиторий проекта: https://github.com/galaburda376-rgb/topic_4
Полный отчёт по заданию: [REPORT.md](REPORT.md).

## Задание 4. Голосовой Telegram-бот

[Открыть итоговый ноутбук в Colab](https://colab.research.google.com/github/galaburda376-rgb/topic_4/blob/main/notebooks/task4.ipynb).
В ноутбуке приведены код обучения, метрики, матрицы ошибок и
обоснование выбора модели. Для проверки без Telegram доступны
[демонстрационное аудио](demo/voice.ogg) и
[автоматическая расшифровка](demo/transcript.json).

Бот скачивает голосовое сообщение из Telegram и отправляет его
на HTTP-сервер. Сервер декодирует звук через FFmpeg, распознаёт русскую
речь моделью Vosk и передаёт расшифровку выбранному классификатору.
Бот показывает класс и текст распознавания.

### Запуск

Установите FFmpeg и добавьте его в `PATH`. Из корня репозитория
установите Python-зависимости в чистом виртуальном окружении.
Первый запуск сервера скачает небольшую русскую модель Vosk.

```text
python -m pip install -r requirements-final.txt
python -m uvicorn voice_server:app --app-dir src --host 127.0.0.1 --port 8000
```

Для теста без Telegram отправьте файл на сервер.

```text
curl -F audio=@demo/voice.ogg http://127.0.0.1:8000/classify
```

Во втором терминале задайте переменную окружения `TELEGRAM_BOT_TOKEN`
токеном из BotFather и запустите клиента. Если сервер работает по
другому адресу, задайте `CLASSIFIER_URL`.

```text
python -X utf8 src/telegram_bot.py
```

По умолчанию сервер загружает модель из `results/final`. Дополнительные
расшифровки для обучения лежат в `data/voice_augmentation.csv`.
Скрипт `src/augment_voice.py` создаёт их с помощью Windows SAPI
(голос Microsoft Irina Desktop), FFmpeg и Vosk. Для повторного
обучения в Colab используется сохранённый CSV, поэтому голосовой
движок Windows там не нужен.

## Структура проекта
data/
  generate_dataset.py генератор синтетического датасета
  dataset.csv            сырой датасет (сообщение, метка, флаги шума)
  dataset_clean.csv      датасет после предобработки (+ колонка clean_text)
  train.csv / val.csv / test.csv — разбиение 70/15/15
  
src/
  preprocessing.py      предобработка текста 
  split_data.py            разбиение на train/val/test 
  train_baseline.py   TF-IDF + логистическая регрессия 
  train_rnn_cnn_ensemble.pyансамбль RNN+CNN с весами по валидации 
  error_analysis.py       анализ ошибок классификации 

results/  метрики, графики, CSV с ошибками
