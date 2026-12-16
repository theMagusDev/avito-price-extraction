# Stage 7 · Получение answer.csv

Импортируйте [07_submission.ipynb](../07_submission.ipynb) в приватный Kaggle Notebook. Выберите T4, включите Internet. Используется только CUDA 0. Не публикуйте данные, версии ноутбука, индивидуальные ответы и Output.

## Что загрузить

После обучения или при наличии готовых весов используйте один из двух вариантов упаковки из корня репозитория. Скрипт формирует ZIP кода и конфигураций без весов и CSV.

* **Исходные веса принятого решения.** `python -m src.submission_package` создаёт artifacts/kaggle_submission_code.zip с неизменёнными конфигурациями из configs/. Веса в Git не входят.
* **Собственное повторное обучение.** Скачайте полные каталоги из [03](kaggle_run.md), [04](kaggle_ner.md) и [05](kaggle_generative.md) и объедините под одним родителем, например `reproduction/artifacts/...`, по путям из последнего столбца таблицы ниже. Сохраняйте родительские config.json. Выполните `python -m src.submission_package --trained-root reproduction`. Новый artifacts/kaggle_submission_retrained.zip содержит приватную копию того же правила с контрольными суммами новых файлов. Проверяются тип запуска, окно и ревизии. Параметры голосования не подбираются. Старые predictions с новыми весами не смешивайте.

Загрузите выбранный ZIP в приватный Dataset с распаковкой. Не объединяйте его с набором кода обучения. Для запуска с нуля нужны ещё три приватных Input. Имена папок приведены как пример. При распаковке Kaggle может добавить уровень вложенности. В первой ячейке пути ENCODERS и QWEN повторяют вложенность успешного запуска. Проверьте их по фактическому дереву.

```text
/kaggle/input/
├── avito-submission-code/
│   ├── src/
│   ├── selected_config.json
│   ├── checkpoint_files.json
│   └── requirements-generative.txt
├── avito-test/
│   └── test.csv
├── avito-encoder-checkpoints/avito-encoder-checkpoints/
│   ├── vk-base-1024/best_checkpoint/
│   ├── mts-1024/best_checkpoint/
│   ├── vk-small-1024/best_checkpoint/
│   └── ner-1024/best_checkpoint/
└── avito-qwen-checkpoint/avito-qwen-checkpoint/
    ├── adapter/
    │   ├── adapter_config.json
    │   ├── adapter_model.safetensors
    │   └── README.md
    ├── config.json
    └── environment.json
```

В каждом best_checkpoint нужны оригинальные model.safetensors, config.json, tokenizer.json и tokenizer_config.json. Переносите файлы без пересохранения. Проверяются SHA-256 конфигураций и токенизаторов и CRC32 весов по упакованным конфигурациям. Дополнительные файлы токенизатора можно оставить. Каталоги 512, train.csv, val.csv, история обучения, thresholds.json и preflight.json для отправки не используются.

| Каталог Dataset | Архив исходного запуска (справочно) | Путь от родителя artifacts/ |
|---|---|---|
| vk-base-1024 | vk_base_results_1024.zip | artifacts/neural/vk-base-1024/best_checkpoint |
| mts-1024 | mts_triple_merge_results_1024.zip | artifacts/neural/mts-triple-merge-1024/best_checkpoint |
| vk-small-1024 | vk_small_results_1024.zip | artifacts/neural/vk-small-1024/best_checkpoint |
| ner-1024 | ner_results_1024.zip | artifacts/ner-1024/full/best_checkpoint |
| avito-qwen-checkpoint | generative_results.zip | из artifacts/generative/sft взять adapter/, config.json и environment.json |

## Запуск

1. Сверьте первую кодовую ячейку с Inputs. Оставьте `SPLIT = "test"`, `REUSE = {}`, `SNAPSHOT = None`. Если изменились пути, поправьте INPUT, CODE, SOURCE или CHECKPOINTS. Qwen/Qwen3-1.7B загружается с Hugging Face на ревизии `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. Для локальной копии задайте SNAPSHOT равным Path к полному снимку этой же ревизии с весами, токенизатором и шаблоном.
2. Запустите `MODE = "smoke"` через Save & Run All. Дождитесь пяти моделей и 48 проверенных строк в `artifacts/submission/smoke/smoke_answer.csv`. Изучите timings.csv, включая пик MiB и скорость. Smoke не создаёт файл для отправки.
3. Поставьте `MODE = "full"`, выполните новую версию Save & Run All с нуля. В начале pip устанавливает точные зависимости Stage 5 с ограничением на текущую сборку torch. Сохранены scikit-learn и его зависимость joblib, поскольку они импортируются общими модулями. CatBoost и графические пакеты не нужны. Ориентир — Python 3.13 и CUDA PyTorch 2.11.0+cu130. Реальные версии записываются в environment.json.
4. После успешной версии скачайте **/kaggle/working/answer.csv**. Должны быть 3 349 строк данных, заголовок chat_id,target_price и успешные проверки exact_roundtrip и ordered_unique_ids. В `artifacts/submission/full/` сохранены config.json, environment.json, timings.csv, validation_checks.json, manifest.json с SHA-256 и пять пар файлов `<model>_predictions.csv` и `<model>_predictions.json`. Сохраните их приватно. На Stepik отправляйте только answer.csv.

## Возобновление и CPU

Если вычисление прервалось, используйте доступные полностью записанные пары CSV и JSON из приватного Output. Подключите их как Input. В режиме full явно перечислите готовые модели в REUSE. Например,

```python
PRIOR = INPUT / "avito-predictions" / "artifacts/submission/full"
REUSE = {"vk_base_1024": PRIOR / "vk_base_1024_predictions.csv"}
```

Для `MODE = "assemble"` выберите CPU и задайте `REUSE = {m: PRIOR / f"{m}_predictions.csv" for m in CHECKPOINTS}`. Для сборки нужны только код, исходный CSV и все пять пар. При нескольких запусках укажите путь к каждой паре в её исходном Output. Повторно использованные файлы остаются в прежнем месте. Проверяются модель, параметры, хеши, число строк, точный порядок ID и согласованность предсказаний. Частичные файлы, перестановки и smoke отклоняются. При ошибке загрузки, OOM или неверных данных выполнение останавливается. Автоматического уменьшения батча нет.

Для независимой проверки укажите `SPLIT = "val"` и подключите val.csv в avito-private. Результат full или assemble сохраняется как validation_answer.csv в val_full или val_assemble. Эталон нужен только при вычислении метрики. Исторические CSV без JSON проверяет отдельный локальный тест `python -m pytest tests/test_submission.py -q -s` при наличии data/val.csv, пяти архивов и artifacts/final_ensemble с выбранной конфигурацией и val_predictions.csv.

## Основания выбора и проверки

[Stage 6C](final_ensemble.md) зафиксировал 1024q_zero по holdout OOF (0,893944), вложенная оценка процедуры 0,887044. При нулевом пороге берётся непустой best с margin ≥ 0, иначе NONE. Три QA и BIO NER используют окно 1024, max_span 10, SDPA, FP16 AMP и батчи 8/8/16/8 в порядке таблицы. Qwen использует обученный LoRA, NF4 double, FP16, SDPA, батч 8, greedy до 24 токенов без thinking, проверку формата и наличия фрагмента у покупателя. Все пять голосов равны. Три одинаковые строки, включая NONE, дают большинство, иначе решает VK Base. Например, замена «12,5к» на «12 500» теряет точное совпадение. На validation добавление Qwen к четырём энкодерам исправило 13 ответов и испортило 5.

Локальная CPU-сборка из пяти исходных CSV без target воспроизвела **3 621 из 3 621** ответов 1024q_zero и macro-F1 **0,8879876360150382**. В изолированном каталоге проверены импорты ZIP и ячейки assemble на validation с имитацией pip. На Transformers 5.20.2 проверены имена и формы тензоров энкодеров на meta, токенизаторы и хеш шаблона Qwen. Финальный full на Kaggle T4 прошёл проверку 3 349 строк, порядка уникальных ID и повторного чтения CSV. Проход Qwen занял 777,6 с. В исходном образе pip сообщил о конфликтах неиспользуемых пакетов datasets, litellm и gradio. Версии рабочего стека видны в ноутбуке. Повторное обучение на GPU может изменить веса, ответы и итоговую метрику.
