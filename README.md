# Avito DS Bootcamp · извлечение цены покупателя

Начните с [финального ноутбука экспорта](cp/avito_qwen_export_agreement_a100.ipynb).

Из диалога нужно извлечь дословный фрагмент с максимальной ценой, которую покупатель предложил, назвал своим бюджетом или явно согласился заплатить. Когда подходящей суммы нет, ответ `NONE`.

## Как устроено решение

1. Правила извлекают денежные фрагменты из реплик покупателя. Варианты дополняются `NONE`.
2. Qwen3.5-9B оценивает варианты по логитам букв. Усредняем вероятности трёх LoRA-адаптеров, обученных с сидами 42, 123 и 3407.
3. Когда голоса адаптеров и ансамбля расходятся, исходная instruct-модель Qwen3.5-9B без LoRA проверяет варианты в прямом и обратном порядке. В **Verifier Agreement Only** принимаем замену только при совпадении двух выборов. Если выборы расходятся или полный диалог не помещается в лимит проверяющего, сохраняем ответ ансамбля. Порог вероятности в финальном экспорте равен `0.0`.

### Результаты

| Измерение | Macro-F1 |
| --- | ---: |
| Val · опорная Qwen3.5 + LoRA | 0.91322 |
| Val · средний ансамбль | 0.91552 |
| Val · Verifier Agreement Only | **0.91920** |
| Stepik · Verifier Agreement Only | **0.91964** |

Val воспроизведён из сохранённых логитов. Балл Stepik записан в первом разделе исходного `avito_qwen_extended_verify_a100.ipynb`. Bootstrap-интервал разницы с ансамблем включает ноль. Сохранённый CSV экспортирован вручную после статистической проверки.

Более свежий `answer_category_aware.csv` получен ноутбуком `avito_qwen_category_aware_a100.ipynb`. Для него сохранена ретроспективная val-оценка 0.92226 в `submission_category_report.json`. Подтверждённой оценки Stepik для этого CSV в материалах прогона нет.

Точные метрики, происхождение результата и SHA‑256 сабмита сохранены в [results/metrics.json](results/metrics.json). Параметры опорной модели, ансамбля и проверяющего собраны в [results/config.json](results/config.json).

## Окружение

Рабочее ядро Jupyter на Linux использовало Python 3.12.3, PyTorch 2.15.0 со сборкой CUDA 13.2 и интерпретатор `/mnt/disk/students/prismarinephantom404/.venvs/student/bin/python`. В [requirements.txt](requirements.txt) зафиксированы версии из этого ядра. На новом сервере используйте Python 3.12 и совместимую CUDA-сборку PyTorch, затем установите зависимости через `python -m pip install -r requirements.txt`. Запускайте ноутбуки из корня проекта или из `cp/`, каждый в свежем ядре.

Экспорт читает Hugging Face в офлайн-режиме. Кэш рабочего ядра и снапшот модели:

```bash
export HF_HUB_CACHE=/mnt/disk/students/prismarinephantom404/.cache/huggingface/hub
# Qwen/Qwen3.5-9B
# $HF_HUB_CACHE/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
```

На другом сервере перенесите в свой `HF_HUB_CACHE` каталог `models--Qwen--Qwen3.5-9B` целиком, сохранив `blobs/`, `snapshots/`, `refs/` и символические ссылки. Ноутбуки разрешают имя модели через `refs/main`. Для этого прогона там записан указанный SHA снапшота. Для инференса без готовых логитов ноутбуки ожидают BF16 и 55 ГиБ свободной памяти на CUDA-карте. При готовых кэшах финальный экспорт отрабатывает без GPU.

## Данные и артефакты

Источник на сервере — `/mnt/disk/prismarinephantom404/recsys-transfer/cp`. Имена в таблице указаны относительно корня репозитория.

| Назначение | Путь |
| --- | --- |
| Данные задания | `cp/train.csv`, `cp/val.csv`, `cp/test.csv` |
| Вариант чтения ZIP | `cp/<имя архива задания>.zip`, укажите имя в `DATA_ZIP` |
| Опорный прогон | `cp/avito_price_runs/full_20261211T181815Z/` с `run.json`, `adapter/` и прежним `answer.csv` для сверки |
| Multi-seed | `cp/avito_price_runs/multiseed_overnight_7421769ffaa9/` с `config.json`, `seed_123_adapter/`, `seed_3407_adapter/`, `anchor_val.npz`, `seed_123_val.npz`, `seed_3407_val.npz` и `anchor_test.npz` |
| Кэш проверяющего и test-логитов | `cp/avito_price_runs/verify_4984659c3df7/` с `verifier_val.json`, `verifier_test.json`, `seed_123_test.npz` и `seed_3407_test.npz` |
| Финальная выгрузка | `cp/avito_price_runs/verify_4984659c3df7/answer_verifier_agreement.csv` и `submission_agreement_report.json` рядом |

В каждой папке адаптера сохранены `adapter_config.json` и `adapter_model.safetensors`. У двух новых адаптеров есть `complete.json`, который связывает обучение с конфигом и данными. Для повторного использования кэшей сохраняйте набор файлов, размеры и времена изменения с наносекундами у файлов опорного адаптера. Multi-seed включает эти поля и хеши таблиц train, val и test в подпись прогона.

### Повторить экспорт из сохранённых кэшей

На сервере с доступом к данным подготовьте пути из корня копии репозитория. Ссылки на опорный и Multi-seed прогоны сохраняют их метаданные. Кэш проверяющего копируется в отдельную папку, куда ноутбук запишет новый CSV.

```bash
src=/mnt/disk/prismarinephantom404/recsys-transfer/cp
runs=cp/avito_price_runs
verify=verify_4984659c3df7

for split in train val test; do
  ln -s "$src/$split.csv" "cp/$split.csv"
done
mkdir -p "$runs/$verify"
for run in full_20261211T181815Z multiseed_overnight_7421769ffaa9; do
  ln -s "$src/avito_price_runs/$run" "$runs/$run"
done
for artifact in verifier_val.json verifier_test.json seed_123_test.npz seed_3407_test.npz; do
  cp -a "$src/avito_price_runs/$verify/$artifact" "$runs/$verify/$artifact"
done
```

Откройте `cp/avito_qwen_export_agreement_a100.ipynb` в рабочем ядре и выполните ячейки сверху вниз. Ноутбук сверяет точные val-метрики, порядок и уникальность `chat_id` и проверяет, что каждый ответ либо `NONE`, либо дословный фрагмент покупателя. При наличии опорного `answer.csv` он также сверяет опорный прогноз. Проверочный запуск экспортировал 3 349 строк с SHA‑256 `9c766d8e6e7b33ec3c4b27a7c765d428496a5deaccb19b723a472dbf86125852`. Отправка на Stepik выполняется вручную.

### Получить артефакты заново

1. [qwen_a100(1).ipynb](cp/qwen_a100%281%29.ipynb) · задайте `MODE = "full"` и `MAKE_SUBMISSION = True`. Получите опорный адаптер, параметры `run.json` и исходный `answer.csv` в новой папке `full_<UTC timestamp>`.
2. [avito_qwen_multiseed_a100.ipynb](cp/avito_qwen_multiseed_a100.ipynb) · задайте `MODE = "overnight"` и `ANCHOR_RUN` равным имени опорной папки. Прогон проверит опорные метрики и CSV, обучит отсутствующие адаптеры с сидами 123 и 3407 и запишет три val-кэша в `multiseed_overnight_<подпись>`. Для этого шага используйте записываемую папку прогона.
3. [avito_qwen_selective_verify_a100.ipynb](cp/avito_qwen_selective_verify_a100.ipynb) · укажите тот же `ANCHOR_RUN`. Ноутбук создаёт `verify_<подпись>/verifier_val.json` на случаях разногласия. Его статистический гейт управляет автоматическим экспортом кандидата.
4. [avito_qwen_export_agreement_a100.ipynb](cp/avito_qwen_export_agreement_a100.ipynb) · укажите тот же `ANCHOR_RUN`. Он читает три val-кэша и кэш проверяющего, догружает недостающие test-логиты и заполняет `verifier_test.json`. Исторические проверки val и опорного прогноза должны пройти до получения исходного сабмита.

Новое обучение создаёт новую подпись прогона. Для побайтового воспроизведения исторического сабмита используйте сохранённые артефакты. Сборка этого репозитория использовала только проверочный экспорт из кэшей.
