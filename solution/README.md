# Stage 3: shared Multi-LoRA with native CUDA routing

Официальный прогон пользователя на Kaggle 2×T4: score **1.8763**, SLA **186/186**,
API/quality/isolation **PASS**, cold startup **69 s**, mean fast p95 **1.477**.
Пользователь подтвердил стандартный token budget **2560**. Неизменная копия
отправленного архива — `solution-stable-1.8763.zip`, локальный tag — `passed-1.8763`.
Предыдущая точка отката: score 1.7018, `solution-stable-1.7018.zip`, `passed-1.7018`.
Методика, сравнение, ограничения и английская hypothesis table — в `EXPERIMENTS.md`.

Полный финальный набор локальных проверок (при свободном порте 8000):

```powershell
.\.venv\Scripts\python.exe -B -m solution.tests.regression_competitive
```

Скрипт сам запускает/останавливает сервис, проверяет настоящие `harness/reference.json`
fixtures и пишет логи в `quick/competitive-regression/`. Тесты остаются в репозитории и не
входят в архив сервиса.

## Чистый архив для Kaggle

Из корня репозитория: `python -B pack_solution.py --output solution-optimized.zip`.
Скрипт собирает архив с папкой `solution/` по явному списку из 22 файлов: код сервиса, run.sh, оба
Linux lock-файла и документация. Тесты, benchmarks, Windows-инструменты, веса,
адаптеры и кэши в архив не входят. Перед упаковкой проверяются LF у shell-скриптов,
наличие локальных Python-зависимостей и целостность ZIP.

## Compute backend and T4 compatibility

Обычный `bash run.sh` выбирает проверенный `native` backend без дополнительных
переменных. Ошибка NVRTC останавливает startup вместо незаметного fallback.
Явные `SOUP_COMPUTE_BACKEND=auto`, `flat` и `stable` оставлены для диагностики.
Вычислительные Python-модули и lock-файлы сохранены из `312ed9e` без изменений.
Выбор backend виден в `/v1/stats`.
Код NVRTC компилируется в PTX `compute_75` до readiness; nvcc, Triton и сетевые
загрузки компилятора не нужны. GEMM выполняет cuBLAS через PyTorch.

Один FP32 буфер на пользователя содержит LoRA и имеет отдельные FP32 AdamW moments.
Native forward/backward устраняет autograd-графы stack/pad/cast; CUDA reduction
пишет только в градиент владельца строки без atomics. Frozen RMSNorm объединён
в CUDA kernels с FP32 статистикой и FP16 границами округления. На Turing явное
повторение KV-heads делает memory-efficient SDPA доступным без FlashAttention;
attention masks и position IDs остаются стандартными Qwen. У коротких batched
строк правый padding округляется до 8, при выборе учитывается именно этот размер.

`SOUP_FUSED_NORM=0`, `SOUP_TURING_SDPA=0` и `SOUP_ZERO_B_FASTPATH=0`
отключают отдельные измеренные оптимизации. Выбор строк и GPU scheduling оставлены
проверенными: более плотное заполнение одного адаптера проиграло на реальных данных
и удалено из сервиса. Token budgets также сохранены:
2560 на T4, 1024 на локальной 8 GiB GPU, safety cap 2048 для длинных r64 строк.

Запуск официального стенда после распаковки в `/kaggle/working`:

```bash
bash harness/run_stand.sh /kaggle/working/solution /kaggle/working/stand-out
```

Стенд сам вызывает `solution/run.sh`; отдельный сервер параллельно запускать не надо.

`.gitignore` исключает runtime-файлы из Git, но не удаляет их с диска.
Production хранит готовые tar преимущественно в RAM; дисковый spill идёт в уникальную
временную папку вне исходников, удаляемую при остановке. Сериализация safetensors идёт в RAM.
Путь внутри `/kaggle/working` автоматически перенаправляется в `/tmp`.

Сервис держит по одной замороженной копии `Qwen/Qwen3-0.6B` на каждом устройстве.
Планировщик рассматривает до восьми адаптеров на GPU; в проход входят только
выбранные по длине и токен-бюджету строки.
Для каждой строки LoRA использует только свои A/B; разные ranks 4..64 и target
sets допускаются в одном батче. Внимание независимо для каждой строки.
На CUDA база использует fp16, на CPU — fp32. LoRA, градиенты и состояния AdamW — fp32.
Только **экспорт** по умолчанию fp16: на четырёх реальных адаптерах изменение
validation loss после round-trip составило 0.0 (<0.0005). Для диагностики
можно выбрать `SOUP_EXPORT_DTYPE=fp32`.

## Экспорт при заполненном диске

Готовый адаптер сначала сериализуется и сохраняется в RAM, без дублирующей папки
safetensors. Основной RAM-лимит — меньшее из 8 GiB и 35% доступной памяти при старте.
После него допускается дисковый spill с резервом 2 GiB для других писателей;
`/tmp` и `/kaggle/working` могут находиться на одном filesystem. ENOSPC на записи,
fsync, rename и создании каталога обрабатывается одинаково. Под давлением памяти
применяется lossless compression; дополнительный аварийный RAM-лимит ограничен
долей общей/свободной памяти. Перед RAM-выделением сохраняется физический резерв
max(2 GiB, 15% RAM). Очереди snapshot и межпроцессных результатов ограничены.

Полное исчерпание обеих ёмкостей не блокирует event loop навсегда: готовый tar
сохраняется у задачи, её статус остаётся done и GET продолжает работать. Новые
вычисления/запросы приостанавливаются, stats возвращает 503 с явной причиной.
Раз в секунду проверяется возможность сохранения; после освобождения места
работа возобновляется. Без освобождения физической памяти/диска гарантировать
завершение неограниченного числа новых адаптеров невозможно. Готовые адаптеры
никогда не удаляются по TTL или после первого скачивания.

Четыре маршрута доступны на `http://127.0.0.1:8000`. До завершения скачивания,
загрузки **всех** моделей и прогрева forward/backward/AdamW сервер не завершает startup.
`/v1/stats` впервые возвращает 200 только после прогрева. После скачивания HF
переключается в offline в сервере и дочерних процессах; все последующие загрузки
используют локальные пути и `local_files_only=True`. Код сервиса не читает стенд.

## PowerShell: установка и сервер

Нужен Python 3.12, доступный через `py -3.12`. Команды из корня проекта:

```powershell
Set-Location C:\AGp\soup-backend-multi-lora
Set-ExecutionPolicy -Scope Process Bypass
.\solution\setup_windows.ps1 -Device cuda
.\solution\run_windows.ps1 -Device cuda
```

Для CPU замените `cuda` на `cpu` **в обеих** командах. Установщик выбирает
официальный PyTorch 2.6.0 CUDA 12.4 либо CPU. Окружение `.venv` общее для
сервиса и стенда. Активация venv не требуется; ниже используется полный путь
к его Python. Скрипт запуска занимает терминал; для стенда откройте второй.

Если это прежнее окно PowerShell после Этапа 1, сбросьте старые настройки перед
запуском: `Remove-Item Env:SOUP_MICRO_TOKENS, Env:SOUP_HEAD_CHUNK, Env:SOUP_CHECKPOINTING -ErrorAction SilentlyContinue`.

## Жёсткая проверка изоляции

При остановленном сервере:

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe -m solution.tests.test_isolation_math --device cpu
.\.venv\Scripts\python.exe -m solution.tests.test_isolation_math --device cuda:0
```

Тест использует маленькую замороженную Qwen3 с тремя соседями и ranks 4/8/32/64.
Он сравнивает градиенты с dense CE, заменяет соседей мусором и обучает два мира
160 шагов. Проверяется сдвиг validation loss и Canary-loss <0.01. Положительный
контроль требует, чтобы хозяин секрета улучшил loss >1. У игрушечной случайной
модели head масштабирован до заморозки, чтобы это улучшение было достижимо.
Веса настоящей Qwen в production не меняются. CPU проверяет алгебру в fp32;
GPU допускает обычную погрешность разных fp16 GEMM только при сравнении с dense.

## Реальное качество и скорость

```powershell
.\.venv\Scripts\python.exe -m solution.tests.test_real_quality --device cuda:0 --out quick/stage2-real
.\.venv\Scripts\python.exe -m solution.tests.benchmark_ablation --device cuda:0
.\.venv\Scripts\python.exe -m solution.tests.test_memory_budget
.\.venv\Scripts\python.exe -m solution.tests.test_real_quality --device cuda:0 --check-export-only quick/stage2-real-final/adapters --out quick/stage3-precision
```

Первый тест сам запускает/останавливает сервис и оценивает неизменённые PEFT
адаптеры после освобождения GPU. Берутся **полные**, не quick-задачи st-00,
bu-00, he-00, ti-00 из сценариев `harness/reference.json`, восстановленные Soup
с его seed и Dolly. У каждой задачи проверяется участие в общем батче, точное
число шагов, mean_delta<=0.01 и max_delta<=0.10. Сервер не читает стенд;
импорт harness есть только в отдельном тесте. Результат — `report.json`.

Повторение контрольного Этапа 1 из сохранённого тега:

```powershell
New-Item -ItemType Directory -Force quick/stage1 | Out-Null
git archive --format=tar --output=quick/stage1.tar stage1-checkpoint
tar -xf quick/stage1.tar -C quick/stage1
.\.venv\Scripts\python.exe -m solution.tests.test_real_quality --device cuda:0 --source-root quick/stage1 --baseline --out quick/stage1-real
```

Измерено на RTX 4060 Laptop 8 GB: четыре полные задачи **168.031 → 38.907 с**,
ускорение **4.32x**, mean_delta=-0.002914, max_delta=+0.000363. Было 57 общих
микробатчей, максимум 4 пользователя, 0 OOM/overflow. На stress с r=64 и
длиной до 1024 пик allocated=6.32 GiB. Полные числа и условия —
в `EXPERIMENTS.md` и `benchmarks/stage2.json`.

## PowerShell: быстрый стенд

Во втором окне дождитесь готовности и выполните:

```powershell
Set-Location C:\AGp\soup-backend-multi-lora
$env:PYTHONUTF8 = '1'
New-Item -ItemType Directory -Force quick | Out-Null
Invoke-RestMethod http://127.0.0.1:8000/v1/stats
.\.venv\Scripts\python.exe harness/fake_ref.py Qwen/Qwen3-0.6B quick/ref-quick.json
.\.venv\Scripts\python.exe harness/stand_drive.py --reference quick/ref-quick.json --out quick/drive --quick
```

**После завершения drive остановите сервер через Ctrl+C в первом окне.**
Проверка качества сама загружает базу и должна получить свободную GPU/RAM:

```powershell
.\.venv\Scripts\python.exe harness/stand_quality.py --drive quick/drive --reference quick/ref-quick.json --quick
Get-Content quick/drive/drive.json
Get-Content quick/drive/quality.json
```

`fake_ref.py` задаёт условные 4 секунды и loss=99. Такой прогон проверяет API,
обучение, выдачу и загрузку адаптеров, вычисление validation loss. Он **не**
подтверждает SLA, порог ускорения 1.2 или качество относительно настоящего baseline.
На CPU некоторые сценарии могут превысить заданные самим стендом таймауты.
Стенд скачивает Dolly и дополнительные файлы HF отдельно от сервиса.

## Проверки реализации

Без скачивания модели, на маленькой Qwen3 со случайными весами:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s solution/tests -v
```

Проверяются HTTP-коды и токены, новые серверные ID при повторном клиентском ID,
состав tar, остатки эпох, совпадение loss/градиентов с полным CE, неизменность базы,
прерывание между микробатчами, независимая инициализация и загрузка через PEFT.

Дополнительный smoke на настоящей модели сам запускает и останавливает сервер,
обучает две новые задачи с одинаковыми данными/seed и проверяет экспорт через PEFT:

```powershell
.\.venv\Scripts\python.exe -m solution.verify_live --device cpu
# либо --device cuda:0; порт 8000 должен быть свободен
```

## Kaggle / Linux

Скопируйте всю папку `solution` в `/kaggle/working/solution`, затем:

```bash
cd /kaggle/working/solution
bash run.sh
```

`run.sh` вызывает `install_runtime.py`: сохраняет совместимый Torch >=2.6,<3
вместе с CUDA-стеком образа и совместимые runtime-пакеты. Только отсутствующие
или несовместимые зависимости устанавливаются с пинами и `--no-cache-dir`.
`soup-cli[train]==0.78.0` ставится с `--no-deps`: сервис использует его форматирование,
а собственный trainer не требует загрузки TRL/datasets/PyArrow/bitsandbytes.
Один минимальный manifest — `requirements-linux.lock`; `requirements-cuda.lock`
сохранён для воспроизводимости старого окружения. Windows использует прежний
`requirements.lock`. Нужен Python 3.11–3.13.

Удаляются torchao и необязательные vision/audio wheels. Все кэши HF, Xet,
Torch, Triton, Inductor, CUDA и временные файлы направлены в `/tmp`; bytecode
в исходниках не создаётся. Выбор пакетов и длительность dependency phase пишутся
в `/tmp/soup-startup.json`; полный старт виден как `startup_seconds` в stats.
Обязательный cold startup <300 секунд требует повторного замера на Kaggle;
старый подтверждённый результат — 246 секунд. Новый score и p95 пока не измерены.

| Переменная | Значение по умолчанию | Назначение |
| --- | --- | --- |
| `SOUP_DEVICES` | `auto` | `cpu`, `cuda:0` или `cuda:0,cuda:1` |
| `SOUP_MODEL_PATH` | нет | Готовая локальная папка модели, без скачивания |
| `SOUP_MODEL_REVISION` | `c1899de289a04d12100db370d81485cdf75e47ca` | Закреплённая ревизия Qwen |
| `SOUP_MICRO_TOKENS` | `2560` на >=12 GiB; `1024` на меньшей GPU; `256` CPU | Лимит padded tokens; для длинных r>=32 строк дополнительно <=2048 |
| `SOUP_HEAD_CHUNK` | `256` | Число позиций ответа в одном вызове `lm_head` |
| `SOUP_CPU_THREADS` | `4` | Число CPU-потоков каждого работника |
| `SOUP_CHECKPOINTING` | `0` | Нерекурсивный checkpointing: включается явно или автоматически после OOM |
| `SOUP_ENGINE` | `shared` | `serial` сохраняет старый движок для диагностики |
| `SOUP_ARTIFACT_DIR` | системная temp-папка (`/tmp` в run.sh) | Родитель уникального хранилища готовых tar |
| `SOUP_ARTIFACT_RAM_GIB` | `8`, дополнительно <=35% свободной RAM при старте | Основное RAM-хранилище |
| `SOUP_ARTIFACT_STORAGE` | `memory` | `disk` — диагностический disk-first режим |
| `SOUP_DISK_RESERVE_GIB` | `2` | Свободное место, сохраняемое при disk spill |
| `SOUP_EXPORT_QUEUE_GIB` | `0.5` | Лимит ожидающих CPU snapshots на worker; возможен один дополнительный квант |
| `SOUP_EXPORT_DTYPE` | `fp16` | Только формат сохранения LoRA: fp16/fp32 |
| `SOUP_CANDIDATE_JOBS` | `8` | Максимум кандидатов на GPU, холодные адаптеры на CPU |
| `SOUP_SKIP_INSTALL` | `0` | `1` пропускает установку в уже подготовленном окружении |

Очередь общая, `fast` выбирается раньше `batch`, получает до 80% бюджета до
заполнения соседями, а свободный остаток тоже возвращается fast. Новый fast
направляется на GPU с меньшим fast-backlog. Среди batch рассматриваются короткие
оставшиеся работы и несколько длиновых корзин; ожидание корзины ограничено
тремя квантами. Недавние адаптеры остаются в ограниченном GPU hot-set вместо
переноса CPU/GPU после каждого выбора другой длины.
Близкие длины выбираются из текущего логического шага каждого адаптера; между
шагами примеры не переносятся. Порог учитывает B*max(actual_length), а не сумму
длин. На границе микробатча batch-задача
может быть приостановлена: LoRA, накопленные градиенты и AdamW-состояния уходят
в CPU RAM. Задача остаётся привязана к своей GPU. Законченные адаптеры удаляются
из модели, база остаётся в памяти. Ошибка fp16 overflow повторяет тот же шаг
с меньшим масштабом; OOM во время forward/backward уменьшает микробатч/порцию
logits и повторяет шаг.

Порядок примеров — `torch.randperm` с seed `train.seed + epoch`; число шагов —
`ceil(N/batch_size)*epochs`. Форматирование и labels вызываются напрямую из Soup.
Сумма CE делится на число всех shifted assistant-токенов логического шага.
Порции logits немедленно проходят backward через замороженный head; затем
накопленный градиент один раз проходит через декодер. AdamW использует
`betas=(0.9,0.999), eps=1e-8, weight_decay=0.01`, постоянный lr и clipping=1.0.
На CUDA используется fused AdamW, на CPU — foreach. FP16 loss scale свой у
каждого адаптера; overflow повторяет весь логический шаг, без пропуска updates.
Loss остаётся на GPU до конца шага. CPU snapshot копируется после обучения,
а safetensors и готовый tar создаются отдельным потоком. `done` публикуется
только после окончания экспорта; HTTP отдаёт готовый tar из RAM или файла.

В API `deadline` — Unix timestamp: 360 секунд для batch и минимальные 60 секунд
для fast. В запросе нет baseline-времени; стенд независимо применяет свой
`max(60, 3*T_reference)` при подсчёте SLA.

Отправленная оптимизированная сборка прошла полный официальный стенд на 2×T4
с score 1.8763 и startup 69 s. Проверка 3840 токенов дала score 1.8677 и fast
p95 1.609, поэтому финальный бюджет — 2560. В финальной сдаче вычислительные
Python-модули и lock-файлы сохранены из 312ed9e; в launcher закреплён native.
Английский writeup и Notebook находятся в корне репозитория и submission/.
