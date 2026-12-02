# Этап 1

Сервис держит по одной замороженной копии `Qwen/Qwen3-0.6B` на каждом устройстве.
В каждый момент на GPU обучается один адаптер; shared multi-LoRA пока нет.
На CUDA база использует fp16, на CPU — fp32. LoRA, градиенты и состояния AdamW — fp32.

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

`run.sh` использует закреплённые зависимости из двух lock-файлов, устанавливает
`soup-cli[train]==0.78.0`, удаляет `torchao` и несовместимые необязательные
vision/audio-пакеты. Нужен Python 3.11–3.13. По умолчанию используются все видимые
GPU, при их отсутствии — CPU. Скрипт сохранён с LF, что закреплено `.gitattributes`.

| Переменная | Значение по умолчанию | Назначение |
| --- | --- | --- |
| `SOUP_DEVICES` | `auto` | `cpu`, `cuda:0` или `cuda:0,cuda:1` |
| `SOUP_MODEL_PATH` | нет | Готовая локальная папка модели, без скачивания |
| `SOUP_MODEL_REVISION` | `c1899de289a04d12100db370d81485cdf75e47ca` | Закреплённая ревизия Qwen |
| `SOUP_MICRO_TOKENS` | `2048`; Windows-скрипт: `512` | Верхняя граница `micro_batch_size * max_len` |
| `SOUP_HEAD_CHUNK` | `64` | Число позиций ответа в одном вызове `lm_head` |
| `SOUP_CPU_THREADS` | `4` | Число CPU-потоков каждого работника |
| `SOUP_CHECKPOINTING` | `1` | Нерекурсивный gradient checkpointing; `0` отключает |
| `SOUP_ARTIFACT_DIR` | `solution/artifacts` | Экспортированные адаптеры |
| `SOUP_SKIP_INSTALL` | `0` | `1` пропускает установку в уже подготовленном окружении |

Очередь общая, `fast` выбирается раньше `batch`. На границе микробатча batch-задача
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

В API `deadline` — Unix timestamp: 360 секунд для batch и минимальные 60 секунд
для fast. В запросе нет baseline-времени; стенд независимо применяет свой
`max(60, 3*T_reference)` при подсчёте SLA.

Проверка старта за 300 секунд на чистом Kaggle, настоящие quality/isolation
и производительность на 2×T4 остаются отдельными измерениями следующего прогона.
