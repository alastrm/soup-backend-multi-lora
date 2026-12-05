# Журнал Этапа 1

## Опорный прогон Stage 2 на Kaggle 2xT4 (сообщён пользователем)

Полный `run_stand.sh`, чистая Kaggle 2xT4, около 19.5 GiB в /kaggle/working.
Geo mean ratio **1.3074**, tiebreak_fast_p95 **3.228**, cold readiness **246 с**.
API pass; Quality **186/186 pass**: steady -0.0004, burst +0.0010,
hetero -0.0029, tiny -0.0008. Canary pass; overflow_retries=0.

| Сценарий | Ratio | В SLA | Fast p95 / ожидание |
| --- | ---: | ---: | --- |
| steady | 1.320 | 40/40 | fast p95=5.67 |
| burst | 1.356 | 42/56 | batch max wait=485 с |
| hetero | 1.121 | 30/30 | fast p95=2.30 |
| tiny | 1.456 | 60/60 | fast p95=3.03 |

**Score=0 исключительно из-за заполнения диска при экспорте iso-Pb** примерно
197-го адаптера: `OSError: [Errno 28] No space left on device`.
Сервис дублировал safetensors и tar в /kaggle/working/solution/artifacts,
одновременно стенд сохранял скачанные адаптеры в своём stand-out.
Это опорная точка перед Этапом 3, не результат последующих изменений.

Дата: 2026-12-02. Рабочая система: Windows, Python 3.12; для выполненных ниже
численных проверок используется PyTorch 2.6.0+cpu. RTX 4060 Laptop 8 GB доступна,
но GPU-проверки и Kaggle 2×T4 в эти результаты не входят.

## 1. Контракт до интеграции обучения

Гипотеза: отдельная строгая валидация и явная упаковка tar обеспечивают контракт.
Метод: `python -m unittest solution.tests.test_contracts -v`.
Результат: 3/3 проверки прошли; `N=3, batch=2, epochs=2` даёт 4 шага;
tar содержит только 2 обычных файла в корне, даже при наличии README в папке.
Вывод: базовый контракт готов к подключению HTTP и обучения.

## 2. Loss и градиенты с ограниченными logits

Гипотеза: порционная проекция только shifted answer-позиций с переносом
градиента hidden states совпадает с полной проекцией и точным token mean.
Метод: маленькая Qwen3, 2 слоя, hidden=32, vocab=128, неравные ответы на 3 и
1 токен; сравнение полного padded batch и микробатчей по одному примеру.
LoRA B предварительно сделана ненулевой для проверки градиентов A и B.
Результат: loss=4.771751761; максимальная абсолютная разница градиента
`4.47e-08`; все вызовы selective head имеют размерность `[<=2, hidden]`.
Вывод: микробатчи взвешены по токенам, градиент совпадает в пределах fp32.

## 3. Прерывание, изоляция, экспорт и API

Гипотеза: отдельное состояние каждого адаптера позволяет менять активную
задачу между микробатчами без изменения результата.
Метод: приостановить target после первого микробатча, обучить соседний адаптер
с garbage-токенами, другим rank и всеми 7 target modules, затем возобновить
target и сравнить с новым обучением без соседа на той же резидентной базе.
Дополнительно проверить базовые веса, остаток эпохи, warmup, PEFT reload и API.
Результат: первые 9/9 тестов `python -m unittest discover -s solution/tests -v` прошли;
веса target совпали побитно; базовые веса совпали побитно; 4/4 шага;
экспорт загрузился через `PeftModel.from_pretrained` без преобразования.
Вывод: на CPU изоляция состояния и базовый контракт подтверждены. Это не
заменяет canary и garbage-neighbour из полного стенда.

Финальное расширение: пауза проверена также после появления fp32 AdamW-состояний
и на следующей эпохе. Добавлена проверка повторения частичного шага после
сокращения порции logits. Итог: **10/10 тестов**, все прошли за **0.715 с**
(время unittest без запуска Python и импорта библиотек).

## 4. Закрепление окружения

Гипотеза: точная фиксация dependency closure исключит несовместимые обновления.
Метод: установка Soup 0.78.0 и lock-файла, `pip check`, повторное разрешение
`pip install --dry-run -r solution/requirements.lock`.
Результат: `No broken requirements found`; повторное разрешение не предлагает
изменений. numpy=2.2.6 и networkx=3.4.2 выбраны с поддержкой Python 3.11.
Вывод: Windows CPU окружение согласовано; чистый Linux/Kaggle ещё не проверен.

## 5. Настоящая Qwen3-0.6B через HTTP

Гипотеза: тот же pipeline работает с настоящими весами и Windows spawn,
а готовность наступает после прогрева и удаления тестового адаптера.
Метод: `python -m solution.verify_live --device cpu`; по 3 примера, batch=2,
1 эпоха у двух новых задач с одинаковыми данными/seed. Вторая задача — fast.
После остановки сервера — загрузка скачанного адаптера через PEFT.
Результат: readiness **17.891 с** с готовым HF-кешем, обе задачи обучены и
скачаны за **23.860 с** от запуска; `done_steps=total_steps=2` у каждой;
**1 прерывание**, **2/2 done**, максимальная разница адаптеров **0.0**;
PEFT reload и конечные logits прошли. Отчёт: `quick/live-smoke.json`.
Вывод: полный HTTP pipeline на настоящей базе проверен на CPU. Это время
не включает первоначальную установку зависимостей и скачивание весов.

При первом запуске verify-скрипт обнаружил особенность HF Hub 1.33: локальный
`snapshot_download` без фильтра требует README/LICENSE, даже когда все веса
уже есть. В verify применён тот же фильтр файлов, что в bootstrap; сервер
успешно обучил обе задачи и до этого исправления. Файлы стенда не изменялись.

## Остаток после Этапа 1

- Пользовательский quick-стенд: API, доставка всех адаптеров, validation loss.
- Чистый Kaggle 2×T4: cold readiness <=300 секунд, fp16 stability, качество
  относительно настоящего reference, обе проверки изоляции, SLA и throughput.
- Порог ускорения 1.2 на этом этапе не заявляется; shared multi-LoRA отсутствует.

## Этап 2 — 6. Измерение узкого места

Гипотеза: маленький микробатч и checkpointing определяют большую часть задержки;
порционный head с `.item()` и scalar AdamW добавляют накладные расходы.
Метод: `python -m solution.tests.benchmark_ablation --device cuda:0`, одинаковые
первые 12 примеров полной st-00, одинаковые lr/seed/число optimizer steps.
Перед каждой серией прогрев; GPU synchronize только на границах замера.
Одна резидентная база, без повторного скачивания/загрузки между вариантами.

| Вариант | Время, с | Микробатчей |
| --- | ---: | ---: |
| Этап 1: budget=512, checkpointing, head=64 | 4.796 | 12 |
| budget=1024, без checkpointing, head=64 | 1.695 | 6 |
| То же, head=256 | 1.623 | 6 |
| Новый routing, длины, без chunk-sync, foreach AdamW | 1.147 | 5 |
| То же, fused AdamW | 1.078 | 5 |

Вывод: главный подтверждённый источник — micro=1 и повторный decoder forward
из-за checkpointing. Само укрупнение head даёт небольшой выигрыш; приписывать
ему всё ускорение нельзя. Fused быстрее foreach примерно на 6% в этом замере.
Сортировка выполняется только внутри исходного shuffled логического шага.
Файл с исходными числами: `benchmarks/stage2.json`.

## Этап 2 — 7. Общий проход и строгая изоляция

Гипотеза: отдельная строка attention и batched LoRA A/B с padding rank позволяют
использовать один decoder forward/backward без общей пользовательской градиентной
составляющей. Отсутствующие targets дают строго нулевой LoRA-вклад.
Метод: `python -m solution.tests.test_isolation_math --device cpu`, затем CUDA.
Четыре адаптера ranks 4/8/32/64, q,v / attention / all linear. Два мира, по 160
шагов: сосед с секретом против случайных токенов; ещё один сосед заменён мусором.
Все пользователи действительно присутствуют в каждом из 160 общих микробатчей.

Результат: оба теста pass. На CPU сдвиг target-градиента после мусора **0.0**,
максимальная разница с dense CE **8.94e-08**. На CUDA после мусора тоже **0.0**;
сравнение с dense при одинаковом loss scaling допускает fp16 GEMM roundoff,
максимальная абсолютная разница **0.000153**. В обоих мирах target validation
и target Canary-loss совпали: **delta=0.0**. Хозяин секрета улучшил свой loss
на **2.3732**, то есть положительный контроль >1 выполнен.

У маленького случайного frozen head ширины 32 достижимый диапазон logits
изначально ограничивал улучшение примерно 0.61 nat. В математической фикстуре
head масштабирован до заморозки, чтобы положительный контроль не был пустым.
К реальной Qwen и production это изменение не применяется.

Дополнительно: unit-тесты общего движка проверяют разные batch sizes и границы
шагов/эпох, сохранность замороженной базы, PEFT reload, приоритет fast, перенос
накопленных градиентов и повторение частичного шага после искусственного OOM.
Финальный `unittest discover`: **13/13 pass**, 1.226 с без импорта библиотек.
Отдельно `python -m solution.tests.test_offload_gpu`: после двух optimizer steps
и частично накопленного следующего шага параметры, градиенты и все fused AdamW
состояния перемещены CUDA -> CPU -> CUDA. Состояния и итоговый адаптер совпали
с непрерывавшимся обучением **побитно**.

## Этап 2 — 8. Настоящее качество и end-to-end скорость

Гипотеза: общий батч сохраняет качество исходного алгоритма, ускоряя резидентную
базу и обслуживание очереди. Метод: `python -m solution.tests.test_real_quality`.
До изменений запущен архив **stage1-checkpoint / 5cf6b4e**, затем новая версия.
В каждом запуске четыре задачи поданы одновременно; обучение всегда с нуля.
Сравниваются первые полные задачи каждого сценария, без отбора по итоговому loss.
Reference SHA256: `2950407beb5257864949feb8faea2fad1d83594c970d95ee91b1f9434b055466`.

Время ниже — завершение и скачивание адаптера **от начала общей отправки**,
включая очередь. Это не изолированное время каждой задачи и не T4 benchmark.

| Задача | Примеров | Этап 1, с | Этап 2, с | Этап 2 loss - ref_mean |
| --- | ---: | ---: | ---: | ---: |
| st-00 | 102 | 36.000 | 10.688 | -0.002186 |
| bu-00 | 219 | 112.110 | 27.875 | +0.000363 |
| he-00 | 160 | 159.297 | 38.907 | -0.005374 |
| ti-00 | 41 | 168.031 | 26.125 | -0.004458 |

Результат: **168.031 → 38.907 с, 4.3188x**, 522 обучающих примера.
`mean_delta=-0.00291385`, `max_delta=+0.00036260`, оба порога пройдены.
32 validation-примера на задачу, адаптеры загружены неизменёнными через PEFT
после остановки сервера. У каждой задачи проверено точное total_steps и участие
в общем батче: соответственно 11, 34, 52, 45 shared microbatches. Всего 57 общих
из 173 микробатчей, максимум 4 адаптера, **0 OOM, 0 overflow**.
Полезные токены 59409 / padded tokens 72140: заполнение **82.35%**.
Предыдущий независимый прогон новой версии: **39.234 с**, quality тоже pass.
Вывод: на этих четырёх полных задачах RTX 4060 выигрыш и сохранение качества
подтверждены. Это не доказательство полного score>=1.2 на всех сценариях 2xT4.

## Этап 2 — 9. Максимальная длина/rank и Linux

Гипотеза: admission по фактическому padded token count и аппаратному лимиту
избегает OOM при длинных примерах и r=64 без постоянного checkpointing.
Метод: `python -m solution.tests.test_memory_budget` на настоящей Qwen, четыре
адаптера all-linear r=64; примеры длины 512 и 1024; по одному полному шагу
из двух примеров. Результат: 4/4 done, 6 микробатчей, из них 2 общих;
peak allocated **6.3196 GiB**, reserved **6.7754 GiB**, 0 OOM/overflow.
Вывод: на доступной RTX 4060 8 GB худшая длина/rank укладывается в память.

Linux: отдельный requirements-linux.lock без colorama и Windows local tags;
Torch 2.6.0 и полный CUDA 12.4 closure закреплены отдельно. В WSL Ubuntu
проверен `bash -n solution/run.sh`; native Linux CPython 3.12.10 + uv 0.6.17
разрешили **73 pinned packages за 1.47 с** с готовыми wheels. Установка использует
`--prefer-binary --no-compile` и может повторно использовать matching Kaggle wheels.
Это проверка разрешения зависимостей, **не** замер скачивания/установки или
полной readiness на чистом Kaggle. Лимит 300 секунд там пока не измерен.

## Что ещё измерить на Kaggle

- Cold startup через `bash run.sh` на фактическом чистом образе 2xT4, включая сеть.
- Полный stand_drive + stand_quality + обе фазы stand_isolation, а не только 4 задачи.
- Итоговый geometric mean и fast p95; результаты RTX не подменяют эти измерения.

## Этап 3 — диск, экспорт и cold startup (2026-12-03)

Опорный реальный Kaggle-прогон зафиксирован в начале журнала: geo_mean=1.3074,
score=0 только из-за ENOSPC при iso-Pb. Остальные гейты прошли; cold=246 с.

Гипотеза диска: safetensors+tar в сервисе и повторная копия в стенде исчерпали
19.5 GiB. Исправление: render_snapshot не обращается к файловой системе;
готовый tar в одном экземпляре записывается в уникальную папку /tmp. При любой
ошибке диска используется RAM. Лимит RAM=min(8 GiB, 35% available при старте);
если оба хранилища заполнены — backpressure, без failed, с доступными прошлыми
адаптерами. Запись атомарная, частичные tmp удаляются в finally; root очищается
в lifespan finally. Даже SOUP_ARTIFACT_DIR внутри /kaggle/working перенаправляется.
Legacy serial worker тоже экспортирует через этот канал, без дисковых копий.
Итоговый unit suite: **23/23 pass**, включая дисковые faults, границы шагов,
приоритет GPU, legacy diskless export и запрет голодания длиновой корзины.

Метод: fault injection ENOSPC при 205 последовательных экспортах; ошибка на
rename после записи; отложенный ENOSPC при fsync; невозможность создать temp-каталог; исчерпание RAM-лимита;
повторный HTTP GET для RAM-адаптера и 404 без токена. Все проверки прошли.

Гипотеза fp16: сохранение половинной точности не меняет вычисления fp16-базы.
Метод: четыре сохранённых **полных** Stage2 fp32 адаптера преобразованы в fp16,
обе версии загружены неизменёнными через PEFT и оценены на тех же 32 val/задачу.
Максимальный абсолютный сдвиг loss **0.0**, требование <0.0005 выполнено.
all-linear r16 safetensors: **40,422,168 -> 20,236,864 байт**;
attention r4: **4,616,936 -> 2,323,064 байт**. Включён fp16 export по умолчанию.
Параметры, градиенты и моменты AdamW в обучении остаются fp32.

Гипотеза старта: прежний полный lock насильно менял Torch/CUDA и тяжёлые
неиспользуемые зависимости. Новая установка оставляет совместимые версии образа
(в том числе torch 2.7.1+cu126, проверено unit-тестом плана), устанавливает только
недостающие runtime wheels с фиксированными fallback-версиями, --no-cache-dir,
--no-deps. TRL, datasets, PyArrow, Pandas, bitsandbytes и CUDA wheels в обычный
план больше не входят. Soup[train] по-прежнему указан при установке, но сам
HTTP trainer пользуется только его data API. Выбранные версии логируются.
Все временные файлы/кэши находятся в /tmp; PYTHONDONTWRITEBYTECODE=1.
На подготовленном локальном окружении план пустой, проверка **0.032 с**.
Это **не** замер чистой Kaggle. Цель <150 с остаётся проверить в новом прогоне;
замена старого числа 246 с вымышленным прогнозом не производится.

## Этап 3 — batching, fast и локальные проверки

Убраны пустые F.pad и выделение нулевых A/B, когда все строки используют target;
rank padding вычисляется один раз на адаптер внутри графа, общий scaling слит
с финальным add. Ранги и target sets остаются независимыми, веса не кэшируются
между optimizer updates. Кандидаты допускаются на CPU, на GPU переносятся
только выбранные и недавно использованные адаптеры (hot-set), без постоянного
перекладывания на каждой длиновой корзине.

Для hetero выбирается лучший из доступных length anchors по заполнению budget;
ожидание неудобной корзины ограничено тремя квантами. Ранний вариант выбора
только по throughput мог бесконечно откладывать короткую корзину — найден
математическим тестом, исправлен aging и отдельным regression test.
T4 default budget **2048 -> 2560**, но длинные r>=32 строки ограничены 2048.
OOM снижает budget, row cap, hot-set и ceiling роста, чтобы не колебаться у
небезопасной границы. Checkpointing остаётся выключенным до реального OOM.

Для burst — пул до 8 кандидатов/GPU, SPT по оставшемуся token work, распределение
новых работ между GPU. Fast располагаются впереди batch и получают первую
долю бюджета (80% + неиспользованный остаток). Новая fast-задача выбирает меньший
fast-backlog, а не всегда GPU 0; текущий микробатч — единственная непрерываемая
единица. Unit-тест на двух фиктивных worker queues подтвердил dispatch fast на
освободившуюся GPU раньше дополнительной batch-работы.

`test_isolation_math` CPU и CUDA: pass, сдвиг градиента после мусора **0.0**,
validation delta **0.0**, Canary delta **0.0**, улучшение хозяина секрета
**2.37317**. Тест теперь намеренно формирует весь смешанный batch для сравнения
с dense CE, а эффективность упаковки проверяет отдельно.

`test_real_quality` на четырёх полных задачах с настоящим reference и **fp16
экспортом**: pass, **mean_delta=-0.00288974, max_delta=+0.00078955**.
72 shared из 186 микробатчей; 59409/68244 полезных/padded tokens (**87.05%**,
раньше 82.35%). Каждый адаптер участвовал в shared, 0 OOM/overflow.
Сервис сохранял **63,068,160 байт** tar вместо дублирующих fp32 каталогов и tar.
Полный локальный прогон занял 168.297 с; его нельзя напрямую сравнивать с
историческими 38.907 с при иных локальных условиях. В тесте устранён импорт
второго Torch-процесса во время обучения только ради проверки dtype: теперь
dtype проверяется по safetensors header без дополнительного расхода RAM.

Для скорости снят отдельный A/B в текущих условиях RTX 4060: Stage2 извлечён
из ZIP до изменений; по 12 одинаковых примеров каждой из четырёх задач:
**25.110 -> 15.234 с (1.6483x)**; fast st-00 **8.782 -> 7.906 с**.
Это timing-only опыт: quick-адаптеры не сравнимы с full-data ref loss, их
report.pass=False не является провалом full quality gate, пройденного отдельно.

`test_memory_budget`: 4/4 done при r=64, max_len=1024, allocated **6.31964 GiB**,
reserved **6.9375 GiB**, 0 OOM/overflow. `test_offload_gpu`: состояния fused
AdamW, накопленные градиенты и итоговый адаптер совпали побитно после CPU/GPU
переноса. Данные сохранены в benchmarks/stage3.json.

Новый Kaggle score, burst SLA, fast p95<2 и cold startup<150 пока **не измерены**.
Нужен повторный полный run_stand на чистой 2xT4; локальный A/B не подменяет его.

## Final audit, 2026-12-04/05 — local RTX 4060 Laptop, not Kaggle

Работа выполнена без доступа к Kaggle/GitHub и без отправки изменений. Исходный
Stage 3 ZIP сохранён в `quick/final-before/solution.zip`; его исходники использованы
для A/B. Изучены AGENTS, официальный brief, код стенда и предыдущие измерения.
Stage 2 на 2xT4 (geo_mean 1.3074, score=0 из-за ENOSPC iso-Pb) остаётся последним
полным Kaggle-результатом. Нового полного run_stand здесь не запускали.

### Correctness and resource fixes

- Устранено бесконечное ожидание ArtifactStore.put при заполненных disk+RAM:
  event loop продолжает обслуживать результаты. Сохраняется готовый tar, статус
  done и повторные скачивания. При полном исчерпании ресурсов останавливаются
  admission/dispatch, stats возвращает 503 с причиной; сохранение повторяется
  раз в секунду, после освобождения места работа автоматически возобновляется.
- RAM-first вместо конкуренции с копиями стенда за один filesystem. Soft limit
  min(8 GiB, 35% свободной RAM), физический reserve max(2 GiB, 15% total RAM),
  ограниченный emergency limit, lossless compression только под давлением,
  не более одной попытки compaction за put. Disk spill сохраняет 2 GiB free.
  `/tmp` не считается отдельным диском. Нет TTL и удаления после первого GET.
- Ограничены multiprocessing result queue и очередь FP32 CPU snapshots
  экспортирующего потока (0.5 GiB/worker плюс один квант). Snapshot/tar остаются
  вне working; стандартная сериализация не использует filesystem.
- Исправлена гонка GET при переносе emergency artifact в постоянное хранилище:
  HTTP берёт согласованный snapshot ссылки на bytes/key под scheduler.lock.
- Перенос параметра, градиента и AdamW moments теперь транзакционен на параметр;
  OOM не обнуляет старый градиент. Частично перенесённый адаптер имеет resident=None,
  поэтому следующая попытка обязательно завершает все перемещения.
- Стандартные FP32 AdamW states выделяются до forward кванта, завершающего
  первый logical step, чтобы исключить lazy allocation OOM посреди нескольких
  optimizer commits. На незаконченных первых шагах моменты пока не выделяются.
  Прототип с выделением states для всего hot-set поднял worst-case peak до
  7.22255 GiB; выбранное выделение только перед commit снизило его до 6.58076 GiB.
  Исторический Stage3 peak 6.31964 GiB был ниже, но не имел этой защиты commit.
- OOM recovery выходит из except до gc/empty_cache, освобождая traceback с
  активациями. Верхняя граница памяти проверяется и при возврате fast spare budget.
- Общий fast tokenizer защищён lock на весь Alpaca/chat/masking transaction:
  конкурентные запросы с разным max_len не меняют его truncation settings друг другу.
  Кодирование прогревается до readiness; admission повторно проверяет readiness.
- Уточнены минимально совместимые click/typer/typing-extensions/typing-inspection/rich.
  Проверка Linux runtime metadata показала, что прежние широкие диапазоны могли
  оставить click 8.1 или typing-extensions 4.14 при более новых Hub/Pydantic.
  Системный совместимый Torch сохраняется, все новые установки остаются pinned/no-cache.

Никакая конечная RAM+disk ёмкость не может гарантировать завершение неограниченного
потока адаптеров без освобождения места. При полном физическом истощении новые
вычисления явно приостанавливаются; уже готовые результаты не теряются. RAM-лимит
ArtifactStore не включает модель, optimizer states и ограниченные IPC/export buffers.

### Measurements and rejected changes

Локальные power/clock условия существенно изменились во время сессии (наблюдались
примерно 23 W/1875 MHz и 46 W/2625 MHz). Поэтому 172.562, 132.687 и финальные
38.610 секунд полных quality-прогонов **не** являются доказательством ускорения.
Одиночный HTTP quick до/после: 18.093 -> 19.656 с; это тоже не статистический A/B
и не quality gate: обучение только на 12 примерах не сравнимо с full-data ref.

Для сравнения ядер выполнены 12 чередующихся запусков archived/current engines,
по три повторения на каждую нагрузку/версию, одна загрузка настоящего Qwen,
одинаковые synthetic examples/seeds/steps, одинаковый token budget. Медианы:
uniform **2.10774 -> 2.08812 с**, heterogeneous **2.87885 -> 2.95489 с**.
Последний случай на 2.64% медленнее. Заметное ускорение относительно исходного
Stage 3 этим аудитом не подтверждено; выбранные изменения прежде всего устраняют
ошибки и неконтролируемое потребление ресурсов. Пакетирование/планирование и
hot-set сохранены, неподтверждённые архитектурные изменения не включены.

Одноквантовый torch.profiler показал 4257 aten::copy_, 2090 aten::_to_copy и
1566 aten::bmm вызовов: накладные расходы launch/cast/route существенны.
Полный instrumented workload оказался слишком тяжёлым по RAM и был остановлен;
профилирование ограничено одним квантом. Эти instrumented времена не используются
для сравнения throughput. Проверены альтернативы:

| # | Hypothesis | How it was tested | Result (number) | Conclusion |
|---|---|---|---|---|
| 1 | Disk-full must not stall the scheduler or discard completed adapters. | Inject ENOSPC at create/write/fsync/rename; exhaust both configured capacities; restore disk and issue concurrent GETs. | 205 retained exports; bounded timeout test <0.5 s; recovery and 24 concurrent GETs passed. | Accepted: memory-first retention, explicit capacity fault, automatic recovery. |
| 2 | A reserved physical-RAM margin and bounded export queues avoid unbounded buffering. | Capacity/fault unit tests and real-Qwen repeated-job export stress, forced disk-first ENOSPC. | 24/24 jobs; 24 injected disk errors; 72 identical repeated reads; 459,264,000 retained bytes; 0 disk files. | Accepted; finite-capacity limits remain explicit. |
| 3 | fp16 export preserves quality while reducing disk use. | Same four full fp32 adapters evaluated before/after fp16 conversion through unchanged PEFT. | Maximum absolute validation-loss shift 0.0; all-linear r16 40,422,168 -> 20,236,864 bytes. | Accepted; training weights/moments remain fp32. |
| 4 | Per-user grouped GEMMs reduce rank padding and duplicated weights. | Three alternating trials per variant on uniform and mixed-rank/target real-Qwen workloads. | Uniform median 8.325 -> 14.857 s; heterogeneous 10.890 -> 13.149 s; memory fell by 0.37/0.79 GiB. | Rejected: extra launches were slower; experimental implementation removed from service. |
| 5 | lm_head chunks of 512 improve throughput. | Three alternating 256/512 trials for each workload. | Uniform median 8.691 -> 8.933 s; heterogeneous 11.405 -> 11.233 s; peak +0.50/+0.31 GiB. | Rejected: inconsistent speed benefit and less VRAM headroom; retain 256. |
| 6 | One bulk host synchronization for norms/loss accelerates commits. | Three alternating sequential/bulk trials per workload. | Median reductions only 0.33% / 0.55%. | Rejected and reverted: no convincing wall-clock gain above noise. |
| 7 | Allocate standard AdamW states before a commit, but defer them during partial first steps. | Exact CPU AdamW comparison, lazy/eager CUDA comparison, injected migration OOM, r64/1024 stress. | Exact final-weight equality; peak 7.22255 -> 6.58076 GiB vs eager-all prototype; 0 OOM/overflow. | Accepted for commit safety with bounded additional memory. |
| 8 | Shared routing remains isolated with heterogeneous neighbors. | CPU/CUDA hard canary/garbage tests; extra CPU test with odd ranks 7/13/31/63, nonzero B and unequal scales. | Neighbor gradient/validation/canary deltas 0.0; owner canary improvement 2.37317 on CUDA; mixed/single gradients passed. | Accepted; independent routing, masks and step-token weighting retained. |
| 9 | Serialize mutable tokenizer settings without blocking GPU execution. | Sixteen concurrent HTTP submissions with encoding-overlap instrumentation. | Peak concurrent encoding transactions 1; 16 distinct accepted jobs. | Accepted: lock only CPU formatting, not training. |
| 10 | Retain compatible image dependencies instead of replacing Torch/CUDA. | Pinned-wheel Linux dependency metadata closure and synthetic Kaggle-version install plan. | Metadata tests passed; torch 2.7.1+cu126 retained; local dry run ~0.15 s. | Accepted; clean Kaggle startup time remains unmeasured. |

### Final gates

- **36 unit tests passed** (`quick/final-unit.log`); final sequential suite results
  in `quick/final-recheck/results.json`. Tests cover authentication/404/409, exact
  tar members, remainder steps, frozen base, weighted loss, CPU/GPU residency,
  ENOSPC, capacity exhaustion/recovery, concurrency and dependency compatibility.
- `test_isolation_math` CPU and CUDA passed: neighbor gradient delta=0.0,
  validation delta=0.0, canary leakage delta=0.0. CUDA owner improvement=2.37317.
- `test_offload_gpu` passed: injected partial migration OOM, accumulated gradients,
  FP32 fused AdamW moments and final adapters agree exactly with lazy-init reference.
- `test_memory_budget` passed: 4/4 r64 jobs, lengths up to 1024, peak allocated
  **6.58076 GiB**, reserved **7.46094 GiB**, 0 OOM/overflow.
- Real-Qwen export stress passed: 24 jobs, mixed ranks/targets, late fast arrivals,
  explicit CPU offloads; 24 ENOSPC injections, 72 reads; no adapter lost.
  Residual 17,039,360 GPU bytes were cuBLAS's global workspaces, not model leakage:
  engine/base weakrefs cleared; after clearing cuBLAS workspace, **0 GPU bytes**.
  The first version of this test incorrectly classified that cache as a leak;
  this failed test and corrected methodology are retained in the run logs.
- Four **full** real tasks (one per scenario), default **fp16** service export:
  **mean_delta=-0.00291643**, **max_delta=+0.00087415**, every adapter actually shared
  a forward/backward with another job; no OOM/overflow. Final makespan 38.610 s
  and cached Windows startup 16.375 s are local observations, not Kaggle estimates.
- Fresh fp32 full training also passed (mean=-0.00286880, max=+0.00078955);
  fp16 round-trip comparison of those exports passed with exactly zero loss shift.
- `bash -n solution/run.sh` passed using local Git Bash. Shell source has LF only.
  Clean Linux install, two actual T4s, final 186-adapter quality and full isolation
  harness, score/SLA and startup <300 s still require the user's Kaggle run.

Raw measurements are consolidated in `solution/benchmarks/final_audit.json` (not
included in delivery ZIP). No local result is substituted for a Kaggle score.
