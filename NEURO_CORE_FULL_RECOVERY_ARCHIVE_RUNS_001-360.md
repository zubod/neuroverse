## Section 337 — 2026-12-25: matched Stage C predictor comparison completed

### 1. Matched evaluation design

- Added `experiments/embodied-agent/v3_stage_c_comparison.py` and `test_v3_stage_c_comparison.py`.
- Compared three predictors on the same six evaluation scenarios (known H1/H2, shifted H3/H4, and two moderate held-out variants), three seeds per scenario, Gaussian measurement noise std 0.005, and a maximum budget of three interactions per trial (18 trials per method).
- `prior_only`: zero-mean prediction with fixed prior uncertainty 0.15 and no online updates.
- `bayesian_h1_h2`: Stage B Bayesian baseline restricted to H1/H2; predictive intervals use the candidate-mixture variance plus declared measurement-noise variance.
- `online_transition`: Stage C empirical transition model trained on H1/H2 using the same training noise configuration as the Stage C evaluation harness.
- All methods use the same fixed legal interaction sequence. Each method may stop after its own novelty decision; actual interaction count and energy cost are reported so early stopping is visible rather than hidden.
- Prediction error and interval coverage are pooled over individual predictions, not averaged equally by trial. The report also includes mean 95% interval width, novelty recall, false-positive rate, novelty decision accuracy, safe early stopping, affordance accuracy where implemented, interaction count and energy cost. Reports omit hidden simulator parameters.

### 2. Verified results

- Embodied Agent Run #589 (ID 51784276227), head commit `7330100e4fcc18b05d1900f63d688456cc8d2d74efba6ecb504c41bb7c61b482`, SUCCESS. 124 unit tests passed; Python compile checks, serverless self-repair write guard and Gymnasium checker passed.
- Pooled mean absolute prediction error: online transition 0.08234; Bayesian H1/H2 0.08341; prior-only 0.10658. The online model's numerical-error advantage over the Bayesian baseline is small (about 0.00107 absolute) and is not yet a statistically established generalization advantage.
- 95% prediction-interval coverage: online 0.857 (36/42 predictions), Bayesian 0.750, prior-only 1.000. Mean 95% interval widths were respectively 0.4607, 0.2256 and 0.5880. The online model improves coverage over the Bayesian baseline but uses wider intervals; the prior-only model's full coverage comes with the widest prior interval and no useful novelty recall.
- Novelty recall: online 1.0; Bayesian 1.0; prior-only 0.0. False-positive rate on known plus moderate held-out cases: online 0.0; Bayesian 0.5; prior-only 0.0. Bayesian false positives came from classifying moderate held-out changes as out-of-set novelty; the prior-only baseline avoids false positives by failing to detect the strong shifts.
- Novelty decision accuracy: online 1.0; Bayesian 0.667; prior-only 0.667. Safe early-stop rate on strong novel trials: online 1.0; Bayesian 1.0; prior-only 0.0. Public affordance-transition accuracy was 1.0 for the online model; the other two baselines do not implement an affordance predictor.
- Mean interactions per trial: online 2.333; Bayesian 2.0; prior-only 3.0. Mean accumulated energy cost: online 0.1283; Bayesian 0.1167; prior-only 0.1783. The Bayesian baseline's lower cost is partly caused by its false-positive early stops, so it is not evidence of superior decision quality.

### 3. Interpretation and limits

- The online transition model is the strongest balanced novelty/transition baseline in this small benchmark: it detected every strong shift, produced no false positives on the tested moderate variants, predicted public affordance changes correctly, and slightly reduced pooled scalar prediction error versus both controls.
- The scalar MAE difference versus Bayesian is small, and the online model's wider intervals show that uncertainty calibration/sharpness remains unresolved. The prior-only model's 1.0 interval coverage is not meaningful in isolation because its interval is broad and it detects none of the novel cases.
- This is not a broad generalization claim: six synthetic scenario variants, three seeds, one noise level and one mechanic family were tested. No confidence interval or significance claim is made for the small MAE difference. The Bayesian baseline is a finite H1/H2 hypothesis model; the online model is an empirical one-step statistical predictor, not a neural or multi-step world model.
- Run #589 PPO/training/benchmark jobs were SKIPPED. No training rollouts, optimizer steps or checkpoint changes occurred.

### 4. Next step

- Expand Stage C validation across multiple noise levels, more independent seeds and additional mechanic families; report per-family prediction error, interval coverage and interval width, novelty precision/recall, false-stop cost and affordance accuracy.
- Investigate uncertainty calibration and conditioning predictions on accumulated public evidence before adding multi-step rollouts. Preserve the current empirical predictor and Bayesian/prior controls as baselines.
- Do not start a neural world-model or PPO training run on the strength of this small benchmark alone. Require a stable held-out advantage across independent families and noise conditions first.
- Continue on `feature/core-evolution` only. V2, checkpoints, Main, Production and browser simulation remain unchanged.

---

# NEURO CORE — единый архив восстановления истории Runs #1–#416 (актуально на 2026-12-24)

> Назначение: единая автономная точка восстановления проекта в новом чате. Содержит полный исторический журнал до Run #360, паспорт восстановления Runs #1–#360, а также полную проверенную часть 2 с продолжением до Section 276 / Run #416. Историческое имя файла _001-360 сохранено ради стабильности существующей ссылки; содержимое расширено до Run #416. Часть 2 остаётся оперативным журналом, а этот файл — объединённым снимком для восстановления.
>
> Источник истины: ниже без сокращений включён полный текст NEURO_CORE_CHAT_CONTINUITY_LOG.md, прочитанный из feature/core-evolution непосредственно перед созданием архива.
>
> Границы достоверности: архив сохраняет все данные, зафиксированные в исходном журнале и восстановительном отчёте. Он НЕ утверждает, что каждый повторяющийся setup-лог каждого успешного job был вручную переписан построчно. Проверены все 360 run records, все 130 доступных на момент аудита artifact ZIP, целостность ZIP, все JSON внутри них и содержательные training/diagnostic/failure logs. Бинарные веса не трактовались как текст: они проверялись через структуру архивов, хеши и model-loading/fixed-state audits.
>
> Рабочие правила: дальнейшие изменения — только в feature/core-evolution; не менять main, Production или браузерную симуляцию и не продвигать checkpoint без отдельного разрешения. Перед существенной работой перечитать этот документ. Дополнять только проверенными фактами, commit SHA, run IDs, artifact IDs/digests, метриками и ограничениями.

## A. Паспорт полного восстановления Runs #1–#360

### A1. Проверенная сводка
- Workflow: NEURO CORE Embodied Agent.
- Исторический диапазон: Runs #1–#360 включительно.
- Сводка: 360 runs — 278 success, 26 failure, 56 cancelled.
- После добавления последующих контрольных запусков #361 и #362 сводка стала: 362 runs — 280 success, 26 failure, 56 cancelled. Эти два запуска описаны в последних исторических разделах ниже.
- Отменённые runs часто были superseded CI runs после новых commit; их нельзя автоматически считать неудачными обучающими экспериментами.
- Учитывать одновременно conclusion всего run и conclusion отдельных jobs. В отдельных runs environment-tests проходили, а диагностический job завершался ошибкой; skipped jobs не равны проваленному эксперименту.

### A2. Проверка всех артефактов
- На момент полного восстановления найдено и скачано 130 GitHub Actions artifacts для feature/core-evolution.
- Все 130 ZIP прошли zipfile.testzip() без ошибок.
- Из архивов извлечено и успешно разобрано 447 JSON-файлов.
- Проверка включала отчёты, seed-level summaries, конфигурации, диагностику и структуру вложенных checkpoint archives.
- Бинарные checkpoint weights проверялись по структуре архивов, SHA-256 и последующим загрузкам/аудитам моделей, а не как текстовые документы.
- Значимые failure logs проверены. Известные классы инфраструктурных/диагностических ошибок: неправильные пути и вложенные папки artifacts; отсутствие поля checkpoint в старом DAgger stage report (round1–round3); неинициализированные поля diagnostic callback; несовместимость Git SHA-1/SHA-256 и checkout/path/import issues; устаревшие unit-test ожидания после изменения сигнатуры teacher dataset. Эти ошибки отделять от научных результатов обучающих runs.

### A3. Содержимое исходной истории
Полный исходный журнал ниже сохраняет исторические разделы с проектными решениями, изменениями среды и training scripts, конфигурациями, commit SHA, номерами Runs #1–#360, artifact IDs, метриками, ошибками, исправлениями, аудитами и следующими действиями. Для восстановления конкретного run искать по шаблонам Run #N, GitHub Actions ID, artifact ID, seed, имени эксперимента или номеру исторического Section. Не заменять точные значения приблизительными пересказами.

### A4. Термины и методы, использованные в серии экспериментов
- PPO (Proximal Policy Optimization): алгоритм reinforcement learning, который обновляет policy по собранным взаимодействиям агента со средой и reward; ограничивает величину policy update для большей стабильности.
- MaskablePPO: PPO с action masks; запрещённые в текущем состоянии действия исключаются из выбора. Маску нужно проверять отдельно от того, научилась ли policy правильно выбирать среди разрешённых действий.
- Behavior Cloning (BC): supervised imitation learning по парам observation→expert action. Сам по себе не является PPO и не доказывает самостоятельное обучение через reward.
- DAgger (Dataset Aggregation): итеративное imitation learning. Student посещает состояния, Teacher размечает действия для этих состояний, новые примеры добавляются в датасет, policy переобучается. В этой серии DAgger использовал BC rounds; PPO fine-tuning внутри DAgger не выполнялся. Проверялись initial BC и round1–round3, включая seeds 404/505/606.
- Reptile: first-order meta-learning. На нескольких задачах выполняются inner-loop updates, затем общая инициализация сдвигается к task-adapted параметрам: theta <- theta + epsilon * mean(phi_i - theta). Цель — получить инициализацию, которая быстро адаптируется к новой задаче.
- epsilon / meta_step_size: коэффициент внешнего Reptile update, а не epsilon-greedy вероятность случайного действия. Проверялись значения .1, .3, .5 и 1.0.
- Multi-task PPO: одна policy обучается на смеси задач; baseline для проверки, превосходит ли meta-learning простое совместное обучение.
- Transfer learning: перенос предварительно обученных параметров/политики в новые задачи или этапы обучения.
- Fixed-state audit: read-only сравнение policy на общем фиксированном наборе наблюдений и одинаковых action masks; измеряет conditional action preferences независимо от случайного rollout survival.
- Reward shaping: изменение/добавление компонентов reward. Проверять на смещение поведения и shortcuts, а не только по суммарному reward.
- Independent seeds / paired evaluation: независимые seed нужны для воспроизводимости; парное сравнение на одинаковых held-out seed/task группах помогает отделять эффект алгоритма от сложности сценариев.
- Acceptance gate: checkpoint не продвигается только потому, что run завершился SUCCESS. Требуется измеримое и воспроизводимое улучшение на held-out задачах относительно frozen baseline, без нарушения ограничений и ухудшения критичных навыков.

### A5. Основные проверенные выводы на момент создания архива
- DAgger round3 остаётся наиболее сильной frozen policy в сравнениях, описанных в последних разделах исходного журнала.
- Reptile random-init variants не дали надёжного learning-to-learn; широкий/сбалансированный task sampling сам по себе не устранил отсутствие urgency conditioning.
- epsilon=1.0 впервые дал небольшую thirst/hunger conditioning у Reptile, но subsequent PPO adaptation ухудшил survival; эффект существенно слабее multi-task policy.
- epsilon=0.5 дал слабый и нестабильный survival delta: на 10,240 шагов frozen 145.55, adapted 147.63, mean paired delta +2.08, только 4/12 групп положительны.
- DAgger-initialized Reptile почти сохранил DAgger prior в frozen state, но Reptile outer loop и held-out adaptation не улучшили его: frozen DAgger survival 2998.14, frozen Reptile 2993.47, adapted Reptile 2939.46; paired delta −54.01, 0/12 групп положительны.
- Fixed-state thirst contrast: DAgger frozen 0.34636; Reptile frozen 0.34365; Reptile adapted 0.33185; multi-task adapted 0.36066; scratch adapted 0.00100. Не продвигать Reptile checkpoint.
- Следующий исследовательский шаг: причинно исследовать parameter-level/task-specific изменения DAgger round3 → Reptile outer updates → PPO adaptation; установить, какие компоненты обновления разрушают prior; затем сформулировать узкий controlled ablation. Не запускать новый крупный epsilon sweep до этого анализа.

### A6. Git / безопасность / контрольные ссылки
- Репозиторий: zubod/neuroverse.
- Рабочая ветка: feature/core-evolution.
- Последний подтверждённый код/workflow commit в восстановительном отчёте: 864ae82fd06326bab15e7a8244532484bc4196b8c923d130040453ee6241644f.
- Commit полного исходного журнала: 32e6a313a6d6640d5b21675931af0bb33ba9722af72ecbd0d0574b1057378c1d.
- Main HEAD на момент аудита: b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6.
- Runs #361/#362: IDs 51555725447 и 51555748676; fixed-state audit artifact 17755881109; SHA-256 4fbee5488b9762695723f81c8d28f620032297f2f44184658890bc444272b2d3.
- Никакие изменения в Main/Production/browser simulation не выполнялись; checkpoint promotion не выполнялся.

---

# B. Полный исходный журнал непрерывности (включён целиком)

# NEURO CORE — журнал непрерывности: обучение, перенос и симуляция

> Назначение: основной журнал проекта с момента перехода к экспериментам по обучению персонажа симуляции и способности learning-to-learn.
> Текущий фокус: embodied-agent benchmark, PPO/meta-learning, перенос навыков, адаптация, экспериментальная модель одной жизни и многопоколенная симуляция.
> Ветка для инженерных изменений: `feature/core-evolution`. Не изменять `main`, Production или исходные/recovery notebooks без отдельного разрешения.
> Язык: русский.
> Архив прежней разработки языковой модели: `NEURO_CORE_LANGUAGE_MODEL_ARCHIVE.md`.
>
> **Точность журнала:** сохранять только доступные дословные сообщения и проверенные результаты; реконструированные пересказы обозначать как пересказы. Не выдавать подготовку к запуску за выполненный эксперимент.

## Текущая точка проекта

- Run #28 (GitHub Actions ID `51131691240`) завершился успешно: три независимые мета-модели обучены, тесты среды пройдены, transfer/adaptation benchmark завершён, checkpoint-ы и результаты сохранены в artifact.
- Run #28 подтверждает перенос полезной предварительно обученной инициализации на некоторые held-out конфигурации, но **не подтверждает надёжное learning-to-learn**: результат адаптации нестабилен, а улучшение относительно frozen policy не монотонно.
- Следующий технический этап: анализ разброса по seed/task и нестабильности fine-tuning, исправление протокола/алгоритма и повтор независимых экспериментов.
- Не интегрировать PPO checkpoint в браузерную симуляцию и не расширять основную симуляцию до прохождения acceptance gate.
- После прохождения gate: изолированная модель одной жизни, потребности/обучение/смерть, генетика и воспроизводство, родительское обучение, культурный архив, затем многопоколенные сравнения и ablation-контроли.
- Утверждённая архитектура поколений и наследования описана в разделе 92 ниже; она пока не реализована.

## Правила ведения
- Перечитывать этот журнал перед существенным продолжением работы.
- Вносить датированные записи о запросах пользователя, ответах, изменениях, commit SHA, CI/run IDs, тестах, артефактах и ограничениях.
- Не удалять историю экспериментов и не смешивать подтверждённые результаты с предположениями.
- Все обычные безопасные и обратимые изменения выполнять на `feature/core-evolution`; не менять `main`, Production и защищённые notebooks без отдельного разрешения.
- Старые материалы о разработке LM/SFT находятся в отдельном архиве и не входят в текущую рабочую повестку.

---

## Section 74 — 2026-12-22: аудит готовности существующего CORE к обучению персонажа

### Подтверждённое состояние кода в feature/core-evolution
- Активный runtime использует Qwen2.5-0.5B-Instruct: WebLLM ID `Qwen2.5-0.5B-Instruct-q4f16_1-MLC`; CPU/WASM worker загружает `onnx-community/Qwen2.5-0.5B-Instruct`. Интерфейс сообщает размер основного файла около 483 MB.
- Модель является текстовым планировщиком: получает сводку телеметрии/памяти в сообщениях и может вернуть структурированную команду экосистеме. Она не получает кадры мира и не является visual-action моделью.
- Экосистема уже содержит отдельного CORE-персонажа, голод/жажду/энергию/возраст, ресурсы, движение, команды move/eat/drink/explore, локальное сохранение состояния, наследование, мутации, размножение и поколения.
- Приоритеты выживания и значительная часть поведения задаются детерминированной политикой `ecoCorePolicy`; модель может переопределить её отдельной командой. При отсутствии команды персонаж продолжает действовать по правилам симуляции.
- Поле `adaptation` растёт в ограниченных сценариях (например, после еды и периодически при благополучии), но пока не обновляет обучаемую политику/веса и не подтверждает приобретение нового навыка.
- Наследуемая ДНК и мутации меняют генетические параметры; приобретённый индивидуальный опыт не наследуется как навык.
- В текущем коде не найден полноценный online RL цикл, который собирает опыт персонажа, обновляет его политику по reward/ошибкам и сравнивает её с baseline на контрольных эпизодах.

### Технический вывод
- Существующий CORE уже может быть сохранён как высокоуровневый планировщик и интерфейс команд, но сам по себе пока не обеспечивает индивидуальное самообучение персонажа.
- Крупная VLA/игровая модель для первого этапа не обязательна. Более компактный путь — оставить существующий Qwen 0.5B как редкого высокоуровневого планировщика, а непосредственное поведение персонажа обучать отдельной небольшой RL-политикой на локальных наблюдениях и наградах симуляции.
- В текущей симуляции уже доступны структурированные переменные состояния; обучение по ним существенно проще и компактнее, чем обучение визуальной политики по пикселям. Это не требует продолжать разработку собственной языковой модели или возобновлять архивный SFT-проект.
- Следующий этап должен быть изолированным экспериментом: журнал опыта (state, action, reward, next_state), baseline rule-policy, небольшая обучаемая policy, ограниченный набор действий, безопасный sandbox и метрики улучшения. Не объявлять персонажа самообучающимся, пока эксперимент не покажет воспроизводимое улучшение на новых seed/сценариях.

### Состояние
- Аудит выполнен чтением активных файлов `index.html`, `neuroverse-cpu-worker.js`, `api/agent/session.js`, `api/agent/publish.js` и `api/agent/self-repair.js` на `feature/core-evolution`.
- Это аудит кода, не запуск симуляции и не подтверждение фактического обучения.
- Изменения кода сайта не выполнялись; `main` и Production не затрагивались.



## Section 75 — 2026-12-22: первый изолированный прототип обучения embodied-персонажа

### Запрос пользователя
Пользователь подтвердил начало реализации после обсуждения компактной обучаемой политики для персонажа симуляции: «Хорошо погнали».

### Повторная проверка активной симуляции
Перед изменениями повторно прочитан этот журнал и исследован текущий `index.html` в `feature/core-evolution`.
Подтверждено:
- мир браузерной экосистемы имеет размер 32×32;
- у персонажа есть hunger, thirst, energy, age, положение, генетические параметры и поле adaptation;
- доступны растения с biomass/nutrition/toxicity, водоём, перемещение и действия выживания;
- существующий `ecoTick()` сначала применяет детерминированные приоритеты жажды/голода, а затем вызывает `ecoCorePolicy()`; поэтому подключать обучение напрямую без отдельного адаптера и проверки было бы преждевременно.
- В текущем browser runtime отдельная обучаемая RL-политика отсутствует.

### Созданный прототип
В ветке `feature/core-evolution` создан каталог `experiments/embodied-agent/`:
- `README.md` — цель, ограничения, порядок запуска и критерии оценки;
- `requirements.txt` — зависимости NumPy, Gymnasium, Stable-Baselines3 и PyTorch;
- `environment.py` — отдельная малая обучающая среда 32×32;
- `train_ppo.py` — обучение PPO с нуля и сравнение с прозрачной rule-based baseline;
- `test_environment.py` — пять проверок среды/взаимодействий.

Экспериментальная среда имеет:
- случайную инициализацию состояния и ресурсов по seed;
- 17 числовых входных признаков (потребности, координаты, возраст, направление/дистанция до растения и воды, biomass, локальная плотность, результат прошлого действия, токсичность и tolerance);
- 10 действий: восемь направлений движения, eat, drink;
- измеримую обратную связь по hunger, thirst, energy, исследованию и выживанию;
- фиксированные seed для сравнения обученной политики с baseline;
- сохраняемый PPO checkpoint и JSON-отчёт метрик.

Параметры обучения по умолчанию: MLP actor/critic [64, 64], PPO, 300 000 шагов, 30 evaluation episodes; seed обучения теперь задаётся параметром `--train-seed`.

### Важные границы
- Политика инициализируется случайными весами; предобученная игровая модель и Qwen в первом эксперименте не используются.
- PPO — алгоритм обучения, а не готовая языковая модель.
- Это отдельная тренировочная среда, а не точная копия браузерной симуляции и не интеграция в сайт.
- До доказанного улучшения на отложенных seed и повторных запусках нельзя заявлять, что персонаж научился или обобщает опыт.
- Текущие файлы и тесты созданы в GitHub, но **не запускались**: в доступной среде Python отсутствуют Gymnasium и Stable-Baselines3; пользовательский Colab/GPU-сеанс не запускался.
- Во время проверки кода скорректированы геометрия взаимодействия с водой/растениями и признаки токсичности; это статическая проверка исходников, не runtime-тест.

### Состояние репозитория
- Все изменения сделаны только в `feature/core-evolution`.
- `index.html`, активный сайт, архив языковой модели, `main` и Production не изменялись.
- Создание прототипа подтверждено GitHub commits; обучение и тесты остаются невыполненными.



## Section 76 — 2026-12-22: GitHub Actions для автономных проверок и PPO

### Решение пользователя
Пользователь уточнил, обязательно ли пользоваться Colab, и предложил выполнять обучение и проверки непосредственно на GitHub. Решено использовать GitHub Actions как основной исполнитель экспериментов, без обязательного участия Colab.

### Изменения в ветке
В `feature/core-evolution` добавлен workflow:
- `.github/workflows/embodied-agent.yml`
- job `environment-tests`: установка Python 3.11 и зависимостей, запуск unittest и Gymnasium checker;
- job `ppo-training`: выполняется только при наличии маркера `[train-ppo]` в сообщении push-коммита и только после успешных тестов;
- запланированы 300 000 PPO timesteps, 30 evaluation episodes, seed 42;
- checkpoint и evaluation JSON должны загружаться в GitHub Actions artifacts.

Создан маркерный файл `experiments/embodied-agent/TRAINING_RUN.md`; коммит:
`3994571a04651ac08ad2ddc40ae3c88422062f5e09e6d98708c29bc17bba241f`
сообщение: `[train-ppo] launch initial embodied-agent PPO pilot`.

Workflow commit:
`6a4457257956bf6aca5e5b60b20ee1eeb880b8b260516549a5ef3443dc466f89`.

### Статус выполнения — важное разграничение
- Workflow и триггер сохранены в GitHub.
- Через доступный GitHub Actions API/connector запуск по SHA пока не обнаружен (список runs вернул пустой; endpoint чтения workflow вернул 404). Поэтому нельзя утверждать, что GitHub runner уже начал или завершил тесты/обучение.
- Необходимо проверить в интерфейсе Actions, разрешены ли Actions для репозитория и зарегистрировался ли push workflow. Если нет, выяснить ограничения доступа/настроек и исправить.
- Никакой результат тестов, обучения или checkpoint пока не подтверждён.
- GitHub-hosted runner выбран как CPU-first; наличие GPU не предполагается.

### Границы изменений
Все изменения только в `feature/core-evolution`. `main`, Production, сайт и архив языковой модели не затронуты.



## Section 77 — 2026-12-22: исправление Git SHA-256 в GitHub Actions

### Подтверждённая причина первого сбоя
- Run #2: https://github.com/zubod/neuroverse/actions/runs/51118067255 завершился failure на шаге checkout.
- Job log показал точную ошибку Git: `fatal: mismatched algorithms: client sha1; server sha256`.
- Python setup, установка зависимостей, тесты и обучение в первом run были пропущены.

### Исправление
- В `.github/workflows/embodied-agent.yml` оба шага `actions/checkout@v4` заменены на явную инициализацию Git с `git init --object-format=sha256`, fetch целевой ветки и checkout FETCH_HEAD.
- Изменение сохранено только в `feature/core-evolution`.
- Commit: `7ecc91be2dcc047e1116e05e143ef4a4aa7e3549e9f2e2957279429b7771ef45`.
- Run #3: https://github.com/zubod/neuroverse/actions/runs/51118531573.

### Проверенное состояние на момент записи
- Новый runner успешно выполнил SHA-256 checkout и setup Python 3.11.
- Установка зависимостей ещё выполнялась.
- Unit tests, Gymnasium checker и PPO training ещё не были выполнены/подтверждены.
- Не объявлять тесты или обучение успешными до завершения run и проверки артефактов.

### Границы
- `main`, Production, сайт и архив языковой модели не изменялись.



## Section 78 — 2026-12-22: первый runtime-тест, исправление нормализации и CPU-зависимостей

### Результат первого реального запуска
- После исправления SHA-256 checkout GitHub Actions успешно скачал исходники и установил Python 3.11.
- Зависимости установились, но unit tests завершились с 1 ошибкой из 5.
- Четыре проверки прошли: питьё с соседней клетки, поедание безопасного растения, воспроизводимость seed, отказ от токсичного растения.
- Ошибка: `test_observation_shape_and_bounds`; часть наблюдений выходила за допустимый диапазон Box [-1, 1].
- PPO и Gymnasium checker не запускались, так как job остановился на проваленном unittest.

### Исправления в feature/core-evolution
- Переписана нормализация 17 признаков: координатные смещения теперь остаются знаковыми величинами [-1,1], а доли/расстояния явно переводятся из [0,1] в [-1,1].
- Проверка диапазонов расширена с одного seed до 100 разных seed.
- Из requirements удалена прямая установка torch, чтобы CI сначала ставил CPU-only PyTorch с официального CPU index, а затем остальные зависимости.
- Workflow изменён на явную установку CPU-only PyTorch перед `requirements.txt`.
- Все изменения только в feature/core-evolution; main и Production не затронуты.

### Запуски после исправления
- Run #4: `51118982967` (коммит нормализации) — checkout/setup успешны; на момент проверки выполнялась установка зависимостей по прежней версии workflow.
- Run #5 и #6 были отменены при серии быстрых последовательных push-коммитов.
- Run #7: `51119021358` (коммит CPU-only PyTorch workflow) — ожидает выполнения в очереди.
- На момент записи ни исправленные unit tests, ни Gymnasium checker, ни PPO не подтверждены как успешные.
- Следующий шаг: дождаться Run #7, проверить логи; только после зелёных тестов добавить отдельный маркерный коммит `[train-ppo]` для обучения.



## Section 79 — 2026-12-22: успешная runtime-валидация среды и запуск PPO trigger

### Подтверждённые результаты
- Run #4 `51118982967` завершился `success`: все 5 unit tests и Gymnasium `check_env` прошли.
- Run #7 `51119021358` завершился `success`: повторно прошли все 5 unit tests и Gymnasium checker.
- Логи Run #7 подтверждают установку именно CPU-only PyTorch `2.16.0+cpu` из официального CPU index; NVIDIA/CUDA пакеты не устанавливались в этом job.
- Unit tests охватывают: соседнее питьё, поедание безопасного растения, диапазон и форму 17 признаков на 100 seed, воспроизводимость seed, отказ от токсичного растения.

### Дополнительные исправления
- README приведён в соответствие с фактическим размером observation: 17 признаков вместо устаревших 15.
- Workflow checkout теперь fetch-ит точный `GITHUB_SHA`, а не подвижный branch ref.
- CPU-only установка PyTorch добавлена также в PPO training job, чтобы обучение не тянуло CUDA wheel на CPU runner.
- Эти изменения сохранены только в `feature/core-evolution`.

### Текущий статус
- Run #8 `51119644525` проверяет обновлённый workflow commit `ffc06dba...`; на момент записи выполнялся job Environment tests.
- Маркерный коммит `ce2747e25f068721d4ec2f32068065af28e78e0a1e007acf2fc360986ec3499b` создан с сообщением `[train-ppo] launch initial embodied-agent PPO pilot after green tests`.
- Соответствующий Run #9: `51119777124`, находится в очереди; он должен выполнить environment-tests, затем PPO training на 300 000 timesteps / 30 evaluation episodes / seed 42, если тестовый job завершится успешно.
- На момент записи PPO ещё не запускался и checkpoint/evaluation artifact ещё не подтверждены.

### Границы
- Все изменения в `feature/core-evolution`.
- `main`, Production, сайт и архив языковой модели не изменялись.



## Section 80 — 2026-12-22: PPO-trigger workflow entered execution

- Run #8 `51119644525` завершился `success`; подтверждены CPU-only PyTorch `2.16.0+cpu`, все 5 unit tests и Gymnasium checker.
- PPO job в Run #8 был корректно `skipped`, поскольку commit не содержал маркер `[train-ppo]`.
- Маркерный Run #9 `51119777124` перешёл из очереди в `in_progress`.
- На момент записи активен job `Environment tests`; checkout SHA-256 прошёл успешно, выполняется `Set up Python`. PPO training job ещё не создан/не подтверждён как запущенный.
- Ожидаемая конфигурация обучения: 300 000 timesteps, 30 evaluation episodes, train seed 42, случайная инициализация.
- Не фиксировать запуск обучения как состоявшийся до появления отдельного job `PPO training`; не фиксировать завершение до checkpoint и evaluation artifact.
- Все изменения по-прежнему только в `feature/core-evolution`; main/Production не затронуты.



## Section 81 — 2026-12-22: критерий «персонаж научился учиться»

### Решение пользователя
Пользователь подтвердил последовательность: сначала добиться проверяемого свидетельства, что персонаж научился учиться; только после этого переходить к глубокой проработке самой симуляции.

### Что НЕ считается доказательством
- Однократное обучение PPO на одной конфигурации.
- Выигрыш над простым baseline на тех же распределениях.
- Высокая награда без теста на новых условиях.
- Само по себе увеличение числа шагов или параметров сети.

### Предлагаемый строгий критерий
1. **Базовое освоение:** случайно инициализированная политика приобретает полезное поведение из опыта; результат превосходит прозрачный baseline на независимых seed.
2. **Перенос:** агент встречает новые комбинации условий/параметров среды, отсутствовавшие в meta-train; проверяется не только средняя награда, но и выживание, успешные взаимодействия и разброс.
3. **Быстрая адаптация:** после ограниченного объёма опыта в новой задаче агент улучшает результат быстрее, чем контрольная политика, обучаемая с нуля при том же бюджете взаимодействий.
4. **Измеримая кривая обучения:** сравниваются результаты до адаптации и после нескольких одинаковых бюджетов опыта (например, 0 / 1k / 5k / 10k шагов); сравнение проводится на отложенных задачах.
5. **Повторяемость:** не менее трёх независимых meta-training seed; доверительные интервалы/разброс и результаты по каждой задаче публикуются, а не только лучший запуск.
6. **Контроль утечки:** тестовые task seed и параметры не используются при meta-training; контрольные группы получают равный бюджет данных и вычислений.

### Архитектурное следствие
Текущий MLP-PPO пилот — только проверка, что агент способен освоить базовое поведение. Он не реализует meta-learning и сам по себе не может доказать «умение учиться». После получения и проверки первого checkpoint потребуется отдельный эксперимент на переносе и ускоренной адаптации (например, recurrent policy с online adaptation или явный meta-RL протокол). Выбор метода делать после анализа результатов и стоимости, а не объявлять заранее.

### Аудит текущего пилота
- `train_ppo.py` сравнивает финальную PPO-политику с rule-based baseline на фиксированных evaluation seed; метрики включают выживание, питание, воду и episode return.
- Текущий отчёт не содержит learning-curve checkpoints и не сравнивает скорость адаптации на новых задачах. Поэтому он может подтвердить только базовое освоение при успешном результате, но не learning-to-learn.
- Run #9 `51119777124`: environment-tests завершились `success`; PPO job `157863958350` выполняет установку зависимостей. Сам шаг обучения ещё не подтверждён как начавшийся на момент записи.

### Граница следующего этапа
Не начинать детальную перестройку/расширение симуляции. Сначала завершить baseline PPO пилот, проверить checkpoint и evaluation, затем спроектировать и испытать отдельный перенос/адаптацию benchmark. Весь эксперимент остаётся изолированным в `feature/core-evolution`.


## Section 82 — 2026-12-22: первый PPO-пилот завершён, получены метрики

### Подтверждённое выполнение
- GitHub Actions Run #9 / Run ID `51119777124` завершился `completed / success`.
- Ссылка: https://github.com/zubod/neuroverse/actions/runs/51119777124
- Обучение выполнено на GitHub-hosted CPU runner, Python 3.11, PyTorch `2.16.0+cpu`, Stable-Baselines3 и Gymnasium.
- Отдельный job `PPO training (explicit commit trigger)` ID `157863958350` завершился `success`.
- Обучение от случайной инициализации: задано 300 000 timesteps; фактический итоговый счётчик SB3 — 301 056 timesteps.
- Evaluation: 30 эпизодов, train seed 42, evaluation seeds 10000–10029.
- Upload step завершился успешно. Создан artifact `neuro-core-embodied-agent-ce2747e25f068721d4ec2f32068065af28e78e0a1e007acf2fc360986ec3499b`, размер 139 627 bytes, ID `17573662995`, срок хранения до 2027-01-21T17:20:29Z. Внутри заявлены два файла: PPO checkpoint и evaluation report.
- Artifact digest: `sha256:e3651cefed07bec97de65053bf054682ecf70835fe89a0735977bfb40c3079cc`.

### Фактические метрики на 30 evaluation episodes
Rule-based baseline:
- mean_survival_steps: 160.1667
- mean_food_eaten: 0.4333
- mean_water_drunk: 0.0
- mean_episode_return: -2.7524868

Trained PPO policy:
- mean_survival_steps: 868.8
- mean_food_eaten: 24.0
- mean_water_drunk: 43.1
- mean_episode_return: -2.0592784

Разница:
- среднее выживание: +708.6333 шага, примерно 5.42x от baseline;
- средняя episode return улучшилась на +0.6932084;
- обученная политика заметно чаще добывала еду и воду.

### Интерпретация и ограничения
- Это подтверждает, что PPO training pipeline реально исполнился и случайно инициализированная политика приобрела полезное поведение в экспериментальной среде.
- Это пока только первичное свидетельство базового освоения, не доказательство обобщения и тем более не доказательство learning-to-learn.
- Средняя episode return у обученной политики всё ещё отрицательная; отдельные эпизоды сильно различаются. Нужно исследовать распределение результатов и причины коротких эпизодов.
- Текущий evaluation использует фиксированный набор seed; перед сильным выводом нужны новые held-out комбинации параметров и повторные независимые training seed (минимум 3).
- Нынешняя среда остаётся упрощённым экспериментальным twin, не точной копией сайта; checkpoint пока не интегрирован в NEUROVERSE/раздел «Нейро Кор».
- Следующий этап: получить и независимо проверить содержимое checkpoint/report artifact; затем провести повторяемые базовые запуски и спроектировать benchmark переноса/быстрой адаптации. Не начинать глубокую разработку симуляции до прохождения пользовательского learning-to-learn gate.
- Все изменения остаются в `feature/core-evolution`; main, Production и сайт не изменялись.

### Последний запрос пользователя
Пользователь спросил о ходе работы. Ассистент проверил run, jobs, логи и artifact metadata и сообщил о завершении первого обучения и сравнении PPO с baseline. Следующий разговор должен сохранять разграничение между подтверждённым базовым освоением и ещё не доказанным обучением учиться.


## Section 83 — 2026-12-22: проверка первого checkpoint и запуск независимых PPO-повторов

### Проверка первого артефакта
- Скачан Actions artifact ID `17573662995` из Run #9; ZIP-архив успешно распакован.
- В архиве ровно два файла: `evaluation.json` (9 954 bytes) и `ppo_embodied_agent.zip` (163 800 bytes).
- Внутренний ZIP checkpoint прошёл проверку CRC/структуры; SHA-256 checkpoint: `639b64d623201af590009a416ee3d84c8e64dbddf8b0aa94edf9f53a1f2f7aa5`.
- Отчёт подтверждает 300 000 запрошенных timesteps, training seed 42 и 30 evaluation episodes.
- Попытка локально импортировать Stable-Baselines3 невозможна: в рабочем runtime пакет не установлен. Поэтому checkpoint ещё не был реально загружен через `PPO.load`; такую проверку добавили в повторный training script.
- Распределение результатов первого пилота показывает заметную неоднородность: PPO survival min/median/mean/max = 151 / 673 / 868.8 / 2213; population SD = 636.157. У baseline соответствующие значения = 147 / 159.5 / 160.167 / 172. Средний выигрыш есть, но разброс требует повторов и осторожной интерпретации.

### Новая повторная проверка
Добавлено в `feature/core-evolution`:
- `experiments/embodied-agent/train_replicates.py`: два независимых PPO обучения с нуля (training seeds 43 и 44), по 300 000 timesteps каждое; оценка на 100 episode seeds 20000–20099; сравнение с rule baseline на тех же seed; метрики mean/median/population SD/min/max; обязательная загрузка сохранённого checkpoint через `PPO.load` перед оценкой.
- `experiments/embodied-agent/REPLICATION_RUN.md`: маркер отдельного запуска.
- `.github/workflows/embodied-agent.yml`: новый job `PPO independent-seed replications`, который выполняется только при маркере `[train-ppo-repeat]`, после успешных environment tests; результаты и checkpoint сохраняются как Actions artifact.
- README дополнен точной границей: повтор на новых episode seeds проверяет повторяемость в той же среде, но не transfer и не learning-to-learn.

Коммиты:
- script: `d3f1fd3343b41cbbd6c37232ab6ed589e59a3be970fea976f26616a9a47af9dc`
- workflow: `ecc6b149754cfff41418eaee632934b0c363df51e3c7ba6adc6b19710db1f5b1`
- README: `10abb0548d175cf07dee9b9e5dd8c086cb6e2f8d0c40793e711d2b202643cc68`
- trigger marker: `7b447b0d957e0814c90dfaae87a052d2f74f002a6538236edd06e5835baff1ca`

### Actions status at time of writing
- Run #11 ID `51122826161`, head SHA `d3f1fd3...`: `in_progress`, пока выполняет environment tests на версии workflow до добавления replication job; Python setup ещё in progress. PPO replication job из этой версии не предусмотрен.
- Run #12 ID `51122832743` и Run #13 ID `51122843355` завершились `cancelled` при серии быстрых push-событий.
- Run #14 ID `51122858325`, head SHA `7b447b0...`, с маркером `[train-ppo-repeat]`: `pending`; он содержит актуальный workflow и должен запустить оба независимых обучения после освобождения Actions concurrency slot.
- На момент записи ни один из новых повторов (seed 43/44) ещё не подтверждён как начавшийся или завершившийся.
- Все изменения только в `feature/core-evolution`; main, Production и сайт не затронуты.

### Следующий этап
1. Дождаться Run #14, проверить environment tests и оба обучения.
2. Скачать replication artifact, проверить каждый checkpoint через факт успешного `PPO.load`, изучить индивидуальные результаты и разброс.
3. Только после этого перейти к отдельному benchmark meta-learning: разнообразие задач на meta-train, отложенные комбинации параметров, сравнение frozen / fine-tuned learned initialization / scratch при одинаковом online data budget, learning curves 0/1k/5k/10k и минимум три независимых meta-training seed.
4. Не считать повторяемость на новых seed доказательством learning-to-learn и не менять live simulation до прохождения пользовательского acceptance gate.


## Section 84 — 2026-12-22: независимые PPO-повторы завершены успешно

### Подтверждённое выполнение
- GitHub Actions Run #14 / Run ID `51122858325` на `feature/core-evolution` завершился `completed / success`.
- Ссылка: https://github.com/zubod/neuroverse/actions/runs/51122858325
- Job `Environment tests` ID `157873599876`: success; все 5 unit tests и Gymnasium environment checker прошли.
- Job `PPO independent-seed replications` ID `157874382384`: success.
- PPO обучен с нуля для training seeds 43 и 44; каждому задано 300 000 timesteps, фактическое значение SB3 — 301 056.
- Каждая модель оценена на 100 episode seeds 20000–20099; baseline оценён на тех же эпизодах.
- В обоих случаях `checkpoint_reload_verified: true`: скрипт успешно загрузил сохранённый checkpoint через `PPO.load` и провёл оценку повторно загруженной модели.
- Artifact успешно загружен: ID `17572934925`, имя `neuro-core-ppo-replicates-7b447b0d957e0814c90dfaae87a052d2f74f002a6538236edd06e5835baff1ca`, размер 285 696 bytes, digest `sha256:442e571b58ebc7d411890bf567f1687942704295706638081eef0cc813aa47dc`, срок хранения до 2027-01-21T17:36:31Z. Содержит 5 файлов.

### Метрики на 100 одинаковых held-out episode seeds
Rule-based baseline (одинаковый для обеих реплик):
- survival steps: mean 163.19, median 163, population SD 9.21, min 147, max 177.
- food eaten: mean 0.47.
- water drunk: mean 0.
- episode return: mean -2.7932.

PPO training seed 43:
- survival steps: mean 540.58, median 445, population SD 367.26, min 147, max 1779.
- food eaten: mean 18.11.
- water drunk: mean 46.71.
- episode return: mean -1.8103, median -1.8154, population SD 1.0879, min -3.7925, max 1.24265.
- checkpoint reload verified: true.

PPO training seed 44:
- survival steps: mean 626.21, median 441.5, population SD 523.92, min 151, max 2237.
- food eaten: mean 21.28.
- water drunk: mean 31.04.
- episode return: mean -2.5709, median -2.5610, population SD 1.2510, min -10.9077, max -0.11145.
- checkpoint reload verified: true.

### Интерпретация и ограничения
- Обе независимые модели существенно превзошли прозрачный baseline по среднему survival (примерно 3.31x и 3.84x) и по средней episode return (улучшение примерно +0.983 и +0.222 соответственно).
- Результат подтверждает воспроизводимое приобретение базовых полезных действий на двух дополнительных training seeds и успешность сохранения/загрузки checkpoints.
- Разброс результатов остаётся высоким: population SD survival 367 и 524 при median около 445; отдельные эпизоды могут быть значительно хуже среднего. Seed 44 показывает более слабую среднюю reward, чем seed 43. Нельзя описывать поведение как стабильное или решённое.
- Первый training seed 42 был оценён ранее только на 30 эпизодах (seeds 10000–10029), поэтому его результаты не полностью сопоставимы с двумя повторами на 100 общих episode seeds.
- Повторяемость на новых episode seeds внутри того же распределения среды — это не перенос на новые задачи и не доказательство learning-to-learn. В отчёте workflow явно зафиксировано это ограничение.
- Текущий эксперимент остаётся упрощённым training twin, не точной копией браузерной симуляции; модели не подключены к сайту или визуальной сети «Нейро Кор».
- Следующий этап: разработать отдельный transfer / fast-adaptation benchmark с meta-train task distribution и исключёнными held-out task combinations; сравнить frozen policy, learned initialization с ограниченной адаптацией и scratch control при равном online data/compute budget; измерять learning curves на 0/1k/5k/10k шагов и повторить минимум на трёх независимых meta-training seeds.
- До прохождения acceptance gate не заявлять, что персонаж научился учиться, и не начинать глубокую переработку живой симуляции.
- Все изменения остаются в `feature/core-evolution`; main, Production и сайт не изменялись.

### Последний запрос пользователя
Пользователь спросил о текущих успехах. Проверены статус run, job summaries и полный лог replication job; подтверждены успешные тесты, два обучения, загрузка checkpoints через PPO.load и artifact upload. Пользователю сообщены метрики и оговорено, что следующий шаг — проверка learning-to-learn через отдельный transfer/adaptation benchmark.


## Section 85 — 2026-12-22: подготовлен benchmark переноса и быстрой адаптации

### Цель этапа
Проверить операционное утверждение «персонаж научился учиться»: policy initialization, полученная на семействе задач, должна адаптироваться к ранее не встречавшимся конфигурациям быстрее, чем случайно инициализированная политика при равном бюджете взаимодействия со средой. Это не тест сознания и не доказательство общей интеллектуальности.

### Изменения в feature/core-evolution
- `experiments/embodied-agent/environment.py`: существующая экспериментальная среда теперь принимает task_config и task_configs; параметры задачи включают координаты водного ресурса, число растений, верхний предел токсичности, скорость роста голода/жажды, расход энергии и регенерацию растений. Значения по умолчанию сохраняют старую конфигурацию среды.
- `experiments/embodied-agent/train_transfer.py`: добавлен benchmark. PPO meta-training проходит на 32 комбинациях задач. Три независимых training seed: 101, 202, 303; по умолчанию 150 000 timesteps на seed.
- Held-out набор состоит из 4 конфигураций с новыми координатами воды и не встречавшимися во время meta-training значениями параметров растений и потребностей.
- Для каждой held-out задачи сравниваются: frozen meta-policy; fine-tuning meta initialization; PPO с нуля. Две адаптируемые политики получают одинаковые бюджеты 0, 1 024, 5 120 и 10 240 environment steps. Rollout size 256, поэтому бюджеты точные.
- Перед fine-tuning очищается Adam optimizer state meta-policy: переносится только обученная инициализация policy/value, не накопленные моменты оптимизатора.
- Сохраняются episode-level результаты, mean/median/SD/min/max и paired meta-minus-scratch deltas по task/seed.
- Добавлены `test_transfer.py`, раздел в README и отдельный `TRANSFER_ADAPTATION_PROTOCOL.md` с task distribution, контролями и критериями интерпретации.
- Workflow `.github/workflows/embodied-agent.yml` расширен: unit tests и Gymnasium checker запускаются для обычной, meta-train и held-out конфигураций; отдельный job `Transfer and fast-adaptation benchmark` включается только маркером `[meta-learn]` и выполняется после тестов.

### Ограничения и честная интерпретация
- На момент этой записи код и протокол добавлены в ветку, но GitHub Actions ещё не подтвердил прохождение тестов и обучение. Не считать запуск или benchmark завершённым.
- Текущий эксперимент остаётся упрощённым training twin, не точной копией браузерной симуляции.
- Даже успешное превосходство meta-init на held-out задачах будет свидетельством ускоренной адаптации только внутри заданного семейства, не доказательством сознания или открытого саморазвития.
- Не интегрировать checkpoint в сайт и не менять live simulation до прохождения acceptance gate и отдельной проверки переноса.
- Все изменения только в `feature/core-evolution`; `main`, Production и живой сайт не затронуты.

### Следующее действие
Запустить workflow с маркером `[meta-learn]`, сначала проверить новые тесты, затем дождаться трёх meta-training seed и полного adaptation report. При ошибке исправлять её на feature branch и фиксировать только подтверждённые результаты.


## Section 86 — 2026-12-22: benchmark отправлен в GitHub Actions

- Создан trigger commit `bb9d48fccf1cb82d017f11e4b6f7a0d2cc075e1dbbbd705870e65367a73e3a17` с маркером `[meta-learn]`.
- Benchmark workflow Run #24 / ID `51127353360` обнаружен на актуальном commit; на момент проверки он `pending` и ожидает последовательного выполнения workflow из-за concurrency group.
- Предшествующий Run #23 / ID `51127271424` на commit `ff99422ada0ccba4c8befc464b2b5c0b6f739d60c340d8afc990c0e14ce9dd6a` выполняет environment tests; checkout завершён, шаг setup Python ещё выполнялся. Этот commit уже содержит benchmark code, tests и workflow.
- Ни прохождение новых тестов, ни запуск трёх meta-training seed пока не подтверждены. Не считать обучение начатым до появления успешного test job и старта job `Transfer and fast-adaptation benchmark`.
- Ссылка на ожидающий benchmark run: https://github.com/zubod/neuroverse/actions/runs/51127353360


## Section 87 — 2026-12-22: transfer/adaptation benchmark завершён; результаты проверены

### Статус запуска
- GitHub Actions Run #24 / ID `51127353360` завершился со статусом `completed`, conclusion `success`.
- Environment tests: success; Gymnasium checker: success.
- Job `Transfer and fast-adaptation benchmark`: success; шаг обучения трёх meta-initialization и оценки held-out adaptation завершён; upload артефактов завершён.
- Артефакт: ID `17577101329`, ZIP `neuro-core-transfer-adaptation-...`, 2 105 073 bytes, SHA-256 `3613b70af36d76ae2916385d965a93b18ce9601184c352c27972e1448560944d`. Архив скачан и распакован для проверки.
- Все три meta-checkpoint (seeds 101, 202, 303) созданы по 150 016 фактических timesteps; `checkpoint_reload_verified=true` для каждого.
- Проверены 4 held-out task config, 3 training seeds, 5 eval episodes на задачу/checkpoint и бюджеты адаптации 0 / 1 024 / 5 120 / 10 240 steps. Итого 12 seed-task групп на каждом бюджете.

### Агрегированные результаты (12 seed-task групп)
- Episode return, meta initialization (до fine-tuning, budget 0): mean -0.5011, SD между группами 0.4779.
- Episode return, meta-initialized fine-tuning: budget 1 024 → -0.4403; 5 120 → -0.3253; 10 240 → -0.5127.
- Episode return, scratch PPO: budget 0 → -2.3615; 1 024 → -2.2066; 5 120 → -2.0837; 10 240 → -1.9222.
- Paired meta-minus-scratch delta по episode return: +1.8604 / +1.7663 / +1.7584 / +1.4096 соответственно. То есть предварительно обученная инициализация заметно лучше scratch по reward на всех бюджетах.
- Fine-tuning meta-init улучшает средний return относительно своего нулевого бюджета на 1 024 и 5 120 шагах, но на 10 240 шагах средний return ухудшается относительно нулевого бюджета; отдельные seed-task кривые заметно неоднородны.
- Критически важное ограничение: среднее survival_steps одинаково для всех политик и бюджетов (137.95), а water_drunk равно 0 во всех группах. Следовательно, benchmark не показал улучшения выживания или освоения питья; reward advantage нельзя приравнивать к полноценному освоению задачи.
- Метрики и результаты прочитаны из скачанного `transfer_adaptation_summary.json` и трёх `transfer_seed_*.json`, а не выведены только из статуса CI.

### Интерпретация / решение
- CI и вычислительный запуск успешны. Есть свидетельство переноса ранее обученной policy initialization на held-out конфигурации: reward выше scratch при одинаковых бюджетах.
- Acceptance gate «научилась учиться» НЕ пройден: улучшение от fine-tuning неустойчиво; на длинном бюджете деградирует; survival не меняется; вода не используется; benchmark покрывает только узкое семейство синтетических survival-задач.
- Корректная формулировка: multi-task PPO pretraining дало переносимую инициализацию с лучшим reward, чем scratch в этом benchmark. Это ещё не доказательство надёжной быстрой адаптации/learning-to-learn.
- Следующий технический этап — аудит причин нулевого water_drunk и одинакового survival, проверка метрик/дизайна reward и adaptation curves, затем исправленный повторный benchmark. Не интегрировать checkpoint в сайт и не менять main/Production/live simulation.
- Все изменения остаются в `feature/core-evolution`; Main, Production и сайт не изменялись.


## Section 88 — 2026-12-22: аудит transfer benchmark выявил дефект водной навигации

### Проверка исходных результатов
- Распакован и проанализирован полный артефакт Run #24: `transfer_adaptation_summary.json` и три подробных `transfer_seed_*.json`; проверены все 60 evaluation episodes.
- Во всех 60 эпизодах `water_drunk=0`; средняя выживаемость идентична для всех методов на каждой held-out задаче (по задачам 164.0 / 151.6 / 121.4 / 114.8 steps). Значения соответствуют почти детерминированному пределу по росту жажды при полном отсутствии питья, поэтому survival в этой версии не показывает улучшения стратегии.
- Преимущество reward в основном связано с освоением питания относительно scratch; оно не является доказательством освоения полного survival loop.
- В `environment.py` обнаружена устаревшая жёсткая блокировка координат (15..16, 15..17), оставшаяся от исходного центрального водоёма. Она не следовала за `task_config.water_center`, тогда как новые задачи меняли положение водоёма.
- Дополнительная диагностическая проблема: отчёт не сохранял число попыток пить и расстояние до воды в конце эпизода, поэтому нельзя было отличить отсутствие попыток от неправильной навигации.

### Исправления в feature/core-evolution
- Commit `0d3a3461ba276f0a4145bce8f53534702df84b175439e26ae023ba5c18a05fe8`: движение теперь блокирует фактические клетки воды из `self._water_cells()`, а не фиксированные координаты центра карты.
- Commit `b287ac30d582f87f93f64ec6e098bd4b6a6a4236ccb68ac86a294c7899d0eade`: добавлены `water_attempts` и `water_distance` в episode info и метрики отчёта; добавлены тесты на динамическое положение водного препятствия, доступность старого центрального прохода и корректность взаимодействия с водой.
- Важно: эти изменения находятся только в `feature/core-evolution`; Main, Production и сайт не затронуты.

### Статус проверки исправлений
- Run #25 / ID `51130795637` проверяет commit с исправлением навигации; на момент записи job Environment tests ещё выполнялся на этапе setup Python.
- Run #26 / ID `51130819698` для следующего commit был отменён системой concurrency до выполнения job; поэтому новые диагностические тесты ещё не подтверждены.
- Исправленный transfer benchmark не запускался. Нельзя считать патч протестированным и нельзя делать выводы об улучшении поведения до успешных тестов и повторного полного benchmark.
- Следующий шаг: дождаться завершения Run #25, затем запустить актуальный commit с тестами и маркером `[meta-learn]`; обучение начнётся только после успешных тестов среды.


## 89. Продолжение transfer/fast-adaptation эксперимента — 2026-12-23

### Инструкция пользователя
Пользователь подтвердил порядок работ: продолжать эксперимент до получения доказательств, что система научилась учиться; только после прохождения этого критерия переходить к детальной разработке основной симуляции, поскольку текущая симуляция пока находится на ранней стадии и не должна усложняться до проверки способности к обучению.

### Проверка исправления навигации и телеметрии
- Run #25, ID `51130795637`, commit `0d3a3461ba276f0a4145bce8f53534702df84b175439e26ae023ba5c18a05fe8`: завершён успешно.
- Job `Environment tests`: success; шаги установки Python, установки зависимостей, `python -m unittest -v test_environment.py test_transfer.py` и Gymnasium environment checker завершились успешно.
- Важно: Run #25 проверял commit с исправлением привязки препятствия к фактическому положению воды, но не включал более позднюю телеметрию `water_attempts` / `water_distance`.
- Текущий HEAD ветки `feature/core-evolution`: `5f24ac2192490dd6dfa28bacaf95035f6a41bcbc7021288da4ef66dc1c487bc2`.
- Проверено на текущем HEAD: `environment.py` содержит инициализацию `water_attempts` в обоих местах сброса/инициализации, динамическое препятствие по `self._water_cells()`, счётчик попыток и дистанцию до воды; `test_transfer.py` содержит тесты препятствия и корректности попыток питья.
- Следующий шаг: запустить полный обновлённый benchmark с commit-триггером `[meta-learn]`, чтобы тесты проверили именно текущий HEAD, а обучение измерило навигацию/питьё вместе с прежними кривыми адаптации.
- До получения и анализа нового артефакта benchmark не считается повторённым и выводы о fast adaptation / learning-to-learn не меняются.
- Main, Production и основная браузерная симуляция не изменялись.


## 90. Run #28 — проверки прошли, benchmark ожидает runner — 2026-12-23

- Trigger commit: `fecdf000f7fbb75421db81bd5ac6a50293b4d92219a81e0fd5674247c1674369`, message `[meta-learn] rerun corrected water-aware transfer and adaptation benchmark`.
- Run #28: ID `51131691240`, URL https://github.com/zubod/neuroverse/actions/runs/51131691240.
- Run uses current `feature/core-evolution` HEAD; Main/Production untouched.
- Environment tests job ID `157903798075`: completed successfully. Confirmed steps: checkout SHA-256 branch, Python setup, dependency install, unit tests `test_environment.py test_transfer.py`, Gymnasium checker for default, meta-training and all held-out task configurations.
- Transfer and fast-adaptation benchmark job ID `157904696701`: queued after dependency success at last check; training not yet started/confirmed. No artifact yet.
- PPO single-run and replication jobs correctly skipped because this commit only carries `[meta-learn]`.
- No benchmark outcome is claimed until the three meta-training runs finish and the complete artifact is downloaded and inspected.
- Next: monitor Run #28, inspect full episode-level metrics (especially water attempts/distance/drinking, survival, return, and adaptation curves), then decide whether fixes or additional independent replication are needed.
- User reaffirmed gate: do not expand detailed main simulation until evidence shows repeatable learning-to-learn / faster adaptation. Current small synthetic environment remains a benchmark only, not the live simulation.


## 91. Run #28 завершён: water-aware transfer/adaptation результаты — 2026-12-23

- Run #28, ID `51131691240`, завершён с conclusion `success`; workflow status `completed`. URL: https://github.com/zubod/neuroverse/actions/runs/51131691240.
- Ветка запуска: `feature/core-evolution`; tested SHA `fecdf000f7fbb75421db81bd5ac6a50293b4d92219a81e0fd5674247c1674369`.
- Job `Environment tests`: success. Job `Transfer and fast-adaptation benchmark`: success. PPO single-run и independent-seed replication jobs: skipped ожидаемо по commit trigger.
- GitHub Actions artifact: ID `17578936372`, ZIP размером 2,115,690 bytes, SHA-256 `4741baed9399e3a2c9bcfa4396c17ec7023eb96d543cc57823d4cf4433dbeb80`; срок хранения до 2027-01-21T18:13:30Z. Архив скачан, SHA-256 локально совпал с GitHub digest, ZIP успешно распакован.
- Три независимых meta-checkpoint (seeds 101, 202, 303) обучены по 150,016 фактических timesteps каждый; для всех `checkpoint_reload_verified=true`. 4 held-out задачи; 5 evaluation episodes на задачу/состояние; бюджеты адаптации 0, 1,024, 5,120, 10,240 шагов.
- Средние по 12 seed-task группам (return / survival steps / water drunk): frozen meta-policy при 0 шагах: -1.108 / 145.2 / 1.22; meta-init после 1,024: -1.080 / 144.4 / 2.22; после 5,120: -0.928 / 153.0 / 6.70; после 10,240: -1.296 / 233.6 / 19.42. Scratch PPO: при 1,024: -2.176 / 138.0 / 0; при 5,120: -2.298 / 138.0 / 0; при 10,240: -1.888 / 138.0 / 0.
- Meta initialization превосходит scratch по mean return на всех измеренных бюджетах; однако уже frozen policy заметно лучше scratch при нулевом online-бюджете, что подтверждает перенос выученной политики, но само по себе не доказывает ускоренное обучение. Адаптация нестабильна по seed-task: например, при 10,240 шагов средний return meta-init ухудшается относительно frozen (из-за высокой неоднородности), а SD paired return delta составляет 1.04; SD paired survival delta — 285.3. Значительный рост среднего survival и питья на 10,240 шагах сопровождается большой дисперсией.
- Вывод: исправленная среда теперь фиксирует питьё и попытки питья; модель действительно выучила полезное поведение поиска/использования воды в ряде held-out условий, в отличие от scratch. Но acceptance gate для надёжного fast adaptation / learning-to-learn НЕ пройден: кривые неоднородны, перенос уже присутствует до адаптации, а прирост от дальнейшего fine-tuning нестабилен. Нельзя заявлять, что система научилась учиться.
- Следующий этап: разобрать per-task/per-seed разброс и нестабильность fine-tuning, затем скорректировать протокол/алгоритм и повторить с независимыми запусками; не интегрировать checkpoint в сайт и не расширять основную браузерную симуляцию до прохождения критерия.
- Main, Production и основная браузерная симуляция не изменялись.


## 92. ВАЖНО: архитектура поколений, родовых линий и наследования — 2026-12-23

### Подтверждение пользователя
Пользователь полностью согласился с предложенной архитектурой эволюции через поколения и попросил сохранить все предложения с пометкой «ВАЖНО». Дополнительно уточнил ключевое правило смены управляемого персонажа:

- После смерти текущего основного персонажа ИИ НЕ переселяется в уже существующего потомка.
- ИИ ожидает рождения нового потомка в одной из продолжающихся ветвей своей родовой линии.
- Управление передаётся только новорождённому персонажу, никогда — взрослому или уже существующему ребёнку.
- Если у исходного персонажа было несколько детей и род разделился на несколько ветвей, нужно оценить пригодных новорождённых в этих ветвях.
- Приоритет выбора: ветвь с лучшим эволюционным прогрессом и наиболее сильным/подходящим генетическим кодом новорождённого.
- Если различия между несколькими кандидатами/ветвями незначительны, выбрать того подходящего потомка, который родился первым.
- Кандидаты должны принадлежать именно к потомкам исходного персонажа по родовой линии; посторонние рождения не подходят.

### ВАЖНО: целевая архитектура (проектное решение, ещё не реализовано)

1. **Отдельная жизнь и отдельный агент.** Каждый персонаж имеет собственный генетический код, индивидуальную память, приобретённые навыки, состояние, возраст, здоровье, потребности и отношения. ИИ управляет только одним персонажем за раз. После смерти личная жизнь и индивидуальная память этого персонажа завершаются; полная личная память не копируется новорождённому.

2. **Ожидание рождения и выбор ветви.** После смерти активируется состояние ожидания следующего рождения (lineage birth-wait state). Система наблюдает только рождения среди допустимых потомков исходной родовой линии. Она не должна немедленно переключать управление на уже живущего ребёнка/потомка. При рождении оценивается кандидат и его ветвь:
   - генетические показатели новорождённого;
   - измеренный эволюционный прогресс его родовой ветви;
   - подтверждённые приобретённые способности/навыки, доступные через наследование и обучение;
   - надёжность этих оценок и достаточность данных.
   Сначала выбирается кандидат из объективно лучшей ветви/сочетания генетики и эволюционного прогресса. Если различие находится в заранее определённой зоне практической эквивалентности, решает время рождения: выигрывает первый родившийся подходящий потомок. Нельзя сравнивать ветви по случайным/непроверенным оценкам или подменять отсутствие данных выдуманным преимуществом. Нужны детерминированные правила разрешения ничьей и журнал выбора.

3. **Три независимых канала наследования.**
   - Генетика передаёт наследуемые предрасположенности и параметры способности учиться/адаптироваться, а не эпизодические воспоминания.
   - Родительское обучение передаёт навыки через наблюдение, демонстрацию, подражание, совместную практику и проверку самостоятельного выполнения.
   - Родовой/культурный архив хранит проверенные знания, способы действий, открытия, опасности и их происхождение/степень надёжности. Одиночное наблюдение не становится автоматически достоверным знанием рода; сведения должны подтверждаться повторным опытом или независимыми проверками.

4. **Генетика и эволюция.** Генетический код включает наследуемые параметры, например скорость обучения, память/удержание навыков, исследовательскую активность, адаптивность, распознавание опасности, устойчивость к стрессу и склонность к сотрудничеству. Потомок получает комбинацию генетики родителей с ограниченными мутациями. Наследуемые изменения должны оцениваться по результатам поколений; не допускать прямого копирования всей личности или памяти.

5. **Родители и детское развитие.** Родители обучают детей на практике: показывают безопасное получение ресурсов, поиск воды/пищи, распознавание опасностей, маршруты, укрытия и другие доступные навыки. Ребёнок наблюдает, пробует самостоятельно, получает обратную связь и может улучшить или отвергнуть неэффективную стратегию. Не выдавать ребёнку автоматически все знания родителя, если фактическое обучение не произошло.

6. **Продолжительность жизни и этапы.** Сделать жизненный цикл достаточно длинным для самостоятельного исследования, накопления опыта, рождения и воспитания потомства. Продолжительность зависит от здоровья, питания, среды и опасностей, а не только от фиксированного таймера. Этапы: рождение, детство, юность, взрослая жизнь, родительство, старость. Предусмотреть несколько детей и разветвлённые линии, чтобы род не зависел от единственного потомка.

7. **Непрерывность рода без непрерывности личной памяти.** Непрерывность развития обеспечивается генетикой, обучением от родителей и архивом рода, но не прямым переселением в уже существующее тело и не переносом всей памяти умершего. Для нового персонажа создаётся новая индивидуальная память/состояние обучения; ему доступны только разрешённые наследственные и культурные данные.

8. **Измерения и контрольные эксперименты.** Отслеживать число поколений до освоения навыка, скорость обучения потомков относительно родителей, сохранение/потерю навыков, новые открытия, выживаемость и адаптацию рода, качество генетических изменений и эффективность выбора ветви. Проводить ablation-контроли: без родительского обучения, без родового архива, без генетического улучшения, а также сравнения стратегий выбора потомка. Утверждать эволюционное улучшение только при воспроизводимых измеримых результатах.

### Предлагаемый порядок реализации
1. Сначала завершить доказательство переноса и ускоренного обучения на небольшом benchmark; acceptance gate «learning-to-learn» пока не пройден.
2. Создать изолированный прототип одной жизни с потребностями, обучением и смертью.
3. Добавить генетику, воспроизводство и несколько детей.
4. Реализовать ожидание рождения после смерти и детерминированный выбор новорождённого по эволюции ветви/генетике с правилом «при практически равных показателях — первый родившийся».
5. Добавить обучение от родителей и отдельный родовой архив.
6. Провести многопоколенные эксперименты и контрольные сравнения.
7. Только после подтверждения механизмов переносить их в основную симуляцию NEUROVERSE.

### Ограничения и статус
- Это ВАЖНОЕ утверждённое направление архитектуры и проектные предложения, но оно ещё не реализовано в коде.
- Текущий transfer/adaptation benchmark остаётся предварительным: Run #28 показал перенос полезной policy initialization, но критерий надёжного learning-to-learn не пройден.
- До прохождения acceptance gate не переходить к детальной разработке основной симуляции.
- Все будущие инженерные изменения — только в `feature/core-evolution`; не менять `main`, Production или исходные/recovery notebooks без отдельного разрешения.
- Продолжать поддерживать этот continuity log, перечитывать его перед существенным продолжением и фиксировать только проверенные результаты.

## Section 93 — 2026-12-23: разделение журнала симуляции и архива языковой модели

### Запрос пользователя
Пользователь попросил удалить из основного continuity log старые диалоги о разработке языковой модели, перенести их в отдельный текстовый документ, оставить в основном журнале историю начиная с работы над способностью «научиться учиться» и симуляцией, а также убрать ветки старых разработок языковой модели.

### Выполненная очистка документов
- Точный разделитель найден: `Section 74 — аудит готовности существующего CORE к обучению персонажа`.
- Все прежние записи до Section 74 сохранены без потери в `NEURO_CORE_LANGUAGE_MODEL_ARCHIVE.md`.
- Основной `NEURO_CORE_CHAT_CONTINUITY_LOG.md` теперь начинается с Section 74 и сохраняет последующие записи о симуляции, PPO, transfer/adaptation benchmark и утверждённой архитектуре поколений.
- Добавлена актуальная сводка текущего состояния: Run #28 успешно выполнен, но acceptance gate надёжного learning-to-learn не пройден.
- Исторические результаты и ограничения не переписывались и не повышались в статусе.

### Ветки Git
- На момент аудита обнаружена отдельная ветка `feature/neuro-core-n1`, по названию относящаяся к прежней LM/N1 разработке.
- В доступном GitHub-инструментарии текущего подключения нет операции удаления ветки; доступный просмотр refs работает только на чтение, а update-ref не удаляет refs. Поэтому ветка не удалялась и не заявляется как удалённая.
- Сравнение `feature/neuro-core-n1` с `feature/core-evolution` показало: ветка старше и отстаёт на 1 031 коммит, не содержит уникальных коммитов впереди текущей рабочей ветки (ahead_by=0). По истории это безопасный кандидат на удаление после архивного сохранения, но само удаление остаётся невыполненным из-за отсутствия операции DELETE ref в доступном подключении.
- Не удалять неоднозначные ветки вроде `agent/self-improvement` или `feature/core-meta-learning-recovery` без проверки их содержимого: они могут содержать полезные материалы по автономности/экспериментам.
- `main`, `feature/core-evolution`, backup и recovery ветки не изменялись.

### Проверка
- Проверка после записи выполнена чтением обоих файлов с GitHub: основной журнал начинается с Section 74, старый вводный раздел 1 отсутствует, Section 92 и результаты Run #28 сохранены; архив содержит прежнюю историю до Section 73 и завершающую запись исходного snapshot.
- Все операции выполняются только на `feature/core-evolution`; сайт и Production не затрагиваются.


## Section 94 — 2026-12-23: обязательное перечитывание и непрерывность журнала

### Запрос пользователя
Пользователь повторно подчеркнул, что записи в журнал непрерывного диалога обязательны, и попросил перечитать журнал для восстановления логики проекта.

### Восстановление контекста
- Перед продолжением заново прочитан актуальный `NEURO_CORE_CHAT_CONTINUITY_LOG.md` из GitHub-ветки `feature/core-evolution`; SHA прочитанного blob: `56dc593ff4abb968d678e247a816f1542dff45a6d34457a26f4cfd740656e1bf`.
- Перечитаны текущая сводка, правила ведения, Sections 74–93, включая подробные записи Sections 89–91 о Run #25 и Run #28, а также Section 92 с утверждённой архитектурой поколений и наследования.
- Логика текущего этапа восстановлена: сначала доказать надёжное learning-to-learn на небольшом изолированном benchmark; только после прохождения acceptance gate переходить к прототипу одной жизни и далее к генетике, родительскому обучению, культурному архиву и многопоколенным экспериментам.
- Run #28 подтвердил полезный перенос предварительно обученной policy на held-out задачи относительно scratch, но не доказал ускоренное и надёжное обучение: frozen policy уже имеет преимущество при нулевом online-бюджете, а fine-tuning нестабилен между seed/task. Acceptance gate остаётся НЕ пройденным.
- Следующий технический шаг без изменения объёма проекта: детально разобрать episode-level/per-task/per-seed результаты Run #28 и причины нестабильности адаптации, затем обоснованно скорректировать benchmark/алгоритм и повторить независимые проверки.

### Обязательные рабочие правила
- Перечитывать актуальный журнал перед каждым существенным продолжением работы, а не полагаться только на краткую память или недавние сообщения.
- После каждого существенного подтверждённого этапа дополнять этот же журнал датированной записью: запрос/решение, фактические изменения, проверка, commit SHA, CI/run ID и artifact/hash, если применимо.
- Не записывать предположение, план, постановку запуска или queued job как выполненный результат. Явно различать подтверждённое, ожидающее проверки и проектное решение.
- Все инженерные изменения по-прежнему выполнять только в `feature/core-evolution`; не менять `main`, Production, сайт и защищённые notebooks без отдельного разрешения.
- LM/SFT история остаётся в отдельном архиве и не возвращается в текущую рабочую повестку.

### Статус этой записи
- Это восстановление контекста и фиксация обязательного процесса; код, benchmark, сайт, Main и Production не изменялись.


## Section 95 — 2026-12-23: детальный разбор Run #28 и усиление диагностики адаптации

### Повторная проверка исходного артефакта
- Журнал перечитан перед продолжением; актуальная рабочая ветка — `feature/core-evolution`.
- Артефакт Run #28 (ID `17578936372`) повторно скачан. Локальный SHA-256 ZIP совпал с GitHub digest: `4741baed9399e3a2c9bcfa4396c17ec7023eb96d543cc57823d4cf4433dbeb80`. Архив успешно распакован; прочитаны сводный JSON и три полных seed-отчёта.
- В каждом отчёте 4 held-out задачи, 3 независимых training seed в совокупности, 5 evaluation episodes на каждую конфигурацию/состояние. Все 12 seed-task групп использованы для paired сравнения.

### Детальные результаты: meta-init относительно frozen policy
Количество групп, в которых адаптированная meta-policy получила лучший средний episode return, чем её собственная frozen-версия:
- 1,024 online steps: 4 из 12; при этом против scratch PPO — 12 из 12.
- 5,120 steps: 9 из 12; против scratch PPO — 12 из 12.
- 10,240 steps: 6 из 12; против scratch PPO — 9 из 12.
- При 0 steps meta-init совпадает с frozen policy по построению; её zero-shot преимущество над scratch не является результатом online-адаптации.
- Средний paired return delta meta-init minus frozen по четырём задачам (задачи 0–3): при 1,024 шагах +0.330 / -0.271 / +0.063 / -0.009; при 5,120 +0.356 / +0.014 / +0.136 / +0.214; при 10,240 -0.464 / -0.262 / +0.189 / -0.214. Это показывает неоднородность между задачами и ухудшение после длительной подстройки в трёх из четырёх held-out конфигураций.
- Яркий нестабильный случай: training seed 101, task 0, 10,240 steps — средняя выживаемость 1,204.6 steps при среднем return -3.937; SD выживаемости 724.4, SD return 2.856, среднее water_drunk 173.4. Долгая жизнь сама по себе не означает улучшения общей стратегии или reward.
- Вывод остаётся прежним: Run #28 демонстрирует transfer, но не надёжное learning-to-learn. Дополнительная адаптация не улучшает результат стабильно относительно frozen meta-policy.

### Аудит методики и проверяемые гипотезы
- Текущая политика — feed-forward PPO MLP [64,64] с 17 признаками и 10 действиями; online adaptation — PPO fine-tuning на held-out задаче с очищенным состоянием Adam optimizer.
- Параметры hunger/thirst rate меняются между задачами, но не представлены отдельными наблюдаемыми признаками. У агента нет recurrent state или явного контекстного механизма для накопления оценки скрытой динамики среды. Это возможная причина нестабильной адаптации, но пока гипотеза, а не доказанный корень проблемы.
- Прежний отчёт сохранял конечную дистанцию до воды, но не среднюю дистанцию, распределение действий, число неудачных попыток еды/питья, блокировки движения и разложение reward на компоненты. Из-за этого нельзя было объяснить некоторые эпизоды с высокой выживаемостью и плохим return.

### Изменения диагностики в feature/core-evolution
- `environment.py`: добавлены счётчики действий, неудачных попыток еды/питья и блокировок движения; средняя и конечная дистанция до воды; причина завершения эпизода; накопленные компоненты reward. Динамика мира и формула reward не менялись.
- `train_transfer.py`: episode-level отчёт теперь сохраняет эти диагностические поля; добавлено paired сравнение meta-init не только со scratch, но и с frozen meta-policy; protocol version повышена до 2.
- `test_environment.py`: добавлены проверки диагностических счётчиков, неудачной попытки еды, дистанции и согласованности накопленного reward.
- `.github/workflows/embodied-agent.yml`: для следующего полного benchmark число evaluation episodes увеличено с 5 до 20 на задачу/состояние.
- `TRANSFER_ADAPTATION_PROTOCOL.md`: уточнено, что fast adaptation нужно оценивать относительно frozen policy, а не только scratch; описаны новые диагностические метрики.

### Коммиты и статус CI
- Environment telemetry: `d23b65521c60d06b886e8e72f322ad0e64301b8a6fdffffd17a3e726c6874bd0`.
- Paired meta-vs-frozen metrics: `491a2fa3f69031ce8dfb5f830cada02007f6a63d6ec690739636affc839f6b11`.
- Diagnostic tests: `66c6a83427ed249aa1fa2149a945e8cb41338f567b1ee1db7e7d0fc8b477caff`.
- Workflow eval count: `419bf606a8b6b6685a3297609722b92ecb527cd79970ccb0358ddd1df1d8d011`.
- Protocol document: `b5bb0959c123c5bfcc7be34a54806c94862b9718bf424d30a974e16c8c81ad9c`.
- Обновление CI на момент последней проверки: в run `51143101490` (commit `d23b6552...`) job Environment tests завершился success, включая unit tests и Gymnasium checker; job Transfer and fast-adaptation benchmark выполнялся, но использует ранний commit до обновления `train_transfer.py`, тестов телеметрии и 20 evaluation episodes, поэтому не является проверкой полного нового протокола. Run `51143145123` для commit `b5bb0959...` ожидал runner и предназначен для проверки актуального кода/новых тестов; завершение ещё не подтверждено. Повторный полный benchmark по protocol v2 ещё не запускался. Несколько промежуточных Actions runs были отменены concurrency при последовательных push; они не считаются проверками.
- Следующий шаг: дождаться тестов актуального HEAD; затем отдельным commit с маркером `[meta-learn]` запустить полный benchmark с 20 evaluation episodes, тремя meta seeds и расширенной телеметрией. После этого сравнить adaptation с frozen и scratch, проверить распределения reward/action и стабильность по каждой задаче.

### Ограничения
- Все изменения сделаны только в `feature/core-evolution`.
- `main`, Production, сайт и исходные/recovery notebooks не изменялись.
- Не интегрировать checkpoint и не переходить к расширению основной симуляции до прохождения acceptance gate learning-to-learn.


### Важное уточнение терминологии и алгоритма
- Повторный аудит `train_transfer.py` показал, что текущий этап `train_meta_policy` вызывает один обычный `PPO.learn()` на среде, которая случайно выбирает задачи из набора 32 конфигураций. В коде нет внешнего meta-optimization loop (например, MAML/Reptile) и нет recurrent/RL² механизма, обучающего скрытое состояние по истории взаимодействий.
- Поэтому текущая модель корректно описывается как **multi-task PPO / domain-randomized policy initialization**, а не как доказанная meta-learning система. Слово «meta» в старом имени checkpoint не меняет фактический алгоритм.
- Следующий исследовательский этап после диагностической репликации должен сравнить текущий multitask PPO с настоящим механизмом learning-to-learn (первый кандидат — Reptile-style task-specific inner updates с outer meta-update либо recurrent RL²-подход). Выбор и реализация должны быть обоснованы тестами, одинаковыми held-out задачами и равными online-бюджетами.
- Это уточнение не обесценивает перенос, показанный Run #28; оно ограничивает вывод: пока доказан transfer из многозадачного предварительного обучения, а не мета-обучение.

## Section 96 — 2026-12-23: ВАЖНОЕ АРХИТЕКТУРНОЕ РЕШЕНИЕ — PPO + Reptile → единый NEURO CORE → развитие симуляции

> **ЭТО ОДНА ИЗ ГЛАВНЫХ ОПОРНЫХ ЗАПИСЕЙ ПРОЕКТА. При восстановлении контекста в будущих диалогах сначала прочитать этот раздел. Он фиксирует, ЧТО ИМЕННО МЫ СТРОИМ И В КАКОМ ПОРЯДКЕ.**

### Подтверждённое понимание цели пользователя
- NEURO CORE и ИИ не должны быть двумя независимыми системами, которые конкурируют за управление. Цель — **единый согласованный механизм**, основанный на нейронной сети и управляющей логике, который воспринимает состояние симуляции, выбирает цели и действия, управляет персонажем, оценивает последствия и использует опыт для обучения.
- **Персонаж — embodied-агент внутри симуляции**, которым управляет этот механизм. Он не отдельный чат-бот и не просто визуальный аватар. Его обучение должно происходить на собственных взаимодействиях с миром: наблюдение → решение → действие → последствие/reward → анализ → обновление поведения.
- Нейронная сеть — обучаемая вычислительная основа политики/представления состояния; управляющая часть NEURO CORE организует цикл восприятия, выбора целей/действий, обратной связи и безопасного выполнения. В рабочей архитектуре они образуют один механизм управления персонажем.
- PPO и Reptile рассматриваются как совместимые компоненты обучения, а не как два отдельных runtime-агента:
  - **PPO (Proximal Policy Optimization)** — алгоритм inner-loop обучения/адаптации политики действиям по опыту и reward на конкретной задаче.
  - **Reptile** — внешний meta-learning алгоритм: после task-specific PPO inner updates обновляет общую инициализацию так, чтобы политика могла быстрее адаптироваться к новым задачам.
  - Во время обычного управления персонажем Reptile не обязан принимать каждое действие или работать параллельно с PPO на каждом шаге. Его результат — мета-обученная инициализация/параметры, из которых персонаж быстро дообучает единую policy; runtime-решения принимает общая политика внутри NEURO CORE.
- Термин «объединить PPO и Reptile» означает реализовать и проверить **настоящий outer meta-update Reptile вокруг task-specific PPO inner training**, а не просто переименовать существующий multi-task PPO. Текущий Run #28 не является Reptile и не доказывает learning-to-learn.

### Утверждённая последовательность этапов — соблюдать порядок
1. **Экспериментально объединить PPO + настоящий Reptile в изолированном benchmark.**
   - Сначала закрыть/проверить уже начатую диагностическую ветку benchmark protocol v2, не смешивая её результаты с результатами Reptile.
   - Реализовать явный Reptile outer loop: выбор задач/эпизодов, task-specific PPO inner updates, вычисление meta-update общей инициализации, контроль мета-итераций и сохранение checkpoint/метрик.
   - Сравнивать на одинаковых train/held-out задачах, seed, архитектуре политики и online interaction budgets как минимум: scratch PPO, текущий multi-task/domain-randomized PPO baseline, Reptile+PPO meta-initialization; также frozen policy против её адаптированной версии.
   - Проверять не только zero-shot transfer или длительность выживания, но именно **скорость и качество обучения на новых задачах**: learning curves, paired return/reward deltas относительно frozen policy, success rate по seed/task, дисперсию, причины завершения, пищевое/водное поведение и устойчивость после адаптации.
   - Повторить независимые seed/запуски. Критерий прохождения: воспроизводимое преимущество Reptile+PPO в online adaptation над собственной frozen policy и сопоставимыми baseline при равном бюджете, без критической деградации/неприемлемой нестабильности на held-out задачах. Пороговые величины определить и зафиксировать в протоколе до финального acceptance run; не подгонять критерий после получения результатов.
   - До прохождения этого gate **не интегрировать checkpoint в браузерную симуляцию и не объявлять персонажа научившимся учиться**.
2. **После доказанного learning-to-learn интегрировать проверенный механизм в единую архитектуру NEURO CORE.**
   - Объединить обученную нейронную policy, управление/планирование NEURO CORE, интерфейс наблюдений и действий симуляции, память опыта, reward/оценку результата и контролируемый online adaptation в один контур.
   - NEURO CORE должен быть единственным согласованным управляющим механизмом персонажа; не оставлять конкурирующие независимые политики/ИИ, которые выдают несогласованные действия.
   - Интегрировать поэтапно через адаптер и тесты совместимости; сохранить baseline и возможность отката. Экспериментальный checkpoint не считать интегрированным до фактической проверки в симуляции.
3. **Только после интеграции и проверки единого управляющего механизма перейти к планомерным улучшениям самой симуляции.**
   - Улучшать наблюдаемость, сложность/разнообразие среды, ресурсы, препятствия, неизвестные ситуации и новые задачи так, чтобы проверять самостоятельное обучение и перенос, а не подменять их scripted поведением.
   - Изменения среды вводить контролируемо, с версионированием benchmark и regression tests, чтобы не разрушить сопоставимость результатов.
   - Дальнейшие поколения, наследование, родительское обучение и культурный архив развивать на базе уже проверенного механизма персонажа; архитектура поколений из Section 92 остаётся утверждённым будущим направлением, но пока не реализована.

### Ключевое различие, которое нельзя потерять
- **Сейчас:** мы доказываем способность персонажа учиться учиться через PPO + настоящий Reptile в отдельной экспериментальной среде.
- **Потом:** интегрируем прошедший проверку обучающий механизм в единый NEURO CORE, который управляет персонажем.
- **После этого:** расширяем и улучшаем саму симуляцию и проверяем механизм на более сложном мире/задачах.
- Не переставлять этапы местами и не выдавать перенос предварительно обученной политики за learning-to-learn.

### Ограничения разработки и ведения журнала
- Инженерные изменения — только в `feature/core-evolution`; не менять `main`, Production, сайт и исходные/recovery notebooks без отдельного разрешения.
- Старую LM/SFT-ветку не возобновлять: её история хранится отдельно в `NEURO_CORE_LANGUAGE_MODEL_ARCHIVE.md`.
- Перед существенной работой перечитывать этот журнал, особенно Sections 95 и 96.
- Фиксировать только подтверждённые результаты, тесты, run IDs, commit SHA и artifact hashes; проектные планы обозначать как планы. Не записывать обучение или интеграцию как выполненные до их реальной проверки.

### Источник решения
- Пользователь прямо подтвердил предложенную концепцию: PPO и Reptile совместно обучают способность персонажа учиться; после доказательства результата их механизм объединяется с NEURO CORE в единый механизм управления персонажем; дальнейшие улучшения симуляции начинаются после этой интеграции.
- Это архитектурное решение/план, не утверждение о уже реализованном Reptile, интеграции или прохождении acceptance gate.



## Section 97 — 2026-12-23: запуск диагностической репликации v2 и первая реализация Reptile + PPO

### Сначала — диагностическая база protocol v2
- В `experiments/embodied-agent/TRANSFER_ADAPTATION_PROTOCOL.md` добавлена запись запуска protocol v2: 20 evaluation episodes, 3 независимых seed (101/202/303), 4 held-out задачи, бюджеты 0/1,024/5,120/10,240. Это отдельная репликация существующего multi-task PPO baseline, не Reptile.
- Trigger commit: `5aaef0a3aa338ce4bd1212d60243314f53a0bd42d4b0ef96402eaa151cf535af`.
- GitHub Actions run #34: ID `51146875991`. Environment tests job `157956784691` завершился success (unit tests + Gymnasium checker); transfer benchmark job `157957642508` на момент записи in_progress. До получения артефакта и анализа baseline v2 не считать завершённым.

### Добавлена экспериментальная реализация Reptile outer loop вокруг PPO
- Новый файл `experiments/embodied-agent/train_reptile.py` реализует явный первый порядок Reptile: для каждой outer iteration несколько task-specific PPO learners стартуют с одной общей инициализации, обучаются на отдельных train tasks, после чего общая инициализация обновляется по среднему направлению `theta += epsilon * mean(phi_task - theta)`.
- Плановый объём на один seed: 16 outer iterations × 4 задачи × 2,048 inner steps = 131,072 environment interactions. Используются три независимых seed 101/202/303.
- Для сравнения скрипт также обучает multi-task PPO baseline с равным количеством pretraining interactions и на held-out задачах сравнивает Reptile frozen/adapted, multi-task PPO frozen/adapted и scratch PPO при одинаковых online budgets.
- Добавлен `test_reptile.py` для проверки математики outer update, неизменности исходной инициализации и валидации входов. В процессе ручной проверки обнаружено и исправлено неверное ожидаемое значение в unit test до запуска CI.
- Workflow `.github/workflows/embodied-agent.yml` расширен: unit tests включают `test_reptile.py`; отдельная job Reptile запускается только по commit message с маркером `[reptile]`, после environment tests, и сохраняет отдельный artifact. Сайт, main, Production и браузерная симуляция не менялись.

### Коммиты и проверка
- Protocol v2 trigger: `5aaef0a3aa338ce4bd1212d60243314f53a0bd42d4b0ef96402eaa151cf535af`.
- Reptile trainer: `20c120085edd6600720a9c0617d1313b43a55b27031134c5298206c77997bde9`.
- Reptile unit tests: `8414c41cc091626b031a9120057f38ee05d1e6326fbe8a66a4941975eca3d78c`.
- Workflow integration: `aedfc2350c6dc1f5f82c511b8c12265cc78a1dd099655ba254821dbf201f9bd5`.
- Unit-test correction: `ccf9fb7321af5efd8ff1f6e758e1c0c16e95dfb28ef9ced27f3c4d1f61afe8df`.
- Latest trainer refinement (paired comparison includes adapted multi-task PPO): `19f1a23fcce4bdd94aef41504dd8f118677a76ee0ecefd43e1f58a063a4ee930`.
- GitHub Actions run #39 ID `51147096283` создан для последнего Reptile commit; на момент записи pending, jobs ещё не появились. Reptile implementation и её тесты **не считать прошедшими CI**, пока job Environment tests не завершится success.

### Следующий порядок действий
1. Дождаться завершения run #34 и скачать/проверить artifact protocol v2; проанализировать paired meta-vs-frozen, метрики по каждой задаче и seed.
2. После этого проверить run #39 (environment tests и Reptile benchmark), устранить все ошибки до анализа результатов.
3. Проверить Reptile результаты относительно frozen Reptile, адаптированного и frozen multi-task PPO, и scratch PPO; не принимать gate по одному агрегату.
4. Если результаты неубедительны — менять метод/протокол и повторять. Не интегрировать checkpoint в NEURO CORE и не расширять основную симуляцию до воспроизводимого прохождения acceptance gate.

### Статус
- Reptile+PPO код добавлен на `feature/core-evolution`, но CI и экспериментальные результаты пока pending.
- Learning-to-learn не доказано. Никакие checkpoint не интегрированы в браузерную симуляцию.
- `main`, Production, сайт и исходные/recovery notebooks не изменялись.



## Section 98 — 2026-12-23: завершён diagnostic protocol v2; Reptile CI выполняется

### Run #34 — baseline protocol v2: подтверждённое завершение
- GitHub Actions run #34 ID `51146875991`, trigger commit `5aaef0a3aa338ce4bd1212d60243314f53a0bd42d4b0ef96402eaa151cf535af`, branch `feature/core-evolution`; run завершился `completed / success`.
- Environment tests job `157956784691`: success. Transfer benchmark job `157957642508`: обучение завершилось, artifact upload завершился; run overall success.
- Artifact ID `17583424824`, размер 2,524,987 bytes, GitHub digest и локально рассчитанный SHA-256 совпали: `579f0d4194a6bd0eead3dcdb18d067ee8e0d818ff7fb54e710501210f143a640`. ZIP успешно распакован; присутствуют summary, три seed reports, три meta checkpoints и 12 adapted checkpoints.
- Протокол: 20 evaluation episodes, 3 training seeds (101/202/303), 4 held-out задачи, adaptation budgets 0/1,024/5,120/10,240. Это диагностическая репликация multi-task PPO, не Reptile.
- Aggregate mean episode return (12 seed-task groups):
  - Frozen multi-task PPO / 0 steps: `-1.214`.
  - Adapted multi-task PPO / 1,024: `-1.130`; paired delta vs frozen `+0.084`, SD `0.372`, positive groups 7/12.
  - Adapted / 5,120: `-1.103`; paired delta `+0.111`, SD `0.482`, positive groups 8/12.
  - Adapted / 10,240: `-1.414`; paired delta `-0.200`, SD `0.740`, positive groups 6/12.
  - Scratch PPO: `-2.395` at 0; `-2.190` at 1,024; `-2.305` at 5,120; `-1.916` at 10,240.
- Meta-initialized policy remains substantially better than scratch at all measured budgets, but the advantage is already present at zero online steps. Adaptation is only weakly positive at 1,024/5,120 and heterogeneous; by 10,240 mean return is worse than frozen. Survival rises at 10,240 (mean 231.0 vs frozen 145.5), but mean return falls and dispersion rises; survival alone is not an acceptance metric.
- Conclusion: protocol v2 baseline replication is complete and consistent with prior Run #28 diagnosis. It demonstrates multi-task transfer, not genuine learning-to-learn. Acceptance gate remains NOT PASSED.

### Run #39 — настоящий Reptile + PPO: CI still in progress
- GitHub Actions run #39 ID `51147096283`, head commit `19f1a23fcce4bdd94aef41504dd8f118677a76ee0ecefd43e1f58a063a4ee930`, branch `feature/core-evolution`.
- At latest check run status `in_progress`; Environment tests job `157962125409` was installing dependencies. Checkout and Python setup succeeded; unit tests and Gymnasium checker had not yet started. Reptile training job is downstream of Environment tests and has not started.
- No Reptile artifact/results are available yet. Do not mark the trainer/tests as CI-passed and do not infer benchmark completion.
- Run #39 is for the Reptile trainer refinement comparing against both frozen and adapted multi-task PPO; do not confuse it with Run #34 baseline.

### Next actions
1. Continue monitoring Run #39. Confirm Environment tests (including `test_reptile.py`) pass before considering Reptile benchmark execution valid.
2. If CI passes, inspect the Reptile job and artifact, verify ZIP digest, extract all reports and analyze per-seed/per-task paired return curves against frozen Reptile, frozen/adapted multi-task PPO and scratch PPO.
3. If CI fails, inspect the failing step/log and fix only on `feature/core-evolution`, then rerun.
4. Keep acceptance gate closed unless Reptile shows reproducible improvement over its own frozen initialization and appropriate PPO baselines across independent seeds and held-out tasks, without unacceptable instability.

### Ограничения
- Изменения в этой записи относятся только к журналу на `feature/core-evolution`.
- `main`, Production, сайт и браузерная симуляция не изменялись; ни один checkpoint не интегрирован.


## Section 99 — 2026-12-23: Run #39 Reptile + PPO завершён; acceptance gate не пройден

### CI и артефакт — подтверждённое завершение
- GitHub Actions Run #39 ID `51147096283`, URL https://github.com/zubod/neuroverse/actions/runs/51147096283, branch `feature/core-evolution`, tested commit `19f1a23fcce4bdd94aef41504dd8f118677a76ee0ecefd43e1f58a063a4ee930`.
- Run завершился `completed / success`.
- Environment tests job `157962125409`: success; зависимости установлены, unit tests (включая `test_reptile.py`) и Gymnasium checker завершились успешно.
- Reptile outer-loop job `157962858083`: success; обучение Reptile + PPO и upload артефакта завершились успешно.
- Artifact ID `17585797518`, размер 4,532,422 bytes; локально скачанный ZIP проверен, SHA-256 совпадает с GitHub digest: `3ec143a8aa035dc3c60b60885e20895d039aff7cc3e9e3951d75a426c152e315`. ZIP распакован, содержит 34 файла: summary, три seed reports, три Reptile checkpoints, три multi-task PPO checkpoints и 24 task-adapted checkpoints.
- Эксперимент: 16 outer iterations × 4 task learners × 2,048 inner steps = 131,072 pretraining interactions на каждый seed; seeds 101/202/303; 20 eval episodes; 4 held-out задачи; online budgets 0/1,024/5,120/10,240. Равный pretraining budget у Reptile и multi-task PPO baseline.

### Результаты — aggregate по 12 seed-task группам
- Frozen Reptile: mean episode return `-2.068`, survival `140.11`, food `0`, water `0`, water attempts `0`.
- Reptile adapted:
  - 1,024 steps: return `-2.088`; paired delta к собственной frozen Reptile `-0.021` (6 групп улучшились, 4 ухудшились, 2 без изменения).
  - 5,120: return `-2.015`; paired delta к frozen `+0.052` (7/12 групп улучшились).
  - 10,240: return `-1.864`; paired delta к frozen `+0.204` (11/12 групп улучшились).
  - Однако на всех бюджетах Reptile не выполнил ни одного drink/water attempt; среднее выживание осталось `140.11`. Улучшение reward на длинном бюджете не преобразовалось в более жизнеспособное поведение.
- Frozen multi-task PPO: return `-1.150`, survival `146.85`, food `4.31`, water `0.263`, water attempts `18.31`.
- Adapted multi-task PPO: return `-1.295` / `-1.303` / `-1.218` при бюджетах 1,024 / 5,120 / 10,240; на 10,240 survival `198.88`, water drunk `19.18`.
- Reptile adapted против frozen multi-task PPO: paired return delta `-0.938` / `-0.865` / `-0.714` при 1,024 / 5,120 / 10,240; Reptile проиграл во всех 12 группах на каждом бюджете.
- Reptile adapted против adapted multi-task PPO при 10,240: paired return delta `-0.646`, положительных групп 2/12, отрицательных 10/12.
- Reptile против scratch PPO: почти одинаково при 1,024 (`-0.025`) и 5,120 (`+0.002`); при 10,240 Reptile выше на `+0.221` (8/12 положительных групп). Это не компенсирует сильное отставание от multi-task PPO.

### Вывод и решение
- Run #39 подтверждает, что Reptile outer-loop код проходит CI и полностью выполняется, но **экспериментальный acceptance gate НЕ ПРОЙДЕН**.
- Наблюдается некоторое улучшение episode return Reptile после 10,240 online steps относительно собственной frozen инициализации, однако оно не сопровождается ростом survival или освоением воды; multi-task PPO существенно лучше и по return, и по полезным действиям.
- Следовательно, Run #39 не доказывает надёжное learning-to-learn и не даёт основания интегрировать Reptile checkpoint в NEURO CORE или менять браузерную симуляцию.
- Следующий этап — аудит Reptile inner/outer-loop, распределения train tasks и held-out геометрии, и диагностик действий. Проверить, почему Reptile инициализация схлопывается к преимущественно движению и не осваивает воду, тогда как multi-task PPO учится этому. Затем исправить протокол/обучение на feature branch и провести новую независимую проверку с заранее зафиксированным acceptance gate.
- `main`, Production, сайт и браузерная симуляция не изменялись; ни один checkpoint не интегрирован.

## Section 100 — 2026-12-23: аудит доступа Reptile к воде и сверка с прежним дефектом

### Что было раньше — Section 88 и 89
- В Run #24 все 60 evaluation episodes имели water_drunk=0. В Section 88 был найден реальный дефект среды: движение блокировало старые фиксированные координаты (15..16, 15..17), а не клетки фактического водоёма task_config.water_center. При смещённых водоёмах это могло перекрывать неверные клетки и нарушать навигацию.
- Исправление: commit 0d3a3461ba276f0a4145bce8f53534702df84b175439e26ae023ba5c18a05fe8 — блокировать self._water_cells(); commit b287ac30d582f87f93f64ec6e098bd4b6a6a4236ccb68ac86a294c7899d0eade — добавить water attempts/distance и тесты.
- Section 89 фиксирует успешный Run #25 (51130795637): Environment tests и Gymnasium checker прошли. Позднее исправленный benchmark Run #28 показал, что некоторые PPO политики действительно находят воду и пьют; следовательно, старый дефект навигации был устранён в экспериментальной среде.

### Проверка точного кода, использованного Run #39
- Run #39 тестировал commit 19f1a23fcce4bdd94aef41504dd8f118677a76ee0ecefd43e1f58a063a4ee930.
- В этом commit environment.py использует динамические клетки воды из self._water_cells() для блокировки движения; _water_cells() вычисляет их из текущего task_config["water_center"]. Действие питья успешно, когда персонаж находится на Manhattan distance <= 1 от одной из водных клеток.
- Наблюдение содержит относительный вектор к ближайшей воде и расстояние до неё. train_reptile.py создаёт task-specific PPO learners через тот же make_env(task_config=task), что и benchmark.
- Unit test test_agent_can_drink_from_adjacent_tile проверяет успешное питьё с соседней клетки; дополнительные тесты проверяют динамическое водное препятствие и диагностические счётчики. В Run #39 Environment tests, включая тесты среды и Reptile, завершились success.
- Геометрическая проверка карты 32×32 для всех четырёх центров воды (8,8), (23,23), (8,23), (23,8) подтвердила, что при блокировке шести клеток водоёма вся остальная карта остаётся связной и у каждого водоёма есть 10 соседних drinkable-клеток, достижимых перемещением. Это проверка геометрии, не замена runtime-тесту агента.

### Что фактически произошло в Reptile Run #39
- По всем 12 seed-task группам и всем Reptile checkpoint/budget значения water_attempts=0, drink_actions=0, water_drunk=0; среднее выживание не меняется с бюджетом и остаётся 140.11 steps.
- Frozen Reptile: средняя дистанция до воды 26.61, конечная 27.53; blocked moves 120.72 на эпизод.
- Reptile adapted: mean water distance 22.01 / 28.59 / 21.19 при 1,024 / 5,120 / 10,240 шагах; blocked moves 99.77 / 91.37 / 16.97; при этом drinking actions и water attempts остаются нулевыми.
- Для сравнения frozen multi-task PPO на тех же held-out задачах: water attempts 18.31, water drunk 0.26, mean water distance 12.77; после адаптации на 10,240 шагов: water attempts 50.41, water drunk 19.18, mean water distance 11.76, survival 198.88.
- Значит, вода физически доступна в этой версии среды и исправление старой фиксированной блокировки присутствует в Run #39. Reptile policy сама не выбирает действие пить и обычно не приближается к воде. Это поведенческий провал/неспособность переноса на held-out расположения, а не подтверждённое повторение прежнего дефекта карты.
- Возможный фактор для дальнейшей проверки: все meta-training water centers расположены только диагонально — (8,8) и (23,23), тогда как held-out centers — (8,23) и (23,8). Это может выявлять слабую пространственную генерализацию Reptile, но пока является гипотезой, не установленной причиной.

### Вывод и следующий шаг
- Run #39 нельзя трактовать как доказательство отсутствия физического доступа к воде: текущая среда предоставляет достижимые drinkable клетки, а PPO baseline подтверждает фактическое питьё на тех же held-out задачах.
- В то же время отсутствие даже одной попытки пить у Reptile — серьёзный результат, и предыдущий Section 99 следует читать именно как провал поведения Reptile, а не как доказательство неисправности воды в среде.
- Следующий аудит: проверить task distribution/held-out geometry, outer-loop parameter averaging, обучение и reward/observation signal, а также episode-level trajectories для Reptile; добавить regression-тесты, проверяющие достижимость водоёма из spawn positions и корректность маршрутов. Не менять benchmark dynamics и не интегрировать checkpoint до выяснения причины.
- Запись основана на Section 88–91, исходниках commit Run #39 и полном summary JSON Run #39. Все изменения — только этот журнал в feature/core-evolution; main, Production и браузерная симуляция не менялись.


## Section 101 — 2026-12-23: пошаговая диагностика траекторий Reptile Run #39

### Выполнение диагностики — подтверждено
- Диагностический workflow Run #44 ID `51157318402`, URL https://github.com/zubod/neuroverse/actions/runs/51157318402, завершился `completed / success` на commit `c16bf81ff4682f4e982008779f26a7e7820462bf46c0128c0e01c41de8751cc0` в `feature/core-evolution`.
- Environment tests job `157993153213`: success; установка зависимостей, unit tests и Gymnasium checker прошли.
- Диагностический job `157994373336`: success; Run #39 checkpoint artifact скачан, frozen Reptile и frozen multi-task PPO прослежены на train и held-out геометриях, JSON artifact загружен.
- Diagnostic artifact ID `17589316978`, размер 3,518,578 bytes, GitHub SHA-256 `2a938ed9382d0bc02c7457a1177e83eaee60386c88c1ef38696e948781f78098`. Архив содержит `run39_policy_trajectory_diagnostics.json` (27,416,980 bytes). Источник checkpoint-ов — неизменяемый Run #39 artifact ID `17585797518`.
- Диагностика включает 6 конфигураций задач (2 meta-train и 4 held-out/difficulty variants), 3 seeds и 5 episode seeds на модель/задачу: 90 эпизодов для Reptile frozen и 90 для multi-task PPO frozen. Каждый trace содержит координаты до/после действия, action, вероятности, thirst, water distance, attempts, drunk и reward.

### Непосредственно подтверждённое поведение Reptile
- По 90 эпизодам и 14,424 шагам Reptile выбрал действие 5 ровно 9,607 раз (66.61%), действие 7 — 4,808 раз (33.33%), действие 2 — 9 раз (0.06%). Другие действия, включая eat (8) и drink (9), не выбирались ни разу.
- В `environment.py` MOVE_VECTORS задаёт действию 5 вектор `(-1, +1)`, действию 7 — `(+1, +1)`: оба движения направлены вниз по оси y, к нижней границе карты. При достижении границы выбранное движение перестаёт менять координаты и учитывается как blocked move.
- В 86 из 90 эпизодов (95.6%) trace показывает достижение нижней границы y=31; средний первый момент достижения среди этих эпизодов — шаг 17.02. Reptile суммарно набрал 12,649 blocked moves; финальные позиции обычно находятся в нижних углах карты.
- Во всех 90 эпизодах water attempts = 0 и water drunk = 0. Средняя дистанция до воды по episode means — 27.68 клетки; средняя финальная дистанция — 28.73. 84 эпизода завершились по thirst, 6 — по hunger.
- Следовательно, прежняя гипотеза о перекосе действий 5/7 подтверждена trace-данными. Более точное описание: политика схлопнулась в почти исключительно два диагональных движения вниз, достигает нижней границы и продолжает повторять заблокированные действия; это объясняет отсутствие попыток пить и удаление от ряда водных центров. Это поведенческий/action-collapse дефект политики, не признак физической недоступности воды.

### Сравнение с frozen multi-task PPO на тех же trace-наборах
- PPO сделал 15,247 шагов: распределение охватывает все направления и действия взаимодействия; drink action (9) выбран 2,447 раз, water drunk = 345, water attempts = 2,447.
- Средняя дистанция до воды — 11.15 клетки, финальная — 10.84; blocked moves — 3,388 против 12,649 у Reptile.
- На отдельных самых сложных held-out задачах PPO также не всегда успешно пьёт: попытки есть, но успешное питьё может быть нулевым. Это отдельная трудность обобщения/сложности задач, не отменяющая того, что среда допускает питьё и PPO умеет выбирать соответствующее действие в других конфигурациях.

### Вывод и следующий шаг
- Причина нулевых попыток Reptile локализована на уровне политики: экстремальный action collapse в действия 5/7, однонаправленное движение вниз, упор в границу и отсутствие выбора eat/drink. Предыдущую гипотезу о том, что Reptile преимущественно выбирает движения вниз, следует считать подтверждённой.
- Это ещё не устанавливает, какой компонент обучения породил collapse (task distribution, PPO inner updates, Reptile outer averaging, reward scale/credit assignment или взаимодействие этих факторов). Не следует делать вывод о единственной причине без контролируемых ablations.
- Следующий безопасный этап — аудит logits/action probabilities и Reptile inner/outer-loop, затем минимальные изолированные ablations и тесты на разнообразие действий/реакцию на рост thirst. Сначала диагностировать и сравнить на feature branch; не менять динамику среды только ради метрик и не интегрировать checkpoint.
- `main`, Production, сайт и браузерная симуляция не изменялись; ни один checkpoint не интегрирован.


## Section 102 — 2026-12-23: аудит вероятностей политики и детерминированного выбора

### Повторный анализ Run #44 trace artifact
- Повторно вычислены статистики непосредственно из run39_policy_trajectory_diagnostics.json (artifact Run #44 ID 17589316978), без изменения checkpoint-ов.
- Frozen Reptile: 14,424 наблюдения. Средние вероятности действий [0.1026, 0.0928, 0.0985, 0.1012, 0.0999, 0.1176, 0.1044, 0.1136, 0.1039, 0.0655]; средняя categorical entropy 2.29075 nat при максимуме ln(10)=2.30259 для равномерного распределения.
- Argmax выбранных действий: action 5 — 9,607 раз; action 7 — 4,808; action 2 — 9; прочие действия — 0. Таким образом, предыдущая формулировка «политика схлопнулась» нуждается в уточнении: схлопнулся результат deterministic argmax, но распределение вероятностей само по себе почти равномерное и высокоэнтропийное, а не сконцентрированное на одном действии.
- Средняя вероятность drink (action 9) по первым шагам эпизодов — 0.0690, по последним — 0.0712; простая агрегированная статистика не показывает сильного изменения. Для корректного вывода о чувствительности к жажде требуется контролируемый probe при одинаковом состоянии и разных уровнях thirst.
- Frozen multi-task PPO на том же наборе: средняя entropy 1.6000 nat; средняя вероятность drink на первых шагах 0.1024, на последних 0.1627. Это описательное сравнение двух frozen checkpoint families; оно не изолирует единственную причину различий.

### Интерпретация
- Reptile deterministic evaluation выбирает единственный argmax при каждом наблюдении. При почти равномерном распределении очень малый перевес одного действия превращается в повторяемую траекторию. Поэтому прежнее описание исключительно как «нейросеть уверенно предпочитает движение вниз» было чрезмерно сильным.
- Более точный текущий диагноз: Reptile checkpoint имеет слабодифференцированное высокоэнтропийное распределение действий; deterministic argmax превращает небольшой систематический перевес действий 5/7 в устойчивое движение к нижней границе. Необходимо сравнить со stochastic sampling и проверить, меняются ли вероятности питья при контролируемом росте жажды и близости к воде.
- Математическая формула outer update в коде соответствует theta <- theta + epsilon * mean(phi_i - theta); существующие unit tests проверяют направление/величину update и неизменность исходного состояния. Это подтверждает реализацию формулы на тестовых тензорах, но не доказывает, что averaging нескольких независимо обученных PPO policies даёт полезную инициализацию.

### Добавленная диагностическая проверка
- Добавлен experiments/embodied-agent/diagnose_run39_inference_modes.py (commit b3733bcb5e1d42536efd864322282f9cdf282b2feaf288edf5859797024f907e): сравнение deterministic argmax и stochastic categorical sampling на неизменяемых Run #39 checkpoints; шесть задач, три seeds, пять episode seeds, плюс контролируемые probes при thirst 15/40/70/95 рядом с водой и в удалённой позиции.
- Workflow .github/workflows/embodied-agent.yml расширен отдельной job reptile-inference-ablation (commit 8107194dea8ec76f40b9d22ef657ae66104c07e95082d55bd97928b0a8e91a46). Он повторно скачивает только исходный Run #39 artifact ID 17585797518, не обучает и не перезаписывает модели.
- Trigger commit 0c758667a5bb6909314406158b3a9413749c34f687c541071e394735e40ccff4; GitHub Actions run #47 ID 51160113005, URL https://github.com/zubod/neuroverse/actions/runs/51160113005. На момент записи run создан, но находится в pending, jobs ещё не опубликованы; результат stochastic comparison и thirst probes не получен.
- Все изменения только в feature/core-evolution. main, Production, сайт и браузерная симуляция не менялись; checkpoint-ы не изменялись и не интегрировались.

### Следующий шаг
- Дождаться Run #47 и изучить stochastic-vs-deterministic результаты и controlled thirst probes.
- После этого решить, нужен ли Reptile-specific training ablation: entropy coefficient / task sampling / outer-step size. Не менять обучение до проверки inference mode и controlled probes; не менять reward/environment transitions и не интегрировать checkpoint.


## Section 103 — 2026-12-23: результаты deterministic/stochastic inference ablation Run #47

### Выполнение — подтверждено
- GitHub Actions Run #47 ID `51160113005`, commit `0c758667a5bb6909314406158b3a9413749c34f687c541071e394735e40ccff4`, ветка `feature/core-evolution`: `completed / success`.
- Environment tests job `158003550611`: success; unit tests и Gymnasium checker прошли.
- Compare deterministic and stochastic Reptile inference job `158004640046`: success; исходный Run #39 artifact скачан, сравнение выполнено, отчёт загружен.
- Результирующий artifact ID `17590496585`, размер 58,267 bytes, GitHub digest SHA-256 `c04f0465e8b3446486b529cdb6578fb151853d1864f3c83b2f7040090b3bedf1`. JSON: `run39_deterministic_vs_stochastic.json`. Источник checkpoint-ов — неизменяемый Run #39 artifact ID `17585797518`.
- Диагностика охватывает 6 task configurations × 3 seeds × 5 episode seeds = 90 эпизодов на каждую модель и inference mode для frozen Reptile и frozen multi-task PPO. Дополнительно выполнены controlled probes на thirst 15/40/70/95, near-water и far-corner позициях.

### Главные результаты — агрегат по 90 эпизодам на модель/режим
- Reptile deterministic: survival 159.53 steps; water attempts 0; water drunk 0; mean water distance 27.68; blocked moves 139.06 на эпизод.
- Reptile stochastic: survival 163.13; water attempts 9.70; water drunk 0.078 на эпизод (всего 7 успешных питьёв на 90 эпизодов); mean water distance 19.19; blocked moves 2.77. Случайная выборка снимает искусственное повторение одного argmax-действия и заметно уменьшает упор в границы, но почти не приводит к успешному питью и не обеспечивает выживание.
- Multi-task PPO deterministic: survival 170.26; water attempts 23.08; water drunk 3.12 на эпизод (281 всего); mean water distance 12.56.
- Multi-task PPO stochastic: survival 272.06; water attempts 13.40; water drunk 3.56 на эпизод (320 всего); mean water distance 15.91. Сравнение подтверждает, что stochastic sampling само по себе не является универсальным улучшением: результат зависит от выученного распределения действий.

### Controlled thirst / proximity probes
- Reptile P(drink): near water 0.0699 / 0.0701 / 0.0708 / 0.0719 при thirst 15 / 40 / 70 / 95; far corner 0.0712 / 0.0715 / 0.0723 / 0.0735. Вероятность почти не реагирует ни на рост жажды, ни на близость воды.
- Multi-task PPO P(drink): near water 0.1847 / 0.2214 / 0.2683 / 0.2948; far corner 0.0985 / 0.1146 / 0.1559 / 0.2171. На этих controlled probes PPO демонстрирует выраженную реакцию на состояние и положение, хотя величина реакции меняется между task/seed.
- Следовательно, проблема Reptile не сводится к deterministic argmax. Argmax усиливал однообразие траекторий, но stochastic sampling выявил более глубокий недостаток: frozen Reptile policy почти не кодирует зависимость питья от thirst и water proximity.

### Решение / следующий этап
- Не менять reward, переходы среды и benchmark dynamics ради улучшения показателей; не интегрировать Reptile checkpoint.
- Следующий эксперимент — контролируемые training ablations, изолирующие происхождение слабой state sensitivity: сначала проверить корректность/масштабирование входных признаков и градиентный сигнал для thirst/water, затем сравнить task-adapted policies с Reptile outer initialization и измерить изменения logits/entropy. Отдельно проверять несколько seeds и те же frozen evaluation tasks.
- Успешный CI и inference diagnostic не являются доказательством learning-to-learn. Reptile acceptance gate по-прежнему не пройден.
- Все изменения и диагностика относятся только к `feature/core-evolution`; `main`, Production, сайт и браузерная симуляция не менялись. Checkpoint-ы не изменялись и не интегрировались.


## Section 104 — 2026-12-23: результаты диагностики state sensitivity и Reptile outer update Run #50

### Выполнение — подтверждено
- GitHub Actions Run #50 ID `51161770326`, URL https://github.com/zubod/neuroverse/actions/runs/51161770326, branch `feature/core-evolution`, commit `32a7d5bc3e6fe4d8bf473c209705459541ed00751595c90a894eeab666348edd`: `completed / success`.
- Environment tests job `158009434161`: success; dependency installation, unit tests и Gymnasium checker прошли.
- Reptile feature sensitivity and outer-update ablation job `158010276959`: success; CPU dependencies установлены, immutable Run #39 checkpoint artifact скачан, feature gradients/task adaptations/outer update измерены, отчёт загружен.
- Result artifact ID `17591995285`, размер 41,184 bytes, GitHub digest SHA-256 `cabcb35100e2d210e04eb2783b6baf87c44fa0f5ffd83f320a78fe7c2a0eac71`. ZIP содержит `reptile_state_sensitivity.json` (189,120 bytes).
- Источник checkpoint-ов: неизменяемый Run #39 artifact ID `17585797518`; отчёт явно фиксирует `source_checkpoints_immutable=true`.
- Три seeds (101/202/303); четыре meta-train task configurations (два water centers (8,8)/(23,23), два уровня сложности); 2,048 inner PPO steps на каждую задачу; fresh optimizer для каждой адаптации; Reptile outer meta-step size 0.1. Четыре adapted policies усреднялись в outer update. Изменения среды/reward не вносились.

### Проверенные результаты
- Observation order содержит 17 признаков: hunger, thirst, energy, x, y, age, plant_dx/dy/distance/biomass, water_dx/dy/distance, local_plant_density, last_action_success, plant_toxicity, tolerance.
- Средние L2-нормы столбцов первого policy layer по 17 входным признакам лежат в узком диапазоне примерно 1.41–1.46. Это не показывает очевидного обнуления/сильного подавления отдельных входных каналов на уровне первого слоя; однако само по себе не доказывает корректность всех распределений и семантики признаков.
- В исходной Reptile policy средняя абсолютная локальная производная log P(drink) по thirst — 0.02225; по water_distance — 0.02716; по water_dx — 0.01467; по water_dy — 0.01192. Thirst/water признаки не полностью игнорируются градиентом, но локальный сигнал слабее ряда других признаков (например, last_action_success 0.10809 и plant_distance 0.08493).
- Средняя вероятность drink в исходной политике по probes thirst 15/40/70/95: near-water 0.07008/0.07026/0.07114/0.07237; far-corner 0.07020/0.07046/0.07135/0.07252. Разницы между близкой и дальней позицией практически нет.
- После task-specific adaptation средняя абсолютная производная по thirst выросла до 0.05232 (примерно в 2.35 раза от исходной), water_distance — до 0.07303. Это показывает, что inner PPO updates меняют чувствительность к состоянию, но не гарантируют полезного выбора питья.
- При этом средняя P(drink) адаптированных политик по четырём задачам оставалась низкой: около 3.8–5.3% рядом с водой и 4.7–5.4% в дальней позиции. В среднем рост thirst повышал P(drink) лишь умеренно; надёжного near-water преимущества в общем случае не появилось, а направление разницы зависело от задачи/seed.
- После Reptile outer update средняя абсолютная производная по thirst стала 0.02453, water_distance 0.02969, water_dx 0.01531, water_dy 0.01197 — небольшое увеличение относительно исходной, а не ослабление градиента. Но средняя P(drink) снизилась: near-water 0.06862, far-corner 0.06882. По thirst 15/40/70/95: near-water 0.06766/0.06787/0.06882/0.07014; far-corner 0.06782/0.06810/0.06905/0.07031.
- Relative parameter displacement outer update к исходной policy составил 0.283–0.390% по трём seeds. Следовательно, усреднение четырёх адаптированных политик сделало небольшой сдвиг параметров, слегка повысило измеренные локальные градиенты thirst/water, но не создало полезную поведенческую реакцию drink на положение/жажду.

### Интерпретация и ограничения
- Гипотеза, что Reptile outer update просто «стирает» state sensitivity, этим экспериментом не подтверждена: локальные градиенты thirst/water после outer update немного выросли. Проблема скорее в том, что локальная чувствительность не превращается в правильное распределение вероятностей действия drink; P(drink) после averaging даже немного снизилась.
- Не выявлен очевидный dead input channel по нормам первого слоя. Но это не полный аудит scaling: для окончательного вывода нужны реальные min/max/mean/std наблюдений по каждому признаку на train/eval trajectory, проверка clipping и соответствия semantic mapping между observation и feature_names.
- Одного outer update с epsilon=0.1, четырьмя задачами и тремя seeds недостаточно, чтобы исключить влияние task sampling, optimizer dynamics, reward/advantage signal или несовместимости независимо адаптированных policy heads.
- Нельзя объявлять learning-to-learn доказанным. Reptile acceptance gate не пройден; ни один checkpoint не интегрировать.

### Следующий безопасный шаг
- Проверить реальное распределение 17 observation features (range/mean/std, saturation/clipping) на исходных trajectory traces и в controlled probes; проверить, что thirst/water features соответствуют физическому состоянию.
- Затем изолировать причину слабого выбора drink: сравнить task adaptation по шагам и action-level advantages/gradients, проверить стабильность по task/seed и только после этого планировать Reptile training ablations. Не менять среду/reward без отдельного подтверждения причин.
- Все изменения и диагностика только в `feature/core-evolution`; `main`, Production, сайт и браузерная симуляция не изменялись. Исходные Run #39 checkpoint-ы не изменялись и не интегрировались.


## Section 105 — 2026-12-23: аудит 17 observation features Run #53

### Выполнение — подтверждено
- GitHub Actions Run #53 ID `51163576489`, URL https://github.com/zubod/neuroverse/actions/runs/51163576489, branch `feature/core-evolution`, commit `e7ae4b186ad9ef789cf4f91a9cc113cb5aeb1d791c11ca1d53a2e77b8b92a8b3`: `completed / success`.
- Environment tests job `158015497646`: success. Observation audit job `158016371687`: success.
- Artifact ID `17591852101`, размер 39,779 bytes, SHA-256 `56217daec95691ff648a9456daaa05e306d0203f3d896bafafceeb4a126773b6`; JSON `run39_observation_feature_audit.json` (445,169 bytes).
- Источник — неизменяемый Run #39 artifact ID `17585797518`; отчёт фиксирует `checkpoints_immutable=true`. 6 task configurations, seeds 101/202/303, 5 episode seeds; 14,424 Reptile observations и 15,247 multi-task PPO observations, всего 29,671.
- Environment source SHA на Run #39 commit и Run #53 commit совпадает: `140d8cfc9e0ad8e36beda98dd065df908c9a8fecaa828e6d77046e06bc820312`.

### Целостность и входные данные
- non-finite observations = 0; out-of-bounds = 0; semantic reconstruction mismatches = 0; все 29,671 observations имеют shape 17 и dtype float32; integrity all_checks_passed=true.
- Модель получает raw environment observation напрямую; VecNormalize не используется. Reconstruction проверяет согласованность полей среды с формулами observation, но не гарантирует, что смысл каждого признака полезен для обучения.
- Reptile observations: thirst mean/std 0.171/0.481; water_distance feature mean/std -0.105/0.386 (соответствует примерно 27.8 клеткам); y mean/std 0.910/0.267, значение +1.0 в 12,424/14,424 observations; x достигает границ -1/+1 в 8,364/4,272 observations. Это согласуется с прежним наблюдением, что Reptile часто упирается в нижнюю границу и в целом держится далеко от воды.
- Multi-task PPO: thirst mean/std 0.027/0.548; water_distance feature mean/std -0.651/0.283 (примерно 10.8 клеток); y mean/std -0.094/0.438. Сравнение подтверждает существенное отличие распределения посещаемых состояний, но само по себе не доказывает причинность.
- age почти постоянно близок к -1 у обеих моделей, поскольку episodes заканчиваются намного раньше max_steps=3000. plant_distance в основном отрицателен (агент часто находится относительно близко к ближайшему растению). Это наблюдаемые смещения распределений, не ошибки диапазона.
- Насыщение x/y — реальное достижение границ карты, не clipping ошибки нормализации. thirst, water_dx/dy/distance не имеют насыщения на ±0.999 у Reptile; следовательно, отсутствие реакции drink нельзя объяснить тем, что водные признаки постоянно обрезаны на границах.

### Обнаруженная семантическая ошибка feedback feature
- В `environment.py` (тот же SHA, что использовался в Run #39) при движении координаты сначала clip-ятся к границе. Если новая клетка равна текущей, увеличивается `blocked_moves`, но затем код всё равно устанавливает `last_action_success=1.0`.
- Следовательно, столкновение с внешней границей карты кодируется как успешное действие, а `invalid_action=-0.006` не применяется. Это прямое несоответствие между физическим результатом и feedback feature/reward.
- В Reptile trajectory audit `last_action_success` был +1 в 13,846/14,424 observations (около 96%), несмотря на большое число blocked moves. В Run #53 этот признак также насыщен на +1 в 13,846 observations. Такая частота согласуется с обнаруженной ошибкой; однако для строгого причинного вывода нужно изолированное воспроизведение конкретного boundary action и тест его reward/telemetry.
- Не путать: движение вдоль границы, которое реально меняет клетку, является успешным; ошибка касается только случая, когда после clipping агент остаётся в той же клетке.

### Вывод и следующий безопасный этап
- Нормализация 17 входов не показывает выхода за declared bounds, NaN/Inf или постоянного clipping thirst/water features. Основной обнаруженный дефект — не численный масштаб, а семантика `last_action_success` при boundary collision.
- До изменения среды/reward провести изолированный regression test: выбрать клетку на границе и действие, которое после clipping оставляет агента на той же клетке; проверить blocked_moves, last_action_success и reward components. Отдельно проверить движение вдоль границы с фактическим изменением клетки, чтобы не пометить его ошибочно.
- После подтверждения подготовить минимальное исправление: success только если позиция действительно изменилась (или действие питья/еды успешно); boundary no-op должен быть failure. Поскольку это влияет на reward и последующее обучение, не менять benchmark/environment/reward и не запускать обучение с исправленной средой без отдельного подтверждения пользователя.
- Следующий независимый анализ: action-level advantages/gradients и связь boundary feedback с обучением drink policy. Reptile acceptance gate остаётся failed; checkpoint не интегрировать.
- Все изменения Run #53 только в `feature/core-evolution`; `main`, Production, сайт и основная браузерная симуляция не менялись.


## Section 106 — 2026-12-23: isolated boundary feedback regression probes

### Изменения — сохранены в feature/core-evolution
- Добавлен `experiments/embodied-agent/test_boundary_feedback.py`.
- Добавлен тест boundary no-op: позиция (0,5), действие (-1,0), после clipping позиция не меняется. Тест проверяет `blocked_moves=1`, `last_action_success=0`, `invalid_action=-0.006) и согласованность episode_return с reward components.
- До исправления среды этот тест помечен `expectedFailure`: он должен явно зафиксировать известный дефект, не выдавая его за исправленный и не ломая общий CI.
- Добавлен контрольный тест движения вдоль границы: (0,5) → (0,6) должно оставаться успешным, без blocked move и invalid-action penalty.
- Workflow `.github/workflows/embodied-agent.yml` обновлён, чтобы запускать новый тест вместе с environment/transfer/Reptile tests.
- Коммиты: тесты `33b85539d3bc253c52ff1f7980f931f7597181a58fba85bbdcb0abf949ee14db`; подключение тестов к CI `5efb815936f948c1ec9e04c4f7d64fab26d5251dd5b292eec5ed9e1e0e889690`.

### Статус проверки
- Создание файлов и commit SHA подтверждены GitHub.
- Ожидается CI run на commit `5efb815936f948c1ec9e04c4f7d64fab26d5251dd5b292eec5ed9e1e0e889690`; до получения job logs не объявлять тесты выполненными.
- Production environment/reward не менялись; обучение не запускалось; checkpoint-ы не изменялись.
- Следующий шаг после зелёного CI: изучить тестовый результат и представить минимальный patch для исправления boundary no-op. Само исправление среды/reward и новый benchmark/training запуск — только после отдельного согласования.


## Section 107 — 2026-12-23: Run 55 boundary feedback regression CI result

- Run #55 ID `51165106815`, URL https://github.com/zubod/neuroverse/actions/runs/51165106815, branch `feature/core-evolution`, tested commit `5efb815936f948c1ec9e04c4f7d64fab26d5251dd5b292eec5ed9e1e0e889690`; completed with conclusion `success`.
- Environment tests job ID `158021009806`, completed success.
- Unit tests: 21 run, 20 passed, 1 expected failure. Boundary no-op probe `test_boundary_noop_is_reported_as_failed_action` produced `expected failure` on current unchanged environment, confirming the suspected bug. Boundary-parallel movement test passed. Existing environment, transfer and Reptile tests passed.
- Gymnasium checker passed for default, meta-train, and held-out task configurations; log marker: `GYMNASIUM_ENVIRONMENT_CHECK_PASSED_FOR_DEFAULT_META_AND_HELD_OUT_TASKS`.
- All other optional training/diagnostic jobs were skipped by their explicit commit-message conditions; no training was started and no checkpoint/artifact was produced.
- Interpretation: CI is green because the known no-op defect is deliberately annotated as `expectedFailure`; this is not a fix. Evidence now includes a reproducible regression probe and a passing control case.
- No environment/reward code, production, main branch, or checkpoints changed in this run.
- Next: prepare a minimal fix making movement success conditional on an actual position change (while preserving successful boundary-parallel movement); then remove `expectedFailure` and rerun CI. Do not start benchmark/training on changed reward dynamics until the fix and tests are verified.


## Section 108 — 2026-12-23: минимальное исправление boundary no-op feedback

### Изменения — сохранены в feature/core-evolution
- В `experiments/embodied-agent/environment.py` движение считается успешным только если после clipping координаты действительно изменились и целевая клетка не заблокирована водой.
- Если clipping оставляет персонажа в прежней клетке, увеличивается `blocked_moves`; позиция не переприсваивается, `last_action_success` остаётся 0.0, поэтому существующая reward-логика применяет `invalid_action=-0.006`.
- Движение вдоль границы, которое меняет клетку, сохраняет успешную семантику; `new_cell` также вычисляется только для фактического перемещения.
- В `test_boundary_feedback.py` снят декоратор `expectedFailure`; regression test теперь обязан пройти как обычный тест. Контроль движения вдоль границы оставлен.
- Коммиты: environment fix `87a7c5de273be0184a8296322f9be390426989d9a1337a45913da315ded49bc7`; включение обычного regression test `46c59acd839d1f5fd02807079b93fc2d5258004cf821b927190626919f5398d1`.

### Статус проверки на момент записи
- Изменения находятся только в `feature/core-evolution`; `main`, Production, сайт, основная браузерная симуляция и checkpoint-ы не менялись.
- Workflow `.github/workflows/embodied-agent.yml` запускает environment tests на push в эту ветку при изменении `experiments/embodied-agent/**`. Включённый suite содержит environment, transfer, Reptile и boundary feedback tests, затем Gymnasium checker.
- После коммита теста ожидается отдельный CI run. До получения его результата исправление не считать проверенным.
- PPO/Reptile training и benchmark не запускались: commit messages не содержат специальных триггеров `[train-ppo]`, `[meta-learn]` или `[reptile]`. Это намеренно — изменение reward feedback требует сначала подтвердить тестами корректность среды.

## Section 109 — 2026-12-23: Run 57 CI подтвердил исправление boundary no-op

- Run #57 ID 51165878402, URL https://github.com/zubod/neuroverse/actions/runs/51165878402; branch feature/core-evolution, tested commit 46c59acd839d1f5fd02807079b93fc2d5258004cf821b927190626919f5398d1; completed success.
- Environment tests job ID 158023596575: dependencies installed, all unit tests passed, Gymnasium checker passed.
- Regression test test_boundary_noop_is_reported_as_failed_action теперь выполняется без expectedFailure и проходит; контроль движения вдоль границы также проходит.
- Run #57 не запускал обучение и benchmark; все необязательные training jobs были skipped.
- Изменение среды остаётся только в feature/core-evolution; main, Production, сайт и checkpoint-ы не менялись.

## Section 110 — 2026-12-23: Run 64 paired replay до/после boundary feedback fix

### Метод и проверяемые артефакты
- Добавлен experiments/embodied-agent/diagnose_boundary_feedback_ablation.py и отдельный workflow job boundary-feedback-ablation.
- Эксперимент использовал неизменённый checkpoint artifact Run #39: Run ID 51147096283, artifact ID 17585797518, SHA-256 3ec143a8aa035dc3c60b60885e20895d039aff7cc3e9e3951d75a426c152e315.
- Сравнивались исходная среда из commit 19f1a23fcce4bdd94aef41504dd8f118677a76ee0ecefd43e1f58a063a4ee930 и исправленная среда из commit 87a7c5de273be0184a8296322f9be390426989d9a1337a45913da315ded49bc7.
- Raw file SHA-256: pre-fix 67fbb463ee24a6af77a0732a403a98830309f4cf1ba017c5e59f5d207b6e2d46; fixed 3f7630f121475e92ecba797d891f0c5408f092c89363d15ead5912be4b722e9c. Git blob SHA-256 values respectively 140d8cfc9e0ad8e36beda98dd065df908c9a8fecaa828e6d77046e06bc820312 and 376fdc74394a37ac5eea1df819a02fa02a6cc724e13020c8109ae26f96c3e6b8.
- Дизайн: 6 задач × 3 training seeds (101/202/303) × 5 episode seeds × 2 inference modes × 2 frozen models; 360 paired comparisons / 720 rollouts. Для stochastic пар PyTorch RNG сбрасывался к одинаковому seed.
- Обучение не выполнялось, optimizer не обновлялся, checkpoint-ы не перезаписывались. Эксперимент измеряет replay старых политик, а не эффект нового обучения на исправленной среде.

### Run #64 — итог
- Run #64 ID 51168345077, URL https://github.com/zubod/neuroverse/actions/runs/51168345077; branch feature/core-evolution, tested commit 5d5c0e086df0c8104ba0d1631f815ceed57dc75a52ab760d71ba0fbf3b850414; completed success.
- Environment tests job ID 158031446487 — success. Paired replay job ID 158032365526 — success.
- Report artifact ID 17594191096, size 46,021 bytes, SHA-256 1096759adf4319388a46ef840a61b2980a2294b8b455ed72d5ec8074499262e1; содержит run39_boundary_feedback_paired_replay.json.

### Ключевые результаты Reptile
- Deterministic: до исправления в среднем 134.711 boundary no-op / episode, и все они ложно отмечались успешными. После исправления ложных success — 0; boundary no-op стало 116.611 / episode. Накопленный invalid_action reward изменился с −0.0261 до −0.7257, paired delta episode return −0.6933.
- При этом deterministic survival осталось 159.53 шага, water drunk — 0.0 в обеих версиях.
- Stochastic: boundary no-op 2.411 / episode в обеих версиях; ложные success снизились с 2.411 до 0; invalid_action reward изменился с −0.1317 до −0.1463. Survival осталось 163.13, water drunk — 0.078 в обеих версиях.
- Следовательно, дефект заметно искажал reward/feedback Reptile, особенно в deterministic replay. Но коррекция обратной связи сама по себе не заставила frozen Reptile пить воду и не изменила среднее выживание.

### Контроль multi-task PPO
- Deterministic: survival 170.26 → 168.84; water drunk 3.122 → 1.400 / episode; boundary no-op 4.122 → 13.844.
- Stochastic: survival 272.06 → 218.57; water drunk 3.556 → 1.911 / episode. Большая часть пар не изменилась, но есть заметная межseed вариативность; это показывает, что изменившийся last_action_success может менять последующие траектории уже обученной политики.
- Не интерпретировать ухудшение этих отдельных replay метрик как доказательство, что исправление ухудшает обучение в целом: checkpoint-ы были обучены на старой семантике feedback, а новое обучение не проводилось.

### Вывод и следующий шаг
- Boundary no-op defect был реальным источником ложных положительных сигналов и недополученных invalid-action penalties в обучающей среде Run #39.
- Это не единственная и не достаточная причина слабого поведения Reptile около воды: после исправления frozen Reptile всё ещё практически не использует питьё.
- Для оценки влияния именно на обучение нужен отдельный контролируемый retraining: повторить Reptile на исправленной среде с прежними training seeds и теми же бюджетами, затем сравнить с immutable Run #39 checkpoints на общей фиксированной evaluation матрице. Такой длительный training пока не запускался и требует отдельного разрешения.
- Все изменения и диагностика остаются в feature/core-evolution; main, Production, сайт, основная браузерная симуляция и исходные checkpoint-ы не изменялись.
## Section 111 — 2026-12-23: authorized retraining on corrected boundary feedback

- Пользователь явно разрешил повторное обучение Reptile после Run #64.
- Запуск выполняется только в feature/core-evolution через существующий GitHub Actions job reptile-ppo; commit message содержит trigger [reptile].
- Training implementation experiments/embodied-agent/train_reptile.py проверена: её SHA-256 Git blob 462fa6adc356a4560c628b7ce706abbab0190e3d95dfea06b8dd68836119afd4 идентичен версии из Run #39 commit 19f1a23fcce4bdd94aef41504dd8f118677a76ee0ecefd43e1f58a063a4ee930. Алгоритм и evaluation protocol не меняются.
- Фиксированная конфигурация: outer_iterations=16, tasks_per_iteration=4, inner_steps=2048, meta_step_size=0.1; seeds 101/202/303; 131,072 planned Reptile pretraining interactions per seed; 20 eval episodes per held-out task; четыре held-out task; online adaptation budgets 0/1,024/5,120/10,240.
- Workflow также переобучает multi-task PPO baseline на той же исправленной среде и с равным числом pretraining interactions для корректного контроля.
- Источник изменений среды — boundary no-op fix 87a7c5de273be0184a8296322f9be390426989d9a1337a45913da315ded49bc7; CI Run #57 и paired replay Run #64 прошли.
- Все выходы сохраняются в новом workflow artifact neuro-core-reptile-ppo-<commit-sha>; старые Run #39 checkpoint/artifact остаются неизменными. Ветви main, Production, сайт и browser simulation не затрагиваются.
- На момент записи training job ещё не запускался; результат фиксировать только после завершения workflow и проверки artifact/checkpoint/report.


## Section 112 — 2026-12-23: Run 65 corrected-environment retraining completed and audited

### Run and artifact integrity
- Run #65 ID 51217256226, URL https://github.com/zubod/neuroverse/actions/runs/51217256226; branch feature/core-evolution; tested commit 860072f5d9eea1ba5473e5f1700466e8805b3467c56b029a199ba7c877555fdd; completed success.
- Environment tests job ID 158198208725 — success (unit tests and Gymnasium checker passed). Reptile outer-loop with PPO inner updates job ID 158198838507 — success; training and artifact upload steps both completed.
- Artifact ID 17614452869, name neuro-core-reptile-ppo-860072f5d9eea1ba5473e5f1700466e8805b3467c56b029a199ba7c877555fdd, 4,530,284 bytes, SHA-256 6d2e0b17fcb41bd7844dbfc6f47006184c4bba9ead4873f9cd893f68d5f349be. Downloaded archive hash independently matches GitHub artifact digest.
- Archive contains 34 files: three Reptile checkpoints, three multi-task PPO baseline checkpoints, 24 task-adapted checkpoints, three per-seed JSON reports, and aggregate summary. All three seeds (101/202/303) show 16 outer iterations and exactly 131,072 actual pretraining environment steps for both Reptile and PPO control.

### Evaluation results (12 seed × held-out-task groups; 20 episodes per task/checkpoint)
- Frozen Reptile: mean episode return −2.643; survival 140.113; food 0; water drunk 0; water attempts 0; final water distance 27.171.
- Reptile after online adaptation: at budget 1,024 return −2.592, food 1.521, water drunk 0, water attempts 0; at 5,120 return −2.474, food 0.037, water drunk 0, water attempts 0; at 10,240 return −2.381, food 1.400, water drunk 0, water attempts 2.625. Survival remains 140.113 at all budgets.
- Multi-task PPO control: frozen return −0.857, survival 140.346, food 5.712, water drunk 0.008. At 10,240 adaptation budget: return −1.040, survival 158.917, food 4.446, water drunk 1.188, water attempts 14.025.
- At 10,240, paired Reptile-minus-adapted-multi-task-PPO episode-return delta is −1.341 across all 12 groups (0 positive / 12 negative). Reptile-minus-scratch-PPO delta is −0.431 (2 positive / 10 negative). Thus Reptile does not approach the control PPO baseline.

### Interpretation and gate
- Corrected-environment training completed and artifacts are intact, but the learning-to-learn acceptance gate is NOT passed. Reptile shows a modest return increase over its own frozen policy as online budget grows, but no survival gain and no water consumption; its held-out performance remains substantially below multi-task PPO and scratch PPO at the largest budget.
- Do not integrate any checkpoint into the website, main simulation, or production. Keep all six primary checkpoints and the 24 adapted checkpoints as experimental artifacts only.
- Next useful investigation: diagnose why Reptile adaptation increases return slightly without improving survival/needs behavior, and whether task-specific adaptation is receiving usable reward/advantage signals under corrected feedback. Any further substantial training requires its own controlled protocol; no new training was started by this run.
- main, Production, website, browser simulation, and immutable Run #39 checkpoints were not changed.

 
## Section 113 — 2026-12-23: Preliminary Run 65 reward decomposition and inference audit

- Re-opened immutable Run 65 artifact ID 17614452869 (34 files; artifact SHA-256 6d2e0b17fcb41bd7844dbfc6f47006184c4bba9ead4873f9cd893f68d5f349be). No checkpoint was modified.
- Recomputed metrics directly from all per-episode JSON details: all 240 Reptile adapted episodes at 10,240 online steps terminated from thirst (240/240); mean survival remained 140.113 steps, mean water drunk 0, mean food eaten 1.4, mean water attempts 2.625.
- Reward decomposition across the 240 held-out episodes: frozen Reptile need_relief −1.5909, exploration +0.2953, invalid_action −0.6274, clipped_reward −1.6428; adapted at 10,240: need_relief −1.5269, exploration +0.3296, invalid_action −0.4397, clipped_reward −1.3809. Most of the aggregate return improvement is consistent with fewer invalid-action penalties and slightly more exploration, not a demonstrated improvement in water/needs management. These were deterministic-inference reports.
- Source review confirms evaluate() in train_transfer.py always uses model.predict(..., deterministic=True). Therefore Run 65 does not yet establish how the adapted policies behave under stochastic sampling; prior Run #47 also showed inference-mode sensitivity. This is a measurement gap, not proof that stochastic behavior will be better.
- Added experiments/embodied-agent/diagnose_run65_adaptation.py and a dedicated workflow job to evaluate frozen and 10,240-step adapted Reptile/PPO checkpoints under both deterministic and stochastic inference on identical held-out seeds, with reward components, termination causes, action counts, and controlled thirst/water-distance action-probability probes.
- Diagnostic workflow Run #66 ID 51220818054 was still running environment setup at the time of this note; follow-up corrected workflow Run #68 ID 51220881344 was pending behind the active run. No new training was triggered. All work remains on feature/core-evolution; main, Production, site, browser simulation, and immutable checkpoints are untouched.


## Section 114 — 2026-12-23: Run 69 deterministic/stochastic audit; water-distance probe correction

- Run #69 ID 51223231340, URL https://github.com/zubod/neuroverse/actions/runs/51223231340; branch feature/core-evolution; head commit 11c5d04bac375bb3eaf874de881a514929a05da6726b88bdd7bb82068f8a62ff; completed success. Environment tests and diagnostic job passed; no training jobs ran.
- Diagnostic artifact ID 17617018437, 43,137 bytes, SHA-256 f56f197f433a170dacf1be31870491634bdfc560ecf9788debefe37e723b8bcd. Source checkpoints are the immutable Run #65 artifact ID 17614452869. The report evaluates 12 seed × held-out-task groups, 20 episodes per group/mode (240 episodes per model/mode).
- Aggregate Reptile frozen: deterministic survival 140.113, food 0, water 0, water attempts 0, return −2.643; stochastic survival 144.850, food 4.833, water 0.146, attempts 8.729, return −1.123. All 240 episodes in each mode terminated from thirst.
- Reptile adapted at 10,240: deterministic survival 140.113, food 1.400, water 0, attempts 2.625, return −2.381; stochastic survival 140.971, food 5.488, water 0.029, attempts 2.108, return −1.108. All 240 episodes in each mode terminated from thirst. Thus stochastic sampling materially changes frozen Reptile behavior, but adaptation does not produce reliable water acquisition or survival improvement.
- Multi-task PPO frozen: deterministic survival 140.346, food 5.713, water 0.008, return −0.857; stochastic survival 141.738, food 6.242, water 0.046, return −0.339. Multi-task PPO adapted at 10,240: deterministic survival 158.917, food 4.446, water 1.188, attempts 14.025, return −1.040; stochastic survival 165.375, food 7.438, water 1.025, return −0.247. This comparison reinforces that the Run #65 Reptile policy remains behind the multi-task PPO control on needs/survival.
- Audit of the policy-probe code found the intended near-water position was selected from a water cell and then reset to (0,0), making near and far probe observations identical. Therefore Run #69 thirst-only probe values are usable descriptively, but the near-vs-far sensitivity comparison is invalid and must not be interpreted.
- Corrected the probe to select nearest and farthest non-water land cells; commit b9b1d040716aa46afa37b842b0ea4f15a01e29685a9fe9c47507e48b5cf91347 on feature/core-evolution. A diagnostic-only rerun is queued as Run #70 ID 51224005698. It reuses Run #65 checkpoints and does not train.
- No checkpoint, training code, main branch, Production, website, or browser simulation was changed. Do not integrate any model checkpoint; learning-to-learn acceptance gate remains not passed pending further evidence.


## Section 115 — 2026-12-23: Run 70 corrected near/far water probe

- Run #70 ID 51224005698, URL https://github.com/zubod/neuroverse/actions/runs/51224005698; branch feature/core-evolution; head SHA b9b1d040716aa46afa37b842b0ea4f15a01e29685a9fe9c47507e48b5cf91347; completed success. Environment tests and diagnostic job passed. All training jobs skipped.
- Diagnostic artifact ID 17616394010, 58,393 bytes, SHA-256 e08f4d6263ebbef77252454b8e4d88ec03435b625b011632f3deeb8cabf164a1. It reuses immutable Run #65 checkpoints; 12 seed-task groups, 20 episodes per group/mode (240 episodes per model/mode).
- Corrected probe chooses nearest and farthest non-water land cells by Manhattan distance from actual water cells. Probe values are averaged over 12 seed-task checkpoints.
- Reptile frozen drink probability: near water thirst 15/70/95 = 0.0702/0.0712/0.0724; far = 0.0773/0.0787/0.0798. It barely responds to thirst and assigns higher drink probability far from water.
- Reptile adapted 10,240: near = 0.0240/0.0277/0.0309; far = 0.0316/0.0372/0.0407. Thirst response is modest, but drink probability remains higher far from water; adaptation lowered drink probability overall relative to frozen.
- Multi-task PPO frozen: near = 0.0195/0.0539/0.0840; far = 0.0039/0.0072/0.0104. Multi-task PPO adapted 10,240: near = 0.1080/0.1705/0.1957; far = 0.0029/0.0050/0.0066. The control demonstrates clear thirst and proximity-conditioned drinking probabilities.
- Episode metrics (mean over 12 seed-task groups; 240 episodes per mode): Reptile frozen deterministic survival 140.11, water 0, return −2.643; stochastic survival 144.85, water 0.146, return −1.123. Reptile adapted deterministic survival 140.11, water 0, return −2.381; stochastic survival 140.97, water 0.029, return −1.108. All 240 Reptile episodes in every mode ended from thirst.
- Multi-task PPO adapted deterministic survival 158.92, water 1.188, return −1.040; stochastic survival 165.38, water 1.025, return −0.247. This is a material gap versus Reptile. Multi-task PPO frozen stochastic water 0.046, return −0.339.
- Interpretation: the corrected probe confirms Reptile does not learn the required water-seeking policy. Its drink probability is weakly related to thirst and inversely related to proximity in the controlled probe, unlike multi-task PPO. This points to a policy-conditioning / meta-learning adaptation problem, not merely deterministic argmax behavior. Do not claim a definitive root cause from this one probe.
- No training was performed; no checkpoint was promoted. No main, Production, website, or browser simulation changes.

## Section 116 — 2026-12-23: Read-only parameter and state-conditioning audit prepared

- После Run #70 добавлен отдельный диагностический скрипт `experiments/embodied-agent/diagnose_run65_parameter_conditioning.py`.
- Скрипт повторно загружает только неизменяемые checkpoint-ы Run #65 (artifact ID 17614452869); сравнивает frozen/adapted Reptile и multi-task PPO на всех 12 seed-task группах.
- Измеряются относительное изменение параметров по actor/critic группам, а также вероятности всех 10 действий, энтропия и вероятность питья при трёх уровнях жажды и двух расстояниях до воды.
- Добавлен отдельный GitHub Actions job `run65-parameter-conditioning-audit`, запускаемый только по trigger `[reptile-run65-param-audit]`. Обучение и запись checkpoint-ов не выполняются.
- Код и workflow находятся только в `feature/core-evolution`; main, Production, сайт и browser simulation не затрагиваются. Результат аудита ещё не получен.

## Section 117 — 2026-12-23: Run #73 parameter audit failure and correction

- Run #73 ID `51245440536`: environment-tests job completed successfully; all unit tests and Gymnasium checker passed.
- Read-only parameter-conditioning audit job failed at summary aggregation with `KeyError: 'shared_or_other'`. Actual parameter groups are not guaranteed to include every optional group; this was a reporting-code assumption, not a checkpoint/model failure.
- The script had successfully installed dependencies, downloaded immutable Run #65 artifact ID `17614452869`, and passed checkpoint loading / per-group parameter and policy probe processing before reaching the summary aggregation exception. Because output serialization occurs after summary, Run #73 produced no report artifact.
- Fixed aggregation in `diagnose_run65_parameter_conditioning.py`: it now enumerates only parameter groups actually present in each model family and records the number of groups contributing to each statistic. Commit `9d9a5c2b4b03a0947d8c73c8da1a4b998e56a49047749e1f148bca0d22ca1af9`.
- Retry Run #74 ID `51249916052` was observed in progress, using the corrected script commit; environment job was still preparing Python at last check. Additional trigger commits queued later workflow attempts; avoid further commits until a retry completes.
- No training was run, no checkpoint was modified, and no model was promoted. All code changes remain on `feature/core-evolution`; main, Production, website, and browser simulation are untouched.


## Section 118 — 2026-12-23: Run #74 parameter-conditioning audit completed

- Run #74 ID `51249916052`, URL https://github.com/zubod/neuroverse/actions/runs/51249916052; branch `feature/core-evolution`; corrected audit commit `9d9a5c2b4b03a0947d8c73c8da1a4b998e56a49047749e1f148bca0d22ca1af9`; completed successfully.
- Both required jobs passed: Environment tests (unit tests and Gymnasium checker) and `Audit Run 65 parameter movement and state conditioning`. All training jobs were skipped. The audit downloaded and evaluated only immutable Run #65 checkpoints; report explicitly records `training_performed: false`.
- Artifact ID 17628700915, name `neuro-core-run65-parameter-conditioning-9d9a5c2b4b03a0947d8c73c8da1a4b998e56a49047749e1f148bca0d22ca1af9`, 49,528 bytes, SHA-256 `91837b87f2d0ea23805378867c3a705859d5c59e06c7a3bacceea59a01c6a1a8`. It contains `run65_parameter_conditioning_audit.json`, with 12 seed-task groups.
- Mean relative parameter movement frozen→adapted: Reptile total L2 10.41% (actor 14.04%, critic 4.16%); multi-task PPO total 7.04% (actor 8.34%, critic 4.39%). Thus Reptile parameters do move substantially; its weak behavior cannot be explained simply by adaptation failing to change weights. The actor moves more under Reptile than under PPO, while that movement does not produce the desired state-conditioned behavior.
- Adapted Reptile controlled drink-probability probe: near water at thirst 15/70/95 = 0.0240/0.0277/0.0309; far = 0.0316/0.0372/0.0407. Probability remains low and is higher far from water than near.
- Adapted multi-task PPO probe: near = 0.1080/0.1705/0.1957; far = 0.0029/0.0050/0.0066. It shows a much stronger thirst response and correct proximity preference. PPO adapted probe has substantial across-group dispersion, so aggregate means should not be mistaken for uniform performance in every task.
- Interpretation: this supports a difference in the *direction/usefulness* of adaptation rather than the amount of parameter movement. It does not identify a definitive root cause or prove general learning-to-learn. Next useful diagnostic should inspect which actor layers/action logits shift and whether those shifts are task-consistent across the 12 groups; do not start training solely on this evidence.
- A second queued workflow Run #76 ID `51249954763` also completed successfully with the same parameter-audit job and environment checks; it is a duplicate successful verification, not an independent experiment or new training run.
- No training was performed; no checkpoint was modified or promoted. All work remains on `feature/core-evolution`; main, Production, website, and browser simulation are untouched.


## Section 119 — 2026-12-23: Run #79 actor-layer and action-logit audit completed

- Run #79 ID `51251847443`, URL https://github.com/zubod/neuroverse/actions/runs/51251847443; branch `feature/core-evolution`; commit `8b9f8972dc32a2b5395f9f2c6b9ce79b158fda2c12163baf88a0aef82ee8ae10`; completed successfully.
- Both active jobs passed: Environment tests (unit tests + Gymnasium checker) and `Audit Run 65 actor layers and action logits`. All training jobs were skipped.
- Audit artifact ID `17628422940`, name `neuro-core-run65-actor-layer-logits-8b9f8972dc32a2b5395f9f2c6b9ce79b158fda2c12163baf88a0aef82ee8ae10`, 107,846 bytes, SHA-256 `81b874bf281276fd1da08090face73ee3a53ecf0c30190c49b5de902b41d11e3`. JSON contains 12 seed-task groups. Action mapping was verified in environment.py: action 9 = drink.
- Report explicitly records `training_performed: false` and `checkpoint_files_modified: false`; the audit reloaded immutable Run #65 artifact ID `17614452869`.
- Reptile actor movement frozen→adapted is substantial: mean relative L2 movement 14.41% in first policy layer weights, 13.02% in second policy layer weights, 326.38% relative to the small baseline action-head weight norm, and 286.05% for action-head bias. These ratios are relative to each parameter group's frozen norm; large percentages in the action head partly reflect its small initial norm and must not be interpreted as percentage of network behavior improved.
- Across the 12 seed-task groups, Reptile adaptation reduced drink probability in every group at near-water probes (12/12 negative at thirst 15, 70, and 95). Mean near-water drink probability frozen→adapted: thirst 15 = 0.0702→0.0240; thirst 70 = 0.0712→0.0277; thirst 95 = 0.0724→0.0309. Far-water probability also fell: 0.0773→0.0316, 0.0787→0.0372, 0.0798→0.0407. Thus adaptation shifts the drink action logit downward and does not encode the desired proximity preference.
- Multi-task PPO control behaves differently: near-water drink probability rises frozen→adapted from 0.0195→0.1080 (thirst 15), 0.0539→0.1705 (70), and 0.0840→0.1957 (95), while far-water probability stays low/decreases (0.0039→0.0029, 0.0072→0.0050, 0.0104→0.0066). This confirms that the probe and action index capture the expected conditioned response in the PPO control.
- Interpretation: this is stronger evidence that Reptile adaptation is not merely too small; its actor/action-head updates systematically push the relevant action in the wrong direction for water-seeking. The report localizes a clear behavioral/logit symptom, but does not yet identify the precise upstream cause in task sampling, inner-loop objective/advantages, meta-update direction, or observation/action coupling. Do not claim a definitive root cause.
- No training was performed; no checkpoint was modified or promoted. All changes and the continuity-log update remain on `feature/core-evolution`; main, Production, website, and browser simulation are untouched.


## Section 120 — 2026-12-23: Run #80 read-only learning-rate schedule audit completed

- Run #80 ID `51253339830`, URL https://github.com/zubod/neuroverse/actions/runs/51253339830; branch `feature/core-evolution`; commit `c113151d05cc5ea1d1a1ce0e719edf5f70d677b93d7c5cd16e9004d49076e9d8`; completed successfully.
- Both active jobs passed: Environment tests (unit tests + Gymnasium checker) and `Audit Run 65 PPO adaptation learning-rate schedule`. All training jobs were skipped.
- Audit artifact ID `17629084196`, name `neuro-core-run65-lr-schedule-audit-c113151d05cc5ea1d1a1ce0e719edf5f70d677b93d7c5cd16e9004d49076e9d8`, 1,641 bytes, SHA-256 `90fb7eee96a3877ffe727e1e1819dcfdf156142b5f6d87fc0becee4d84630f54`. Downloaded and inspected `run65_lr_schedule_audit.json`.
- The audit inspected six immutable Run #65 checkpoints (Reptile and multi-task PPO, seeds 101/202/303), all saved with `num_timesteps=131072`. It verified SB3 2.9.2 continuation semantics and PPO's learning-rate update path. Report explicitly records `training_performed: false`, `optimizer_steps_performed: false`, `environment_steps_performed: false`, and `checkpoint_files_modified: false`.
- Important correction to the preliminary hypothesis: the actual checkpoint learning-rate schedule evaluates to a constant `0.0003` throughout all 40 simulated rollout updates for both the legacy `reset_num_timesteps=False` continuation and the proposed reset-on-first-adaptation variant. Mean LR ratio corrected/legacy is exactly 1.0 for all six checkpoints. Although progress_remaining differs (legacy starts near 0.0058 for the first 1,024-step segment; reset simulation starts at 0.75), this does not change the actual LR because the saved schedule is constant. Therefore the proposed near-zero-LR confound is NOT supported and must not be used to explain Run #65 adaptation results.
- The previous audit suspicion that carrying pretraining timesteps suppressed adaptation LR by ~20× was based on assuming a decaying schedule; Run #80 disproves that assumption for these checkpoints. Do not change `reset_num_timesteps` solely to address this disproven LR concern.
- This audit does not explain why Reptile's actor updates reduce water-seeking probability. The unresolved focus remains task-conditioned inner-loop learning, advantage/reward signal, and Reptile outer-update behavior. No training was run and no checkpoint was changed or promoted.
- All work remains on `feature/core-evolution`; `main`, Production, website, browser simulation, and immutable Run #65 artifacts are untouched.


## Section 121 — 2026-12-23: Run #86 PPO GAE advantage and Reptile outer-update audit

- Run #86 ID `51257733326`, URL https://github.com/zubod/neuroverse/actions/runs/51257733326; branch `feature/core-evolution`; commit `d4565520087374b38e265049dfcdd32d7d3f2bcaa871ee1a143c0b4e3a2c0f94`; completed successfully. Environment tests and Gymnasium checker passed; read-only audit job passed. All training jobs were skipped.
- Artifact ID `17630867389`, 55,997 bytes, SHA-256 `afe354c75ffb722263eae96be12853dd7e749131581692082e4b8f555cd16cbe`. Contains `run65_advantage_audit.json`; report reloaded immutable Run #65 checkpoint artifact ID `17614452869`.
- Scope: 12 seed-task groups × four policy variants × 512 stochastic replay steps = 24,576 environment replay steps. GAE parameters gamma=0.99, lambda=0.95. Report explicitly records `training_performed=false`, `optimizer_steps_performed=false`, `environment_steps_for_learning=false`, `checkpoint_files_modified=false`.
- Reptile outer-update source was verified as the standard first-order interpolation `theta <- theta + epsilon * mean(phi_task - theta)`. Four numerical checks passed: explicit-formula equivalence, task-order invariance, epsilon=1 equals task mean, and no mutation of the input meta-state. This verifies implementation arithmetic, not that task-adaptation directions are useful.
- Mean raw GAE advantage for sampled drink actions: frozen Reptile −0.0654 (positive fraction 22.6%; mean 35.3 drink-action samples/group); adapted Reptile at 10,240 −0.0262 (positive fraction 30.5%; mean 7.1 samples/group). Mean normalized advantage was −0.0698 frozen and −0.1371 adapted. Only 1/12 frozen and 2/12 adapted seed-task groups had positive mean raw drink advantage. Thus sampled drink actions generally had negative estimated advantage under Reptile, and adaptation substantially reduced how often the drink action was sampled.
- Multi-task PPO comparison: frozen drink-action mean raw advantage −0.0595 (positive fraction 16.1%; 3/12 groups had no drink samples); adapted PPO at 10,240 +0.0622 (positive fraction 34.4%; mean 10.8 samples/group). This is consistent with the control PPO learning a more useful drinking policy, but group-level dispersion and differing action sample counts mean these aggregates are diagnostic signals, not causal proof.
- Important report-quality caveat discovered during source review: environment `info["water_drunk"]` is a cumulative per-episode counter. The audit script sums it across transitions in `per_action.successful_drinks` and `successful_drinks_total`; those fields therefore overcount and are not valid counts of drink-action successes. Do NOT use those fields for success-rate or drink-action causal claims. The action counts, sampled-action GAE values, probabilities, and per-step reward-component deltas are separate fields; reward-component deltas are computed from cumulative totals and reset after episode resets.
- Interpretation: this audit finds no arithmetic defect in Reptile's outer interpolation. It adds evidence that, in these Run #65 stochastic replays, the drink action's estimated GAE signal is generally negative for Reptile, while adapted multi-task PPO shows a positive aggregate signal. It does not isolate whether the upstream cause is task distribution, inner-loop PPO advantages/reward context, observation/action coupling, or interaction among them. No definitive root cause established; no training authorized or performed.
- All changes remain on `feature/core-evolution`. `main`, Production, website, browser simulation, and immutable Run #65 checkpoints were not changed.


## Section 122 — 2026-12-23: Run #93 corrected distance/reward/GAE audit completed

- Run #93 ID `51284499816`, URL https://github.com/zubod/neuroverse/actions/runs/51284499816; branch `feature/core-evolution`; trigger commit `fca0fc2b7af192f2a5911673f460acecd41e2dd65293ef1d59fe9d5b24eaedc6`; completed successfully. Both Environment tests (unit tests + Gymnasium checker) and `Audit Run 65 state-conditioned drink reward and GAE` passed. All training and other audit jobs were skipped.
- Artifact ID `17643060575`, name `neuro-core-run65-state-reward-audit-fca0fc2b7af192f2a5911673f460acecd41e2dd65293ef1d59fe9d5b24eaedc6`, 49,348 bytes, SHA-256 `2f97e19148f51154acb4b509709f6412b007a838e7bb3b003c8bcdc61efda127`. Contains `run65_state_reward_audit.json`; report reloaded immutable Run #65 checkpoints from artifact ID `17614452869`.
- The corrected audit independently reconstructs water distance from true environment coordinates and checks the observation distance channel against it at every replay step (tolerance 1e-5). Drink success is derived from the one-step change in the per-episode water counter and asserted to require action 9 and true pre-action distance <=1. Both validations passed throughout 196,608 stochastic replay steps (12 seed-task groups × four policy variants × 4,096 steps). This resolves the prior report's distance-bin attribution contradiction: the earlier apparent successes in distance 2–4 were a diagnostic attribution defect, not evidence that the environment permitted drinking from that distance.
- Across the four policy variants, all 210 verified successful drink events occurred in the true adjacent-distance bin (<=1): Reptile frozen 22, Reptile adapted 10,240 4, multi-task PPO frozen 13, and multi-task PPO adapted 10,240 171. No successful event occurred in any farther-distance bin. Do not use the prior Run #87/#89 distance-stratified success counts; they were invalidated by this correction.
- State-conditioned comparison remains unfavorable to Reptile. Aggregated over 12 groups, adapted Reptile had 4 successful drinks from 646 drink actions; adapted PPO had 171 successes from 1,087 drink actions. Reptile frozen made 2,981 drink actions for 22 successes; PPO frozen made 429 drink actions for 13 successes. Adapted PPO's mean drink probability was about 0.107 adjacent versus 0.0061 far; adapted Reptile was about 0.0152 adjacent versus 0.0141 far, i.e. it still shows almost no useful proximity conditioning. These are replay aggregates, not independent training replications or proof of a unique causal mechanism.
- Report explicitly records `training_performed=false`, `optimizer_steps_performed=false`, `environment_steps_for_learning=false`, and `checkpoint_files_modified=false`. No model was trained, changed, or promoted. All work remains on `feature/core-evolution`; main, Production, website, browser simulation, and immutable Run #65 checkpoints remain untouched.


## Section 123 — 2026-12-23: Run #65 Reptile meta-task sampling coverage audit (read-only)

- Inspected the three per-seed Run #65 JSON reports from immutable checkpoint/report artifact ID `17614452869`; no workflow training job, optimizer step, environment learning step, or checkpoint write was performed.
- Reptile used 16 outer iterations × 4 distinct task indices per iteration = 64 task selections per seed from 32 meta-training configurations. The recorded histories confirm each inner learner received exactly 2,048 environment steps and each outer update used four task-adapted policies.
- Per-seed unique task coverage: seed 101 = 31/32 (task 8 not sampled), seed 202 = 27/32 (tasks 1,4,5,9,23 not sampled), seed 303 = 27/32 (tasks 3,19,23,28,29 not sampled). Per-seed selection counts ranged 1–5, 1–9, and 1–5 respectively. Across all three independent seeds, all 32 tasks were represented; aggregate task counts ranged 3–14.
- Task sampling is stochastic across outer iterations (Python random.Random(seed), random.sample of four task indices each iteration). Coverage gaps and count imbalance are compatible with 64 draws from a 32-task pool and do not by themselves establish a sampling implementation defect. Seed 202 shows the largest concentration (task 12 selected nine times), so finite-sample task imbalance remains a plausible variance contributor, not a proven explanation for Reptile's wrong-direction drink adaptation.
- Task-family marginals also varied by seed (e.g. water-center counts 30/34, 30/34, and 40/24 for centers (8,8)/(23,23)); no single configuration family was systematically omitted across all seeds. Combined coverage included every configured meta-training task.
- Conclusion: no gross task-index coverage bug found. The existing Run #65 artifacts do not contain the actual per-inner-update rollout/advantage telemetry needed to determine why PPO inner updates on sampled meta-training tasks move the drink action in an unhelpful direction. The next causal diagnostic would have to replay the exact inner PPO adaptation process while recording its task-local rollout/GAE/action gradients and outer-update contribution. That entails new optimizer steps (even if no checkpoint is saved), so it requires explicit user authorization before execution.
- All source and artifacts remain unchanged; this was analysis of existing Run #65 reports only. `main`, Production, website, browser simulation, and all checkpoints remain untouched.


## Section 124 — 2026-12-23: Run #96 instrumented Reptile inner PPO update audit

- Run #96 ID `51291446669`, URL https://github.com/zubod/neuroverse/actions/runs/51291446669; branch `feature/core-evolution`; trigger commit `b914fae6249ac92f687ff1b65fc2e5e33b9d156e872b42e3d3f7af9a94bcefb6`; completed successfully. Environment unit tests and Gymnasium checker passed. The instrumented inner-update audit job also passed; all unrelated training/diagnostic jobs were skipped.
- Artifact ID `17645930360`, name `neuro-core-reptile-inner-update-audit-b914fae6249ac92f687ff1b65fc2e5e33b9d156e872b42e3d3f7af9a94bcefb6`, 802,088 bytes, SHA-256 `15f8d1ba05bd0fec0d1ca409335f0b4f9dc8e97bcbf8b345dcd8e954c5e51a8b`. Contains three per-seed JSON reports and aggregate summary. Source protocol is explicitly described as a fresh instrumented replay of the Run #65 `train_reptile.py` protocol, not a bit-identical replay of Run #65.
- Experiment performed new PPO optimizer steps: 16 outer iterations × 4 task learners × 2,048 environment steps for each seed 101/202/303; 131,072 environment interactions per seed, 393,216 total; 192 task adaptations, 1,536 rollouts (256 transitions each). No checkpoint was saved or modified; no model was promoted. The immutable Run #65 checkpoints, `main`, Production, website, and browser simulation were not changed.
- Across 27,800 sampled drink-action (action 9) transitions, weighted mean raw GAE was -0.03923; only 34.68% of those drink samples had positive raw GAE. Per-seed weighted mean drink GAE: seed101 -0.05969 (28.06% positive), seed202 -0.02468 (38.39% positive), seed303 -0.03161 (38.09% positive). Thus all three fresh replay seeds show a negative aggregate advantage signal for sampled drink actions, though positive samples exist and the magnitude varies by seed.
- Mean action-head drink-row gradient norm per rollout (diagnostic PPO clipped-surrogate gradient restricted to sampled action-9 transitions) was 0.2352/0.1756/0.1835 for raw advantages and 1.0038/1.1765/1.1073 for rollout-normalized advantages in seeds 101/202/303 respectively. These are gradient magnitudes, not signed directional projections. Task-specific adapted-minus-meta drink-row delta norms were nonzero; mean Reptile outer drink-row delta norms were 0.00667/0.00809/0.00758 by seed. The report stores norms, not enough signed/state-conditioned information to determine whether each task pushes drink logits up or down in relevant states.
- Interpretation: this audit provides direct evidence that the inner PPO rollouts often assign negative GAE to sampled drink actions, a plausible contributor to the learned suppression of drinking. It does not prove that this is the sole cause or distinguish failed distant attempts from useful near-water attempts, nor does it identify the signed contribution of each task to the meta-update. Gradient metrics are a rollout-level clipped-surrogate diagnostic, not exact per-minibatch optimizer-gradient traces. No definitive root cause established.
- This experiment was within the user's explicit authorization to replay instrumented inner PPO adaptation. It did perform optimizer steps and environment interactions for learning diagnostics, but saved no checkpoints and promoted no model. All work remains on `feature/core-evolution`.


## Section 125 — 2026-12-23: State-conditioned Reptile inner PPO audit prepared; Run #99 queued

- Following explicit user authorization, created `experiments/embodied-agent/diagnose_reptile_state_conditioned_inner.py` (script commit `8e1301c1362114c14a058c2a041c030fc619871a7df5944228f0dbbdb9199184`) and added a dedicated workflow job in `.github/workflows/embodied-agent.yml` (workflow commit `a27b4c82fb89068f93ab001823f22d7aa2e5183aa07b7784879c64cf1ddc746e`). Trigger commit `d7cb01dc8705f63f5b00b58d354603ad57fd7facfdaf259dd3b92594ebb1903a`.
- Run #99 ID `51300624435`, URL https://github.com/zubod/neuroverse/actions/runs/51300624435; branch `feature/core-evolution`; status last checked `pending`. Run #97 ID `51300588488` was still running its environment-test job (Python setup step in progress), so Run #99 had not yet acquired jobs. The workflow-file-only Run #98 was cancelled as a superseded push; it performed no diagnostic experiment.
- Intended protocol: fresh Run65-protocol replay, 16 outer iterations × 4 task learners × 2,048 inner steps for seeds 101/202/303. It records GAE and signed clipped-surrogate gradient with respect to the drink-action logit by thirst/distance cell; compares drink probability/log-odds before and after each inner adaptation on identical rollout observations; and separately measures the actual Reptile outer update on those same observations.
- Gradient values are explicitly rollout-level analytical clipped-surrogate diagnostics, not exact per-minibatch optimizer traces. State bins use thirst <35/35–70/>=70 and water distance <=1/2–4/5–10/>10. Water-distance observation encoding had already been independently validated against environment coordinates in Run #93.
- The script marks optimizer steps as performed, but saves no checkpoints, modifies no existing checkpoints, and promotes no model. This is a fresh protocol-matched replay, not a bit-identical reproduction of Run #65. No results are claimed until Run #99 actually starts, completes, and its artifact is inspected.
- All changes remain isolated to `feature/core-evolution`; `main`, Production, website, browser simulation, and immutable Run #65 checkpoints are untouched.


## Section 126 — 2026-12-23: Run #99 state-conditioned Reptile inner PPO audit completed

- Run #99 ID `51300624435`, URL https://github.com/zubod/neuroverse/actions/runs/51300624435; branch `feature/core-evolution`; trigger commit `d7cb01dc8705f63f5b00b58d354603ad57fd7facfdaf259dd3b92594ebb1903a`; completed successfully at 2026-12-23T09:49:18Z. Environment unit tests, Gymnasium checker, script compilation, and the dedicated state-conditioned inner-update audit all passed. Unrelated training/diagnostic jobs were skipped. Run #97 also completed successfully; it only ran environment tests, with other jobs skipped.
- Artifact ID `17649356785`, name `neuro-core-reptile-state-conditioned-inner-audit-d7cb01dc8705f63f5b00b58d354603ad57fd7facfdaf259dd3b92594ebb1903a`, 2,554,990 bytes; SHA-256 `9f22fc370390c8b186e2b454f39181b33bd02638ec2bc8b9ae9627c7917c5fc4`. Downloaded archive hash independently matches GitHub's artifact digest. It contains per-seed JSON reports for seeds 101/202/303 and a 19.95 MB aggregate summary.
- Fresh instrumented replay of the Run #65 `train_reptile.py` protocol (not a bit-identical replay): 16 outer iterations × 4 task learners × 2,048 inner environment steps per seed; 131,072 interactions per seed, 393,216 total; 192 task adaptations and 1,536 rollouts. Across all rollouts, 27,800 sampled drink-action (action 9) transitions were recorded.
- Weighted mean raw GAE for drink samples by seed was -0.05969 (seed101; 28.06% positive), -0.02468 (seed202; 38.39% positive), and -0.03161 (seed303; 38.09% positive). All three seeds retain a negative aggregate advantage for sampled drink actions.
- State-conditioned GAE is not uniform: at water distance >10, mean drink GAE was negative at all thirst bands (low -0.03019, mid -0.01997, high -0.07780). At distance 5–10 it was also negative in all thirst bands (low -0.02917, mid -0.01746, high -0.08184). At distance 2–4 it was close to zero for low/high thirst (-0.00358/-0.00295), but positive for mid thirst (+0.02906; 50.57% positive drink samples). Thus distant drink attempts receive a consistently unfavorable learning signal, while some nearer-state samples can be favorable. These are aggregate replay statistics, not independent replications of a trained model.
- On identical rollout observations, inner PPO adaptation reduced mean drink probability in every observed thirst/distance cell: approximately 0.081–0.084 before adaptation to 0.052–0.056 after; weighted log-odds change ranged from -0.465 to -0.528. The suppression was broad across distance bands rather than selectively suppressing only far-water actions. The actual Reptile outer update caused a smaller additional broad decrease: mean probability roughly 0.081–0.084 to 0.079–0.081, with log-odds changes around -0.033 to -0.037.
- Interpretation: the audit supports a plausible mechanism: PPO inner updates see many drink samples from distant states with negative GAE, and the resulting adaptation suppresses drink probability across state cells, including nearer states. This may explain why Reptile fails to acquire a useful water-seeking policy. It does not establish a unique root cause: the gradient is an analytical per-transition clipped-surrogate derivative on rollout data, not exact per-minibatch optimizer traces; task sampling, normalization, reward shaping, and the interaction of inner updates with the Reptile outer update may also contribute. No definitive causal claim or model-quality improvement is established.
- The report explicitly records `training_performed=true` and `optimizer_steps_performed=true`: this diagnostic did perform new optimizer steps and environment interactions for learning. It saved no checkpoints, modified no existing checkpoints, and promoted no model. Immutable Run #65 checkpoints, `main`, Production, website, and browser simulation remain untouched. All source changes and the continuity-log update are confined to `feature/core-evolution`.


## Section 127 — 2026-12-23: PPO mechanics audit prepared

- Following the user's approval to continue the Reptile investigation, added experiments/embodied-agent/diagnose_reptile_ppo_mechanics.py and a dedicated reptile-ppo-mechanics-audit workflow job, both isolated to feature/core-evolution.
- The audit is designed to replay the Run #65 Reptile protocol on seeds 101/202/303 (16 outer iterations × 4 task learners × 2,048 inner steps per seed), without saving checkpoints or promoting a model.
- It records the actual state/action distribution and per-step reward-component deltas. It reconstructs the exact NumPy minibatch permutations that Stable-Baselines3 PPO will consume, calculates per-minibatch advantage normalization using sample standard deviation, and restores NumPy RNG state before PPO training so the instrumentation does not alter the learner's minibatch order.
- It compares raw-advantage and actual-minibatch-normalized analytical drink-logit descent contributions on the pre-update policy snapshot. These are rollout-end analytical estimates, not exact post-update optimizer gradients. It also calculates an immediate-reward counterfactual removing only the invalid-action penalty before clipping; this is reward attribution, not a separately trained reward-ablation model.
- The replay performs new PPO optimizer steps under the user's explicit approval. It saves no checkpoints, modifies no existing checkpoints, and promotes no model. No results are claimed before the workflow and artifact are checked.
- main, Production, website, browser simulation, and immutable Run #65 checkpoints remain untouched.

- Trigger commit 6c2fb0a76744c49023c2a82d4ba2e619e7adaef4b7490edfecaf9a30928327de created Run #103 (ID 51306995383, https://github.com/zubod/neuroverse/actions/runs/51306995383). At the latest check, Run #103 was pending with its Environment tests job queued. Earlier push runs #100 completed successfully with environment tests only; #101 and #102 were cancelled as superseded pushes and did not execute the audit. The dedicated audit job has not started yet; no diagnostic results are claimed.


## Section 128 — 2026-12-23: Run #105 PPO mechanics audit completed; reward-counter instrumentation caveat found

- Run #103 (ID 51306995383) failed in the first rollout because `MechanicsCallback` lacked `_component_previous`. The initialization was added in commit `baade3d9e1d56edfa1c8b0991b9e3948b767cfd2fde75600a5188916553deca0`. Run #104 (ID 51333957833) was the generic push run and did not execute the dedicated audit. The intended trigger commit `3b9f28a455dd745353a75d09fb61039618166a51e15902e6766147c8c4a06dee` started Run #105 (ID `51333982761`), https://github.com/zubod/neuroverse/actions/runs/51333982761.
- Run #105 completed successfully. Environment unit tests and Gymnasium checker passed; the dedicated “Audit PPO minibatch normalization, action-state sampling, and reward components” job passed. All unrelated training/diagnostic jobs were skipped.
- Artifact ID `17663701590`, name `neuro-core-reptile-ppo-mechanics-audit-3b9f28a455dd745353a75d09fb61039618166a51e15902e6766147c8c4a06dee`, 2,014,545 bytes; SHA-256 `186209ff3e34295ea7dac7ff5fbe96c938f10059f0992998372a3fa85f9bf5b8`. Contains aggregate JSON and per-seed reports. The report confirms 16 outer iterations × 4 task learners × 2,048 inner steps per seed (101/202/303), 131,072 environment steps per seed, 393,216 total, 512 rollouts per seed, and 27,754 sampled drink actions.
- The exact Stable-Baselines3 minibatch permutations were reconstructed and NumPy RNG restored before PPO training. Maximum pre-update policy-ratio absolute error from 1.0 was below 1e-6 for all seeds, supporting alignment of the pre-update policy snapshot. Advantage normalization was indeed per minibatch. Weighted mean raw drink-action GAE in far-water (>10) states was negative in all thirst bands: low -0.0300, medium -0.0201, high -0.0778. At distance 5–10 it was also negative: low -0.0289, medium -0.0174, high -0.0820. This supports that sampled distant drink actions commonly carry an unfavorable learning signal; it does not alone establish the complete cause of Reptile failure.
- **Important instrumentation defect discovered during artifact review:** `_component_previous` is cleared at every rollout end, but environment episodes can continue across rollouts and reward components / `water_drunk` are cumulative episode counters. Consequently, the first transition of a rollout can absorb all reward-component increments accumulated earlier in that still-running episode, and can falsely count an earlier successful drink as a success on that first transition. This explains the impossible reported “successful drinks” in distance 2–4 bins despite the environment only allowing drinking at Manhattan distance <=1. Therefore the report's per-state successful/failed drink counts, reward-component averages, and invalid-penalty counterfactual are **not valid** and must not be used. The raw GAE, action counts, minibatch normalization statistics, and policy-ratio checks do not depend on these cumulative-counter deltas and remain usable, subject to normal replay limitations.
- The audit performed optimizer steps and 393,216 environment interactions for diagnostics, but saved no checkpoints, modified no existing checkpoints, and promoted no model. All changes remain on `feature/core-evolution`; `main`, Production, website, browser simulation, and immutable Run #65 checkpoints remain untouched.
- Next corrective step, if authorized: preserve cumulative reward/water counters across rollout boundaries and reset them only on episode termination/reset, then rerun the same mechanics audit before drawing conclusions about reward shaping or successful-drink attribution.


## Section 129 — 2026-12-23: Run #112 PPO mechanics audit completed with observation alignment and episode-scoped counters

- Run #112 ID `51345006993`, URL https://github.com/zubod/neuroverse/actions/runs/51345006993; branch `feature/core-evolution`; trigger commit `bd694ae878eb8190ae27a8e7cb5a046021045684bbd774ac05133b4451fef12a`; completed successfully. Environment unit tests, Gymnasium checker, compilation, instrumented PPO mechanics replay, and artifact upload all passed. The dedicated audit job ran (unlike Runs #110/#111, which only ran environment tests); unrelated training/diagnostic jobs were skipped.
- Artifact ID `17666668956`, name `neuro-core-reptile-ppo-mechanics-audit-bd694ae878eb8190ae27a8e7cb5a046021045684bbd774ac05133b4451fef12a`, 2,010,138 bytes; SHA-256 `af9dbeea365f9b599034a8562f2ac6b623f1585bb146118a455ecbf79129fdef`. Downloaded archive hash independently matches GitHub's artifact digest. Contains aggregate summary and per-seed JSON reports for seeds 101/202/303.
- Fresh instrumented replay of the Run #65 `train_reptile.py` protocol (not bit-identical replay): 16 outer iterations × 4 task learners × 2,048 inner PPO steps per seed; 131,072 interactions per seed, 393,216 total; 512 rollouts per seed; 27,800 sampled drink actions (action 9) total. The report confirms PPO per-minibatch advantage normalization; reconstructed policy-ratio max absolute error from 1.0 was 4.77e-7 across seeds. Exact NumPy minibatch permutations were reconstructed and RNG restored before PPO training.
- **The two key instrumentation checks now pass:** callback raw pre-action observations are asserted equal to the corresponding RolloutBuffer observations (`rtol=0`, `atol=1e-7`); cumulative water-counter deltas are preserved across rollout boundaries and reset only when an environment episode ends. Each positive water-counter delta is asserted to correspond to action 9 and true nearest-water-cell Manhattan distance <=1, calculated from raw pre-action coordinates and the environment's water cells. This is intentionally distinct from the policy-observed distance channel to the selected `_water_target()`; therefore a successful drink may be in the model-observed `near_2_4` bin while still being adjacent to another valid water cell.
- Across all three seeds, 27,800 drink actions were recorded: 246 verified successful drinks and 27,554 failed attempts. By policy-observed distance bin, >10 had 21,183 drink actions / 0 successes and mean raw drink GAE -0.04262; 5–10 had 5,037 / 0 and mean GAE -0.04076; 2–4 had 1,580 / 246 and mean GAE +0.01098. These results are pooled over the three replay seeds; the state distance bins describe distance to selected target, not nearest water cell.
- Mean immediate drink reward by observed-distance bin: >10 -0.02022; 5–10 -0.01998; 2–4 -0.00055. The invalid-action component averages about -0.006 per failed attempt in far/mid bins. Removing only that component before reward clipping yields an immediate-reward counterfactual, not a separately trained PPO run and not a causal estimate of what the learned policy would become. The reward components are now episode-counter deltas assigned to the correct pre-action transition.
- Minibatch-normalized advantage statistics are per actual PPO minibatch; the pre-update policy ratio check supports snapshot alignment. Gradient/descent summaries remain analytical diagnostics on rollout policy snapshots, not exact post-update minibatch optimizer-gradient traces. This replay is fresh and protocol-matched, not a bit-identical reproduction of Run #65.
- The report explicitly records `training_performed=true`, `optimizer_steps_performed=true`, `checkpoints_saved=false`, `checkpoints_modified=false`, and `models_promoted=false`. The diagnostic therefore performed 393,216 environment interactions and new PPO optimizer steps, but saved or promoted no model. Immutable Run #65 checkpoints, `main`, Production, website, and browser simulation remain untouched. All source changes and this continuity-log update remain on `feature/core-evolution`.
- Conclusion: the audit now has internally consistent observation alignment, action-to-water success validation, and episode-scoped reward attribution. It supports that many drink attempts from states far from the selected water target fail and carry negative GAE/reward, while attempts in the nearer target bin include verified successful drinks and a slightly positive pooled mean GAE. This is evidence for a learning-signal / reward-credit-assignment problem worth investigating, not proof of a unique root cause or proof that removing the invalid-action penalty would solve Reptile's adaptation failure.


## Section 130 — 2026-12-23: Controlled Reptile water-reward shaping experiment prepared

- Following the user's approval, added an isolated experiment on `feature/core-evolution`: `experiments/embodied-agent/experiment_reptile_reward_shaping.py`.
- The source audit established that the existing `invalid_action=-0.006` component is applied whenever `last_action_success == 0`, not only to failed drink attempts. Therefore the experiment preserves the original reward as a baseline and compares two additional potential-based water-navigation shaping strengths: coefficients 0.20 and 0.40.
- Shaping uses the true nearest water-cell Manhattan distance, `Phi(s)=-distance/62`, and `F(s,s')=coefficient*(0.99*Phi(s')-Phi(s))`. True terminal states use zero next-state potential; time-limit truncations retain their state potential. The baseline coefficient is exactly zero and must reproduce the original environment reward.
- All three conditions use the Run-65 Reptile meta-training schedule (16 outer iterations × 4 task learners × 2,048 inner steps), seeds 101/202/303, and identical task-sampling logic. Each resulting meta-initialization is evaluated frozen and after 10,240 adaptation steps on each of four held-out tasks. Both frozen and adapted evaluations use the original unshaped environment; only the relevant training/adaptation environments receive their assigned shaping variant.
- Added regression tests for positive shaping when moving toward water, negative shaping when moving away, and exact reward preservation at coefficient zero. The dedicated workflow job compiles the experiment, runs these tests, executes all three variants, and uploads JSON reports.
- The experiment performs new PPO optimizer steps and environment interactions, as explicitly approved for this controlled reward-shaping investigation. It does not write or modify immutable Run-65 checkpoints, does not promote any model, and does not change `main`, Production, the website, or the browser simulation.
- The source and workflow are prepared; no experiment result is claimed until the dedicated workflow run completes and its uploaded artifact is inspected.



## Section 131 — 2026-12-23: Run #117 reward-shaping test corrected; rerun triggered

- Run #117 ID `51348223883` failed before training: compilation and environment tests passed, but one of three reward-shaping unit tests failed. The failing test used action 2 while assuming it meant movement `(+1,+1)`; in the actual `MOVE_VECTORS` mapping action 2 is `(+1,-1)`. The supposed “move away” therefore did not increase nearest-water distance, and the discount term produced a small positive shaping value (`+9.6774e-05`). The “move toward” test also used the wrong direction and was not a valid directional assertion.
- Corrected both directional tests to use action 7, whose verified movement vector is `(+1,+1)`: from (4,4) it reduces distance to water; from (10,10) it increases distance. The coefficient-zero reward-preservation test is unchanged. No production/environment behavior or training algorithm was changed.
- Correction commit: `effeec49ac2178b54d5d0dba887178f1a7c47ded1678f2ee9c74a06d90780193` on `feature/core-evolution`; commit message includes the dedicated experiment trigger marker. A new workflow run is expected from this commit; its status and test results must be checked before claiming the experiment has started.
- Run #117 performed no PPO training/optimizer steps, saved no artifact, and changed no checkpoint. Run #65 checkpoints, `main`, Production, website, and browser simulation remain untouched.


## Section 132 — Run #118 potential-based water reward-shaping experiment results

- Run #118 ID `51349452444`, branch `feature/core-evolution`, head `effeec49ac2178b54d5d0dba887178f1a7c47ded1678f2ee9c74a06d90780193`; conclusion `success`. Environment tests, compile, all reward-shaping unit tests, three-variant training, and artifact upload passed.
- Artifact ID `17672100470`, name `neuro-core-reptile-reward-shaping-effeec49ac2178b54d5d0dba887178f1a7c47ded1678f2ee9c74a06d90780193`, 118,690 bytes; SHA-256 `f03287976db9fd1bc698b4e30c32f8cebcfb6d8549f3ea9ff8868beb6e9d453e`. Downloaded ZIP integrity verified against GitHub digest. Contains aggregate summary and 9 per-seed JSON reports.
- Controlled fresh replay: Run65 meta-training schedule, same task schedule and seeds101/202/303 across baseline and coefficients0.20/0.40; 16 outer iterations ×4 learners ×2048 inner steps per seed; 393,216 meta-training interactions per variant; adaptation10,240 steps/task; 20 eval episodes per each of four held-out tasks. All frozen/adapted held-out evaluations used the original unshaped environment.
- Aggregate adapted held-out metrics (seed-averaged over 4 held-out tasks):
  - Baseline: survival140.954, water drunk0.358, failed drink attempts0.725, mean water distance23.237, return−2.019.
  - Potential coefficient0.20: survival140.737, water drunk0, failed attempts1.425, mean water distance20.327, return−1.866.
  - Potential coefficient0.40: survival140.737, water drunk0, failed attempts0, mean water distance21.304, return−2.116.
- Frozen held-out metrics: baseline return−2.627, water0, distance27.614; coefficient0.20 return−2.628, water0, distance27.637; coefficient0.40 return−2.321, water0, distance25.756.
- Interpretation: shaping improves approach/navigation distance modestly (especially coefficient0.20 after adaptation) and coefficient0.20 improves aggregate return versus baseline, but neither shaped variant achieves any successful water consumption after adaptation. Baseline has a small amount of water consumption, driven by seed202. Coefficient0.40 does not improve adapted return. Thus this potential shaping is not a solution to Reptile's water-use/adaptation failure; it is a partial navigation signal only. No causal claim that reward shaping alone explains the broader failure.
- Run reports confirm `training_performed=true`, `optimizer_steps_performed=true`, `checkpoints_saved=false`, `checkpoints_modified=false`, `models_promoted=false`, and `production_or_browser_simulation_changed=false`. No Run65 checkpoint, main, Production, website, or browser simulation changed.


## Section 133 — 2026-12-23: Run #112 water-distance attribution inconsistency identified

- A read-only review of the exact Run #112 source commit (bd694ae878eb8190ae27a8e7cb5a046021045684bbd774ac05133b4451fef12a) and its downloaded artifact found an internal contradiction that was not caught by the prior audit.
- In environment.py, observation channel 12 encodes _water_target() distance. _water_target() selects the minimum Manhattan-distance cell from the same six cells returned by _water_cells(). The drink action succeeds only when the minimum Manhattan distance to those same cells is <=1. Therefore decoded observation distance and the success-rule distance must be equal, and a successful drink cannot occur in the near_2_4 bin.
- Nevertheless, Run #112 artifact reports 246 successful drinks in near_2_4 (92 in seed101, 71 in seed202, 83 in seed303) and no adjacent_le1 state bins. This conflicts with the environment implementation and the callback's claimed geometry assertion. Do not rely on Run #112's successful/failed drink counts by distance bin, or on its interpretation that successful actions occurred in near_2_4, until this discrepancy is resolved.
- The raw observation-to-RolloutBuffer alignment assertion, action counts, policy-ratio check, and state-binned GAE calculations are separate checks and are not automatically invalidated by this specific counter/geometry contradiction. Reward-component attribution remains provisional pending a direct per-transition geometry assertion.
- Added a full-grid unit test in test_environment.py checking that observation channel 12 and the water direction vector encode the same nearest-cell Manhattan distance for all 1,024 positions (WORLD_SIZE=32).
- Added an explicit per-transition assertion to diagnose_reptile_ppo_mechanics.py comparing decoded observation distance with nearest-cell geometry before binning or success attribution. If the mismatch occurs in a future replay, the audit will stop rather than emit misleading grouped results.
- Changes are isolated to feature/core-evolution. These commits only modify tests, diagnostic assertions, and this continuity log; they do not alter environment behavior, run PPO/optimizer steps, save or modify checkpoints, or change main, Production, website, or browser simulation. The environment-test workflow result is still pending and must be checked before claiming validation.

- Correction to Section 133: the world is 32×32, so the full-grid geometry test covers 1,024 positions, not 4,096. The test itself iterates over WORLD_SIZE and passed in Run #119/#120.

- CI verification: Run #119 (commit 1354333...) and Run #120 (commit e0fbbf6...) both completed successfully; environment unit tests and Gymnasium checker passed. Their conditional PPO audit jobs were skipped, so the new per-transition assertion has not yet been exercised in a full audit replay.
- Added an exhaustive drink-rule test over all 1,024 world positions: action 9 must succeed exactly when the nearest water-cell Manhattan distance is <=1. Run #121 was queued for this test. Also extended the full-grid observation test to verify that x/y channels decode back to their exact grid coordinates. These checks are test-only and do not train or change environment behavior.
- The Run #112 contradiction is not yet resolved. Since the prior callback already guarded successful drink events against reconstructed distance >1, the reported near_2_4 successes imply a mismatch between the distance used for grouping and the geometry used for success validation, or a data/alignment issue. The new assertion checks observation-distance vs reconstructed geometry, while the coordinate round-trip test checks the coordinate encoding. A dedicated replay with optimizer steps would still be needed to confirm the exact failure path; no such replay has been started.

- Run #121 (`51357520227`, commit d448004...) completed successfully: environment unit tests, exhaustive 1,024-position drink-success geometry test, and Gymnasium checker all passed. This validates the environment's observation-distance and drink-success geometry independently of PPO audit callback bookkeeping.
- Added x/y coordinate round-trip assertions to the full-grid observation test. The first workflow for that commit (#122) was cancelled after the branch advanced; the subsequent Run #123 (commit e9a1401...) is pending and includes those assertions plus a callback-action vs RolloutBuffer alignment guard in the PPO audit script.
- Added `_step_actions` capture and exact action-array comparison at each rollout end. This closes a previously untested alignment link: the success event is attributed in callback order, while state bins and PPO probabilities are grouped using RolloutBuffer order. The new guard will fail loudly if those action sequences differ. No training has been started.


## Section 134 — 2026-12-23: разрешён полный PPO mechanics replay для проверки Run #112

- Пользователь явно разрешил запустить ранее ожидавшее подтверждения диагностическое воспроизведение протокола Run #65.
- Запускается только dedicated workflow job `reptile-ppo-mechanics-audit` с trigger marker `[reptile-ppo-mechanics-audit]`. Протокол: 16 outer iterations ×4 task learners ×2048 inner PPO steps, seeds101/202/303; ожидается 393,216 environment interactions и реальные PPO optimizer updates.
- Запуск включает актуальные строгие проверки: per-transition decoded observation water-distance против геометрии ближайшей water-cell; callback actions против `RolloutBuffer.actions`; ранее существующие проверки callback observations против buffer observations, water counter deltas и успешного питья.
- Скрипт выполняет replay и формирует диагностические JSON-отчёты, но не сохраняет и не изменяет checkpoints. Не выполняется promotion. Не меняются Run #65 immutable checkpoints, main, Production, сайт или браузерная симуляция.
- Результаты считаются подтверждёнными только после успешного завершения workflow и проверки загруженного artifact; если assertions выявят несоответствие, анализировать точную первую ошибку, не интерпретировать частичный отчёт как завершённый аудит.


## Section 135 — 2026-12-23: Run #124 PPO mechanics replay completed; distance-bin contradiction persists

- User explicitly authorized the full diagnostic replay. Run #124: https://github.com/zubod/neuroverse/actions/runs/51361531875; run ID `51361531875`; head commit `16001dcaa61f59487ca61955bf73b60694fb3efef95e1f046649a8a59f705741`; workflow conclusion success.
- Environment tests and Gymnasium checker passed. Dedicated job “Audit PPO minibatch normalization, action-state sampling, and reward components” passed, including compile, instrumented replay, artifact upload. All unrelated jobs skipped.
- Artifact ID `17673898798`, size 2,009,965 bytes, SHA-256 `2b73007b68abb80a2bbbf3c73d3017377c0fbf30fb0ee5c1ad1e64d34c04eefc`; downloaded to `/mnt/data/run124_ppo_mechanics_audit.zip`; local SHA-256 matched GitHub digest. ZIP integrity and four JSON files verified.
- Fresh instrumented replay of Run65 protocol (not bit-identical replay): 16 outer iterations ×4 task learners ×2048 inner PPO steps, seeds101/202/303; 393,216 environment steps total, 512 rollouts and 131,072 transitions per seed. PPO optimizer steps performed.
- Assertions passed: raw callback observations equal RolloutBuffer observations; callback actions equal RolloutBuffer actions; decoded observation channel12 distance equals reconstructed nearest water-cell Manhattan distance at every callback transition; every successful water-counter increment corresponds to action DRINK and true nearest water distance <=1. Max PPO policy ratio error from1 <1e-6.
- No checkpoints saved or modified; no models promoted; no Production/browser simulation changes.
- **Critical unresolved contradiction remains in the output aggregation:** summary still reports 246 successful drinks under `near_2_4` (distance2–4) and zero under `adjacent_le1`, despite per-transition geometry assertion and success guard passing. Per seed near_2_4 successes: seed101=92, seed202=67, seed303=87; total246. This cannot be reconciled with the asserted distance/success invariants and must not be interpreted as valid state-conditioned success counts. The new guards do not yet establish correct association of the per-transition success flags with flattened RolloutBuffer indices / state-cell keys. Investigate aggregation alignment in a read-only manner before another optimizer replay.
- Do not infer Reptile root cause or design training changes from the contradictory state-cell success counts. Next safe step: instrument/export a small set of raw transition tuples (callback index, env index, x/y, raw obs[12], decoded distance, action, water counter before/after, success flag, flattened buffer index, state-cell key) and assert their exact index mapping; avoid another full PPO replay until a read-only/static explanation is found or user approves another replay.


## Section 136 — 2026-12-23: Paired food-scarcity comparison approved and prepared

- Пользователь предложил проверить, не маскировало ли прежнее обилие растений трудности с поиском/употреблением еды, и явно разрешил провести проверку одновременно для Reptile и PPO.
- Read-only review of `train_transfer.py` confirmed previous meta-training tasks used 45 or 90 plants, while held-out tasks used 65 or 110. Water remains six cells. Successful eating reduces hunger by up to 30 points per action; successful drinking reduces thirst by 24. Plants also retain biomass and regrow. Thus food availability was structurally much higher than water availability in prior tasks.
- Added isolated `experiment_resource_scarcity.py` and a dedicated workflow job, both only on `feature/core-evolution`.
- Paired task design: same water centers, toxicity, hunger_rate=0.50, thirst_rate=0.50, training seeds, initial environment seeds, and evaluation episode seeds; only plant_count differs (12 scarce vs 65 abundant). Two water centers × two food levels × three Run-65 seeds. 20 evaluation episodes per task/model/phase.
- Both immutable Run-65 initializations are tested: Reptile and multi-task PPO. Each is evaluated frozen and after an equal 10,240-step online adaptation budget. This is adaptation/evaluation using existing Run-65 checkpoints, not a fresh meta-training run.
- The experiment performs PPO optimizer steps during adaptation, as explicitly authorized for this comparison. It does not save or modify checkpoints, promote models, or change main, Production, the website, or browser simulation.
- Workflow trigger marker: `[resource-scarcity-reptile-ppo]`. Results are not yet claimed; verify the workflow conclusion and inspect the uploaded artifact before interpreting outcomes.


## Section 137 — 2026-12-23: PPO transfer benchmark and Reptile adaptation-dynamics audit prepared

- После Run #127 пользователь подтвердил продолжение проверки: выяснить причину деградации/схлопывания поведения Reptile и независимо проверить способность PPO адаптироваться на новых held-out задачах.
- Повторный разбор Run #127 episode-level action histograms выявил, что Reptile после 10,240 шагов адаптации в нескольких seed/task почти полностью выбирает одно-два направления движения; в условиях 12 растений в большинстве групп не делает ни одного eat/drink action. В отдельных задачах с 65 растениями появляются eat actions, но успешное питьё для Reptile остаётся нулевым. Это согласуется с проблемой коллапса/узкой концентрации политики, но пока не устанавливает причину.
- Создан experiments/embodied-agent/diagnose_adaptation_dynamics.py: повторная адаптация неизменённых Run-65 Reptile и PPO checkpoint-ов на тех же четырёх ресурсных конфигурациях, три seed, фиксированные evaluation seeds; контрольные бюджеты 0/1,024/5,120/10,240 шагов. Отчёт включает action histograms, средние categorical action probabilities (в том числе при высокой жажде и близости к воде), survival/food/water/return и episode-level details. Скрипт не сохраняет/изменяет исходные Run-65 checkpoints и не продвигает модели.
- В том же commit включается уже существующий отдельный [meta-learn] benchmark train_transfer.py: три независимые PPO meta-initializations (150,000 шагов каждая) на 32 training task configurations; сравнение frozen initialization, online-adapted policy и random-initialized scratch policy на четырёх held-out задачах и одинаковых бюджетах 0/1,024/5,120/10,240. Это отдельная проверка PPO fast adaptation/transfer, а не утверждение о полноценном Reptile.
- Добавлен workflow job [reptile-adaptation-dynamics], который скачивает immutable Run-65 artifact 17614452869, компилирует аудит, выполняет instrumented adaptation replay и загружает JSON artifact. Изменён только workflow в feature/core-evolution.
- Commit с маркерами [meta-learn] и [reptile-adaptation-dynamics] запускает оба независимых benchmark jobs после прохождения Environment tests. Ожидать завершения и проверять artifacts; подготовка к запуску не является результатом.
- Новые PPO optimizer steps будут выполнены в изолированных GitHub Actions jobs. Transfer benchmark сохраняет только собственные экспериментальные checkpoints в Actions artifact; адаптационный аудит сохраняет только диагностические JSON. Run-65 immutable checkpoints используются как read-only source; main, Production, сайт и browser simulation не меняются.

## Section 138 — 2026-12-23: Run #129 checkpoint-path failure and isolated correction

- Run #129 (`51371698139`) started on `feature/core-evolution`. Environment tests passed (unit tests and Gymnasium checker).
- The Reptile/PPO adaptation-dynamics job downloaded immutable Run-65 artifact `17614452869` and verified its SHA-256 digest `6d2e0b17fcb41bd7844dbfc6f47006184c4bba9ead4873f9cd893f68d5f349be`, but failed before evaluation because `actions/download-artifact@v4` placed the archive contents inside an artifact-name subdirectory while the script expected checkpoints directly under `artifacts/run65`. This is a path-resolution error, not a model result.
- Corrected only `experiments/embodied-agent/diagnose_adaptation_dynamics.py` on `feature/core-evolution`: if checkpoints are not found at the download root, it now detects the nested artifact directory and resolves the checkpoint root there.
- Correction commit: `872a4b4edb7f7527111ce4f2b1b45fa70e628951109734685b858cd281657f07`; it triggers Run #130 with marker `[reptile-adaptation-dynamics]` only, avoiding a duplicate PPO transfer-training job.
- At the time of this note, Run #129 PPO transfer/fast-adaptation job was still in progress; no benchmark result is claimed. Run #130 was pending; its job and final artifact must be checked before interpreting Reptile/PPO dynamics.
- No Run-65 checkpoints, main, Production, website, or browser simulation were changed.

## Section 139 — 2026-12-23: Run #129 PPO transfer benchmark results; Run #130 audit pending

- Run #129 (`51371698139`) is completed with overall conclusion `failure` because its independent Reptile/PPO adaptation-dynamics job failed on the nested artifact path. Environment tests passed; the PPO transfer/fast-adaptation job itself completed successfully.
- Transfer artifact `17680052339`, file `run129_transfer.zip`, size 2,532,233 bytes, SHA-256 `131bdcccd9173ff59d174673c24f284a5a5e9d8ab3832006ab16260441d198a2`. Archive contains `transfer_adaptation_summary.json`, per-seed JSON, three meta-policy checkpoints and 12 adapted task checkpoints. All three 150,000-step meta-training checkpoints reloaded and verified.
- Protocol: 3 independent seeds (101/202/303), 32 training task configurations, 4 held-out task configurations, 20 evaluation episodes per task/checkpoint, budgets 0/1,024/5,120/10,240. Compared frozen meta policy, meta-initialized PPO adapted online, and random-initialized PPO trained online on equal interaction budgets.
- Across 12 seed/task groups at 1,024 steps, meta-initialized PPO vs frozen meta policy: return delta +0.080, survival +2.946 steps, water drunk +2.829, water distance -1.375. At 5,120: return +0.009, survival +7.879, water drunk +4.204, distance -0.575. At 10,240: return -0.163, survival +16.317, water drunk +0.475, distance -2.238. Thus longer adaptation increased survival but did not improve aggregate return; adaptation is not monotonically beneficial.
- Against scratch PPO at 10,240, meta-initialized PPO was better on aggregate return by +0.809, survival by +20.267 steps, water drunk by +1.667 and final water distance by -12.154. However, the effect varied sharply by seed: seed101 return deltas vs scratch were negative on all four tasks (-0.150, -1.362, -0.409, -0.077), while seeds202 and303 were mostly positive. This supports transfer advantage over scratch in aggregate, but not robust fast adaptation across independent seeds; acceptance criterion is not passed.
- The aggregate return at 10,240 for meta-adapted PPO (-1.243) was worse than frozen meta policy (-1.080), despite improved survival and water distance. Do not equate the aggregate scratch advantage with proven learning-to-learn. The benchmark provides promising but seed-sensitive transfer evidence, not proof of robust meta-learning.
- Run #130 (`51373227741`) was still in progress at the time of this note. Its environment tests passed; the corrected Reptile/PPO adaptation-dynamics job was actively running, with no report artifact yet. Await its completion and inspect its JSON before drawing conclusions about Reptile collapse or adaptation dynamics.
- No model was promoted; no immutable Run-65 checkpoints, main, Production, website, or browser simulation were changed.


## Section 140 — 2026-12-23: Run #130 Reptile/PPO adaptation-dynamics audit completed

- Run #130 (`51373227741`) completed with overall conclusion `success` on `feature/core-evolution`, commit `872a4b4edb7f7527111ce4f2b1b45fa70e628951109734685b858cd281657f07`. Environment tests passed. The corrected job `Trace Reptile/PPO action-policy dynamics during adaptation` passed all steps, including checkpoint download, audit compilation, policy-distribution tracing, and artifact upload. Other training/benchmark jobs were skipped intentionally; Run #130 did not launch a new PPO transfer-training run or Reptile outer-loop training.
- Artifact `17681260230`, `neuro-core-adaptation-dynamics-872a4b4edb7f7527111ce4f2b1b45fa70e628951109734685b858cd281657f07`, 308,749 bytes; SHA-256 `a7a754ac2976e398f6a998df48d2c83bb6d39bfe469e18d75234527abdf557be`. Downloaded and inspected archive: 12 seed/task JSON files plus `summary.json`. Source checkpoints are immutable Run-65 artifact `17614452869`. Protocol: seeds 101/202/303, four held-out resource-scarcity tasks, 20 evaluation episodes per phase, adaptation budgets 0/1,024/5,120/10,240 PPO optimizer environment steps.
- Reptile aggregate across 12 seed/task groups: mean successful water drinks stayed exactly 0.000 per episode at every budget. Mean drink-action probability in the high-thirst-and-near-water state fell from 0.0751 (frozen) to 0.0634 (1,024), 0.0394 (5,120), and 0.0217 (10,240); high-thirst-only probability similarly fell 0.0781 to 0.0209. Mean return moved from -2.763 to -2.604, -2.503, and -2.226, but survival remained approximately 163 steps and food intake remained very low (0.00, 0.11, 0.00, 0.32 per episode by budget). Water-distance metric varied and did not show a consistent monotonic trend. The lower return penalty does not establish useful water-seeking adaptation: the policy increasingly suppresses drinking and still never succeeds in drinking.
- PPO comparison across the same groups: mean successful drinks were 0.0125 (frozen), 0.0208 (1,024), 0.0125 (5,120), and 2.9917 (10,240) per episode; at 10,240, standard deviation across groups was high (9.0448). High-thirst-and-near-water drink probability averaged 0.0328, 0.0363, 0.0370, then 0.0861. The 10,240-step response was seed-sensitive: mean water drunk was 0.20 for seed101, 7.925 for seed202, and 0.85 for seed303; seed202's return worsened from -0.523 frozen to -1.026 adapted despite increased drinking/survival. PPO therefore shows a stronger state-conditioned drinking response than Reptile in this diagnostic, but the result is heterogeneous and not a robust general adaptation proof.
- Interpretation: this audit provides direct evidence that PPO inner adaptation applied to the Reptile initialization does not improve the intended water-seeking behavior on these held-out tasks; the drink probability declines and successful drinking remains zero. It does not isolate a unique causal mechanism, and it does not by itself prove or disprove all possible Reptile meta-learning designs. Combined with Runs #65/#127/#129, Reptile remains below the acceptance gate; PPO remains the stronger candidate, but its own fast-adaptation robustness is still unproven. Do not merge/promote a Reptile+PPO hybrid or discard the working PPO baseline on this evidence alone.
- Audit metadata explicitly reports optimizer steps were performed, but no checkpoints were saved, no source checkpoints modified, no models promoted, and no Production/browser simulation changed. Main and website were not changed. Continue experiments only in `feature/core-evolution`.


## Section 141 — 2026-12-23: exact root cause of Run #112/#124 water-distance category contradiction

- Read-only source audit identified a deterministic float32 boundary error in `diagnose_reptile_ppo_mechanics.py`, not a water-geometry error or callback/RolloutBuffer alignment failure. The environment encodes integer Manhattan distance in observation channel 12 as `unit(distance / (2 * (WORLD_SIZE - 1)))`, then stores the observation as float32. For true distance 1, decoding `(obs[12] + 1) * 31` yields approximately `1.0000008940696716`. The old `distance_bin()` used strict `x <= 1`, so distance-1 transitions were assigned to `near_2_4`; distance 0 remained in `adjacent_le1`.
- Environment semantics make this a complete explanation of the Run #112/#124 output: reset prevents starting on a water cell and movement into water cells is blocked, so an agent can drink only from a non-water cell at nearest-water distance exactly 1. The drink-success condition is true nearest distance <=1. Therefore all 246 successful drinks (seed totals 92/67/87) were valid adjacent drinks but were mis-binned by float32 round-trip error; zero in `adjacent_le1` was an artifact of the category boundary, not evidence that successful drinks occurred at distance 2–4. This reconciles the previously contradictory geometry, callback, action-buffer and aggregation assertions.
- Independent numerical check over all integer distances 0..62 confirmed the float32 encode/decode path and the exact boundary: distance 1 decodes to 1.000000894..., while distance 0 decodes to 0.0. The correct diagnostic fix is to verify the decoded metric is within 1e-4 of an integer and round it before categorical binning.
- Diagnostic-only fix committed to `feature/core-evolution`: `84f95b953def43f42837efefbdccacd7e4ea701a08170041daeba910ac996961`. Added exhaustive float32 regression coverage for all possible Manhattan distances 0..62 in `test_environment.py`, commit `6b99afe53a80dadae73ac014e38a4923243d93c2dfc61268da85f2ea9ff5c7ce`.
- Also corrected the adaptation-dynamics diagnostic's misleading `near_water` bucket: the former `obs[12] <= -0.50` condition actually selected distances 0..15, not adjacent/drinkable states. Future reports now distinguish `adjacent_water` (distance <=1) from `within_15_water`, preserve exact visited-distance histograms and per-distance action probabilities, and validate integer distance decoding. Commit `c0867cd949962f121cb7c5a82624fd8a548dc9dd3520698d6275f4c9807add93`.
- No PPO/Reptile optimizer steps or model training were run for this investigation. The existing Run #130 metrics remain historical measurements using the old broad bucket and policy-visited state distributions; they must not be relabeled as fixed-state preference changes. A new adaptation run would be required to populate the corrected buckets at all budgets.
- All changes are diagnostic/test-only on `feature/core-evolution`; immutable Run-65 checkpoints, `main`, Production, the website and browser simulation were not modified. CI validation of the new commits must be checked before declaring the regression test passed.

- Дополнительная параллельная проверка выявила такой же класс пограничной погрешности для непрерывного thirst feature: точные значения 35 и 70 после float32 decode могут стать 34.9999994 и 70.0000003. Диагностический `thirst_bin()` и порог high-thirst теперь используют малый tolerance epsilon=1e-4; добавлены regression assertions для точных границ 35/70. Изменения: `a529875f342dc64ad55ed3d8fd4d07c222166466f419ce19ef5ef0a8f930b518`, тесты `92cf0f843cfc9db0db07ccd2a0be9d6342747e8a5f2ff78a227274d1da8c45d7`, adaptation diagnostic `37e4ffd9b30437c333542557551fa3752924ab235ca5b7efefb470b20ac92da8`. Эти допуски затрагивают только диагностические категории, не физику среды, награду или policy inputs.

## Section 142 — 2026-12-23: fixed-identical-state policy inference audit (Run #141) and Run #130 occupancy reanalysis

- Run #141: https://github.com/zubod/neuroverse/actions/runs/51380184214; workflow conclusion success. Environment-tests job passed; 26 unit tests passed, including fixed-probe determinism/validity and float32 distance/thirst regression tests; Gymnasium checker passed. Fixed-state inference job passed compile, immutable Run65 artifact download, inference on all six frozen checkpoints, and artifact upload.
- Source Run65 artifact ID 17614452869, SHA256 6d2e0b17fcb41bd7844dbfc6f47006184c4bba9ead4873f9cd893f68d5f349be; fixed-state output artifact ID 17681997622, ZIP SHA256 c148222867262000f5da4a94cff35fdc0a401173c540e8045b388daaf01fb448. Probe bank: 6,912 observations, shape (6912,17), SHA256 296d8a12166bbbaa0efc91b46c3ff5aa9146ddc5fff8bdbe4e5d97c90fb3e975. Same bank bytes and metadata were reused for every checkpoint. No optimizer/environment steps, checkpoint writes, promotions or Production changes.
- Fixed-state aggregate over three seeds:
  - Reptile: mean P(DRINK)=0.0706; mean categorical entropy=2.2933 nats (maximum ln(10)=2.3026); deterministic argmax chose DRINK in 0/20,736 state-seed evaluations. Across seeds, deterministic argmax was almost entirely action 5 or 7: seed101 action5=6,828/6,912; seed202 action7=6,912/6,912; seed303 action5=6,912/6,912.
  - PPO: mean P(DRINK)=0.0317; entropy=1.2784 nats; deterministic argmax chose DRINK in about 1.62% of probes. Action selection was more differentiated across states than Reptile.
  - P(DRINK) by thirst 35/65/90: Reptile 0.0698/0.0705/0.0716; PPO 0.0188/0.0309/0.0455. Reptile thirst response was negligible across all three seeds; PPO thirst response was positive for all three seeds but varied in magnitude.
  - P(DRINK) variability over the same bank: mean within-checkpoint standard deviation 0.00746 for Reptile vs 0.05694 for PPO (about 7.6x greater state variation in PPO). PPO's water-distance response remained seed-sensitive and not consistently monotonic.
  - Interpretation: Reptile's higher mean P(DRINK) is not evidence of better drinking policy. Its softmax distribution is almost uniform, while deterministic argmax collapses to a nearly constant movement action per seed and never selects drink. PPO has a more structured state-dependent distribution, especially with thirst, but still does not demonstrate robust water navigation. This is a fixed-state policy-function audit, not a trajectory-success or learning-to-learn acceptance test.
- Re-downloaded and re-hashed Run130 artifact ID 17681260230: SHA256 a7a754ac2976e398f6a998df48d2c83bb6d39bfe469e18d75234527abdf557be. Re-aggregation of the 12 seed/task groups confirms the old near_water threshold (obs[12] <= -0.50) meant true nearest-water distance <=15, not adjacency. Weighted fraction of high-thirst states inside that broad <=15-cell bucket for Reptile changed 36.39% -> 21.17% -> 18.84% -> 39.61% at budgets 0/1024/5120/10240. The matching mean P(DRINK) was 7.51% -> 6.34% -> 3.94% -> 2.17%. This changing occupancy composition confirms the old on-policy metric cannot isolate fixed-state policy preference.
- A follow-up inference-only extension was added to evaluate the 24 saved Run65 task-adapted checkpoints (12 Reptile + 12 PPO, each at 10,240 adaptation environment steps) on the same 6,912-observation bank. Commit ff78e2d3a2adaf8f09a0204e5fd2357d14bb69685ff31f73a54092d62d7ed4bc; Run #142 is in progress. This adds no training or optimizer steps; results must be recorded only after the workflow and artifact are verified.
- Initial Run #140 failed before checkout because four GitHub Actions expressions were accidentally escaped with literal backslashes in the generated workflow. The interpolation was corrected in the workflow; Run #141 checkout and all jobs succeeded. No application or model code was affected by that workflow-only failure.

## Section 143 — 2026-12-23: fixed-state evaluation of all 24 Run65 adapted checkpoints (Run #142)

- Run #142: https://github.com/zubod/neuroverse/actions/runs/51381068330; workflow conclusion success. Environment-tests passed, fixed-state probe tests passed, Gymnasium checker passed, inference audit compiled, all 30 checkpoints loaded/evaluated, and artifact uploaded.
- Output artifact ID 17682914019, ZIP SHA256 7993b46480fb3ea72be32c1eb5bb616ab555149d3f23ca289e739b131d0eb69e. Probe bank SHA256 exactly matches Run #141: 296d8a12166bbbaa0efc91b46c3ff5aa9146ddc5fff8bdbe4e5d97c90fb3e975; 6,912 observations reused for all 30 checkpoints. The 30 evaluated models are 6 frozen checkpoints plus all 24 saved Run65 adapted checkpoints (12 Reptile + 12 PPO), each adapted at 10,240 environment steps on the four Run65 held-out task configs. All 30 checkpoint SHA256 hashes are included in summary.json.
- Inference-only; optimizer_steps_performed=false, environment_steps_performed=false, checkpoints_modified=false, checkpoints_saved=false, models_promoted=false, Production/browser simulation unchanged.
- Aggregate fixed-state metrics, averaged over seed/task checkpoint groups:
  - Reptile frozen -> adapted: mean P(DRINK) 7.06% -> 2.70%; entropy 2.293 -> 2.136 nats; deterministic argmax DRINK fraction 0.00% -> 0.44%. P(DRINK) decreased in all 12 seed/task adapted-vs-frozen pairs; mean delta -4.36 percentage points. High-thirst+adjacent-water P(DRINK) decreased in all 12 pairs. Only 2 of 12 adapted Reptile checkpoints selected DRINK as argmax for any probe; dominant argmax action still occupied 79.8% of probes on average.
  - PPO frozen -> adapted: mean P(DRINK) 3.17% -> 4.38%; entropy 1.278 -> 1.303 nats; deterministic argmax DRINK fraction 1.62% -> 2.94%. Mean P(DRINK) delta +1.21 percentage points, but only 5/12 pairs improved overall; high-thirst+adjacent-water probability increased in 7/12. All 12 adapted PPO checkpoints selected DRINK as argmax in at least some probes. Dominant argmax action share averaged 30.7%.
  - Reptile adaptation changed argmax action on most fixed probes (adapted/frozen argmax agreement 24.6% average) while reducing drink probability; PPO agreement was 66.9%. Mean KL(adapted || frozen) was 0.133 for Reptile and 0.198 for PPO.
  - State variation in P(DRINK), measured as the mean within-checkpoint standard deviation across the same bank, increased from 0.00746 -> 0.01497 for Reptile and 0.05694 -> 0.07187 for PPO. Thus Reptile became somewhat more state-sensitive after adaptation, but remained substantially less differentiated than PPO and its absolute drink probability fell.
- Interpretation: Run65 Reptile inner adaptation did not improve water-seeking preference on the common probe bank; it consistently reduced P(DRINK) across all 12 task/seed pairs. PPO adaptation showed a modest aggregate improvement and more frequent deterministic DRINK selections, but remained heterogeneous across tasks/seeds and does not establish robust general adaptation. These are policy-function comparisons on valid constructed observations, not trajectory success or a general learning-to-learn acceptance test.
- Follow-up commit ad8f6661acc8c11b84e34339e750a1c1b3ac20c449c9e007984b5574329d8495 changes paired-delta JSON field names to generic policy-A/policy-B labels because the same helper compares adapted policies against frozen policies as well as Reptile against PPO. Run #143 is in progress to validate that reporting-only correction.

- Additional spatial stratification from the same Run142 arrays: mean P(DRINK | high thirst, distance=1) minus P(DRINK | high thirst, distance=20) was Reptile -0.0015 frozen and -0.0035 adapted (0/3 frozen and 0/12 adapted task checkpoints positive); PPO +0.0046 frozen (2/3 positive) and +0.0301 adapted (8/12 positive, range -0.0101 to +0.1012). High-thirst+adjacent-water mean P(DRINK) was Reptile 7.06% -> 2.71%, PPO 3.77% -> 6.29%. This supports a more promising but still seed/task-variable spatial response in adapted PPO; Reptile adaptation reduced the absolute drinking preference.


## Section 144 — 2026-12-23: Run #143 reporting correction validated; next paired read-only actor audits launched

- Run #143: https://github.com/zubod/neuroverse/actions/runs/51382092383; workflow conclusion `success`. The Environment tests job passed unit tests and the Gymnasium checker. The fixed-state inference job passed checkpoint download, compilation, inference, and artifact upload. All other experiment/training jobs were skipped. The artifact is ID `17684615954`, size 16,169,416 bytes, SHA-256 `bce9bf805f14e7ef5be3a9d3f330200939c7cf21cb43ea558e10717339f94cf6`. The run validates the reporting-only policy-A/policy-B field-name correction; it does not change the Run #142 scientific conclusions.
- Run #143 was triggered from commit `ad8f6661acc8c11b84e34339e750a1c1b3ac20c449c9e007984b5574329d8495` on `feature/core-evolution`. No training, optimizer steps, checkpoint writes, promotions, or Production/browser-simulation changes were performed.
- Next read-only analyses: (1) compare frozen/adapted actor policy layers, action-head rows, logits, and state-conditioned action probabilities across all 12 Run65 seed/task groups; (2) independently quantify actor/critic parameter movement and near/far × thirst-conditioned policy outputs. These use immutable Run65 checkpoints and explicitly set `training_performed=false`; no optimizer updates or checkpoint output are part of either job.
- Both audits are being launched in parallel via the existing workflow triggers `[reptile-run65-layer-logit-audit]` and `[reptile-run65-param-audit]`. Results will be recorded only after the jobs and artifacts are verified.


## Section 145 — 2026-12-23: independent read-only decomposition of Run65 actor adaptation shifts

- Before relying on the paired CI audits, performed an independent offline recomputation from the downloaded immutable source archives. Verified SHA-256: Run65 checkpoint archive 6d2e0b17fcb41bd7844dbfc6f47006184c4bba9ead4873f9cd893f68d5f349be; Run142 fixed-state arrays archive 7993b46480fb3ea72be32c1eb5bb616ab555149d3f23ca289e739b131d0eb69e. Source is the same 30-checkpoint set (6 frozen + 24 adapted) and the identical 6,912-observation fixed bank from Run142.
- Compared all 12 seed/task frozen-to-adapted checkpoint pairs for Reptile and PPO by loading the saved PyTorch policy state dictionaries. No environment steps, optimizer steps, training, or checkpoint writes occurred. The decomposition re-evaluated actor networks on the fixed 6,912-observation bank and separated logit change exactly into (a) action-head-only effect with frozen hidden representation, (b) representation-only effect with frozen action head, and (c) their interaction. Maximum numerical reconstruction error was below 1.5e-6.
- Parameter movement: mean relative actor-parameter L2 change was 14.04% for Reptile vs 8.34% for PPO; critic movement was 4.16% vs 4.39%. Reptile's mean action-head DRINK-row L2 change was 0.2648 (larger than any other action row; next-largest row mean 0.1613); mean DRINK bias change was -0.03468 and was negative in all 12 groups. PPO's DRINK-row L2 change averaged 0.1976 and DRINK bias change averaged -0.00921 (negative in 8 groups, positive in 4).
- Fixed-bank DRINK logit change: Reptile mean -1.0252; all 12 groups had a negative mean. Its mean decomposition was action-head effect -0.7800, representation effect -0.0618, interaction -0.1833. Thus most of the average suppression is already present when only the changed action head is applied to the frozen hidden features; representation changes and interaction add to or partially offset it. This is an algebraic decomposition of the measured policy shift, not proof of a unique training cause.
- PPO mean DRINK logit change was +0.2139 (9/12 groups positive). Mean decomposition: action-head effect +0.0261, representation effect +0.1829, interaction +0.0049. Its adaptation shift is therefore more strongly associated with changed hidden representation on this fixed bank, but it remains group-dependent.
- Mean hidden-layer cosine similarity (frozen vs adapted, averaged over probes and groups): Reptile 0.9812 at first actor layer and 0.9125 at second; PPO 0.9883 and 0.9570. This is consistent with larger actor representation movement under Reptile, but its output head shifts DRINK downward despite that movement.
- Spatial/thirst slices from the same fixed bank: Reptile mean DRINK logit shift was negative in all 12 groups at both adjacent-water distance 1 and distant-water distance 20, at thirst 35/65/90. At distance 1, mean DRINK probability change was -4.57/-4.44/-4.28 percentage points respectively. PPO's adjacent-water DRINK logit shift was positive in 8–9/12 groups depending on thirst; distant-water logit shift was smaller (+0.09 to +0.17 mean), and distant-water probability gains were near zero or slightly negative. This is a stronger directional signal for PPO, but not a consistent group-level success result.
- Preliminary interpretation: Reptile's consistent DRINK suppression is strongly expressed in the learned action head, with additional representation/head interaction; PPO's more modest DRINK increase is primarily expressed through the actor's hidden representation and is seed/task-sensitive. This still does not establish trajectory success or robust learning-to-learn. Preserve the frozen PPO baseline and do not promote either method.
- Reproducible local JSON reports were generated in the analysis container: run65_actor_parameter_readonly_audit.json (SHA-256 12d0921d57ac0b4b5cf60ec9caf49fbf8d298dcbb1bee1824ef3faa275a5aac9) and run65_actor_shift_decomposition.json (SHA-256 25018cd3e41b9b0b15e5054d7eb0e33e5028eb0a8d2168c889332c729f72f40a). These are local diagnostic outputs, not committed artifacts.
- Run #144 (51392878986) is currently validating both pre-existing CI audit scripts in parallel on feature/core-evolution; environment tests have passed, while both audit jobs were still running at the time of this note. Record their conclusions and uploaded artifact hashes only after checking completion.


## Section 146 — 2026-12-23: Run #144 paired actor-layer and parameter-conditioning audits completed

- Run #144: https://github.com/zubod/neuroverse/actions/runs/51392878986; workflow conclusion success on feature/core-evolution, commit 285928d6b7e9a35785c5cf7d0b8f5aa3b43f791f8486b77932ede17f3d18d447. Environment tests, unit tests and Gymnasium checker passed. Both read-only diagnostic jobs passed: Audit Run 65 parameter movement and state conditioning; Audit Run 65 actor layers and action logits. Training/optimizer-triggered jobs were skipped. No training or optimizer steps were run, and immutable source checkpoints were not modified.
- Parameter-conditioning artifact ID 17688831336, SHA-256 7447572a04c20d923b3b4adb5219ff13d85668abaf060960a0c6022c1a66d0ba. Actor-layer/logit artifact ID 17686379418, SHA-256 3f247711eb22cf1c97a575c11b0819dfad945c5b6fe9cfc7884a9d2aa632d940. Both archives were downloaded, hashes verified, and JSON summaries inspected.
- Run #144 independently confirms aggregate parameter movement from the offline recomputation: Reptile actor relative L2 delta 14.04%, critic 4.16%; PPO actor 8.34%, critic 4.39% (12 frozen/adapted seed/task pairs each). Reptile's large per-layer relative changes in action_net are ratios to small frozen-layer norms; use aggregate actor delta and absolute action-row changes for comparisons, not those ratios alone.
- In the actor audit's controlled near/far-water probes, Reptile adaptation reduced DRINK probability at near water by 4.62/4.35/4.16 percentage points at thirst 15/70/95, respectively, in all 12 groups. At far water it also reduced DRINK probability by 4.57/4.15/3.90 points, with 11/12 groups negative at each thirst level. It did not learn the intended proximity-sensitive drinking response.
- PPO adaptation increased near-water DRINK probability by 8.85/11.65/11.17 points at thirst 15/70/95; positive in 10/12, 9/12 and 9/12 groups respectively. At far water, changes were -0.10/-0.22/-0.38 points on average, with negative changes in 9/12, 8/12 and 7/12 groups respectively. This is a promising near-vs-far discrimination pattern on the controlled probes, but not yet robust across every task/seed.
- Parameter audit's adapted PPO mean DRINK probabilities were 10.80%, 17.05%, 19.57% at near water for thirst 15/70/95, versus 0.29%, 0.50%, 0.66% at far water. Across groups the standard deviations were substantial (near 14.75/19.14/19.83 percentage points), so the aggregate near-water response masks large seed/task variation. Adapted Reptile was 2.40/2.77/3.09% near and 3.16/3.72/4.07% far, i.e. no useful proximity discrimination.
- Together with the exact fixed-bank decomposition in Section 145: Reptile's mean DRINK logit shift (-1.025) was negative in all 12 groups and was dominated by action-head effect (-0.780), with representation effect (-0.062) and interaction (-0.183). PPO's mean DRINK logit shift (+0.214) was positive in 9/12 groups and was primarily associated with representation effect (+0.183), with action-head effect (+0.026) and interaction (+0.005). This decomposition is algebraic on the same fixed bank, not a causal claim about the optimizer.
- Current technical conclusion: Run65 Reptile adaptation is consistently counterproductive for the DRINK action on these probes and remains below the learning-to-learn acceptance gate. PPO shows materially better near-water conditioning after adaptation, but high between-group variance and absence of a matching robust trajectory-success benchmark mean it is still a promising candidate, not an accepted meta-learning solution. Preserve frozen PPO and do not promote or combine Reptile+PPO.
- Both CI artifacts and the independent offline calculation are inference/parameter-inspection outputs only. No checkpoint was rewritten, no model was promoted, and main, Production, browser simulation and immutable Run65 archive remain untouched.


## Section 147 — 2026-12-23: PPO near-water response variance is primarily seed-dependent

- Re-aggregated the 12 Run144 adapted PPO groups from the actor-layer artifact, averaging the three thirst probes separately at near and far water for each seed/task. Mean near-minus-far DRINK probability gap by training seed: seed101 +0.1484, seed202 +0.3149, seed303 -0.0037. Thus seed303 shows essentially no proximity response across its four tasks, while seed202 is strongly proximity-sensitive and seed101 is intermediate.
- Mean near-minus-far gap by held-out task, averaged over seeds: task0 +0.0378, task1 +0.2109, task2 +0.2199, task3 +0.1444. The seed spread is larger than most task-to-task differences, so the principal uncertainty is not just which held-out resource layout is used; it is whether the learned initialization/adaptation path develops the desired policy at all.
- This reinforces the acceptance decision: PPO is the better current candidate, but three seeds are not enough to establish robust adaptation, and one of three seeds effectively fails the near-water discrimination test. No new training or optimizer steps were run for this re-aggregation.


## Section 148 — 2026-12-23: fixed-state input-gradient audit isolates the water-distance feature inversion

- Performed a further inference-only autograd audit on the same Run142 bank of 6,912 observations, using the immutable Run65 policy state dictionaries. Computed the derivative of the DRINK action logit with respect to each of the 17 input features for all 12 adapted Reptile and all 12 adapted PPO seed/task checkpoints, plus the six frozen initializations. No environment steps, optimizer steps, training, or checkpoint writes occurred.
- Environment feature mapping confirms observation channel 12 is normalized nearest-water Manhattan distance: a larger value means water is farther away. Therefore a useful water-seeking policy should generally have a negative local derivative of DRINK logit with respect to this channel (increasing distance should reduce DRINK preference).
- Reptile: mean adapted high-thirst derivative d(DRINK logit)/d(water_distance_feature) was positive in all 12 seed/task groups; aggregate near-high +0.108 and far-high +0.170. Frozen Reptile initializations also had positive high-thirst derivatives for all three seeds (+0.016, +0.048, +0.025). This independently confirms that the Reptile policies do not encode the desired monotonic water-distance response on these probes; adaptation does not repair it.
- PPO: the result separates cleanly by training seed. All four adapted task checkpoints for seed101 had negative near-high water-distance derivatives (seed mean -1.283) and all four seed202 checkpoints were also negative (seed mean -0.534). All four seed303 adapted checkpoints had positive derivatives (seed mean +0.348), i.e. the opposite of the desired direction. The same sign pattern was already present in the frozen PPO initializations: high-thirst derivative was -1.087 for seed101, -0.261 for seed202, and +0.307 for seed303. Thus the seed303 inversion predates its held-out adaptation; it is not newly introduced by the 10,240-step adaptation phase.
- PPO's thirst derivative remained positive across all three seeds (adapted near-high seed means +0.971, +0.318, +0.899), so the seed303 failure is not simply an inability to read thirst. It is specifically a reversed water-distance signal on the DRINK logit. This explains why the aggregate PPO result hides a major initialization-quality failure: seeds101/202 learn/use the correct spatial cue, while seed303 starts with the wrong sign and retains it across every held-out task.
- This feature-gradient result agrees with Run144's near/far probability probes: adapted PPO near-minus-far response averages +0.148 for seed101, +0.315 for seed202, and -0.0037 for seed303; adapted Reptile has no useful proximity response. It also refines the interpretation: PPO's seed sensitivity is at least partly visible directly in the frozen initialization's water-distance feature derivative, before adaptation.
- Methodological limit: local gradients describe infinitesimal sensitivity around the constructed fixed observations, not the full nonlinear policy over all states and not actual navigation or successful drinking. A negative derivative is a necessary directional property for the measured cue, not sufficient evidence of a working water-seeking trajectory.
- Diagnostic output: run65_conditional_feature_gradient.json was generated locally; SHA-256 b47e389cb8275d95fd9e9f594db4dbcb87086d096a3f247d73ec1c67e2d1775d. This is a local read-only report, not a committed artifact.


## Section 149 — 2026-12-23: static audit of water-task generalization and reward signal

- Read-only inspection of current feature/core-evolution sources confirms meta-training water centers are only (8,8) and (23,23), while all four held-out task configurations use the opposite diagonal centers (8,23) or (23,8). The observation exposes relative water dx/dy and nearest-water distance, but also absolute x/y coordinates. This is a genuine spatial-layout distribution shift; a policy can in principle generalize through relative features, but may also learn seed-specific correlations with absolute position.
- The environment's DRINK action succeeds only when the agent is Manhattan distance <=1 from a water cell. A successful drink reduces thirst by 24 and adds 1.4 energy; failure increments failed_drink_attempts. Reward is computed from immediate hunger/thirst/energy relief, a small survival bonus, new-cell exploration bonus, and a generic penalty for unsuccessful actions. There is no direct water-distance progress reward in the current environment source. Thus water seeking must emerge from exploration and delayed survival feedback, not an explicit gradient toward the water location.
- This is consistent with the fixed-state gradient diagnosis: Reptile and PPO seed303 retain a wrong-sign water-distance derivative, while two PPO seeds use the expected sign. It also suggests the next no-training audit should quantify whether absolute x/y channels or relative water dx/dy channels dominate this seed-dependent response, before proposing any reward or task-distribution change. Do not modify reward, training task distribution, or training code yet; Run118 already showed that one potential-based shaping attempt did not solve Reptile water seeking.


## Section 150 — 2026-12-23: 180-degree symmetry and absolute-position dependence audit

- Extended the fixed-state audit with a semantics-preserving 180-degree world rotation. For each of the 6,912 observations, negated normalized absolute x/y and relative plant/water dx/dy channels while preserving thirst, hunger, energy, ages, biomass, toxicity, tolerances and both Manhattan distances. This transformation corresponds to reflecting the full world and leaves the DRINK action's meaning unchanged; therefore P(DRINK) should be invariant if the policy uses only task-relevant state and not orientation/location shortcuts.
- Across adapted checkpoints, mean absolute P(DRINK) change under this valid rotation was 0.00715 for Reptile and 0.04849 for PPO. The PPO result is materially less rotation-invariant; its 95th-percentile absolute change averaged 0.1889. Reptile remained much more invariant (mean 0.00715; 95th percentile 0.0203), although its water-distance gradient remains wrong-sign as recorded above.
- A supplementary factorial counterfactual flipped absolute x/y channels alone, relative plant/water direction channels alone, or both. These partial flips are attribution probes and are not valid world states. For adapted PPO, mean absolute P(DRINK) shift was 0.04982 from absolute x/y alone vs 0.01383 from relative dx/dy alone; for Reptile it was 0.00624 vs 0.00172. This suggests absolute-position dependence is the larger contributor to PPO's rotation sensitivity on this bank.
- PPO rotation sensitivity by seed (adapted, mean absolute P(DRINK) change under the valid full rotation): seed101 0.0538, seed202 0.0723, seed303 0.0194. Thus the two seeds with the strongest near-water response are also the most location/orientation-dependent. Seed303 is less rotation-sensitive but retains the wrong-sign water-distance gradient. The two failure modes are therefore not identical: location dependence is substantial in seeds101/202, while seed303 has a direct water-distance cue inversion.
- Interpretation guard: this symmetry test detects a violation of expected DRINK invariance, but does not by itself identify whether the policy uses absolute x/y, relative direction, or nonlinear interactions. The factorial partial flips suggest the absolute-coordinate channels dominate on average, but those counterfactuals violate feature consistency and are not causal proof. No training, optimizer steps, environment steps, or checkpoint writes occurred.
- Local reports: run65_rotation_invariance_audit.json SHA-256 9cf020c52956469e5364bf7465b9b1a5bf851e80a2de748ebb865df455070fb8; run65_rotation_factorial_audit.json SHA-256 420c0b1bc2d7138ec6374864c85c0d6094af10624f89bd33d0f4832853766a88.


## Section 151 — 2026-12-23: valid global-translation audit added; local inference result

- Added reproducible read-only audit script `experiments/embodied-agent/diagnose_run65_translation_invariance.py`, README instructions, and dedicated workflow job triggered by `[reptile-run65-translation-audit]`. The workflow downloads immutable Run65 checkpoints (artifact 17614452869) and the exact Run142 fixed-state bank (artifact 17682914019). All changes are on feature/core-evolution only.
- The audit applies four global translations (+4,0), (-4,0), (0,+4), (0,-4) to the agent, nearest plant, water geometry and water-center task. It changes only absolute x/y observation channels; preserves needs, resource-relative vectors, Manhattan distances and all other observation channels. Probes that would place the agent, exposed resource coordinates or water center outside the world are excluded. This is a geometry-preserving fixed-observation counterfactual, not a full trajectory/environment replay.
- Local offline inference completed over the same 6,912-probe bank and all 30 immutable Run65 checkpoints (6 frozen + 24 adapted). Minimum valid probes per offset/checkpoint: 5,904; mean 6,288. No training, optimizer steps, environment steps, checkpoint writes or promotions occurred. Probe bank hash 296d8a12166bbbaa0efc91b46c3ff5aa9146ddc5fff8bdbe4e5d97c90fb3e975.
- Adapted policies: mean absolute P(DRINK) change under translation was 0.1176 percentage points for Reptile and 1.4281 percentage points for PPO. Mean 95th-percentile absolute change was 0.2517 pp and 7.0189 pp respectively. Per PPO seed mean absolute change: seed101 1.3827 pp, seed202 2.3320 pp, seed303 0.5697 pp. Reptile per seed: 0.1357, 0.1296, 0.0876 pp.
- PPO translation sensitivity is strongest on x-axis translations for seed202: mean absolute change +4/-4 x offsets 2.923/2.605 pp vs +4/-4 y offsets 1.772/2.028 pp. Seed101's x/y sensitivities are more balanced; seed303 remains low on both axes. Reptile has low absolute-coordinate sensitivity overall, though y offsets are somewhat larger than x offsets in seeds101/202.
- This refines, rather than contradicts, the 180-degree rotation result in Section150. A translation preserves local resource geometry but changes global location; PPO's dependence is real but smaller than under a 180-degree rotation. Therefore rotation sensitivity includes additional orientation/relative-direction interaction and cannot be attributed solely to absolute x/y channels.
- Run #145 (51396178610) validated the script-addition commit's environment tests, unit tests and Gymnasium checker successfully. Run #147 (51396237423), triggered by the dedicated workflow job, was pending/running at the time of this note; its audit result and artifact hash must be recorded only after completion. The committed workflow script includes additional subgroup reporting for high thirst, near water and far water; local quick recomputation above reports overall translation metrics only.


## Section 152 — 2026-12-23: Run #149 valid global-translation audit completed and verified

- Run #149: GitHub Actions run 51397737638, commit `f8d2f78c795106f367fb5405c626a815b93e97ee6896f0a70bc4e8a4f3448f34`; workflow conclusion success. Environment tests and the dedicated valid-translation audit both passed; all unrelated training/optimizer jobs were skipped.
- Run #147 had failed because the workflow's artifact extraction path nested the downloaded artifact under a generated directory. Fixed the audit script to locate the exact probe-bank and checkpoint filenames recursively and fail clearly if missing or ambiguous. Run #148 validated environment tests successfully; Run #149 then completed the audit successfully. All changes remain on `feature/core-evolution`.
- Verified Run #142 probe-bank SHA-256 `296d8a12166bbbaa0efc91b46c3ff5aa9146ddc5fff8bdbe4e5d97c90fb3e975`. Independently extracted `fixed_state_policy_arrays.npz` from immutable Run142 artifact and verified SHA-256 `8f15df93167d7d70025185ec1a5de422297d95c0f17bc7471a81a5abea7868e8`, matching the audit report. Output artifact ID 17688494264, ZIP SHA-256 `b67f5eea6afc54b7633a70ba6754533a5f2c338fb36bae2314f07fa62e918878`; report SHA-256 `70dd28cbaee09215b3b395857a61840d48a0628ae394b7b6bb138b6bae57a150`.
- Audit covered all 30 immutable Run65 checkpoints on the same 6,912-probe bank. For each of four translations (+/-4 x, +/-4 y), invalid out-of-bounds transformed probes were excluded; minimum valid count 5,904, mean 6,288. No training, optimizer steps, environment steps, checkpoint writes/saves or model promotions occurred.
- Mean absolute change in P(DRINK), frozen -> adapted: Reptile 0.0351 -> 0.1176 percentage points; PPO 1.2386 -> 1.4281 pp. Mean 95th-percentile absolute change adapted: Reptile 0.2517 pp; PPO 7.0189 pp. Adapted PPO by seed: 101 1.3827 pp, 202 2.3320 pp, 303 0.5697 pp. Adapted Reptile: 0.1357, 0.1296, 0.0876 pp respectively.
- Adapted PPO mean translation sensitivity was higher on x offsets than y offsets (1.634/1.642 pp for +4/-4 x vs 1.156/1.281 pp for +4/-4 y). This is especially pronounced for seed202 and its task1 group; adapted seed202 task means were 1.142, 3.457, 2.676, 2.052 pp across tasks 0-3. Reptile adapted x offsets averaged 0.079 pp and y offsets 0.157/0.156 pp. This is a fixed-observation sensitivity result, not a full trajectory/environment success measure.
- Interpretation: PPO has materially greater absolute-position dependence than Reptile under geometry-preserving translation. This is smaller than the earlier 180-degree rotation sensitivity, so the rotation result includes additional orientation/relative-direction interaction; translation isolates a narrower location dependence. This does not establish that Reptile is a better water-seeking policy: Run142/144 showed Reptile's adapted DRINK preference collapses, while PPO has stronger but seed-sensitive near-water response.
- Next read-only diagnostic: compare the full action-probability vector (not only P(DRINK)) under the same translations for all 30 checkpoints. This will determine whether absolute-position dependence is specific to DRINK or affects movement/other decisions broadly. No training or reward/task-distribution changes until that decomposition is understood.


## Section 153 — 2026-12-23: Run #150 full action-vector translation audit completed and verified

- Run #150: GitHub Actions run 51398750487, branch `feature/core-evolution`, commit `22b3ccc2f7241041ddcd94c9f86c68ae9a2bb2e7b1ccca7e6e78e91b9a91f84a`. Environment tests and the dedicated full-action-vector translation audit completed successfully; all training/optimizer-triggered jobs were skipped.
- Output artifact ID 17691401506, artifact ZIP SHA-256 `4691f9edbd7df025afeb33f7467cc3ea47e46e8a2ca138573d2381dd843b071c`. Report: `translation_invariance.json`; 120 method/seed/checkpoint-phase/translation groups. Same Run142 probe bank SHA-256 `296d8d12166bbbaa0efc91b46c3ff5aa9146ddc5fff8bdbe4e5d97c90fb3e975` and fixed-state arrays SHA-256 `8f15df93167d7d70025185ec1a5de422297d95c0f17bc7471a81a5abea7868e8`.
- Audit now compares the complete 10-action probability vector under the four geometry-preserving translations (+/-4 x, +/-4 y), reporting total variation, KL divergence, maximum per-action probability shift, per-action absolute deltas and deterministic argmax agreement. Each checkpoint/offset has 5,904–6,528 valid probes. This remains a fixed-observation counterfactual, not a trajectory-level test.
- Mean metrics across checkpoint/offset groups, frozen -> adapted: Reptile mean total variation 0.00160 -> 0.01390, mean KL 0.0000094 -> 0.000758, argmax agreement 99.62% -> 95.01%; PPO mean total variation 0.15172 -> 0.15789, mean KL 0.09930 -> 0.10554, argmax agreement 79.21% -> 76.56%. The large PPO values show that translation affects the full action distribution much more than P(DRINK)-only summaries suggested. Reptile frozen policies are highly translation-stable, while adapted Reptile policies show a moderate increase in sensitivity.
- Adapted PPO translation sensitivity varies substantially by seed: mean absolute P(DRINK) shift seed101 1.383 pp, seed202 2.332 pp, seed303 0.570 pp; full-vector TV/KL subgroup values should be examined before attributing the effect to particular action heads. Across the 10 action dimensions, largest average absolute deltas in adapted PPO were action indices 5 (5.147 pp), 1 (4.526 pp), 7 (4.191 pp), and 3 (3.718 pp); these are policy-output sensitivity measurements, not evidence that any one action is behaviorally correct.
- No training, optimizer steps, environment steps, checkpoint writes/saves, or model promotions occurred. No immutable Run65 checkpoints or Production assets were modified.
- Next step: read-only source audit of the full PPO implementation (environment/observation encoding, action mapping and masking, rollout collection, GAE/returns, minibatch sampling/normalization, clipped policy/value losses, entropy, optimizer/LR schedule, termination/truncation handling, reward components, checkpoint loading/inference). Correlate source-level findings with Runs 141–150 before proposing isolated, reversible changes. No PPO training or optimizer-triggered experiment until the code audit yields testable hypotheses and the user explicitly approves training.


## Section 154 — 2026-12-23: PPO source audit started (static findings; no code changes)

- Began read-only source review on `feature/core-evolution`: `environment.py`, `train_ppo.py`, `train_transfer.py`, `train_reptile.py`, relevant tests, diagnostic scripts and workflow. No files other than the continuity log were changed; no training or optimizer steps were run.
- Confirmed observation vector has 17 float32 channels: hunger, thirst, energy, absolute x/y, age, nearest-plant relative dx/dy/distance/biomass, nearest-water relative dx/dy/distance, local plant density, previous-action success, plant toxicity and tolerance. The policy is a feed-forward SB3 MlpPolicy; no recurrent state or explicit map memory is present in this training implementation.
- Confirmed action space: 8 one-cell moves, eat, drink. Water is a 2x3 blocked region; drinking succeeds only when Manhattan distance to a water cell is <=1. Eating requires a viable plant within Manhattan distance <=1 and toxicity below tolerance + 0.38.
- Confirmed reward implementation: need-relief delta + 0.002 survival bonus + 0.015 for entering a new cell - 0.006 when last_action_success remains zero; the shaped subtotal is clipped to [-0.1, 0.1], with an additional -1 terminal penalty. There is no direct water-distance/progress term in the current base reward. This is a plausible sparse-credit-assignment/exploration bottleneck, not yet a proven root cause; Run118 tested two potential-shaping coefficients without producing successful drinking, so any redesign must be derived and tested rather than assumed.
- Confirmed absolute x/y are explicitly part of the observation alongside relative resource vectors. Run150's translation audit shows large action-distribution changes, but the current translation counterfactual does not preserve distance to world boundaries. Since boundary proximity legitimately changes which movement actions are blocked, this audit alone cannot prove spurious coordinate memorization. A boundary-matched counterfactual is needed before treating absolute-position dependence as a confirmed defect.
- Confirmed PPO configuration in `train_transfer.make_ppo`: MlpPolicy with separate [64,64] actor/critic networks, constant learning rate 3e-4, n_steps 256, batch_size 64, n_epochs 5, gamma .99, GAE lambda .95, clip_range .2, entropy coefficient .015, CPU. SB3 defaults not explicitly recorded in this constructor (e.g. advantage normalization, value clipping, max gradient norm), so exact effective defaults/version need to be captured in the audit.
- Confirmed held-out transfer comparison uses 32 meta-training task configurations and 4 held-out combinations, and adaptation budgets 0/1024/5120/10240 environment steps. The meta policy's Adam state is cleared before adaptation; subsequent calls use reset_num_timesteps=False. Since the schedule is a constant scalar learning rate in make_ppo, this particular call pattern does not itself imply a decaying LR bug.
- Audit remains in progress. Next: map the complete PPO update path and SB3 version/defaults; check rollout termination/truncation and bootstrap semantics, observation/task randomization, action/edge geometry, reward-credit assignment and training/evaluation leakage; design read-only diagnostics and unit tests before any code correction or training request.


## Section 155 — 2026-12-23: Run65 training-source identity and saved PPO defaults verified

- Retrieved the immutable Run65 artifact 17614452869 again and inspected its nested Stable-Baselines3 checkpoint archive. Run65 workflow 51217256226 used commit `860072f5d9eea1ba5473e5f1700466e8805b3467c56b029a199ba7c877555fdd` on `feature/core-evolution`.
- Compared the Run65-commit blobs with current `feature/core-evolution`: `environment.py` SHA `376fdc74394a37ac5eea1df819a02fa02a6cc724e13020c8109ae26f96c3e6b8`, `train_transfer.py` SHA `bf33e22ea03a4edbaa212f343dc5e94a940699749c41d50d27753669632fcfa3`, and `train_reptile.py` SHA `462fa6adc356a4560c628b7ce706abbab0190e3d95dfea06b8dd68836119afd4` are identical to the current branch versions. Thus the source reviewed so far is the actual source used for Run65, not a later unrelated implementation.
- Nested Run65 PPO checkpoint metadata confirms Stable-Baselines3 2.9.2, Python 3.11.18, PyTorch 2.16.0+cpu, Gymnasium 1.4.0, NumPy 2.4.6. Saved PPO settings: learning_rate 0.0003; n_steps 256; batch_size 64; n_epochs 5; gamma .99; GAE lambda .95; clip_range .2; clip_range_vf None; normalize_advantage True; ent_coef .015; vf_coef .5; max_grad_norm .5; target_kl None; num_timesteps 131072.
- Current requirements allow any Stable-Baselines3 version >=2.4 and <3, rather than pinning 2.9.2. The Run65 checkpoint itself records its runtime version, but future training runs are not guaranteed to resolve to the same dependency version unless the environment is pinned or exact versions are captured in each run manifest. Record as reproducibility risk, not as the demonstrated cause of policy behavior.
- No model training, optimizer steps, checkpoint changes, or code modifications occurred in this verification. The only persistent change is this continuity-log entry.


## Section 156 — 2026-12-23: Run #151 boundary-safe full-vector translation audit confirmed PPO coordinate dependence

- Run #151: workflow 51402551284, conclusion SUCCESS, branch `feature/core-evolution`, commit `768a7165700fe3d0138676cb2fe6db75e296bb7dfd0e99a7c421d9758a82dd6e`. Environment tests and read-only audit passed.
- Artifact ID 17693335166, ZIP SHA-256 `df40408dfd950399153aef0e35cbcf4d78633eba86d8ec76e9a598271bc18e33`. Same 6,912-probe Run142 bank; all 30 Run65 frozen/adapted checkpoints. No training, optimizer/environment steps, checkpoint writes, or promotions.
- Added a boundary-safe subset requiring both original and translated agent positions to retain at least one free cell to every world edge, ensuring all eight movement actions remain available without clipping. Mean boundary-safe probes: 5,856 per checkpoint/offset group (minimum 5,616), so sample size remains substantial.
- On this boundary-safe subset, full ten-action distribution translation sensitivity remains high for PPO: frozen mean TV 0.15594, KL 0.10364, argmax agreement 78.58%; adapted mean TV 0.16209, KL 0.10984, argmax agreement 75.93%. These values are close to full-bank metrics (TV 0.15172/0.15789), so the effect is not explained by world-edge action clipping. This is strong evidence that the Run65 PPO policy uses absolute x/y coordinates in a way that changes decisions even when local geometry and action availability are preserved.
- Reptile remains much more translation-stable: frozen boundary-safe TV 0.00160, KL 0.00000945, argmax agreement 99.65%; adapted TV 0.01398, KL 0.000768, argmax agreement 95.03%. Its adapted policy has increased but still much lower sensitivity than PPO.
- Conclusion: removing raw absolute x/y and replacing them with local affordance/legal-move features is a justified, testable PPO observation correction. It is not yet evidence that v2 will learn better; held-out training/evaluation is required.


## Section 157 — 2026-12-23: PPO v2 inference-temperature diagnostic added; branch-target recovery verified

- Added `diagnose_ppo_v2_inference_temperature.py` on `feature/core-evolution` (commit `f2825992c721ea386e9b926c5b0786b640807789d03d352dace61dbae75e1ce5`). It is inference-only: compares greedy argmax with categorical sampling at temperatures 0.5–2.0 on identical held-out seeds for the immutable v2 checkpoints from artifact 17693366489. No training or optimizer steps.
- Repository write-target recovery: the initial create-file call omitted its optional branch argument and therefore briefly added this new diagnostic file to default branch `main` (commit `44045789d3e1245e0836a746893d1e9ddc548e65fb07b4a69d48fa2ed5c1dde8`). The file was immediately deleted from `main` in commit `b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6`; verified that the file now returns 404 on `main` and exists on `feature/core-evolution` with the expected blob SHA. The default-branch tree is restored for this path; the add/delete commits remain in its history. No other files, site assets, Production deployment, or checkpoints were changed by this incident.


## Section 158 — 2026-12-23: corrected PPO mechanics replay confirms Run112/124 float32 binning root cause

- Run 51403523688 on `feature/core-evolution`, commit `7deb9fabc43b9a5f39d89a10c456aebe9a8291e8774661d38eb9974208eafaa4`, completed successfully. Environment tests, Gymnasium checker, instrumented Run65-protocol mechanics replay and artifact upload all passed.
- Artifact ID 17693505613, ZIP SHA-256 `85016ce23943c68937bdf5c00fc99e5a8dadf8f508808ac44c511d08eb99c818`. Fresh replay: 16 outer iterations ×4 task learners ×2048 PPO inner steps, seeds101/202/303; 393,216 environment interactions and optimizer updates. No checkpoints saved/modified or promoted.
- The corrected `distance_bin()` rounds decoded float32 Manhattan distances only after validating proximity to an integer, and a new assertion requires every validated successful drink to map to `adjacent_le1`. Result: seed101 92/92 successful drinks adjacent; seed202 71/71; seed303 83/83. Total 246/246 now appear in `adjacent_le1`; zero successful drinks appear in `near_2_4`. Failed drink attempts at true distances 2–4 remain in `near_2_4`.
- This fresh replay confirms the exact Run112/124 discrepancy was a float32 categorical-boundary reporting error, not a water-geometry, callback-order, action-buffer or transition-success bug. The historical count of 246 successful drinks was correct; its distance-bin label was wrong.
- State-conditioned learning signal is directionally sensible in this replay: high-thirst adjacent DRINK actions were 19/18/13 by seed, all successful; mean raw GAE was +0.228/+0.361/+0.363 and mean minibatch-normalized advantage +1.85/+3.10/+2.53. High-thirst distance-2–4 DRINK attempts were all failures and had negative mean raw GAE (-0.113/-0.033/-0.002). This confirms a useful local reward/advantage signal when the policy reaches drinkable states; it does not prove that the policy navigates to water reliably.


## Section 159 — 2026-12-23: PPO v2 relational-observation candidate trained and evaluated

- Run 51402167890, conclusion SUCCESS, commit `4304cabfc956f71a1d1b6170bda610346ae104ac4119c64b427580cd17b10dc7`; environment tests, Gymnasium checker, three-seed v2 training, checkpoint reload and held-out evaluation all passed.
- Artifact ID 17693366489, ZIP SHA-256 `e41077a4cea379a855b4b690ea8fd8fb1777911fe2eef7074676d7dd49652f8e`. Checkpoint SHA-256: seed101 `5f7e6990be2e1aa28ef680655465161f925d2c22d512bba794982fcd422925ad`; seed202 `669bacdd164261f4c3d97f84a8d948bcce5bfc5f9b20380c18e5d1df8bb04c4c`; seed303 `e48d95e8ff7a635c8c7d121e571dac1c53af9290e159939d23bfb414212f0e19`.
- Three policies trained from scratch for 131,072 environment steps each, one environment, Run65 PPO hyperparameters (SB3 2.9.2, Gymnasium 1.4.0, NumPy 2.4.6, PyTorch 2.16.0+cpu). Evaluated 20 episodes ×4 held-out tasks ×3 seeds, deterministic and stochastic inference, plus the same-observation rule baseline and frozen Run65 v1 PPO checkpoints. The v2 observation/environment passed separate v1 transition/reward parity tests in Run51402444981.
- Across 12 seed/task groups, v2 deterministic survival averaged 206.46 steps vs Run65 v1 139.55; it improved survival in all 12 groups, increased mean food from 5.68 to 19.20 and water from 0 to 96.61, and eliminated failed eat/drink actions. However, deterministic v2 chose DRINK for 46.8% of all actions and still died from hunger in 95/240 episodes and thirst in 145/240; mean return -1.286.
- Stochastic v2 inference averaged 523.68 survival steps, food65.54 and water41.58; survival improved in all 12 groups, but seed variation was high (mean survival by seed 424/886/261) and 233/240 episodes still ended from thirst. Mean return was -0.027. Its DRINK action share was 8.4%, much lower than deterministic argmax; EAT share 12.8%. This indicates greedy argmax over-selects DRINK and can be behaviorally worse than sampling from the learned categorical policy.
- The v2 rule baseline, using the same 25 observations and same world transitions, survived all 240 held-out episodes to the 3,000-step time limit, with mean food148.94, water152.35 and zero failed interactions/blocked moves. Its mean episode return was -1.182, lower than v2 stochastic despite far longer survival. This exposes a reward/survival alignment concern: survival duration is not consistently ranked by cumulative reward. It motivates the isolated survival-bonus ablation; it does not yet prove which reward change will fix PPO.
- Comparability note: this first one-environment v2 run used model initialization seed equal to training seed, whereas the Run65 baseline used seed+50,000. The v2 harness was corrected afterward to match the Run65 seed convention; later parallel/KL/reward experiments use the corrected convention. No Run65 checkpoints were modified, no model was promoted, and no Production/browser simulation changes occurred.


## Section 160 — 2026-12-23: PPO v2 eight-environment rollout ablation completed

- Run 51402407616, conclusion SUCCESS, commit `359032aa33692583ba60e9d0575340f5c7aed1479e200a20991bb5d8c5ab6064`; environment tests, three-seed training, checkpoint reload and held-out evaluation passed.
- Artifact ID 17692842403, ZIP SHA-256 `49d515fa4ec31f3351170cf2aef0e54fede6261d325c1d2eb05eb4e7a13f6005`. Checkpoint hashes: seed101 `343abb2f814a563b5cc1394068d01e968ad9c41ea1d80a7bb85185cb1fe5b4ce`; seed202 `26e33aeeecc65d6dbd1f86764c261f8334f6e66091984880913d1b4ee0ff6ced`; seed303 `94afc74fd5ccf96611765cc9ad1f84791a29d4d7dec5c30edf93a5578ba6d671`.
- Trained 131,072 steps/seed using 8 parallel environments (rollout buffer 2,048 transitions/update), same v2 observations and Run65 PPO hyperparameters. Same 4 held-out tasks ×20 episodes ×3 seeds; compared against Run65 v1 and rule baseline.
- Mean v2 deterministic survival 258.06 steps vs one-env v2 206.46; stochastic survival 733.28 vs 523.68. Stochastic survival by seed: 653/752/796, improving seed303 substantially and reducing seed variance. Stochastic food75.21, water77.91; 17/240 episodes reached max_steps, 223/240 still ended from thirst.
- Greedy argmax remains pathological: deterministic v2 DRINK share rose to 70.6% of actions (from 46.8% in one-env candidate), mean water182.28 and food16.10; 191/240 episodes ended from hunger, 49/240 from thirst. Stochastic sampling used DRINK11.3%, EAT10.5%, and survived much longer. Thus more parallel rollout diversity improves sampled-policy survival but does not fix greedy action collapse or the hunger/thirst balance.
- The rule baseline again survived all 240 episodes to 3,000 steps. The first run's model seed convention was still `seed` rather than Run65's `seed+50,000`; the harness was corrected afterward. No Run65 checkpoints were modified or promoted; no Production/browser simulation changes.


## Section 161 — 2026-12-23: PPO v2 lower-entropy + target-KL ablation completed

- Run 51402891845, conclusion SUCCESS, commit `d7caea49910ac32eec0b5bf08d3c8852343a177de10f12656bd89d848fe7821e`. Artifact ID 17692664938, ZIP SHA-256 `b3943ecaf9ad46f2ee672d7ce79a97ca75541cd477728453d3029ade92f1bb74`.
- Trained 3 seeds ×131,072 steps with 8 parallel environments, v2 observations, model init seed=training seed+50,000, entropy coefficient 0.005 and target_kl 0.03. The top-level artifact manifest correctly records these settings; the nested `ppo.ent_coef` field incorrectly remained 0.015 in this run's report, a reporting-only defect later corrected in source. Training code passed the actual CLI values to PPO.
- Held-out stochastic inference averaged 1,016.21 survival steps (per-seed 1,043/835/1,171), food105.99, water137.96, episode return +0.0022. 21/240 episodes reached max_steps, 219/240 still terminated from thirst. This is a promising improvement over prior v2 stochastic candidates (523.68 one-env; 733.28 eight-env default), but comparisons to those runs have model-seed/reproducibility caveats and require the corrected matched-seed default run.
- Greedy deterministic inference remained poor: 215.0 mean survival, 56.7% of actions were DRINK; 133 episodes ended from hunger and 107 from thirst. Stochastic action distribution was more balanced (DRINK13.8%, EAT10.8%) and survived substantially longer. Thus lower entropy + KL stopping improves sampled-policy survival in this candidate but does not solve argmax action collapse or robust thirst survival.
- Rule baseline survived all 240 episodes to 3,000 steps. No checkpoints were modified/promoted and no Production/browser simulation changes occurred.


## Section 162 — 2026-12-23: PPO v2 inference temperature sweep completed (read-only)

- Run 51404290025, conclusion SUCCESS, commit `4ef202d13836321107e7d637782fdf5c5b0aef25fe3c2a6061f9d5aeb67b6718`. Artifact ID 17692228683, ZIP SHA-256 `25b712152f131d9d2d2d302f7e27f695aa76b6981ee1a314ceb548ba747ac429`. Used immutable one-env v2 checkpoints from artifact17693366489; checkpoint hashes were verified and unchanged.
- Evaluated greedy argmax and categorical sampling temperatures 0.5/0.75/1.0/1.25/1.5/2.0 on identical held-out seeds (3 model seeds ×4 tasks ×20 episodes per temperature). No training, optimizer steps, checkpoint writes, or promotions.
- Mean survival by temperature: T0=206.5; T0.5=918.7; T0.75=811.0; T1=457.5; T1.25=340.0; T1.5=256.3; T2=198.0. Sampling temperature materially changes behavior; greedy argmax is not a suitable default for this categorical policy.
- T0.5 gave highest mean survival but over-selected DRINK (42.2% actions; 387 drinks/episode mean) and had 52 hunger deaths/240, 153 thirst deaths, 35 max-step episodes. T0.75 gave a better balance: food97.9, water145.9, only 2 hunger deaths, 23 max-step episodes, mean return +0.125; 215 episodes still died from thirst. Action DRINK share was 18.2%, EAT12.2%.
- Results are highly seed-sensitive: at T0.75 mean survival by seed was 656/1,489/289. T0.75 is a promising inference setting for further testing, not an accepted deployment policy; robust thirst survival is not yet demonstrated.


## Section 163 — 2026-12-23: repeated PPO v2 eight-env runs exposed CPU training nondeterminism

- Duplicate workflows 51402407616 (commit `359032aa33692583ba60e9d0575340f5c7aed1479e200a20991bb5d8c5ab6064`) and 51402360181 (commit `b9fd54bd2189cc575d92471c25756c4965e1073bc298263e4aa2753328a97f62`) used identical `train_ppo_v2.py` blob SHA, same 8-env/131072-step/default PPO settings, same seeds101/202/303, and same reported runtime versions, but produced materially different checkpoint parameters and evaluation outcomes.
- For seed101, policy state-dict relative L2 difference between the two checkpoints was 15.44%; checkpoint hashes differed for all three seeds. Stochastic mean survival differed 733.28 vs 933.24; deterministic mean survival 258.06 vs 222.79. This is not a harmless ZIP timestamp difference; model tensors differ.
- Likely source is CPU/BLAS/PyTorch threading nondeterminism. Updated `train_ppo_v2.py` to set OMP/MKL/OpenBLAS/NumExpr/VECLIB threads to 1 before importing numerical libraries, call `torch.set_num_threads(1)`, `torch.set_num_interop_threads(1)`, enable `torch.use_deterministic_algorithms(True)`, and record these settings in the run manifest. A matched-seed rerun with these controls is pending in workflow 51405517407; reproducibility is not yet claimed until verified.


## Section 164 — 2026-12-23: configurable reward coefficients and survival-bonus experiment prepared

- Added `reward_config` to `EmbodiedSurvivalEnv` with defaults exactly matching the former constants: survival bonus0.002, exploration bonus0.015, invalid-action penalty0.006, clip[-0.1,0.1], terminal penalty-1.0. Default behavior is preserved; unknown/invalid values are rejected and the effective config is included in episode info.
- Added tests for unchanged defaults, custom survival bonus, invalid configuration, and v1/v2 transition/reward parity. Environment tests, compile checks and Gymnasium checker passed in runs51404517140, 51404539545, 51404579308.
- `train_ppo_v2.py` now accepts a survival-bonus override and uses the same reward config for training and held-out evaluation. A candidate with survival bonus0.012 (just above the default per-step combined hunger/thirst/energy decay cost) is training in workflow51404627730: 8 parallel environments, 131,072 steps/seed, seeds101/202/303, model init seed+50,000, same v2 observations and PPO defaults. Result pending; no claim of improvement yet.


## Section 165 — 2026-12-23: first PPO v2 survival-bonus ablation completed

- Run 51404627730, conclusion SUCCESS, commit `9f3561d8f47163bd303c87a7b3187b32c55c856eb04f9731aeb14dc4160752a3`. Artifact ID 17694541559, ZIP SHA-256 `437db68937945ad2288c23f9f8fcdd7e9e6872de6ec63cd4990d3bc7da7e4410`.
- Trained 3 seeds ×131,072 steps, 8 environments, v2 observations, survival bonus0.012, Run65 PPO defaults, model seed+50,000. Runtime SB3 2.9.2/Gymnasium1.4.0/NumPy2.4.6/PyTorch2.16.0+cpu. This run predates the deterministic CPU controls; a deterministic matched rerun is pending in workflow51406546249.
- Stochastic held-out inference averaged 1,542.26 survival steps, food129.92, water197.14, episode return+14.30. By seed, survival was 2,134/1,544/949. 70/240 episodes reached max_steps; 170/240 still ended from thirst. This is a large improvement over default-reward v2 stochastic candidates (523–1,016 survival) and supports the hypothesis that the original reward underweighted survival relative to per-step need decay.
- Greedy argmax remained poor: 178.71 mean survival, DRINK48.7% of actions; 102 hunger deaths and 138 thirst deaths. Stochastic action sampling was again substantially better. The rule baseline survived all 240 episodes to 3,000 steps and earned mean return27.16 versus PPO stochastic14.30.
- Conclusion: increasing survival bonus improves sampled-policy survival and makes cumulative reward better aligned with long life, but it does not yet solve robust thirst survival or deterministic action collapse. Await deterministic matched rerun before treating the magnitude as reproducible.


## Section 166 — 2026-12-23: deterministic matched-seed PPO v2 eight-env baseline completed

- Run 51405517407, conclusion SUCCESS, commit `018976110540d6d2fa897c49914fa29d38e25f80a73251ce124b3f79a36a6e43`. Artifact ID 17693397969, ZIP SHA-256 `b6e7b58742dab5760904634f0531c4020b4295e5682a30a532977276b95da21a`.
- Trained 3 seeds ×131,072 steps, 8 environments, default reward config (survival bonus0.002), model seed+50,000, Run65 PPO hyperparameters. Runtime manifest confirms one CPU thread, one interop thread, deterministic PyTorch algorithms enabled, all BLAS/OpenMP thread variables=1.
- Held-out stochastic inference averaged 1,117.28 survival steps, food103.19, water130.89, return-0.103. Per-seed survival1741/628/984; 42/240 max-step episodes, 198/240 thirst deaths.
- Greedy argmax averaged 248.48 survival, but DRINK remained 64.9% of actions; 148 hunger deaths and 92 thirst deaths. Rule baseline again survived all 240 episodes to 3,000 steps.
- This is the corrected matched-seed default v2 baseline for comparing the deterministic survival-reward rerun and the lower-entropy/KL candidate. A second same-code deterministic run51406153033 is pending to verify checkpoint-level reproducibility. No model promotion or Production changes.


## Section 167 — 2026-12-23: reward/survival correlation analysis for survival-bonus candidate

- Re-analyzed all 240 held-out episode records from Run51404627730. With default survival bonus0.002, Pearson correlation between episode return and survival duration was weak: r=0.131 for greedy v2 and r=0.317 for stochastic v2.
- With survival bonus0.012, return-survival correlation rose to r=0.953 for greedy v2 and r=0.994 for stochastic v2. The same run's mean stochastic return was +14.30 at mean survival1,542 steps, versus -0.033 at 733 steps for the previous default-reward eight-env candidate.
- This strongly supports that the increased survival bonus makes the reward objective track survival duration far more closely. It does not by itself prove the policy will survive consistently; the deterministic matched rerun remains pending.


## Section 168 — 2026-12-23: non-deterministic but seed-matched PPO v2 default comparator completed

- Run 51405155928, conclusion SUCCESS, commit `5596081e7d3ec6029843d8e6637e3878e35fcc1e3120e6e354210e172f0847af`. Artifact ID17693954075, ZIP SHA-256 `c5ff97b94999a6e811e546da6a12dc55d9118a8926dac7966fbfdf2e19cf46f4`.
- Trained 3 seeds ×131,072 steps, 8 environments, default reward0.002, model seed+50,000, PPO ent_coef0.015/target_kl=None; same seed convention as Run65 and survival-bonus run51404627730, but without deterministic CPU flags.
- Stochastic held-out survival averaged1,044.63 (per-seed731/1,792/611); deterministic survival240.12. This is the properly seed-matched default-reward comparator for the survival-bonus ablation. The deterministic-controls baseline run51405517407 separately produced stochastic survival1,117.28.


## Section 169 — 2026-12-23: fixed-state action-preference audit across default, KL and survival-reward PPO v2

- Run51407119915, conclusion SUCCESS, artifact ID17694024580, ZIP SHA-256 `f4fa7c704ccfd3a26ac738d05f64a8c2b4f277292ec34b59a26ad449be2dab95`. Inference-only, 192 valid constructed observations, nine immutable checkpoints: three seeds for each of default, KL-ablation and survival-reward models. No optimizer/environment learning steps or checkpoint changes.
- Mean P(DRINK) for low vs high thirst: default0.126/0.173; KL0.148/0.199; survival-reward0.148/0.199. Mean P(DRINK) when drinking is geometrically available vs unavailable: default0.594/0.001; KL0.683/0.004; survival-reward0.670/0.008.
- Mean P(EAT) for low vs high hunger: default0.220/0.279; KL0.161/0.247; survival-reward0.204/0.271. Thus policies learn the affordance flags strongly (almost zero DRINK probability when unavailable) but have only modest sensitivity to need urgency; when DRINK is available, its probability is high even at low thirst.
- This fixed-state result explains the observed water-camping/greedy argmax behavior: PPO has learned where an interaction is possible more strongly than when that interaction is necessary. Survival bonus improved episode survival but did not materially strengthen urgency conditioning. A next reward/observation hypothesis is urgency-weighted need relief (e.g. potential of the maximum hunger/thirst need), tested as a separate reversible ablation rather than hard-coded action rules.


## Section 170 — 2026-12-23: maximum-need reward mode implemented and validated; PPO ablation pending

- Added `need_relief_mode` to reward config, with backward-compatible default `sum` and experimental `max`. The max mode computes relief from the change in `max(hunger, thirst)` plus the existing weighted energy term, so a resource action receives need-relief credit when it reduces the currently dominant survival need rather than merely acting on an available resource.
- Added unit tests showing that, when hunger is dominant, drinking does not earn need-relief credit while eating does; invalid modes are rejected. Default sum mode preserves the original formula. Environment tests, compile checks and Gymnasium checker passed in run51408135956.
- Deterministic PPO v2 training with survival bonus0.012 and `need_relief_mode="max"` is queued/running in workflow51408156423: 8 environments, 131,072 steps/seed, seeds101/202/303, model init seed+50,000, default PPO hyperparameters. Result pending.


## Section 171 — 2026-12-23: PPO v2 KL-ablation temperature sweep completed

- Run51406051904, conclusion SUCCESS, artifact ID17695570040, ZIP SHA-256 `4c84429fa3e616bbecfc5250194afe2f0c603525b99f90ed71b46c75e10ee8ab`. Read-only inference over immutable KL-ablation checkpoints; no training or checkpoint modifications.
- Best tested temperature was T=0.75: mean survival1,508.72, food148.0, water437.30, episode return+0.188; 69/240 episodes reached max_steps, 167/240 ended from thirst, 4/240 from hunger. Per-seed survival1,898/1,321/1,308, more consistent than T=1 (1,279/909/1,060).
- T=0.5 produced survival1,131.5 but excessive drinking (617.8/episode) and 147 hunger deaths; T=1 produced1,083.0 survival and 204 thirst deaths. Greedy argmax remained 215 survival and 133 hunger deaths.
- T=0.75 is currently the strongest tested inference temperature for the KL candidate and substantially improves survival over greedy/T=1. It is not accepted as deployment-ready: 167/240 episodes still died of thirst, and the survival-reward model's own temperature sweep is pending.


## Section 172 — 2026-12-23: deterministic CPU settings do not guarantee cross-runner bitwise identity

- Compared deterministic matched-seed runs51405517407 and51406153033. Both used identical `train_ppo_v2.py` blob SHA `386aa2c0fcb49d56423eb7e1718b441f1d073026dfff7b8bb8312338e3b7d86a`, identical environment/train-transfer/requirements blobs, identical Python/NumPy/Gymnasium/SB3/PyTorch versions, one CPU thread, one interop thread, deterministic PyTorch algorithms and identical seeds/configuration.
- Despite this, all three checkpoint hashes differed; seed101 policy tensor relative L2 difference was 13.47%. Stochastic held-out mean survival was 1,117.28 vs1,055.03, with per-seed differences. Therefore cross-runner bitwise reproducibility has not been achieved, even though aggregate performance was similar.
- Added a same-runner, same-process experiment (workflow pending) that resets SB3/Python/NumPy/PyTorch seeds and trains the same seed twice sequentially on one runner, then compares in-memory policy tensors. This will distinguish an internal RNG/reset issue from cross-host numerical initialization/training variation. Do not claim deterministic reproducibility until this test passes.


## Section 173 — 2026-12-23: deterministic PPO v2 survival-bonus rerun completed

- Run51406546249, conclusion SUCCESS, commit `35ad26a30f8d10566211e1cd38f401e997d9258948c90c044647687ee0376adb`. Artifact ID17694813771, ZIP SHA-256 `c9b872169d686d5a0d99c3a8e8ae0bc2622393e5b3a255c79787d4787dac108d`.
- Trained 3 seeds ×131,072 steps, 8 environments, deterministic CPU controls enabled, model seed+50,000, survival bonus0.012, sum need-relief mode, ent_coef0.015/target_kl=None. Runtime settings matched deterministic baseline.
- Stochastic held-out survival averaged1,186.56 (per-seed1,189/848/1,523), food107.92, water143.56, return+11.16. 32/240 episodes reached max_steps, 208/240 ended from thirst. Greedy argmax survival201.32; DRINK48.4% of actions; 104 hunger deaths and136 thirst deaths.
- Relative to deterministic default-reward baseline run51405517407 (stochastic survival1,117.28), the survival bonus gave a modest +6.2% mean survival improvement in this deterministic run, much smaller than the earlier non-deterministic run51404627730 suggested. This indicates meaningful cross-run variability; avoid using the earlier +47% as the expected effect size.
- Return-survival Pearson correlation remains strong: r=0.996 stochastic, r=0.952 greedy. Thus survival bonus improves reward alignment even though the behavioral survival gain is modest. Rule baseline still survives all 240 episodes to 3,000 steps. No model promotion or Production changes.


## Section 174 — 2026-12-24: PPO v2 max-need / stronger-survival reward replication completed

- Run 51408640518, conclusion SUCCESS, artifact ID 17694724876, artifact ZIP SHA-256 `4a4c1da276569e88cec9f52e73f70c9befff5ea72eb22370e8e97f56028436b5`. Three seeds, 131,072 steps/seed, eight parallel environments, v2 relational observations, survival bonus0.012, max-need relief mode, entropy0.015, no target-KL. Same held-out protocol (4 tasks ×20 episodes ×3 seeds).
- Aggregate held-out deterministic survival 336.0 steps, food5.29, water204.06; 167/240 hunger deaths and 73/240 thirst deaths. Stochastic survival 875.85, food36.45, water51.38; 233/240 thirst deaths, 6 max-step episodes, 1 hunger death. The rule baseline survived all 240 episodes to 3,000 steps (food148.94, water152.35).
- Relative to the earlier sum-need / survival-bonus0.012 deterministic rerun (stochastic survival1,186.56), max-need reduced sampled survival by about26%. This does not support replacing sum with max as the default. Keep max-need as an experimental branch only; the rule teacher's successful two-need balancing is not captured by a simple max potential.
- This run used the then-current default reward clipping [-0.1,0.1]; it does not test the unclipped-reward hypothesis added later. No Run65 checkpoints were modified/promoted and no Production/browser simulation changes occurred.


## Section 175 — 2026-12-24: exact same-runner PPO training reproducibility verified

- Run 51409044564, conclusion SUCCESS, artifact ID 17693833439, ZIP SHA-256 `d0e648e366f8942e702852ac1fb8025126b03b1c1de708194e1e932a55bf8064`.
- Trained the same PPO v2 seed101 configuration twice sequentially in one process on the same runner, each for 131,072 steps with eight environments and model initialization seed50101. Reapplied Python/NumPy/PyTorch/SB3 seeds before each replication.
- Policy-state SHA-256 identical in both replications: `c3b16311d3fc4150c35d3a2b954f4a8c79e146973d2e1a005d07fb9a36335c03`; exact tensor equality true, relative L2 delta0, maximum absolute parameter delta0. No checkpoints were saved or modified.
- Conclusion: the current deterministic setup is exactly reproducible within the same process/runner; cross-runner bitwise identity remains unproven and previously differed materially. This separates RNG-reset reproducibility from platform/runtime reproducibility.


## Section 176 — 2026-12-24: reward clipping audit and teacher warm-start candidate prepared

- Confirmed a reward-shaping pathology in the environment: the per-step [-0.1,0.1] clip caps large positive need-relief events (e.g. a successful drink) while small negative need-decay rewards accumulate across many movement steps. Consequently cumulative clipped reward can rank the 3,000-step rule baseline below shorter-lived PPO policies; the default survival bonus also underweights per-step hunger/thirst/energy decay. This is a mechanistic explanation supported by logged reward components, not yet proof that disabling clipping will improve PPO.
- Added configurable reward-clip bounds to the v2 training harness; default values remain unchanged. Added tests for reward-component accounting under wide bounds and for the default cap on a large positive drink-relief reward. Runs51414304380 and51414339298 passed environment tests, compilation and Gymnasium checker.
- Added an observation-only teacher behavior-cloning warm start: teacher trajectories are collected only on the 32 meta-training tasks; only the actor is pretrained, the critic remains uninitialized, and PPO then receives its full 131,072-step interaction budget. Both BC-only and PPO-fine-tuned policies are evaluated on identical held-out seeds. Added tests that teacher actions never select unavailable interactions/illegal moves and that cloning reduces teacher-action cross entropy.
- Workflow 51414866067 is queued for the 3-seed, 8-env BC+PPO experiment using survival bonus0.012, max-need mode, wide reward bounds [-10,10], eight BC epochs. Environment/unit-test validation is still running; no result is claimed yet. This is an isolated research candidate; no production changes or checkpoint promotions.


## Section 177 — 2026-12-24: PPO source audit synthesis and action-mask candidate validated

- Completed a source-level pass over the actual Run65 training path (environment.py, train_transfer.py, train_ppo.py, train_reptile.py), the v2 candidate and its tests. Run155 already verified that the Run65 source blobs for environment/train_transfer/train_reptile are byte-identical to the source used to create the immutable Run65 checkpoints.
- The project does not implement a custom PPO optimizer: it calls Stable-Baselines3 PPO 2.9.2. The recorded Run65 defaults are standard SB3 behavior: advantage normalization enabled, value clipping disabled, value coefficient0.5, max gradient norm0.5, target-KL unset. The rollout collector correctly bootstraps time-limit truncations from terminal observations; no project-specific GAE/rollout termination defect was found in the reviewed path. The current training code uses a feed-forward categorical actor, not an RNN or map-memory model.
- Confirmed actionable weaknesses are around the PPO/environment interface rather than a defect in the PPO library: Run151 establishes spurious absolute-coordinate sensitivity; the per-step reward clip can cap rare positive need relief while small negative need decay accumulates; standard PPO has no invalid-action mask despite the v2 observation already exposing legal-move and eat/drink affordances; greedy argmax is substantially worse than categorical sampling at a tuned temperature; and the policy underweights urgency relative to the rule teacher. These are separate hypotheses and are being isolated in experiments rather than changed together.
- Added EmbodiedSurvivalEnvV2.action_masks() and a separate SB3-Contrib MaskablePPO candidate. The mask is derived from the exact v2 legality/affordance channels (8 legal movement flags, can-eat, can-drink); it does not alter world transitions or reward. Tests verify mask/observation parity, at least one valid action in sampled states, and that MaskablePPO never samples a masked action.
- Mask/action tests, unit suite, compile checks and Gymnasium checker passed in runs51415861757 and51415879249. The dedicated MaskablePPO held-out training/evaluation jobs are running in runs51415691147,51415711081 and51415879249; the latest run also verifies the exact SHA-256 hashes of all three standard v2 survival-reward comparison checkpoints before loading them. No candidate has been promoted.
- Unclipped-reward PPO runs51414419150 and51414445977 and teacher-BC PPO runs51414866067,51414889248,51415230129 and51415248205 remain in progress. Do not treat any pending run as a result. All changes remain on feature/core-evolution; immutable Run65 checkpoints, main, Production and browser simulation are untouched.


## Section 178 — 2026-12-24: PPO v2 unclipped-reward experiment completed

- Run51414419150, conclusion SUCCESS, artifact ID17696909182, ZIP SHA-256 `83db33108e4406a3a6509f4e7d755d0612ee886d17f62462224d3b38c950995d`. Three seeds ×131,072 steps, eight parallel environments, v2 observations, survival bonus0.002, sum-need mode, entropy0.015, target-KL unset. Only reward clip bounds changed to [-10,10], effectively disabling clipping.
- Compared with deterministic matched-seed default-reward run51405517407 (same training budget, seeds, initialization offset, PPO settings, held-out tasks and evaluation seeds), stochastic mean survival rose from1,117.28 to1,322.83 (+18.4%); mean return rose from-0.103 to+3.667; episodes reaching max_steps rose42/240→47/240; thirst deaths fell198→191, with 2 hunger deaths in the unclipped run. Episode return/survival Pearson correlation rose0.345→0.984, confirming much better reward alignment.
- The mean improvement is strongly seed-dependent: seed101 survival fell from1,741 to1,001 (-740); seed202 rose628→1,590 (+963); seed303 rose984→1,378 (+394). Thus unclipping is a promising reward correction, not yet robust across seeds. Greedy deterministic survival barely changed (248.48→249.29) and still suffers severe action collapse. The rule teacher remained at3,000 steps in all240 episodes (food148.94, water152.35); unclipped PPO is not yet near the teacher.
- Conclusion: default per-step reward clipping materially suppresses reward/survival alignment, but removing it alone does not solve policy competence and can increase seed sensitivity. Keep the v1 default untouched; continue paired unclipped experiments with stronger survival signal, BC initialization and action masking. No checkpoint promotion, Run65 modification, Production or browser-simulation change.


## Section 179 — 2026-12-24: sum-need reward telescoping property formally tested

- Run51416389927, environment/unit tests SUCCESS; new regression test confirms over a rollout that the cumulative raw sum-need relief is exactly `((hunger_start-hunger_end) + (thirst_start-thirst_end) + 0.25*(energy_end-energy_start))/100` within float precision.
- Thus, before per-step clipping, the undiscounted sum-need component is an endpoint potential difference, not a separately accumulated reward for each successful eat/drink event. PPO uses gamma0.99, while the current term is `Phi(s_next)-Phi(s)` rather than the policy-invariant shaping form `gamma*Phi(s_next)-Phi(s)` (with terminal potential handled explicitly). This mismatch can alter the effective objective and discount credit assignment; it is a design hypothesis to test, not yet a proven cause of all policy failures.
- Keep the existing reward unchanged for the completed runs. Next controlled reward candidate should compare the current sum-need delta against a gamma-matched potential-shaping term and/or explicit survival/resource-event reward, using identical seeds/tasks and retaining the unclipped-vs-clipped comparison. No changes to Run65 or Production.


## Section 180 — 2026-12-24: stronger survival signal + lower entropy/KL PPO v2 run completed

- Run51414445977, workflow SUCCESS, artifact ID17697993838, ZIP SHA-256 `afed6a8763488fd887ef0623f0eb406d607a7df5971bab7825d6ad32e83ced04`. Three seeds ×131,072 steps, eight environments, v2 relational observations, sum-need reward, clipping disabled [-10,10], survival bonus0.01, entropy0.005, target-KL0.03. Held-out protocol remains 4 tasks ×20 episodes ×3 seeds.
- Mean stochastic survival1,575.23 steps; mean episode return17.08; 68/240 episodes reached the 3,000-step limit, 171 ended from thirst and 1 from hunger. Compared with the unclipped .002-survival/.015-entropy/no-KL run51414419150, stochastic survival improved19.1% (1,322.83→1,575.23), max-step episodes rose47→68 and thirst deaths fell191→171.
- Deterministic survival improved from249.29 to419.77 steps (+68.4%), but only2/240 episodes reached max_steps; greedy policy still is not reliable. Seed-level stochastic means: seed1011,588.68; seed2021,920.98; seed3031,216.04. This is better overall, but seed303 regressed relative to the prior unclipped .002 run (1,377.56→1,216.04), so variance remains.
- The rule teacher still reaches3,000 steps in all240 episodes. The new PPO candidate is a substantial improvement but remains far from acceptance. Since survival bonus, entropy coefficient and target-KL changed together, their individual contributions are not yet isolated. A read-only temperature sweep for this exact checkpoint set is queued as run51417646033. No promotion or Production changes.


## Section 181 — 2026-12-24: teacher behavior-cloning + PPO results completed

- Max-need BC run51414866067, SUCCESS, artifact17699042165, ZIP SHA-256 `32fc9e8b9c4d5e629cde0658281779166ec9a8a019bb1990774a910534cec581`. Reward: survival bonus0.012, max-need mode, no clipping, entropy0.015, no target-KL. Each seed generated96,000 teacher observations from the32 meta-training tasks, cloned actor8 epochs (96,000 samples/seed), then PPO trained131,072 steps. BC train cross-entropy fell2.30→0.18–0.21 and teacher-action accuracy reached94.4–94.7%, but BC-only held-out survival was only203.38 stochastic /458.62 deterministic; PPO fine-tuning raised it to1,382.30 stochastic /1,155.22 deterministic (49/240 max-step episodes). Max-need remains inferior.
- Sum-need BC run51415230129, SUCCESS, artifact17698282236, ZIP SHA-256 `8317b52709dc4e7bad62d046bf7d477c5ac4a9e77bad16fb1541ba84b060b567`. Same seeds, BC dataset, epochs, PPO budget, entropy and no-clipping bounds; only need-relief mode changed to sum. BC-only remained weak (203.60 stochastic /470.51 deterministic), but after PPO fine-tuning survival rose to1,916.51 stochastic /1,529.24 deterministic; 117/240 stochastic episodes and92/240 deterministic episodes reached max_steps, with123 stochastic thirst deaths and no stochastic hunger deaths. Seed means (stochastic):1012,248;2022,178;3031,323. Teacher remained3,000 in all240 episodes.
- Sum-need BC+PPO is the best candidate so far: +21.7% stochastic survival versus the stronger no-BC PPO run51414445977 (1,575.23→1,916.51), with improvement in all three seed means; deterministic survival is more than3× the no-BC strong candidate. Sum mode also outperformed max mode by38.7% stochastic survival (1,916.51 vs1,382.30) and 117 vs49 max-step episodes. The BC actor alone is not competent on held-out tasks despite ~94–95% training accuracy; the subsequent PPO interaction phase is essential. No checkpoint promotion.

## Section 182 — 2026-12-24: initial MaskablePPO v2 experiment completed

- Run51415711081, SUCCESS, artifact17697752440, ZIP SHA-256 `61bae2af891deb2fedca4afdad461e6acde0502d64bba1ee7884660f5ec918bf`. Same v2 observation and world dynamics, survival bonus0.012/sum mode, default clipping, entropy0.015, no target-KL, 131,072 steps/seed and eight environments. Compared on identical held-out seeds against the immutable standard v2 survival-reward checkpoint and Run65 v1.
- MaskablePPO stochastic survival averaged1,274.74 versus213.09 for the standard v2 checkpoint on this evaluation-seed block; maskable policy improved in11/12 seed-task groups, with mean paired improvement495/1,316/1,374 steps for seeds101/202/303. Maskable blocked moves were exactly0 versus3.57 per episode for standard v2. Maskable deterministic survival averaged265.76, still poor. The teacher rule remained3,000 in all240 episodes.
- This confirms that the validity mask is applied correctly and is promising for stochastic survival, but the result is from one training/evaluation run and is sensitive to evaluation seed block; independent maskable replications are running. The maskable model is still below the BC+PPO sum candidate and was trained with clipped rewards, so a matched strong-reward maskable experiment is being prepared. No checkpoint promotion or Production change.


## Section 183 — 2026-12-24: BC-max and MaskablePPO replications inspected

- Independent max-need BC+PPO replication run51414889248, SUCCESS, artifact17696839579, ZIP SHA-256 `cd029eb20efd0ab91569bbc0f941d0b5c9164e062450bf64d41305b1daa756d9`. PPO stochastic survival1,407.82 vs1,382.30 in the first max-need run; deterministic1,103.84 vs1,155.22. BC-only stochastic204.32 vs203.38. This confirms max-need BC+PPO is reproducible but consistently below the sum-need BC candidate.
- MaskablePPO replication run51415691147, SUCCESS, artifact17699705693, ZIP SHA-256 `755b09f319b43097b03aad7247b1a1dbf00c9f015f9c38b6031ff48b68361931`; and run51415879249, SUCCESS, artifact17698873118, ZIP SHA-256 `27aa33aa15831aa7f948134b8e8d3fca9beadefa11fe0e5efb33a6266e537fbf`. Both later runs produced identical results: stochastic survival976.06, 38/240 max-step episodes, 201 thirst deaths, 1 hunger death, blocked moves0; deterministic survival222.03, also blocked moves0. The earlier maskable run51415711081 was higher at1,274.74 and65 max-step episodes. All three masked runs substantially outperformed the standard v2 checkpoint on the same held-out block (213.09), but between-run variation confirms sensitivity to runtime/seed conditions.
- Masking reliably eliminates blocked moves but does not fix deterministic argmax competence. The current best learned candidate remains BC+PPO sum-need (1,916.51 stochastic /1,529.24 deterministic); the matched strong-reward MaskablePPO and gamma-matched potential-shaping BC runs are still pending. No promotions or Production changes.


## Section 184 — 2026-12-24: BC-only held-out action-distribution failure isolated

- Read-only analysis of the BC-sum artifact shows why high teacher-training accuracy did not transfer to held-out behavior. The BC-only stochastic policy averaged ~40% north movement, only2.3% eat actions and17.2% drink actions, versus the teacher's25.7% north,13.8% eat and5.1% drink on the same held-out episodes. It incurred60.5 blocked moves and31.34 failed drink attempts per episode, and survived only203.6 steps on average despite93.7–95.5% teacher-action training accuracy.
- After PPO fine-tuning, the same BC-initialized policy shifted toward a more balanced action distribution (eat7.4%, drink12.8% in stochastic evaluation), reduced blocked moves to13.23/episode and failed drink/eat attempts to7.16/5.83, and reached1,916.51 mean survival. This confirms that the teacher actor warm-start is not a standalone policy; PPO interaction is necessary to correct out-of-distribution action errors.
- Implication: combine exact action masking with BC warm-start in a future controlled run, and report per-action BC confusion/accuracy rather than relying on aggregate accuracy. This is a diagnosis, not a change to the completed candidates.


## Section 185 — 2026-12-24: second sum-need BC+PPO replication reveals cross-run sensitivity

- Second sum-need BC+PPO run51415248205, SUCCESS, artifact17699756436, ZIP digest `378ca9888cab7bc6bfdb8ba6d4fe098cfe423d62b281e500535bd76022e0f294`. Same five critical source files (environment.py, environment_v2.py, train_ppo_v2.py, train_transfer.py, requirements.txt) were fetched at both run commits and verified byte-identical; runtime versions were also identical (Python3.11.18, NumPy2.4.6, Gymnasium1.4.0, SB3 2.9.2, Torch2.16.0+cpu, deterministic algorithms enabled).
- Despite identical source/runtime and same seeds/configuration, held-out PPO survival differed materially: first sum-BC run51415230129 had1,916.51 stochastic /1,529.24 deterministic mean survival; second had1,307.51 stochastic /1,275.98 deterministic. Max-step episodes fell117→58. Per-seed stochastic means in the second run were1,472/1,601/849 (seeds101/202/303). BC cross-entropy/accuracy remained very close between runs, while PPO fine-tuning outcomes diverged. This demonstrates that same-runner reproducibility does not imply cross-runner reproducibility; CPU/runtime execution differences or low-level nondeterminism can materially alter learning trajectories.
- Revised interpretation: BC+PPO sum-need is promising but not yet robustly better than the strong no-BC PPO candidate. Across these two replications, its average stochastic survival is about1,612 steps, only modestly above the1,575 strong no-BC result, with large run-to-run spread. Do not select a single best checkpoint on the first run alone.
- Added tensor-level SHA-256 hashes for BC and final PPO policy state dicts, plus platform/machine/processor/CPU-count metadata, to future training reports. The MaskablePPO trainer now records the same tensor hash and hardware metadata. This will distinguish actual policy-weight divergence from ZIP metadata differences in future replications.


## Section 186 — 2026-12-24: gamma-matched potential-shaping BC+PPO candidate rejected

- Run51417378374, SUCCESS, artifact17700315580, ZIP SHA-256 `75eee4404513450fd268bc616e75dc36d0a533abc939a90881fbf249a15dd9ba`. Three seeds ×131,072 PPO steps, eight environments, same 96,000-sample teacher BC warm start/8 epochs, survival bonus0.012, no clipping, entropy0.015, no target-KL. Only need-relief mode differed from the BC+PPO sum control: `potential_sum` with potential_discount0.99 (matching PPO gamma).
- Held-out mean survival was only627.70 stochastic and387.95 deterministic; just6/240 stochastic episodes reached max_steps,234 ended from thirst. BC-only remained at203.38 stochastic /458.62 deterministic, as expected because the teacher pretraining data/actor was unchanged. This is far below the sum-delta BC+PPO runs (1,916.51 and1,307.51 stochastic) and below the strong no-BC PPO candidate (1,575.23).
- Conclusion: the gamma-matched potential reward mode is not useful in this current PPO/BC training setup and is rejected as a candidate for now. Keep the existing sum-need delta for future PPO experiments; do not promote potential_sum. Unit tests for its formula and terminal handling passed, but theoretical shaping correctness did not translate into empirical competence. No Production or checkpoint changes.


## Section 187 — 2026-12-24: strong PPO v2 inference temperature sweep completed

- Read-only run51417646033, SUCCESS, artifact17699488241, ZIP SHA-256 `5329550e5b6996223bec35b6494cfb0fa87c4586f9e541f32c5b18d58c2b8310`. Evaluated the immutable strong unclipped checkpoints from run51414445977 on the same held-out episode seeds at temperatures0,0.5,0.75,1,1.25,1.5,2. No training, optimizer steps or checkpoint changes.
- Temperature0.5 was best: mean survival2,439.94 steps,147/240 episodes reached max_steps,15 hunger deaths and78 thirst deaths. Temperature0.75:1,985.77 steps/105 max-step episodes; temperature1.0:1,559.84/65; greedy argmax:419.77/2; temperature2.0:352.38/0. Temperature0.5 beat0.75 in10/12 seed-task groups. This confirms greedy argmax is not an appropriate inference mode for this categorical policy; a lower sampling temperature materially improves survival.
- At temperature0.5 the policy chooses DRINK in41% of actions, so the survival gain is accompanied by strong drink-action bias (and a high reported drink count). It is not yet a balanced or efficient policy; action-mask and BC candidates may produce different optimal temperatures. The temperature sweep used the pre-fix diagnostic whose episode_return field was evaluated under default reward settings, so do not interpret those return values; survival/termination metrics are unaffected by reward configuration. Future sweeps now read reward_config from the training artifact.
- This is an inference setting for this specific strong checkpoint family, not a universal model default and not a Production promotion.


## Section 188 — 2026-12-24: BC+PPO same-process reproducibility confirmed exactly

- Run51419914415, SUCCESS, artifact17700655561, ZIP SHA-256 `f140ae5ca4ad8f64bd132982cfc33e51abb8b86fb0967570be65c929f4d2460b`. Two complete BC+PPO sum-need replications were trained sequentially in one process on the same runner (seed101, 131,072 PPO steps, eight environments, 96,000 teacher samples, eight BC epochs, survival bonus0.012, no clipping, entropy0.015).
- Both replications produced the exact same teacher dataset hash `63c62ac123092c36c736ee13c884c9eaa1e7a8ffc3699c5b5c20c02379abad79`, BC actor state hash `22ad5431f432224c197830df495e8b218a0860e829a82273193e0fe624a01a6a`, and final PPO actor state hash `5ea6f168095fc8300b27fbad0019707f94b1d0c71c98be08dbf60b4747c90ec1`. BC cross-entropy delta0; deterministic/stochastic held-out survival deltas0 on all four tasks.
- Runtime: Python3.11.18, NumPy2.4.6, Gymnasium1.4.0, SB3 2.9.2, Torch2.16.0+cpu; Linux Azure x86_64, four CPUs, Torch one thread, deterministic algorithms enabled. No checkpoints saved or promoted.
- Conclusion: the BC+PPO training path is exactly reproducible within one process/runner when all RNGs are reset. The large differences between separate GitHub Actions runs therefore arise across-runner/platform execution or another process-boundary source, not a random drift inside a fixed run. Future training artifacts now include policy tensor hashes and runner hardware metadata to localize this.


## Section 189 — 2026-12-24: strong BC+PPO and matched strong MaskablePPO results

- Strong BC+PPO sum-need runs51418422542 and51418448895 both SUCCESS, artifacts17700755560 (SHA-256 `10d32b93391fab19cb2729b01afd2b2562a0dcef6d98c77199cf528ea8fa7011`) and17700196751 (SHA-256 `51845b8206cb74f9650b12d5c78d72dbe894e7520bc989c8ced008d5b1603a2f`). Both used the same teacher BC warm start, survival bonus0.01, sum mode, no clipping, entropy0.005, target-KL0.03. Results were identical across both artifacts; inner `policy.pth` and `policy.optimizer.pth` hashes matched for all three seeds. Stochastic survival1,606.51; deterministic1,374.94;86/240 stochastic episodes reached max_steps,154 thirst deaths,3 hunger deaths. BC-only remained weak (203.38 stochastic). This is reproducible but does not beat the best strong no-BC inference result at T0.5.
- Matched strong MaskablePPO run51418232299, SUCCESS, artifact17698298933, SHA-256 `a6de8890818c4db514b33110938e8dd848e187f75f6e2cea2fe9208d677ce871`. It uses the exact strong standard PPO configuration (survival0.01, sum mode, no clipping, entropy0.005, target-KL0.03), same 8-env/131,072-step budget and seed/init offsets; standard comparison checkpoint hashes are verified. On the same held-out episodes, MaskablePPO stochastic survival1,935.33 vs483.85 for standard PPO (+300%); max-step episodes106 vs0; thirst deaths133 vs91 and hunger deaths1 vs149. Maskable blocked moves and failed eat/drink attempts were all0; standard had5.81 blocked moves and nonzero failed interactions per episode. Teacher reached3,000 in all240 episodes.
- MaskablePPO deterministic survival was only297.99 (one max-step episode), so categorical sampling remains essential. At temperature1 the matched masked model is a strong candidate, close to the BC+PPO sum result; a read-only masked temperature sweep is queued. A second matched strong MaskablePPO training replication remains in progress. No checkpoint promotion or Production changes.


## Section 190 — 2026-12-24: strong MaskablePPO replication and temperature sweep reproducibility

- Second matched strong MaskablePPO run51418255372, SUCCESS, artifact17698738853, ZIP SHA-256 `1fc2321c33fe6668a0da016af5c5004bbeb70551a26d79b9b97173962c1b3e60`. On the same held-out episodes, stochastic survival1,903.37 vs1,935.33 in the first run;118 vs106 max-step episodes;122 vs133 thirst deaths; zero hunger deaths and zero invalid/failed actions. Deterministic survival442.71 vs297.99. The standard PPO checkpoint comparison remained483.85 stochastic with149 hunger/91 thirst deaths. This confirms the masked stochastic gain across two training replications.
- The duplicate strong-PPO temperature sweep run51417663872, artifact17699438247, SHA-256 `f6e3ee062b370780caee1b1a1c540746cefb7d47f116538c6cde91934c5de969`, reproduced the first sweep exactly at every temperature and termination count. Temperature0.5 remains best at2,439.94 mean survival and147/240 max-step episodes;0.75 gives1,985.77;1.0 gives1,559.84. This validates inference diagnostic reproducibility for the fixed checkpoint set.
- Current strongest candidates: standard PPO v2 strong checkpoint at T0.5 (2,439.94 survival, but 41% drink actions); matched MaskablePPO at T1 (about1,920 survival, zero invalid actions, more balanced food/water). The upcoming MaskablePPO temperature sweep will test whether lower temperature improves survival without losing action validity. No checkpoint promotion.


## Section 191 — 2026-12-24: BC+PPO sum-need inference temperature sweep completed

- Read-only run51419204634, SUCCESS, artifact17701090641, ZIP SHA-256 `c266b4a900a9b24a81935a33b6dd736c37592d60637e62d2a09a482c2d9c5be5`. It evaluated the first BC+PPO sum-need checkpoint set from run51415230129 on identical held-out seeds at temperatures0/0.5/0.75/1/1.25/1.5/2, loading the exact reward configuration from the source training artifact.
- Temperature0.75 was best: mean survival2,137.14 steps,139/240 max-step episodes,100 thirst deaths and1 hunger death. Temperature0.5:2,027.35/136 max-step; temperature1.0:1,910.60/115; greedy:1,529.24/92; temperature2.0:644.61/5. Thus the BC+PPO sum candidate prefers T0.75, while the no-BC strong candidate preferred T0.5; inference temperature is checkpoint-family dependent.
- At T0.75 the BC+PPO policy still averages12.78 blocked moves and2.8 failed drinks/3.4 failed eats per episode. It is not as action-valid as MaskablePPO, and the second BC+PPO training replication was weaker at T1. A duplicate sweep and the masked-policy temperature sweep remain in progress.


## Section 192 — 2026-12-24: masked temperature sampling validated; final replications pending

- Run51422053385, SUCCESS: added a regression test that exercises the custom inference-temperature sampler for MaskablePPO at temperatures0/0.5/1/2 and asserts it never selects an action masked by the live environment. The full unit suite and compile checks passed.
- Read-only MaskablePPO temperature sweeps are running in51421785554 and51421811614 on the matched strong checkpoints, using the same 950,000-seed evaluation block and action mask at every decision. The second BC+PPO sum-need temperature sweep51419227070 is also running.
- Independent no-BC strong PPO v2 replications are running in51421275042 and51421297702 with the same strong configuration as Run51414445977; both first passed environment/unit tests and downloaded immutable Run65 comparison checkpoints. These will measure cross-run stability with tensor-state hashes and hardware metadata.
- All active work remains isolated to feature/core-evolution; no Main/Production/browser simulation or Run65 checkpoint changes.


## Section 193 — 2026-12-24: полный реестр GitHub Actions восстановлен; финальные результаты сверены

### Объём аудита и границы проверки
- Прочитан текущий `NEURO_CORE_CHAT_CONTINUITY_LOG.md` целиком (301,044 символа; Sections 74–88 и 93–192). В нумерации журнала отсутствуют Sections 89–92; разрыв не заполнен догадками, последовательность восстановлена по реестру GitHub Actions и артефактам.
- Получен полный список GitHub Actions runs репозитория `zubod/neuroverse`: 1,186 запусков в двух workflow.
  - `NEURO CORE N1 validation`: 919 runs, из них 628 success и 291 failure; 841 запуск на `feature/core-evolution`, 78 на `feature/neuro-core-n1`. Это CI-валидация N1/SFT-данных, схем, holdout-разделения, synthetic corpora, supervisor fixtures и RepairController V4 tests; workflow не выполняет PPO/языковое обучение. Последний Run #919 (ID `51089710336`, commit `e6ce56cc5cf858761f1f895b82061306c13acf4de8ea3341f9e9c88739b4363a`) завершился success; в логе подтверждены 473 passing tests. Проверены workflow definition, run metadata, последний успешный job log и выборочные промежуточные failure logs; не каждый из 291 исторических N1 failure log открывался по отдельности.
  - `NEURO CORE Embodied Agent`: 267 runs, все на `feature/core-evolution`: 189 success, 22 failure, 56 cancelled; активных runs нет. Все 22 failure job logs просмотрены и причины сгруппированы. У 56 cancelled запусков jobs не были созданы, поэтому их нельзя считать результатами экспериментов.
- Получен список всех 86 Actions artifacts Embodied workflow; все 86 архивов скачаны в активную рабочую среду. Проанализированы ключевые training/evaluation summaries, seed reports, температурные sweep и diagnostic reports. Не каждый второстепенный JSON из каждого архива пересчитан вручную.
- Никаких training jobs, optimizer runs, изменений кода среды, checkpoint promotion или Production deployment в ходе этого аудита не запускалось.

### Восстановленная хронология embodied-экспериментов
1. Runs #1–3: исходный PPO pilot и независимые повторы. PPO seed 42 после 300,000 шагов показал 868.8 среднего survival на 30 эпизодах против baseline 160.17. Независимые seeds 43/44 на 100 эпизодах дали 540.58 и 626.21 survival против baseline 163.19. Это подтвердило обучаемость PPO, но не обобщение.
2. Run #28: transfer/fast-adaptation benchmark, не Reptile. После исправления water-navigation setup meta-initialized PPO на 10,240 шагах достиг примерно 231 survival против 139.61 у scratch PPO, но результат не стал доказательством устойчивого learning-to-learn.
3. Run #39: настоящий Reptile outer loop с PPO inner updates. Reptile не научился пить и уступил multi-task PPO; acceptance gate не пройден.
4. Runs #55–64: найден и исправлен boundary no-op feedback bug: движение, зажатое границей, ошибочно считалось успешным. Paired replay старых checkpoint подтвердил исчезновение ложных success, но не улучшил выживание. Исправленная среда проверена до следующего обучения.
5. Run #65: Reptile и multi-task PPO заново обучены на исправленной среде (3 seeds, 131,072 interactions/seed). Reptile: frozen survival 140.113, successful water 0; даже после 10,240 адаптационных шагов survival не вырос. Multi-task PPO оказался лучше, но также слаб и seed-sensitive.
6. Runs #73–112 и #117–124: read-only аудит параметров, state-conditioning, GAE, rollout/action alignment и reward attribution; Run #118 potential-based water shaping не решил drinking failure. В Runs #112/#124 246 успешных питьевых действий были ошибочно отнесены к distance bin 2–4 из-за float32 round-trip при декодировании целого Manhattan distance. Run #158 подтвердил исправление: все 246/246 успешных drink оказались в adjacent_le1; это была ошибка диагностической категоризации, не ошибка геометрии среды или перехода.
7. Runs #129–130: PPO transfer/adaptation и Reptile dynamics. PPO meta-init в aggregate превосходил scratch на 10,240 шагах, но результат сильно зависел от seed и не прошёл критерий устойчивого learning-to-learn. Reptile адаптация не улучшила целевое water-seeking поведение.
8. Runs #141–158: fixed-state, actor, gradient, translation и source audits. Выявлена выраженная зависимость PPO от абсолютных x/y даже в boundary-safe probes; обоснован переход к relational observations. Также уточнены дистанционные и thirst-bin float32 tolerance.
9. Runs #159–162: PPO v2 relational observations. Первый v2 улучшил survival относительно Run65 PPO, но greedy argmax оставался патологичным; sampling temperature резко влияла на результат. Восемь envs и entropy/KL ablations дали неоднозначные/seed-sensitive улучшения.
10. Runs #163–175: воспроизводимость и reward. Повторные запуски на разных runners расходились даже при одинаковом коде/seed/runtime; same-process PPO training воспроизводился точно. Survival bonus 0.012, max-need mode, clipping и lower entropy/KL проверялись отдельно/парно; max-need не превзошёл sum. Подтверждено, что текущий sum-need delta телескопируется, а gamma-matched potential_sum в дальнейшем эксперименте оказался слабым.
11. Runs #176–180: reward clipping отключён диапазоном [-10,10], усилен survival bonus, снижены entropy и target-KL. Сильный no-BC PPO v2 кандидат (Run `51414445977`, artifact `17697993838`) показал 1,575.23 mean stochastic survival при T=1; read-only sweep (Runs `51417646033` и `51417663872`) выявил T=0.5 как лучший для этого checkpoint family: 2,439.94 mean survival, 147/240 episodes достигли 3,000, 15 hunger и 78 thirst terminations. При этом DRINK составлял около 41% действий; это сильный, но не сбалансированный/не production-ready кандидат.
12. Runs #181–191: BC+PPO и MaskablePPO. BC-only policy плохо переносился на held-out tasks несмотря на 94–95% teacher-action accuracy; PPO fine-tuning был необходим. Sum-need BC+PPO оказался лучше max-need, но отдельные cross-run replications расходились (1,916.51 против 1,307.51 survival). Gamma-matched potential_sum BC+PPO отвергнут (627.70 survival). Strong BC+PPO конфигурация воспроизвелась в двух отдельных runs с одинаковыми checkpoint tensor hashes; T=0.75 sweep первой sum-need BC+PPO модели дал 2,137.14 survival и 139/240 max-step episodes, но оставались blocked/failed interactions.
13. Strong MaskablePPO (Run `51418232299`, artifact `17698298933`) и его вторая training replication `51418255372` дали близкие T=1 результаты (1,935.33 и 1,903.37 survival). Маскирование стабильно устраняло blocked moves и failed eat/drink actions, но greedy inference оставался слабым.
14. Runs #261–262: два no-BC strong PPO v2 replication runs завершились. Run #261 (artifact `17699469104`) дал 1,224.06 stochastic survival; Run #262 (artifact `17701831353`) — 1,575.23. Оба использовали одни и те же training seeds 101/202/303 и initialization offsets 50,101/50,202/50,303, одинаковые версии runtime и byte-identical `train_ppo_v2_no_bc.py` / `environment_v2.py`; при этом policy tensor hashes и результаты различаются. Это cross-run sensitivity, а не независимая проверка на новых seed. Не считать эти два запуска подтверждением межseed-обобщения.
15. Runs #264–265: два read-only MaskablePPO temperature sweeps завершились success и дали идентичные результаты. На 240 эпизодах для каждой температуры (3 seeds ×4 held-out tasks ×20 episodes) лучший T=0.75: mean survival 2,147.47; 121/240 max-step; 10 hunger и109 thirst terminations. При всех температурах: 0 blocked moves, 0 failed eat и0 failed drink. T=0.5 дал1,697.49; T=1.0 —1,967.26. Это лучший проверенный компромисс MaskablePPO на текущем checkpoint family.
16. Run #266 (`51422053385`) добавил и прошёл regression test custom temperature sampler: он не выбирает masked action при температурах0/0.5/1/2. Run #267 (`51422971952`) успешно прошёл environment/unit/compile checks, включая compile check no-BC trainer. Последний актуальный run завершён success; незавершённых Embodied jobs нет.

### Текущая оценка и ограничения
- Лучший абсолютный survival среди исследованных checkpoint families: standard PPO v2 T=0.5 — 2,439.94. Лучший MaskablePPO результат — T=0.75, 2,147.47 при нулевых invalid/blocked actions. BC+PPO sum T=0.75 — 2,137.14, но с остаточными invalid/blocked interactions. Это исследовательские checkpoint families, не production promotion.
- Rule teacher достигал 3,000 шагов во всех 240 held-out эпизодах в ряде сравнений; learned policies ещё не достигли teacher baseline стабильно. Вода/голод, баланс двух потребностей, action distribution, seed/run variance и перенос на новые task distributions остаются открытыми задачами.
- Принцип Section 96 сохраняется: нужен единый embodied NEURO CORE; PPO — inner-loop policy learning/adaptation, настоящий Reptile — outer-loop meta-update, а не отдельный runtime-агент и не переименование multi-task PPO. Текущие результаты Reptile не прошли acceptance gate.
- Все 267 Embodied runs выполнены на `feature/core-evolution`; Main/Production не использовались для этих экспериментов. Исторический branch incident из Section 157 остаётся отмеченным: один diagnostic file кратковременно добавлялся в `main`, затем удалён; сейчас этот путь на `main` отсутствует (404), Production не менялся.
- Текущий `feature/core-evolution` HEAD на момент аудита: `6c4219b5c3889069f4409f3016d42cbd6e93d6ea6cbf6f264f02e904ffd20608`. Этот раздел — сверка истории и результатов; он не меняет код, checkpoints или deployment.


## Section 194 — 2026-12-24: следующий этап PPO/MaskablePPO проверок запущен

### Подтверждённые изменения кода
- В `train_ppo_v2_no_bc.py` добавлен явный сброс Python/NumPy/PyTorch/SB3 global RNG к `seed + 50_000` до создания векторной среды для каждого training seed. Seed среды остаётся исходным `seed`; seed инициализации PPO остаётся `seed + 50_000`.
- В no-BC training manifest добавлены сведения о CPU модели через `/proc/cpuinfo`, `lscpu -J` и thread environment. Это позволит сопоставить расхождения checkpoint tensor hashes с реальной конфигурацией runner, а не только с общим числом CPU.
- Добавлен `verify_ppo_v2_no_bc_cross_process_reproducibility.py`: два полных запуска strong no-BC PPO v2 (3 seeds ×131,072 steps) выполняются в двух свежих Python processes на одном runner; сравниваются policy tensor hashes, фиксируются hardware metadata и логи обоих запусков.
- В `train_maskable_ppo_v2.py` добавлен необязательный teacher warm-start. По умолчанию BC выключен, поэтому существующий MaskablePPO baseline не меняется. При включении teacher actions предварительно проверяются через `env.action_masks()`; BC обновляет только actor, после чего выполняется обычное MaskablePPO обучение.
- Тот же явный per-seed RNG reset и полный CPU/thread fingerprint распространены на общий `train_ppo_v2.py` и `train_maskable_ppo_v2.py`; новые отчёты фиксируют `lscpu`, CPU model, thread environment и MKLDNN deterministic flag. Это унифицирует protocol для PPO, BC+PPO и MaskablePPO будущих запусков.
- Добавлен unit test, проверяющий, что teacher dataset содержит только разрешённые действия и actor действительно изменяется после BC.

### Запущенные проверки
- Run #270, ID `51431732984`: Environment tests прошли. Параллельно выполняются:
  - fresh-process reproducibility audit (job `158926933244`);
  - paired temperature sweep двух no-BC PPO v2 checkpoint families на одинаковых evaluation seeds (job `158926933315`);
  - paired temperature sweep двух strong MaskablePPO checkpoint families на одинаковых evaluation seeds (job `158926933373`).
- Run #273, ID `51431910593`: успешно прошёл environment/unit/compile checks, включая compile check нового fresh-process diagnostic script.
- Run #274, ID `51432223593`: environment tests успешно завершились после добавления optional MaskablePPO BC path.
- Run #275, ID `51432262818`: environment tests прошли; job `158928655092` запущен для обучения MaskablePPO + verified teacher warm-start на seeds 101/202/303, 131,072 steps/seed.
- Run #276, ID `51432413540`: успешно прошёл environment/unit/compile checks; 49 tests passed, включая `test_teacher_warm_start_uses_only_legal_actions_and_updates_actor`.
- Runs #277 (`51433288892`) и #278 (`51433298202`) выполняют CI после унификации RNG/hardware metadata в PPO и MaskablePPO trainers; оба пока in progress.
- На последней проверке Run #270 (`51431732984`) продолжал выполнять три paired/reproducibility jobs, а Run #275 (`51432262818`) — MaskablePPO BC training. Их результаты и артефакты ещё не получены; не считать их завершёнными.

### Защитные границы
- Все изменения и workflow runs остаются на `feature/core-evolution`.
- Main, Production, исходный Run65 и reference checkpoints не изменялись.
- Новые обученные модели не продвигаются автоматически; результаты сначала будут сверены по seed, action distribution, invalid actions, termination reasons и checkpoint tensor hashes.
- Ни один pending run не записывается как успешный до получения его итогового статуса и артефактов.
## Section 195 — 2026-12-24: свежие PPO репликации подтвердили детерминизм процесса; BC-MaskablePPO проверяется отдельно

### Run #270 — завершённые paired sweeps и fresh-process audit
- Run #270 (51431732984) завершился SUCCESS; все три experiment jobs завершились SUCCESS, артефакты скачаны и проверены:
  - fresh-process reproducibility artifact 17706581624;
  - paired no-BC PPO sweep artifact 17705997230;
  - paired MaskablePPO sweep artifact 17705443921.
- Fresh-process audit обучил две полные strong no-BC PPO v2 реплики последовательно в двух отдельных свежих Python processes на одном runner: каждый process обучал seeds 101/202/303 по 131,072 steps, 8 envs. Все три policy tensor SHA-256 совпали между процессами побайтно:
  - seed 101: b5238046527df8ab485928f05f3e6f066ca0f32e8f321b57ed14daab6194602f;
  - seed 202: 5293091ac722df2bf7f2a06117918f371411b5e6d8069bae0dfe214a67c2053b;
  - seed 303: e90b970158482737851bdf1141f94092940d42e122e51f89f85921e9044a442f.
  Оба процесса завершились с code 0; все checkpoint reload checks passed. Runner fingerprint: AMD EPYC 7763, 4 logical CPUs, Python 3.11.18, NumPy 2.4.6, Gymnasium 1.4.0, SB3 2.9.2, Torch 2.16.0+cpu, torch intra/inter-op threads 1, deterministic algorithms enabled, BLAS/OpenMP thread variables=1. CPU-model extraction через /proc/cpuinfo остался пустым, но lscpu JSON содержит модель CPU.
- Это подтверждает точную воспроизводимость данного no-BC training path на одном и том же runner между отдельными Python processes. Это НЕ доказывает межrunner воспроизводимость и не объясняет полностью различия старых Run #261/#262: у старых artifacts нет lscpu fingerprint, поэтому приписывать расхождения конкретно CPU пока нельзя.
- Paired no-BC PPO inference (одинаковый held-out seed block, 240 episodes/temperature) показал выраженную разницу между двумя прежними checkpoint families:
  - artifact 17699469104: T 0.5 = 1,481.84; T 0.75 = 1,613.47; T 1.0 = 1,154.78 mean survival;
  - artifact 17701831353: T 0.5 = 2,356.03; T 0.75 = 2,115.25; T 1.0 = 1,425.40.
  У обеих реплик остаются failed drinks/eats и blocked moves; у первой наилучший из проверенных режимов T 0.75, у второй T 0.5. Таким образом, разные checkpoints, полученные в прошлых независимых runs, действительно имеют разную inference-кривую; результат нельзя сводить к выбору единой температуры.
- Paired MaskablePPO inference на одинаковом held-out seed block:
  - artifact 17698298933: T 0.5 = 1,679.78; T 0.75 = 2,113.03; T 1.0 = 1,982.09;
  - artifact 17698738853: T 0.5 = 2,371.93; T 0.75 = 2,416.17; T 1.0 = 1,911.92.
  Обе модели сохранили строго нулевые failed drinks, failed eats и blocked moves на всех температурах. T 0.75 — лучший режим для обеих; второй checkpoint выше первого, но это всё ещё заметная cross-run вариативность. Sweep read-only, checkpoints не менялись.
- Run #275 (51432262818) завершился SUCCESS; MaskablePPO + teacher warm-start artifact 17704559208 получен. Для каждого seed BC собрал 96,000 teacher samples, 8 epochs, batch 512; teacher action legality проверялась action masks. BC accuracy по seeds: 94.94%, 93.69%, 95.45%; cross-entropy снизился примерно с 2.30 до 0.17–0.20. Dataset SHA и actor SHA сохранены для каждого seed; actor изменился после BC.
- Однако held-out результат новой MaskablePPO+BC модели при стандартной stochastic inference T=1 оказался слабым: среднее survival 858.56/3000 на 240 эпизодах, 32 max_steps, 208 thirst terminations. При этом invalid interactions и blocked moves равны нулю. Для сравнения, тот же evaluation block: исходный strong MaskablePPO T=1 давал около 1,935 survival; teacher baseline — 3,000 во всех 240 эпизодах. Высокая teacher-action accuracy сама по себе не дала хорошего переносимого поведения после PPO fine-tuning. Не объявлять BC warm-start улучшением; нужно проверить температурную кривую и причины водного starvation.
- Runs #277 (51433288892) и #278 (51433298202) завершили environment/unit/compile CI успешно после RNG/hardware metadata changes.

### Следующий evaluation job
- Добавлен отдельный read-only job ppo-v2-maskable-bc-temperature-sweep в .github/workflows/embodied-agent.yml; commit 614394f135568fed48d10fb02517eeb859189785f7fd0bf7079201cf31b68557.
- Job запускается только по commit marker [ppo-v2-maskable-bc-sweep], скачивает неизменяемый BC artifact 17704559208, использует action masks и тот же held-out seed block / offset 980000, температуры 0.5/0.75/1.0. Он не выполняет обучение и не изменяет checkpoints.
- Triggered workflow run 51487724868 queued на момент записи. Результат и артефакт пока pending; после завершения сравнить BC-модель с двумя исходными MaskablePPO replicas на одинаковых seeds и температурах.
- Все изменения остаются в feature/core-evolution; Main, Production, Run65 и reference checkpoints не изменялись. Никакой checkpoint не promoted.

## Section 196 — 2026-12-24: BC-MaskablePPO regression локализована по training seeds

- Дополнительная разбивка artifact17704559208 по training seed и held-out task показала, что среднее858.56 не отражает равномерно слабую модель: seed101 даёт1,830.85 mean survival, тогда как seed202 —322.74, seed303 —422.09.
- Seed202: все80/80 held-out episodes завершились от thirst; mean water_drunk всего15.1 на эпизод. Это проявилось на всех четырёх held-out tasks (mean survival/task:329.1,345.9,410.4,205.6).
- Seed303: 79/80 thirst terminations, 1 max_steps; mean water_drunk16.6. Три task дают mean survival271.9,297.9,194.7; только task0 частично лучше (924.0).
- Seed101: 31/80 max_steps и49 thirst; mean water_drunk398.7. Следовательно, проблема — не общий провал action masking (недопустимые действия отсутствуют), а резкая seed-sensitive потеря водного поведения после BC+PPO fine-tuning.
- Action-frequency totals при T1 согласуются с collapse: доля DRINK action (index9) составляет21.8% у seed101, но4.7% у seed202 и3.9% у seed303. У strong no-BC MaskablePPO обе предыдущие реплики сохраняют более высокую долю питья на всех трёх seeds и значительно более высокое survival; на общем T1 sweep seed-level mean survival для двух no-BC replicas составлял примерно [2294,2179,1473] и [1415,1853,2467] соответственно.
- Рабочая гипотеза для последующих контролируемых экспериментов: 8-epoch BC warm-start чрезмерно смещает actor на некоторых seeds, а последующий PPO с target_kl0.03 не всегда возвращает water-seeking competence. Это пока гипотеза, не доказанная причина. Сначала дождаться read-only temperature sweep; затем сравнить BC epochs1/2/4 против no-BC control с теми же seeds и hardware protocol, сохраняя masks и все исходные checkpoints.
- Никаких изменений training code/checkpoints не внесено на основании этой гипотезы; активный BC temperature sweep остаётся единственной новой работой после Section195.

## Section 197 — 2026-12-24: запущена проверка силы BC warm-start

- Добавлен workflow job ppo-v2-maskable-bc-epochs-ablation, commit 90f126035cfc4c6e8f012f45a4e3249d4780a296023636d9d5f57a1c3d1a279b, trigger marker [ppo-v2-maskable-bc-epochs-ablation].
- Job обучает три отдельные MaskablePPO BC warm-start варианта с одинаковыми training seeds 101/202/303, 131,072 PPO steps/seed, тем же strong survival/KL config и тем же teacher dataset protocol; отличаются только BC epochs: 1, 2 и 4 (предыдущий эксперимент использовал 8).
- Все варианты сохраняются в отдельных artifact subdirectories; Run65 и strong standard PPO v2 reference checkpoints только скачиваются для сравнения и не изменяются. Ветвь feature/core-evolution; promotion/deployment не предусмотрены.
- Это контролируемая проверка гипотезы о чрезмерно сильном BC warm-start, а не утверждение, что меньшее число epochs улучшит результат. Дождаться температурного sweep 8-epoch модели и всех трёх новых training reports, затем оценить seed-level survival, water actions, termination reasons, action-mask validity и checkpoint tensor hashes.
- На момент записи temperature sweep run51487724868: environment-tests SUCCESS, evaluation job159116197924 выполняется. Новому epoch-ablation run ID ещё не присвоен; результат pending.

## Section 198 — 2026-12-24: BC inference проверяется и за пределами стандартной температуры

- Epoch-ablation workflow run51488047778: environment-tests SUCCESS; job159117187379 (1/2/4 BC epochs) queued. Training result pending.
- Добавлен отдельный read-only high-temperature sweep для неизменяемого BC artifact17704559208: температуры1.25/1.5/2.0, тот же seed block/offset980000 и action masks. Workflow commit50645e5609a1fb4070f32c4cb3818e84bba41940f4b670e2ebc36ace16993cff; run51488224857 queued.
- Стандартный BC sweep (0.5/0.75/1.0) run51487724868: evaluation job159116197924 выполняется после успешных environment tests и скачивания артефакта. Все три evaluation диапазона являются read-only и не изменяют модель.
- Цель высоких температур — проверить, можно ли компенсировать малую вероятность DRINK у seeds202/303 повышением sampling temperature. Это диагностический тест; повышенная температура может также ухудшить action balance и survival.

## Section 199 — 2026-12-24: статус автономной сессии перед ожиданием

- Read-only BC temperature sweep run51487724868 / job159116197924: dependency installation and artifact download completed successfully; evaluation step still in progress. No artifact/result available yet.
- BC epoch ablation run51488047778 / job159117187379: setup and dependency installation completed; downloading immutable Run65 comparison artifact. Training variants1/2/4 epochs have not yet started.
- BC high-temperature sweep run51488224857 / environment-tests job159117235782: in progress; install dependencies is active. Evaluation job will run after tests pass.
- All three workflows are attached to feature/core-evolution and use immutable artifact IDs. No Main/Production/Run65/checkpoint changes; no model promotion.
- Results remain pending and must be polled in the next session. Continue from Sections193–199; do not restart already-running jobs or ask the user to repeat project context.

## Section 200 — 2026-12-24: BC epoch ablation завершена; обнаружено несоответствие BC loss и action masks

### Завершённые workflow runs и проверенные артефакты
- Run51487724868 SUCCESS, artifact17727613005: read-only BC temperature sweep для неизменяемой 8-epoch модели, temperatures0.5/0.75/1.0, 240 episodes/temperature, общий eval offset980000.
  - Mean survival по всем 12 seed-task группам: T0.5=1,000.64; T0.75=955.01; T1.0=809.26. На T0.5 было51/240 max_steps и189 thirst terminations.
  - Seed101 остаётся работоспособным (mean survival примерно2,288 по T0.5), но seed202 около298 и seed303 около416; повышение sampling temperature не восстанавливает устойчивое drinking behavior.
- Run51488224857 SUCCESS, artifact17729271134: high-temperature sweep для той же 8-epoch BC-модели.
  - Mean survival: T1.25=766.64; T1.5=603.07; T2.0=445.53; max_steps episodes19/11/3 из240. Повышение температуры систематически ухудшает среднее survival и water drinking. Это отвергает гипотезу, что проблема seed202/303 решается более высокой sampling temperature.
- Run51488047778 SUCCESS, artifact17730857030: три MaskablePPO BC ablation variants (1/2/4 epochs), каждый 3 training seeds ×131,072 PPO steps, одинаковая reward/config, action masks и 4 held-out tasks ×20 episodes.
  - 1 epoch: mean survival329.00; max_steps3/240; thirst237/240; seed-level means [146.1,382.7,458.2].
  - 2 epochs: mean survival867.68; max_steps20/240; thirst220/240; seed-level means [657.6,773.7,1,171.7].
  - 4 epochs: mean survival264.93; max_steps0/240; thirst240/240; seed-level means [195.7,420.6,178.5].
  - Invalid drink/eat actions и blocked moves оставались строго0 во всех вариантах. Teacher-action accuracy росла с ~71–75% (1 epoch) до ~89% (2 epochs) и ~91–94% (4 epochs), но это не переводилось в устойчивое выживание. 2 epochs лучше 1/4 в этом run, однако всё ещё существенно хуже no-BC MaskablePPO (~1,900–2,400 mean survival на сопоставимых sweeps). Не считать BC warm-start улучшением.
- Все три artifacts были скачаны и их JSON summaries / per-seed task metrics проверены. Все три workflows и environment-tests завершились SUCCESS.

### Новая техническая гипотеза и исправление
- Проверка исходного кода выявила objective mismatch: teacher demonstrations собирались с проверкой legal action masks, но общая BC функция обучала MaskablePPO через `policy.get_distribution(obs)` без `action_masks`. При runtime и PPO updates использовалась action-masked distribution. Таким образом, BC loss оптимизировал другое распределение, чем то, которое реально исполняется.
- Исправлено на feature/core-evolution:
  - `collect_maskable_teacher_dataset` теперь сохраняет mask для каждого observation/action и валидирует label against that exact mask;
  - dataset SHA-256 включает observations, labels и masks;
  - `behavior_clone_policy` получил optional `action_masks`; при их передаче BC loss, accuracy и confusion matrix вычисляются по masked distribution. Обычный PPO BC path без масок не изменён;
  - MaskablePPO trainer теперь передаёт сохранённые masks и записывает `action_mask_aware=true` в metadata.
  - Unit test расширен: проверяет alignment masks/labels и нулевую вероятность masked actions в distribution.
- Изменения в commits: 0ce8835721154dde1c0dd6e31fb60c6606c43e3756df535123800c00c2cf9b01, 7c51da0cdb7a22a4e83f6c8e5499ff634f042da8efb96dc16142165dc4a25675, 1faf2d5c3c2b5d36c1c29a2eb855cc832cfda6d74b8238670b5b5adbb02b5d79, 12914f6168b50e2d10ad5e13cc1d1fbe4ac694f8bcd4477e026120ba837dbc06.
- Новый controlled training workflow добавлен commit0dd153b04a1b9d1b5dec41cc3dafd1b302f457b02b83be533e4e449d1e2fb1b3, run51500267278 queued: mask-aware BC warm-start 2 epochs, same 3 seeds / 131,072 PPO steps / strong MaskablePPO config; immediately followed by matched read-only temperature sweep T0.5/0.75/1.0 on eval offset980000. Run pending; не считать обучение или тест завершённым.
- Дополнительно добавлен matched temperature sweep для старых 1/2/4 epoch variants (commit ac6f103a0981cb72c46c7969d6d23fd9997b2fa06c144d273ef89347db68d250, run51500051293). Environment tests SUCCESS; evaluation job159156747351 выполняется. Это позволит отделить training epoch effect от inference-temperature effect.
- Main, Production, Run65 и все reference checkpoints не изменялись; ни один BC checkpoint не promoted.

## Section 201 — 2026-12-24: аудит фактической готовности NEURO CORE и защитный барьер self-repair

### Проверенные компоненты текущего веб-runtime
- index.html содержит единый видимый запуск CORE (до 3 циклов), паузу, краткую/полную выгрузку диагностики, локальную память браузера, панель самооценки, мастерскую и защищённую сессию владельца.
- Локальный текстовый runtime использует готовую модель Qwen2.5-0.5B-Instruct: WebLLM q4f16/WebGPU и CPU/WASM fallback через Transformers.js/ONNX и OPFS. Это локальный inference готовой внешней модели, а не собственная обученная языковая модель NEURO CORE.
- Самооценка сравнивает прогноз и результат; при ошибке CORE генерирует ограниченный patch-кандидат и отправляет его на серверную структурную/синтаксическую проверку. Текущий frontend self-repair вызывает POST только с action=validate; автоматическая публикация кандидата в main в обычном цикле не выполняется. Code Lab отдельно сохраняет ограниченный модуль в branch agent/self-improvement после тестов.
- В runtime остаются известные риски: WebLLM Object disposed / WebGPU recovery, зависимость первого запуска от скачивания модели, а память и результаты сохраняются локально в браузере, не в едином серверном хранилище.

### Проверенные архитектурные разрывы
- Браузерная экосистема в index.html и Python embodied-agent benchmark — две отдельные среды. PPO/MaskablePPO checkpoint-ы пока не управляют персонажем в браузере.
- Browser ecoTick() сначала исполняет scripted survival priority (жажда/голод), а только затем вызывает ecoCorePolicy(); следовательно, CORE не контролирует весь поток действий персонажа.
- Browser ecoRespawnCore() при смерти немедленно создаёт нового core-персонажа, используя ДНК текущих живых существ или мутацию умершего. Родители/происхождение рождения не записываются как полноценное lineage graph, нет ожидания пост-смертного рождения потомка и выбора только среди новых потомков. Это противоречит утверждённому lineage design из Section 92.
- Эти gaps зафиксированы, но не изменены: Section 92 и текущая дорожная карта требуют сначала пройти learning-to-learn acceptance gate, и только потом разрабатывать прототип одной жизни и многопоколенную симуляцию.
- В Python benchmark есть PPO/MaskablePPO offline training и held-out evaluation, но нет online RL цикла в браузерном runtime. Reptile/transfer пока не подтвердили надёжное learning-to-learn. N1/SFT языковая модель сохранена в отдельном архиве и не является текущим активным планом.

### Дополнительная защита self-repair
- В api/agent/self-repair.js обнаружен неиспользуемый frontend-ом, но потенциально опасный default POST путь: любое action, кроме restore/validate, трактовалось как применение patch и могло записать main/index.html.
- Добавлен fail-closed allow-list: сервер принимает только validate или явно запрошенный restore; неявное/автоматическое применение patch к main отклоняется. Ручной restore остаётся доступен только отдельным подтверждаемым UI действием владельца.
- Commit 608a178ef290c16eccf6bff7842f0e4dbf0d8263d0775b27f6975af946629e0a. В environment-tests добавлена проверка Node syntax и наличия write-guard; commit be74fa2698e3f04c01d7e7080cf0c8aa8270e6781e8f16d372122e2d67b8b4fc, run51500719611 pending на момент записи.

### Грубая оценка зрелости (не release certification)
- Инструментальная/экспериментальная основа: хорошо проработана — среда, seed-based runs, контрольные задачи, action masks, диагностика, tensor hashes, артефакты и CI.
- Исследовательский survival-policy prototype: сильный прогресс; лучшие MaskablePPO реплики дают примерно 2.1–2.4k шагов из 3,000 на matched held-out sweep и ноль недопустимых действий, но результат seed-sensitive и не доказывает перенос навыков между жизнями.
- Полноценное самообучение/learning-to-learn: acceptance gate НЕ пройден.
- Lineage, выбор новорождённого потомка, родительское обучение и культурный архив: утверждены как архитектура, но не реализованы.
- Интеграция обученной политики с browser runtime: не выполнена.
- Поэтому ориентировочная готовность исследовательского прототипа оценивается около 60–65%, а готовность всей целевой автономной системы — около 30–35%. Это инженерная оценка по перечисленным слоям, не измеренная метрика и не утверждение о production-ready состоянии.

### Pending runs на момент записи
- Run 51500267278 / job 159157499956: environment-tests SUCCESS (49 tests passed, включая проверку mask-aware BC); обучение MaskablePPO с action-mask-aware BC (2 epochs) выполняется, после него в том же job запланирован matched temperature sweep.
- Run 51500563332: повтор matched temperature sweep BC epochs 1/2/4 после исправления пути скачанного artifact; environment-tests ещё выполняются.
- Run 51500719611: CI для Node syntax и self-repair write-guard; environment-tests выполняются.
- Первый run 51500051293 завершился FAILURE только из-за неверного пути к вложенному скачанному artifact; сам artifact 17730857030 цел и проверен. Исправление merge-multiple: true внесено в commit 63042fe280db728961ac4ea2404a73738d9c235b784f36030daa1d87f3f575c3; повторный run 51500563332 создан.
- Main и Production не изменялись; новые модели не promoted.

## Section 202 — 2026-12-24: контрольные workflow после аудита readiness

- Run51500563332: Environment tests SUCCESS; исправленный matched BC epoch temperature sweep job159158493131 выполняется. Artifact download path now uses merge-multiple=true; the prior failure in run51500051293 was a path-layout error only.
- Run51500267278: Environment tests SUCCESS, 49 tests passed; all Run65 and strong PPO v2 reference artifacts downloaded successfully. MaskablePPO action-mask-aware BC training job159157499956 remains in the training step; temperature evaluation and artifact upload are pending.
- Run51500719611: environment-tests CI for api/agent/self-repair.js syntax and explicit main-write guard is still running through dependency installation; no conclusion yet.
- Current verified Main branch HEAD: b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6. All current changes and workflow jobs remain on feature/core-evolution; Main and Production have not been modified.
- Current continuity log SHA after Section201: 19edc337f8b3c1ee05bcb80fd547e62da100091598223f558ecc5796e8df5fb1. Continue polling the three runs; do not treat active training/evaluation as complete.

## Section 203 — 2026-12-24: защитный барьер main подтверждён CI; обучение mask-aware BC продолжается

- Run51500719611 завершился SUCCESS. Environment tests: 49 tests passed; py_compile и Gymnasium checks passed; Node `node --check api/agent/self-repair.js` прошёл; grep подтвердил наличие allow-list и вывел `SELF_REPAIR_MAIN_WRITE_GUARD_PASSED`.
- Следовательно, implicit/default patch POST больше не может записать main; допустимы только беззаписной validate и отдельный restore из выбранной резервной копии. Само изменение находится только на feature/core-evolution.
- Run51500563332: environment-tests SUCCESS; job159158493131 всё ещё устанавливает CPU dependencies перед скачиванием artifact и matched inference sweeps.
- Run51500267278: environment-tests SUCCESS, 49 tests passed; job159157499956 всё ещё выполняет обучение action-mask-aware BC + MaskablePPO для seeds101/202/303. Evaluation T0.5/0.75/1.0 ещё не началась.
- Эти два experiment runs остаются pending; не записывать результаты обучения/оценки до получения artifacts и полного workflow conclusion.
- Main HEAD остаётся b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6. Main/Production не изменялись.


## Section 204 — 2026-12-24: action-mask-aware BC завершён; warm-start не улучшает MaskablePPO

### Подтверждённый результат Run 51500267278
- Run51500267278 завершился SUCCESS; Environment tests и отдельный training/evaluation job159157499956 прошли успешно. Артефакт ID17734460181, ZIP SHA-256 `d85958214a026581c93e12875cfa4b2ef52bf28df3d2b1d3c32fb7a05694e968`.
- Обучены три независимые MaskablePPO реплики с action-mask-aware BC warm-start: seeds101/202/303; 2 BC epochs, batch512, 96,000 teacher samples на seed; затем 131,072 PPO timesteps на seed. Во всех трёх случаях checkpoint reload verification=true; исходные Run65 и standard PPO v2 checkpoint hashes сверены, не изменялись.
- BC loss снизился примерно с2.00 до0.40, teacher-action accuracy составила около90–91%. Однако высокая accuracy не обеспечила устойчивого survival поведения.
- На первичной held-out оценке (4 задачи ×20 эпизодов на seed) средняя deterministic survival по seeds составила: seed101=220.7, seed202=517.9, seed303=414.3; stochastic survival соответственно177.4,205.6,287.1. Основные завершения — thirst. Даже лучшая seed202 имеет существенный разрыв с no-BC MaskablePPO.
- Matched inference sweep на отдельном held-out seed block (offset980000; 240 эпизодов на temperature):
  - T0.5: mean survival274.4, water drunk41.6;
  - T0.75: mean survival220.5, water drunk12.6;
  - T1.0: mean survival203.7, water drunk8.4.
  - Failed drink/eat actions и blocked moves равны0 при всех температурах: action masks сохраняют legality, но не гарантируют эффективный выбор действий.
- Сопоставимые no-BC MaskablePPO replicas ранее показывали примерно1.9–2.4k mean survival на held-out sweep. Следовательно, action-mask-aware BC warm-start остаётся значительно хуже no-BC baseline. Не продвигать эти BC checkpoints и не интегрировать их в browser/production.
- Важное уточнение гипотезы: исправление несоответствия BC distribution/action masks было корректным и подтверждено тестами, но не устранило BC regression. Следовательно, прежний objective mismatch не является достаточным объяснением провала. Teacher baseline на held-out задачах достигает 3000 шагов, тогда как BC+PPO student после обучения резко теряет water-seeking competence. Возможное разрушение полезного imitation поведения последующими PPO updates пока не локализовано, поскольку pre-PPO BC checkpoint отдельно не сохранялся и не оценивался.
- Следующий рациональный диагностический шаг после завершения matched epochs sweep: отделить качество BC до PPO fine-tuning от поведения после PPO (сохранить/evaluate pre-PPO actor отдельно), и анализировать action/trajectory drift. Не запускать ещё один большой BC/PPO training sweep без этой локализации.

### Оставшаяся активная проверка
- Run51500563332 / job159158493131: matched read-only temperature sweep для BC epochs1/2/4 на одинаковом held-out seed block и T0.5/0.75/1.0. Environment tests SUCCESS; evaluation step выполняется; artifact ещё не опубликован. Результат pending и не включён в выводы выше.

### Сохранность
- Все эксперименты и результаты остаются на feature/core-evolution. Main, Production, browser simulation, Run65 и reference checkpoints не изменялись; ни один checkpoint не promoted.


## Section 205 — 2026-12-24: подготовлен изолированный BC-only probe до PPO fine-tuning

- По результатам Run51500267278 выявлено, что финальная BC+PPO оценка не позволяет определить, возникает ли water-seeking collapse непосредственно после imitation learning или только в последующих PPO updates: исходный workflow не оценивал и не сохранял policy между этими стадиями.
- В `experiments/embodied-agent/train_maskable_ppo_v2.py` добавлен флаг `--bc-only`: он выполняет тот же seeded model initialization и action-mask-aware teacher BC, сохраняет/перезагружает полученный checkpoint и запускает прежнюю held-out evaluation, но пропускает PPO fine-tuning. При этом summary отдельно отражает `ppo_training_performed=false`, `behavior_cloning_performed=true`; исходный обычный training path сохраняется.
- Добавлен отдельный workflow job `ppo-v2-maskable-bc-pre-ppo-probe`, запускаемый только commit marker `[ppo-v2-maskable-bc-pre-ppo-probe]`. Он использует те же seeds101/202/303, 2 BC epochs, teacher dataset, reward/config, Run65 и standard PPO v2 reference artifacts; PPO timesteps=0. Цель — получить BC-only baseline, который можно напрямую сопоставить с уже завершённым BC+PPO Run51500267278 и no-BC baseline.
- Code commit: `770e628384ba62306030b61ca5a328e4cc1600d1984d21db138bba509d7694e2`. Workflow commit/trigger: `1c5eadd7c8a87c3d486732bbc4a6bf7f3088afd2eedc728dbcb95e6e88daa321`. Новый workflow Run51502393120; environment-tests job159163917739 ещё выполняется на момент записи. BC-only job должен запускаться только после успешных tests; его результат pending.
- Матched read-only BC epoch sweep Run51500563332 / job159158493131 всё ещё выполняет evaluation для epochs1/2/4 и температур0.5/0.75/1.0; artifact отсутствует, результат pending.
- Эти изменения диагностические; никаких checkpoints не promoted. Все изменения только на feature/core-evolution; Main и Production не изменялись.


## Section 206 — 2026-12-24: точное paired сравнение BC и no-BC MaskablePPO

- Повторно агрегирован неизменённый paired no-BC temperature artifact17705443921 (две независимые MaskablePPO replicas) и новый BC+PPO artifact17734460181. Сравнение использует одинаковые held-out task configurations, evaluation seed block offset980000, 20 episodes/task, температуры0.5/0.75/1.0.
- Mean survival (шагов) по всем seed-task группам:
  - T0.5: no-BC replica1=1,679.8; replica2=2,371.9; action-mask-aware BC+PPO=274.4.
  - T0.75: no-BC replica1=2,113.0; replica2=2,416.2; BC+PPO=220.5.
  - T1.0: no-BC replica1=1,982.1; replica2=1,911.9; BC+PPO=203.7.
- Mean water drunk:
  - T0.5: no-BC replicas=932.2 / 1,314.5; BC+PPO=41.6.
  - T0.75: no-BC=688.5 / 746.9; BC+PPO=12.6.
  - T1.0: no-BC=352.3 / 313.3; BC+PPO=8.4.
- BC+PPO уступает обеим независимым no-BC replicas на каждой температуре и демонстрирует резкое снижение drinking behavior. Это paired held-out evidence; action masks остаются корректными, но legality сама по себе не даёт эффективной стратегии. BC warm-start отклонён как текущая стратегия обучения, checkpoints остаются экспериментальными.
- Источники и протоколы read-only; ни один checkpoint не изменён и не promoted. Матched epochs1/2/4 sweep и BC-only pre-PPO probe остаются отдельными pending проверками.


## Section 207 — 2026-12-24: завершён matched sweep BC epochs 1/2/4

- Run51500563332 завершился SUCCESS: environment-tests и read-only evaluation job159158493131 успешны. Артефакт ID17733996479, ZIP SHA-256 `7e2ac8af7c29e7c710c5b944f57f1b6503f0959f92f2695ff66a11ef06f9b0c1`. Проверены все три temperature summary и seed/task результаты; evaluation offset980000, 20 episodes/task, температуры0.5/0.75/1.0; обучение и изменение checkpoints не выполнялись.
- Средняя survival по всем 12 seed-task группам:
  - BC1 epoch: T0.5=508.6; T0.75=480.8; T1.0=418.5.
  - BC2 epochs: T0.5=986.3; T0.75=1,012.3; T1.0=921.1.
  - BC4 epochs: T0.5=480.4; T0.75=343.5; T1.0=315.2.
- BC2 epochs — лучший из трёх вариантов, но остаётся заметно ниже no-BC MaskablePPO replicas на тех же evaluation seeds/tasks/temperatures (примерно1.68–2.42k survival). BC1 и BC4 ещё слабее. Во всех трёх вариантах failed drink/eat actions и blocked moves=0; это не проблема legality, а качество survival/drinking strategy.
- Water drunk mean при BC2 epochs: T0.5=102.4, T0.75=90.1, T1.0=65.0; no-BC replicas в том же sweep показывали существенно больше воды (примерно313–1,315 в зависимости от replica/temperature). Значит, меньший BC epoch count не устраняет утрату water-seeking competence.
- Вывод: BC warm-start не принимается как основной training strategy; no-BC MaskablePPO остаётся сильнейшей подтверждённой baseline. Дальнейшие BC experiments должны сначала изолировать BC-only качество до PPO, а не просто перебирать epochs/temperature.
- Run51500563332 не изменял модели и не затрагивал Main/Production/Run65. BC-only pre-PPO probe Run51502393120 остаётся pending.


## Section 208 — 2026-12-24: fixed-state MaskablePPO audit and v2 transfer benchmark added

### Fixed-state action-preference diagnostic
- Added `diagnose_maskable_ppo_v2_action_preferences.py`: 192 geometry-validated fixed-state probes spanning thirst/hunger, water/plant distances; each probe carries its exact `EmbodiedSurvivalEnvV2.action_masks()` mask and teacher action. The audit measures teacher-action agreement/probability, drink/eat conditioning, entropy, and action distribution for MaskablePPO checkpoints. It asserts zero probability for every masked action and performs inference only.
- Added a unit test that checks all 192 teacher labels are legal and all illegal action probabilities are exactly zero. CI Run51503255411 passed; Run51503277515 also passed the workflow with the diagnostic included in Python compilation. Run51503233278 passed the initial diagnostic implementation CI.
- This diagnostic is intended to distinguish policy preference/teacher imitation failure from trajectory distribution shift once the BC-only checkpoint artifact becomes available.

### Action-masked v2 transfer/fast-adaptation benchmark
- Added `train_maskable_transfer.py` using the 25-feature relational/affordance `EmbodiedSurvivalEnvV2`, SB3-Contrib MaskablePPO, exact action masks during training and evaluation, the existing 32 meta-training task configurations and four held-out configurations, and the strong no-BC reward/KL settings (survival bonus0.01, sum-need, reward bounds[-10,10], entropy0.005, target-KL0.03).
- The benchmark compares frozen meta initialization, meta-initialized online adaptation, and scratch MaskablePPO adaptation at equal budgets0/1,024/5,120/10,240. It clears Adam optimizer state before adaptation, uses identical held-out evaluation seeds, resets global RNG to a paired seed before each matched meta/scratch update block, reports paired differences against both scratch and frozen policies, and verifies meta/adapted checkpoint reloads by timestep and policy tensor hash.
- Important scope: this is a stronger action-masked transfer benchmark, not a Reptile outer-loop experiment and not by itself proof of learning-to-learn. The acceptance gate remains closed until repeated held-out adaptation improvements are demonstrated across seeds/tasks and against the frozen baseline.
- Added tests for task-set disjointness, rollout-budget divisibility, live action-mask legality, optimizer-state reset without changing policy weights, and correct frozen-baseline aggregation. CI Run51503623348 completed SUCCESS with the test and compile steps. Later CI Run51503721532 (workflow job with the [maskable-transfer] trigger), Run51503760934 and Run51503779300 are still running/pending at the time of this log update; the benchmark run must be judged from its final artifact, not from workflow start.
- Workflow job `ppo-v2-maskable-transfer` is gated by commit marker `[maskable-transfer]`; Run51503721532 is the first execution. It runs 3 independent seeds, 131,072 meta-training steps/seed, 8 parallel environments, 4 held-out tasks, 20 evaluation episodes/task, and uploads full checkpoints/episode reports.

### Pending BC-only diagnosis
- Run51502393120 / job159164470732 remains in progress at evaluation step; environment tests succeeded. No artifact yet, so the BC-only survival and fixed-state preference conclusions remain pending.
- Main/Production, Run65 and all reference checkpoints remain untouched; all new code and experiments are isolated to `feature/core-evolution`.


## Section 209 — 2026-12-24: BC-only probe локализовал регрессию до PPO fine-tuning

- Run51502393120 завершился SUCCESS; environment-tests и job159164470732 успешны. BC-only artifact ID17734538423, размер457,882 bytes, SHA-256 `5f569a9cb1af0fa52032f911af70687e91938d287940a943924fdf94cb0a3ed6`. Архив скачан, локальный SHA совпал с GitHub digest; в архиве три MaskablePPO checkpoints, per-seed JSON и summary.
- На каждом seed обучен actor-only action-mask-aware BC: 96,000 teacher samples, 2 epochs, batch512. Cross-entropy снизился примерно2.00→0.40, teacher-action accuracy составила 0.8998–0.9102 (mean0.9048). BC optimizer updates выполнялись, но PPO training не выполнялся: `timesteps_per_seed=0`, `ppo_training_performed=false`, фактический `actual_timesteps=0` для всех checkpoint.
- Held-out evaluation на 4 задачах ×20 эпизодов ×3 seeds:
  - BC-only deterministic mean survival=266.88 steps; mean water drunk=6.49.
  - BC-only stochastic mean survival=148.15; mean water drunk=0.70.
  - 230/240 deterministic episodes завершились от thirst; 240/240 stochastic episodes завершились от thirst.
  - Observation-only teacher на тех же задачах и seed sets достиг 3,000/3,000 шагов во всех 240 эпизодах.
- Следовательно, деградация возникает уже на BC этапе, до любых PPO updates. PPO fine-tuning не является первичной причиной наблюдавшегося collapse. Высокая aggregate teacher accuracy на training dataset не отражает качество closed-loop survival на held-out задачах. Action masks обеспечивают legality, но не достаточное стратегическое качество.
- В teacher dataset заметен сильный дисбаланс классов направлений: наиболее частое движение action6 около39k примеров, тогда как некоторые направления имеют лишь десятки/сотни примеров. Это кандидат на причину directional/generalization failure, но не доказанный единственный механизм.
- BC warm-start окончательно отклонён как текущая стратегия; checkpoints остаются исследовательскими и не интегрируются. Следующий диагностический шаг — фиксированные geometry-valid state probes с exact action masks, затем рассмотреть DAgger/learner-state relabeling и/или сбалансированное обучение вместо простого повторения BC epochs.
- Fixed-state audit workflow Run с marker `[maskable-bc-policy-audit]` добавлен и ожидает выполнения; он скачивает неизменённый BC-only artifact и проверяет teacher-action agreement, drink/eat conditioning, entropy и action probabilities на 192 фиксированных состояниях.
- Отдельный action-masked v2 transfer benchmark добавлен, но первый запуск Run51503721532 использует раннюю версию с несовпадающим числом сред при transfer. Исправленная версия теперь фиксирует 4 envs и для meta-training, и для adaptation, что согласуется с rollout budgets 1,024/5,120/10,240. Исправленный повтор ожидает CI/запуска по marker `[maskable-transfer]`; старый run не использовать как acceptance evidence.
- Main/Production, Run65 и reference checkpoints не изменялись. Все изменения — только `feature/core-evolution`.


## Section 210 — 2026-12-24: fixed-state audit подтверждает directional/action-preference collapse BC

- BC-only fixed-state audit Run51504105327 завершился SUCCESS; artifact ID17735450518, size66,653 bytes, SHA-256 `a8a7162be40e1e16a3c66ab75d6688bb8d06819aecc5225d83c7da3d1d43d4ce`. Использовано192 геометрически валидных состояния с точными action masks; аудит inference-only.
- Argmax agreement BC actor с teacher на этих фиксированных состояниях составил лишь7.3% (seed101),6.8% (seed202),7.8% (seed303). Средняя вероятность teacher action — около9–10%; policy entropy0.84–0.89.
- На состояниях с thirst>=70 teacher-action argmax agreement всего3.1%,1.0%,1.0%; на far-water подмножестве (distance>=5) agreement2.1%,0%,0%. На high-hunger/can-eat подмножестве agreement31–37%. В высоком thirst состоянии actor преимущественно выбирает movement actions0/1, а не teacher-directed action; при возможности пить argmax action9 почти не выбирается.
- Все invalid/masked action probabilities проверяются как строго0; значит, наблюдаемая проблема — не нарушение legality, а неверное распределение вероятностей среди разрешённых действий. Это согласуется с trajectory результатами BC-only (thirst termination) и показывает, что aggregate training-set accuracy около90% маскирует серьёзную ошибку на фиксированных геометрических состояниях.
- Текущая гипотеза: сильный class imbalance в teacher action labels + недостаточная coverage состояний/направлений приводит к схлопыванию actor policy. Это ещё не доказанная причинность. Следующая paired проверка сравнит те же fixed-state probes на BC-only и двух независимых no-BC MaskablePPO replicas; затем можно выбрать между DAgger learner-state relabeling, class-balanced BC и отказом от imitation.


## Section 211 — 2026-12-24: paired fixed-state comparison shows BC actor collapse versus no-BC MaskablePPO

- Run51504491722 completed SUCCESS; job159171426155 downloaded BC-only artifact17734538423 and both independent strong no-BC artifacts17698298933 /17698738853, then audited all nine seed-checkpoints on the same192 fixed-state probes with exact action masks. Output artifact17733583983, size198,624 bytes, SHA-256 `c8fdc251ebea7fc6560ed1a3d1ce622202523a87fb2cc944883aba2d14678bc6`; archive downloaded and hash verified.
- BC-only teacher argmax agreement: 6.8–7.8%; mean teacher-action probability9.0–9.9%; high-thirst mean P(DRINK)=0.022–0.037; P(DRINK) when drinking is currently legal=0.079–0.098; policy entropy0.844–0.893.
- Strong no-BC replica1 teacher argmax agreement=22.9–50.0%; mean teacher-action probability20.7–32.9%; high-thirst P(DRINK)=0.125–0.184; P(DRINK) when legal=0.343–0.613; entropy1.231–1.435.
- Strong no-BC replica2 teacher argmax agreement=26.0–37.0%; mean teacher-action probability25.0–28.2%; high-thirst P(DRINK)=0.150–0.205; P(DRINK) when legal=0.478–0.687; entropy1.228–1.589.
- On the fixed probe bank, BC-only policy is much lower entropy and strongly biased toward a narrow set of movement actions (mainly0/1/6), while the two no-BC replicas preserve broader action distributions and substantially higher drink preference under thirst. Both no-BC replicas had previously shown roughly1.9k–2.4k held-out survival; BC-only showed mean266.9 deterministic and148.2 stochastic. The paired fixed-state evidence aligns with the trajectory failure.
- Interpretation: the 90% training-set BC accuracy is misleading; actor-only imitation is severely overfitting the teacher dataset and suppressing useful action preferences. This is stronger evidence against BC warm-start than the earlier aggregate survival comparison. Do not spend further cycles on simple BC epoch/temperature sweeps. DAgger learner-state relabeling is a targeted next experiment; retain no-BC MaskablePPO as current baseline.


## Section 212 — 2026-12-24: подготовлен и запущен DAgger learner-state relabeling

- Добавлен `train_maskable_dagger_v2.py`: сначала actor-only action-mask-aware BC на teacher demonstrations из 32 meta-training tasks, затем три DAgger rounds. В каждом round MaskablePPO student сам проходит episodes на meta-training tasks; на каждом реально посещённом состоянии baseline teacher присваивает legal action label, но transition выполняет именно student action. Накопленные learner-state labels объединяются с исходным teacher dataset, после чего actor переобучается. PPO fine-tuning отключён, поэтому held-out survival напрямую проверяет улучшение imitation/coverage, а не PPO updates.
- Каждый round сохраняет student-visited episode telemetry, teacher/student action counts, SHA-256 нового и накопленного datasets, BC loss/accuracy, policy tensor hash и checkpoint reload verification. Initial BC checkpoint также сохраняется и проверяется. Held-out task evaluation использует одинаковые episode seeds для всех DAgger stages; teacher baseline вычисляется один раз и переиспользуется.
- Добавлен `test_maskable_dagger.py`, проверяющий aligned observation/action/mask arrays, legality teacher labels, legality student actions и корректный подсчёт собранных learner states. CI Run51504918373 Environment tests SUCCESS; unit tests и py_compile DAgger script прошли. DAgger job159172771229 уже выполняет setup; training/evaluation result pending.
- Workflow job `ppo-v2-maskable-dagger` запускается по marker `[maskable-dagger]`: seeds101/202/303, 1 initial teacher episode/task, 3 DAgger rounds, 4 student episodes/task/round, 2 BC epochs/stage, batch512, 20 held-out evaluation episodes/task. PPO optimizer/rollout training не используется.
- Paired fixed-state audit Run51504491722 уже показал, что две no-BC MaskablePPO replicas имеют значительно выше teacher-action agreement, drink preference under thirst и entropy, чем BC-only actor. Это подтверждает, что DAgger следует оценивать как отдельный imitation repair, не заменяя текущую no-BC baseline.
- Исправленный MaskablePPO transfer benchmark Run51504145135 (4 envs meta+adaptation) и старый ошибочный run51503721532 остаются в работе; старый run не использовать как acceptance evidence. Ни одна модель не promoted.


## Section 213 — 2026-12-24: первый v2 transfer benchmark завершён; запущена настоящая Reptile+MaskablePPO ветка

### Первый MaskablePPO v2 multi-task transfer результат
- Run51503721532 завершился SUCCESS; artifact17734529292, size4,458,892 bytes, SHA-256 `9ace9ae92cfcac964124ea59c0e60474030d720429276798aa67b19c970cd045`; архив скачан, локальный SHA совпал.
- Это exploratory run с8 meta-training envs и1 adaptation env. Он успешно выполнился, но summary не сохраняет явные actual timesteps каждого adapted checkpoint и reload verification, поэтому это не окончательный acceptance run.
- По 12 seed-task groups, mean survival:
  - frozen multi-task initialization, budget0:347.8;
  - meta-initialization after adaptation:296.5 @1,024;268.6 @5,120;272.5 @10,240;
  - scratch:140.9 @0;139.9 @1,024;143.6 @5,120;142.3 @10,240.
- Meta-initialization превосходит scratch на всех12 seed-task groups, но адаптация ухудшает его относительно frozen initialization: mean paired deltas−51.2/−79.2/−75.3 steps; положительных groups5/12,4/12,3/12. Water drunk также снижается с198.2 frozen до170.7/149.2/127.8 после адаптации. Это zero-shot transfer evidence, не learning-to-learn: текущий PPO adaptation разрушает часть полезного transfer prior.
- Исправленный paired run51504145135 использует4 envs и в meta-training, и adaptation; он отдельно проверяет exact interaction counts и reload hashes. Результат pending.

### Reptile v2
- Добавлен `train_maskable_reptile_v2.py`: настоящий first-order Reptile outer loop с MaskablePPO inner learners в `EmbodiedSurvivalEnvV2`, live action masks, 32 meta tasks и4 held-out tasks. Reptile и multi-task PPO baseline получают одинаковый общий pretraining budget131,072 interactions/seed; inner updates2048 steps/task,4 tasks/outer iteration,16 iterations, meta step0.1. Adaptation compares Reptile, multi-task, frozen and scratch policies on identical seeds/budgets0/1,024/5,120/10,240.
- Reptile inner task policies all start from the same meta parameter initialization; outer update applies `theta += epsilon * mean(phi_task - theta)`. Adam state is not carried across task learners; before held-out adaptation optimizer state is explicitly cleared. Meta, multi-task and adapted checkpoints verify timestep counts and policy hashes on reload.
- Added `test_maskable_reptile.py` for Reptile parameter arithmetic, compatibility with MaskablePPO policy parameters, action-mask legality and rollout-budget alignment. Workflow job `ppo-v2-maskable-reptile` is gated by `[maskable-reptile]`; CI/training runs51505873028 and51505919013 are pending. No model is promoted.
- DAgger run51504918373 remains in training; its original execution evaluates deterministic policy only. The current branch's DAgger script additionally includes stochastic held-out evaluation and a regression test for aggregation; CI runs51505499960/51505506163 passed.
- All work remains on `feature/core-evolution`; Main/Production and Run65 are untouched.


## Section 214 — 2026-12-24: Reptile v2 protocol finalized; current CI confirms implementation

- Added Protocol v4 to `TRANSFER_ADAPTATION_PROTOCOL.md`: true Reptile outer loop, action-masked MaskablePPO inner learners, matched multi-task PPO baseline, scratch adaptation, fixed four-env rollouts, 131,072 equal pretraining interactions/seed and explicit acceptance gate requiring improvement over frozen Reptile, multi-task frozen/adapted and scratch.
- Latest Reptile implementation includes exact interaction-budget assertions for each inner learner and the matched multi-task baseline. CI Run51505919013 completed SUCCESS after compiling `train_maskable_reptile_v2.py` and running `test_maskable_reptile.py`; test verifies Reptile parameter arithmetic, MaskablePPO compatibility and legal masked action prediction.
- Reptile workflow Run51505873028 passed into the dedicated training job159176167694; training result/artifact pending. It uses commit3fa56a8, which contains the same experiment logic but predates the later additional exact-budget assertions; the separate latest CI confirms those assertions compile and pass. No checkpoint is promoted.
- DAgger script's deterministic+stochastic stage summary regression test passed in Run51505506163. The already-running DAgger job Run51504918373 uses the earlier deterministic-only version; its outcome remains pending.
- Corrected v2 transfer Run51504145135 remains active. Exploratory first run51503721532 completed and was analyzed in Section213; it showed useful zero-shot transfer but no adaptation improvement over frozen initialization.


## Section 215 — 2026-12-24: acceptance gate pre-registered and parallel experiments remain active

- Reptile v2 acceptance gate now has explicit quantitative thresholds in `TRANSFER_ADAPTATION_PROTOCOL.md`: at budget5,120 or10,240, Reptile-adapted survival must exceed frozen Reptile, frozen/adapted multi-task MaskablePPO and scratch by at least5%; paired deltas positive in at least9/12 seed-task groups and positive for each seed; 95% bootstrap CI over the12 paired group means excludes0; no held-out task has negative mean delta across all seeds; episode return regression versus frozen Reptile no worse than5%; then a fresh independent seed replication is required. If any condition fails, gate stays closed.
- Current long-running experiments:
  - Run51504145135: corrected four-env MaskablePPO transfer/fast-adaptation benchmark.
  - Run51504918373: three-seed DAgger learner-state relabeling (deterministic held-out evaluation in this first run).
  - Run51505873028: true Reptile outer loop with MaskablePPO v2, matched multi-task and scratch comparisons.
- CI Run51505919013 SUCCESS for current Reptile implementation and tests. CI Run51505506163 SUCCESS for current DAgger deterministic+stochastic summary code. The running training jobs are pinned to their own earlier commits as recorded above; do not assume later code changes retroactively affect them.
- No training result is marked complete until the corresponding workflow finishes and its artifact is downloaded, hash-verified and analyzed. No experimental checkpoint is promoted.


## Section 216 — 2026-12-24: восстановление текущей исследовательской точки и запуск параллельной диагностики

- Продолжение выполнено строго в `feature/core-evolution`; актуальная ветка не переключалась на `main`. Последний проверенный commit после добавления независимых абляций: `1c4dc6d88668e577594739ffe58cb8b5ba2679a4fa92b58c9d41008a93f3ecf9`. Main/Production, Run 65 checkpoints и browser simulation не изменялись.
- Повторно скачан и локально распакован полный artifact Run 322 (`17737585082`, 17,588,651 bytes; SHA-256 артефакта ранее сверялся с GitHub). Анализ summary и 12 paired seed-task groups подтвердил, что настоящий MaskablePPO Reptile v2 gate не проходит:
  - frozen Reptile survival 141.60;
  - Reptile-adapted 146.48 при 5,120 шагах (+4.88; только 5/12 групп положительные) и 143.39 при 10,240 шагах (+1.79; 5/12 положительные);
  - frozen multi-task MaskablePPO 341.27; adapted multi-task 570.97 при 5,120 и 569.37 при 10,240;
  - Reptile не превосходит multi-task baseline и не выполняет pre-registered требования по 5% improvement, 9/12 paired groups и положительным результатам каждого seed. Checkpoint не продвигался.
- Полный artifact Run 313 (`17736098390`) подтверждает DAgger progression: initial BC 276.6, DAgger rounds 1/2/3: 371.8 / 2,423.7 / 2,920.3 mean survival; teacher-rule ceiling 3,000. Это imitation-learning result, не PPO и не самостоятельное доказательство learning-to-learn.
- Run 322 action-count telemetry показывает, что Reptile frozen/adapted policies почти не освоили питьё, тогда как multi-task baseline значительно чаще выполняет успешные питьевые действия. Это согласуется с отсутствием полезного поведения в Reptile initialization, но само по себе ещё не устанавливает причину.
- Commit `de0d0b6efb3d1dd409eccb27bd1ed098517eac29c3fbd7b8b206f0daae7f24f0` запустил Actions Run #327 (`51530058028`) с восемью read-only диагностическими jobs. Environment tests завершились SUCCESS. Подтверждённо завершены:
  - Run65 learning-rate schedule audit: corrected/legacy mean LR ratio 1.0; перенос num_timesteps не подавлял LR в исследованной конфигурации.
  - Run65 actor-layer audit: Reptile inner updates снижали drink probability на всех 12 seed-task groups; средний delta на near-water probes составил около -0.046 при thirst15, -0.044 при thirst70 и -0.042 при thirst95.
  - Run65 parameter-conditioning audit: Reptile total relative parameter delta около 0.104; actor около 0.140, critic около 0.042. Это подтверждает реальное движение параметров, но движение направлено не в сторону питьевого поведения.
  - Run65 advantage audit: у Reptile mean drink GAE был отрицательным; после adaptation 10,240 среднее число drink samples на replay-группу и успешных питьевых действий резко ниже исходного. Multi-task PPO adaptation показывал положительный mean drink advantage и существенно больше успешных питьевых действий.
  - Run65 PPO mechanics audit: успешные питьевые действия происходили в adjacent water states; в near/mid/far bins попытки питья были неуспешными и имели отрицательный reward/GAE. Это наблюдение относится к legacy unmasked PPO/Run65, а не автоматически к MaskablePPO v2.
- На момент записи в Run #327 ещё выполняются state-reward audit, Maskable Reptile state-conditioned inner audit и adaptation-dynamics trace. Их результаты не объявляются завершёнными.
- В workflow добавлены отдельные изолированные jobs для equal-budget Reptile inner-loop depth ablations (8×4096 и 4×8192), outer step size 0.3 и независимой DAgger replication на seeds 404/505/606. Они запущены отдельным commit `1c4dc6d...`; Actions Run #328 (`51531010057`) был проверен в статусе queued. Все эксперименты используют отдельные output paths и не меняют существующие checkpoints.
- Ни один экспериментальный checkpoint не promoted; ни один production/browser artifact не изменён. Pending результаты фиксировать только после завершения job, загрузки артефакта и проверки его содержимого.


## Section 217 — 2026-12-24: завершены actor/logit и state-conditioned аудиты; подтверждён следующий узкий экспериментальный шаг

- Actions Run #327 (`51530058028`, commit `de0d0b6efb3d1dd409eccb27bd1ed098517eac29c3fbd7b8b206f0daae7f24f0`) завершился SUCCESS. Все восемь read-only audit jobs и Environment tests завершились SUCCESS; артефакты скачаны, распакованы и проанализированы. Training jobs в этом run не запускались, за исключением диагностических replay jobs, явно помеченных в отчётах; контрольные checkpoints не сохранялись/не изменялись.
- Run65 actor-layer/logit audit artifact `17745406389` подтвердил, что PPO inner adaptation реально меняет actor layers и action head, но Reptile уменьшает P(DRINK) на каждом из 12 seed-task groups во всех фиксированных probe-категориях. Средний delta P(DRINK): -0.0462 near/thirst15, -0.0435 near/thirst70, -0.0416 near/thirst95. У Reptile нет ни одной группы с положительным delta в этих трёх near-water категориях. Multi-task PPO имеет существенно более сильную и state-conditioned drink preference.
- Parameter-conditioning artifact `17744193870`: Reptile total relative parameter delta L2 mean 0.1041 (actor 0.1404, critic 0.0416). Значит, проблема не в отсутствии обновления параметров; actor изменяется, но направление обновления не формирует полезную near-water drinking policy.
- PPO GAE/outer-update audit artifact `17745351139` и state-reward audit artifact `17745237329` подтверждают, что в legacy Run65 replay питьевые действия в adjacent-water состояниях имеют положительный reward/GAE, а неуспешные drink attempts на дистанциях 2+ имеют отрицательный сигнал. Float32 category-boundary ошибка Run112 уже исправлена в диагностике; успешные действия не происходили на расстоянии 2–4.
- Instrumented PPO mechanics artifact `17743929457`: в legacy unmasked PPO значительная доля drink attempts приходится на far/mid states, где нет успешного питья и средний drink GAE отрицательный; adjacent-water successful drinks имеют положительный GAE. Это правдоподобно объясняет глобальное снижение drink logit в legacy PPO, но не является достаточным объяснением провала MaskablePPO v2, где action masks уже включены.
- State-conditioned Reptile inner audit artifact `17744793414` охватил 192 task-specific inner updates (3 seeds ×16 outer iterations ×4 tasks). Weighted P(DRINK) на одинаковых состояниях после каждого legacy PPO inner update уменьшался примерно с 8.2–8.4% до 5.2–5.6% в high/mid/low thirst и near/mid/far bins; weighted log-odds delta около -0.47…-0.53. Reptile outer update добавлял ещё небольшое снижение (log-odds примерно -0.033…-0.036). Это показывает, что вредное направление формируется преимущественно во внутренних PPO updates, а не только на outer aggregation. Diagnostic replay не сохранял/не менял checkpoints.
- Adaptation-dynamics artifact `17745870752`: на Run65 held-out fixed evaluation Reptile сохранял среднее выживание около 163 steps, water_drunk=0 и ноль детерминированных drink actions до/после адаптации 10,240. PPO adaptation показывал более высокую, но всё ещё слабую среднюю water interaction (около 2.99 water drinks и 168 survival steps на 10,240). Это legacy Run65, не MaskablePPO v2.
- Повторно проверен Run #118 controlled potential-based water reward shaping artifact `17672100470`. На unshaped held-out evaluation coefficient0.20 уменьшил mean water distance с 27.61 до20.33, но water_drunk осталось0; coefficient0.40 дал mean distance21.30 и также water_drunk0. Baseline adaptation дал mean water_drunk0.358 и distance23.24. Следовательно, одно лишь potential-based приближение к воде не решило освоение drinking; следующий шаг должен измерять не только расстояние, но и action preference/успешные действия, а shaping должен быть согласован с action masking.
- Наиболее важное ограничение интерпретации: Run65 diagnostics используют legacy PPO и 17-feature environment. Они объясняют наблюдавшуюся механику старого Reptile, но не должны автоматически переноситься на новый 25-feature MaskablePPO v2. Run322 уже показал провал MaskablePPO Reptile acceptance gate; нужны v2-specific controlled ablations.
- Commit `1c4dc6d88668e577594739ffe58cb8b5ba2679a4fa92b58c9d41008a93f3ecf9` добавил четыре изолированных эксперимента. Actions Run #328 (`51531010057`) прошёл Environment tests SUCCESS; в работе находятся:
  - Reptile inner-loop 8×4096, total pretraining budget131,072/seed;
  - Reptile inner-loop 4×8192, тот же budget;
  - Reptile meta step size0.3 при исходной конфигурации16×4×2048;
  - независимая DAgger replication на seeds404/505/606.
  Все четыре jobs работают с отдельными artifact paths. Результаты пока pending.
- Текущий следующий шаг: дождаться и проанализировать все четыре Run328 artifacts, сопоставить качество Reptile с глубиной inner updates и epsilon, а DAgger replication использовать как контроль воспроизводимости. Не менять reward, architecture или production пока эти equal-budget comparisons не завершены. Ни один checkpoint не promoted; Main/Production/browser simulation не изменялись.


## Section 218 — 2026-12-24: Run322 MaskablePPO fixed-state audit завершён; выявлен дефицит state-conditioned urgency

- Run #332 (`51532001271`, commit `9844dec5066ec93abf23224da8c93ad3b83d0dcd7fe5f14f88a005e14febe148`) завершился SUCCESS. Environment tests и read-only fixed-state action audit прошли. Artifact `17745813572` (897,480 bytes) скачан, распакован и проанализирован.
- Audit загрузил все 42 immutable Run322 checkpoints: 3 frozen Reptile +3 frozen multi-task, 12 adapted Reptile +12 adapted multi-task +12 scratch-adapted. Для всех checkpoint groups сверены SHA-256 policy-state hashes; frozen checkpoint ZIP hashes также совпали с Run322 summary. Все модели оценены на одинаковых 192 geometry-valid fixed probes; точные v2 action masks применялись при каждом inference. Запрещённые действия всегда имели нулевую вероятность. Training/optimizer/environment steps не выполнялись; checkpoints не сохранялись/не менялись.
- Ключевой результат: Reptile v2 не научился связывать питьё с уровнем жажды:
  - Reptile frozen: mean P(DRINK | high thirst, can drink)=0.1676; low thirst=0.1676.
  - Reptile adapted: high thirst=0.2889; low thirst=0.2907; paired high-minus-low mean=-0.00179, 95% bootstrap CI [-0.00850, +0.00506] по 12 seed-task groups.
  - Scratch adapted: high thirst=0.2380; low thirst=0.2370; mean delta +0.00096, 95% CI [-0.00283, +0.00511].
  - Multi-task frozen: high thirst=0.8015; low thirst=0.4304.
  - Multi-task adapted: high thirst=0.8027; low thirst=0.4234; high-minus-low mean=+0.37929, 95% CI [+0.3310, +0.4225] по 12 groups.
- Это не просто отсутствие питьевого действия: Reptile adaptation повышает P(DRINK) почти одинаково при низкой и высокой жажде. Аналогичный результат для еды: Reptile adapted P(EAT | high hunger, can eat)=0.2906 против 0.2793 при low hunger (delta +0.0113); multi-task adapted 0.4959 против 0.3399 (delta +0.1560). Значит, Reptile policy остаётся слабо state-conditioned и не формирует urgency-sensitive resource prioritization.
- Mean teacher argmax agreement: Reptile frozen 20.31%, adapted 24.35%; scratch adapted 26.09%; multi-task frozen 36.81%, adapted 37.20%. Mean entropy Reptile adapted 1.920 nats против multi-task adapted 1.450. Reptile adaptation слегка улучшает teacher agreement относительно своего frozen baseline, но заметно уступает multi-task.
- Проверка action masks успешна: P(DRINK | cannot drink)=0 для всех методов. Поэтому в v2 результат нельзя объяснить теми же невалидными drink attempts из legacy unmasked Run65. Более точная гипотеза для дальнейшей проверки: Reptile initialization и короткие task-specific PPO inner updates не кодируют зависимость между urgency features и выбором resource action; inner-loop depth/outer epsilon ablations должны показать, можно ли исправить это при равном interaction budget.
- Run #330 завершился FAILURE только из-за того, что audit script ожидал summary в корне extraction path. Artifact download создал вложенную директорию; код исправлен на recursive exact-file lookup. Run #331 проверил исправленный script commit через Environment tests SUCCESS; Run #332 успешно выполнил сам audit. Ошибка не затронула checkpoints, workflow training или Production.
- Actions Run #328 (`51531010057`) всё ещё выполняет четыре заранее зарегистрированных equal-budget jobs: Reptile 8×4096, Reptile 4×8192, Reptile epsilon0.3 и независимый DAgger replication seeds404/505/606. Следующий шаг — дождаться их completion, проверить каждый artifact и сопоставить результаты с Run322 fixed-state baseline. Не менять reward/architecture до этого сравнения.
- Текущий branch HEAD на момент записи: `9844dec5066ec93abf23224da8c93ad3b83d0dcd7fe5f14f88a005e14febe148`. Main остаётся на `b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6`; Main/Production/browser simulation и контрольные checkpoints не изменялись.


## Section 219 — 2026-12-24: запущено сравнение fixed-state DAgger с Reptile и multi-task PPO

- Для проверки, связано ли преимущество DAgger с действительно выученной urgency-sensitive policy, добавлен inference-only audit `diagnose_maskable_dagger_fixed_state.py`. Он использует тот же 192-state probe bank и точные v2 action masks, что и Run332; проверяет SHA policy-state каждого финального DAgger checkpoint, не выполняет training/optimizer/environment steps и не меняет checkpoints.
- Источник — immutable Run313 artifact `17736098390` из workflow `51504918373`, финальные DAgger round-3 checkpoints для seeds101/202/303. Audit сравнит P(DRINK) при high/low thirst на drinkable states, P(EAT) при high/low hunger на edible states, teacher-action agreement и entropy.
- Workflow job добавлен в `.github/workflows/embodied-agent.yml` с trigger `[maskable-dagger-fixed-state-audit]`; workflow commit `b01d365140941fefa4520320f33c6586c0838f0dc1995b03c6e10a8615ec4e59`. Actions Run #334 (`51533140247`) проверен в статусе queued; Run #333 (`51533131641`) выполняет environment tests. Результат audit пока pending.
- Параллельные equal-budget Reptile/DAgger experiments Run #328 остаются в работе; никаких результатов до проверки artifacts не фиксировать. Никаких checkpoints не promoted, Main/Production/browser simulation не изменялись.


## Section 220 — 2026-12-24: первые два equal-budget Reptile ablations завершены; epsilon0.3 не исправляет провал

- В Actions Run #328 (`51531010057`, immutable training commit `1c4dc6d88668e577594739ffe58cb8b5ba2679a4fa92b58c9d41008a93f3ecf9`) завершились SUCCESS два training jobs; их artifacts скачаны, распакованы и проверены по GitHub SHA-256:
  - Reptile epsilon0.3: artifact `17746382991`, SHA-256 `cf15e6031c4338c4840302ceffbadc90577d9f5c8bfba135733419cf4425c09a`.
  - Reptile inner-loop 4×8192: artifact `17747170060`, SHA-256 `f68c84f5e05c656ccec5b9d5bcdd0511a7ced62ae0cd591425e17b472ab14a45`.
- Оба запуска выполнили 131,072 pretraining environment interactions на каждый seed101/202/303 и использовали 12 held-out seed-task groups, как и было запланировано. Ни один checkpoint не promoted; Run65 и Run322 checkpoints не изменялись.
- Reptile epsilon0.3 (16 outer ×4 tasks ×2048, epsilon0.3):
  - Frozen survival 143.29.
  - Adapted survival: 144.96 при1024 (+1.68; 3/12 positive), 144.54 при5120 (+1.25; 4/12), 144.34 при10240 (+1.05; 5/12).
  - Paired bootstrap 95% CI для survival delta при10240: [-3.25, +6.83]; seed means: -3.66 / -1.54 / +8.35. Gate (5% improvement, 9/12 positive, positive per seed) не пройден.
- Reptile 4×8192 (4 outer ×4 tasks ×8192, epsilon0.1):
  - Frozen survival 143.74.
  - Adapted survival: 144.03 при1024 (+0.29; 5/12 positive), 145.40 при5120 (+1.66; 4/12), 145.03 при10240 (+1.29; 5/12).
  - Paired bootstrap 95% CI для survival delta при10240: [-2.74, +5.83]; seed means: +2.20 / +0.95 / +0.71. Gate не пройден.
- В обоих ablations multi-task MaskablePPO остаётся значительно сильнее: frozen survival341.27, adapted570.97 при5120 и569.37 при10240. Reptile при10240 практически не превосходит scratch (epsilon0.3: 144.34 против145.63; 4×8192:145.03 против145.63).
- Более длинный inner loop 4×8192 временно снижает final water distance до17.72 при5120, но при10240 distance возвращается к26.52; среднее water_drunk падает с15.36 при5120 до13.27 при10240. Epsilon0.3 также не даёт устойчивого улучшения питьевого поведения. Это не свидетельствует о сформированной стабильной urgency-sensitive policy.
- Методологическое ограничение equal-budget depth ablation: при неизменном total interaction budget более длинный inner loop неизбежно уменьшает число task visits/outer updates (4×8192 =16 task visits; 8×4096 =32; базовый16×4×2048 =64). Поэтому это сравнение распределения бюджета между глубиной и шириной meta-training, а не чистый однопараметрический тест inner_steps. Epsilon0.3 — более чистая однофакторная абляция относительно базового schedule; она также не прошла gate.
- На момент записи в Run #328 остаются в работе: Reptile 8×4096 и независимая DAgger replication seeds404/505/606. Их результаты не предполагать и не фиксировать до загрузки/проверки artifacts.
- Следующий шаг: дождаться двух оставшихся jobs; затем сравнить все четыре абляции, при необходимости выполнить фиксированный state-preference audit для лучших кандидатов и не менять reward/architecture до этого анализа. Main/Production/browser simulation не изменялись.


## Section 221 — 2026-12-24: расширена фиксированная диагностика ablation checkpoints; DAgger audit исправляется

- Run #334 (`51533140247`) завершился FAILURE в read-only DAgger audit из-за неверного предположения о schema: Run313 summary сохраняет `policy_state_sha256`, но не поле `checkpoint` внутри stage. Сами DAgger checkpoints присутствуют в artifact; training и модели не затронуты.
- Исправлен `diagnose_maskable_dagger_fixed_state.py`: имя финального файла формируется детерминированно как `maskable_dagger_seed_{seed}_round_3.zip`, а policy-state hash сверяется с summary. Commit `28ff3185ba6ef7bd3442bad0c1710d3193738ddba05068079ff167b932f960a6`; Actions Run #335 (`51533922293`) создан с правильным trigger, на момент записи выполняет Environment tests.
- Расширен `diagnose_maskable_reptile_v2_fixed_state.py`: теперь он принимает source artifact ID и label, чтобы тем же 192-state masked probe bank сравнить не только Run322, но и Reptile ablations. Добавлен отдельный read-only workflow job, который скачивает verified artifacts epsilon0.3 (`17746382991`) и inner4×8192 (`17747170060`) из Run328 и анализирует их fixed-state urgency conditioning. Workflow commit `0b032f21e29dd1dc0c6628f30d0b0585aa25dc07b2f95411a9f0493cb24cd1ea`; Actions Run #337 (`51534050763`) проверен в статусе queued. Run #336 — вспомогательная проверка Environment tests.
- Run #328 по-прежнему выполняет последние два training jobs: Reptile 8×4096 и независимую DAgger replication seeds404/505/606. Первые два Reptile artifacts уже проверены и занесены в Section220; новых результатов для оставшихся jobs пока нет.
- Ни один checkpoint не promoted; Main/Production/browser simulation и исходные checkpoints не изменялись. Текущий feature branch head: `0b032f21e29dd1dc0c6628f30d0b0585aa25dc07b2f95411a9f0493cb24cd1ea`.


## Section 222 — 2026-12-24: DAgger fixed-state audit подтверждает urgency-sensitive policy

- Actions Run #335 (`51533922293`) завершился SUCCESS; DAgger fixed-state read-only job также SUCCESS. Artifact `17747171303` скачан и SHA-256 совпал с GitHub digest `b06ef3076ab3b89ce6432865134442805e6e220bc964ca4d8f1a49cdbca0a489`.
- Проверены финальные DAgger round-3 checkpoints seeds101/202/303; все три policy-state hashes совпали с immutable Run313 summary. Для каждого checkpoint выполнен inference на том же 192-state probe bank с точными v2 action masks; training/optimizer/environment steps отсутствовали, checkpoints не менялись.
- Aggregate DAgger round3:
  - P(DRINK | high thirst, can drink)=0.6225; P(DRINK | low thirst, can drink)=0.2647; delta=+0.3577.
  - P(EAT | high hunger, can eat)=0.6402; P(EAT | low hunger, can eat)=0.1406; delta=+0.4996.
  - Teacher argmax agreement=43.06%; mean entropy=0.585 nats.
  - Все три seed groups имеют положительную thirst-conditioned разницу (+0.347 / +0.419 / +0.307) и hunger-conditioned разницу (+0.484 / +0.504 / +0.511).
- Сопоставление одинаковых fixed probes:
  - DAgger thirst delta +0.358, hunger delta +0.500.
  - Multi-task MaskablePPO v2 adapted thirst delta +0.379, hunger delta +0.156.
  - Reptile v2 adapted thirst delta -0.0018 (95% CI включает ноль), hunger delta +0.0113.
  - Scratch adapted thirst delta +0.0010.
  Это подтверждает, что observation/action-mask design позволяет сформировать urgency-sensitive policy; Reptile не извлекает эту зависимость из своих meta/inner updates. DAgger не является самостоятельным доказательством learning-to-learn, но служит сильным teacher-imitation control.
- DAgger policy round3 значительно более детерминирована (entropy0.585) и лучше согласуется с teacher, чем Reptile adapted (entropy1.920, agreement24.35%) и multi-task PPO adapted (entropy1.450, agreement37.20%).
- Run #328 по-прежнему выполняет Reptile 8×4096 и independent-seed DAgger replication404/505/606. Run #337 выполняет fixed-state action audit для Reptile epsilon0.3 и 4×8192 artifacts. Их результаты pending.
- Main/Production/browser simulation и checkpoints не изменялись; ни один checkpoint не promoted.


## Section 223 — 2026-12-24: fixed-state audit Reptile epsilon0.3 и 4×8192 подтверждает слабую urgency conditioning

- Actions Run #337 (`51534050763`) завершился SUCCESS. Artifact `17746213619` скачан и SHA-256 совпал с GitHub digest `e588c3482724390770fc6efcb4ec5dcc22ae9fd2d52e0bacfdcaf782a4975173`. Audit использовал те же 192 fixed probes, action masks и policy-state hash checks, что Run332; training/optimizer/environment steps не выполнялись.
- Reptile epsilon0.3 (12 adapted groups): P(DRINK | high thirst, can drink)=0.400, low thirst=0.385; mean delta +0.0152, 95% bootstrap CI [+0.0028,+0.0289], positive groups8/12. Это статистически различимое, но очень слабое urgency conditioning по сравнению с multi-task +0.3793 и DAgger +0.3577. High-hunger P(EAT) delta +0.0175 против multi-task +0.1560 и DAgger +0.4996.
- Reptile 4×8192 (12 adapted groups): P(DRINK | high thirst, can drink)=0.325, low thirst=0.323; mean delta +0.0020, 95% CI [-0.0044,+0.0094], positive groups5/12. High-hunger P(EAT) delta +0.0116. Более длинный inner loop не сформировал измеримую urgency-sensitive drinking policy.
- Multi-task adapted контроль повторно показывает high/low thirst drink delta +0.3793 (12/12 groups positive), hunger eat delta +0.1560; scratch adapted drink delta около +0.001. DAgger round3 на тех же probes показывает thirst delta +0.3577 и hunger delta +0.4996.
- Следствие: epsilon0.3 слегка сдвигает Reptile в правильном направлении по питью, но эффект на порядок меньше multi-task/DAgger и не сопровождается прохождением survival gate; 4×8192 не даёт устойчивого эффекта. Это подтверждает, что простое увеличение inner-loop depth или outer step size не устраняет основную проблему meta-policy state conditioning.
- Actions Run #328 всё ещё выполняет 8×4096 Reptile и DAgger independent-seed replication404/505/606. До их завершения не выбирать победителя и не менять reward/architecture. Ни один checkpoint не promoted; Main/Production/browser simulation не изменялись.


## Section 224 — 2026-12-24: контрольная точка перед ожиданием завершения Run328

- На момент передачи в ожидание единственный незавершённый Actions workflow — Run #328 (`51531010057`). В нём:
  - Reptile 4×8192 — SUCCESS, artifact `17747170060` downloaded, SHA-256 verified.
  - Reptile epsilon0.3 — SUCCESS, artifact `17746382991` downloaded, SHA-256 verified.
  - Reptile 8×4096 — still in progress.
  - DAgger independent-seed replication404/505/606 — still in progress.
- Read-only audits завершены: Run327 legacy Run65 diagnostics; Run332 Run322 fixed-state action audit; Run335 Run313 DAgger fixed-state audit; Run337 fixed-state audit для epsilon0.3 и 4×8192. Их результаты и выводы записаны в Sections216–223.
- Исправления диагностических скриптов проверены Environment tests; Run330/334 были неуспешными только из-за пути извлечения artifact и отсутствующего поля checkpoint в summary соответственно; исправленные повторные runs332/335 прошли SUCCESS.
- Feature branch HEAD непосредственно перед этой записью: `9fc1144bc4f9b6143c8e442eeaa9c121a9e87981c609ea2e2035f5fdfeb6b66e`; актуальный HEAD после commit этой записи следует брать непосредственно из GitHub. Main HEAD: `b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6`; Main не изменён. Production/browser simulation не изменялись. Checkpoints не promoted.
- Следующее действие при возобновлении: проверить Run328; скачать и SHA-256 сверить artifacts 8×4096 и DAgger replication; проанализировать held-out survival, water metrics, paired deltas и per-seed consistency; затем провести fixed-state action audit для 8×4096 и независимого DAgger, если artifacts доступны. Не менять reward/architecture до завершения этой проверки.

## Section 225 — 2026-12-24: завершён equal-budget Reptile 8×4096; увеличение глубины без достаточной ширины не помогает

- Actions Run #328 (51531010057, immutable training commit 1c4dc6d88668e577594739ffe58cb8b5ba2679a4fa92b58c9d41008a93f3ecf9) завершил Reptile inner-loop depth ablation 8×4096 с SUCCESS. Artifact 17746259747 скачан в /mnt/data/reptile_inner_4096.zip; SHA-256 локального ZIP 0d842415b689583669651f07f772c9c93434b3dbd0c81ce83a06e82378c0291d совпал с GitHub artifact digest. Summary подтверждает 8 outer iterations ×4 tasks ×4096 inner steps, 131,072 pretraining environment interactions на seed, seeds101/202/303, 4 held-out tasks/seed, 20 evaluation episodes/task/checkpoint, точные v2 action masks и парные evaluation seeds.
- Held-out aggregate across 12 seed-task groups:
  - Reptile frozen survival 142.62; adapted: 144.57 при1024 (+1.95; 3/12 groups positive), 144.06 при5120 (+1.44; 4/12), 142.35 при10240 (-0.27; 5/12).
  - При10240 Reptile adapted water_drunk 10.59, final water distance 26.82; scratch survival144.86, water_drunk14.76, distance25.30. Reptile-minus-scratch survival delta -2.51 (2/12 groups positive).
  - Multi-task MaskablePPO: frozen survival333.77; adapted369.22 при1024, 363.20 при5120, 420.66 при10240. При10240 water_drunk284.32, final water distance2.84. Оно сохраняет значительное преимущество над Reptile.
- Per-seed paired survival deltas Reptile adapted minus frozen: at1024 seed101 +3.60, seed202 +2.25, seed303 0.00; at5120 +6.86, -3.03, +0.49; at10240 +3.59, -5.79, +1.40. Устойчивого улучшения между seed нет; к10240 общий средний delta отрицательный.
- Интерпретация: 8×4096 сохраняет тот же общий interaction budget, но уменьшает число task visits до32 (8×4) вместо64 у baseline16×4×2048. Увеличение глубины inner adaptation не компенсировало уменьшение ширины: в 8×4096 адаптация практически не увеличивает survival и в конце проигрывает scratch. Это согласуется с предыдущими 4×8192 и epsilon0.3 ablations; не делать вывод, что Reptile как класс окончательно невозможен, но эти tested settings не проходят acceptance gate.
- Добавлен отдельный read-only fixed-state action audit для immutable artifact17746259747: workflow commit 1b969862bea7edc861b475fa4ab6a847f15787c1c4a272305e9bf32fb529ab08, Actions Run #338 (51536049571). Audit использует существующий проверенный script diagnose_maskable_reptile_v2_fixed_state.py, тот же 192-state probe bank и exact v2 masks; не выполняет training/optimizer/environment steps и не меняет checkpoints. Результат pending на момент этой записи.
- Запущен следующий equal-budget breadth experiment: 16 outer ×8 tasks ×1024 inner steps (128 task visits; 131,072 pretraining interactions/seed), commit a03504d3552dd4a411441848a5b27d26bbf0c868e76e4b6e9db145c14430098c, Actions Run #339 (51536124924). Он проверит, улучшает ли более широкое покрытие задач urgency-conditioned adaptation при меньшей глубине inner loop. Результат pending.
- Independent-seed DAgger replication seeds404/505/606 в Run328 job159257725567 всё ещё выполняет training; artifact пока не опубликован. После завершения скачать и сверить digest, затем оценить held-out survival и провести fixed-state audit тем же 192-probe набором.
- Feature branch HEAD на момент записи: a03504d3552dd4a411441848a5b27d26bbf0c868e76e4b6e9db145c14430098c. Main HEAD остаётся b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6; Main/Production/browser simulation и контрольные checkpoints не изменялись. Checkpoints не promoted.
- Следующие действия: получить Run338 fixed-state audit; дождаться Run339 breadth experiment и Run328 DAgger replication; проверить artifacts и per-seed consistency; только после этого выбрать следующий meta-learning direction. Не менять reward/architecture и не продвигать checkpoints на основании промежуточных результатов.

## Section 226 — 2026-12-24: fixed-state audit 8×4096 подтверждает отсутствие urgency conditioning; выявлен дисбаланс meta-task sampling

- Actions Run #338 (51536049571, audit commit 1b969862bea7edc861b475fa4ab6a847f15787c1c4a272305e9bf32fb529ab08) завершился SUCCESS. Read-only artifact 17747102278, SHA-256 5383053628d87d07f15ccbb0a545f76b59695be65a6dd2bcb66998a492584ef9, скачан и проверен. Он содержит 42 checkpoint groups (3 frozen Reptile +3 frozen multi-task +36 adapted Reptile/multi-task/scratch), 192 одинаковых geometry-valid probes на каждую модель и точные v2 action masks. Все policy-state/checkpoint hash validations пройдены; training, optimizer/environment steps, checkpoint writes/promotions отсутствовали.
- Reptile 8×4096 adapted: mean P(DRINK | high thirst, can drink)=0.28914; low thirst=0.28693; high-minus-low=+0.00222, 95% bootstrap CI [-0.00687,+0.01027], 8/12 positive groups. По seeds: +0.01159 / -0.01154 / +0.00661. P(DRINK | cannot drink)=0. Это незначимая urgency sensitivity, почти как scratch (delta +0.00100, CI [-0.00284,+0.00514]).
- Reptile 8×4096 adapted high-minus-low hunger P(EAT)=+0.00948, 10/12 positive groups; эффект мал. Multi-task adapted на тех же probes: thirst delta +0.36305 (CI [+0.33785,+0.38690], 12/12 positive), hunger delta +0.17255 (12/12 positive), invalid drink probability0. Multi-task продолжает показывать сильное urgency-conditioned поведение; Reptile — нет.
- Следовательно, inner-loop depth 4096 не исправил обнаруженный в Run332 Reptile v2 failure. Результат согласуется с baseline Reptile thirst delta около -0.00179, 4×8192 около +0.0020 и значительно уступает epsilon0.3 около +0.0152, а также DAgger control около +0.358 и multi-task около +0.36. Не следует трактовать малые положительные значения Reptile как practically meaningful learning.
- Дополнительный read-only разбор task visitation из уже проверенных summaries показал random sampling с повторением между outer iterations: baseline 16×4 имеет 64 task visits, но по seed уникально покрывает только27–31 из32 tasks; seed202 повторно посещает одну задачу до9 раз. В 8×4096 (32 visits) уникальное покрытие было18–22 tasks/seed. Это может создавать лишнюю дисперсию/переобучение отдельных задач в meta-update; причинность пока не доказана.
- Для проверки этой гипотезы добавлен optional balanced_task_sampling в train_maskable_reptile_v2.py: циклически перемешанные полные permutations обеспечивают равные task visits; режим валидируется только если batch size делит число meta tasks и total visits кратен размеру task set. Default random sampling не меняется. Добавлен отдельный equal-budget run 16×4×2048 с теми же seeds101/202/303 и exact 64 visits/seed, что даст ровно 2 посещения каждой из32 meta tasks. Script commit 547bb3d6a5da3538855a7e85a3a3fd9e157ed8c834b5ca8c9ccec96fa3a0cee6; workflow trigger commit b970186f22d8893992c5045f137f1109f64b10e0ab75e5e31db2eb38f494b7f0; Actions Run #341 (51536437152) queued/started, result pending.
- Parallel high-breadth Reptile experiment 16×8×1024, 128 task visits and same 131,072 interaction budget/seed, runs in Actions Run #339 (51536124924). At the time of this record it is still training. Independent-seed DAgger replication 404/505/606 remains in Run328 job159257725567 and is still training. No artifact or outcome claimed for either.
- Feature branch HEAD at the time of this record is b970186f22d8893992c5045f137f1109f64b10e0ab75e5e31db2eb38f494b7f0. Main remains b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6; Main/Production/browser simulation and existing checkpoints untouched.

## Section 227 — 2026-12-24: защитные проверки balanced task schedule добавлены и прошли CI

- После добавления balanced task sampling добавлены runtime assertions: каждый meta-task должен иметь одинаковое число посещений, а каждый outer batch — ровно tasks_per_iteration уникальных задач. Это защищает experiment от скрытого нарушения баланса при изменении числа tasks/iterations.
- Script commit 3d0727d57c14cd495bbb4b50dfe07281e098b5fe4d1bbbe11f61e2083d0e7394. Actions Run #342 (51536714770) завершил Environment tests SUCCESS: unit tests, compile PPO v2 candidate scripts, self-repair write guard validation и Gymnasium environment checker — все шаги SUCCESS.
- Balanced-task training Run #341 (51536437152) использует предыдущий commit b970186f22d8893992c5045f137f1109f64b10e0ab75e5e31db2eb38f494b7f0, в котором уже есть сама balanced schedule logic и divisibility validation; дополнительные assertions из commit 3d0727d... — defensive-only и не меняют расписание. Run341 продолжает обучение.
- Latest feature branch HEAD на момент записи: 3d0727d57c14cd495bbb4b50dfe07281e098b5fe4d1bbbe11f61e2083d0e7394. Main остаётся b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6; Main/Production не изменялись.

## Section 228 — 2026-12-24: paired bootstrap уточняет неопределённость survival gain для Reptile 8×4096

- На основе проверенного summary artifact17746259747 рассчитаны 50,000 group-level bootstrap resamples по 12 paired seed-task groups. Для Reptile 8×4096 survival delta adapted-minus-frozen: +1.95 при1024, 95% CI [-2.02,+6.33]; +1.44 при5120, CI [-4.53,+7.78]; -0.27 при10240, CI [-4.90,+3.65]. Все интервалы включают ноль.
- Survival delta adapted Reptile minus scratch: +3.07 при1024, CI [-1.76,+7.50]; +1.03 при5120, CI [-4.40,+6.91]; -2.51 при10240, CI [-5.44,+0.27]. Интервалы также включают ноль; при10240 Reptile не показывает даже положительного среднего преимущества над scratch.
- Это group-level resampling по 12 группам, а не hierarchical bootstrap по трём training seeds; интерпретировать как оценку неопределённости paired task groups, не как независимые 12 seeds. В сочетании с per-seed знаками и fixed-state audit результат не поддерживает принятие 8×4096.
- No training, checkpoint changes, or promotion performed for this analysis.

## Section 229 — 2026-12-24: independent-seed DAgger replication 404/505/606 завершена; evaluation mode существенно влияет на результат

- Actions Run #328 (51531010057, immutable training commit 1c4dc6d88668e577594739ffe58cb8b5ba2679a4fa92b58c9d41008a93f3ecf9) завершился SUCCESS. Independent-seed DAgger job159257725567 завершился SUCCESS. Artifact17748137441 (`neuro-core-maskable-dagger-replication-...`) скачан в `/mnt/data/maskable_dagger_replication_404_505_606.zip`; SHA-256 `be43e6a627fb9a9353169724f27ea9d3a73c67d3246b8569e921891c45f7a5a2` совпадает с GitHub artifact digest. Внутри 3 независимых training seeds404/505/606, checkpoints initial BC и DAgger rounds1–3, summary JSON; checkpoint reload checks passed. Config: 3 DAgger rounds, 4 learner episodes/task/round, 2 BC epochs/stage, batch512, 20 held-out evaluation episodes/task. PPO training=false; BC=true; production/browser untouched.
- Round3 held-out results across 12 seed-task groups, teacher survival=3000 (episode cap), water_drunk=155.57, final water distance=8.18:
  - DAgger deterministic: survival2959.33, water_drunk157.29, final distance9.33, return30.724. Paired survival delta vs teacher -40.67 steps (0/12 groups positive; 50k group-bootstrap 95% CI [-91.57,-3.38]); final water distance +1.146 (worse; CI [+0.308,+2.067]). Deterministic student therefore does not fully match teacher on held-out survival.
  - DAgger stochastic: survival3000 exactly in all 12 groups (matches teacher cap), water_drunk169.27 (+13.70 vs teacher; 11/12 groups positive; group-bootstrap 95% CI [+8.26,+19.15]), final water distance7.88 (delta -0.304, CI [-1.163,+0.617]), episode return31.805 (+0.788; 12/12 groups positive; CI [+0.591,+1.011]).
- Per-seed stochastic water_drunk gains vs teacher are positive in all four held-out tasks for each of seeds404,505,606: +12.58, +15.91, +12.63 mean per task. Stochastic survival reaches the cap in every seed-task group. This is a strong independent-seed replication of useful stochastic DAgger behavior; deterministic mode is weaker and must be reported separately, not conflated with stochastic.
- Compared with Run313 original DAgger seeds101/202/303 deterministic round3: survival2920.31, water_drunk155.96, final distance7.70, return30.274. New independent-seed deterministic results improve mean survival/water count/return slightly but final distance is worse; since original Run313 summary does not contain stochastic evaluation metrics, no stochastic cross-run comparison is claimed.
- Group-bootstrap intervals resample 12 paired seed-task groups, not hierarchical independent seeds; report as group-level uncertainty only. The three seeds are the independent training units.
- Parameterized `diagnose_maskable_dagger_fixed_state.py` to accept source artifact ID, label and stage, with stage-specific checkpoint path resolution; existing Run313 defaults remain unchanged. Added it to CI py_compile list and created a read-only fixed-state audit workflow for artifact17748137441. Audit Run #343 (`51537758344`) started from commit `80a59831983658f00130eb0aea869ab9a3e5eb46eb3fefd3301787760d1d5c96`; at log time Environment tests are running and fixed-state audit is pending. It will use the same 192 probes, exact masks and policy hash checks as prior DAgger audit.
- Reptile equal-budget high-breadth Run #339 (`51536124924`) and balanced-task Run #341 (`51536437152`) remain in progress. Do not select architecture/reward or promote checkpoints until their artifacts and audits are available.
- Main remains `b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6`; no Main/Production/browser simulation changes or checkpoint promotions. Feature branch latest commit at time of this log update is the log commit itself; read branch ref for exact current HEAD.

- Дополнительная cluster-aware проверка: сначала усреднены 4 held-out task deltas внутри каждого training seed, затем рассчитаны t-интервалы по трём независимым seed (df=2). Stochastic DAgger water gain: +12.58/+15.91/+12.63 на seeds404/505/606; mean+13.70, 95% seed-level t-CI [+8.95,+18.46]. Episode-return gain +0.735/+0.765/+0.864; mean+0.788, CI [+0.619,+0.956]. Final water-distance delta -0.363/-0.250/-0.300; mean-0.304, CI [-0.444,-0.164]. Эти интервалы сохраняют положительный stochastic effect даже при учёте seed clustering.
- Для deterministic survival seed-level deltas -28.38/-26.21/-67.41; mean-40.67, 95% seed-level t-CI [-98.27,+16.94]. Поэтому 12-group bootstrap интервал не следует использовать как основной для обобщения на training seeds: независимых seed всего три, и cluster-aware интервал шире, включает ноль. Сохранять осторожную формулировку: deterministic результат слабее teacher; точный средний deficit неопределён.

## Section 230 — 2026-12-24: balanced high-breadth Reptile ablation запущен параллельно

- Добавлен отдельный equal-budget experiment `16 outer ×8 tasks ×1024 inner steps` с `--balanced-task-sampling`, теми же seeds101/202/303, 131,072 pretraining interactions/seed, 20 evaluation episodes/task/checkpoint. В отличие от random high-breadth Run339, каждый из32 meta tasks должен получить ровно4 посещения на seed; каждый batch из8 содержит уникальные задачи. Это позволит раздельно оценить эффекты ширины и равномерности покрытия.
- Workflow commit `3a9a6ad205a81bfba4576c22284be956810847a481e762efcd67457080e5465c`; Actions Run #346 (`51538082053`) queued на момент записи. Environment tests должны пройти до training job; итог пока pending.
- DAgger replication fixed-state audit Run #343 (`51537758344`) прошёл Environment tests SUCCESS и выполняет read-only audit; Run339 high-breadth random и Run341 balanced 16×4 training jobs всё ещё выполняются. No outcomes inferred from jobs in progress.
- Main HEAD remains `b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6`; feature branch current commit перед этой записью `3a9a6ad205a81bfba4576c22284be956810847a481e762efcd67457080e5465c`. Main/Production/browser simulation and checkpoints untouched; no promotions.

## Section 231 — 2026-12-24: fixed-state audit independent DAgger 404/505/606 подтвердил перенос urgency-conditioned behavior

- Actions Run #343 (`51537758344`) завершился SUCCESS. Audit artifact17748830397, SHA-256 `ea615029ed7fb073b0dfb1a1a15dd94a5eeeb4f565510a750bbe1dbe2e3d9bdf`, скачан и проверен. Он был рассчитан на immutable DAgger replication artifact17748137441, SHA-256 которого ранее сверён с GitHub. Все три round3 checkpoint ZIP hashes и policy-state SHA hashes совпали с источником; probe_count192, exact v2 masks; `training_performed=false`, optimizer/environment steps=false, checkpoints modified/saved=false, models promoted=false, Production/browser unchanged.
- Fixed-state thirst conditioning на одинаковом 192-state probe bank: aggregate P(DRINK | high thirst, can drink)=0.6443; low thirst=0.2979; delta=+0.34636. Per-seed deltas: seed404 +0.28956, 505 +0.31605, 606 +0.43348 — все три положительные. Seed-level t-CI по 3 независимым training seeds (df=2): [+0.1561,+0.5366].
- Hunger conditioning: aggregate P(EAT | high hunger, can eat)=0.6398; low hunger=0.2143; delta=+0.42553. Per-seed deltas +0.40049/+0.43226/+0.44383, все три положительные; seed-level t-CI [+0.3698,+0.4813].
- Во всех 144 probes на seed, где питьё невозможно, P(DRINK)=0 — masks соблюдаются. Teacher argmax agreement0.4809, mean entropy0.6087 nats.
- Сопоставление на том же probe bank: original DAgger Run313 thirst delta+0.3577/hunger+0.4996; independent-seed replication thirst+0.3464/hunger+0.4255. Это независимое подтверждение того, что DAgger robustly переносит urgency-sensitive action preferences на unseen tasks/seeds. Multi-task PPO thirst delta около+0.363, hunger+0.173; DAgger существенно сильнее по hunger probe, сопоставим по thirst. Это всё ещё teacher-imitation control, а не доказательство meta-learning.
- DAgger conclusion: keep it as a validated behavioral reference / teacher-derived control. Не подменять им Reptile или называть learned meta-policy; deterministic held-out performance и stochastic performance остаются разными режимами и должны оцениваться отдельно.
- Run339 random high-breadth Reptile, Run341 balanced 16×4 Reptile остаются in progress. Run346 balanced high-breadth 16×8×1024 прошёл в очередь; environment tests were running at the last check. Не менять reward/architecture и не продвигать checkpoints до сравнения этих экспериментов.

## Section 232 — 2026-12-24: добавлен полный Reptile outer-step ablation ε=1.0

- Предыдущий epsilon0.3 вариант дал небольшой, но статистически заметный thirst-conditioned shift (+0.0152 на fixed probes), всё ещё существенно ниже DAgger/multi-task и без прохождения survival gate. Добавлен следующий one-factor experiment с `meta_step_size=1.0` при неизменных 16×4×2048, seeds101/202/303, 131,072 pretraining interactions/seed и 20 evaluation episodes/task/checkpoint. Значение1.0 допустимо текущей валидацией `0 < epsilon <= 1` и означает полный средний Reptile outer update.
- Workflow commit `2cbf97a1ae2c8f26b4223e2477a4b1f2272b259147f8cf6d2a9dad21cd56f976`; Actions Run #348 будет проверен по GitHub. Результат pending; это отдельный параметрический эксперимент, не изменение текущих defaults.
- Параллельно продолжаются Run339 random high-breadth, Run341 balanced 16×4, Run346 balanced 16×8; эти результаты анализировать раздельно, не объединять из-за разных факторов.

## Section 233 — 2026-12-24: random high-breadth Reptile 16×8×1024 завершён; небольшой gain не проходит acceptance gate

- Actions Run #339 (`51536124924`, immutable training commit `a03504d3552dd4a411441848a5b27d26bbf0c868e76e4b6e9db145c14430098c`) завершился SUCCESS. Artifact17747508709 скачан в `/mnt/data/reptile_high_breadth_16x8x1024.zip`; SHA-256 `ba60922281e5681e4d85f936a39e484c26be5fca4eab17880c30ee1154f217b9` совпал с GitHub digest. Конфигурация 16 outer×8 tasks×1024 inner, seeds101/202/303, 131,072 interactions/seed, 20 held-out evaluation episodes/task/checkpoint, exact v2 masks, paired seeds.
- Held-out Reptile frozen survival141.02. Adapted survival: 144.95 при1024 (+3.93; 5/12 groups positive), 144.61 при5120 (+3.59; 4/12), 145.77 при10240 (+4.75; 6/12). При10240 gain составляет около3.37%, ниже acceptance gate ≥5%; positive groups6/12 вместо требуемых≥9/12.
- Per-seed survival gains at10240: seed101 +7.95, seed202 +0.20, seed303 +6.10. Seed-cluster t-CI по трём независимым training seeds [-5.30,+14.80], включает ноль. Group bootstrap по12 groups даёт [+0.70,+9.78], но не считать его главным интервалом из-за кластеризации четырёх held-out tasks внутри каждого seed.
- На10240 Reptile water_drunk15.99, final distance22.48; scratch survival145.63, water_drunk15.53, distance25.30. Reptile-minus-scratch survival delta всего+0.14 (4/12 groups positive); per-seed deltas -3.11/+0.84/+2.70. Нет устойчивого преимущества над scratch. Multi-task adapted survival569.37, water_drunk371.83, distance3.68 — значительно сильнее.
- Random task coverage improved over narrow 8×4096 but remains uneven: seed101 visited32/32 tasks with counts1–8; seed20232/32 counts1–8; seed30330/32 counts0–9. Это подтверждает, что ширина помогает охвату, но не обеспечивает равное task contribution.
- Read-only fixed-state audit создан в Run #349 (`51538918598`) с immutable artifact17747508709; ожидается результат по thirst/hunger conditioning. До него не утверждать, что high-breadth исправил policy conditioning.
- Вывод: high-breadth random даёт небольшой рост survival относительно frozen Reptile, но не проходит acceptance gate и практически равен scratch на конечном adaptation budget. Сбалансированный high-breadth Run347 и balanced 16×4 Run341 ещё выполняются; сравнить их прежде чем закрывать гипотезу о влиянии task sampling.

## Section 234 — 2026-12-24: balanced Reptile 16×4×2048 даёт небольшой gain, но не проходит acceptance gate

- Actions Run #341 (`51536437152`, immutable training commit `b970186f22d8893992c5045f137f1109f64b10e0ab75e5e31db2eb38f494b7f0`) завершился SUCCESS. Artifact17748217486 скачан в `/mnt/data/reptile_balanced_task_visits_16x4x2048.zip`; SHA-256 `1518a8293411bce5ca7369e7d74977eda3123336b217ee1404c381779a236b23` совпал с GitHub digest. Metadata подтверждает `balanced_permutation_cycles`, 16×4×2048, seeds101/202/303, 131,072 interactions/seed, paired held-out evaluation.
- Task schedule exact: каждый seed посетил все32 meta tasks ровно два раза (64 visits, min=max=2), все batch sizes=4 уникальны. Балансировка фактически сработала.
- Held-out Reptile frozen survival140.93. Adapted survival: 143.79 при1024 (+2.87; 3/12 groups positive), 145.72 при5120 (+4.80; 5/12), 145.18 при10240 (+4.26; 7/12). Финальный gain около3.02%, ниже gate≥5%; positive groups7/12 вместо≥9/12.
- Per-seed survival gains at10240: +7.01 / -0.21 / +5.98. Seed-cluster t-CI [-5.45,+13.96], включает ноль. Reptile-minus-scratch survival delta -0.45 (4/12 groups positive); per-seed -4.05/+0.14/+2.58. В финальном бюджете scratch survival145.63 против Reptile145.18.
- На10240 balanced Reptile water_drunk17.50, final water distance28.84 — хуже frozen28.50 и scratch25.30 по дистанции. Multi-task adapted survival569.37, water_drunk371.83, distance3.68; большой разрыв сохраняется.
- Интерпретация: точное равномерное покрытие само по себе не исправило Reptile. Оно даёт небольшой средний survival lift, но результат не устойчив на группах/seeds и не превосходит scratch; не проходит acceptance gate. Для проверки, что behavioral conditioning тоже не улучшилось, добавлен fixed-state audit с artifact17748217486; workflow job is triggered by this commit and run ID will be recorded after GitHub assigns it; он будет read-only на тех же192 probes и exact masks.
- Run347 balanced high-breadth16×8×1024, Run348 epsilon1.0, Run349 high-breadth random fixed-state audit остаются pending/in progress. Main/Production/browser simulation и checkpoints не изменялись.

## Section 235 — 2026-12-24: fixed-state audit random high-breadth Reptile подтвердил отсутствие urgency conditioning

- Actions Run #349 (`51538918598`) завершился SUCCESS. Audit artifact17748608291 скачан в `/mnt/data/reptile_high_breadth_fixed_state_audit.zip`; SHA-256 `35f9e81a6f63db73bd4dfa45d4dd25d2314cc0843c5bf974c5956fbf72ba8b30` совпал с GitHub digest. В audit включены 42 checkpoint groups (3 frozen Reptile, 3 frozen multi-task, 36 adapted Reptile/multi-task/scratch), 192 common probes, exact v2 masks и checkpoint/policy hash verification; training/optimizer/environment steps and checkpoint writes/promotions absent.
- Reptile high-breadth adapted thirst delta high-minus-low among drink-valid states всего+0.00170 (high Pdrink0.2732, low0.2715), 9/12 groups positive, но эффект практически нулевой; по seeds +0.0092/-0.0034/-0.0007. Hunger EAT high-minus-low +0.00755 (10/12 positive), также мал.
- Multi-task adapted на тех же probes сохраняет thirst delta+0.37929 и hunger delta+0.15598, 12/12 groups positive для обеих потребностей. Scratch thirst delta+0.00096, hunger -0.00073. Reptile high-breadth по urgency sensitivity практически не отличается от scratch.
- Во всех high-thirst probes, где питьё невозможно, P(DRINK)=0, то есть exact action masks продолжают работать. Проблема не в illegal actions, а в том, что Reptile не учится различать urgency в состояниях, где действие разрешено.
- Следствие: увеличение task breadth до128 visits/seed улучшило task coverage, но не поведение policy; Reptile high-breadth не проходит survival acceptance gate и не приобретает thirst/hunger conditioning. Balanced schedule должен быть проверен отдельно, но уже нет оснований ожидать, что одно только распределение задач решит проблему.

## Section 236 — 2026-12-24: fixed-state audit balanced Reptile 16×4 подтверждает, что равный task sampling не решает policy conditioning

- Actions Run #350 (`51539436839`) завершился SUCCESS. Audit artifact17748612178 скачан и SHA-256 `d82de52509f637cd08129080f033f592d16c2db5c662fecc03dd4c2939b45d2e` совпал с GitHub digest. Источник — immutable balanced Reptile artifact17748217486. 42 checkpoint groups, 192 identical probes, exact v2 masks; checkpoint ZIP/policy hashes verified; no training/optimizer/environment steps, checkpoint writes or promotions.
- Balanced Reptile adapted thirst high-minus-low delta = -0.00257 (high Pdrink0.3164, low0.3190), 7/12 groups positive; per-seed +0.00673/-0.02307/+0.00864. Это практически нулевая/нестабильная urgency sensitivity, не лучше scratch (+0.00096). Hunger EAT delta +0.00908 (10/12 positive), также мал.
- Multi-task adapted на тех же probes сохраняет thirst delta+0.37929 и hunger delta+0.15598, 12/12 groups positive. Reptile balanced action preferences остаются близки к scratch и значительно слабее multi-task.
- В high-thirst states, где drink недоступно, P(DRINK)=0 — masks корректны. Точное равное покрытие 32 задач дважды на seed подтверждено summary, но не улучшило state-conditioned policy.
- Обобщённый вывод после Run332/337/338/349/350: random/balanced sampling, увеличенная inner-loop depth, увеличенный task breadth и epsilon0.3 пока не устранили основной Reptile failure. Нужен другой meta-initialization/learning signal, а не только перебалансировка task schedule. Run347 balanced high-breadth и Run348 epsilon1.0 остаются в работе; дождаться их результатов прежде чем проектировать следующий крупный алгоритмический вариант.

## Section 237 — 2026-12-24: DAgger round progression показывает, что learner-state relabeling, а не только начальный BC, даёт основной прирост

- Сопоставлены immutable held-out summaries DAgger Run313 (seeds101/202/303) и independent replication Run328 (seeds404/505/606). В обоих случаях основной прирост появляется между round1 и round2, затем round3 даёт меньшую доводку.
- Independent seeds404/505/606 deterministic survival по стадиям: initial BC232.92 → round1 329.58 → round2 2224.89 → round3 2959.33; water_drunk5.14→11.11→116.00→157.29. Stochastic survival: 145.99→203.47→2897.58→3000.00; water_drunk0.61→4.75→170.00→169.27.
- Original Run313 deterministic survival: initial BC276.60 → round1 371.83 → round2 2423.68 → round3 2920.31; water_drunk6.67→13.45→125.08→155.96. Это повторяемая across-seed динамика: обычный BC warm-start сам по себе слаб; learner-state DAgger collection + relabeling/BC round2 резко улучшает held-out control.
- Этот результат поддерживает следующий исследовательский кандидат после завершения текущих ablations: использовать проверенный DAgger round3 policy как initialization/prior для отдельного Reptile run и измерять, улучшает ли meta-training adaptation относительно frozen DAgger prior. Это не следует запускать до фиксации результатов Run347/348, чтобы не смешивать текущие факторы; никаких checkpoint transfers/promotions пока нет.

## Section 238 — 2026-12-24: добавлен stage-by-stage DAgger audit для локализации момента появления urgency conditioning

- Добавлен read-only fixed-state audit для initial BC, DAgger round1 и round2 независимой replication404/505/606. Он использует тот же verified source artifact17748137441, те же192 fixed probes, exact masks, policy hash checks; existing round3 audit Run346 остаётся эталоном. Script parameterization позволяет выбрать `initial_bc`, `dagger_round_1`, `dagger_round_2` без копирования checkpoint code.
- Workflow commit `a3742ce8111d64437dcc0334f511071ba36fbfe71afde18cc806477f4f97369b`; Actions Run #351 (`51540729044`) queued. Результат pending; это позволит проверить, на какой стадии DAgger начинает формировать urgency-sensitive policy, а не только на какой стадии достигает held-out survival.
- No training, optimizer steps, checkpoint changes, or promotion are part of this audit.

## Section 239 — 2026-12-24: DAgger fixed-state progression локализует появление сильной urgency sensitivity уже в round1

- Actions Run #351 (`51540729044`) завершился SUCCESS. Artifact17748493516 скачан в `/mnt/data/dagger_stage_progression_audit.zip`; SHA-256 `1a32b0ec6e0af370389d49fe4ce8193906adfb1bce8f320d37566191952087b5` совпал с GitHub digest. Три read-only audits (initial BC, round1, round2) на source artifact17748137441, 3 independent seeds404/505/606, 192 common probes/stage, exact v2 masks, policy hash verification. No training/optimizer/environment steps or checkpoint modifications.
- Thirst high-minus-low P(DRINK | can drink): initial BC +0.1490 (per seed +0.2136/+0.1614/+0.0721; seed-level t-CI [-0.0287,+0.3268]); round1 +0.4867 (per seed +0.4728/+0.4655/+0.5216; CI [+0.4109,+0.5625]); round2 +0.4117 (per seed +0.3807/+0.4535/+0.4010; CI [+0.3183,+0.5051]); round3 +0.3464 (from Run346; all three seeds positive). Strong thirst sensitivity appears by DAgger round1 and remains through rounds2/3.
- Hunger high-minus-low P(EAT | can eat): initial BC +0.1761 (CI [+0.0781,+0.2741]); round1 +0.3954 (CI [+0.2890,+0.5018]); round2 +0.4927 (CI [+0.4771,+0.5082]); round3 +0.4255 (Run346). Round2 gives the strongest hunger-conditioned contrast.
- Progression of teacher argmax agreement: initial BC0.1007 → round1 0.2465 → round2 0.4740 → round3 0.4809. Mean entropy:0.8079 →0.7472 →0.7006 →0.6087. Round1 already learns urgency-sensitive action selection; rounds2/3 improve teacher alignment/confidence and held-out survival, while thirst contrast becomes less extreme but remains strong.
- For all three stages and all three seeds, P(DRINK | cannot drink)=0 across invalid probes; masks remain correct. This confirms DAgger's conditional preference is learned only within legal affordances.
- Implication: a strong DAgger prior is a plausible initialization for the next Reptile meta-init experiment. Round1 has the highest thirst contrast, round2 the highest hunger contrast and substantially better teacher agreement; round3 has best overall stochastic held-out survival (3000 cap). If testing DAgger-initialized Reptile, round3 remains the most stable general-purpose prior; consider round2 only as a separate sensitivity ablation.

## Section 240 — 2026-12-24: balanced high-breadth Reptile 16×8×1024 не улучшил результат; оказался слабее scratch

- Actions Run #347 (`51538082053`, immutable training commit `3a9a6ad205a81bfba4576c22284be956810847a481e762efcd67457080e5465c`) завершился SUCCESS. Artifact17749349408 скачан в `/mnt/data/reptile_balanced_high_breadth_16x8x1024.zip`; SHA-256 `2af2387842a6c5b2cbc035d6b0ed16fa11fe9eff4d8441d618380847034c31b3` совпал с GitHub digest. Конфигурация 16×8×1024, balanced permutation cycles, 32 tasks each exactly4 visits/seed, seeds101/202/303, 131,072 interactions/seed, 20 eval episodes/task/checkpoint.
- Held-out Reptile frozen survival141.38. Adapted survival:142.96 при1024 (+1.58; 3/12 groups positive),143.44 при5120 (+2.06;4/12),142.44 при10240 (+1.06;7/12). Финальный gain лишь0.75%, ниже gate≥5%; positive groups7/12 вместо≥9/12.
- At10240 Reptile survival142.44 против scratch145.63 (delta -3.19; only2/12 groups positive; all three per-seed averages negative: -6.43/-1.98/-1.16). Seed-cluster t-CI [-10.23,+3.85]. Water_drunk9.78 против scratch15.53; final distance24.26 против25.30. Balanced high-breadth хуже scratch по survival и water count.
- Exact task schedule was verified from `reptile_outer_history`: all32 tasks visited exactly4 times per seed (128 visits), with unique tasks within each batch. Therefore balanced high breadth eliminates sampling imbalance but does not produce a useful Reptile initialization.
- Read-only fixed-state audit for artifact17749349408 added in Actions Run #358 (`51541902187`; trigger commit `3161e95166ff3dd7bcb4f5792737bf47bb562a53a6631b761e49b2c65492294d`). It will use the common192 probe bank, exact masks and policy hashes; outcome pending.
- This result plus balanced16×4, random16×8 and 8×4096 show that broader/even task coverage does not fix Reptile's failure. Run348 epsilon1.0 remains in progress; DAgger-initialized Reptile experiment has been added and is undergoing CI validation.

## Section 241 — 2026-12-24: fixed-state audit balanced high-breadth Reptile подтверждает отсутствие urgency conditioning

- Actions Run #358 (`51541902187`) завершился SUCCESS. Audit artifact17750147046 скачан в `/mnt/data/reptile_balanced_high_breadth_fixed_state_audit.zip`; SHA-256 `4443d188ff7418e2f8f9cda144b71511ad771a2c07355e940588c224ee6b4fbf` совпал с GitHub digest. Источник — balanced high-breadth Reptile artifact17749349408. 42 checkpoint groups, 192 common probes, exact masks and policy/checkpoint hash checks; read-only, no training or checkpoint modifications.
- Balanced high-breadth Reptile adapted thirst delta high-minus-low among drink-valid states +0.00062 (5/12 groups positive); per-seed +0.00722/-0.01004/+0.00467. Hunger delta +0.00647 (10/12 positive), also negligible. Scratch thirst delta+0.00096/hunger-0.00073. Reptile remains essentially indistinguishable from scratch.
- Multi-task adapted on same probes retains thirst delta+0.37929 and hunger delta+0.15598, 12/12 groups positive. Invalid drink probability remains0 when action is masked.
- Thus balanced sampling at both64 visits (2/task) and128 visits (4/task), plus random128-visit high breadth, all fail to create state-conditioned thirst policy. This is now a repeated, directly verified failure mode, not merely an inference from survival metrics.

## Section 242 — 2026-12-24: DAgger-initialized Reptile experiment прошёл CI и начал training

- Добавлен optional `--dagger-init-artifact-root`, `--dagger-init-seeds`, `--dagger-init-source-artifact-id` в `train_maskable_reptile_v2.py`. Перед использованием helper находит ровно один summary/checkpoint per seed, загружает round3 MaskablePPO checkpoint и проверяет policy-state SHA256 against immutable DAgger summary; zip SHA256 также записывается в output. Existing random-init defaults and balanced/random task sampling remain unchanged.
- `adapt_and_compare` теперь может добавить frozen DAgger prior как paired held-out baseline; aggregate summary считает `reptile_minus_dagger_frozen` на каждом adaptation budget. DAgger checkpoint не изменяется и не адаптируется в этом эксперименте.
- Workflow job #357 (`51541654710`, commit `be100dcd19be4b8c7ac387222480c0546a2ea03ac92bef8bc97ed8dc620084d2`) Environment tests SUCCESS; download of immutable DAgger artifact17748137441 SUCCESS; three seed-to-seed checkpoint/policy hash verifications passed during setup; training began at 08:06:40Z. Config balanced16×4×2048, seeds101/202/303 mapped to DAgger404/505/606, 131,072 Reptile interactions/seed, source DAgger round3, paired frozen DAgger baseline. Training result pending.
- Run348 epsilon1.0 remains in training. Balanced/random breadth results already audited and do not pass Reptile acceptance; this DAgger-prior experiment tests whether a strong urgency-aware initialization allows Reptile outer updates to become useful.

## Section 243 — 2026-12-24: Reptile epsilon1.0 улучшил frozen policy, но online adaptation его разрушает

- Actions Run #348 (`51538526124`, immutable training commit `2cbf97a1ae2c8f26b4223e2477a4b1f2272b259147f8cf6d2a9dad21cd56f976`) завершился SUCCESS. Artifact17750870160 скачан в `/mnt/data/reptile_meta_step_1_0.zip`; SHA-256 `ec78cb7ad05430f402b2c6ba339725ebbba2f6e6de47f58d0dca27f46b98cdd6` совпал с GitHub digest. Конфигурация 16×4×2048, epsilon1.0, random task sampling, seeds101/202/303, 131,072 interactions/seed, 20 held-out episodes/task/checkpoint.
- Reptile frozen survival171.72 (заметно выше предыдущих random-init Reptile variants); water_drunk72.83, final distance11.37. Но adaptation ухудшает: survival158.23 при1024 (-13.48; 4/12 groups positive),159.65 при5120 (-12.06;4/12),151.22 при10240 (-20.49;3/12). Per-seed deltas adapted-minus-frozen at10240: -3.06/-49.24/-9.17; все три отрицательные. Значит full outer step улучшил frozen meta-policy, но не дал полезную fast adaptation.
- At10240 Reptile adapted151.22 против scratch144.86 (delta+6.36; 6/12 groups positive; per-seed -1.17/+2.64/+17.62; seed-cluster t-CI [-18.33,+31.05], включает ноль). Но против frozen Reptile он явно хуже; acceptance gate требует улучшения относительно frozen initialization, поэтому провален.
- Water behavior деградирует с adaptation: water_drunk frozen72.83 → adapted27.47 at10240; distance11.37→11.75. Multi-task adapted survival420.66, water_drunk284.32, distance2.84. Epsilon1.0 не конкурирует с multi-task и не обеспечивает устойчивой adaptation.
- Read-only fixed-state audit добавлен в Actions Run #359 (`51543463397`) для artifact17750870160; pending. Он проверит, обладает ли frozen epsilon1.0 policy большей urgency sensitivity и как она меняется после adaptation. Не интерпретировать frozen survival gain как успешное meta-learning до этого аудита.

## Section 244 — 2026-12-24: epsilon1.0 впервые дал измеримую urgency sensitivity у Reptile, но слабую и с потерей survival

- Actions Run #359 (`51543463397`) завершился SUCCESS. Audit artifact17751041340 скачан в `/mnt/data/reptile_meta_step_1_0_fixed_state_audit.zip`; SHA-256 `3bedb99a90f9d1204ec06b0f0b88cf618ec4966417fc19b1ece46ecdc64cce35` совпал с GitHub digest. Источник — immutable epsilon1.0 artifact17750870160. 42 checkpoint groups, 192 common probes, exact masks and policy/checkpoint hash checks; read-only.
- Epsilon1.0 Reptile frozen thirst high-minus-low delta+0.02636 (per seed+0.0516/+0.0215/+0.0059), hunger+0.04934. После adaptation thirst delta увеличивается до+0.04911 и hunger до+0.05947; 12/12 adapted groups positive для обеих метрик. Per-seed adapted thirst +0.07871/+0.04868/+0.01993, hunger +0.09930/+0.03361/+0.04549. Seed-level t-CIs по трём seeds всё ещё включают ноль; эффект мал, но это первое повторяемое положительное Reptile conditioning в этих audits.
- Сопоставление: multi-task adapted thirst delta+0.36305/hunger+0.17255; scratch+0.001/-0.0005. Epsilon1.0 Reptile остаётся намного слабее multi-task (примерно13.5% его thirst contrast) и не проходит survival adaptation gate: при10240 survival падает с frozen171.72 до adapted151.22. То есть action conditioning чуть лучше, но agent performance ухудшается.
- В high-thirst states, где drink недоступно, invalid P(DRINK)=0; masks remain correct. Интерпретация: большой outer step даёт более условную policy, но переносит слишком резкий update и делает дальнейшую PPO adaptation нестабильной.
- Для проверки промежуточного компромисса между epsilon0.3 (малый survival gain, почти нулевая conditioning) и epsilon1.0 (лучше conditioning, но деградация survival) запущен epsilon0.5 Run #360 (`51544137630`), те же16×4×2048, seeds101/202/303, random task schedule и interaction budget. Результат pending.
- DAgger-initialized Reptile Run357 (`51541654710`) всё ещё обучается; после его завершения провести fixed-state audit Reptile meta-checkpoints и сравнить с frozen DAgger prior.

## Section 245 — 2026-12-24: epsilon0.5 ablation запущен; сравнение outer-step curve продолжается

- Actions Run #360 (`51544137630`, commit `22dc06caeea90b23993a8e8f626b2942e2f31b23c072567f3d5c5937e1d7f866`) Environment tests SUCCESS; epsilon0.5 training job прошёл setup and is running. It keeps random task sampling and the same 16×4×2048/seed101,202,303 budget as epsilon0.3 and epsilon1.0, so outer-step-size is the only intended factor.
- Run357 DAgger-initialized Reptile training continues. No result or artifact claimed until each job finishes and digest verification completes.

## Section 246 — 2026-12-24: контрольная точка перед переходом в ожидание

- Завершены и проверены DAgger replication404/505/606, DAgger stage audits initial BC/round1/round2/round3, Reptile 8×4096, random high-breadth16×8, balanced16×4, balanced high-breadth16×8 и их fixed-state audits, epsilon1.0 Reptile и его fixed-state audit. Все artifacts downloaded and SHA-256 verified against GitHub metadata before analysis.
- Два training jobs остаются in progress: Run357 `51541654710` DAgger-initialized Reptile (balanced16×4×2048; DAgger seeds404/505/606 mapped to Reptile seeds101/202/303) и Run360 `51544137630` epsilon0.5 ablation. Их результаты не заявлять до завершения, download/hash verification and paired analysis.
- Feature branch HEAD `f21155490eac72435a31e03736e88b5e78d44ecbb506e6290c82d927b0e172ea`; Main HEAD remains `b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6`. No Main/Production/browser simulation changes, no checkpoint promotion.
- Next on resume: poll Run357/360; inspect artifacts and verify digests; analyze held-out survival, per-seed paired deltas and task coverage; run fixed-state audit for DAgger-initialized Reptile artifact; only then choose next meta-learning direction. Keep `NEURO_CORE_CHAT_CONTINUITY_LOG.md` as source of continuity.


## Section 247 — 2026-12-24: завершение Run357 и Run360; проверка всех сохранённых Actions artifacts

- GitHub Actions workflow NEURO CORE Embodied Agent: проверены 360 запусков #1–#360. Сводка статусов до нового аудита: 278 success, 26 failure, 56 cancelled. Отменённые запуски в основном являются superseded CI runs после новых commit; они не должны трактоваться как неудачные обучающие эксперименты.
- Для branch feature/core-evolution перечислены и скачаны все 130 artifacts, опубликованных к моменту аудита. Все 130 ZIP прошли zipfile.testzip() без ошибок; 447 содержащихся JSON-файлов успешно разобраны. Проверка структуры включала все отчёты, seed-level summaries, диагностики и вложенные checkpoint archives. Это не означает, что бинарные веса checkpoint-ов были «прочитаны как текст»: они проверялись через архивную структуру, хеши и последующие model-loading audits.
- Повторно проверены логи значимых failed runs. Большинство ошибок — исправленные проблемы диагностического plumbing/CI, а не неудачи обучения: неверные пути/вложенные папки артефактов, отсутствующее поле checkpoint в старом DAgger stage report, неинициализированные поля диагностического callback, некорректные пути импорта/checkout SHA-1 против SHA-256, а также устаревшие unit-test ожидания после изменения сигнатуры teacher dataset. Эти ошибки отделять от научных результатов обучающих runs.
- Run #360 (51544137630) завершился SUCCESS; artifact #17751188325. Reptile outer step meta_step_size=0.5, 16×4×2048, seeds101/202/303, random task sampling. На 10,240 шагов: Reptile frozen survival145.55; adapted147.63; paired mean delta +2.08 steps, population SD12.36, только4/12 held-out seed-task groups положительны. Per-seed mean deltas: +8.35 / -0.39 / -1.71. Scratch145.63; multi-task adapted569.37. Результат слабый и нестабильный; epsilon0.5 не проходит acceptance gate на надёжную адаптацию.

## Section 248 — 2026-12-24: DAgger-initialized Reptile Run357 завершился; обучение не улучшило сильный prior

- Run #357 (51541654710) завершился SUCCESS; immutable artifact #17753145193. Конфигурация: 16 outer iterations ×4 tasks ×2048 inner PPO steps, balanced task schedule, seeds101/202/303; initialization из DAgger round3 seeds404/505/606 соответственно; 131,072 planned interactions per Reptile seed.
- Balanced task schedule проверен по reptile_outer_history: каждый из32 meta-training tasks был посещён ровно2 раза на каждом seed (64 task visits / seed). DAgger source artifact #17748137441 использован как prior. Mapping и state hashes совпали.
- Survival на held-out задачах: frozen DAgger2998.14; frozen Reptile2993.47; Reptile adapted при10240 шагах2939.46. Paired adapted-minus-frozen Reptile delta −54.01 steps across12 groups, 0/12 groups positive. На бюджетах1024 и5120 средние deltas также отрицательные (−21.65 и −119.15 соответственно). Следовательно Reptile outer update не сохранил полностью исходное качество и последующий PPO fine-tuning дополнительно ухудшил выживание.
- Read-only fixed-state audit добавлен в feature branch: новый файл diagnose_maskable_reptile_dagger_init_fixed_state.py (commit e9e03dedb860114acb46fa70c95e003c625ac7324814f1d0d93317001ad1df0f) и workflow job в .github/workflows/embodied-agent.yml (commit 864ae82fd06326bab15e7a8244532484bc4196b8c923d130040453ee6241644f). Скрипт рекурсивно находит checkpoint-ы, сверяет ZIP SHA и policy-state SHA, включая исходные DAgger round3 checkpoint-ы; только inference, без optimizer/environment steps, сохранения или promotion.
- Run #361 (51555725447) завершился SUCCESS на environment-tests, но audit job в нём не запускался: trigger marker добавлен следующим commit workflow. Run #362 (51555748676) завершился SUCCESS: environment tests и DAgger-initialized Reptile fixed-state audit прошли. Artifact #17755881109, 999,543 bytes, SHA-256 4fbee5488b9762695723f81c8d28f620032297f2f44184658890bc444272b2d3 совпал с GitHub digest.
- Audit artifact содержит45 checkpoint groups и192 общих geometry-valid probes с точными action masks. Проверка source mapping: Reptile101→DAgger404, Reptile202→DAgger505, Reptile303→DAgger606; все три source state hashes совпали. Флаги отчёта: training=false, optimizer_steps=false, environment_steps=false, checkpoints_modified=false, checkpoints_saved=false, models_promoted=false, production_or_browser_simulation_changed=false.
- Fixed-state thirst contrast (mean P(DRINK | high thirst, legal) minus P(DRINK | low thirst, legal)): DAgger frozen0.34636; Reptile frozen0.34365; Reptile adapted0.33185; multi-task adapted0.36066; scratch adapted0.00100. По seed Reptile adapted contrast: seed101 — 0.29274 vs frozen 0.28702; seed202 — 0.31247 vs frozen 0.31310; seed303 — 0.39034 vs frozen 0.43082. Значит эффект не воспроизводится как улучшение: один seed даёт небольшой рост, один практически ноль, один заметное снижение.
- Hunger conditioning: DAgger frozen0.63979; Reptile frozen0.64145; Reptile adapted0.64966. Во всех моделях P(DRINK) при high thirst, когда drink запрещён mask, равна0. Audit подтверждает, что DAgger prior переносится в Reptile checkpoint, но не показывает полезного прироста conditioning после Reptile adaptation; по thirst contrast есть небольшое ухудшение.
- Текущий вывод: DAgger round3 остаётся сильнейшей frozen policy; DAgger-initialized Reptile почти сохраняет её до adaptation, но outer-loop и held-out PPO adaptation ухудшают survival и не усиливают thirst-conditioned action preference. Не продвигать Reptile checkpoint и не интегрировать в браузерную симуляцию.

## Section 249 — 2026-12-24: восстановленная точка продолжения и неизменяемые границы

- Последняя завершённая работа: Run #362 read-only DAgger-initialized Reptile fixed-state audit. Следующая задача — не повторять Reptile epsilon sweep и не запускать новый крупный training без анализа причины деградации. Сначала сопоставить DAgger round3 state, Reptile outer updates и post-adaptation PPO changes на уровне task-specific parameter/action preference deltas; определить, какие компоненты Reptile update разрушают prior, и сформулировать узкий controlled ablation.
- Текущая рабочая ветка feature/core-evolution; latest code/workflow commit 864ae82fd06326bab15e7a8244532484bc4196b8c923d130040453ee6241644f. Main HEAD остаётся b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6. Никакие изменения в Main, Production или browser simulation не выполнялись; checkpoint promotion не выполнялся.
- Текущая сводка Actions после Run #362: 362 workflow runs учтены; 280 success, 26 failure, 56 cancelled. Следует отдельно читать run conclusion и job conclusion: некоторые failure runs имели успешный environment-tests job, но проваливался конкретный диагностический job; skipped jobs не являются проваленными экспериментами.
- При дальнейшем продолжении перечитать этот журнал; добавлять только подтверждённые результаты, artifact IDs/digests, commits и фактические границы изменений. Ссылка на журнал: https://github.com/zubod/neuroverse/blob/feature/core-evolution/NEURO_CORE_CHAT_CONTINUITY_LOG.md


---

## C. Инструкция восстановления в новом чате

1. Сначала прочитать этот единый файл целиком, не ограничиваясь разделом A.
2. Найти последние Section в конце документа и определить последнюю завершённую задачу, незавершённые jobs и следующий шаг.
3. Проверить, что текущая ветка — feature/core-evolution, а main/Production не изменяются.
4. Сверить указанные HEAD/commit/run/artifact IDs с GitHub перед любыми выводами о текущем состоянии: журнал фиксирует состояние на дату последней записи, а не гарантирует, что оно не изменилось позднее.
5. Для любого нового эксперимента записывать гипотезу, baseline, конфигурацию, seeds, planned/actual interactions, run ID, artifact ID, digest, held-out metrics, per-seed deltas, acceptance decision и ограничения.
6. Не считать SUCCESS доказательством научного успеха. Не продвигать модель без прохождения acceptance gate.
7. После подтверждённой работы дописывать новый датированный Section в этот документ и при необходимости синхронизировать основной журнал непрерывности.


---

# D. Полная история после Run #360 — актуальный снимок части 2

> Ниже без выборочного пересказа включён полный текст файла NEURO_CORE_CHAT_CONTINUITY_LOG_PART_2_FROM_RUN_360.md, перечитанный из feature/core-evolution после завершения Run #416 и записи Section 276. Это сохраняет переходные решения, все промежуточные диагностические результаты, отрицательные выводы, run/artifact/commit IDs и текущую точку продолжения. Оперативным источником истины для новых событий остаётся отдельный файл части 2; при следующем обновлении архива его полный актуальный текст нужно включить сюда новым снимком.

# NEURO CORE — журнал непрерывности чата, часть 2 (начиная с Run #360)

> **Обязательный рабочий журнал проекта NEURO CORE.** Начиная с этой записи все новые подтверждённые результаты, решения пользователя, изменения кода, эксперименты, GitHub Actions runs, artifacts, метрики, ошибки, исправления и следующие шаги вносятся прежде всего в этот файл. Не прекращать ведение журнала и не переносить новые записи обратно в часть 1 без отдельной необходимости.
>
> **Диапазон:** часть 2 начинается с Run #360 включительно. Run #360 намеренно повторён из части 1 как переходная контрольная точка, чтобы история не имела разрыва. Далее продолжается с Runs #361, #362 и всеми последующими.
>
> **Предыдущая часть и полный архив восстановления:** [NEURO_CORE_FULL_RECOVERY_ARCHIVE_RUNS_001-360.md](NEURO_CORE_FULL_RECOVERY_ARCHIVE_RUNS_001-360.md). В нём сохранён полный исторический журнал до Section 249 и результаты восстановления Runs #1–#360. Для восстановления истории до Run #360 использовать именно этот архив; для продолжения после этой точки — текущую часть 2.
>
> **Репозиторий:** zubod/neuroverse. **Рабочая ветка:** feature/core-evolution.
>
> **Неизменяемые границы:** не изменять main, Production, активную браузерную симуляцию и не продвигать checkpoint без отдельного разрешения пользователя. Обычные безопасные и обратимые исследования выполнять в feature/core-evolution. Не объявлять эксперимент успешным только по статусу GitHub Actions SUCCESS.
>
> **Правила достоверности:** записывать только подтверждённые факты. Разделять подготовку, запуск, завершение, проверку artifact digest и анализ. Для каждого существенного запуска фиксировать номер и ID run, commit SHA, конфигурацию, seeds, planned/actual interactions, artifact ID, SHA-256, метрики, paired/per-seed результаты, вывод и acceptance decision. Не выдавать реконструкцию за дословную историю и не придумывать отсутствующие данные.
>
> **Правило непрерывности:** перед каждой существенной работой перечитать последние записи этого журнала и при необходимости сверить состояние GitHub. После завершения значимого этапа немедленно добавить новый датированный Section. При переходе в новый чат пользователь может дать ссылку на часть 1 и часть 2; часть 2 является главным текущим журналом.

---

## Section 250 — 2026-12-24: переходная запись Run #360 и принятие части 2 как основного журнала

### 1. Контрольная точка Run #360
- GitHub Actions Run #360: ID `51544137630`, commit `22dc06caeea90b23993a8e8f626b2942e2f31b23c072567f3d5c5937e1d7f866`.
- Artifact ID: `17751188325`.
- Эксперимент: Reptile first-order outer update, `meta_step_size=0.5`, 16 outer iterations ×4 tasks ×2048 inner PPO steps, seeds 101/202/303, random task sampling.
- На 10,240 adaptation steps: Reptile frozen survival 145.55; adapted 147.63; paired mean delta +2.083 steps, population SD 12.364, только 4/12 held-out seed-task groups положительны.
- Per-seed mean deltas: seed101 +8.35, seed202 −0.388, seed303 −1.712. Scratch 145.63; multi-task adapted 569.37.
- Вывод: слабый и нестабильный эффект; epsilon 0.5 не проходит acceptance gate надёжной адаптации.
- Подробная исходная запись: часть 1, Section 247.

### 2. Run #357 — DAgger-initialized Reptile
- GitHub Actions Run #357: ID `51541654710`; artifact ID `17753145193`; source DAgger artifact ID `17748137441`.
- Конфигурация: 16 outer iterations ×4 tasks ×2048 inner PPO steps, balanced task schedule, seeds 101/202/303; Reptile seeds сопоставлены с DAgger seeds 404/505/606; 131,072 planned interactions на seed.
- Все 32 meta-training tasks посещены ровно дважды на seed (64 visits/seed); mapping и source policy-state hashes совпали.
- Survival: frozen DAgger 2998.14; frozen Reptile 2993.47; Reptile adapted @10240 — 2939.46. Paired adapted-minus-frozen delta −54.008, 0/12 групп положительны.
- Вывод: Reptile outer loop и последующая PPO adaptation ухудшили сильный DAgger prior. Checkpoint не продвигать.

### 3. Read-only fixed-state audit — Run #362
- Новый audit script: `experiments/embodied-agent/diagnose_maskable_reptile_dagger_init_fixed_state.py`; commit `e9e03dedb860114acb46fa70c95e003c625ac7324814f1d0d93317001ad1df0f`.
- Workflow job добавлен commit `864ae82fd06326bab15e7a8244532484bc4196b8c923d130040453ee6241644f`.
- Run #361 ID `51555725447` — SUCCESS, только environment-tests; audit job не был запущен из-за момента добавления trigger marker.
- Run #362 ID `51555748676` — SUCCESS, environment-tests и fixed-state audit.
- Audit artifact ID `17755881109`, SHA-256 `4fbee5488b9762695723f81c8d28f620032297f2f44184658890bc444272b2d3`.
- Проверено 45 checkpoint groups и 192 общих probes с точными action masks; source mapping Reptile101→DAgger404, 202→505, 303→606 и hashes совпали.
- Отчёт подтвердил read-only характер: training=false, optimizer_steps=false, environment_steps=false, checkpoints_modified=false, checkpoints_saved=false, models_promoted=false, production_or_browser_simulation_changed=false.
- Thirst contrast (P(DRINK | high thirst, legal) − P(DRINK | low thirst, legal)): DAgger frozen 0.346363; Reptile frozen 0.343648; Reptile adapted 0.331849; multi-task adapted 0.360662; scratch adapted 0.001002.
- Per-seed Reptile adapted contrast: seed101 0.29274 vs frozen 0.28702; seed202 0.31247 vs frozen 0.31310; seed303 0.39034 vs frozen 0.43082.
- Hunger conditioning: DAgger frozen 0.639788; Reptile frozen 0.641446; Reptile adapted 0.649657. При high thirst и запрещённом drink P(DRINK)=0 у всех моделей.
- Вывод: DAgger prior переносится в frozen Reptile checkpoint, но полезный прирост conditioning после Reptile adaptation не подтверждён; thirst contrast слегка ухудшается.

### 4. Сводка workflow после Run #362
- Учтено 362 runs: 280 success, 26 failure, 56 cancelled.
- В предыдущем полном аудите проверено 130 artifact ZIP; все прошли ZIP integrity test, 447 JSON-файлов успешно разобраны.
- Причины инфраструктурных/диагностических сбоев отделять от научных результатов. Подробности и исторический контекст — в части 1 и полном архиве восстановления.

### 5. Git-состояние и защита
- Репозиторий: `zubod/neuroverse`; рабочая ветка: `feature/core-evolution`.
- Последний подтверждённый код/workflow commit на контрольной точке: `864ae82fd06326bab15e7a8244532484bc4196b8c923d130040453ee6241644f`.
- Main HEAD на момент аудита: `b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6`.
- Main, Production и браузерная симуляция не изменялись. Checkpoint promotion не выполнялся.

### 6. Текущая задача на момент начала части 2
**Не запускать новый крупный epsilon sweep или training эксперимент до причинного анализа Reptile degradation.**

Следующий исследовательский шаг:
1. Сопоставить DAgger round3 policy parameters/state с Reptile outer-update parameters и post-adaptation PPO parameters.
2. Измерить task-specific parameter deltas и action-preference deltas на сопоставимых состояниях.
3. Определить, какие именно обновления или задачи разрушают urgency/thirst conditioning и survival prior.
4. Сформулировать узкий controlled ablation с заранее заданными baseline, seeds, метриками и acceptance gate.
5. Все диагностические сравнения по возможности проводить read-only, не изменяя исходные checkpoint artifacts.

### 7. Обязательное продолжение журнала
Следующая новая запись должна быть **Section 251**. Все новые подтверждённые результаты с этого момента записывать в этот файл: `NEURO_CORE_CHAT_CONTINUITY_LOG_PART_2_FROM_RUN_360.md`. Не ограничиваться сообщением в чате — важные решения и результаты обязательно фиксировать здесь.

---

## Section 251 — 2026-12-24: параметрический аудит Run #357 и запуск точного task-level replay

### 1. Неизменённые исходные artifacts и проверка целостности
- Reptile Run #357: run ID `51541654710`, artifact ID `17753145193`, size 6,758,687 bytes, GitHub SHA-256 `e6d2ad24f5eec0ffef0746aef467416320b5db9885524cff3f996771429c6968`.
- DAgger source: run ID `51531010057`, artifact ID `17748137441`, size 2,144,858 bytes, GitHub SHA-256 `be43e6a627fb9a9353169724f27ea9d3a73c67d3246b8569e921891c45f7a5a2`.
- Оба ZIP скачаны и проверены локально: `zipfile.testzip() == None`; локальные SHA-256 совпали с GitHub artifact digests.
- Подтверждено по исходному Reptile summary: Run #357 использовал `meta_step_size=0.1`, 16 outer iterations ×4 tasks ×2048 inner steps, 4 vector envs, balanced permutation cycles; это не Run #360 с epsilon 0.5.
- Policy checkpoint содержит 12 float32 tensors: actor и critic MLP (два слоя по 64), 10-action head и value head; observation dimension 25.

### 2. Сравнение исходных DAgger и frozen Reptile policy weights
Прямое сравнение `policy.pth` из immutable DAgger round-3 и Reptile frozen checkpoints, без SB3 переобучения:
- Actor relative L2 parameter delta по seed 101/202/303: 0.001523 / 0.001505 / 0.002151 (примерно 0.15–0.22%).
- Critic relative L2 delta: 0.022940 / 0.019744 / 0.027629 (примерно 1.97–2.76%).
- Полная policy relative L2 delta: 0.00848 / 0.00757 / 0.01086.
- Значит, Reptile outer loop изменил value representation заметнее, чем actor, сохранив большую часть управляющей policy. Это согласуется с fixed-state результатом: DAgger thirst contrast 0.346363 против Reptile frozen 0.343648 (разница −0.002716).

### 3. Сравнение Reptile frozen с post-adaptation PPO checkpoints
По 12 held-out adapted checkpoints:
- Actor relative L2 delta от frozen Reptile: 0.0073–0.0190.
- Critic relative L2 delta: 0.0325–0.0615.
- То есть PPO adaptation сдвигает critic существенно сильнее actor; actor всё же меняется в несколько раз больше, чем во время Reptile outer loop.
- В action head наблюдаются изменения как drink-row, так и movement rows; однозначно приписывать всю деградацию thirst-conditioned поведению нельзя.

### 4. Поведенческие изменения по четырём held-out task groups
На общей fixed-state bank из 192 состояний, с точными action masks, сопоставлены frozen Reptile и каждый adapted checkpoint:
- В целом thirst contrast: frozen 0.343648 → adapted 0.331849 (−0.011799).
- High-thirst legal drink probability: 0.645298 → 0.647119 (+0.001821).
- Low-thirst legal drink probability: 0.301650 → 0.315270 (+0.013619).
- Следовательно, падение contrast связано главным образом с ростом вероятности питья при низкой жажде, а не с общим исчезновением реакции на высокую жажду.
- Task 0: средняя paired survival delta −94.53 steps, но фактически весь эффект вызван seed101 (−283.6; seed202/303 0). Thirst contrast delta −0.01625.
- Task 1: survival delta −20.13, только seed202 −60.4; contrast delta −0.00873.
- Task 2 (thirst_rate 0.70, plant_count 110, toxicity_max 0.9): survival delta −101.37, seed101 −159.7 и seed303 −144.4, seed202 0; при этом thirst contrast не падает, а растёт на +0.00642.
- Task 3 с теми же high-need условиями: survival delta 0 на всех трёх seeds, но thirst contrast падает на −0.02863.
- Вывод: деградация survival не объясняется одним thirst-conditioning эффектом. Есть выраженная seed×task неоднородность; task 2 теряет survival без потери thirst contrast, task 3 теряет contrast без потери survival. Нужно искать также изменения movement/food choices, trajectory distribution и critic/advantage effects.
- В фиксированных probes адаптация сдвигает вероятности нескольких movement action IDs; направление этих сдвигов различается по held-out task. До привязки action IDs к геометрическим направлениям не делать более сильных утверждений.

### 5. Проверка optimizer reset
- Исходный код `train_maskable_reptile_v2.py` вызывает `clear_optimizer_state(reptile)` и `clear_optimizer_state(multitask)` перед adaptation.
- `clear_optimizer_state` очищает Adam state и возвращает число записей до очистки.
- В Run #357 `reptile_optimizer_state_entries_cleared=0` означает, что у загруженного Reptile checkpoint optimizer state уже пуст: финальный Reptile model создаётся заново и получает только meta policy parameters. Это не свидетельство пропущенного reset.
- Для multitask checkpoint до очистки было 12 optimizer-state entries. Гипотеза о переносе устаревших Adam moments из Reptile inner loop не подтверждается.

### 6. Следующий причинный диагностический эксперимент
Добавлен точный детерминированный replay Run #357, который:
- повторяет те же DAgger initializations, balanced task schedule, seeds, task seeds, 16×4×2048 PPO inner updates и Reptile outer updates;
- сравнивает hash каждого task-adapted policy и каждого outer meta-state с immutable Run #357 summary;
- фиксирует per-task actor/critic parameter deltas, drink action-head deltas и fixed-probe action-preference deltas до/после каждого task update;
- не сохраняет и не изменяет checkpoint files, не продвигает модели и не затрагивает Production/браузерную симуляцию.
- Новый скрипт: `experiments/embodied-agent/diagnose_maskable_reptile_dagger_inner_audit.py`.
- Script commit: `3a334532da1ac4159b56b03639e6e03390a371634989c04294b916b8f8bc13c4`.
- Workflow job marker: `[maskable-reptile-dagger-inner-audit]`; workflow commit: `03f932d393351fd9477e15005f88310bd2e6072a86193e98b54f854a2b59b6f2`.
- Run #363: ID `51561629300`, script-only commit, status in progress at time of record.
- Run #364: ID `51561679399`, workflow commit with diagnostic job, status in progress; Environment tests job `159358204619` in progress. На момент записи диагностический job ещё не был показан как начатый.
- Replay budget: 393,216 environment interactions total (131,072 per seed). Это in-memory PPO replay с optimizer/environment steps, но `checkpoints_saved=false`; это не read-only inference. Acceptance: causal task-level interpretation разрешена только если task hashes и meta hashes полностью совпадут с Run #357. При несовпадении replay считать недетерминированным/несопоставимым и не делать причинных выводов.

---

## Section 252 — 2026-12-24: episode-level evidence and paired trajectory audit

### 1. Episode-level re-analysis of immutable Run #357 report
- Source: verified Reptile artifact `17753145193`; all 12 held-out seed×task groups were checked by comparing frozen and 10,240-step adapted `episodes_detail` on their paired evaluation seeds.
- Survival changed in 12 episode pairs across 4/12 groups:
  - seed101/task0: episodes 5, 6, 9, 11, 15, 19;
  - seed101/task2: episodes 0, 12, 14, 15;
  - seed202/task1: episode 15;
  - seed303/task2: episode 0.
- Most concrete anomaly: seed303/task2/episode0 — frozen Reptile survived 3000 steps and consumed 151 water +150 food; adapted Reptile died of thirst at step 112 with zero water and zero food. The adapted action counts contained only movement IDs 0–7 and no eat (8) or drink (9).
- Other large matched regressions:
  - seed101/task0/episode9: frozen 3000 steps, 162 water/156 food; adapted 403 steps, 21 water/15 food.
  - seed101/task2/episode0: frozen 3000 steps, 217 water/183 food; adapted 1730 steps, 94 water/101 food.
  - seed202/task1/episode15: frozen 3000 steps, 122 water/115 food; adapted 1792 steps, 76 water/54 food, termination by hunger.
- These are paired source-report facts, not yet independently replay-verified. They suggest a trajectory/resource-acquisition failure mode that fixed-state action-preference tests alone do not reveal. Do not yet attribute it to a specific movement direction or PPO update.

### 2. New read-only paired trajectory diagnostic
- Script: `experiments/embodied-agent/diagnose_maskable_reptile_dagger_trajectory_audit.py`.
- Replays only episode pairs whose survival changed, using the exact deterministic `MaskablePPO.predict(..., action_masks=...)` evaluation path and the original evaluation seeds.
- Records per-step positions, needs, distances to water/plant, legal actions, chosen action, movement vector, reward and action-success signal; summarizes first eat/drink action, opportunities to drink, path revisits and terminal metrics.
- Replays frozen and adapted immutable checkpoints; no training or optimizer steps, no checkpoint writes/modifications, no promotions and no Production/browser-simulation changes.
- Script commit: `76931a80f36b9cef69cd19abd9b8f3125ef8630c616cf557ffe28a462d22074a`.
- Workflow job marker: `[maskable-reptile-dagger-trajectory-audit]`; workflow commit: `d9a3d029f8c7bc098b1b26d2a2420fc59734c224df4c188d911ad9e8414e25ce`.
- Run #365: ID `51562227096`, script-only commit; workflow completed SUCCESS (environment-tests only because trajectory job was added in the next commit).
- Run #366: ID `51562256048`, workflow commit with trajectory job; status in progress at time of record, Environment tests job still in progress.
- Exactness gate: only interpret the trajectories if each frozen/adapted episode replay reproduces the source episode metrics and action counts. If replay does not match, investigate evaluation nondeterminism before causal claims.

### 3. Other diagnostic workflow state
- Run #364: ID `51561679399`, exact task-level DAgger-initialized Reptile replay workflow commit; environment-tests completed SUCCESS. The run remained in progress at the time of this record; the wrapper exposes only the first page of jobs, so the appended diagnostic job's final state was not yet confirmed.
- Run #363: ID `51561629300`, script-only commit; completed SUCCESS (environment-tests only; diagnostic job had not yet been added to that commit).
- Run #366 and #364 remain pending for artifact-backed analysis. No scientific acceptance or checkpoint promotion has occurred.

---

## Section 253 — 2026-12-24: статус диагностических workflow после Section 252
- Run #364 / ID `51561679399`: workflow всё ещё `in_progress`; Environment tests job завершён SUCCESS. Artifact list пока пуст. Это точный task-level replay (393,216 PPO/environment interactions in-memory, no checkpoints saved).
- Run #366 / ID `51562256048`: workflow всё ещё `in_progress`; Environment tests job завершён SUCCESS. Artifact list пока пуст. Это paired trajectory inference replay для 12 survival-changing episode pairs.
- Оба workflow не завершены; научные выводы по ним не добавлять до получения artifacts и проверки hash/episode replay gates.
- Последний подтверждённый код/workflow остаётся только в `feature/core-evolution`; Main, Production и браузерная симуляция не изменялись. Checkpoint promotion не выполнялся.

---

## Section 254 — 2026-12-24: точное воспроизведение Run #357 и проверка парных траекторий завершены

### 1. Run #364 — exact inner-loop replay
- Workflow run #364: ID `51561679399`, completed SUCCESS.
- Artifact ID `17758675711`, GitHub SHA-256 `419e728e08ae9fbdf008b1758c83c63eac5e27027337a61ee8deaf090609ec7a`; локальный SHA-256 совпал, ZIP integrity test passed.
- Точный replay Run #357: 16 outer iterations ×4 tasks ×2048 PPO inner steps, 4 envs, seeds 101/202/303, всего 393,216 environment interactions.
- **Все хеши совпали:** 192/192 task-adapted policy hashes и 48/48 outer meta-policy hashes. Все 3 seed replay exact. Это подтверждает, что воспроизведены те же inner PPO updates и Reptile outer states; task-level telemetry можно сопоставлять с Run #357.
- По 192 task updates среднее относительное изменение actor L2 = 0.003978 (0.398%), critic L2 = 0.017787 (1.779%). Среднее изменение fixed-probe thirst contrast близко к нулю: −0.000119, но есть task-specific отрицательные вклады.
- Самые отрицательные средние thirst-contrast изменения (по 6 посещениям каждой task index, три seeds × два визита):
  - task 22: −0.003246; high-thirst drink P +0.000939, low-thirst +0.004184; actor delta 0.006649, critic 0.029785.
  - task 29: −0.002624; high +0.000155, low +0.002779.
  - task 30: −0.002424; high +0.000129, low +0.002553.
  - task 23: −0.002525; high +0.000233, low +0.002758.
  - task 5: −0.001913; task 7: −0.001755.
- Негативные thirst-contrast task updates чаще увеличивают low-thirst drink probability, а не уменьшают high-thirst response. Эффекты малы и не складываются однонаправленно: суммарный mean по всем 192 updates почти нулевой. Это не доказывает, что какой-то конкретный meta-training task вызвал held-out regression.
- Вывод: Reptile inner/outer training pipeline Run #357 полностью воспроизводим; крупное поведенческое ухудшение не объясняется единичным ошибочным/недетерминированным training replay. Требуется исследовать held-out PPO adaptation и траекторный argmax.

### 2. Run #366 — exact paired trajectory replay
- Workflow run #366: ID `51562256048`, completed SUCCESS.
- Artifact ID `17758641276`, GitHub SHA-256 `b6f63cdcac7f91143c575c32f93926b1cb63d94be7da595b7d0de5f5dd1122d9`; локальный SHA-256 совпал, ZIP integrity test passed.
- Все 12 paired episode replays (frozen + adapted) точно совпали с immutable Run #357 episode metrics, termination reason и action counts: 12/12 matched; report `all_episode_replays_match_source=true`.
- Самый тяжёлый случай seed303 / held-out task2 / evaluation seed 2003040:
  - frozen: 3000 steps, 151 water, 150 food;
  - adapted: 112 steps, thirst termination, 0 water, 0 food.
  - Первое расхождение action sequence — step 14: frozen выбрал action 6, adapted action 3 на одном и том же состоянии.
  - Frozen позднее достигал позиции [7,25], Manhattan distance 1 от ближайшей water cell [7,24], после чего питьё становилось допустимым.
  - Adapted после раннего отклонения застрял в двухпозиционном цикле [6,26] ↔ [7,27] на большей части оставшейся траектории; ближайшая вода оставалась на расстоянии 2–3. Он ни разу не получил legal drink action, поэтому отсутствие питья — не отказ выбрать action 9, а неспособность добраться до соседней клетки воды.
- Environment v2 подтверждает: `can_drink = (water_distance <= 1)`; питьё маскируется как незаконное, пока агент не достигнет соседней клетки. Движение в шесть клеток самого водоёма запрещено.
- Это подтверждённый failure mode: небольшое изменение actor decision на общей траектории может направить deterministic argmax в локальный цикл около препятствия-водоёма, и затем агент не получает возможности пить. Это объясняет конкретный тяжёлый эпизод, но не автоматически все 12 regressions.
- В 12 парах первое action divergence происходило между шагами 0 и 20; во всех случаях состояние до первого расхождения было общим. Это делает cross-policy evaluation на одинаковых состояниях следующим корректным диагностическим шагом.

### 3. Следующие read-only эксперименты
- Добавлен `diagnose_maskable_reptile_dagger_cross_policy_audit.py`: на каждом состоянии из 12 подтверждённых траекторий вычисляет frozen и adapted action distributions на одном и том же observation/action mask; измеряет argmax, margins, вероятности, выбор движения относительно воды/еды и разницу policy preference vs state occupancy.
- Script commit: `c000d9ab4d9a3d5cfaaf31cb4aab55fb830be97b57e0dd02500af047ccaa512e`.
- Workflow commit: `32f4e18d8e1b9f28ab0374cc1cfea1060342ffd0a33b0a5ebbc41953ed108d57`; Run #368 ID `51564817261`, queued/in progress at record time; artifact ещё не опубликован.
- Добавлен `diagnose_maskable_reptile_dagger_stochastic_audit.py`: matched frozen/adapted deterministic vs stochastic inference, 3 training seeds ×4 held-out tasks ×8 common evaluation seeds = 96 matched groups / 384 episodes. No training or optimizer steps.
- Script commit: `799ba5c4fb9be81f9dab12b850ae5a3e58265cca1dfc829f2fbe8ea628c513de`.
- Workflow commit: `ebd90a290bd9997ec0c24f4fd3187a22c2f1db263b8b71660e9d1b92fa4f50e3`; Run #370 ID `51564955265`, environment-tests in progress at record time; artifact ещё не опубликован.
- Ни один checkpoint не изменён/не сохранён/не promoted. Production и browser simulation не менялись.

---

## Section 255 — 2026-12-24: локализация нестабильности по adaptation budget

### 1. Повторный разбор исходного Run #357 summary по всем 240 paired evaluation episodes
- Использован immutable Reptile artifact `17753145193`; ZIP ранее прошёл SHA-256 и ZIP integrity checks.
- Для каждого из 3 training seeds ×4 held-out tasks ×20 evaluation seeds сопоставлены frozen и adapted survival на бюджетах 1024, 5120, 10240.
- 1024: 5/240 episode outcomes изменились; 3 хуже / 2 лучше; mean paired survival delta −21.654; 1 catastrophic regression (<500 steps против frozen 3000): seed303/task2/eval 2003040 → 180 steps.
- 5120: 15/240 изменились; 14 хуже / 1 лучше; mean delta −119.150; 5 catastrophic regressions:
  - seed202/task0/eval1902011 → 198 steps;
  - seed303/task2/eval2003043 →112;
  - eval2003048 →157;
  - eval2003051 →116;
  - eval2003054 →110.
- 10240: 12/240 изменились; 10 хуже /2 лучше; mean delta −54.008; 2 catastrophic regressions:
  - seed101/task0/eval1801009 →403;
  - seed303/task2/eval2003040 →112.
- Важный факт: для seed303/task2/eval2003040 одна и та же frozen baseline 3000 steps, а адаптированные checkpoint versions дают 180 steps при 1024, 3000 при 5120 и 112 при 10240. Для других eval seeds catastrophic loops появляются на 5120 и исчезают на 10240.
- Следовательно, regression не является монотонным «чем больше PPO updates, тем хуже». Малые изменения checkpoint способны включать/выключать детерминированные локальные циклы на конкретных траекториях. Нужно исследовать action distribution/argmax margin и stochastic robustness, а не только mean survival.
- Эти counts — exploratory episode-level breakdown по тем же 240 evaluation seeds, а не независимая статистическая репликация.

### 2. Run #368 — matched-state cross-policy audit
- Script commit `c000d9ab4d9a3d5cfaaf31cb4aab55fb830be97b57e0dd02500af047ccaa512e`.
- Workflow commit `32f4e18d8e1b9f28ab0374cc1cfea1060342ffd0a33b0a5ebbc41953ed108d57`; run ID `51564817261`.
- Цель: оценить frozen и adapted distributions на каждом идентичном observation/action-mask из 12 source-verified trajectory pairs; измерить action probabilities, top-1 margin, action preference и направление движения относительно ближайшей воды/еды.
- Environment tests SUCCESS; cross-policy artifact ещё не опубликован на момент записи; workflow оставался in progress.

### 3. Run #370 — deterministic vs stochastic inference audit
- Script commit `799ba5c4fb9be81f9dab12b850ae5a3e58265cca1dfc829f2fbe8ea628c513de`.
- Workflow commit `ebd90a290bd9997ec0c24f4fd3187a22c2f1db263b8b71660e9d1b92fa4f50e3`; run ID `51564955265`.
- 3 training seeds ×4 held-out tasks ×8 common evaluation seeds =96 matched groups; в каждом группе frozen/adapted сравниваются в deterministic и stochastic masked inference (384 episodes).
- Только inference/environment steps; no training, optimizer steps, checkpoint writes, promotions or Production changes.
- На момент записи Environment tests ещё выполнялись; artifact не опубликован.

---

## Section 256 — 2026-12-24: matched-state cross-policy audit выявил изменение navigation preference

### 1. Run #368 завершён
- Workflow run #368: ID `51564817261`, completed SUCCESS.
- Artifact ID `17759881724`, GitHub SHA-256 `09bf48aff43dfdc2036ed27cf0486d193a04060884c5d062b734960517d95875`; локальный SHA-256 совпал, ZIP integrity test passed.
- В отчёте 12 paired episodes; все frozen/adapted replays совпали с source metrics, termination reason и action counts: `all_replays_match_source=true`.
- На каждом состоянии из обоих trajectory traces вычислены distributions обеих политик с одинаковыми observations и action masks. Это отделяет policy preference от различий occupancy/state distribution.

### 2. Aggregate matched-state findings
- На 34,433 состояниях frozen trajectories argmax frozen/adapted различался в 18.31% состояний; mean total-variation distance между distributions 0.1627.
- На 21,471 состояниях adapted trajectories argmax различался в 19.20%; mean total-variation distance 0.1633.
- На adapted trajectories mean fraction состояний, где argmax движения сокращает Manhattan distance до ближайшей water cell:
  - frozen policy на тех же состояниях: 0.419;
  - adapted policy: 0.285.
- Для held-out task2 (5 changed episode pairs) этот показатель: frozen 0.447 против adapted 0.251; для единственного task1 pair: 0.332 против 0.247.
- Mean P(DRINK) на adapted trajectories не исчезает (frozen 0.0447, adapted 0.0524), но в критических состояниях питьё не legal, пока агент не подойдёт к воде. Поэтому главное различие находится в movement/action selection, не в вероятности самого drink action.
- Это cross-evaluation observational evidence по выбранным 12 regression episodes, не population-wide causal estimate.

### 3. Подробный severe episode seed303/task2/eval2003040
- На общем состоянии перед step14:
  - frozen distribution: P(action6)=0.380, P(action3)=0.077 → argmax action6;
  - adapted distribution: P(action3)=0.289, P(action6)=0.275 → argmax action3.
- Малое смещение distribution меняет deterministic argmax. После этого adapted policy входит в цикл:
  - [6,26] → [7,27] → [6,26] → [7,27] …
  - в этих позициях ближайшая вода остаётся на Manhattan distance 3;
  - питьё недоступно, поскольку v2 требует distance ≤1.
- На тех же adapted trajectory states frozen policy сокращала water distance argmax-действием в 50.0% movement decisions, adapted policy — только в 10.7%.
- Средний argmax margin на этом коротком adapted trajectory: frozen 0.281, adapted 0.242; в некоторых циклических состояниях top probabilities практически равны, что делает deterministic argmax чувствительным к небольшим параметрическим сдвигам.
- Вывод для данного эпизода: PPO adaptation сдвинула movement logits достаточно, чтобы поменять локальный greedy маршрут и вызвать deterministic limit cycle вокруг water obstacle. Это сильнее и точнее, чем гипотеза «агент забыл пить».

### 4. Следующий шаг
- Дождаться Run #370 deterministic/stochastic matched inference. Он проверит, является ли failure специфичным для deterministic argmax или сохраняется при выборке из той же masked policy distribution.
- Если stochastic inference существенно снижает catastrophic loop rate, это подтвердит узкую причину — brittle argmax/navigation — но не будет считаться исправлением модели или доказательством улучшения generalization.
- Следующая training ablation должна сравнивать frozen/adapted на navigation-specific metric и catastrophic loop rate, с заранее зафиксированным acceptance gate; не менять reward/environment до этого.
- Checkpoints immutable; no promotion, Production or browser-simulation changes.

---

## Section 257 — 2026-12-24: следующий диагностический пакет — inference robustness и actor/critic causal controls

### 1. Run #368 завершён
- Workflow #368 / ID `51564817261`: completed SUCCESS; artifact #17759881724 SHA-256 `09bf48aff43dfdc2036ed27cf0486d193a04060884c5d062b734960517d95875`.
- Local ZIP SHA matched GitHub digest; ZIP integrity passed; all 12 vanilla replay pairs reproduced source metrics exactly.
- Подтверждённое изменение water-navigation argmax на adapted trajectories: по 21,471 states frozen policy на тех же состояниях выбирала движение, уменьшающее расстояние до воды, в 41.9% случаев; adapted policy — в 28.5%. На пяти task2 regression episodes: 44.7% vs 25.1%.
- На severe seed303/task2/eval2003040: first divergence step14; frozen P(action6)=0.380, adapted P(action3)=0.289 и P(action6)=0.275. Adapted затем выбирает двухпозиционный цикл. Это локальная action-distribution причина, а не недоступность питья по маске.
- Важно: cross-policy sample состоит только из 12 уже обнаруженных regression episodes; не экстраполировать проценты на всю популяцию состояний.

### 2. Run #370 — deterministic vs stochastic inference
- Script commit `799ba5c4fb9be81f9dab12b850ae5a3e58265cca1dfc829f2fbe8ea628c513de`.
- Workflow commit `ebd90a290bd9997ec0c24f4fd3187a22c2f1db263b8b71660e9d1b92fa4f50e3`; run ID `51564955265`.
- Environment tests завершились SUCCESS; основной matched inference job всё ещё выполняется, artifact не опубликован на момент записи.
- Сравнение: frozen/adapted × deterministic/stochastic, 96 matched groups / 384 episodes.

### 3. Run #374 — actor-only vs critic-only adaptation controls
- Script final commit `966394feccbe5b701280a6be76732ddee675a772e66d09dbf6874a319bc51e6b`.
- Workflow commit `3155a95d0bd9861e1bd251ec44fa1e96b78fc1cfb1cd103d5221679f3d33d6cb`; run ID `51565870749`.
- Сравнивает на тех же 12 seed×held-out-task groups:
  - actor-only PPO: critic parameters frozen;
  - critic-only PPO: actor parameters frozen;
  - frozen и full-PPO source outcomes из Run #357.
- Повторяет исходные adaptation seeds, budget stages 1024/5120/10240, optimizer reset, 4 envs и 20 evaluation seeds.
- Инварианты проверяются hashes: critic обязан остаться неизменным при actor-only; actor — при critic-only.
- 2 control variants ×12 groups ×10,240 steps =245,760 training environment interactions total. In-memory only; checkpoints not saved or modified.
- Environment tests completed SUCCESS; control job ещё выполняется, artifact не опубликован.

### 4. Run #376 — minimal cycle escape inference control
- Script commit `e7392b900bfb94cba14f6394fb1cf2da686530bf54fe7d1e97cc112093e703b0`.
- Workflow commit `bd2b6dcbf7c70c82b883b39d52bbecffbc8ab5b4bb35d4b827116f167ab4c87a`; run ID `51566209706`.
- Inference-only test: после паттерна A→B→A временно исключить немедленный возврат в B, если есть другая legal action; compare vanilla vs cycle escape на всех 12 confirmed regression episodes.
- Это диагностический control, не изменение модели/environment и не production fix. Проверяется, можно ли устранить локальные циклы без переобучения.
- Workflow in progress at record time; artifact pending.

### 5. Research interpretation
- Главная рабочая гипотеза уточнена: held-out PPO adaptation может создавать brittle movement argmax в состояниях около water obstacles; маленькие сдвиги logits меняют greedy route и иногда образуют короткий цикл.
- Следующие решения зависят от результатов #370/#374/#376. Пока не менять environment observations/reward, не запускать большой hyperparameter sweep, не продвигать checkpoint.
- Main, Production, browser simulation and immutable source artifacts remain untouched.

---

## Section 258 — 2026-12-24: Run #370 подтвердил deterministic-argmax fragility

### 1. Workflow и artifact
- Run #370 / ID `51564955265`: completed SUCCESS.
- Artifact ID `17760710013`, size 28,422 bytes, GitHub SHA-256 `9b27faa55a4b97e1dda95a9e22bb0df455bca43c84be6b7a38ebff7c36be23aa`; local SHA-256 matched; ZIP integrity test passed.
- 96 matched groups: 3 training seeds ×4 held-out tasks ×8 new fixed evaluation seeds; each group evaluates frozen and adapted checkpoints in deterministic and stochastic masked inference.
- No training/optimizer steps, no checkpoint writes/modifications, no promotions.

### 2. Deterministic results
- Frozen mean survival: 2972.32; adapted: 2889.66; paired adapted-minus-frozen mean −82.67 (SD 547.75; min −2844; max +2508).
- 5/96 groups worse, 1/96 better, 90/96 equal.
- Deterministic task0 mean paired delta −379.92, with 4 worse groups; task1 +49.25 (1 better/1 worse); tasks2 and3 had no survival changes on this new 8-seed sample.
- The sample contains fresh eval seeds, so these numbers complement but do not replace the 240-episode Run #357 source analysis.

### 3. Stochastic results
- All 96 frozen episodes and all 96 adapted episodes reached 3000-step max_steps; no hunger/thirst deaths.
- Paired survival delta exactly 0 in all 96 groups; catastrophic regressions: 0.
- Adapted-minus-frozen water intake mean +75.90 units (SD 118.45); food intake mean −4.23 (SD 23.60).
- Same fixed torch sampling seed was applied to frozen/adapted within each episode group; environment/evaluation seed was identical.
- Interpretation: the observed catastrophic survival failures are strongly associated with deterministic argmax inference. Sampling from the same masked policy distributions broke the brittle greedy trajectories in this 96-group test. This does not prove stochastic inference is universally superior or that the underlying learned policy has been fixed; it trades deterministic repeatability for controlled stochasticity and needs broader validation.
- Strongest immediate engineering direction: retain immutable model checkpoints and test a narrowly bounded stochastic/anti-cycle inference wrapper on independent seeds before considering any product/runtime change.

### 4. Pending controls
- Run #374 actor-only vs critic-only adaptation: still in progress at record time; artifact pending.
- Run #376 two-cycle escape inference control: still in progress at record time; artifact pending.
- Main, Production, browser simulation and immutable source checkpoints remain unchanged.

---

## Section 259 — 2026-12-24: exact-seed stochastic regression check queued

- Added `diagnose_maskable_reptile_dagger_regression_stochastic_audit.py` to re-run all 12 original Run #357 regression episode seeds under deterministic and stochastic masked inference.
- Unlike Run #370's 96 fresh matched groups, this diagnostic directly tests the original episode seeds that produced source-verified survival changes. Deterministic runs must reproduce the source episode metrics/action counts before stochastic comparisons are interpreted.
- Script commit: `896ad0b76647003577f4931cc53bd68f3376ea674c9285a525859b2bdb15a982`.
- Workflow commit: `6396bc5e8c5d26233b96a29389dfe2afd5e36192d41fc12516940d64e160a8db`; Run #378 ID `51566760252`, queued/in progress at record time; environment tests were still running, artifact pending.
- Run #374 actor-only/critic-only adaptation and Run #376 two-cycle escape inference remain in progress; no artifacts yet.
- No checkpoint, model, environment, Main, Production or browser-simulation changes.

---

## Section 260 — 2026-12-24: двухпозиционный anti-cycle inference control спас все 10 regression episodes

### 1. Run #376 завершён
- Workflow #376 / ID `51566209706`: completed SUCCESS.
- Artifact ID `17759842529`, size 7,735 bytes, GitHub SHA-256 `e2a81025548f9df4fc11c785a4e6082fa6300265169728577c1b68fd5c0d7ff0`; local SHA-256 matched; ZIP integrity passed.
- 12 regression pairs replayed; all vanilla frozen/adapted replays matched source exactly.
- Rule: after observed position sequence A→B→A, if current deterministic argmax would return to B, select the next-highest-probability legal action that does not return immediately to B (unless a legal eat/drink action ranks higher).

### 2. Result on the 12 known regression episodes
- Все 10 adapted episodes, где source PPO adaptation снизила survival ниже 3000, cycle escape поднял обратно до 3000 steps.
- Оба adapted episodes, которые уже имели 3000, остались на 3000.
- Включая два catastrophic cases:
  - seed101/task0/eval1801009: 403 → 3000;
  - seed303/task2/eval2003040: 112 → 3000.
- В severe seed303/task2 episode cycle rule made 8 action overrides after detecting repeated A↔B pattern; the agent escaped the local cycle and reached survival cap.
- No training/optimizer steps, no checkpoint writes/modifications, no promotions. Это inference-only intervention, не изменение learned weights.

### 3. Interpretation and limits
- Это сильное подтверждение, что короткий deterministic backtracking cycle является непосредственным механизмом catastrophic failures в известных regression episodes.
- Однако 12 episodes были выбраны именно потому, что в них уже наблюдалась regression; нельзя считать 10/10 rescue оценкой общей эффективности.
- Возможны побочные эффекты на обычных траекториях и более сложных маршрутах. Поэтому правило не принимается как production fix до полной проверки на всех 240 исходных held-out evaluation seeds и независимых новых seeds.

### 4. Следующий validation
- Добавлен full 240-episode audit `diagnose_maskable_reptile_dagger_cycle_escape_full_audit.py`, применяющий тот же rule к каждому исходному Run #357 adapted checkpoint на всех 20 held-out evaluation seeds для каждого seed×task group.
- Script commit: `d2de6247d89fa80ac0f5c0a6020d5c22e4873e4284e417e529d3ba2130928677`.
- Workflow commit: `6a8f7909638a4666a4d20b1374ebd863ae4da048976e56de4d177257a8255b30`; Run #380 ID `51566998580`, queued/in progress at record time.
- Run #374 actor-only/critic-only training control still in progress; Run #378 exact-seed stochastic regression check still in progress. No artifact yet.

---

## Section 261 — 2026-12-24: PPO actor/critic causal controls, exact-seed stochastic rescue и полный 240-episode anti-cycle audit

### 1. Run #374 — actor-only vs critic-only adaptation controls

- Workflow run #374 / ID `51565870749`: completed SUCCESS.
- Artifact ID `17761770735`; expected GitHub SHA-256 `ffae942cf512aa8ddbcc1dbc64a58ad7585d33c09ee918c5e5a629116231afc9`.
- Local ZIP SHA-256 совпал с GitHub digest; ZIP integrity test passed. Внутри один JSON `maskable_reptile_dagger_actor_critic_control.json`.
- Источник immutable checkpoints: Run #357 artifact `17753145193`.
- 3 training seeds ×4 held-out tasks =12 groups; 20 paired evaluation episodes/group; adaptation budget 10,240 steps/control/group; 245,760 training environment interactions total.
- Все 12 actor-only и все 12 critic-only controls завершили ровно 10,240 actual training steps.
- Проверены parameter hash invariants:
  - actor-only: actor изменён во всех 12 groups; critic hash неизменен во всех 12; mean actor relative L2 delta 0.012810, critic delta 0.
  - critic-only: critic изменён во всех 12; actor hash неизменен во всех 12; mean critic relative L2 delta 0.079731, actor delta 0.
- Aggregate actor-only vs frozen:
  - mean group survival delta −200.6625 steps; population SD 452.2309;
  - 1 positive /4 negative /7 equal groups;
  - 11 catastrophic episodes (<500 survival steps);
  - task0 mean group delta −472.1333 (8 catastrophic episodes); task2 −295.9333 (3 catastrophic); task1 0; task3 −34.5833.
- Aggregate critic-only vs frozen:
  - survival delta exactly 0 in all 12 groups /240 episodes;
  - 0 catastrophic episodes;
  - episode-level survival outcomes and food/water metrics were identical to frozen baseline.
- Interpretation: in this ablation, changing actor parameters is sufficient to produce the harmful navigation/survival regressions; critic-only adaptation, with actor weights hash-identical, does not alter policy behavior. Actor-only adaptation is not a remedy and appears worse than the source full-PPO adaptation on aggregate. This is a causal component control, not proof that all PPO regressions arise only from actor updates.
- Report flags: training/optimizer/environment steps performed; checkpoints were not saved or modified; no model promotion; Production/browser simulation unchanged.

### 2. Run #378 — exact-seed stochastic inference check

- Workflow run #378 / ID `51566760252`: completed SUCCESS.
- Artifact ID `17759793057`; expected GitHub SHA-256 `59cf50fb47f3383864797eef7d39629d66ebbd17b3281070269af55d9d6f18d1`.
- Local ZIP SHA-256 совпал с GitHub digest; ZIP integrity test passed.
- All 12 deterministic frozen/adapted replays matched the original Run #357 source metrics exactly (`all_deterministic_replays_match_source=true`).
- On the same 12 exact source regression seeds:
  - adapted deterministic mean survival 1,789.25; 10/12 below 3,000; minimum 112;
  - adapted stochastic mean survival 3,000; 0/12 below 3,000; 0 catastrophic;
  - frozen deterministic mean 2,869.42; 3/12 below 3,000;
  - frozen stochastic 3,000 in all 12.
- All 10 adapted deterministic regressions reached 3,000 under stochastic masked action sampling, including seed303/task2/eval2003040 (112 → 3,000; water intake 0 →135).
- This confirms stochastic sampling rescues the exact known failures as well as the separate 96-group fresh-seed sample from Run #370. It remains inference-level evidence; it does not repair or change learned weights and is not yet a production decision.
- Inference/environment steps performed; no training/optimizer steps, checkpoint saves/modifications, promotions or Production/browser-simulation changes.

### 3. Run #380 — full 240-episode two-cycle escape validation

- Workflow run #380 / ID `51566998580`: completed SUCCESS.
- Artifact ID `17761397192`; expected GitHub SHA-256 `5a6ddcd8667d915af50fb2a1458244c3171ae47975131543ddd947ebf38fb696`.
- Local ZIP SHA-256 совпал с GitHub digest; ZIP integrity test passed.
- All 240 original held-out evaluation episodes replayed against Run #357 adapted checkpoints.
- Source adapted survival mean 2,939.4625 (min 112); cycle-escape survival 3,000 in all 240.
- Paired outcomes vs source adapted: 10 better, 230 equal, 0 worse; mean paired delta +60.5375 steps.
- Both source catastrophic regressions (<500 with frozen baseline at 3,000) were rescued; cycle-escape catastrophic count 0.
- Per task (60 episodes each): task0 +116.383 mean delta (5 better/55 equal); task1 +20.133 (1/59); task2 +105.633 (4/56); task3 0 (0/60); no worse episodes in any task.
- Mean cycle detections 42.333 per episode; mean action overrides 24.679. The guard often detects repeats but changes the selected action only when the rule's conditions require it.
- Interpretation: on the complete original 240-episode held-out bank, the anti-cycle rule had no survival regressions and restored every episode to the 3,000-step cap. This is strong validation on the original evaluation bank, but it is not an independent-seed replication; the next step is a separate fresh-seed comparison against both stochastic and greedy inference.
- Inference/environment steps performed; no training/optimizer steps, checkpoint saves/modifications, promotions or Production/browser-simulation changes.

### 4. Next independent-seed audit launched

- Added `diagnose_maskable_reptile_dagger_cycle_escape_independent_audit.py`; commit `680b7d7296a0089ce4fd88f448b051a4ac6c3deca614cf961ac2f8d00aa829a1`.
- Added workflow job `maskable-reptile-dagger-cycle-independent`; workflow commit `f7087b97e4704eced0dda2f55ddf6d9d149ada953476d1f127b4e88fd20c0b1f`.
- Run #382 ID `51570661141` is the audit workflow run; Run #381 ID `51570633037` is the preceding script-commit environment-test run. Both were in progress at the time of this record.
- Planned 240 independent evaluation episodes (3 training seeds ×4 held-out tasks ×20 new evaluation seeds, seed base 9,100,000), each evaluated using the same immutable adapted checkpoint under three inference modes: greedy argmax, categorical masked stochastic sampling, and two-cycle escape.
- This is inference-only: no model training, optimizer steps, checkpoint writes, promotions, Production or browser-simulation changes.
- Decision gate: do not introduce a runtime guard or promote any checkpoint until independent-seed outcomes and possible harms are inspected.

### 5. Research decision

- The combined evidence now localizes the known failure mechanism to actor-side deterministic action selection and brittle short movement cycles; stochastic masked inference and a simple anti-backtracking guard both rescue the known regression sets.
- The anti-cycle guard is a promising inference wrapper, not yet accepted as a general fix. The independent-seed comparison is the next required validation.
- Main, Production, browser simulation and immutable source checkpoints remain untouched.

---

## Section 262 — 2026-12-24: independent-seed audit workflow validation

- Run #381 / ID `51570633037`: Environment tests completed SUCCESS, including dependency installation, all unit tests, existing script compilation, self-repair write-guard validation and Gymnasium environment checks. This run was triggered by the script commit before the workflow job was added; all experiment jobs were correctly skipped.
- Run #382 / ID `51570661141`: Environment tests completed SUCCESS on the workflow commit; the dedicated independent-seed audit job started successfully.
- Audit job ID `159389297955`: checkout and Python setup completed; CPU dependency installation was in progress at the time of this record. Checkpoint download and 240-episode evaluation had not yet begun.
- No changes to Main, Production, browser simulation or source checkpoints. Await Run #382 artifact before making any inference-wrapper decision.

---

## Section 263 — 2026-12-24: independent-seed evaluation entered execution

- Rechecked Run #382 / ID `51570661141`.
- Environment-tests job completed SUCCESS. The dedicated independent-seed audit job completed checkout, Python setup, CPU dependency installation and immutable Run #357 checkpoint artifact download successfully.
- The 240-episode, three-mode evaluation (greedy, stochastic masked sampling, two-cycle escape) was actively running at the latest status check. No result artifact had been uploaded yet; therefore no independent-seed efficacy conclusion is recorded.
- Source checkpoints remain immutable. No training, optimizer steps, checkpoint saves/modifications, promotions, Main/Production or browser-simulation changes were performed by this audit.


---

## Section 264 — 2026-12-24: Run #382 independent-seed inference audit completed (240 new episodes)

### 1. Run and artifact integrity
- Run #382 / ID `51570661141`: completed SUCCESS; dedicated job `159389297955` completed all steps successfully, including the 240-episode evaluation and artifact upload.
- Audit commit: `f7087b97e4704eced0dda2f55ddf6d9d149ada953476d1f127b4e88fd20c0b1f`.
- Script: `experiments/embodied-agent/diagnose_maskable_reptile_dagger_cycle_escape_independent_audit.py`; blob SHA-256 Git object: `823677651ec38c9c2a1321450610a92e880edbaec515fdee0ed997a915c154f8`.
- Artifact ID `17761694616`; ZIP SHA-256 `c0cc3ff4702ccccb56a9a203c14101df5f1cb54c4cf1f3a76a73ae7c2624c15c`, exactly matching GitHub's published digest. ZIP integrity test passed. One JSON report, 269,539 bytes.
- 240 independent evaluation episodes: 3 source training seeds (101/202/303) ×4 held-out tasks ×20 new evaluation seeds; evaluation seed base 9,100,000. Each immutable Run #357 adapted checkpoint was tested under greedy argmax, categorical masked stochastic sampling and bounded two-cycle escape.

### 2. Aggregate survival results
- Greedy: mean survival 2935.8583; 9/240 episodes below 3000; 2 below 500; minimum 159.
- Stochastic masked sampling: mean 3000; 240/240 reached max_steps; 0 below 3000; 0 catastrophic; minimum 3000.
- Two-cycle escape: mean 2988.25; 239/240 reached max_steps; 1 below 3000 (one thirst death at 180); 1 catastrophic; minimum 180.
- Paired vs greedy: stochastic +64.1417 mean survival steps (9 better, 231 equal, 0 worse); cycle escape +52.3917 (8 better, 232 equal, 0 worse).
- Paired bootstrap percentile 95% interval for mean survival gain vs greedy: stochastic [+24.20, +113.13] steps; cycle escape [+18.39, +94.93] steps. Wilson 95% interval for failure rate: greedy 1.99%–6.97%; stochastic 0%–1.58%; cycle escape 0.074%–2.32%.
- Cluster-bootstrap sensitivity check (resampling the 12 training-seed × held-out-task groups, 50,000 replicates) gives 95% intervals: stochastic [+24.95, +108.30] steps; cycle escape [+13.59, +96.57] steps. These cluster-aware intervals preserve the positive mean-gain conclusion while accounting for within-group episode dependence.
- Stochastic masked sampling improved every greedy failure: all 9 greedy failures reached 3000. Cycle escape rescued 8/9; it did not rescue seed 202 / task 3 / evaluation seed 11123012 (180 steps, thirst death), although it detected 55 cycles and overrode 34 actions in that episode. Stochastic sampling reached 3000 on this exact same episode.
- By task, stochastic reached 3000 in all 60 episodes for each task. Cycle escape reached 3000 in tasks 0,1,2, but task3 retained the single 180-step failure. The failure is therefore not a general across-task collapse but a concrete counterexample to treating the current two-cycle guard as sufficient.

### 3. Interpretation and limits
- This independent-seed result strengthens the inference-level evidence for categorical masked stochastic action selection: 240/240 episodes reached the 3000-step cap, including all 9 episodes where greedy argmax died early.
- The current two-cycle escape rule is materially better than greedy on this bank but is not fully robust: one failure persisted despite repeated cycle detection and many overrides. It must not be described as a complete fix.
- The comparison is paired on identical checkpoint/task/evaluation seeds. Stochastic sampling uses a per-episode NumPy RNG seeded from the evaluation seed; this is reproducible for a fixed seed but is not deterministic argmax behavior.
- Sample limits: 240 episodes across 3 source training seeds and 4 held-out tasks; the observed zero-failure stochastic sample does not prove a zero population failure rate (Wilson upper 95% bound ~1.58%). The results are inference-only and do not change learned checkpoint weights.
- Audit flags explicitly confirm: `training_performed=false`, `optimizer_steps_performed=false`, `environment_steps_performed=true`, `checkpoints_saved=false`, `checkpoints_modified=false`, `models_promoted=false`, `production_or_browser_simulation_changed=false`.

### 4. Decision and next work
- Do not promote checkpoints or alter Main/Production/browser simulation.
- Do not accept the present two-cycle guard as the default safety wrapper; it failed one independent episode.
- Next validation: run a second, larger independent-seed bank (new seed range) comparing greedy, stochastic masked sampling and cycle escape, while capturing the full trace of the remaining cycle-escape failure. Inspect sampling-seed sensitivity and per-task/per-training-seed behavior before any runtime integration decision.
- Keep source Run #357 checkpoints immutable. All further work remains on `feature/core-evolution`.


---

## Section 265 — 2026-12-24: queued larger independent-seed replication after Run #382

- Based on Run #382, added a separate workflow job named maskable-reptile-dagger-cycle-independent-replication to .github/workflows/embodied-agent.yml.
- Workflow commit: 7804e88daf9105af699c97304c586baec7eab9d57780ae55628a18e8e2c7906c; workflow file blob SHA: 5ca66fd0035565ecc36e30a8e2b37ab13a9b8123559354ff09d2451a345eab73.
- New Run #383 / ID 51575698778, link: https://github.com/zubod/neuroverse/actions/runs/51575698778
- Planned 480 fresh episodes (3 source training seeds ×4 held-out tasks ×40 new evaluation seeds), seed base 9,300,000; compare greedy argmax, categorical masked stochastic sampling and bounded two-cycle escape using the same immutable Run #357 adapted checkpoints.
- This is a second independent seed bank, separate from Run #382's seed base 9,100,000. No checkpoint training or modification is requested; the job is inference-only and uses a separate run artifact.
- At the latest check, Run #383 was queued; no experiment result exists yet. Do not treat queueing or eventual workflow SUCCESS as evidence of model efficacy.
- Main, Production, browser simulation and immutable Run #357 checkpoints remain unchanged.


---

## Section 266 — 2026-12-24: targeted trace audit queued for Run #382's remaining failure

- Added inference-only script: experiments/embodied-agent/diagnose_maskable_reptile_dagger_cycle_failure_trace.py.
- Script commit: 104e93b981672ef9f1245b329eda876ae20d513f460ed4a0504f515e6f609920.
- Added workflow job maskable-reptile-dagger-cycle-failure-trace; workflow commit: 519b8b5a384ecd880d757e573490e633117c02e7d67dfaff287359ed83018631.
- Script-commit Run #384 / ID 51575897571 completed SUCCESS; its Environment tests, unit tests, script compilation and Gymnasium checks all passed. It did not yet include the newly added trace job.
- Workflow commit: 519b8b5a384ecd880d757e573490e633117c02e7d67dfaff287359ed83018631. Targeted trace workflow Run #385 / ID 51575924115, link: https://github.com/zubod/neuroverse/actions/runs/51575924115.
- Target episode is the only Run #382 cycle-escape failure: source training seed 202, held-out task 3, evaluation seed 11123012. The trace compares greedy, stochastic, the exact current cycle-escape rule, and a cycle-triggered stochastic candidate-selection variant. It records per-step position, needs, water distance, legal mask, action probabilities and chosen action.
- At the latest check, Run #385 Environment tests completed SUCCESS and the dedicated trace job was setting up Python; no trace result is claimed yet.
- Inference-only; immutable Run #357 checkpoints, Main, Production and browser simulation remain unchanged.
- Read-only branch check: Main remains at b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6; all new experiment and journal commits remain isolated to feature/core-evolution.


---

## Section 267 — 2026-12-24: traced Run #382's remaining failure; sampled cycle escape rescued it

### 1. Run #385 trace artifact verified
- Run #385 / ID 51575924115: completed SUCCESS, including targeted replay and artifact upload.
- Artifact ID 17764940092; expected GitHub SHA-256 `8fd5b1dc58c5c4148ff957aec62ccdded01c25ada8ec04bf0ab6d8f1b89090e7`; local SHA-256 matched; ZIP integrity passed.
- Trace JSON size: 5,442,074 bytes. Source immutable Run #357 artifact 17753145193; no training/optimizer steps, checkpoint writes/modifications, promotions or Production/browser-simulation changes.
- Exact counterexample: training seed 202, held-out task 3, evaluation seed 11123012.

### 2. Mechanism identified
- Greedy argmax and the existing deterministic cycle-escape both died from thirst at step 180. Greedy visited 39 unique positions; current cycle escape visited 44, detected 55 cycles and overrode 34 actions, but still failed.
- The current guard's deterministic next-highest legal action repeatedly changed direction locally without reliably escaping the broader route trap. Near the end it continued alternating among positions around the water area while water distance remained 3–6; the legal drink action never became available.
- Stochastic masked sampling on the same checkpoint/task/episode seed reached 3000 steps, drank 127 times and visited 113 unique positions.
- A targeted cycle-triggered stochastic candidate-selection variant was tested on this exact episode: only when an A→B→A repeat was detected, it sampled from legal actions that did not immediately return to B, weighted by the policy probabilities. It reached 3000 steps, drank 156 times, visited 100 unique positions, with 60 cycle detections and 39 overrides.
- This is a targeted single-episode diagnostic, not yet a general performance claim. The result supports testing randomized escape choices rather than a fixed deterministic fallback ranking.

### 3. Sampled-escape validation launched
- Extended the independent-seed audit script with the fourth mode `cycle_escape_sample`; zero-probability candidate sets fall back to uniform sampling over allowed candidates.
- Final script commit: `fa654ee51da6e8a222a0c703979427ccd71516f9d35c23e38b259d55d0969993`.
- Workflow job added for 240 fresh episodes (3 source training seeds ×4 held-out tasks ×20 episodes), seed base 9,500,000, comparing greedy, stochastic, deterministic cycle escape and cycle-triggered stochastic escape.
- Workflow commit: `1c1bc5c2d08355f719efcc6daa765d6e02cb78efc8fe4c653694a7f3856173c3`.
- Run #388 / ID 51576601517: Environment tests completed SUCCESS; dedicated sampled-escape audit job ID 159408755112 was queued at the latest status check. No aggregate result exists yet.
- Separately, Run #383's 480-episode fresh-seed replication (seed base 9,300,000) was still running. All jobs use immutable Run #357 checkpoints and remain inference-only.


---

## Section 268 — 2026-12-24: parallel validation jobs active; branch isolation rechecked

- Run #383 / ID 51575698778: Environment tests completed SUCCESS; 480-episode fresh-seed three-mode evaluation is actively running. No result artifact yet.
- Run #388 / ID 51576601517: Environment tests completed SUCCESS; 240-episode four-mode sampled-escape evaluation is actively running. No result artifact yet.
- Script-only validation runs #386 and #387 both completed SUCCESS on Environment tests. Their commits were intermediate revisions of the sampled-escape diagnostic; the final sampled-escape run is #388.
- Run #385 targeted trace completed SUCCESS and its artifact/result are recorded in Section 267.
- Read-only branch check: Main remains unchanged at b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6. All new code, workflows, artifacts and journal updates remain on feature/core-evolution.
- No training or optimizer steps were performed by the active validation jobs; all use immutable Run #357 checkpoints. No checkpoint saves/modifications, promotions, Main/Production or browser-simulation changes.
- Next action when jobs finish: verify artifact digests and ZIP integrity, analyze paired episode outcomes by task and training seed, inspect worst cases and sampled-escape overrides, then record only verified findings. Do not promote or integrate a runtime inference wrapper without a separate evidence-based decision.


---

## Section 269 — 2026-12-24: Run #383 completed; 480-episode independent replication verified; sampled-escape runs #388/#389 active

### 1. Run #383 artifact and integrity
- Run #383 / ID 51575698778: completed SUCCESS. Dedicated job `Larger independent-seed inference replication (480 episodes)` / job ID 159405756425 completed successfully.
- Evaluation used immutable Run #357 adapted checkpoints, 3 source training seeds ×4 held-out tasks ×40 fresh evaluation episodes; seed base 9,300,000; 480 episodes total.
- Artifact ID 17765633426; GitHub digest `sha256:bb46e78626b85e387b1d728f0d478c7d4edebb785ad9e3a0a53ca8ea1c751824`. Downloaded ZIP local SHA-256 exactly matched; ZIP integrity passed. Archive contains `maskable_reptile_dagger_cycle_escape_independent.json` (535,991 bytes).
- Run head/workflow commit: `7804e88daf9105af699c97304c586baec7eab9d57780ae55628a18e8e2c7906c`.

### 2. Aggregate results (480 paired episodes)
- Greedy argmax: mean survival 2,937.3792; 17/480 below 3,000; 4 catastrophic (<500); minimum 147.
- Categorical masked stochastic sampling: 480/480 reached 3,000; mean 3,000; 0 failures and 0 catastrophic. Paired vs greedy: 17 better, 463 equal, 0 worse; mean gain +62.6208 steps; mean water intake 251.4729.
- Deterministic two-cycle escape: mean survival 2,980.1375; 7/480 below 3,000; 1 catastrophic (<500); minimum 367. Paired vs greedy: 13 better, 466 equal, 1 worse; mean gain +42.7583 steps. Mean 40.504 cycle detections and 23.440 action overrides per episode.
- Per-task stochastic sampling reached 3,000 in all 120 episodes for each of the four held-out tasks. Deterministic cycle escape retained failures: task0 2/120 below cap; task1 1/120 (the one catastrophic); task2 2/120; task3 2/120.
- Interpretation: this second fresh-seed bank independently reproduces the stochastic inference result across 480 episodes and shows the deterministic two-cycle rule is not robust: it leaves seven failures and is worse than greedy in one paired episode. Do not treat either result as proof of zero population failure or as a model-weight repair.

### 3. Experiment integrity and decision
- Report flags: `training_performed=false`, `optimizer_steps_performed=false`, `environment_steps_performed=true`, `checkpoints_saved=false`, `checkpoints_modified=false`, `models_promoted=false`, `production_or_browser_simulation_changed=false`.
- No checkpoint promotion, runtime integration, Main/Production or browser-simulation change. Immutable Run #357 checkpoints remain unchanged.

### 4. Runs #388 and #389 — same sampled-escape validation executing in parallel
- Run #388 / ID 51576601517 (workflow commit `1c1bc5c2d08355f719efcc6daa765d6e02cb78efc8fe4c653694a7f3856173c3`) and Run #389 / ID 51576619937 (script commit `fa654ee51da6e8a222a0c703979427ccd71516f9d35c23e38b259d55d0969993`) both contain the dedicated job `Independent cycle-triggered stochastic escape audit (240 episodes)`.
- At the latest check, job #388 ID 159408755112 and job #389 ID 159408706201 had completed setup, dependency installation and immutable Run #357 checkpoint download; both were executing the 240-episode four-mode comparison. Neither had uploaded an artifact; no result is claimed.
- Both compare greedy, stochastic, deterministic cycle escape and cycle-triggered stochastic escape (`cycle_escape_sample`) on fresh seeds, base 9,500,000. The sampled mode activates only after A→B→A detection, samples legal actions that do not immediately return to B weighted by policy probabilities, and uses uniform sampling if eligible weights sum to zero.
- These are duplicate parallel validations launched by the workflow update and the adjacent script commit. Keep both isolated; do not infer efficacy from their in-progress status. Verify their final artifacts/digests and compare reports before recording conclusions.

### 5. Branch isolation
- All work remains on `feature/core-evolution`. Main remains unchanged at `b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6`.
- No training/optimizer work, checkpoint saves/modifications, promotions, Production or browser-simulation changes in Runs #383, #388 or #389.

 
---

## Section 270 — 2026-12-24: Runs #388/#389 completed; sampled cycle escape did not match full stochastic inference

### 1. Completion and artifact integrity
- Run #388 / ID 51576601517: completed SUCCESS. Dedicated job ID 159408755112 completed the 240-episode four-mode comparison. Artifact ID 17767057151, size 18,147 bytes, GitHub digest and verified local SHA-256 both `25b2e49d878f45eef69c7705f6844fa290b7240ad5468134936c353268c309c4`; ZIP integrity test passed. JSON: `maskable_reptile_dagger_cycle_escape_independent.json`.
- Run #389 / ID 51576619937: completed SUCCESS. Dedicated job ID 159408706201 completed the same 240-episode comparison. Artifact ID 17767480717, size 18,154 bytes, GitHub digest and verified local SHA-256 both `ecb53d937a0e455401a98fe01f77271047d0ea3d02380cb09c275349614b07bd`; ZIP integrity test passed. Same JSON report name/schema.
- Both used immutable Run #357 adapted checkpoints, 3 training seeds ×4 held-out tasks ×20 fresh episodes (240 total), evaluation seed base 9,500,000. Source artifact ID 17753145193.

### 2. Aggregate results — each run, 240 paired episodes
- Greedy: mean survival 2,963.4625; 7/240 below 3,000; 1 catastrophic (<500); minimum 128.
- Categorical masked stochastic sampling: 240/240 reached 3,000; mean 3,000; 0 below cap; 0 catastrophic; paired vs greedy: 7 better, 233 equal, 0 worse; mean gain +36.5375 steps.
- Deterministic cycle escape: mean 2,990.0917; 2/240 below cap; 0 catastrophic; minimum 1,774; paired vs greedy: 6 better, 233 equal, 1 worse; mean gain +26.6292; mean 41.4083 cycle detections and 23.5625 overrides.
- Cycle-triggered stochastic escape (`cycle_escape_sample`): mean 2,995.7833; 1/240 below cap; 0 catastrophic; minimum 1,988; paired vs greedy: 7 better, 233 equal, 0 worse; mean gain +32.3208; mean 39.175 cycle detections and 25.9125 overrides in #388 (25.9167 in #389 due to one telemetry-level difference).
- The sole sampled-escape failure is identical in both reports: training seed303, task0, evaluation seed12530012; survival 1,988, thirst termination. Greedy on that same episode survived 985; plain stochastic reached 3,000. The two deterministic cycle-escape failures are also identical in both: seed202/task2/eval11522017 (1,774, hunger) and seed303/task0/eval12530012 (1,848, thirst).
- Per-task sampled-escape failures: task0 1/60; tasks1,2,3 0/60. Plain stochastic: 0/60 failures on every task.

### 3. Cross-run reproducibility qualification and script correction
- All 240 episode keys and all four modes' survival_steps matched exactly between #388 and #389; all survival outcomes, paired deltas, and failure identities are identical.
- Ancillary telemetry was not bitwise identical in one stochastic episode (seed303/task1/eval12531008: food/water/unique-position/water-distance counters differ) and one sampled-escape episode (seed303/task0/eval12530006: counters, cycle detections and override count differ). These differences did not alter survival. Record this as a reproducibility limitation to investigate before relying on movement/consumption counters as exact deterministic traces.
- Script comparison: #388 script blob SHA `4c229f612d2166dc21a415654f26d61206133e964adb0d95aaa22722e23dcf71`; #389 script blob SHA `ea96e63c8b6934265215d73bb51177525f884b7a51bba2ae87042d38259de1b0`. The only functional code difference is defensive handling when eligible sampled-action weights sum to zero: #388 normalizes directly; #389 explicitly falls back to a uniform distribution. #389 is the corrected final script revision. The successful #388 report shows that this edge case did not crash the tested episode set; the fallback remains a correctness safeguard for zero-mass candidate sets.

### 4. Decision
- Full categorical masked stochastic inference remains the strongest validated inference mode across this 240-episode bank: 240/240 reached the 3,000-step cap, versus 239/240 for cycle-triggered stochastic escape and 238/240 for deterministic cycle escape.
- Do not replace full stochastic inference with cycle-triggered sampling based on these results. The cycle-triggered method is better than greedy on this bank but strictly worse than plain stochastic; it does not eliminate the known failure.
- Together with Run #383 (480 fresh episodes, stochastic 480/480), the current inference evidence is 720/720 cap-reaching episodes for plain stochastic across these two independent seed banks. This is empirical evidence, not proof of zero population failure and not a model-weight improvement.
- No training or optimizer steps; environment evaluation only. Both reports confirm `checkpoints_saved=false`, `checkpoints_modified=false`, `models_promoted=false`, `production_or_browser_simulation_changed=false`.

### 5. Isolation
- Runs #388/#389 remain inference-only on immutable Run #357 checkpoints. No checkpoint promotion, runtime integration, Main/Production or browser-simulation change.
- Main remains unchanged at `b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6`; all experiment and journal work remains on `feature/core-evolution`.
- Next research step: inspect the two telemetry-level cross-run divergences and RNG/state determinism, then evaluate the plain stochastic policy over a further independent seed bank or a wider held-out task set. Do not claim cycle-triggered sampling is superior or promote any inference wrapper.


---

## Section 271 — 2026-12-24: IMPORTANT — закреплена исходная цель NEURO CORE и критерии развития агента

> **СТРАТЕГИЧЕСКИЙ ЯКОРЬ / НЕ СБИВАТЬСЯ С ОСНОВНОГО ПУТИ.**
> NEURO CORE создаётся не ради максимизации одного показателя выживания, не ради отдельной PPO-политики и не ради демонстрации успешных эпизодов. Конечная цель — автономный самообучающийся агент, способный осваивать постоянно расширяющийся и изменяющийся мир симуляции, накапливать знания и навыки, развивать собственные способы мышления и адаптироваться к новым условиям без ручного переписывания поведения под каждое нововведение.

### 1. Изначальная основная цель

Создать NEURO CORE как долгосрочную автономную обучающуюся систему, которая:
- самостоятельно воспринимает состояние симуляции и исследует доступный ей мир;
- обнаруживает неизвестные объекты, свойства, взаимодействия и изменения правил;
- формирует и проверяет гипотезы о причинах наблюдаемых явлений;
- осваивает новые навыки через собственные действия, эксперименты, последствия и обратную связь;
- строит и обновляет внутреннюю модель мира, позволяющую прогнозировать результаты действий и изменений условий;
- самостоятельно ставит цели и выбирает полезные задачи для исследования и обучения;
- планирует последовательности действий, оценивает риск и корректирует планы по фактическим результатам;
- сохраняет знания, переносит применимые навыки на новые задачи и улучшает собственные стратегии обучения;
- выявляет пробелы и ошибки в своих знаниях, выбирает способы их проверки и исправления;
- продолжает развиваться по мере расширения симуляции, а не становится бесполезным при появлении ранее неизвестной механики.

Будущая симуляция может существенно расширяться: новые и изменяемые законы физики в рамках мира, материалы, предметы и их свойства, инструменты, существа, ресурсы, взаимодействия, экологические и социальные системы и другие механики. Архитектура агента должна быть рассчитана на такое развитие заранее. Нельзя строить систему, которая работает только с закрытым заранее перечисленным набором ситуаций.

### 2. Основные обязательные способности агента

1. **Восприятие и обнаружение изменений:** замечать новые сущности, свойства, события, правила и отклонения от известных закономерностей.
2. **Исследование и активное обучение:** самостоятельно выбирать информативные и безопасные эксперименты, а не только выполнять заданные эпизоды.
3. **Построение модели мира:** представлять объекты, свойства, отношения, ограничения, причинно-следственные связи и степень неопределённости знаний.
4. **Гипотезы и проверка:** формулировать объяснения, прогнозировать результаты и проверять их в новых условиях.
5. **Планирование и принятие решений:** выбирать действия с учётом долгосрочных последствий, ресурсов, рисков и текущих целей.
6. **Обучение на опыте:** извлекать уроки из успехов и ошибок, обновлять навыки и проверять, действительно ли обновление улучшило поведение.
7. **Память и перенос знаний:** сохранять обобщённые знания и полезный опыт, применять их к ранее не встречавшимся задачам.
8. **Метаобучение / развитие способов обучения:** оценивать, чему агенту следует учиться, какие методы работают, где он ошибается и как эффективнее осваивать новое.
9. **Самооценка и калибровка:** различать известное, неизвестное и предположительное; не выдавать неподтверждённую гипотезу за установленный факт.
10. **Долгосрочная автономность:** самостоятельно формировать очередность задач, контролировать прогресс, восстанавливаться после ошибок и продолжать обучение в пределах заданных ограничений.

### 3. Жизненный цикл и индивидуальность

Сохраняется ранее принятое архитектурное решение: каждая жизнь — отдельный индивид со своей генетикой, личным опытом, навыками и возрастными этапами. После смерти агент не должен переселяться в уже существующего потомка. Он ожидает рождения нового потомка в допустимой ветви и начинает управлять только новым индивидом.

При этом необходимо архитектурно разделять:
- индивидуальную память и личный опыт конкретной жизни;
- наследуемые предрасположенности и генетические параметры;
- общие знания или культурно/системно передаваемые навыки, если такой механизм предусмотрен.

Нельзя незаметно смешивать личные воспоминания разных индивидов или подменять передачу знаний пересадкой одной непрерывной личности.

### 4. Роль существующих алгоритмов

PPO, DAgger, Reptile и другие алгоритмы — инструменты и экспериментальные компоненты, а не конечная цель проекта и не сама система мышления.

- Сильная DAgger round 3 frozen policy и маскированный стохастический выбор действий остаются текущей проверенной основой управления в исследованной среде.
- PPO может оставаться исполнительным/обучаемым механизмом выбора действий внутри более широкой архитектуры.
- Неудачные или регрессирующие эксперименты Reptile и адаптации PPO учитываются как ограничения конкретных проверенных вариантов, но не закрывают направление метаобучения навсегда.
- Высокая выживаемость в фиксированной среде сама по себе не доказывает исследовательское обучение, понимание причинности, перенос знаний или развитие мышления.
- Результаты inference-only запусков нельзя описывать как улучшение весов или как доказательство самообучения.

### 5. Новые критерии оценки прогресса — добавить к действующему плану

Начиная с последующих исследований, постепенно вводить отдельные тесты и метрики по следующим направлениям:

- **Novelty / обнаружение новизны:** обнаруживает ли агент неизвестные объекты, свойства, правила и изменения среды.
- **Autonomous exploration:** выбирает ли он собственные информативные действия и эксперименты без подсказки конкретного решения.
- **Hypothesis quality:** формирует ли проверяемые гипотезы и насколько точно предсказывает результаты экспериментов.
- **Causal learning:** способен ли отличать корреляцию от причинной связи и выявлять, какое изменение вызвало эффект.
- **World-model accuracy:** насколько точно внутренняя модель предсказывает последствия действий и изменения параметров мира.
- **Few-shot adaptation:** сколько опыта требуется для освоения новой механики; сравнивать с обучением с нуля и фиксированной базовой политикой.
- **Transfer / generalization:** переносит ли агент знания на новые предметы, комбинации свойств, задачи и ранее не встречавшиеся условия.
- **Continual learning:** осваивает ли новые навыки без неприемлемой потери ранее приобретённых навыков (catastrophic forgetting).
- **Skill acquisition and retention:** какие новые навыки приобретены, насколько устойчиво они сохраняются и применяются.
- **Planning quality:** достигает ли агент новых целей последовательностью осмысленных действий, а не только реактивным выбором следующего шага.
- **Calibration and uncertainty:** умеет ли агент распознавать границы собственных знаний и запрашивать/проводить дополнительную проверку.
- **Meta-learning progress:** улучшается ли способность агента быстрее и эффективнее учиться на последующих задачах.
- **Lifetime and lineage learning:** что именно сохраняется внутри жизни, что наследуется и что передаётся между поколениями; проверять это раздельно.
- **Robustness under world changes:** сохраняет ли агент работоспособность при добавлении, удалении или изменении физических правил, предметов и взаимодействий.

Для каждого нового критерия нужны контролируемые тесты, базовые линии сравнения, новые held-out условия, повторения по независимым seed и проверяемые артефакты. Фиксировать не только успех, но и стоимость обучения, число необходимых экспериментов, ошибки, перенос, забывание и побочные регрессии. Не заявлять наличие способности на основании одного удачного примера.

### 6. Важное правило приоритизации и непрерывности работ

**Текущий рабочий режим НЕ отменяется и НЕ заменяется новым исследовательским планом.** Продолжать штатную работу в текущей последовательности: проверка воспроизводимости и RNG/state determinism после #388/#389, дополнительные независимые inference-проверки, исследование качества PPO/DAgger и безопасные обратимые эксперименты в установленной рабочей ветке.

Новые критерии из Section 271 добавляются к плану постепенно, когда для них подготовлены корректные изолированные эксперименты. Не прерывать текущую работу ради поспешной полной перестройки архитектуры и не пытаться внедрить все компоненты одновременно.

При выборе следующих задач соблюдать приоритет:
1. Не терять и не регрессировать проверенную базовую способность агента действовать в симуляции.
2. Постепенно перейти от оценки только выживания к проверке обучения, исследования, причинного понимания, адаптации и переноса.
3. Строить архитектуру модульно: восприятие, модель мира, память, исследование, планирование, обучение навыкам и метаобучение должны иметь проверяемые интерфейсы.
4. Любое заявленное улучшение подтверждать сравнением с базовой линией и независимыми тестами.
5. Не подменять конечную цель локальными метриками, удобством реализации или очередным успешным benchmark.

### 7. Защитные ограничения и достоверность записей

- Все дальнейшие исследования по текущему направлению вести в feature/core-evolution.
- Не менять main, Production, browser simulation и не продвигать checkpoints без отдельного разрешения.
- Сохранять immutable reference checkpoints и резервные копии; не перезаписывать эталонные веса экспериментами.
- Записывать только фактически подтверждённые результаты, точные run/artifact/commit IDs, конфигурации, seed, метрики и ограничения.
- Отделять обучение весов от inference, улучшение поведения от улучшения модели, а технический SUCCESS workflow от научного подтверждения.
- Если новая задача не приближает систему к самостоятельному освоению меняющегося мира, либо является лишь инфраструктурной, явно указывать её вспомогательную роль и не позволять ей вытеснить основную цель.

### 8. Критерий достижения основной цели

NEURO CORE будет приближаться к исходной цели не тогда, когда просто достигнет высокого процента выживания в текущей симуляции, а когда сможет самостоятельно обнаружить ранее неизвестную механику мира, спланировать безопасное исследование, вывести и проверить закономерность, сохранить знание, перенести его на новую задачу и использовать полученный опыт для более эффективного обучения в будущем — с воспроизводимыми результатами и без ручного программирования конкретного решения под каждое нововведение.

**Статус записи:** это стратегическое требование и набор будущих критериев оценки, а не утверждение, что перечисленные способности уже реализованы. Текущие подтверждённые результаты и ограничения из Sections 260–270 сохраняют силу.


---

## Section 272 — 2026-12-24: повторная проверка детерминизма Runs #388/#389; подготовлен zero-shot benchmark новых конфигураций мира

### 1. Повторный разбор исходных расхождений

- Повторно сравнены отчёты Runs #388 и #389: 240 одинаковых ключей эпизодов; survival_steps совпадает во всех 240 эпизодах для всех четырёх режимов. Различаются только дополнительные счётчики в двух эпизодах:
  - seed303 / task1 / eval seed12531008 / stochastic: Run #388 food84, water115, mean water distance12.0956667, unique positions128; Run #389 food86, water116, 12.4326667, 136.
  - seed303 / task0 / eval seed12530006 / cycle_escape_sample: Run #388 food91, water217, mean water distance8.4463333, cycle detections125, overrides77, unique positions122; Run #389 food90, water229, 8.413, cycle detections126, overrides78, unique positions117.
- Проверены Git blob SHA исходников обоих запусков: environment.py, environment_v2.py, train_maskable_transfer.py и requirements.txt совпадают побайтно. Отличается только diagnose_maskable_reptile_dagger_cycle_escape_independent_audit.py; функциональная разница — защитный fallback при нулевой сумме весов в sampled escape. Для обычного stochastic режима эта ветка не используется.
- В обоих исходных workflow установлены одинаковые версии: Python3.11.18, NumPy2.4.6, Torch2.16.0+cpu, Gymnasium1.4.0, Stable-Baselines3 2.9.2, sb3-contrib2.9.2. Оба запускали Ubuntu26.04.1 / image ubuntu-26.04 версии 20261214.36.1. Исходный checkpoint artifact ID17753145193 один и тот же.
- Следовательно, найденные различия не объясняются различием версий этих файлов, библиотек, checkpoint ID или итоговых survival-метрик. Причина расхождения телеметрии пока не установлена.

### 2. Run #393 — повторяемость двух точных эпизодов подтверждена в контролируемых условиях

- Workflow Run #393 / ID 51588503476, commit 6dd0c058900aa4464b4f55f83cf0c47e2189541cefa099c4b8c442485b675e3d: SUCCESS; Environment tests прошли.
- Два независимых job проверили каждый исходный эпизод трижды в одном процессе, записывая SHA-256 каждого шага для observation, legal-action mask, policy probabilities, внутреннего состояния среды и выбранного действия.
- Job Torch threads=1: job ID 159448665805; artifact ID 17768258343; размер1439 bytes; SHA-256 c49894e2951224d2c7096ab44eda19d8cdbe5d6b4f819cff72b6c2ec293b2f14; ZIP integrity passed.
- Job Torch threads=2: job ID 159448665751; artifact ID 17769067553; размер1467 bytes; SHA-256 b61a0032c236c9b87524e5ad9400d8d4e19d4896328110b3244dd0ff1e4c5fc0; ZIP integrity passed.
- Все три повтора каждого эпизода в каждом job дали идентичные полные trace hashes и action hashes. Результаты также совпали между двумя конфигурациями потоков и разными CPU:
  - CPU Intel Xeon6973P-C, Torch threads1;
  - CPU Intel Xeon Platinum8370C, Torch threads2.
- seed12531008 / stochastic: 3000 steps, food86, water116, mean water distance12.4326667, unique positions136.
- seed12530006 / cycle_escape_sample: 3000 steps, food90, water229, mean water distance8.413, cycle detections126, overrides78, unique positions117.
- Оба результата точно совпадают с телеметрией Run #389 и не совпадают с двумя телеметрическими строками Run #388.
- В этом строгом профиле использованы deterministic algorithms, Torch threads1/2, interop threads1 и отключён MKLDNN. Это подтверждает повторяемость при заданной конфигурации, но ещё не объясняет историческое расхождение Run #388. Дополнительный Run #399 / ID 51589275102 завершился SUCCESS; Environment tests и все три repeatability jobs прошли SUCCESS. Каждый режим повторил оба эпизода трижды с идентичными per-step trace hashes на своей платформе. Artifact reports:
  - threads0/default profile: job159451168407, artifact17770076699, size1498 bytes, SHA-256 bfa91d7ffff1e7dc872d33c5796acbe0d227666a1a79b87105313a77d80c24da; ZIP integrity passed. CPU AMD EPYC7763, Torch threads2 / interop4, deterministic algorithms=false, MKLDNN=true, global RNG не reseed.
  - threads1/strict profile: job159451168601, artifact17769747831, size1496 bytes, SHA-256 abd53231686c4e4511543ca33e3db06af52eb0090963d7684721cade9d825d3e; ZIP integrity passed. CPU Intel Xeon Platinum8573C; этот профиль дал телеметрию Run #389.
  - threads2/strict profile: job159451168537, artifact17767969375, size1494 bytes, SHA-256 eb508e6c54af44ab5dbbb74dbbe20712e826e949d2c9c23939dd80ce28298458; ZIP integrity passed. CPU AMD EPYC9V74; этот профиль дал телеметрию Run #388.
- В обоих strict profiles включены deterministic algorithms, interop threads1, MKLDNN отключён и global RNG reseed выполняется перед каждым повтором. Несмотря на одинаковые зависимости, checkpoint, seed и strict inference settings, Intel и AMD дают разные, но внутри каждой платформы точно повторяемые траектории. Дополнительное подтверждение: ранее Run #393 на Intel Xeon6973P-C и Xeon Platinum8370C также воспроизвёл Run #389.
- Run #399 тем самым локализует проблему до platform-dependent численной разницы на CPU/backend path (либо связанного с ней различия вычисления policy probabilities), а не до неустойчивости environment RNG или случайного сбоя внутри одного runner. AMD воспроизводит Run #388, Intel — Run #389. Run #401 / ID 51589944657 завершился SUCCESS; Environment tests прошли SUCCESS, все три trace jobs завершились SUCCESS. Полные per-step traces и probability vectors сохранены:
  - AMD EPYC9V45 default: job159453151585, artifact17770235595, size1253616 bytes, SHA-256 edd861c719159e149b7e330423653878cc5c1537d81f8ecf82b72c59cea4f3e2.
  - AMD EPYC9V74 strict: job159453151665, artifact17769723428, size1253363 bytes, SHA-256 a7b644df50f5e277be9fb113e5ad7d415cfb3a200e6fe32848e0d0b7c0372c61.
  - AMD EPYC7763 strict: job159453151715, artifact17769147946, size1253606 bytes, SHA-256 041495c86546ab174e094c9c74c246a37fd270b1bc4f721655d4ac070f3b6a66.
  - ZIP integrity passed for all three artifacts; local SHA-256 совпал с GitHub artifact digest.
- Все повторы точны внутри каждого runner. Между AMD EPYC9V45 и EPYC9V74 probability vectors совпали на всех 3000 шагах; между EPYC9V45 и EPYC7763 первые различия probabilities появились уже на шаге1, максимальная абсолютная разница составила 2.98e-7 для stochastic эпизода и 2.38e-7 для sampled-cycle эпизода. При этом actions и полные траектории этих двух AMD профилей остались одинаковыми на всех шагах.
- Все три runner в Run #401 оказались AMD; поэтому прямого per-step сравнения AMD vs Intel этот run не дал. Run #403 / ID 51590610393 завершился SUCCESS; Environment tests и все 6 cross-CPU trace jobs прошли SUCCESS. Все шесть artifacts проверены: ZIP integrity passed, локальный SHA-256 совпал с GitHub digest.
  - slot a: artifact17771005205, size1253611, SHA-256 ffe65cae23e030c0c48c241b9f7a758c4df0b15f59bbcd37356c074a80083234, CPU AMD EPYC9V74.
  - slot b: artifact17769278941, size1253363, SHA-256 9fe54e45757919740d963280d43cedfd8fb9f7f7310134e14ef8228ceb83d5a2, CPU AMD EPYC7763.
  - slot c: artifact17770017197, size1251836, SHA-256 66df633863f09a8b771eb8c90b47bf2bdd39f89468f1c662c89a331e98d5a10c, CPU Intel Xeon6975P-C.
  - slot d: artifact17770162921, size1253356, SHA-256 c1f3e1afc755879003c8515a59cd1351ed7d07f286dc5260471a4bc83343ff01, CPU AMD EPYC7763.
  - slot e: artifact17770531291, size1253356, SHA-256 8d447caf487785a2b38f8a725c6ebfe4932d58864f2d774b9d6601991f5c36be, CPU AMD EPYC7763.
  - slot f: artifact17768828960, size1253603, SHA-256 ca6578ff61d1b5a8334d3da371f24b6f5881d64deb7eaf93286c326fd169892d, CPU AMD EPYC9V45.
- Все шесть runner использовали один и тот же strict inference profile: Torch threads2, interop threads1, deterministic algorithms=true, MKLDNN=false, одинаковые dependencies/checkpoint/seeds. Каждый runner повторил каждый эпизод трижды с точными per-step traces.
- Пять AMD traces воспроизвели Run #388 телеметрию; Intel Xeon6975P-C воспроизвёл Run #389 телеметрию. Survival в обоих эпизодах остался 3000.
- Для stochastic seed12531008 первая разница policy probabilities появляется на шаге1, но первая разница выбранного действия — на шаге457: observation, legal-action mask и environment state до выбора действия идентичны; AMD выбирает action1, Intel action0. Максимальная разница вероятностей на этом шаге около2.83e-7. Общий uniform draw для categorical sampling равен0.10945906817221585; cumulative probability action0 равна0.109458789229393 на AMD и0.10945907235145569 на Intel. Одно и то же случайное число находится между этими границами и поэтому даёт разные действия. Observation впервые расходится на следующем шаге458.
- Для cycle_escape_sample seed12530006 первая разница выбранного действия — шаг362: до выбора действия observation, mask и environment state идентичны; AMD выбирает action5, Intel action3. Разница policy probabilities на этом шаге порядка4.77e-7–5.36e-7; observation расходится на шаге363.
- Это устанавливает причинную цепочку: platform-specific float32 inference differences в policy probabilities → пересечение границы categorical sampling → другое действие при том же состоянии и seed → иная последующая траектория и телеметрия. Environment RNG и сам rollout повторяемы внутри каждой платформы. Исторические различия Runs #388/#389 объяснены CPU/backend-dependent численной вариацией; различие не связано с изменением checkpoint или environment code.
- Run #408 / ID 51592447278 завершился SUCCESS; Environment tests и все 6 float64 jobs прошли SUCCESS. Первый workflow attempt Run #407 выявил, что стандартный SB3 extract_features принудительно приводит Box observation к float32; исправленный diagnostic path вызывает pi_features_extractor напрямую после перевода policy weights и input tensor в float64. Это только inference probe.
  - slot a: artifact17771630471, size1252520, SHA-256 c41653a21a65952362c9dded27721da7b56b81563b1b651d155549fa0a6f165a, AMD EPYC7763.
  - slot b: artifact17771177248, size1252520, SHA-256 f26b495a7212643981537c4828af3d3eaa3071b778a3a55c9f65c97696f8367c, AMD EPYC7763.
  - slot c: artifact17770213688, size1252646, SHA-256 fed2672372f943a535240cd993e6e0825489a5bd16a5e22ac0dad3547788019e, AMD EPYC9V74.
  - slot d: artifact17771645435, size1252640, SHA-256 d3baa9a5bf95479edea3b49023c0906645dccd7e6bb4700a0bb416ea9a907beb, AMD EPYC9V74.
  - slot e: artifact17769734808, size1252640, SHA-256 983a5bd142906e698ba97f1a73001f51ba90dcf375d8172db1322f1784fd751e, AMD EPYC9V45.
  - slot f: artifact17770866306, size1252526, SHA-256 f506ede0fbeca35bf96c4fbec6227cc82545fc0b37b0ccf069fc18834b372142, AMD EPYC7763.
  - Все шесть ZIP integrity checks passed; локальные SHA-256 совпали с artifact digests.
- В float64 все шесть AMD runners получили одинаковые action и observation traces для обоих эпизодов; максимальное различие probability vectors между AMD CPU моделями не превышало6.66e-16.
- При сравнении float64 AMD trace с Intel float32 reference из Run #403 action, observation, mask и environment-state hashes совпали на всех3000 шагах обоих эпизодов. Максимальное отличие probability values составляло1.316e-6 и1.667e-6 соответственно, но оно не изменило ни одного выбранного действия. Float64 AMD path тем самым воспроизвёл Intel float32 reference path для обоих диагностических эпизодов.
- Float64 metrics совпали с Run #389: stochastic seed12531008 — food86/water116/unique136; cycle_escape_sample seed12530006 — food90/water229/unique117. Все достигли3000.
- В Run #408 все шесть runners оказались AMD; Intel float64 ещё не проверен. Это promising isolated candidate, но только два диагностических эпизода и без оценки полной стоимости/скорости. Не внедрять в базовую policy; перед возможным использованием провести Intel float64 replication и более широкий paired survival/performance benchmark.
- Probe inference-only: training=false, optimizer steps=false, checkpoints_saved=false, checkpoints_modified=false, models_promoted=false, Production/browser simulation unchanged.

### 3. Новый benchmark: zero-shot generalization на конфигурациях мира, отсутствовавших в исходном task grid

- Добавлен изолированный скрипт experiments/embodied-agent/diagnose_maskable_novel_task_generalization.py.
- Сравниваются три семейства неизменяемых политик Run #357: DAgger round-3 initialization, Reptile meta-checkpoints и multitask meta-checkpoints; по три независимых training seeds. Для каждого checkpoint сравниваются greedy и masked-stochastic inference.
- Добавлены четыре task-конфигурации, отсутствующие в исходной 32-task meta-training grid и четырёх ранее использованных held-out задачах: новые позиции воды в середине границ/внутренней области, а также комбинации plant_count, toxicity, hunger_rate и thirst_rate за пределами исходных диапазонов. Это тест параметрической генерализации в прежней механике среды, а не тест обнаружения совершенно новой физики или новых типов объектов.
- План: 3 seeds ×3 policy families ×4 tasks ×20 evaluation seeds ×2 inference modes = 1440 episodes. Никакой адаптации или обучения в этом benchmark нет; он создаёт zero-shot baseline для последующих few-shot/continual-learning экспериментов.
- Для DAgger initialization используется отдельный неизменяемый source artifact ID 17748137441 (Run ID 51531010057); для Reptile/multitask checkpoints — Run #357 artifact ID 17753145193 (Run ID 51541654710). Обнаружено и исправлено первоначальное предположение, что DAgger checkpoint общий: в действительности каждому из training seeds101/202/303 соответствует свой DAgger round-3 checkpoint (seeds404/505/606).
- Run #397 / ID 51588926379 запущен с обоими source artifacts; Environment tests завершились SUCCESS, загрузка обоих immutable artifacts прошла SUCCESS, zero-shot evaluation выполняется. Итоговый artifact и метрики пока не получены.
- Все новые файлы и workflow остаются в feature/core-evolution. Main остаётся неизменным на b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6. Checkpoints не изменялись и не продвигались; Production и browser simulation не менялись.

### 4. Следующие действия

1. Завершить Run #397/#402 и независимый Run #404; проверить runtime metadata, artifact digest/ZIP integrity, агрегаты, per-seed/per-task результаты и paired deltas с matched DAgger seeds.
2. Провести отдельный inference-only ablation для cross-CPU стабильности (probability quantization / higher-precision inference) и сравнить его с исходным sampling без продвижения в базовую политику.
3. После получения zero-shot baseline выбрать few-shot adaptation на новых конфигурациях и сравнить с frozen policy. Не объявлять параметрическую генерализацию доказательством novelty detection, причинного понимания или самостоятельного открытия новых законов мира.


---

## Section 273 — 2026-12-24: первый zero-shot benchmark на новых конфигурациях мира (Run #397)

### 1. Проверенный запуск и артефакт

- Run #397 / ID 51588926379, job ID159449889802: SUCCESS. Environment tests, загрузка обоих immutable source artifacts, evaluation и upload прошли SUCCESS.
- Evaluation artifact ID17770812885; размер36874 bytes; SHA-256 2350d940a450947794fff6c5c6407a1ae483630a393124be0fead9298a0124e2; ZIP integrity passed.
- Отчёт содержит ровно1440 episode rows: 3 training seeds (101/202/303) ×3 policy families ×4 novel tasks ×20 evaluation seeds ×2 inference modes (greedy/stochastic).
- Сравнивались DAgger round-3 initialization, Reptile meta-checkpoints и multitask meta-checkpoints. Training/optimizer steps не выполнялись; все checkpoints только загружались и использовались для inference.
- Этот первый run не записывал CPU runtime metadata. Отдельный независимый повтор Run #404 добавлен с runtime capture и новым evaluation seed bank.

### 2. Stochastic inference — агрегаты первого seed bank

- DAgger initialization: mean survival2864.64; median3000; 19/240 ниже3000; 6/240 ниже500.
- Reptile meta: mean2821.53; median3000; 25/240 ниже3000; 7/240 ниже500.
- Multitask meta: mean787.60; median385; 221/240 ниже3000; 142/240 ниже500.
- DAgger по этому zero-shot benchmark — сильнейший из трёх проверенных семейств. Reptile meta не показал улучшения относительно соответствующего DAgger initialization; multitask meta продемонстрировал тяжёлый negative transfer в этих конфигурациях.

### 3. Matched comparisons и разбивка по задачам

- Первоначальная версия отчёта имела ошибку в ключе paired DAgger baseline: при одинаковых evaluation seeds baseline одного training seed мог перезаписать baseline другого seed. Все per-episode rows сохранены; paired deltas ниже пересчитаны независимо по ключу (training_seed, task_index, evaluation_seed). Исправление внесено в скрипт; Run #402 повторяет тот же seed bank с исправленным pairing.
- Reptile meta vs matched DAgger stochastic: 240 paired episodes; mean delta −43.11; 13 wins, 212 ties, 15 losses; median delta0. Это не свидетельствует о положительном переносе от Reptile meta-update.
- Multitask meta vs matched DAgger stochastic: mean delta −2077.03; 1 win, 19 ties, 220 losses.
- Среднее stochastic survival по четырём novel tasks:
  - Task0: DAgger3000; Reptile3000; multitask1037.08.
  - Task1: DAgger3000; Reptile2973.42; multitask978.90.
  - Task2: DAgger2458.55; Reptile2312.68; multitask385.53.
  - Task3: DAgger3000; Reptile3000; multitask748.90.
- Task2 — наиболее трудная конфигурация: water center(12,18), plant_count35, toxicity_max0.95, hunger_rate0.62, thirst_rate0.74. DAgger достиг max_steps в41/60 stochastic эпизодов; Reptile — в36/60. Остальные завершились преимущественно hunger/thirst. В этой задаче Reptile meta также слабее DAgger.
- Multitask meta имел высокую среднюю долю unique_positions, но существенно меньше food/water intake и преимущественно завершался thirst/hunger; более широкое перемещение не превратилось в полезную адаптивную стратегию.

- Run #402 / ID51590384317, corrected pairing script: SUCCESS; evaluation artifact ID17771122372; size36865 bytes; SHA-256 88a84fb0c88056b89689baee8622eef34a7eff8ad870e01296ee682290df0fe4; ZIP integrity passed. The corrected report independently confirms the matched-pair results: Reptile mean delta−43.11 (13 wins/212 ties/15 losses); multitask mean delta−2077.03 (1 win/19 ties/220 losses).
- Run #402 and Run #397 produced identical survival and termination outcomes across all1440 episode rows. Only one ancillary telemetry row differed: DAgger seed202/task3/evaluation seed13003017/stochastic had food166 vs167, water166 vs169, and mean water distance7.7777 vs7.5117; survival remained3000 and termination remained max_steps. This is another small behavior-telemetry divergence despite unchanged survival, so CPU/runtime capture in Runs #404/#405 remains important.

- Run #404 / ID51591039742 — same evaluation seed bank13,000,000 with runtime metadata: SUCCESS; job159456834672; artifact ID17770864682; size37179 bytes; SHA-256 993f3aa1546a84cb27a3d5bb1ac78546f7abd7b69dc95b8a31995564a89e4ab3; ZIP integrity passed. Runtime: Intel Xeon6973P-C, Python3.11.18, NumPy2.4.6, Torch2.16.0+cpu, Gymnasium1.4.0, SB3/sb3-contrib2.9.2, Torch threads1, interop1, deterministic algorithms=true, MKLDNN=false.
- Run #404 reproduced all aggregate results from Runs #397/#402. Its 1440 per-episode key metrics matched Run #402 exactly; compared with Run #397, survival and termination matched in every row, with only the single ancillary telemetry difference already recorded. This confirms the first seed bank's survival conclusions on the Intel runner and supports that the DAgger > Reptile > multitask ordering is not an artifact of one specific run.
- Run #405 remains the independent evaluation seed bank13,100,000 replication; its result is still pending.
### 4. Интерпретация и ограничения

- Это параметрическая генерализация в той же механике среды: новые позиции воды и невиданные комбинации/экстремальные значения параметров. Это не тест открытия новых типов объектов, новых законов физики, причинного понимания или активного обучения.
- Результат ограничен четырьмя заранее выбранными конфигурациями и одним evaluation seed bank. Нельзя обобщать его на все возможные миры.
- Вывод на текущем этапе: DAgger round-3 остаётся лучшей надёжной отправной точкой; Reptile meta пока не улучшает zero-shot перенос на этих задачах; текущий multitask meta checkpoint нельзя считать пригодной заменой без диагностики причин отрицательного переноса.
- Никакой checkpoint не изменён/не сохранён/не продвинут. Production, browser simulation и main не менялись.

- Run #405 / ID51591063842 — independent evaluation seed bank13,100,000: SUCCESS; job159456919978; artifact ID17772961057; size37396 bytes; SHA-256 7190cbf3886873b150052d7959ead6ee4fcfdaa0197d06c1d084477f5328a716; ZIP integrity passed. Runtime: Intel Xeon8573C, Python3.11.18, NumPy2.4.6, Torch2.16.0+cpu, Gymnasium1.4.0, SB3/sb3-contrib2.9.2, threads1/interop1, deterministic=true, MKLDNN=false.
- Run #405 stochastic means: DAgger2788.80 (28/240 below cap, 5 below500); Reptile2812.29 (28 below cap, 3 below500); multitask796.60 (223 below cap, 145 below500). Multitask remains severely worse.
- Reptile-vs-DAgger paired analysis was recomputed at the 12 seed-task group level:
  - Bank13,000,000: mean delta−43.11; 13 wins/212 ties/15 losses at episode level; 0/12 positive seed-task group means; 95% bootstrap CI [−102.38, −5.22]; all three per-seed group means negative.
  - Independent bank13,100,000: mean delta+23.49; 17 wins/207 ties/16 losses; only2/12 positive seed-task group means; 95% bootstrap CI [−16.57, 80.29], which includes zero; per-seed group means +71.4, −27.7, +26.8.
  - Task2 Reptile-vs-DAgger mean delta changes sign between banks (−145.9 then +122.1); task1 remains slightly negative in bank13.1m. The apparent Reptile advantage is not robust across independent evaluation banks.
- Conclusion after two seed banks: there is no reproducible evidence that Reptile meta initialization improves zero-shot survival over the stronger DAgger round-3 prior on these novel parameter configurations. DAgger remains the reliable reference; Reptile may have task-specific effects but has not passed the transfer criterion. The multitask checkpoint shows consistent severe negative transfer.

### 5. Следующие действия

1. Завершить novel-task few-shot adaptation extension, определённый в NOVEL_TASK_ADAPTATION_PROTOCOL.md. Runner использует существующий Protocol v4 implementation: 4 adaptation envs, budgets0/1024/5120/10240, optimizer-state reset, deterministic evaluation и 20 episodes на task/checkpoint.
2. Активные workflow runs: #413 (ID51594880915), #414 (ID51594973931), #415 (ID51595808456), #416 (ID51595840687). #416 — основной исправленный запуск: seed runner записывает source pretraining steps, aggregator проверяет absolute timesteps = source steps +10240 для Reptile/multitask и10240 для scratch, а также reload_verified для всех36 adapted checkpoints. Ранние #413–#415 — параллельные предыдущие версии runner/aggregator; использовать их как диагностические дубли, а не вместо #416.
3. После завершения сравнить Reptile adaptation с frozen Reptile, frozen/adapted multitask, scratch и frozen DAgger; применить bootstrap gate по12 seed-task groups. Даже provisional pass требует fresh independent training-seed replication; не продвигать checkpoints.
4. После этого постепенно перейти к novelty detection, causal/world-model prediction и active exploration на новых механиках; parameter generalization и few-shot adaptation не считать самостоятельным открытием новых закономерностей.


---

## Section 274 — 2026-12-24: preliminary few-shot adaptation observations (Run #413, seeds101/303 only)

- Run #413 / ID51594880915 is still running because seed202 has not completed. Seed101 and seed303 jobs completed SUCCESS and their artifacts passed ZIP integrity and local SHA-256 verification:
  - Seed101 artifact17772119636, size1907617, SHA-256 e9d13de06704d860ce13e4154dc826941a7287a7590a328c214228719ecde512; CPU AMD EPYC9V45.
  - Seed303 artifact17772487294, size1907597, SHA-256 bade662f4e0c237cc7b33303e5f89a41608756acc02cbc8706c099c2e8c5d576; CPU Intel Xeon6975P-C.
- Both reports cover all four novel tasks and the complete v4 budget curve0/1024/5120/10240, deterministic evaluation, 20 episodes per task/checkpoint, four adaptation environments. Planned PPO adaptation interactions per seed:122,880.
- Preliminary Reptile adaptation at budget10240:
  - Seed101: Task2 survival1283→1784 (+501); Task1 2947→3000 (+53); Tasks0/3 remained at3000 ceiling.
  - Seed303: Task2 survival1869→2192 (+323); Task1 and Tasks0/3 reached/retained3000.
- Multitask adaptation remained substantially weaker; scratch made little progress. Reptile adapted checkpoint reload verification passed for all12 task/method copies in each completed seed. Absolute timesteps were141312 for Reptile/multitask (131072 source pretraining +10240 adaptation) and10240 for scratch. Reptile optimizer state had0 entries to clear in these two checkpoints; multitask had12.
- These two seed results are promising for Task2 adaptation but are preliminary only: seed202 is pending, the first workflow's aggregate is not complete, and the primary corrected workflow Run #416 still needs to finish all three seeds and the source-timestep/reload validation. No acceptance gate has passed, and no adapted checkpoint is promoted.


### Section274 — продолжение: предварительная агрегированная оценка Run #413

- Run #413 завершил все три seed jobs и aggregate job SUCCESS. Aggregate artifact ID17772764136, size6788 bytes, SHA-256 0bc69b581b7844313d2080a2b26158e5d36e8f1864f5cc98bf78bcd234471aef; ZIP integrity passed. Отчёт охватывает3120 evaluation episodes и12 seed-task groups.
- На budget5120 Reptile-adapted survival против frozen Reptile: mean delta−8.67 (−0.33%), 3/12 positive groups; bootstrap CI включает ноль. Gate не пройден.
- На budget10240: mean delta+88.73 (+3.39%), 5/12 positive groups; 95% bootstrap CI [13.8,185.4]; все три per-seed aggregate deltas положительные; ни одна задача не имеет отрицательного среднего Reptile-minus-frozen-Reptile delta; episode return не регрессировал более чем на5%.
- При сравнении с frozen DAgger на budget10240 Reptile-adapted показал +96.46 survival (+3.69%), но только5/12 positive groups; CI положительный. Это дополнительный положительный сигнал, но прирост всё ещё ниже5% и недостаточно устойчив по seed-task groups.
- На Task2 средний прирост Reptile-adapted к frozen Reptile на budget10240 составляет примерно+330 survival steps по трём seed groups (seed101 +501; seed202 +166; seed303 +323). Все три seed groups улучшились на этой задаче. Tasks0/3 находятся у ceiling3000, Task1 даёт небольшой прирост; поэтому общий эффект разбавлен ceiling tasks.
- Диагностика потолка метрики: Tasks0/3 находятся на survival ceiling3000 уже у frozen policies; Task1 также близок к ceiling. Это объясняет, почему сильный Task2 adaptation даёт лишь3.39% общего прироста. Не менять acceptance threshold постфактум. Следующий набор novelty/adaptation tasks должен включать достаточно трудные, но безопасные условия без ceiling saturation и постепенно перейти от изменения параметров к новым объектам/взаимодействиям/законам среды.
- Поведенческая телеметрия Task2 (Run #413, все3 seed groups): при Reptile adaptation до10240 средний survival вырос на330.03 steps; food_eaten +11.45; water_drunk +58.57; final_hunger снизился на4.30, final_thirst на5.53. Это указывает на более сбалансированное получение пищи и воды, а не только на изменение итогового survival. Multitask adaptation увеличивала water intake, но food intake оставался низким; scratch policy в основном не находила воду. Это предварительное свидетельство улучшения ресурсной стратегии на Task2, не доказательство causal/world-model learning.
- Несмотря на положительный сигнал few-shot adaptation на Task2, формальный Protocol v4 extension gate НЕ пройден: нет5% общего улучшения над frozen Reptile и нет9/12 positive groups. Результат — предварительное свидетельство адаптации в конкретной параметрической задаче, не основание для promotion.
- Run #413 seed202 artifact ID17773072119: SHA-256 ded974e3a82bf8e79e2ac99df666d8f4d308c918aa322a2a9430150a5842ca65; all12 adapted checkpoint reload checks passed. Reptile/multitask absolute timesteps141312 = source131072 + adaptation10240; scratch10240. Аналогичные checks пройдены в seed101/303.
- Дополнительная проверка воспроизводимости: seed202 из Run #413 (AMD EPYC9V74) и Run #416 (AMD EPYC9V45) дал одинаковые survival curves на всех четырёх задачах, а все12 adapted checkpoints (Reptile/multitask/scratch ×4 tasks) имеют полностью одинаковые policy-state SHA-256 и ZIP SHA-256 между двумя разными AMD CPU моделями. Run #416 seed202 artifact17772458221, size1908578, SHA-256 bfa1e41f3569735ceee67c18ea7d4ca9e30b7daba3be3e7f1e2b633c22986e3d; все36 checkpoint reload/timestep checks в этом seed прошли. Это сильное подтверждение детерминированности adaptation pipeline для seed202, но ещё не заменяет завершение всех трёх seed jobs.
- Run #414 aggregate job failed only in the newly added validator: it incorrectly expected absolute model timesteps10240, while loaded Reptile/multitask checkpoints preserve their131072 pretraining counter and correctly finish at141312. The training seed jobs themselves completed; this was a validator accounting bug, not a PPO/adaptation failure. Fixed in the subsequent runner/aggregator by recording source pretraining counters and checking adaptation delta10240 separately from absolute timesteps.
- Run #415 aggregate также воспроизвёл тот же старый validator defect (ожидание absolute10240 вместо source131072 + adaptation10240); seed jobs и адаптация завершились, ошибка только в aggregate validation. Исправленная логика source-plus-delta присутствует в Run #416.
- Current Run #416 status: seed202 job159472908686 and seed303 job159472908693 completed SUCCESS; 24/36 adapted checkpoint reload/timestep checks passed. Seed202 artifact17772458221 (SHA-256 bfa1e41f3569735ceee67c18ea7d4ca9e30b7daba3be3e7f1e2b633c22986e3d), seed303 artifact17773023607 (SHA-256 da95d7af1d33765571ef1ec467e82a3191fb7e98f82a8da83b1cf8a2e890ed1d). Seed101 job159472908735 remains in the adaptation/evaluation step; aggregate job has not started yet.
- Основной corrected workflow Run #416 остаётся обязательным для окончательного подтверждения: он дополнительно проверяет source timestep baselines и все36 adapted checkpoint reloads. Run #413 aggregate — preliminary, не заменяет Run #416.


---

## Section 275 — 2026-12-24: read-only architecture audit and open-world roadmap

- Read-only audit of environment_v2.py (blob SHA-256 7fb22d2609b131d09ee1b54869951b7e3ea56a0b0abcf6c9f80555e41bd93b20), environment.py and test_environment_v2.py confirmed the current learning boundary:
  - Fixed32×32 grid; two resource classes (plants and fixed water patch); plant biomass/nutrition/toxicity; hunger/thirst/energy/age/tolerance.
  - Fixed ten-action discrete interface (8 movement + eat + drink).
  - Fixed25-dimensional V2 observation encoding nearest edible plant, nearest water, local density, need values and affordances.
  - Transition rules and reward are fixed; task variation changes parameters/positions, not entity classes or physical laws.
- Interpretation: V2 is a useful reliable survival/parameter-generalization baseline, but it cannot represent arbitrary new entity types, generic unknown interactions or an unbounded relational world model. Current zero-shot/few-shot results must not be described as open-world discovery.
- Added experiments/embodied-agent/OPEN_WORLD_WORLD_MODEL_ROADMAP.md (commit fab436006f47aba2c7f9f64a65df85bead306cd028065e177e8c768e6026f9b2). It defines a staged V3 path: object-centric entity schema and generic interactions; one hidden new mechanic; predictive world model and uncertainty; active safe hypothesis testing; transfer/continual learning and lifetime/lineage separation.
- This is a documentation-only roadmap. No environment, policy, checkpoint, Main, Production or browser simulation was changed. Sequence constraint: complete the current adaptation benchmark first, then begin Stage A as a separate prototype with hidden-property leakage tests; preserve V2 as immutable baseline.


---

## Section 276 — 2026-12-24: Run #416 завершён; окончательная оценка novel-task few-shot adaptation и аудит аппаратной воспроизводимости

### 1. Завершение workflow и артефакты

- GitHub Actions Run #416: ID \`51595840687\`, conclusion SUCCESS, head commit \`65036bd3878ba55aa0c98ae0d9b4a1e83bb5ca566e6c5de9bead48a46ec0b1c8\`; workflow \`.github/workflows/embodied-agent.yml\`.
- Environment tests SUCCESS; все три seed jobs SUCCESS:
  - seed101 job \`159472908735\`, artifact \`17773367607\`, size1,906,887 bytes, SHA-256 \`377d653304e7541ced23a5cc334272075e4200af53f2a1e09c625c1832828e6e\`.
  - seed202 job \`159472908686\`, artifact \`17772458221\`, size1,908,578 bytes, SHA-256 \`bfa1e41f3569735ceee67c18ea7d4ca9e30b7daba3be3e7f1e2b633c22986e3d\`.
  - seed303 job \`159472908693\`, artifact \`17773023607\`, size1,907,616 bytes, SHA-256 \`da95d7af1d33765571ef1ec467e82a3191fb7e98f82a8da83b1cf8a2e890ed1d\`.
  - aggregate artifact \`17773192392\`, size7,103 bytes, SHA-256 \`479954ed3cc1a2b55aa7a3593e35578511f31f1c0041504b498b52f69d0f3194\`.
- Все четыре ZIP скачаны и прошли \`zipfile.testzip()\`; JSON внутри aggregate и seed101 разобран без ошибок. Хеши локально скачанных ZIP совпали с GitHub artifact digests.
- Aggregate включает3 training seeds ×4 held-out novel tasks, adaptation budgets0/1024/5120/10240, 4 adaptation environments, deterministic evaluation, 20 evaluation episodes per task/checkpoint, 12 paired seed-task groups и3,120 evaluation episodes. Planned adaptation interactions:122,880 на seed, 368,640 на все три seed.
- В aggregate проверено36/36 adapted checkpoint reloads: 12 Reptile, 12 multitask, 12 scratch. Для24 pretrained checkpoints source timesteps131,072 + adaptation10,240 = absolute141,312; для12 scratch checkpoints0 +10,240 =10,240. Все \`reload_verified=true\`.
- Runtime по всем seed: Python3.11.18, NumPy2.4.6, Torch2.16.0+cpu, Gymnasium1.4.0, Stable-Baselines3/sb3-contrib2.9.2, threads1/interop1, deterministic algorithms=true, MKLDNN enabled и deterministic. CPU: seed101 AMD EPYC7763; seed202 AMD EPYC9V45; seed303 Intel Xeon6975P-C.
- Отчёт явно подтверждает: source_checkpoints_modified=false, production_or_browser_simulation_changed=false, main_modified=false. Checkpoint promotion/integration не выполнялись; integration_authorized=false.

### 2. Итоговые метрики — окончательный corrected Run #416

- Reptile frozen baseline mean survival2620.37; Reptile adapted при10240 interactions —2687.34; paired delta+66.97 steps, +2.56%. По12 seed-task groups:5 positive,7 equal,0 negative; 95% bootstrap CI[13.83,132.21]. Per-seed aggregate deltas: seed101 +73.28, seed202 +46.84, seed303 +80.80.
- Сравнение Reptile adapted с frozen DAgger round3: DAgger mean2612.64; Reptile adapted2687.34; delta+74.70 steps, +2.86%;5/12 positive groups,7 ties; 95% bootstrap CI[19.30,141.49]. Per-seed deltas: +79.60/+35.85/+108.65.
- На budget5120 Reptile adaptation дала mean delta−17.51 steps против frozen Reptile;3/12 positive,5 equal,4 negative; bootstrap CI[−107.45,+57.82] включает ноль.
- На budget10240 formal checks: gain≥5% vs all required comparators=false; positive paired delta≥9/12 groups=false; positive aggregate delta for each training seed=true; bootstrap CI excludes zero=true; no task has negative mean Reptile-minus-frozen-Reptile delta=true; episode return not more than5% below frozen Reptile=true. Итог \`formal_provisional_pass=false\`, fresh independent training-seed replication required, integration unauthorized.
- Средний Task2 delta Reptile adapted vs frozen Reptile при10240 составляет+243 survival steps; Tasks0/3 остаются у ceiling3000. Это task-specific parameter adaptation signal, но общий эффект2.56% и только5/12 положительных групп не достигают заранее заданного acceptance gate.
- Multitask baseline остаётся намного слабее Reptile/DAgger в survival; adaptation multitask не закрыла разрыв. Scratch также не конкурирует с pretrained policies. Никакого научного успеха нельзя выводить только из workflow SUCCESS.

### 3. Важное уточнение: Run #413 и аппаратная чувствительность

- Run #413 aggregate ранее показал preliminary Reptile improvement+88.73 (+3.39%) vs frozen Reptile; это было предварительное свидетельство до завершения corrected Run #416. Окончательный corrected aggregate #416 даёт+66.97 (+2.56%) и имеет приоритет для текущего вывода. Старую запись Section274 не удалять: она отражает реально полученный ранний результат.
- Сравнение seed101 artifacts #413 и #416 обнаружило существенную зависимость adaptation trajectory от CPU модели при одинаковых версиях библиотек и включённых deterministic flags:
  - Run #413 seed101 на AMD EPYC9V45: Task2 Reptile adapted @10240 mean survival1784.05 против frozen1283.05, delta+501.00.
  - Run #416 seed101 на AMD EPYC7763: Task2 adapted1522.95 против того же frozen1283.05, delta+239.90.
  - Разница adapted результата между CPU−261.10 survival steps. Другие видимые task curves seed101 совпадают или практически совпадают; divergence локализована в Task2 adaptation.
- Для seed202 ранее проверены одинаковые survival curves и policy-state/ZIP hashes между двумя AMD CPU моделями (EPYC9V74 и EPYC9V45). Для seed303 Run #413 и #416 на одном Intel Xeon6975P-C дают одинаковые survival curves на всех четырёх задачах и четырёх adaptation budgets. Следовательно, cross-CPU variation не универсальна, но seed101 демонстрирует, что \`deterministic_algorithms=true\` само по себе не гарантирует идентичную PPO adaptation trajectory между разными CPU моделями.
- Не списывать расхождение на случайность и не считать его доказанным дефектом модели. Следующий read-only/controlled шаг: воспроизвести seed101 Task2 adaptation на фиксированном CPU/runtime либо выполнить несколько повторов на двух CPU, сравнить policy-state hashes, optimizer/update traces и rollout curves. В будущих benchmark фиксировать CPU model и MKLDNN/runtime flags как часть экспериментального протокола.

### 4. Обновлённое решение и точка продолжения

1. Run #416 — окончательный corrected result для текущего Protocol v4 extension; acceptance gate НЕ пройден. Reptile checkpoint не продвигать, integration не выполнять.
2. Сохранить DAgger round3 как сильную frozen reference policy; не заменять baseline на основании небольшого среднего прироста Reptile.
3. Следующий ближайший шаг — исследовать hardware-sensitive seed101 Task2 adaptation divergence с фиксированным runtime/CPU, не менять acceptance thresholds и не смешивать разные hardware runs в один без отдельной стратификации.
4. После этого продолжать план Section275: отдельный V3 Stage A prototype (object-centric entities, generic interaction API, hidden-property leakage tests), сохраняя V2 immutable baseline. Не начинать с одновременного внедрения всех open-world механик.
5. Рабочая ветка остаётся \`feature/core-evolution\`; Main HEAD на момент этой записи \`b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6\`. Run #416 и последующие документы не меняли Main, Production или browser simulation.


---

## Section 277 — 2026-12-24: controlled replay confirms CPU-dependent PPO adaptation; deterministic AVX2 normalization probe

### 1. Same-runner reproducibility probe — Run #420

- Added `experiments/embodied-agent/probe_novel_task_adaptation_same_runner.py` and a four-slot workflow matrix on `feature/core-evolution`. It loads immutable Run357 Reptile/multitask and DAgger round3 sources, then repeats the exact seed101 / held-out Task2 Protocol v4 adaptation twice on the same runner, using the same four adaptation environments, budgets0/1024/5120/10240, 20 deterministic evaluation episodes, and the same evaluation seed list.
- The first probe workflow Run #419 (`51603600339`) completed adaptation and evaluation but failed only while building its JSON comparison report: the report incorrectly attempted to read frozen baselines at budgets1024/5120/10240, although frozen curves exist only at budget0 (`KeyError: '1024'`). This was a diagnostic-harness bug, not a training/evaluation failure. The adapted checkpoints were uploaded but are not used as evidence. Fixed the aggregation loop in commit `63d12792c4ba23866546384c3d87dbb7b5d318194532b0daec04c59f5f84d6d0`.
- Corrected Run #420: GitHub Actions ID `51604604714`, conclusion SUCCESS, commit `63d12792c4ba23866546384c3d87dbb7b5d318194532b0daec04c59f5f84d6d0`. Environment tests and all four matrix jobs SUCCESS. All four jobs report exact equality between repeat1/repeat2 for all three adapted policy-state hashes (Reptile, multitask, scratch) and every evaluation metric mean.
- Per-slot verified outputs:
  - slot a: AMD EPYC9V74 80-Core, OpenBLAS dispatch SkylakeX; Reptile policy-state SHA `3ba1bcf841df38500d32fbc529796e7e081e66c89f6a12ae76083eafbd5ae3fc`; artifact `17775741910`, ZIP SHA-256 `49a1595f0cb1a9bfe5984785d1edf22ce723033c2bec2f17ddade76115edb74c`.
  - slot b: AMD EPYC7763 64-Core, OpenBLAS dispatch Haswell; Reptile policy-state SHA `9461aac4cd45041d17246f27bf4fe64ef25f1ea0c80417f0bfcef9426d7a8920`; artifact `17775488812`, ZIP SHA-256 `940d8a7ad8b12c10ef0028c1adca59b0b3d12a93597a67e35efa5541ec49aaec`.
  - slot c: AMD EPYC7763 64-Core, OpenBLAS dispatch Haswell; same Reptile policy-state SHA `9461aac4cd45041d17246f27bf4fe64ef25f1ea0c80417f0bfcef9426d7a8920`; artifact `17775488832`, ZIP SHA-256 `5553ad3f216038589c47d52f2023a80dee485d179918f9777ea605f17baf6a37`.
  - slot d: AMD EPYC9V45 96-Core, OpenBLAS dispatch SkylakeX; same Reptile policy-state SHA `3ba1bcf841df38500d32fbc529796e7e081e66c89f6a12ae76083eafbd5ae3fc`; artifact `17776411875`, ZIP SHA-256 `6d926ca7df19c0a807f42c797a8a8609baec4ec252d5351e804340b3e2f10c42`.
- Exact source identity was independently checked in Run413 and Run416 seed101 artifacts: Reptile source policy SHA `a7fa6c2d4f21cbc04f09497bd2d0fa46efbf299ba5c759e358f5ff966982e377`, source ZIP SHA `52651947988577557c62bc2acbc47df83de98a800c9477e71e2bcc0621afd52b`; DAgger round3 source policy SHA `a7c194f11fce6998588990960c64fecd76ab224bf677570631cbfc84979fe2e5`, source ZIP SHA `d494e9b613fc166a1d7db3d1fcbcc9b4b838a6abbbbee3114d259961e37bcee0`. The inputs are identical across historical runs; source checkpoints were not modified.
- Historical policy hashes and measured Task2 curves now reproduce exactly by CPU group:
  - Run413 seed101 / EPYC9V45 reproduces the same Reptile adapted policy hash as Run420 slots a/d: `3ba1bcf841df38500d32fbc529796e7e081e66c89f6a12ae76083eafbd5ae3fc`.
  - Run416 seed101 / EPYC7763 reproduces the same Reptile adapted policy hash as Run420 slots b/c: `9461aac4cd45041d17246f27bf4fe64ef25f1ea0c80417f0bfcef9426d7a8920`.
  - Both historical runs have the same frozen Task2 mean1283.05 and the same budget0/1024 means1283.05/1089.65. At budget5120, Run413 mean1596.15 versus Run416 mean1488.45 (difference107.70). At budget10240, Run413 mean1784.05 versus Run416 mean1522.95 (difference261.10). Corresponding Reptile gain over frozen is +501.00 versus +239.90.
- Conclusion: the seed101 Task2 discrepancy is reproducible and CPU/runtime-path dependent, not an ordinary random replay fluctuation. Within a runner/runtime, PPO adaptation is bitwise repeatable; across CPU execution paths, it can converge to different policy states and Task2 performance. This confirms the need to stratify or normalize CPU execution before combining adaptation outcomes. It does not by itself identify the exact arithmetic kernel responsible.

### 2. MKLDNN-disabled ablation — Run #422

- Added optional `--disable-mkldnn` to the same-runner probe. Run #422: GitHub Actions ID `51606008864`, conclusion SUCCESS, commit `bfd68c78b46a740b40f8bfbe364499915ee0d3866653890f80dbd228a53dab06`; environment tests and all four matrix jobs SUCCESS.
- All four runners again produced exact repeat1/repeat2 policy-state hashes and exact evaluation metric means with `mkldnn_enabled=false`, deterministic algorithms=true, Torch threads1/interop1. Disabling MKLDNN alone did NOT normalize all CPU outputs:
  - slot a: Intel Xeon6973P-C, OpenBLAS SkylakeX; Reptile SHA `5dadae5b63b8d48b460349a389a83ba38b2ea6ace6b7fc4b7b82eba164cb717b`; artifact `17776543450`, ZIP SHA `552b6b9bf8ca07abf55b7b77acd1895bb12fc5ef8226f335c8eade9f23062b83`.
  - slot b: AMD EPYC9V45, OpenBLAS SkylakeX; Reptile SHA `3ba1bcf841df38500d32fbc529796e7e081e66c89f6a12ae76083eafbd5ae3fc`; artifact `17774884988`, ZIP SHA `20b90d07377cf08070320c368606d783c27f83d8d1b3c77cf6ec5cf851ca0149`.
  - slot c: AMD EPYC7763, OpenBLAS Haswell; Reptile SHA `9461aac4cd45041d17246f27bf4fe64ef25f1ea0c80417f0bfcef9426d7a8920`; artifact `17775808417`, ZIP SHA `50e46e35ba3ed1941cedace8249ab29ac43596271de2abd4a4d28baaaed22741`.
  - slot d: AMD EPYC9V74, OpenBLAS Haswell; Reptile SHA `9461aac4cd45041d17246f27bf4fe64ef25f1ea0c80417f0bfcef9426d7a8920`; artifact `17777605223`, ZIP SHA `af50255a58f955ecbfed352873d526b4611d305a81efb32c63432d0cc341b832`.
- The same reported EPYC9V74 CPU model appeared with different OpenBLAS dispatch fingerprints (SkylakeX in the MKLDNN-enabled replay and Haswell in this MKLDNN-disabled run), and those jobs produced different policy hashes. Therefore CPU model string alone is not a sufficient runtime fingerprint; record actual library dispatch/capability metadata as well.
- This ablation rules out the simple hypothesis that MKLDNN enablement alone explains the full cross-CPU divergence. It does not rule out ATen ISA dispatch, OpenBLAS dispatch, floating-point implementation differences, or their interaction.

### 3. Fixed AVX2 + fixed OpenBLAS dispatch experiment — Run #424/#425

- Official runtime controls were checked before use: OpenBLAS documents `OPENBLAS_CORETYPE` for overriding dynamic CPU-kernel selection and `OPENBLAS_NUM_THREADS` for thread count; PyTorch ATen documents `ATEN_CPU_CAPABILITY=avx2` to force AVX2 dispatch. References: OpenBLAS runtime variables https://www.openmathlib.org/OpenBLAS/docs/runtime_variables/ and FAQ https://www.openmathlib.org/OpenBLAS/docs/faq/ ; PyTorch dispatch source https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/DispatchStub.cpp .
- Added runtime metadata for `torch.backends.cpu.get_cpu_capability()` and the relevant environment variables. New controlled matrix sets `ATEN_CPU_CAPABILITY=avx2`, `OPENBLAS_CORETYPE=HASWELL`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, and disables MKLDNN. The aim is to standardize ATen/OpenBLAS dispatch on AVX2 across CPU models and test whether the policy hashes converge.
- First attempt Run #424: ID `51607402071`, commit `74a53ac1c49369ecf426fdf54e432203b026c0b892311b6befeffb9b06c90716`. Adaptation/evaluation completed on slot a, but report serialization failed because `os` was not imported; this was a probe-harness error after the training work, not a model failure. The six checkpoint files were still uploaded (slot a artifact `17777601917`, ZIP SHA `6b3dd4d575a73aaed2f98fed6826d8c51c977ddfe20df2122f6156c1c2b82a49`). Fixed the missing import in commit `c00a52d20133bfc462b46bbcbb77f417c04f6c7e797660128296d22b58828b67`.
- Corrected Run #425: ID `51608398753`, head commit `c00a52d20133bfc462b46bbcbb77f417c04f6c7e797660128296d22b58828b67`. Environment tests SUCCESS; four fixed-AVX2 matrix jobs were launched and were still running at the time of this log update. Do not draw conclusions until their runtime metadata, repeat hashes, and metric comparisons are collected.

### 4. Decision and next steps

1. Preserve Run416 as the corrected published aggregate for Protocol v4, but mark its Task2 Reptile adaptation result as hardware-sensitive; do not promote or integrate any checkpoint.
2. Keep the existing acceptance gate unchanged. Reptile remains below formal provisional acceptance; DAgger round3 remains the frozen reference.
3. Finish Run425 and compare CPU dispatch fingerprints plus policy hashes across all slots. If fixed AVX2 converges hashes, make that a candidate standardized benchmark runtime and verify with a fresh full-seed replay. If it does not, investigate remaining CPU-specific paths before making scientific claims.
4. For future benchmark aggregation, record CPU model, exposed CPU capability, OpenBLAS coretype, ATen CPU capability, MKLDNN status, thread counts, library versions, source checkpoint hashes, and repeated policy-state hashes. Do not combine mixed execution-path adaptation results as if they were one homogeneous protocol.
5. Main, Production, browser simulation, source checkpoints and recovery checkpoints remain untouched. No promotion or integration was performed. Continue on `feature/core-evolution`; V3 Stage A remains sequenced after resolving this reproducibility issue.


---

## Section 278 — 2026-12-24: Run #425 завершён; фиксированный AVX2 частично нормализует адаптацию, но не устраняет межархитектурное расхождение

### 1. Статус и проверка артефактов

- Run #425, GitHub Actions ID `51608398753`, conclusion SUCCESS, head commit `c00a52d20133bfc462b46bbcbb77f417c04f6c7e797660128296d22b58828b67`. Environment tests и все четыре matrix jobs завершились SUCCESS.
- Протокол сохранён: training seed101, held-out Task2, Run357 immutable Reptile/multitask sources + DAgger round3 initialization, 4 adaptation environments, budgets 0/1024/5120/10240, 20 deterministic evaluation episodes, две полные адаптации на каждом runner, MKLDNN выключен.
- Во всех четырёх jobs: exact repeat1/repeat2 match для всех трёх adapted policy-state SHA-256 и для всех средних evaluation metrics. Итого 4 независимых runner ×2 повтора; никакой source checkpoint не изменён.
- Все четыре ZIP artifact были скачаны и независимо проверены: SHA-256 совпадает с GitHub artifact digest, `zipfile.testzip()` не выявил повреждений, JSON отчёты успешно разобраны.
  - slot a, Intel Xeon Platinum 8573C: artifact `17778290304`, 896,557 bytes, SHA-256 `8c0e0c9900b29f1cef6c3b15b592659c00a3b7e68b10ec9b6352323c2fb3fbcb`.
  - slot b, AMD EPYC 9V74: artifact `17777797583`, 896,642 bytes, SHA-256 `44f86b8735d797fcacdd909a8cbc33de77ea12433621061300e42908c9474f65`.
  - slot c, AMD EPYC 7763: artifact `17778221595`, 896,661 bytes, SHA-256 `d256962af3be3348854c86aa693031c9788a050e0aaa8e9d15650cb5cc82d8da`.
  - slot d, Intel Xeon 6973P-C: artifact `17776328940`, 896,538 bytes, SHA-256 `2f940d7329f286e825de858c6fe8da55f6a6f131853f2a58d5dd89eff6aafd65`.

### 2. Что изменилось при принудительном AVX2

- Во всех четырёх runner фактически зафиксированы `torch_cpu_capability=AVX2`, `ATEN_CPU_CAPABILITY=avx2`, `OPENBLAS_CORETYPE=HASWELL`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`; `mkldnn_enabled=false`, deterministic algorithms=true.
- Два Intel runner дали полностью одинаковые три policy-state hashes и все evaluation means:
  - Reptile `b171a6acac3ba7d730be343bae083abd2942a1e06fed38bd9a6539fe3a3d8c14`
  - multitask `bb729969179d93f9d0d4fdbd84520873f89b8f682a9e23e0d36b1fcbc08baa04`
  - scratch `c532ac230fa9f5356b153a6dddff9831bf1515f7f00616d8a5e05f1a794dd710`
- Два AMD runner также дали полностью одинаковые три policy-state hashes и все evaluation means:
  - Reptile `9461aac4cd45041d17246f27bf4fe64ef25f1ea0c80417f0bfcef9426d7a8920`
  - multitask `ced2332278c4ab00b817d0157069ee1f1c8a486a328eded7959aba82fd7b564e`
  - scratch `a860be660252d398069810818a335af632d80861ba676c8bb86a9b0f033d650f`
- Reptile Task2 mean survival steps по бюджетам:
  - frozen budget0: 1283.05 на всех runner;
  - budget1024: 1089.65 на всех runner;
  - budget5120: Intel 1514.75, AMD 1488.45 (разница 26.30);
  - budget10240: Intel 1423.05, AMD 1522.95 (разница 99.90).
- Сравнение с предыдущими прогонами: AMD EPYC7763/9V74 при фиксированном AVX2 теперь совпадают с прежним Run416 policy hash; два Intel runner совпадают между собой, но образуют другой policy-hash/performance group. Это указывает, что явное управление ATen/OpenBLAS dispatch существенно снижает часть прежнего расхождения между AMD-моделями, но не обеспечивает единую траекторию между наблюдаемыми Intel и AMD runner.
- Нельзя пока объявлять причину окончательно установленной: зафиксированы ATen/OpenBLAS/MKLDNN, но NumPy CPU SIMD dispatch до этого эксперимента отдельно не маскировался. CPU-family grouping — наблюдаемая корреляция в этих runner, а не доказательство конкретного виновного kernel.

### 3. Следующий контролируемый тест — conservative baseline CPU

- Добавлен следующий экспериментальный workflow: `ATEN_CPU_CAPABILITY=default`, `OPENBLAS_CORETYPE=CORE2`, `NPY_DISABLE_CPU_FEATURES=AVX,AVX2,AVX512F,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL,AVX512_SPR,FMA3,F16C`; MKLDNN выключен, потоки ограничены одним. Цель — проверить, исчезнет ли межгрупповое расхождение при переходе к более консервативным CPU kernels.
- Диагностический JSON дополнен сведениями о фактических NumPy CPU features, baseline и dispatch list. Это позволит отличить переменные окружения от реально активных возможностей NumPy.
- Run #426 (source/diagnostic metadata update) и Run #427 (conservative CPU matrix) запущены; результаты пока не включать в научные выводы до завершения и проверки всех четырёх jobs и artifacts.

### 4. Решение

1. Run416 остаётся corrected aggregate Protocol v4; его Task2 adaptation result маркируется hardware-sensitive.
2. Run425 доказывает строгую внутриплатформенную повторяемость и частичную нормализацию при фиксированном AVX2, но не даёт основания смешивать Intel и AMD результаты в один aggregate.
3. Acceptance gate не менять; Reptile не продвигать; DAgger round3 остаётся frozen reference.
4. Следующий критерий — Run426/427: проверить NumPy feature mask, ATen capability, OpenBLAS runtime dispatch, policy hashes и exact metrics; только затем выбирать стандартизированный CPU profile.
5. Main, Production, browser simulation, исходные и recovery checkpoints остаются нетронутыми. Продолжать только в `feature/core-evolution`; V3 Stage A не запускать до разрешения текущего reproducibility issue.


---

## Section 279 — 2026-12-24: Run #426/#427 — conservative CPU dispatch matrix и проверка воспроизводимости

### 1. Статус запусков и конфигурация

- Run #426: GitHub Actions ID `51611614988`, conclusion SUCCESS, head commit `d89d1e30670c4a5ffd3b80e35fcbe10745613e8a7463d3945b6a11febe7e4d8d`. Изменён только диагностический сбор NumPy CPU dispatch в `experiments/embodied-agent/probe_novel_task_adaptation_same_runner.py`; Environment tests job `159525029727` SUCCESS. Matrix jobs для этого commit не запускались; artifacts отсутствуют. Это подготовительный диагностический commit, не отдельный научный эксперимент.
- Run #427: GitHub Actions ID `51611671176`, conclusion SUCCESS, head commit `0134b915ee667dcbcc472d6d08ebdeb2bc704d608141612e6e79bbb3b4c576c4`. Environment tests job `159525222001` SUCCESS; четыре matrix jobs SUCCESS:
  - slot a, job `159525922280`;
  - slot b, job `159525922192`;
  - slot c, job `159525922228`;
  - slot d, job `159525922257`.
- Сохранён Protocol v4 same-runner replay: training seed101, held-out Task2, immutable Run357 Reptile/multitask sources + immutable DAgger round-3 initialization; 4 adaptation environments; budgets 0/1024/5120/10240; 20 deterministic evaluation episodes; две полные адаптации в одном процессе на каждом runner. MKLDNN выключен; deterministic algorithms включены; Torch threads/interop и OpenBLAS/OMP — по одному потоку.
- Runtime controls из workflow: `ATEN_CPU_CAPABILITY=default`, `OPENBLAS_CORETYPE=CORE2`, `NPY_DISABLE_CPU_FEATURES=AVX,AVX2,AVX512F,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL,AVX512_SPR,FMA3,F16C`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`. Переменные задавались в job environment до запуска Python/импорта NumPy.

### 2. Независимая проверка четырёх artifacts

Все четыре artifacts скачаны через GitHub Actions, локально пересчитан SHA-256, выполнен `zipfile.testzip()`, JSON отчёт `same_runner_adaptation_reproducibility.json` успешно разобран. Все локальные digest совпали с GitHub artifact digest:

| Slot / CPU | Artifact ID | Size (bytes) | SHA-256 |
|---|---:|---:|---|
| a — AMD EPYC 9V45 | 17779270906 | 896557 | `1a6e83d5f2db709cc8a336a0a882ce309084f40f4bdeb7a0cb290811572894dc` |
| b — AMD EPYC 9V45 | 17777844561 | 896588 | `39ceae0ffd2023e106f6c9a7a043eb45128e5f728c9d515a19a66486f7ebf120` |
| c — AMD EPYC 7763 | 17778443791 | 896561 | `30111ab44a17c718a3d73f043440257523650ca0acb2d82e116d41ebf5f8e638` |
| d — Intel Xeon 6975P-C | 17778467581 | 896402 | `a175b85b88850bb0e877e6e4f8a894baff9846b0ae129424be9538005c4fed89` |

- Во всех четырёх отчётах `all_adapted_policy_states_exact_match=true` и `all_evaluation_metric_means_exact_match=true`: две адаптации на каждом runner дали идентичные policy-state hashes и идентичные средние метрики.
- Все четыре jobs загрузили одни и те же immutable source artifacts: Run357 Reptile/multitask artifact `17753145193` и DAgger round-3 artifact `17748137441`; их source hashes в отчётах совпадают. Source checkpoints не модифицировались.

### 3. Межпроцессорные результаты

- Три AMD runner (два EPYC 9V45 и один EPYC 7763) дали одинаковые три policy-state hashes:
  - Reptile: `e01f130d29cc44b742db79d8e4b776cc78a76fa03dacb460f12fd43f4742f7d5`;
  - multitask: `f427fb071033014ff7e2ca026fc6062a442ab2bc37d41b2aa06c38e9d81f23df`;
  - scratch: `9e21a1a028b945671c0bcbb5a8b78e239d60dac9cbc075239e57a4b33c9f002f`.
- Intel Xeon 6975P-C сохранил отдельные hashes:
  - Reptile: `696812e8187e369706a77c5e91e79a06106d7328b9d176e6a765b3194c209367`;
  - multitask: `584f9ed8c2388e639b53626f3a6f010a436b76ed4862168ae892f18ff3826fe6`;
  - scratch: `e8a18c86e48841a66e2be875db30e6471399c7c6081d379bafcc2947c01c2aa7`.
- Reptile Task2 mean survival steps:
  - budget 0: 1283.05 на всех четырёх runner;
  - budget 1024: 1089.65 на всех четырёх;
  - budget 5120: AMD 1309.85, Intel 1578.65 (разница 268.80);
  - budget 10240: AMD 1625.25, Intel 1632.10 (разница 6.85).
- На budget10240 Reptile mean episode return: AMD 16.335996, Intel 16.894316; water_drunk: AMD 73.40, Intel 77.60; final water distance: AMD 4.40, Intel 6.50. На budget5120 соответствующие survival means 1309.85 vs 1578.65, return 12.936407 vs 15.981086, water_drunk 54.85 vs 72.40, final water distance 5.40 vs 4.15.
- Multitask и scratch policy hashes также разделяются по AMD/Intel, несмотря на одинаковые исходные checkpoints и одинаковую повторяемость внутри runner. Multitask survival на budget10240 составил 194.85 у всех; scratch — 114.85 у всех. Совпадение этих агрегатов не означает совпадения параметров policy.
- Вывод: консервативная конфигурация нормализовала результаты между тремя наблюдаемыми AMD runner, но не обеспечила bitwise convergence между AMD и Intel. Разница survival на финальном бюджете значительно сократилась относительно прежнего AVX2 сравнения, однако policy states всё ещё различаются. Нельзя объявлять единый универсальный runtime или смешивать все четыре runner как один однородный вычислительный профиль.

### 4. Что диагностировано, а что пока не доказано

- Во всех отчётах зафиксированы `torch_cpu_capability=DEFAULT`, `ATEN_CPU_CAPABILITY=default`, `OPENBLAS_CORETYPE=CORE2`, OpenBLAS 0.3.31.188.0, один поток OpenBLAS/OMP, MKLDNN=false. `threadpoolctl` сообщил architecture `Katmai` для OpenBLAS во всех четырёх jobs, несмотря на заданный `OPENBLAS_CORETYPE=CORE2`. Это наблюдаемое расхождение в диагностическом fingerprint; само по себе оно ещё не доказывает, что override проигнорирован. Нужна проверка фактического имени ядра через OpenBLAS runtime API.
- NumPy отчёт показывает baseline `X86_V2`, список compiled dispatch targets `X86_V3`, `X86_V4`, `AVX512_ICL`, `AVX512_SPR`, а также CPU feature flags. Эти поля описывают доступные аппаратные возможности/скомпилированные targets и не показывают, какой target фактически выбран конкретной NumPy-функцией. Поэтому одного `__cpu_features__` / `__cpu_dispatch__` недостаточно, чтобы подтвердить эффективное действие `NPY_DISABLE_CPU_FEATURES`.
- В workflow environment переменная NumPy mask действительно задавалась до запуска процесса Python. Но probe не записывал `numpy.lib.introspect.opt_func_info()` или per-function current dispatch, а также не фиксировал прямой OpenBLAS core name. Поэтому пока нельзя утверждать ни что NumPy mask не сработал, ни что он полностью унифицировал используемые функции.
- В текущем эксперименте сохраняется полноценная PPO adaptation с optimizer steps; это не read-only inference. Однако source checkpoints неизменны, adapted checkpoints не продвигались и не интегрировались.

### 5. Следующий диагностический шаг

1. Сначала выполнить отдельный лёгкий diagnostics-only matrix на тех же четырёх runner без PPO training: сохранить `numpy.lib.introspect.opt_func_info()` для representative float32/float64 add/multiply/dot/matmul/reduction kernels, `np.show_runtime()`, фактический OpenBLAS core name (через экспортируемый runtime API, если он доступен), `threadpoolctl` и PyTorch ATen capability.
2. Для NumPy проверить, что dispatchable X86_V3/X86_V4 и AVX/FMA targets реально исключены из выбранных функций, а не делать вывод по hardware feature flags. Для OpenBLAS сравнить запрошенный CORE2 с реально возвращаемым runtime target.
3. Если effective dispatch окажется одинаковым, а hashes останутся разными, перейти к более узкой factorial ablation (ATen / NumPy / OpenBLAS по отдельности), не запуская новый full-seed benchmark до локализации причины.
4. После установления общего runtime провести свежую independent-seed replication; только она может подтвердить пригодность профиля для последующих benchmark.

### 6. Защита проекта и acceptance

- Рабочая ветка: `feature/core-evolution`; текущий branch HEAD после синхронизации журналов: `a4619b272da81542405fcef598eed4f90089ffd01f11f88a8b04c9df2a2b5f53`.
- Main HEAD независимо проверен и остаётся `b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6`. Production и browser simulation не менялись.
- Reptile не продвигать; acceptance gate не менять; DAgger round3 остаётся frozen reference. Ни один checkpoint не продвигался и не интегрировался.
- V3 Stage A не запускать до разрешения CPU reproducibility issue. Следующая работа — effective-dispatch diagnostics-only matrix, затем причинная изоляция CPU backend paths.


---

## Section 280 — 2026-12-24: подготовка и запуск effective CPU dispatch diagnostics-only matrix

### 1. Причина отдельного диагностического этапа

- Run #427 показал, что прежняя NumPy metadata (`__cpu_features__` и `__cpu_dispatch__`) не отражает фактически выбранную реализацию каждой операции. Это аппаратные feature flags и список собранных dispatch targets, а не per-function selected kernel.
- NumPy предоставляет `numpy.lib.introspect.opt_func_info()` для получения `current` и `available` реализации отдельных функций. В официальной документации также указано, что `NPY_DISABLE_CPU_FEATURES` нужно задать до импорта NumPy; именно поэтому проверка выполняется в новом процессе с переменными окружения на уровне GitHub Actions job.
- OpenBLAS runtime variables documentation указывает, что `OPENBLAS_CORETYPE` переопределяет автоматический выбор ядра в DYNAMIC_ARCH build; Run #427 при этом показал `threadpoolctl architecture=Katmai` при запрошенном CORE2. Нужна проверка экспортируемого OpenBLAS runtime API, а не вывод только по переменной окружения или threadpoolctl.

### 2. Добавленный диагностический probe

- Новый файл: `experiments/embodied-agent/diagnose_effective_cpu_dispatch.py`.
- Commit: `79bb074f17542c16b53b07cd12c840018bf55418cff9f2fb2b0f2b4f30265ba3`.
- Probe фиксирует:
  - NumPy per-function dispatch через `np.lib.introspect.opt_func_info()` для float32/float64 arithmetic, absolute, sqrt, maximum и minimum;
  - `np.show_runtime()`, NumPy baseline, compiled dispatch targets и hardware feature flags;
  - PyTorch ATen CPU capability, версии и thread counts;
  - threadpoolctl metadata и попытку получить фактический OpenBLAS core/config через экспортируемые runtime symbols;
  - environment variables и import warnings.
- Скрипт не загружает checkpoints, не создаёт среду, не выполняет environment steps, PPO training или optimizer steps. Он не меняет main, Production или browser simulation.

### 3. Workflow и текущий статус запуска

- В `.github/workflows/embodied-agent.yml` добавлен отдельный matrix job `effective-cpu-dispatch-diagnostics`, trigger marker `[cpu-dispatch-effective-audit]`, slots a/b/c/d.
- Workflow commit: `493b2f20974f2dce62f900544fb9dbd3ed6cfaae55bdf6e529ff1da3bd9ebe3c`.
- Run #428: ID `51619033417`, commit `79bb074f17542c16b53b07cd12c840018bf55418cff9f2fb2b0f2b4f30265ba3`; на момент записи Environment tests job `159549949951` выполнялся. Этот commit добавил только script; effective-dispatch matrix в нём не должен запускаться.
- Run #429: ID `51619068154`, commit `493b2f20974f2dce62f900544fb9dbd3ed6cfaae55bdf6e529ff1da3bd9ebe3c`; на момент записи Environment tests job `159550062411` выполнялся. Четыре diagnostics-only matrix jobs ещё не появились в списке jobs, поэтому их запуск и результаты пока не подтверждены.
- В diagnostics job заданы те же NumPy/OpenBLAS/ATen controls, что в Run #427; дополнительно включён `OPENBLAS_VERBOSE=2` для получения runtime target в логах. В отличие от Run #427, этот этап не запускает адаптацию и не использует source artifacts.
- Следующий шаг: дождаться Environment tests и четырёх matrix jobs Run #429, проверить отчёты и job logs, затем отдельно зафиксировать, какие NumPy функции реально используют baseline/dispatch kernels и какой OpenBLAS target возвращает runtime API.

### 4. Защита проекта

- Рабочая ветка: `feature/core-evolution`; последний workflow commit на момент записи: `493b2f20974f2dce62f900544fb9dbd3ed6cfaae55bdf6e529ff1da3bd9ebe3c`.
- Main остаётся на `b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6`; Production и browser simulation не менялись.
- Reptile не продвигался, acceptance gate не менялся, checkpoints не модифицировались и не интегрировались. V3 Stage A остаётся заблокированным до решения воспроизводимости.


---

## Section 281 — 2026-12-24: Run #428 validation complete; Run #429 diagnostics matrix pending

- Run #428 / ID `51619033417`, commit `79bb074f17542c16b53b07cd12c840018bf55418cff9f2fb2b0f2b4f30265ba3`, завершился SUCCESS. Environment tests job `159549949951` — SUCCESS; остальные workflow experiment jobs были SKIPPED, как и ожидалось для commit без trigger marker. Это подтверждает, что добавление diagnostics script само по себе не запустило training/ablation jobs.
- Run #429 / ID `51619068154`, commit `493b2f20974f2dce62f900544fb9dbd3ed6cfaae55bdf6e529ff1da3bd9ebe3c`, на момент этой записи остаётся IN_PROGRESS. Environment tests job `159550062411` находится на шаге Install dependencies; четыре effective-dispatch matrix jobs ещё не стартовали. Научных результатов по Run429 пока нет.
- Run428 не создавал artifacts и не выполнял PPO training. Run429 предназначен только для CPU runtime diagnostics; до его результатов не менять интерпретацию Run427 и не запускать новую адаптацию.
- Следующая контрольная точка: завершение Environment tests Run429, появление четырёх matrix jobs, затем проверка per-function NumPy dispatch, OpenBLAS runtime core и ATen capability. Только после проверки artifacts и logs формулировать вывод о фактической унификации runtime.


---

## Section 282 — 2026-12-24: Run #429 выявил неработающую NumPy mask и неподтверждённый OpenBLAS CORE2 override

### 1. Завершение diagnostics-only Run #429

- Run #429 / GitHub Actions ID `51619068154`, commit `493b2f20974f2dce62f900544fb9dbd3ed6cfaae55bdf6e529ff1da3bd9ebe3c`, завершился SUCCESS. Environment tests job `159550062411` и четыре matrix jobs завершились SUCCESS: slot d `159550841776`, a `159550841778`, c `159550841804`, b `159550841935`.
- Все четыре diagnostics artifacts скачаны и проверены: ZIP integrity `testzip()=None`, JSON прочитан, локальный SHA-256 совпал с GitHub artifact digest.

| Slot | Artifact ID | Size (bytes) | SHA-256 |
|---|---:|---:|---|
| a | 17781738463 | 1986 | `9a68d11b2d06c088f836f2eec398be1d8a76e931adaf9ef98fcfa1837498f821` |
| b | 17781886289 | 1984 | `12e94bd7c2130d7492330a6ecdd42bef20e6fbb8ce439b34f710d6800b18f79e` |
| c | 17781232539 | 1986 | `d4cc50ff58ad968c6c3be689d91e4359c1d35b6cd120759b05ed8524172d5519` |
| d | 17781264928 | 1973 | `9b45789496677e02dff82d6b140086e89cf05a77abff81bfcbd0181db0575fbe` |

### 2. Подтверждённые runtime findings

- Во всех четырёх jobs NumPy 2.4.6 был собран с baseline `X86_V2` и dispatch targets `X86_V3`, `X86_V4`, `AVX512_ICL`, `AVX512_SPR`. Запрошенная маска Run427 `AVX,AVX2,AVX512F,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL,AVX512_SPR,FMA3,F16C` не соответствовала dispatch target names этой сборки. NumPy выдал явное ImportWarning: эти имена не входят в dispatch targets и игнорируются.
- `numpy.lib.introspect.opt_func_info()` показал фактическое использование ускоренных реализаций: arithmetic add/subtract/multiply/divide — `X86_V3`; часть absolute/maximum/minimum — `X86_V4` (в отдельных slot абсолютные операции выбирали X86_V3). Следовательно, Run427 не отключал NumPy AVX2/AVX512-пути, несмотря на заданную переменную окружения. Это исправляет прежнюю неопределённость: маска была неэффективна, а не просто недостаточно диагностирована.
- ATen оставался `DEFAULT` при `ATEN_CPU_CAPABILITY=default`, MKLDNN был выключен; OpenBLAS 0.3.31.188.0, один поток. Прямой вызов `scipy_openblas_get_corename64_` вернул `Katmai` во всех четырёх jobs при запрошенном `OPENBLAS_CORETYPE=CORE2`; `threadpoolctl` сообщал то же значение. Это доказывает, что в этом runtime эффективное имя ядра не стало CORE2. Скрипт не фиксировал CPU model в Run429, поэтому модель каждого runner не приписывается задним числом.
- Диагностический этап не загружал checkpoints и не выполнял optimizer steps, training или environment steps. Main, Production и browser simulation не менялись.

### 3. Исправленная NumPy mask и следующий контроль

- NumPy runtime dispatch docs описывают target groups `X86_V2/X86_V3/X86_V4`; X86_V3 включает AVX/AVX2/FMA3, X86_V4 — AVX512 базовый уровень. `NPY_DISABLE_CPU_FEATURES` принимает именно dispatchable feature-group names и должен быть задан до импорта NumPy. Источники: NumPy SIMD build options https://numpy.org/doc/stable/reference/simd/build-options.html и NumPy 2.7 dev docs https://numpy.org/devdocs/reference/simd/build-options.html.
- В diagnostics script добавлено поле фактической модели CPU из `/proc/cpuinfo` (с fallback на `platform.processor()`). В workflow NumPy mask заменена на `X86_V3,X86_V4,AVX512_ICL,AVX512_SPR`; это отдельная проверка в новом процессе, не PPO experiment.
- Commit script: `b1f4fc2a005d8f0d72d88a2187a3dcb102060c03585668fa939061ea0791aa7c`; workflow trigger commit: `edd75aa1daf9d5c68ed422addbaf6a283979a4eb18ad87b4b276dd372264c1cd`.
- Run #431 / ID `51620279929`, commit `edd75aa1daf9d5c68ed422addbaf6a283979a4eb18ad87b4b276dd372264c1cd`: Environment tests job `159554129761` завершился SUCCESS; четыре diagnostics matrix jobs созданы и находятся в очереди/выполнении. На момент этой записи artifacts ещё не появились, поэтому действие новой маски пока не считается подтверждённым.
- Локальная проверка на NumPy 2.3.5 подтвердила, что старая AVX-названная маска корректно отключает соответствующие kernels в той сборке, но групповые имена `X86_V3` там отсутствуют в dispatch list и потому не переносимы на неё. Это подчёркивает необходимость опираться на фактический compiled dispatch list версии NumPy; CI 2.4.6 проверяет именно групповой вариант.
- Дополнительно локальный тест bundled SciPy OpenBLAS показал, что `OPENBLAS_CORETYPE=CORE2` возвращает `Katmai`, тогда как `OPENBLAS_CORETYPE=HASWELL` возвращает `Haswell`. Run425 уже показал, что HASWELL является доступным target в его matrix. Поэтому последующий adaptation replay должен использовать проверенный `HASWELL`, а не CORE2.

### 4. Следующий эксперимент и ограничения

1. Дождаться Run431, проверить во всех четырёх artifacts CPU model, NumPy per-function `current` и отсутствие невалидных-mask warnings. Для успешного NumPy baseline должны исчезнуть X86_V3/X86_V4 из current implementations; baseline X86_V2 останется.
2. После подтверждения маски провести controlled same-runner adaptation replay с `ATEN_CPU_CAPABILITY=avx2`, `OPENBLAS_CORETYPE=HASWELL`, NumPy ограниченной до baseline X86_V2, MKLDNN disabled, один поток, исходные immutable checkpoints и тот же протокол seed101/Task2. Это проверит, устраняет ли NumPy dispatch последнюю причину различий Run425.
3. Не менять acceptance gate, не продвигать Reptile, не размораживать DAgger round3 и не запускать V3 Stage A до подтверждения межпроцессорной воспроизводимости. Все дальнейшие адаптированные checkpoints остаются только экспериментальными artifacts.

### 5. Защита веток

- Продолжать только в `feature/core-evolution`. Main HEAD остаётся `b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6`; Production и browser simulation не менялись.
- Исходные Run357 Reptile/multitask и DAgger round3 checkpoints не изменялись. Ни один checkpoint не продвигался и не интегрировался.


---

## Section 283 — 2026-12-24: Run #431 завершён; исправление NumPy mask направлено в Run #432

### 1. Результат Run #431 и проверка артефактов

- Run #431 / GitHub Actions ID `51620279929`, commit `edd75aa1daf9d5c68ed422addbaf6a283979a4eb18ad87b4b276dd372264c1cd`, завершился SUCCESS. Environment tests и все четыре diagnostics matrix jobs завершились SUCCESS.
- Все четыре artifacts скачаны, ZIP integrity проверена (`testzip()=None`), JSON разобран, локальный SHA-256 совпал с GitHub digest:

| Slot / CPU model | Artifact ID | Size (bytes) | SHA-256 |
|---|---:|---:|---|
| a — AMD EPYC 9V45 96-Core | 17782141732 | 2016 | `83eb5dc486dce4715925236fffc35cb2b3b07062fac4f6352510b57bff148363` |
| b — AMD EPYC 9V45 96-Core | 17781882326 | 2016 | `83eb5dc486dce4715925236fffc35cb2b3b07062fac4f6352510b57bff148363` |
| c — Intel Xeon 6975P-C | 17782791462 | 2012 | `c67955ba5c106fdea86f1b14574019f306db9ef014d740bb452db8f40e4f7d4c` |
| d — Intel Xeon 6975P-C | 17782935339 | 2014 | `0f63a5855ddec3f02d30fe8ef2e51e934a721f29f65e576852e34a24b5886a8c` |

### 2. Обязательное уточнение к Section 282

- Section 282 предварительно сообщил, что commit `edd75aa` уже передавал в effective diagnostics новую NumPy mask. Проверка фактического environment в artifacts Run431 показала, что это утверждение было неверным: во всех четырёх jobs по-прежнему стояла старая маска `AVX,AVX2,AVX512F,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL,AVX512_SPR,FMA3,F16C`.
- Причина — при редактировании workflow замена совпала с первым одноимённым параметром в соседнем job `maskable-novel-task-adaptation-baseline-cpu-probe`, а не с параметром `effective-cpu-dispatch-diagnostics`. Это обнаружено по реальному содержимому artifact до проведения нового PPO experiment. Baseline job восстановлен к исходной маске; effective diagnostics теперь адресно задаёт `NPY_DISABLE_CPU_FEATURES=X86_V3`.
- Следовательно, Run431 не проверял исправленную маску и не может считаться доказательством её эффективности. Его данные подтверждают лишь, что CPU model теперь собирается корректно и что старая маска всё ещё оставляет NumPy kernels X86_V3/X86_V4 активными.
- Run431 artifacts показывают одинаковые выбранные NumPy implementations на двух AMD EPYC9V45 и двух Intel Xeon6975P-C runner: add/subtract/multiply/divide — X86_V3; maximum/minimum и часть absolute — X86_V4; остальные absolute/sqrt варианты могут использовать baseline X86_V2. OpenBLAS runtime API всё ещё возвращает Katmai при CORE2; ATen — DEFAULT. PPO, optimizer и environment steps не выполнялись.

### 3. Корректирующий запуск Run #432

- Исправленный workflow commit: `a22a8e544f44c9823493b250c51e5dd778e985c8816b9dcfa06aafa65dad50d7`, commit message содержит trigger `[cpu-dispatch-effective-audit]`.
- Run #432 / ID `51620745980` создан на `feature/core-evolution`; Environment tests job `159555678125` находится в процессе. Четыре diagnostics jobs и их artifacts на момент записи ещё не завершены/не появились. Только Run432 сможет проверить, что маска `X86_V3` действительно отключает X86_V3 и все более новые NumPy targets на NumPy 2.4.6.
- Никакой адаптационный или training job не был запущен этим diagnostics marker. Следующий шаг — проверить все четыре Run432 artifacts и только после подтверждения baseline X86_V2 готовить same-runner replay с ATen AVX2 + OpenBLAS HASWELL + NumPy baseline.

### 4. Защита проекта

- Рабочая ветка остаётся `feature/core-evolution`. Main HEAD остаётся `b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6`; Production и browser simulation не менялись.
- Исходные Run357 Reptile/multitask и DAgger round3 checkpoints не изменялись. Reptile не продвигался, acceptance gate не менялся, DAgger round3 остаётся frozen; V3 Stage A не запускался.


---

## Section 284 — 2026-12-24: Run #432 подтвердил NumPy baseline X86_V2 на четырёх CPU runner

### 1. Завершение и артефакты

- Run #432 / GitHub Actions ID `51620745980`, commit `a22a8e544f44c9823493b250c51e5dd778e985c8816b9dcfa06aafa65dad50d7`, завершился SUCCESS. Environment tests job `159555678125` и четыре diagnostics jobs завершились SUCCESS: c `159556456365`, d `159556456370`, a `159556456372`, b `159556456404`.
- Все четыре artifacts скачаны и проверены: `testzip()=None`, JSON корректно разобран, локальный SHA-256 совпал с GitHub digest.

| Slot / CPU model | Artifact ID | Size (bytes) | SHA-256 |
|---|---:|---:|---|
| a — AMD EPYC 7763 64-Core | 17782820697 | 1830 | `81615b96d0fc708ae4c02186e7f6f5c06f410b86fd6f3b787edae1659ccff461` |
| b — AMD EPYC 9V45 96-Core | 17782232479 | 1840 | `2bae9e459c2ada45fea2ddad510f3fa1e1eadee7cf7a7ebddee145d44380b990` |
| c — AMD EPYC 7763 64-Core | 17782587887 | 1834 | `7ec11a431228db89b0fc6ac8fedfbade0cace662818a2a3ab0b5f050711a8751` |
| d — Intel Xeon 6973P-C | 17782262434 | 1832 | `8873500cd368e82543d9ed824ab20e0f88f21793e5a9a26fe4cbb2aa965ab857` |

### 2. NumPy mask подтверждена

- Во всех четырёх artifacts зафиксировано `NPY_DISABLE_CPU_FEATURES=X86_V3`, NumPy 2.4.6, baseline `X86_V2`, compiled targets `X86_V3/X86_V4/AVX512_ICL/AVX512_SPR`.
- `numpy.lib.introspect.opt_func_info()` показал `current=baseline(X86_V2)` для всех sampled signatures float32/float64 операций add, subtract, multiply, divide, absolute, sqrt, maximum и minimum на всех четырёх runner. Поле `available` по-прежнему перечисляет более быстрые собранные targets, но они больше не выбраны. Import warnings отсутствуют.
- Это первый подтверждённый общий NumPy dispatch path для двух AMD EPYC моделей и Intel Xeon 6973P-C. Исправление эффективно: отключение X86_V3 также исключило successor targets X86_V4 и AVX512 variants.
- OpenBLAS runtime API всё ещё возвращает `Katmai` при `OPENBLAS_CORETYPE=CORE2` на всех четырёх runner; ATen — `DEFAULT`. Следовательно, NumPy path теперь унифицирован, но OpenBLAS target пока не приведён к целевому Haswell, а ATen ещё не переведён в AVX2 для следующего комбинированного профиля.
- Run432 был diagnostics-only: не загружал checkpoints, не выполнял PPO/optimizer/environment steps, не менял Main, Production или browser simulation.

### 3. Следующий контролируемый runtime probe — Run #433

- Workflow обновлён адресно: effective diagnostics job теперь задаёт `ATEN_CPU_CAPABILITY=avx2`, `OPENBLAS_CORETYPE=HASWELL`, `NPY_DISABLE_CPU_FEATURES=X86_V3`, один поток и MKLDNN остаётся выключенным/неиспользуемым диагностическим probe.
- Commit: `959f0074d8ee89cda4f6b09ae1ec204e08f239c6eaa9cafbf68bce8644581e46`.
- Run #433 / ID `51621209255` запущен; Environment tests job `159557224104` находится в процессе. Четыре diagnostics artifacts ещё не появились. Никаких PPO jobs этим marker не запускается.
- Цель Run433 — одновременно подтвердить NumPy baseline X86_V2, фактический ATen AVX2 capability и реальный OpenBLAS runtime core HASWELL через runtime API. Только после проверки всех четырёх artifacts запускать controlled adaptation replay с тем же самым набором controls.

### 4. Защита проекта

- Рабочая ветка остаётся `feature/core-evolution`; Main HEAD остаётся `b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6`. Production и browser simulation не менялись.
- Source checkpoints Run357 Reptile/multitask и DAgger round3 неизменны. Reptile не продвигался; acceptance gate не менялся; DAgger round3 остаётся frozen; V3 Stage A не запускался.


---

## Section 285 — 2026-12-24: Run #433 подтвердил единый CPU runtime profile; запущена изолированная адаптация Run #434

### 1. Run #433 — runtime profile полностью подтверждён

- Run #433 / GitHub Actions ID `51621209255`, commit `959f0074d8ee89cda4f6b09ae1ec204e08f239c6eaa9cafbf68bce8644581e46`, завершился SUCCESS. Environment tests и все четыре diagnostics matrix jobs успешны; все четыре artifacts скачаны, ZIP integrity `testzip()=None`, JSON корректен, SHA-256 совпал с GitHub artifact digest.

| Slot | CPU model | Artifact ID | Size (bytes) | SHA-256 |
|---|---|---:|---:|---|
| a | AMD EPYC 9V45 96-Core | 17781804083 | 1841 | `09989771328c986be7f6bd0a54d6c888acf5a3fc5ba8069c389a43fcaec8eda2` |
| b | AMD EPYC 7763 64-Core | 17783206089 | 1834 | `fc6c67f95cc1b968fe42b04049a763e81220b1400f1538b5be945da768c47633` |
| c | AMD EPYC 9V74 80-Core | 17783170343 | 1838 | `275081abe2bde98f710d5df3b357008caefdb97dd076f32eb0607a780fbfa4c3` |
| d | AMD EPYC 7763 64-Core | 17782262832 | 1838 | `ae646826f2ed360a3d273e54378d2d0cb63f6d3716d4d94986daeef401f66e4c` |

- Во всех четырёх независимых runner подтверждено: `ATEN_CPU_CAPABILITY=avx2` и фактический `torch.backends.cpu.get_cpu_capability()=AVX2`; `OPENBLAS_CORETYPE=HASWELL` и runtime API `scipy_openblas_get_corename64_()=Haswell`; `NPY_DISABLE_CPU_FEATURES=X86_V3`, NumPy 2.4.6 baseline X86_V2 и все sampled float32/float64 signatures (add/subtract/multiply/divide/absolute/sqrt/maximum/minimum) выбрали только `baseline(X86_V2)`. Import warnings отсутствуют; OpenBLAS/OMP один поток.
- Значит, полный целевой профиль теперь подтверждён на трёх AMD CPU моделях (EPYC 9V45, 9V74, 7763) в четырёх jobs. Это runtime evidence, не доказательство одинаковой математики при PPO adaptation. Run433 не загружал checkpoints и не выполнял обучение/optimizer/environment steps.
- Важно: матрица Run433 на этот раз выдала четыре AMD runner; Intel Xeon в этом конкретном запуске не участвовал. Межархитектурную воспроизводимость нельзя считать доказанной до replay на Intel.

### 2. Изолированный adaptation replay Run #434

- В workflow добавлен отдельный job `maskable-novel-task-adaptation-unified-cpu-probe`, trigger marker `[adapt-repro-unified-cpu]`. Он повторяет ровно протокол Run427: immutable Run357 Reptile/multitask checkpoints и immutable DAgger round-3 initialization; seed101, Task2, adaptation budgets 0/1024/5120/10240, 4 adaptation environments, 20 deterministic evaluation episodes, 2 полных adaptation repeats в одном процессе на каждом runner.
- Environment фиксирован: `ATEN_CPU_CAPABILITY=avx2`, `OPENBLAS_CORETYPE=HASWELL`, `NPY_DISABLE_CPU_FEATURES=X86_V3`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`; MKLDNN отключается через флаг probe. Отчёт сохраняет CPU model, фактический ATen capability, NumPy baseline/dispatch, environment и threadpool metadata, policy hashes и метрики.
- Workflow commit: `9fd5212e7245b9a746e79783f0e73383f62575a725534ac0ba78ebcd20d8f888`. На момент записи commit уже опубликован, но workflow run ещё не подтверждён GitHub Actions API; не объявлять Run434 начатым до появления его ID и jobs.
- Это ограниченный эксперимент на неизменяемых исходных checkpoints; полученные адаптированные checkpoints — только artifacts, не интегрировать и не продвигать.

### 3. Следующая проверка

1. Подтвердить регистрацию Run434, дождаться всех четырёх jobs и проверить artifacts/хеши/ZIP integrity.
2. Сравнить меж-runner результаты с Run427 (где AMD и Intel различались) и отдельно сравнить одинаковые CPU модели между слотами. Проверить и точные policy hashes, и метрики, не полагаясь только на survival mean.
3. Если текущий runner pool снова не даст Intel, добавить отдельный явно маркированный Intel-target runner job, если GitHub-hosted runner image позволяет выбрать его; не приписывать CPU architecture по номеру slot.
4. Только если AMD+Intel воспроизводимость будет подтверждена, перейти к следующему изолированному контрольному этапу. Не менять acceptance gate и не продвигать checkpoints.

### 4. Защита проекта

- Рабочая ветка — `feature/core-evolution`. Main HEAD остаётся `b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6`; Production и browser simulation не менялись.
- Run357 Reptile/multitask и DAgger round3 source checkpoints неизменны. DAgger round3 frozen; Reptile не продвигался; acceptance gate не менялся; V3 Stage A не запускался.


---

## Section 286 — 2026-12-24: Run #434 показал, что AVX2/Haswell/X86_V2 не устраняет расхождение Intel vs AMD

### 1. Run #434 завершён успешно

- Run #434 / GitHub Actions ID `51621951897`, commit `9fd5212e7245b9a746e79783f0e73383f62575a725534ac0ba78ebcd20d8f888`, завершился SUCCESS. Environment tests и все четыре adaptation matrix jobs успешны. Все четыре artifacts скачаны, ZIP integrity `testzip()=None`, JSON корректен, SHA-256 совпал с GitHub artifact digest.

| Slot | CPU model | Artifact ID | Size (bytes) | SHA-256 |
|---|---|---:|---:|---|
| a | Intel Xeon 6975P-C | 17782917460 | 896777 | `b0faac55d5146201a21d9f3aac32de5e2dcb123e07f7f6f105e59d97ba61384b` |
| b | AMD EPYC 9V74 80-Core | 17783481414 | 896865 | `bb91012d0f410ec8f38e668809cdeae543358b9472bb7d444a3c463efa637606` |
| c | AMD EPYC 9V74 80-Core | 17782882065 | 896898 | `b6244afbf49c7bcc7ae41824882cb18ce2e9bb41adcc9b6079d4d472b1bbe3f5` |
| d | AMD EPYC 9V45 96-Core | 17783152778 | 896924 | `28b35a65c02d993773ec34d169619d5ef6b4da4932e88bf3312e5f88187acf94` |

### 2. CPU profile and same-runner reproducibility

- Во всех четырёх reports подтверждён один профиль: ATen actual capability `AVX2`; OpenBLAS actual architecture `Haswell`; NumPy 2.4.6 baseline `X86_V2`, mask `NPY_DISABLE_CPU_FEATURES=X86_V3`; MKLDNN false; Torch/interop/OpenBLAS/OMP — по одному потоку; deterministic algorithms true.
- Во всех четырёх runner повтор 1 и повтор 2 дали bitwise-identical policy states и точные совпадения всех evaluation metric means: `all_adapted_policy_states_exact_match=true`, `all_evaluation_metric_means_exact_match=true`.
- Источники полностью совпали по SHA-256 во всех четырёх jobs: Run357 Reptile `52651947988577557c62bc2acbc47df83de98a800c9477e71e2bcc0621afd52b`; Run357 multitask `e7284956492bc1e3b8eb3d57018dcc345f5b85837a5af9b09839c8be998db974`; DAgger round3 policy `a7c194f11fce6998588990960c64fecd76ab224bf677570631cbfc84979fe2e5`. Источники не менялись.

### 3. Межпроцессорный результат — проблема сохраняется

- Три AMD runner (EPYC 9V45 и 9V74) дали идентичные Reptile policy hash `9461aac4cd45041d17246f27bf4fe64ef25f1ea0c80417f0bfcef9426d7a8920`, multitask `ced2332278c4ab00b817d0157069ee1f1c8a486a328eded7959aba82fd7b564e`, scratch `a860be660252d398069810818a335af632d80861ba676c8bb86a9b0f033d650f` и полностью одинаковые метрики.
- Intel Xeon дал другие policy hashes: Reptile `b171a6acac3ba7d730be343bae083abd2942a1e06fed38bd9a6539fe3a3d8c14`; multitask `bb729969179d93f9d0d4fdbd84520873f89b8f682a9e23e0d36b1fcbc08baa04`; scratch `c532ac230fa9f5356b153a6dddff9831bf1515f7f00616d8a5e05f1a794dd710`.
- Reptile survival means: budget 0 — 1283.05 на всех; 1024 — 1089.65 на всех; 5120 — AMD 1488.45 vs Intel 1514.75 (26.30); 10240 — AMD 1522.95 vs Intel 1423.05 (99.90). Episode return при 10240: AMD 15.012740 vs Intel 14.216519; water drunk 57.65 vs 61.05; final water distance 5.35 vs 6.75.
- Multitask и scratch evaluation metrics совпали между AMD и Intel на всех четырёх budgets, хотя их финальные policy hashes различались. Frozen Reptile и Reptile при budgets 0/1024 также совпали по метрикам; divergence проявилась в Reptile adaptation после 1024 steps. Это сужает проблему до численной чувствительности Reptile inner-loop adaptation к CPU runtime, а не различий источников или environment/evaluation seeds.
- Read-only сравнение финальных Reptile `policy.pth` Intel vs AMD показало 0 точных совпадающих элементов из 12,363 параметров; по слоям max absolute difference доходила до 0.06669, mean absolute difference до 0.00778. Это не просто различие хеша из-за упаковки ZIP или незначительный один ULP; финальные параметры заметно разошлись. Данные сравнивались после extraction, source checkpoints оставались неизменными.

### 4. Следующая причинная ablation — Run #435

- Добавлен отдельный job `maskable-novel-task-adaptation-default-aten-probe`, marker `[adapt-repro-default-aten]`. Он сохраняет NumPy baseline X86_V2, OpenBLAS HASWELL, один поток и MKLDNN disabled, но меняет только ATen с AVX2 на `DEFAULT`. Это изолирует гипотезу, что расхождение в Run434 вызвано именно ATen AVX2 kernels.
- Протокол неизменен: seed101 Task2, immutable Run357 Reptile/multitask и DAgger round3 init, бюджеты 0/1024/5120/10240, 4 envs, 20 evaluation episodes, 2 repeats per runner.
- Workflow commit `c9232c20034b3a6141a992f6ed56ccf1213b8ab67330f5e08527c6ed584120ae`; Run #435 / ID `51623403317` зарегистрирован и находится в очереди. Результатов пока нет.
- Интерпретация: если default ATen при тех же OpenBLAS/NumPy вернёт одинаковые AMD/Intel Reptile hashes/метрики, это укажет на ATen AVX2 path; если расхождение сохранится, потребуется следующий раздельный контроль OpenBLAS или более низкоуровневый фиксированный batch/gradient audit. Не объявлять причину установленной до Run435.

### 5. Защита проекта

- Рабочая ветка остаётся `feature/core-evolution`; Main HEAD остаётся `b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6`. Production и browser simulation не менялись.
- Все адаптированные checkpoints Run434 остаются экспериментальными artifacts; исходные Run357 Reptile/multitask и DAgger round3 checkpoints не изменялись. Reptile не продвигался, acceptance gate не менялся, DAgger round3 frozen, V3 Stage A не запускался.


---

## Section 287 — 2026-12-24: Run #435 показал, что ATen DEFAULT возвращает прежнюю межCPU-сходимость; AVX2 path признан главным подозреваемым

### 1. Run #435 завершён успешно

- Run #435 / GitHub Actions ID `51623403317`, commit `c9232c20034b3a6141a992f6ed56ccf1213b8ab67330f5e08527c6ed584120ae`, завершился SUCCESS. Environment tests и все четыре adaptation jobs успешны. Все artifacts скачаны, ZIP integrity `testzip()=None`, JSON корректен, SHA-256 совпал с GitHub artifact digest.

| Slot | CPU model | Artifact ID | Size (bytes) | SHA-256 |
|---|---|---:|---:|---|
| a | AMD EPYC 7763 64-Core | 17783921860 | 896551 | `1db0a9686e2d538d3ef233f1f6ed2f63363f1c1997f9a215d11ed834272466f6` |
| b | AMD EPYC 9V45 96-Core | 17782614776 | 896558 | `9d5d12c0944bcb856516cd5dedafc050be23e087c91c749eb4da6c8c0603ba86` |
| c | Intel Xeon Platinum 8573C | 17783384744 | 896416 | `9296d43b95a1a0720e30e3dc5b3615f21bb72009586ee825534db6ece1737b67` |
| d | AMD EPYC 7763 64-Core | 17783547077 | 896555 | `253e306e3c565768a533daeb99944111ea5df219f3a8dda6c66fb3818e60498a` |

### 2. Подтверждённый default-ATen профиль

- Во всех четырёх reports: `ATEN_CPU_CAPABILITY=default`, фактический Torch CPU capability `DEFAULT`; OpenBLAS runtime architecture `Haswell`; NumPy 2.4.6 baseline X86_V2 с `NPY_DISABLE_CPU_FEATURES=X86_V3`; MKLDNN false; Torch/interop/OpenBLAS/OMP — по одному потоку.
- Во всех четырёх runner повторы 1 и 2 bitwise-identical по policy states и evaluation means: `all_adapted_policy_states_exact_match=true`, `all_evaluation_metric_means_exact_match=true`.
- Три AMD runner (EPYC 9V45 и два EPYC 7763) дали одинаковые policy hashes: Reptile `e01f130d29cc44b742db79d8e4b776cc78a76fa03dacb460f12fd43f4742f7d5`; multitask `f427fb071033014ff7e2ca026fc6062a442ab2bc37d41b2aa06c38e9d81f23df`; scratch `9e21a1a028b945671c0bcbb5a8b78e239d60dac9cbc075239e57a4b33c9f002f`.
- Intel Xeon Platinum 8573C дал другие hashes: Reptile `696812e8187e369706a77c5e91e79a06106d7328b9d176e6a765b3194c209367`; multitask `584f9ed8c2388e639b53626f3a6f010a436b76ed4862168ae892f18ff3826fe6`; scratch `e8a18c86e48841a66e2be875db30e6471399c7c6081d379bafcc2947c01c2aa7`.

### 3. Сравнение метрик и вывод о ATen

- Reptile survival: budget0 — 1283.05 на всех; 1024 — 1089.65 на всех; 5120 — AMD 1309.85 vs Intel 1578.65 (delta 268.80); 10240 — AMD 1625.25 vs Intel 1632.10 (delta 6.85). Это точно воспроизводит метрики Run427: теперь при NumPy X86_V2 и OpenBLAS HASWELL, а не при прежней неэффективной NumPy mask и OpenBLAS Katmai.
- Multitask и scratch evaluation metrics совпали между AMD и Intel на всех budgets; Reptile divergence появляется после 1024 steps, а к 10240 survival снова почти сходится. Финальные policy hashes при этом остаются различными.
- Сопоставление EPYC 9V45 между Run434 (ATen AVX2) и Run435 (ATen DEFAULT), при тех же OpenBLAS HASWELL и NumPy X86_V2: survival Reptile 10240 изменился с 1522.95 на 1625.25; policy hash изменился с `9461aac4...` на `e01f130d...`. Read-only сравнение финальных Reptile weights показало 0 точных совпадающих элементов из 12,363; max absolute delta 0.03891, mean absolute delta 0.00499. Следовательно, forced ATen AVX2 path существенно меняет adaptation trajectory даже на одном и том же CPU model.
- Предварительный причинный вывод: `ATEN_CPU_CAPABILITY=avx2` — главный подозреваемый для Run434 divergence. ATen DEFAULT возвращает AMD к прежнему Run427 profile и к близкой финальной Reptile метрике с Intel. Это сильная корреляция и контролируемая ablation, но не доказательство единственной причины: Intel/AMD final hashes всё ещё не совпадают, а budget5120 survival различается. Строгая межCPU bitwise reproducibility не достигнута.
- Практический профиль для дальнейших экспериментальных прогонов: ATen DEFAULT + OpenBLAS HASWELL + NumPy X86_V2 mask + MKLDNN false + один поток. Не применять forced AVX2 для Reptile adaptation, пока не выяснен его эффект. Это настройка дальнейших экспериментов, не изменение acceptance gate.

### 4. Следующий read-only/diagnostic этап

1. Добавить в отдельный diagnostics-only trace контроль policy hashes и tensor-delta summaries после каждого adaptation budget (0/1024/5120/10240), чтобы локализовать первую точку межCPU расхождения. Не менять обучение или исходные checkpoints; сохранять trace отдельно.
2. Выполнить fixed-input CPU forward/backward gradient audit на идентичной начальной Reptile policy для AMD EPYC и Intel Xeon при ATen DEFAULT, OpenBLAS HASWELL, NumPy X86_V2, MKLDNN false, один поток. Проверить logits, loss, gradients и optimizer update; synthetic audit трактовать только как локализацию kernel-level difference, не как замену adaptation replay.
3. Если divergence появляется только во время environment rollout, сравнить serialized rollout buffers/observations/actions; если уже в фиксированном forward/backward batch — изолировать Torch CPU kernels и проверить portable scalar path.
4. Не менять acceptance gate и не считать CPU reproducibility resolved по совпадению только финального survival mean. Не продвигать Reptile и не запускать V3 Stage A.

### 5. Защита проекта

- Рабочая ветка остаётся `feature/core-evolution`; Main HEAD остаётся `b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6`. Production и browser simulation не менялись.
- Run435 использовал те же immutable Run357 Reptile/multitask и DAgger round3 sources; все source hashes совпали с Run434. Адаптированные checkpoints — только artifacts. DAgger round3 frozen; Reptile не продвигался; acceptance gate не менялся; V3 Stage A не запускался.


---

## Section 288 — 2026-12-24: Run #439 локализовал CPU divergence в fixed-input forward/backward path

### 1. Исправление и успешный запуск Run #439

- Первый Run #437 / ID `51625397196` завершился FAILURE в диагностическом job: скрипт ожидал checkpoint непосредственно в `artifacts/run357/maskable_reptile_seed_101.zip`, тогда как `actions/download-artifact` распаковал его во вложенную папку с именем artifact. Python compile и загрузка artifact прошли; ошибка была только в пути к файлу. Никаких optimizer/environment steps не выполнялось.
- Скрипт исправлен: при передаче каталога он ищет ровно один `maskable_reptile_seed_101.zip` рекурсивно и прекращает работу при нуле или нескольких совпадениях. Workflow теперь передаёт корень `artifacts/run357`.
- Run #439 / ID `51625867366`, commit `760bedd05b10406ae9dda01fb941f908710bfbb12a6df20373350ea1cabf7a12`, завершился SUCCESS. Environment tests и все четыре fixed-input matrix jobs успешны. Все artifacts скачаны, ZIP integrity `testzip()=None`, JSON/NPZ прочитаны, SHA-256 совпал с GitHub artifact digest.

| Slot | CPU model | Artifact ID | Size (bytes) | SHA-256 |
|---|---|---:|---:|---|
| a | AMD EPYC 9V74 80-Core | 17784292584 | 61367 | `0554180b0d7e29b9da6508442b21bc85eeea88732dd316320c973d7802e58724` |
| b | Intel Xeon Platinum 8573C | 17783583308 | 61378 | `7b28ba929f21bd8827f41fafc8ccdfcd5f45e7b71df8747324da597ae2d95f13` |
| c | Intel Xeon Platinum 8573C | 17784941426 | 61379 | `db95a63bd36c84601e8a0f8786c001f947c7aaa9b81bf972a0df08ab55c00a43` |
| d | AMD EPYC 7763 64-Core | 17783509571 | 61367 | `66935b4d1d445e7ae838c5019d158be063b0284890bed5db9258f2980c4afd06` |

### 2. Подтверждённый fixed-input runtime

- Во всех четырёх jobs совпал source policy hash `0de68f9cca4cb5d75354409cccf34ad11a5fff74ff8257700cd73bdec504ad7f`; Torch `2.16.0+cpu`; ATen capability `DEFAULT`; NumPy X86_V2 via `NPY_DISABLE_CPU_FEATURES=X86_V3`; OpenBLAS Haswell; MKLDNN false; Torch/interop/OpenBLAS/OMP один поток; deterministic algorithms enabled.
- Fixed batch создаётся чистой целочисленной арифметикой Python: 128 observations × 25 features, фиксированные actions/advantages/returns. Поэтому входы совпали побитово на всех runner. Скрипт вычислил policy logits, value outputs, log probabilities, entropy, loss и backward gradients. Никаких optimizer steps, environment steps, training или checkpoint writes не было.
- Два AMD runner (EPYC 9V74 и EPYC 7763) дали побитово идентичные logits, values, loss и все 12,363 gradient elements. Два Intel Xeon 8573C runner также дали одинаковые результаты между собой. Значит, расхождение устойчиво связано с классом CPU, а не с номером runner/слота.

### 3. AMD vs Intel: первая точка расхождения найдена

- На идентичных inputs AMD и Intel дали разные logits: совпали 271 из 1,280 значений; max absolute delta `5.7220459e-6`, mean `8.8801e-7`. Value outputs совпали 35/128; max delta `6.3330e-8`. Selected log probabilities max delta `6.6757e-6`; entropy max delta `8.3447e-7`.
- Policy gradients уже различаются на этом одном фиксированном backward pass: первый policy layer max delta `1.2666e-7`, mean `3.8395e-8`; второй policy layer max delta `2.2352e-8`, mean `3.6052e-9`; action layer max delta `3.3528e-8`, mean `3.3252e-9`. Value gradients различаются ещё меньше (порядка 1e-9). `value_loss` и `total_loss` совпали точно; `policy_loss` отличается на `2.9802e-8`.
- Это доказывает, что cross-CPU divergence возникает уже в Torch forward/backward numeric path до PPO optimizer и до environment rollout. Следовательно, одного контроля seed, rollout RNG и environment determinism недостаточно. Малые численные отличия в logits/gradients могут накапливаться и усиливаться за тысячи PPO updates, объясняя большие различия финальных policy weights.
- По текущим данным нельзя утверждать, какой именно низкоуровневый backend/ядро даёт различие: фикс-input audit использовал ATen DEFAULT, OpenBLAS Haswell и MKLDNN disabled, но ещё не изолировал OpenBLAS от внутренних Torch GEMM/CPU kernels. Это следующий предмет абляции.

### 4. Следующий контроль — Run #440, OpenBLAS Katmai/Core2

- Добавлен отдельный job `fixed-input-cpu-gradient-katmai-audit`, marker `[cpu-fixed-input-gradient-katmai-audit]`. Он повторяет тот же fixed-input audit и ту же исходную policy, но меняет только `OPENBLAS_CORETYPE=CORE2` (runtime API ранее показывал для этого значения effective architecture `Katmai`). ATen остаётся DEFAULT, NumPy X86_V2, MKLDNN false, один поток.
- Цель — проверить, исчезает ли AMD/Intel fixed-input difference при максимально консервативном OpenBLAS path. Если сохраняется, OpenBLAS не единственный источник; следующий шаг — добавить `torch.__config__.show()/parallel_info()` и изолировать ATen GEMM implementation/portable scalar reference.
- Run #440 / ID `51626588970` зарегистрирован; Environment tests выполняются. Артефактов и научных результатов пока нет.

### 5. Защита проекта

- Рабочая ветка остаётся `feature/core-evolution`; Main HEAD остаётся `b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6`. Production и browser simulation не менялись.
- Использован только immutable Run357 Reptile policy source. Скрипт только читает checkpoint; optimizer steps=0, environment steps=0, training=false, checkpoint_modified=false. Адаптированные Run434/435 artifacts не продвигались; DAgger round3 frozen; acceptance gate не менялся; V3 Stage A не запускался.


---

## Section 289 — 2026-12-24: Run #440 подтвердил, что смена OpenBLAS core не меняет Torch fixed-input divergence

### 1. Run #440 завершён

- Run #440 / ID `51626588970`, commit `2d08fe06006ce1fcb9299f57574df0bf4ea0076d81c3d5984398736ff02fcb07`, conclusion SUCCESS.
- Environment tests завершились SUCCESS; все четыре `fixed-input-cpu-gradient-katmai-audit` matrix jobs завершились SUCCESS.
- Все четыре artifact ZIP скачаны. Для каждого `zipfile.testzip()=None`; JSON и NPZ читаются; SHA-256 файла совпал с GitHub artifact digest.

| Slot | CPU model | Artifact ID | Size (bytes) | SHA-256 |
|---|---|---:|---:|---|
| a | AMD EPYC 9V74 80-Core | 17784524336 | 61362 | `56934951555d815b09bff08968a0fb891067cb937ad522c67ed46275fefe75cf` |
| b | Intel Xeon Platinum 8573C | 17784519402 | 61378 | `b0dcd9d45d5632bfa2ec2cbccb8665b2692a123c4d22b977de74121f2f0e2610` |
| c | AMD EPYC 9V45 96-Core | 17785356270 | 61362 | `cddf9a00fc95ccabfedb060521e09eeb2a13bd70ab77e4ed73124fe21052e9d1` |
| d | Intel Xeon Platinum 8573C | 17784858281 | 61378 | `a668f60900a6db3463ba081fb85a092af63fb9840cbdc1b17b253a5faad10da9` |

### 2. OpenBLAS ablation: результат однозначный

- Единственное намеренное отличие от Run #439 — `OPENBLAS_CORETYPE=CORE2`; threadpoolctl/runtime сообщает effective OpenBLAS architecture `Katmai`. ATen остаётся DEFAULT, NumPy X86_V2, MKLDNN disabled, один поток; исходный policy state hash тот же: `0de68f9cca4cb5d75354409cccf34ad11a5fff74ff8257700cd73bdec504ad7f`.
- Сравнение всех 20 массивов NPZ между Run #439 (OpenBLAS HASWELL) и Run #440 (OpenBLAS CORE2/Katmai) показало точное побитное совпадение на каждом CPU class: AMD EPYC 9V74 — 20/20 массивов, max delta 0; Intel Xeon 8573C — 20/20 массивов, max delta 0. Дополнительные AMD EPYC 7763 и EPYC 9V45 также совпали со всем AMD-профилем Run #440 — 20/20 массивов.
- Следовательно, изменение OpenBLAS core type с HASWELL на CORE2/Katmai не меняет результаты этого Torch forward/backward path. Это сильное отрицательное свидетельство против OpenBLAS как источника измеренного расхождения. Вывод ограничен проверенным workload и установленными библиотеками; он не доказывает, что OpenBLAS никогда не влияет на другие части проекта.
- Между AMD и Intel расхождение сохраняется при обоих OpenBLAS core settings. На идентичном fixed batch logits отличаются в 1009 из 1280 элементов; max absolute delta `5.7220459e-6`, mean `8.8801e-7`. Values отличаются в 93/128 элементов, max delta `6.3330e-8`. Policy gradients также различаются; например, первый policy layer max delta `1.2666e-7`, action layer max delta `3.3528e-8`. Value loss и total loss совпадают, policy loss отличается на `2.9802e-8`.
- Наиболее вероятная область для дальнейшей изоляции — ATen/PyTorch CPU GEMM и связанные CPU kernels, а не OpenBLAS dispatch. Это пока локализация на уровне вычислительного стека, не доказательство конкретного kernel.

### 3. Следующий безопасный этап

1. Снять `torch.__config__.show()`, `torch.__config__.parallel_info()`, linked BLAS/LAPACK/build flags и runtime symbol map на тех же runner.
2. Добавить диагностическую абляцию с Torch matmul/linear изолированно от OpenBLAS, сравнить отдельные операции и portable scalar reference на одном фиксированном batch.
3. Только после определения конкретного источника решать, можно ли добиться cross-CPU bitwise reproducibility или требуется зафиксировать один CPU/backend для научных сравнений.
4. Не менять acceptance gate и не трактовать совпадение loss/mean metrics как полную воспроизводимость.

### 4. Защита проекта

- Работа продолжалась только в `feature/core-evolution`. Main HEAD остаётся `b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6`; Production и browser simulation не менялись.
- Использован только immutable Run357 Reptile source. Audit read-only: optimizer steps=0, environment steps=0, training=false, checkpoint_modified=false.
- Reptile не продвигался; DAgger round3 остаётся frozen; acceptance gate не менялся; V3 Stage A не запускался.

---

## Section 290 — 2026-12-24: ATen build/runtime audit и synthetic forward/backward reproduction

### 1. Исправление инфраструктуры и Run #4

- Первая версия установки зависимостей завершилась инфраструктурной ошибкой: `threadpoolctl` искался только в PyTorch CPU index. Исправлено разделением установки: PyTorch CPU wheel из официального CPU index, NumPy и threadpoolctl — из обычного package index.
- Отдельный workflow `.github/workflows/aten-cpu-kernel-audit.yml` отделён от большого embodied-agent workflow, чтобы результаты диагностики были видны как самостоятельные jobs.
- Run #4 / ID `51648468353`, commit `0586ef59f7d9d25b92be7e003a48e04bdbbff88f0ddc32de0d6217fb48201f6b`, conclusion SUCCESS; 4/4 matrix jobs SUCCESS.
- Четыре ZIP проверены независимо: SHA-256 совпал с GitHub digest, `zipfile.testzip()=None`, JSON и NPZ читаются.
- CPU: AMD EPYC 7763, Intel Xeon 6975P-C, Intel Xeon Platinum 8573C, AMD EPYC 9V45. Runtime: PyTorch `2.16.0+cpu`, NumPy `2.4.6`, ATen CPU capability DEFAULT, один Torch/OpenMP/MKL thread, MKLDNN выключен в runtime.
- Все 9 зафиксированных операций побитно совпали между всеми четырьмя runner: `mm`, `matmul`, `addmm`, Linear 25→64, MM/Linear 64→64 и scalar-reference slice. Max delta по всем парам и массивам = 0. Этот тест отдельно не включал backward и не воспроизводил policy loss graph.

| Slot | Artifact ID | Size | SHA-256 |
|---|---:|---:|---|
| a | 17793497134 | 103937 | `cfb39cc1b5d058ac422dcd2673c11f0c106b4a8256f44e3ae490177fbc46bf8b` |
| b | 17793003297 | 103993 | `d9e8c1e4a643acbf7fdfe5f374632676d2c645efbaa3493fd2129f5066c313b3` |
| c | 17793407260 | 104048 | `d1c9632faf14f09a14e48d224cba571a18354e4332c26ef3674b290165638cb2` |
| d | 17793810860 | 104045 | `415967805d620d27c7c18f04bda20a7558ad165a304c245a2f3edd8398626312` |

### 2. Run #6 — синтетический forward/backward

- Run #6 / ID `51648807321`, commit `2d3670a3792d6c6cae28210c6e6d69dc4cdf002f3b863734cc0612e08a647b56`, conclusion SUCCESS; 4/4 jobs SUCCESS.
- Синтетическая policy/value сеть повторяет структуру 25→64→64 с Tanh, action head 64→10 и value head 64→1. Веса и batch созданы детерминированной целочисленной арифметикой; checkpoint не загружался.
- Все 28 сохранённых forward/loss/backward массивов побитно совпали на четырёх runner. Однако все четыре runner оказались AMD (EPYC 9V45/9V74/7763); это проверка повторяемости внутри AMD, не межвендорный тест.

| Slot | Artifact ID | Size | SHA-256 |
|---|---:|---:|---|
| a | 17793309774 | 307278 | `733ee415b6787545e7cc4477eda02b69be5f8ff0c902e4415f299a6fa0858c10` |
| b | 17794356077 | 307264 | `4442598e80b0c9ab109ad0fb65edecc46d1d059f5d804f8b23bf140fd2372f13` |
| c | 17794235798 | 307190 | `0456db4a7fc4fa3bf54e6919ccd4b2fbc8bffeb1623d83ccee2837fdbe5d1120` |
| d | 17792729414 | 307280 | `25081bed541c77220dfebb12f1cda542ca8298ea25fb41674b03e5a1fccabc64` |

### 3. Run #7 — межвендорное расхождение подтверждено на синтетической сети

- Run #7 / ID `51649065267`, commit `bbf2b77f5bfd40606cb745f3badb5e88ee6b969c7969e358a5e838c8edd2208c`, conclusion SUCCESS; 8/8 jobs SUCCESS.
- CPU matrix: 6 AMD runner (EPYC 9V45/9V74/7763) и 2 Intel runner (Xeon 6975P-C, Xeon Platinum 8573C). Все artifacts проверены по GitHub digest, локальному SHA-256 и ZIP integrity; JSON/NPZ читаются.
- Все 28 массивов совпали побитно внутри AMD-группы; все 28 совпали внутри Intel-группы. Между AMD и Intel расхождение воспроизвелось на синтетической сети: logits отличаются в 979/1280 элементов, max delta 1.4305115e-6; policy/value gradients отличаются, max delta до 5.96e-8 для value-head bias.
- Это подтверждает, что расхождение не требует конкретного checkpoint: оно возникает и на фиксированных синтетических параметрах при одном PyTorch build/runtime. На этом этапе first divergent tensor был hidden activation после первой Tanh, но pre-activation ещё не сохранялись.

### 4. Run #9 — первая локализация divergence по pre-activation

- Run #9 / ID `51649351176`, commit `f1a47f49db15ee18e0ae32281c74d4f6b05f8b3ce541535f09c10eaab2793ea6`, conclusion SUCCESS; 8/8 jobs SUCCESS.
- Matrix: 6 AMD и 2 Intel; 33 массива на runner. Все 8 ZIP прошли SHA-256/digest и ZIP integrity; JSON/NPZ читаются.
- Впервые сохранены linear pre-activations отдельно от Tanh. `policy_linear_1` и `value_linear_1` побитно одинаковы между AMD и Intel. Первые различия появляются после `torch.tanh`: policy hidden-1 отличается в 120/8192 значений, value hidden-1 — в 113/8192; max absolute delta 5.9604645e-8.
- Дальнейшие linear outputs, logits, losses и gradients наследуют это малое различие. Это локализует начало расхождения в activation path первой Tanh, а не в первом GEMM. Конкретный внутренний kernel пока не доказан.

| Slot | CPU | Artifact ID | Size | SHA-256 |
|---|---|---:|---:|---|
| a | AMD EPYC 9V45 | 17793763403 | 429607 | `e2beac8290c190425eb0e5e994c2d46545c1954c119410ae87668031262fd1c3` |
| b | AMD EPYC 9V74 | 17793811567 | 429588 | `a09723231197fb2d7904fc62c78385610a47f8508f3147c84b7e5ae13f387160` |
| c | AMD EPYC 9V74 | 17792319720 | 429520 | `c742e2046ac7c7a64638b6ab5162835527120db1a891b80a40e7e56fae261992` |
| d | AMD EPYC 9V45 | 17793668830 | 429607 | `bcbee8f067cf3d6315b8ded46e1626174f93686962f9c36388fea3d75d987e50` |
| e | AMD EPYC 9V45 | 17793732193 | 429605 | `25ea0571e55575421bfc8dece5950e17cfd0aeaaa8b57cb3685c039e46940b17` |
| f | Intel Xeon 6975P-C | 17794097644 | 429527 | `8463355d422bcf2aeb04d0828daba1b5f5668e7c186fc2ad8bd925fea35742d8` |
| g | Intel Xeon 6975P-C | 17794305680 | 429518 | `ed1b2cb919a5627fb1a22f9a0e8eeed466a534952582ce191a9a31f7920a5e7b` |
| h | AMD EPYC 9V45 | 17793363225 | 429605 | `344ee0745d76f8256d6b8b933d9b3e6806f9c89073305b6e5bcab6c3206818f5` |

### 5. Run #11 — Tanh cross-check against independent references

- Run #11 / ID `51649620414`, commit `15b9f4655e4ec5c3d37c9fa74d1a64c8e494ec7265d275616f8ecd2ab90304ce`, conclusion SUCCESS; 8/8 jobs SUCCESS.
- Matrix: 6 AMD и 2 Intel; all 8 ZIP artifacts validated against GitHub SHA-256 digest and local SHA-256, `zipfile.testzip()=None`, JSON/NPZ parse successful.
- Cross-vendor `torch.tanh` outputs differ, but both independent references — NumPy `tanh` and scalar Python `math.tanh` — are bitwise identical across AMD/Intel for the same pre-activation inputs. NumPy and scalar reference arrays also match each other exactly. For policy hidden-1, Torch Tanh differs in 120/8192 values; for value hidden-1, 113/8192; max delta 5.9604645e-8.
- Within each vendor, results remain bitwise stable. This strongly points to PyTorch/ATen Tanh implementation or its CPU-specific vector math path, rather than matrix multiplication or the scalar math reference. It is not yet proof of the exact source file/kernel.
- All runner reports use PyTorch `2.16.0+cpu`, NumPy `2.4.6`, ATen capability DEFAULT, and identical `torch.__config__.show()` SHA-256 `2fa81cae9d5b91288bac79f6b339f9d76adad3e94ad30fb459e6dee02a656ccb`; `parallel_info` SHA-256 `04c9637035c058156ed52be602b1e48f4ba41628c0f932fcc7c075b1cd96dc75`.

| Slot | CPU | Artifact ID | Size | SHA-256 |
|---|---|---:|---:|---|
| a | AMD EPYC 9V74 | 17793048387 | 481705 | `5de84628dd84131f3527744182cfbbaff5bc61151f14f711bd8e9c448f703907` |
| b | AMD EPYC 7763 | 17792614308 | 481636 | `b1b4c2b38ae78eb883eb4d13a376c9daa4c3ff64a0bd937f02164312bc8c3c5c` |
| c | Intel Xeon 6973P-C | 17794315941 | 490746 | `8499ad6b9f303cd8cf1c6993b36fbdeb2bf60a6ffd0ba38ef0323ae19011c623` |
| d | AMD EPYC 9V45 | 17794312361 | 481722 | `403bc4ec5cb1cc386c8a00aeddce2c0676ff344856e5ca4b55b1cd58d3a694e3` |
| e | AMD EPYC 9V74 | 17794575676 | 481708 | `1f3bb0e053f1005f483d636c96804eb749018f49dba92d332b813d1cf5d3cb58` |
| f | AMD EPYC 7763 | 17793448467 | 481635 | `a370f7cc1ed4885ffdaf64c12f1fff9074d4e3155538db7cacc1fd59206defdc` |
| g | AMD EPYC 7763 | 17793584577 | 481708 | `a8dac09a2c4c790867821f8cfeef1a369b36c412875271481418d4313dc9d9c1` |
| h | Intel Xeon 6975P-C | 17792674058 | 490809 | `d6d6b6d9723c03752c6be411d323bbacfeeebda242363a4023c8830fdbc0fbc2` |

### 6. Уточнение к Section 289: OpenBLAS не был Torch GEMM backend в этом audit build

- Section 289 корректно зафиксировал, что смена `OPENBLAS_CORETYPE` не меняла проверенные outputs Run #439/#440, но прежнее предположение, что это изолировало Torch GEMM backend, было слишком сильным.
- `torch.__config__.show()` в текущем audit build явно сообщает `BLAS_INFO=mkl`, `USE_MKL=ON`, oneAPI MKL 2026.2; `torch.__config__.parallel_info()` сообщает MKL и OpenMP, каждый в один поток. `threadpool_info()` дополнительно видит NumPy OpenBLAS 0.3.31. Это разные runtime stacks: OpenBLAS относится к NumPy, а PyTorch wheel собран с MKL.
- Поэтому изменение `OPENBLAS_CORETYPE` в прежнем тесте не являлось контролируемым переключением Torch GEMM backend. Предыдущий отрицательный вывод по OpenBLAS нужно ограничить: env ablation не менял Torch результаты, но сам по себе не локализовал backend PyTorch. Новый тест отдельно показывает, что первые linear pre-activations совпадают, а divergence появляется после ATen Tanh.

### 7. Следующий безопасный шаг

1. Исследовать ATen Tanh CPU implementation и dispatch: сравнить supported CPU capability settings, версии PyTorch и отдельные unary ops на одинаковых pre-activation inputs.
2. Проверить, совпадает ли Tanh divergence при изменении размеров/выравнивания batch и при одиночном tensor element vs batched vector path.
3. Только после локализации тестировать portable differentiable replacement; NumPy/scalar references сейчас только диагностические и не являются готовой заменой для autograd.
4. Не менять acceptance gate, training recipe, checkpoint или promotion path до решения проблемы reproducibility.

### 8. Защита проекта

- Все изменения — только в `feature/core-evolution`. Main, Production, browser simulation и original checkpoints не менялись.
- Все перечисленные аудиты read-only: optimizer steps=0, environment steps=0, training=false, checkpoint_loaded=false, checkpoint_modified=false.
- Reptile не продвигался; DAgger round3 frozen; acceptance gate не менялся; V3 Stage A не запускался.

---

## Section 291 — 2026-12-24: ATen dispatch-mode ablation (DEFAULT vs AVX2)

### 1. Run #15 — complete 16-job matrix

- Run #15 / ID `51650497074`, commit `7e1122e00eb46ea8957642df03e997678a0b2ede9f6ab216b01feb0ac865959e`, conclusion SUCCESS; 16/16 jobs SUCCESS.
- Матрица: 8 runner с `ATEN_CPU_CAPABILITY=default` и 8 с `ATEN_CPU_CAPABILITY=avx2`; все 16 ZIP artifacts загружены, SHA-256 совпал с GitHub digest, `zipfile.testzip()=None`, JSON/NPZ читаются.
- DEFAULT: 6 AMD + 2 Intel. AVX2: 7 AMD + 1 Intel. PyTorch `2.16.0+cpu`, NumPy `2.4.6`; один thread, MKLDNN выключен в runtime.
- В каждом dispatch режиме результаты побитно одинаковы внутри AMD-группы и внутри Intel-группы. Межвендорное расхождение сохраняется при обоих режимах: первые linear pre-activations одинаковы, а Tanh hidden-1 расходится в 120/8192 policy значений и 113/8192 value значений; max delta 5.9604645e-8. Logits расходятся в 979/1280 элементов, max delta 1.4305115e-6.
- Tanh outputs на одном CPU family не изменились при переключении DEFAULT↔AVX2: AMD hash одинаков, Intel hash одинаков. Значит переключение этих двух ATen dispatch modes само по себе не устраняет первую межвендорную Tanh-разницу.
- При этом DEFAULT↔AVX2 на одном и том же AMD runner меняет downstream softmax/log-softmax path: для EPYC 9V74 `log_probabilities` отличаются в 286/1280 значений (max 4.7683716e-7), `probabilities` — в 565/1280 (max 5.9604645e-8), entropy — в 35/128 (max 3.5762787e-7), total loss — на 2.9802322e-8. Аналогичная картина на EPYC 7763. Linear outputs, Tanh outputs и logits при этом совпадают между двумя режимами на одном CPU.
- Вывод: воспроизводимость зависит как минимум от двух отдельных участков: межвендорное расхождение впервые видно в ATen Tanh; выбор CPU dispatch влияет на последующие log-softmax/softmax/reduction и gradients даже при одинаковых logits. Точные исходные kernel/function ещё не доказаны.

| Capability | Slot | CPU | Artifact ID | Size | SHA-256 |
|---|---|---|---:|---:|---|
| default | a | AMD EPYC 7763 | 17795170059 | 481636 | `2fc3bd1d61656aee5396336f4d0e1f98bf8ffae57d4d865c670809a41a56eaea` |
| default | b | Intel Xeon 6975P-C | 17795200488 | 490812 | `89db4a04681742288e79111443bb1d7c607be9520041019a28895b7600a2b7c0` |
| default | c | AMD EPYC 9V74 | 17793963139 | 481708 | `d1abbf6e9ecf8bc963fb0bc6ef9089f940a8045829f51807a36d5f5c6d86cb77` |
| default | d | AMD EPYC 7763 | 17793499162 | 481636 | `419255a327c66ee9ee0ad2c1cddb2d253e2fb59d288a579cf4e020bca65e6fff` |
| default | e | Intel Xeon 6973P-C | 17794156901 | 490746 | `289039fcc22cd2462985b2cce9666013e46751325b05c383e6f06864712da809` |
| default | f | AMD EPYC 9V74 | 17794353507 | 481637 | `960b4085921e262feadfbd9d0424628b47ee1ecca7f7a70bb445cf714b36901b` |
| default | g | AMD EPYC 9V74 | 17794531675 | 481705 | `b59be0e551795e5cb8d452e583afb998b7d136ec461da13a280c58ace725a920` |
| default | h | AMD EPYC 7763 | 17794876597 | 481636 | `2fc3bd1d61656aee5396336f4d0e1f98bf8ffae57d4d865c670809a41a56eaea` |
| avx2 | a | AMD EPYC 9V45 | 17794775661 | 481734 | `515ce3b2c692fb2fee2b9772f42d62c88eefd0be419f07746c3359b5d76edfac` |
| avx2 | b | AMD EPYC 9V45 | 17794146876 | 481736 | `c5dccf0319982dbe034382cccd31c4dae20eced7e6878085278259109975397b` |
| avx2 | c | Intel Xeon Platinum 8573C | 17795210388 | 490655 | `cb2454c705b029acb319541eb9f1f84cce9b4c2ffe49bbfab343340ae2e4d72c` |
| avx2 | d | AMD EPYC 7763 | 17794156920 | 481649 | `8ed24926a83351073f9510f754b0d5a32a0d0f1a4d1bebac1a6b3006a1bdd4be` |
| avx2 | e | AMD EPYC 9V74 | 17793373405 | 481717 | `9658eb7183f0a1b6db63c4ae0561eb7ad3536197c70a3683bc34f9db7f27deee` |
| avx2 | f | AMD EPYC 7763 | 17793238720 | 481649 | `f7377b514f92693a2e4b1153a17475ed18e938fe3dd13165c483b7576e9172ac` |
| avx2 | g | AMD EPYC 9V74 | 17795165017 | 481717 | `9349e0408ff9ed5b0a7b2913a166f758c39ced0c11cdca3ed59bd9d09c21b15e` |
| avx2 | h | AMD EPYC 7763 | 17794451303 | 481648 | `3a4c9e0852faca4f58e07998855cd2da637ee2364bed555dd2210d920dac2426` |

### 2. Infrastructure note

- Run #14 completed successfully but the workflow artifact upload path did not include the new capability subdirectory, so its outputs were not retained as artifacts and were not used for scientific conclusions.
- Corrected upload path to include both capability and slot; Run #15 is the validated rerun with all 16 artifacts present.

### 3. Next diagnostic steps

1. Keep the existing fixed pre-activation arrays and separately audit ATen `tanh`, `log_softmax`, `softmax`, and entropy reduction with identical input tensors.
2. Compare default/AVX2 within identical CPU model, and compare AMD/Intel under the same capability; avoid conflating the activation and normalization effects.
3. Inspect the PyTorch 2.16 CPU implementation and vector math dispatch before considering a replacement. NumPy/scalar math outputs are diagnostic references only; do not insert them into the differentiable training path.
4. No optimizer, environment, training, or checkpoint writes. No change to acceptance gate, DAgger reference, Reptile promotion, or V3 Stage A.

### 4. Safeguards

- Work remains only on `feature/core-evolution`; Main, Production, browser simulation, and original checkpoints remain untouched.
- optimizer steps=0; environment steps=0; training=false; checkpoint_loaded=false; checkpoint_modified=false.
- Reptile not promoted; DAgger round3 remains frozen; acceptance gate unchanged; V3 Stage A not started.

---

## Section 292 — 2026-12-24: isolated ATen softmax/log-softmax/reduction audit

### 1. Run #20 — fixed-input normalization matrix

- Run #20 / ID `51651154050`, commit `f9b21b005356195f418f7b614497a2bf770b9ec9b45aad8364cc9e177a571810`, conclusion SUCCESS; 16/16 jobs SUCCESS.
- 8 DEFAULT + 8 AVX2 runners. Все 16 ZIP содержат три аудита (build/forward, synthetic backward, isolated normalization), проверены по GitHub digest и локальному SHA-256; `zipfile.testzip()=None`, JSON/NPZ читаются.
- CPU: DEFAULT — 7 AMD + 1 Intel Xeon Platinum 8370C; AVX2 — 8 AMD. PyTorch `2.16.0+cpu`, NumPy `2.4.6`, один thread, MKLDNN выключен в runtime.
- Normalization test использует фиксированный tensor logits 128×10, созданный целочисленной арифметикой независимо от сети и checkpoint. Сохраняются native `torch.log_softmax`, `torch.softmax`, shifted exp/sum, manual Torch decomposition, NumPy и scalar Python references, entropy.

### 2. Подтверждённые результаты

- Внутри DEFAULT-группы все AMD runner дали побитно одинаковые normalization arrays. Внутри AVX2-группы все AMD runner также побитно одинаковы.
- На одинаковом CPU model переключение DEFAULT↔AVX2 меняет native normalization outputs даже при идентичном fixed logits:
  - EPYC 9V74: `torch_log_softmax` — 188/1280 различий, max 2.3841858e-7; `torch_softmax` — 675/1280, max 5.9604645e-8; entropy — 62/128, max 4.7683716e-7.
  - Та же картина с теми же counts/max на EPYC 7763 и EPYC 9V45.
  - Значит capability mode влияет на native log-softmax/softmax/reduction независимо от Tanh и GEMM.
- При одном и том же DEFAULT режиме Intel Xeon Platinum 8370C и AMD outputs native `torch_log_softmax`, `torch_softmax` и entropy совпали побитно на fixed logits. Manual decomposition `max → exp → sum → log` отличается в `torch_manual_log_softmax`, что указывает на различие составных unary/reduction ops, а не native log-softmax output.
- NumPy и scalar Python reference arrays совпадают побитно между runner и dispatch modes. ATen outputs от них отличаются на малые величины:
  - DEFAULT: log-softmax 250/1280 элементов, max 2.3841858e-7; softmax 640/1280, max 5.9604645e-8; entropy 68/128, max 4.7683716e-7.
  - AVX2: log-softmax 161/1280, max 2.3841858e-7; softmax 594/1280, max 2.9802322e-8; entropy 16/128, max 2.3841858e-7.
- Эти результаты уточняют Section 291: межвендорная первая разница в policy graph начинается на Tanh; normalization dispatch mode — отдельный источник битовых различий в последующих операциях даже при неизменных logits. В DEFAULT fixed-input normalization native output между единственным Intel runner и AMD совпал, поэтому не следует автоматически приписывать весь предыдущий cross-vendor delta softmax.

| Capability | Slot | CPU | Artifact ID | Size | SHA-256 |
|---|---|---|---:|---:|---|
| default | a | AMD EPYC 7763 | 17795575285 | 493323 | `7196ff26644ab6abebe55b41291c32a6b2f5585b0fa9710df4c613af9e5c8931` |
| default | b | AMD EPYC 7763 | 17795380272 | 493323 | `5edf7fd28004cd33f7337c8759088772cf7a476245a9fb1d18de49f54131c06e` |
| default | c | AMD EPYC 9V74 | 17794298043 | 493394 | `1688c93a20f48f6d18d01c7f095a9c32d76b00a4e7199cd6a2ce35bd5f44918a` |
| default | d | Intel Xeon Platinum 8370C | 17794577362 | 502368 | `7ebadafb985c037bda1b760359712353192776ae7fc0c8042af436f179f31f28` |
| default | e | AMD EPYC 7763 | 17794012831 | 493323 | `9f7ca60dd07601ba83616e5c01253a74e3cd0f87bd60812f7a0d0065daa85cf2` |
| default | f | AMD EPYC 9V74 | 17793883906 | 493394 | `630e40d138a2bb77eab44891943a380176abe11c782e5d7a5a169ec8182f8f37` |
| default | g | AMD EPYC 9V45 | 17794003746 | 493413 | `4de7f04dee3bff76cd554a166b10338f5744e7ea8af768eb84e990c5bf4e4b44` |
| default | h | AMD EPYC 7763 | 17795160441 | 493324 | `76b9b8925224c321dd71d5efe2fedd470d19dd799d6152e2e35899a7ddb2bc2d` |
| avx2 | a | AMD EPYC 9V74 | 17794258355 | 493140 | `39569d34ab020d7b204f5fb46dcb8c5bafb36096c86fa0b32945f5e0a832b34f` |
| avx2 | b | AMD EPYC 7763 | 17795130459 | 493072 | `a3fde6693da0d668e7e9e998c6cdffaeacb5844a29c2db922ec7ef339537b962` |
| avx2 | c | AMD EPYC 7763 | 17794247307 | 493071 | `672a5abd411739d09c7bfb8d704050873673d7a634cbf8a89521b23541cce881` |
| avx2 | d | AMD EPYC 7763 | 17793604641 | 493071 | `8cb2441ce19639ceecde43fed1b924216b1144943759556b9c3026103b83cf0f` |
| avx2 | e | AMD EPYC 9V74 | 17794711433 | 493143 | `84e11d5aa9cbd2b610bbc8916350fe682452bc3553da76f26caf19f79c0fd44f` |
| avx2 | f | AMD EPYC 9V45 | 17795061860 | 493157 | `e68e5a7d6d3bcb1c94c2100a8f63259be2104be99c6cb5fd62718111af794429` |
| avx2 | g | AMD EPYC 9V74 | 17795390558 | 493143 | `d5a50bee62dc5a871729d9e80b9dfbd166c449c22a2f8c00945e3d855a166252` |
| avx2 | h | AMD EPYC 7763 | 17794444096 | 493072 | `852cec0f48d58738dd0ddd90ed98d3c4d01f72327419cdd1f40c74098302739d` |

### 3. Следующий безопасный шаг

1. Разделить native `log_softmax`, `softmax`, entropy reduction и backward kernels в отдельных фиксированных тестах; проверить row widths, alignment и batch sizes, включая размер 1.
2. Сравнить DEFAULT/AVX2 на одном CPU и AMD/Intel при одинаковом capability; отдельно учитывать native op и ручную decomposition.
3. Исследовать PyTorch 2.16 CPU vector math implementation (включая SLEEF/Vec paths) для Tanh, exp и log. Источник kernel ещё не подтверждён экспериментом, поэтому пока не менять training code.
4. Не вводить NumPy/scalar reference в autograd path без отдельного проверяемого differentiable implementation и benchmark.

### 4. Safeguards

- Все изменения только на `feature/core-evolution`; Main, Production, browser simulation и original checkpoints не менялись.
- optimizer steps=0; environment steps=0; training=false; checkpoint_loaded=false; checkpoint_modified=false.
- Reptile not promoted; DAgger round3 frozen; acceptance gate unchanged; V3 Stage A not started.

---

## Section 293 — 2026-12-24: Tanh shape/scalar-path and libc comparison

### 1. Run #27 — shape/layout matrix

- Run #27 / ID `51652023135`, commit `74c8d736e5d38fbdd9b1b3d11d5b5d2dd2a610268184c0022b7e42c90ed29b9c`, conclusion SUCCESS; 16/16 jobs SUCCESS.
- 8 DEFAULT + 8 AVX2 runners. Все 16 ZIP artifacts проверены по GitHub digest и локальному SHA-256; ZIP integrity успешна, JSON/NPZ читаются.
- CPU matrix включала AMD и Intel в обоих capability режимах. Внутри каждого capability результаты Tanh побитно совпали внутри AMD-группы и внутри Intel-группы.
- Проверены размеры 1,2,3,4,7,8,9,15,16,17,31,32,33,63,64,65,127,128,129,256,1024, а также contiguous и transposed 2D layouts.
- Межвендорная разница зависит от значений входа, а не от появления batch/vector path на размере 127: первые 125 элементов совпадают; первый отличающийся элемент — index 125. Для 127/128/129 элементов — 1 различие (max 2.9802322e-8); для 256 — 5 различий; для 1024 — 24 различия (max 5.9604645e-8). Это опровергает раннюю гипотезу о простом пороге векторизации по длине.
- Этот run не содержал one-element Torch-call vs batch comparison; он показал только, что расхождения привязаны к отдельным значениям входа.

| Capability | Slot | CPU | Artifact ID | Size | SHA-256 |
|---|---|---|---:|---:|---|
| default | a | AMD EPYC 7763 | 17795546503 | 505084 | `7835b962a834b031c56ca9dbb2e790fe7580a6a25fcbe5dd212cb970fdbd9507` |
| default | b | AMD EPYC 7763 | 17795192728 | 505084 | `ab5db41296f7a699e06532ecd82132071eeb330e6e3db4e796d4dbdc13b5db78` |
| default | c | Intel Xeon Platinum 8370C | 17795665988 | 521012 | `9d5a20612151fce84798a2543e6e58abf062d0512f95bb1534ef488e7e3b2f13` |
| default | d | AMD EPYC 7763 | 17795465880 | 505083 | `6f053921ba5d8e1ff3259c79b485b1e427abdac242a9627b4a42a28d03fa7980` |
| default | e | Intel Xeon Platinum 8370C | 17795710850 | 521010 | `6a05338643a577d00b135bdc8f8b26522be722859513a2bbc9652f75aa11530f` |
| default | f | Intel Xeon 6973P-C | 17795272497 | 521009 | `349f9ee9a351c45d9187ef0738a85f685425c075c711522f1bb9ff4f68df61ad` |
| default | g | Intel Xeon 6975P-C | 17794624747 | 521072 | `0e63a0451a7c36d2bcd36143272e68dc7e4ca6b059f76b43390a8c04bee0d956` |
| default | h | AMD EPYC 9V45 | 17793903507 | 505172 | `5049cac2f8436e78aa39d60427b4131142b3a319025adf7d30b6220e250808b0` |
| avx2 | a | Intel Xeon Platinum 8370C | 17795302294 | 520723 | `aeb018a917d9c638937a52125b4efc15b1bea5cce137c074e1d8c6bb345e7fb8` |
| avx2 | b | AMD EPYC 9V45 | 17793474420 | 504911 | `a9470b9a62b991bb96b8e7092cd13e8836cca3e538e28a5d152ac27e538a6a65` |
| avx2 | c | AMD EPYC 9V74 | 17794578203 | 504894 | `c2088c010113f31c2a53be0ff44ac6027fdfaa5b432615ded165cfa754f0ac9d` |
| avx2 | d | Intel Xeon Platinum 8573C | 17793793758 | 520778 | `792eabbdda399e2d29122bd5607073c897e8d1d33cd5ada11b95634a47e3d0c1` |
| avx2 | e | AMD EPYC 7763 | 17795031268 | 504824 | `1720c50f61d6ab6f42b081238c88d3c3666a5829ea314bb303c7ca61e79e2c0c` |
| avx2 | f | AMD EPYC 9V45 | 17794731867 | 504913 | `1d6bfef93382f73b9c652da0ad2831740f764fb52a7b96fb96aa164a780bd90e` |
| avx2 | g | AMD EPYC 9V74 | 17794158227 | 504894 | `d8686c68037bab0c462c43c5f7fd708b318493a319dde6f3f250e18576556c1e` |
| avx2 | h | AMD EPYC 7763 | 17794722070 | 520778 | `792eabbdda399e2d29122bd5607073c897e8d1d33cd5ada11b95634a47e3d0c1` |

### 2. Run #29 — one-element calls and libc references

- Run #29 / ID `51652383877`, commit `c46b99c9bbc47b3a27c0a6f17180e82a1712aac62d330b3886acbb4193bd0dda`, conclusion SUCCESS; 16/16 jobs SUCCESS.
- 8 DEFAULT + 8 AVX2 runners. Все 16 ZIP artifacts проверены по GitHub digest и локальному SHA-256; ZIP integrity успешна, JSON/NPZ читаются.
- Добавлены отдельные массивы: batched `torch.tanh`, последовательность из 128 вызовов `torch.tanh` на one-element slices, NumPy Tanh, Python double `math.tanh`, libc `tanhf(float)` и libc `tanh(double)` с cast в float.
- На каждом runner batched `torch.tanh` и последовательность one-element Torch calls совпали побитно. Значит наблюдаемая разница не объясняется только размером batch или переходом между этими двумя формами вызова.
- Все AMD runner (DEFAULT и AVX2, EPYC 7763/9V45/9V74) дали побитно одинаковые результаты; Torch Tanh совпал с libc `tanhf`, libc double и NumPy на 128 фиксированных значениях.
- Два Intel AVX2 runner (Xeon 6973P-C и 6975P-C) дали побитно одинаковые результаты друг с другом, но для одного входа index 125 (`x=0.3005637`) Torch Tanh вернул float на 1 ULP ниже libc `tanhf`/double/NumPy. На остальных 127 значениях совпадение. Этот single-value discrepancy согласуется с прежними shape probes: первые расхождения появляются при добавлении именно этого значения в input sequence.
- Вывод: межвендорная Tanh-разница теперь сведена к конкретному входному значению и одному ULP на данной 128-элементной probe. Это указывает на различие в CPU math implementation/dispatch ATen Tanh, но ещё не доказывает конкретный внутренний kernel. Не менять модельный Tanh на NumPy/libm без проверки autograd backward и полного policy graph.

| Capability | Slot | CPU | Artifact ID | Size | SHA-256 |
|---|---|---|---:|---:|---|
| default | a | AMD EPYC 9V74 | 17794648297 | 505246 | `8f6fb42e17d70a4d51d1bd8a8798ceb7a0113151a04354b60973a03a1fa824fd` |
| default | b | AMD EPYC 7763 | 17795855691 | 505175 | `57f0b0da6ac5b4e57a3a7784e46e888a4eeac1dc18162a4b6b8dbccc82582476` |
| default | c | AMD EPYC 9V45 | 17795915388 | 505263 | `70dfb2ac90dc398c0708c8898c53c41d080588c08cebd93f7bd89ab348cbb27f` |
| default | d | AMD EPYC 9V45 | 17795236763 | 505263 | `b2c583361db119eb240ad43bfec42be09f16ec5c0a500e50c163648fc29dc9d2` |
| default | e | AMD EPYC 9V45 | 17794124699 | 505263 | `5a55463b10a5e09109b1698af2b1a0dce3df6b61b9fce0e270db6de21112aaf0` |
| default | f | AMD EPYC 9V45 | 17794673090 | 505263 | `acfbae19211ffdd5a1b0be22ba5d78a989a5c2da74c28264ada3c0e78d75f41c` |
| default | g | AMD EPYC 9V74 | 17795263126 | 505178 | `45a5b6d16e96c3284d58a08c96b7de1de3fca5fda03e92bdfb9d7d8eb54dc452` |
| default | h | AMD EPYC 9V74 | 17795556121 | 505249 | `47f0441c5dccd6e868c076dabe87d4dd37853a92882d3e973686fae27803d394` |
| avx2 | a | AMD EPYC 9V45 | 17795905414 | 505002 | `77f418bf64fdc2e765f41a79ac49ddb0b5fe237df00f180d6aea5a4cf41e3883` |
| avx2 | b | Intel Xeon 6973P-C | 17794038569 | 520807 | `dd03577e14cc76b82dcfe962a15ad9055fdeb95447d32c2995c69a0c3a63460e` |
| avx2 | c | Intel Xeon 6975P-C | 17794154671 | 520877 | `12e4c06ad456d6ab287895131745cfe30a57209ba91093a6c1890b49cc5de6a5` |
| avx2 | d | AMD EPYC 7763 | 17794774857 | 504916 | `7c1eac259354a01c25ac3031bb7208c4cecdfbbeb7d01ad723a429f21fdb9280` |
| avx2 | e | AMD EPYC 9V74 | 17795610968 | 504988 | `acffcb2cc83a53e201b010864f844ecc0289b26b9910078bf445a3f5c4c20517` |
| avx2 | f | AMD EPYC 9V45 | 17795172047 | 505002 | `77f418bf64fdc2e765f41a79ac49ddb0b5fe237df00f180d6aea5a4cf41e3883` |
| avx2 | g | AMD EPYC 9V45 | 17795317673 | 505004 | `f8f9290627fe8ac9bbdd38fe270459ab3b6cac9328842ac7e961faef0d9e1777` |
| avx2 | h | AMD EPYC 9V45 | 17795166998 | 505002 | `cb13257cf8cc147dacb947d6413b9d2d655170e9f066510776fd1b84c9e9f8a8` |

### 3. Next diagnostic steps

1. Сверить PyTorch 2.16.0 source и конкретную CPU Tanh dispatch registration для scalar и vector paths; подтвердить, какой путь использован на Intel и AMD.
2. Добавить probe с 0-D tensor и прямым C++ `std::tanh(float)` для того же единственного значения, затем проверить совпадение с libc `tanhf` и ATen.
3. Проверить backward Tanh gradient для этого значения и повторить fixed policy graph, чтобы установить, полностью ли одно-ULP отличие объясняет наблюдаемые policy/value gradient deltas.
4. Не менять training code, checkpoints, acceptance gate или promotion path до воспроизводимого portable fix.

### 4. Safeguards

- Все изменения только на `feature/core-evolution`; Main, Production, browser simulation и original checkpoints не менялись.
- optimizer steps=0; environment steps=0; training=false; checkpoint_loaded=false; checkpoint_modified=false.
- Reptile not promoted; DAgger round3 frozen; acceptance gate unchanged; V3 Stage A not started.


---

## Section 294 — 2026-12-25: сверка журналов с последним NEURO CORE workflow Run #450

### 1. Проверка актуального состояния GitHub Actions

- Последний основной workflow **NEURO CORE Embodied Agent Run #450**: ID `51652364914`, event `push`, branch `feature/core-evolution`, commit `8f12d0577c4d28c310efe5eb379f4960fe62b3fcef223dbcd0866e1cedf6b1b4`, дата `2026-12-24T19:24:27Z`, conclusion `success`.
- Существенная оговорка: Run #450 **не выполнял PPO/обучающий или исследовательский эксперимент**. Job `Environment tests` (ID `159661272051`) завершился SUCCESS; проверки unit tests, компиляции PPO v2 candidate scripts, self-repair write guard и Gymnasium environment checker прошли.
- Все условно запускаемые PPO/diagnostic jobs в Run #450 имели conclusion `skipped`; это ожидаемое условное пропускание, а не научный failure.
- Run #450 не создал artifacts (GitHub API вернул пустой список). Поэтому у него нет новых метрик, checkpoint или экспериментального результата, который можно было бы приписать Run #450.

### 2. Сопоставленный исследовательский запуск на том же участке истории

- Специализированный **NEURO CORE ATen CPU Kernel Audit Run #29**: ID `51652383877`, commit `c46b99c9bbc47b3a27c0a6f17180e82a1712aac62d330b3886acbb4193bd0dda`, conclusion SUCCESS; 16/16 read-only jobs SUCCESS.
- Он выполнял CPU kernel/build fingerprint capture без обучения; 16 artifacts присутствуют в GitHub, не expired. Artifact IDs и GitHub SHA-256 перечислены в Section 293; metadata, полученные при повторной сверке, совпадают с таблицей Section 293.
- Научный вывод Run #29 остаётся ровно тем, который зафиксирован в Section 293: на 128 фиксированных значениях Intel AVX2 отличается от libc/NumPy на одном входе index 125 (`x=0.3005637`) на 1 ULP; AMD совпадает с libc/NumPy на всех 128 значениях; batch и последовательные one-element Torch calls совпадают. Конкретный внутренний ATen kernel пока не доказан.
- Следовательно, Run #450 подтверждает только прохождение environment/guard checks; исследовательские данные Tanh относятся к Run #29, а не к Run #450.

### 3. Состояние двух журналов и ветки

- Перед этой записью оперативный журнал Part 2 заканчивался Section 293; полный recovery archive также содержал снимок Part 2 по Section 293. В обоих документах отсутствовала явная сверка companion workflow Run #450.
- На момент проверки HEAD ветки `feature/core-evolution` — `d725952be7da5d5d41790816c49b87cb7565ae1b4df9010745d301cd59822b79`; commit message: `docs(neuro-core): synchronize recovery archive through Section 293`.
- Workflow Run #31 (ID `51652928972`) на этом HEAD завершился `skipped`; это documentation-only push, не эксперимент.
- Section 294 добавлен как новая датированная запись; Sections 250–293 и исторические Runs #1–#360 не переписывались.

### 4. Safeguards и следующая точка продолжения

- Проверка была read-only до обновления документации. Run #450: artifacts отсутствуют; новых optimizer/environment training steps и checkpoint writes этим запуском не подтверждено.
- Main, Production, browser simulation и исходные checkpoints не изменялись; promotion не выполнялся.
- Текущий исследовательский вопрос остаётся открытым: установить конкретную реализацию/dispatch path ATen Tanh, объясняющую единичное Intel AVX2 отличие, затем проверить backward и полный fixed policy graph. До этого не менять training code и не подменять differentiable Tanh на NumPy/libm.
- Следующий новый раздел оперативного журнала: **Section 295**. Сначала фиксировать подтверждённые результаты в Part 2, затем синхронизировать полный recovery archive новым снимком Part 2.


---

## Section 295 — 2026-12-25: полное восстановление логики Runs #440–#450 и связанной ATen audit series

### 1. Что именно означает диапазон Runs #440–#450

- Runs #440–#450 — номера основного workflow `NEURO CORE Embodied Agent` (workflow ID `464239744`), запускавшегося на каждый push в `feature/core-evolution`.
- Параллельно для исследования CPU численной невоспроизводимости была создана отдельная серия workflow `NEURO CORE ATen CPU Kernel Audit` с собственными номерами #1, #4, #6, #7, #9, #11, #15, #20, #27, #29. Нельзя путать номера этих двух workflow: например, основной Run #450 не равен специализированному ATen Run #29.
- Основная серия #440–#450 в основном служила проверкой окружения/защитных механизмов и запуском условных diagnostics jobs по commit markers. Фактические матрицы ATen запускались отдельным workflow. Ниже отдельно указаны результаты обоих потоков.

### 2. Основные Embodied Agent Runs #440–#450

| Run | GitHub Actions ID | Commit | Итог / смысл |
|---:|---|---|---|
| #440 | `51626588970` | `2d08fe06006ce1fcb9299f57574df0bf4ea0076d81c3d5984398736ff02fcb07` | SUCCESS; четыре conservative OpenBLAS fixed-input jobs. Их научный результат описан в Section 289. |
| #441 | `51647319951` | `cf0313a1fd20c9ce83c5920a2c40e8bb6bdad6a779ee7566c717d2662e790adc` | SUCCESS; commit добавил read-only ATen CPU kernel/build fingerprint audit. Environment tests SUCCESS; условные PPO jobs SKIPPED. |
| #442 | `51647358517` | `d4ce5c29c82fed91923d535acf64edf89e64f6dce8edde342b1d376e225f1a5e` | GitHub run conclusion FAILURE. При повторном чтении jobs API видны Environment tests SUCCESS и все перечисленные conditional PPO jobs SKIPPED; failed job в возвращённом списке отсутствует. Commit добавлял отдельный ATen fingerprint job в основной workflow. Причину общего FAILURE по доступным job records достоверно установить не удалось; не приписывать ему научную неудачу и не выдумывать failed step. |
| #443 | `51648437051` | `30a0906c33685bb97816b3bb0fd6f8995391fa225f1eb5ea089d8d90d489a1bd` | SUCCESS; исправлена установка audit dependencies: PyTorch CPU wheel из официального CPU index, NumPy/threadpoolctl из обычного package index. |
| #444 | `51648788499` | `fddb53afe6d942b9295e243b46c2e5f47c1e7cc32c1c05fc49af2435dc8d2ba6` | SUCCESS; добавлен read-only synthetic ATen backward audit. |
| #445 | `51649334908` | `a18c9ffa05b0e873eb245ed3991410ac0b3070377e2c2edb5205b693a0d1a37c` | SUCCESS; добавлено сохранение linear pre-activations, чтобы определить первый расходящийся слой до/после activation. |
| #446 | `51649604911` | `917c3630bd957a9e6a25ef19ecfd7a1fc047e335a66013753bd8196a94eee5c0` | SUCCESS; добавлено сравнение ATen Tanh с NumPy и scalar libm references. |
| #447 | `51651109954` | `88164313b07c7ac0a16eed53ceb5b9bc2f063634052b2af8e4b52679fb91e1cb` | SUCCESS; добавлен fixed-input ATen softmax/log-softmax audit. |
| #448 | `51651698199` | `669a5cb7f927ccfdf36fcc94bf9fb3190e1a34d0c7e42a4a45df2089f234b115` | SUCCESS; добавлен fixed-shape ATen Tanh dispatch audit. |
| #449 | `51652003946` | `b6508b36ab7fb0454788a4c25b9bbf0d52f55f6f52f94ef01a8a70c35ffdd2eb` | SUCCESS; добавлено сравнение scalar и vector/batched ATen Tanh paths. |
| #450 | `51652364914` | `8f12d0577c4d28c310efe5eb379f4960fe62b3fcef223dbcd0866e1cedf6b1b4` | SUCCESS; добавлено сравнение ATen Tanh с libc tanhf(float) и tanh(double). |

- Для Runs #441 и #443–#450 GitHub jobs API показывает Environment tests SUCCESS и условные PPO/обучающие jobs SKIPPED; новых PPO optimizer steps эти runs не подтверждают. Для #441, #443–#450 artifacts основного workflow отсутствуют; исключение — #440 с четырьмя artifacts, уже проверенными в Section 289. Run #442 также не предоставил artifacts.
- Таким образом, commit titles отражают развитие диагностического кода, но не означают, что соответствующий научный тест выполнялся в основном Embodied Agent workflow. Научные результаты нужно связывать с отдельными ATen audit runs.

### 3. Связанная специализированная ATen audit series — восстановленная последовательность

| ATen audit run | ID | Что было проверено / подтверждено |
|---:|---|---|
| #4 | `51648468353` | Build/runtime fingerprint; 4/4 jobs. PyTorch 2.16.0+cpu, NumPy 2.4.6, ATen DEFAULT, MKLDNN disabled, один thread. Девять операций MM/matmul/addmm/Linear и scalar reference побитно совпали на AMD и Intel. Backward/policy loss graph ещё не проверялся. |
| #6 | `51648807321` | Synthetic 25→64→64 Tanh policy/value network, forward/loss/backward; 4/4 jobs побитно совпали, но все runner были AMD. Это intra-AMD повторяемость, не cross-vendor proof. |
| #7 | `51649065267` | 8-runner synthetic cross-vendor matrix: 6 AMD + 2 Intel. Внутри каждого vendor все 28 массивов совпали; AMD vs Intel logits расходились в 979/1280, max 1.4305115e-6; gradients также расходились. Первый divergence наблюдался в hidden activation после Tanh. |
| #9 | `51649351176` | Сохранены pre-activations: первые linear outputs policy/value совпали побитно AMD/Intel; первые различия возникли после `torch.tanh`: policy hidden-1 120/8192, value hidden-1 113/8192, max 5.9604645e-8. Это локализовало начало расхождения в activation path, а не в первом GEMM. |
| #11 | `51649620414` | ATen Tanh сравнен с NumPy и scalar Python `math.tanh`. NumPy/scalar references совпали между AMD/Intel и друг с другом; ATen Tanh различался. Runtime config hashes одинаковы. Это сильное указание на ATen Tanh CPU math/dispatch, но ещё не доказательство конкретного kernel. |
| #15 | `51650497074` | 16 jobs: DEFAULT и AVX2 dispatch. Межвендорная Tanh-разница сохранилась при обоих режимах. Переключение DEFAULT↔AVX2 на одном CPU не меняло Tanh/logits, но меняло downstream softmax/log-softmax, entropy и gradients. Значит activation и normalization — отдельные источники numeric drift. |
| #20 | `51651154050` | Изолированный fixed-logits normalization matrix. DEFAULT↔AVX2 менял native softmax/log-softmax/reduction outputs на одном CPU. В DEFAULT единственный Intel runner и AMD совпали по native normalization arrays; NumPy/scalar refs были стабильны, но отличались от ATen. |
| #27 | `51652023135` | Tanh shape/layout matrix для размеров 1…1024, contiguous/transposed. Первые 125 значений совпали; первый divergence привязан к значению index 125, а не к простому порогу batch/vectorization. |
| #29 | `51652383877` | 16 jobs: batched Torch Tanh vs 128 one-element Torch calls, NumPy, Python double, libc tanhf(float), libc tanh(double). Batched и one-element Torch совпали на каждом runner. Все AMD совпали с libc/NumPy на 128 значениях; два Intel AVX2 runner совпали между собой, но на index 125 (`x=0.3005637`) Torch отличился на 1 ULP. Точный внутренний ATen kernel не установлен. |

- Для Runs #4, #6, #7, #9, #11, #15, #20, #27 и #29 специализированный audit journal содержит artifact IDs, размеры и SHA-256; в соответствующих sections указаны проверки ZIP integrity, JSON/NPZ parsing и совпадения локального SHA-256 с GitHub digest. Эти данные не следует заменять общим статусом SUCCESS.
- Исправленная архитектурная оговорка из Section 290 сохраняется: PyTorch CPU wheel собран с MKL (`BLAS_INFO=mkl`, `USE_MKL=ON`), тогда как OpenBLAS 0.3.31 относится к NumPy runtime. Поэтому Run #440, меняя `OPENBLAS_CORETYPE`, не переключал Torch GEMM backend и не доказывал его роль. Первые linear pre-activations совпали; расхождение начиналось после ATen Tanh.
- Различие между #27 и #29 важно: shape matrix #27 исключила простой размерный порог; #29 затем показал, что batched vs repeated one-element вызовы не объясняют расхождение и свёл probe к одному конкретному float input. Это не доказывает, что scalar C++ `std::tanh(float)` или конкретная vector intrinsic выбрана ATen; эти проверки ещё впереди.

### 4. Полная логика расследования — что установлено и что не установлено

1. Исходная проблема — одинаковые фиксированные веса и входы дают cross-CPU различия в policy logits/gradients ещё до optimizer и rollout. Поэтому seed control и environment determinism сами по себе недостаточны.
2. Run #440 проверил OpenBLAS env ablation, но из-за PyTorch MKL build этот эксперимент не изолировал Torch GEMM backend. Его корректный отрицательный вывод ограничен тем, что OpenBLAS CORE2/Katmai vs HASWELL не менял проверенный output path.
3. Синтетическая сеть в ATen Runs #6/#7 показала, что эффект не требует конкретного checkpoint.
4. Runs #9/#11 показали, что первые linear pre-activations совпадают, а первые межвендорные различия появляются после ATen Tanh; NumPy и scalar reference не воспроизводят эту межвендорную разницу.
5. Runs #15/#20 отделили дополнительный источник: ATen normalization/reduction path зависит от DEFAULT vs AVX2 даже при одинаковых logits. Это отдельный downstream drift, не причина первого Tanh divergence.
6. Runs #27/#29 опровергли простую гипотезу о batch threshold и локализовали проверенный Intel AVX2 mismatch до одного значения `0.3005637`, на 1 ULP. Конкретный ATen source registration/kernel и backward effect для этого одного значения ещё не доказаны.
7. Нельзя объявлять найденным portable fix, заменять differentiable Tanh на NumPy/libm, менять training recipe, acceptance gate или checkpoint. Нужно сначала установить forward implementation, backward semantics и влияние на полный policy graph.

### 5. Точная точка продолжения и safeguards

- Следующая техническая задача: сверить PyTorch 2.16.0 CPU source/dispatch registration для ATen Tanh; затем на том же input проверить 0-D tensor, прямой C++ `std::tanh(float)`, libc `tanhf`/double и ATen. После этого отдельно проверить backward gradient и полный fixed policy graph.
- Параллельно normalization нужно рассматривать отдельно: изолировать native `log_softmax`, `softmax`, entropy/reduction и backward для DEFAULT/AVX2, не смешивая их с Tanh.
- Только read-only диагностические эксперименты до получения воспроизводимого объяснения. optimizer steps=0; environment steps=0; training=false; checkpoint_loaded=false; checkpoint_modified=false для перечисленной ATen series.
- Рабочая ветка — `feature/core-evolution`. Main, Production, browser simulation и original checkpoints не менялись; Reptile не продвигался; DAgger round3 frozen; acceptance gate unchanged; V3 Stage A not started.
- Основной Run #442 остаётся отдельной инфраструктурной аномалией: workflow conclusion FAILURE при отсутствии failed job в доступном jobs response. Не считать его научным отрицательным результатом; при необходимости отдельно исследовать GitHub check-run/runner logs.
- Новый следующий раздел после этого восстановления — **Section 296**. Сначала фиксировать подтверждённые результаты в Part 2, затем синхронизировать полный recovery archive новым снимком Part 2.


---

## Section 296 — 2026-12-25: source-level narrowing of ATen Tanh to oneMKL VML

### 1. Exact upstream source inspected

- Read the tagged PyTorch `v2.16.0` source corresponding to the audit wheel version `2.16.0+cpu`, not only current `main`:
  - `aten/src/ATen/native/cpu/UnaryOpsKernel.cpp`
  - `aten/src/ATen/cpu/vml.h`
  - `aten/src/ATen/native/cpu/BinaryOpsKernel.cpp`
- In `UnaryOpsKernel.cpp`, the Tanh CPU implementation is generated through `STATIC_IMPLEMENT_COMPLEX_KERNEL_WITH_AVX512(tanh)`. Despite the macro's historical name, the underlying dispatch macro uses `AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND2`, so it includes float32.
- The generated iterator lambda sends contiguous inputs to `vml::vtanh`; for non-contiguous strides it copies values into a contiguous temporary buffer and still calls `vml::vtanh`. Therefore the ordinary float32 CPU Tanh forward path is not a direct scalar `std::tanh` implementation in this source.
- In `aten/src/ATen/cpu/vml.h`, the source explicitly states: if MKL is available, the wrapper calls MKL VML; otherwise it uses SLEEF. Under `AT_MKL_ENABLED()`, the float specialization for Tanh expands to `vmsTanh` and passes `VML_HA | VML_FTZDAZ_OFF | VML_ERRMODE_IGNORE`.
- The audit's captured PyTorch build configuration reports `USE_MKL=ON` / `BLAS_INFO=mkl`, and runtime pool inspection identifies oneMKL. Therefore the strongest source-supported hypothesis is that the observed float32 `torch.tanh` values are produced by oneMKL VML `vmsTanh` in high-accuracy mode, with FTZ/DAZ disabled and errors ignored. This is now a narrower and more actionable hypothesis than generic “ATen Tanh/SLEEF vector dispatch”; it is not yet a direct runtime proof that `vmsTanh` itself reproduces the one-ULP Intel result.
- Source links inspected: `https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/native/cpu/UnaryOpsKernel.cpp`, `https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/cpu/vml.h`, `https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/native/cpu/BinaryOpsKernel.cpp`.

### 2. Consequences for interpreting earlier runs

- The Run #15 finding that `ATEN_CPU_CAPABILITY=default` vs `avx2` did not change Tanh outputs on the same CPU is consistent with the wrapper forwarding both builds to the same MKL VML entry point. It does not establish that the internal MKL CPU-specific implementation is identical across AMD and Intel.
- Run #440's `OPENBLAS_CORETYPE=CORE2` ablation did not control PyTorch's MKL VML implementation. OpenBLAS was the NumPy runtime; PyTorch itself used MKL. Thus the OpenBLAS negative result is not evidence against MKL VML.
- Run #29 compared Torch output with libc `tanhf`, libc double `tanh`, NumPy and Python math, but did not call MKL `vmsTanh` independently. The 1-ULP difference at input index 125 (`x=0.3005637`) therefore remains unassigned between MKL VML's implementation/dispatch and any other wrapper/build-specific effect.
- In `BinaryOpsKernel.cpp`, float Tanh backward computes `grad_output * (1 - forward_output * forward_output)`. A one-ULP forward-output difference can therefore affect the local derivative as well as downstream forward values. Existing synthetic policy backward audits show aggregate gradient divergence, but do not yet isolate this one input and its local derivative.

### 3. Next diagnostic experiment — direct VML reproduction

1. Add a read-only direct MKL VML probe for the exact 128 fixed inputs, with particular attention to index 125 (`0.3005637`). Call the same `vmsTanh` C API and exact mode tuple used by PyTorch (`VML_HA | VML_FTZDAZ_OFF | VML_ERRMODE_IGNORE`); record the loaded MKL library path/version and whether direct VML is bitwise identical to `torch.tanh`.
2. Compare direct VML, Torch, libc `tanhf`, libc double `tanh`, NumPy and Python math on both AMD and Intel. Do not infer direct VML equivalence from build flags alone.
3. If exact-mode VML reproduces Torch's Intel one-ULP result, vary only VML accuracy mode (HA/LA/EP) in a separate diagnostic call to see whether the mismatch is mode-specific. Keep the PyTorch production path unchanged.
4. Add an isolated local-backward probe for the exact forward output and fixed `grad_output`: compare ATen autograd against the source formula `dy * (1 - y*y)`, using both Torch's forward `y` and the direct VML/reference outputs. Then rerun the fixed synthetic policy graph to measure downstream impact.
5. Keep normalization/softmax/reduction as a separate branch of the reproducibility investigation; do not conflate its DEFAULT/AVX2 effects with the first Tanh divergence.

### 4. Safeguards and current status

- This section is a source-level investigation only; no code or model behavior was changed and no new workflow was launched.
- The exact direct VML reproduction and isolated local backward remain NOT RUN. The source path is a strong hypothesis, not a confirmed runtime finding.
- All existing safeguards remain: feature branch only; no Main/Production/browser simulation/original checkpoint changes; no optimizer or environment steps; no training; no checkpoint writes; no promotion; acceptance gate unchanged; DAgger round3 frozen; V3 Stage A not started.
- Next operational journal section: **Section 297**, after the first direct VML experiment is implemented and its results are verified.


---

## Section 297 — 2026-12-25: correction of the Run #29 Tanh probe's index-125 input label

### 1. Source-to-journal consistency check

- Re-read `audit_aten_tanh_shape_dispatch.py` at the exact Run #29 commit `c46b99c9bbc47b3a27c0a6f17180e82a1712aac62d330b3886acbb4193bd0dda`; the fixed input generator is `((((i * 37 + 17) % 997) - 498) / 503.0)`.
- For index 125 this formula gives the float64 construction value `0.3101391650099404`, which is stored in the probe tensor as float32 `0.31013917922973633` (bits `0x3e9eca90`).
- Applying a high-precision/scalar reference Tanh gives approximately `0.300563695489`; float32 NumPy Tanh gives `0.3005637228488922` (bits `0x3e99e37d`). Therefore the value `0.3005637` recorded in Sections 293/295 is the rounded **Tanh output/reference value**, not the input value.
- This is a label correction only. The actual probe index, one-ULP Torch-vs-reference discrepancy, number of differing values, CPU grouping and other Run #29 conclusions remain unchanged. Do not silently rewrite the earlier sections; use the corrected input/output pair in all subsequent diagnostics.

### 2. Corrected probe identity for future experiments

- Input: index 125, float32 `0.31013917922973633`, bit pattern `0x3e9eca90`.
- Reference output: approximately `0.3005637`; NumPy float32 output `0.3005637228488922`, bit pattern `0x3e99e37d`.
- The exact Intel Torch output bit pattern must be taken from the original Run #29 NPZ artifact, not guessed from “one ULP lower”; retrieve and compare the artifact before hardcoding expected bits into a new test.
- Next direct MKL VML probe must use the exact float32 input bits above, and report input and output separately to avoid repeating the label ambiguity.

### 3. Safeguards

- This was a read-only source/formula calculation; no project code, checkpoint or workflow changed.
- Next new section: **Section 298**, after the direct MKL VML comparison has been implemented and verified.


---

## Section 298 — 2026-12-25: original Run #29 Intel/AMD artifacts re-opened and exact ULP mismatch verified

### 1. Artifact-level verification performed now

- Re-downloaded the original Run #29 artifacts directly from GitHub and inspected the ZIP contents, not only the journal summaries.
- Intel Xeon 6973P-C, AVX2: artifact ID `17794038569`, expected GitHub SHA-256 `dd03577e14cc76b82dcfe962a15ad9055fdeb95447d32c2995c69a0c3a63460e`; local SHA-256 matched; `zipfile.testzip()=None`; report says PyTorch `2.16.0+cpu`, `training_performed=false`.
- Intel Xeon 6975P-C, AVX2: artifact ID `17794154671`, expected GitHub SHA-256 `12e4c06ad456d6ab287895131745cfe30a57209ba91093a6c1890b49cc5de6a5`; local SHA-256 matched; `zipfile.testzip()=None`; report identifies Xeon 6975P-C / AVX2.
- AMD EPYC 9V45, AVX2: artifact ID `17795905414`, expected GitHub SHA-256 `77f418bf64fdc2e765f41a79ac49ddb0b5fe237df00f180d6aea5a4cf41e3883`; local SHA-256 matched; `zipfile.testzip()=None`; report identifies EPYC 9V45 / AVX2.

### 2. Exact original tensor values at index 125

- Fixed input: float32 `0.31013917922973633`, bits `0x3e9eca90`.
- Both Intel runners (6973P-C and 6975P-C) produced the same Torch output in both batched and one-element-call paths: float32 `0.3005636930465698`, bits `0x3e99e37c`.
- On both Intel runners, NumPy Tanh, libc `tanhf`, and libc double `tanh` cast to float all produced `0.3005637228488922`, bits `0x3e99e37d`.
- The AMD EPYC 9V45 runner produced `0.3005637228488922`, bits `0x3e99e37d`, for Torch batched Tanh, NumPy, libc `tanhf`, and libc double cast.
- Thus the exact one-ULP mismatch is now artifact-verified on two Intel CPU models and absent on the sampled AMD CPU. The batch-vs-one-element Torch equivalence is directly visible in both Intel NPZ files. This is stronger evidence than the previous summary alone.

### 3. MKL runtime observation and limitation

- The Intel artifact's `torch_build_config.txt` reports oneMKL `2026.2`, `BLAS_INFO=mkl`, `USE_MKL=ON`, PyTorch `2.16.0`.
- Its recorded `mapped_numeric_libraries` includes `libtorch_cpu.so`, `libtorch.so`, `libc10.so`, OpenMP and NumPy's OpenBLAS, but no separate `libmkl*.so` path. `threadpool_info()` likewise reported NumPy OpenBLAS and OpenMP, but no separate MKL pool. This does not prove whether MKL VML was statically linked, hidden, or otherwise resolved; do not assume a directly loadable `libmkl_rt.so` or exported `vmsTanh` symbol.
- Before implementing direct VML, inspect dynamic symbols and linker/runtime paths on the audit runner. If the VML symbol is not directly accessible, add a version-matched development/header package or another controlled direct-call method; do not silently substitute a different MKL version.

### 4. Safeguards and next point

- All three original artifacts were downloaded read-only and independently checked against the GitHub SHA-256 digest and ZIP integrity. No source, checkpoint or workflow was changed by this inspection.
- The corrected input/output labeling from Section 297 is now confirmed against the original NPZ tensors.
- Next: implement the exact direct oneMKL VML reproduction with a verified same-version library/mode, then isolate the local Tanh backward formula. Do not change the training path.
- Next operational journal section: **Section 299**, after a verified direct VML experiment.


---

## Section 299 — 2026-12-25: direct oneMKL VML Tanh reproduction confirmed across Intel/AMD; native backward isolated

### 1. Exact implementation and controlled audit setup

- Added the read-only probe `experiments/embodied-agent/audit_aten_tanh_mkl_vml.py`. The ATen audit workflow now pins `torch==2.16.0` from the official CPU wheel index and installs the headers-only `mkl-include==2026.2.0` package. No additional MKL runtime was installed.
- Re-read the exact PyTorch `v2.16.0` source corresponding to the tested wheel:
  - `aten/src/ATen/native/cpu/UnaryOpsKernel.cpp`: float32 CPU Tanh is dispatched through `vml::vtanh`.
  - `aten/src/ATen/cpu/vml.h`: the MKL specialization calls `vmsTanh` with `VML_HA | VML_FTZDAZ_OFF | VML_ERRMODE_IGNORE`.
  - `aten/src/ATen/native/cpu/BinaryOpsKernel.cpp`: the native CPU Tanh backward kernel computes `grad_output * (1 - output * output)`.
- The audit found the exported `vmsTanh` symbol in the PyTorch wheel's `torch/lib/libtorch.so`; it did not assume a separate `libmkl_rt.so` was present. The LP64 C API was called using `MKL_INT=int32` and `MKL_INT64` mode.
- Version handling required one correction: PyTorch's build configuration reports oneMKL release `2026.2`, while the headers package release is `2026.2.0`; the header's internal compile macros report `2026.0.2`. These are different version-label schemes. The initial comparison against the internal macro string incorrectly skipped direct VML in the first attempt. The corrected probe compares the runtime release with the installed `mkl-include` package release, records the internal macro version separately, and then confirms the release match.
- Exact mode constants read from the matching headers: `VML_HA=2`, `VML_LA=1`, `VML_EP=3`, `VML_FTZDAZ_OFF=1310720`, `VML_ERRMODE_IGNORE=256`.

### 2. Workflow execution and forward result

- **ATen audit Run #48**: GitHub Actions Run ID `51721721602`, commit `88b7148a7c651b0958a9787cec02f610b1d72539986dc41719a1ba3b9b16671f`, 16/16 jobs SUCCESS.
- **ATen audit Run #50**: GitHub Actions Run ID `51721940145`, commit `c7a221f82266dfeac4682289c29782b1d4973c150ba1ca9f184f5ba2fcddc8d9`, 16/16 jobs SUCCESS. This run replaced the earlier eager-expression backward comparison with a direct call to `torch.ops.aten.tanh_backward`, so the backward result is a native-kernel comparison, not a reconstruction from multiple separate tensor operations.
- Each run produced 16 artifacts. All 32 ZIPs passed `zipfile.testzip() == None`; all 32 locally calculated SHA-256 digests matched GitHub's artifact metadata. The complete artifact ID/digest manifests are below.
- Fixed probe identity at index 125: input float32 `0.31013917922973633`, bits `0x3e9eca90`. The comparison covered the full fixed 128-element vector, not only this one value.
- **Direct VML HA reproduced `torch.tanh` bit-for-bit on all 128 inputs in all 16 runners (16/16), including every Intel and AMD runner.** This is the direct runtime confirmation that the observed PyTorch forward path is oneMKL VML `vmsTanh` in the exact mode used by PyTorch, rather than merely a source-level hypothesis.
- Six Intel runner jobs covered Xeon 6973P-C (two), Xeon 6975P-C (one), Xeon Platinum 8370C (one), and Xeon Platinum 8573C (two, DEFAULT and AVX2). Ten AMD jobs covered EPYC 9V45 (three), EPYC 9V74 (three), and EPYC 7763 (four).
- On all six Intel jobs, Torch and direct VML HA returned `0.3005636930465698`, bits `0x3e99e37c`, at index 125. NumPy, libc `tanhf`, and libc double `tanh` cast to float returned `0.3005637228488922`, bits `0x3e99e37d`: exactly one ULP higher, with only 1/128 values differing.
- On all ten AMD jobs, Torch, direct VML HA, NumPy and libc references agreed across all 128 inputs; index 125 was `0.3005637228488922`, bits `0x3e99e37d`.
- On the same Xeon Platinum 8573C model, both DEFAULT and AVX2 dispatch produced the same Intel one-ULP Tanh output. This confirms the earlier Run #15 observation: the ATen capability switch itself does not explain this Tanh discrepancy; the direct VML call reproduces it.
- Changing only VML accuracy mode on Intel showed 37/128 output differences for LA and 127/128 for EP relative to Torch's HA output. On the sampled AMD inputs, LA and EP happened to match HA for all 128 values. These counts are limited to this fixed probe and these runner models; they are not universal accuracy guarantees.
- Intel's published VML documentation states that HA is bounded by a maximum 1 ULP for the documented function set and that accuracy behavior is processor-specific; therefore the observed one-ULP Intel/AMD difference is within the stated HA bound, not evidence of a failed or incorrectly configured call. References:
  - `https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2026-2/v-tanh.html`
  - `https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2026-2/vm-data-types-accuracy-modes-and-performance-tips.html`
  - `https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-vector-math-performance-accuracy-data/2021-1/overview.html`

### 3. Native Tanh backward result and correction to the first probe

- Run #50 directly compared autograd with the native `aten.tanh_backward` operator using the exact saved forward outputs and fixed `grad_output=0.7`. They matched bit-for-bit on all 16/16 runners.
- Because VML HA forward output equals Torch forward output on every runner, `aten.tanh_backward` fed the direct VML HA output also matched autograd with 0/128 differing gradients on every runner.
- On Intel, feeding the alternate VML modes to the native backward kernel gave 20/128 differing gradients for LA and 123/128 for EP. Feeding NumPy/libc Tanh outputs gave 0/128 differing gradients in this fixed probe, even though their forward output differs from Torch at index 125 by one ULP. At index 125 the native backward result remained `0x3f2302e7` for Torch/VML HA and for the reference output.
- On the sampled AMD runners, all tested forward paths and native backward outputs agreed for this 128-element input.
- **Correction:** the first version of the probe compared autograd with a sequence of separate eager tensor operations implementing the symbolic derivative. That decomposition differed by 20 values on AVX2 runners because it is not the same execution path as the fused/native TensorIterator kernel. The corrected direct `torch.ops.aten.tanh_backward` comparison establishes that the actual ATen backward kernel and autograd agree exactly. Do not retain the earlier eager-expression 20-value discrepancy as a Tanh backward defect.
- No optimizer, environment, training, checkpoint, or simulation operations occurred. Both audit reports explicitly record optimizer steps=0, environment steps=0, training=false, checkpoint_loaded=false and checkpoint_modified=false.

### 4. Artifact verification manifests

Run #48 — artifact ID and GitHub SHA-256 digest:

- `17824130121` — `189c92c79472bb10117f08d7ad29bef2f4f67a4d6c30e9b1057f165d57dde4ee`
- `17823985264` — `867e6814dd0e526751f6328642d0e3d6138dfb1cf532365713fa24ff8c963a3f`
- `17823905516` — `b6f129b3ace3aadf8ace4b1fd33bcc9d4b4bc07f3c50f46c39804312d332ee44`
- `17823780909` — `4c950fae1c06eb3aa3263707c1e288ccb2360fcbe30115b65a51c8eb45fb2fda`
- `17823676757` — `52bd427e6bd6e1a9e725426ccdb5de0221ce50a41156d89d08d0ab2a3c510b90`
- `17823656838` — `50bac0851e7120b2f8cf6f7472a92749dc2a8b39f78160350081b73c9a403a44`
- `17823566197` — `60c32d302ec5c84e68d2b30d182f299a7034ea0fc01980dc9dba58af6dae2c7b`
- `17823556327` — `0a44c870d3dff30fa644c44bf612ec847b2d1a86be3bba0a10fceba4f69689a8`
- `17823423422` — `cf622588722274381c9960e00189b4c495ab7ae6fbca13fae65a9067bd38c204`
- `17823277007` — `1bd508b7c92708af2a7e26a947befc85a30e2a55897a338625c913b762d951da`
- `17823207577` — `263110479318aad85a006fe0921203d76c8bc2bb7cfe4bb2b5732cb6c3ec4772`
- `17822923043` — `62ad0afd8208dfbceec338a43c492b3ed18a55c1d0f32b6f79e77969e1f3f6a2`
- `17822803563` — `42b5132faabeaf21ee4cb668591f6c4397e62eab9f975cfb4800322e77766cc1`
- `17822514110` — `5bb90f25f22774537c0c11007c58cc206b5ca422922dbe6b4611c8b0f19dccc9`
- `17822504165` — `5bef236c69b205276f2a3d28a08f105cc35a9bf30d4d6e7f6dbac6e7087804db`
- `17822284931` — `84926d9b4a992e1045f5bf6a42abe441cecda9f440f74b792be47d02f8e08fbc`

Run #50 — artifact ID and GitHub SHA-256 digest:

- `17824061203` — `7afe1d0ae37cc7b175cae4da0f041a26a2a607786f7df909478902d3e3daeb91`
- `17824055616` — `854425960e25aeb385176d663008431631d9130c3c050b7968ed28cfc5415820`
- `17824015945` — `332a2d63b639d02229436eef2303e5ed928146f3972ee81319f5db416475e56a`
- `17823881486` — `0fc9e08e58ba3416988120bacdc2da370bb60e66f9ee7d8adb57d5b20c0719d3`
- `17823747508` — `77094d4b5e2e5d2cd149ffabe7dddb3c0aaa88a38a9e7280cfb2bfa86bc73419`
- `17823622978` — `9677183e4b70117c70c2394efea7d516841a4a98f277d3e798878c2611ddc4fb`
- `17823352898` — `97f43389e499c3f6a855760586da74a14e2e3a4b194d4f7f7dd7f82d6c0fbd44`
- `17823349106` — `bbb508439c25b0758a099dfbeab23ada9c7442142c94b60c50532b5b4fa162bb`
- `17823288223` — `c3af6da09c0e63967fef7c0d6ea1300eb8807335b51ef5568478165fadb41bda`
- `17822978088` — `b0173430a0aa641245aea7b9d37b8153cea92bce595d34ff90b3088afef3012f`
- `17822913628` — `43f4c0a0932c0741148f796334d07e20031f65b8facb25c3cb02a7aa62f7e8e7`
- `17822909374` — `7bbafb87fb0a5639ca65c14e5b74579f5683a7676541ff8702ad3a418466474c`
- `17822893675` — `6862a93e74930afe66c4c99f6cfdff157a34587221c7f1a6b02f6eafbdf793b2`
- `17822873856` — `343cf2794c1f5061b3e8b6782be0e41f51726425db8ec5b78154a4cb714b3086`
- `17822739247` — `64a818d5b3fb44f2c3cad5b5ab22215910251c928ff0571ec693ba18b1558825`
- `17822444413` — `2af9497dcb38e5b239bb0b5670d91ae8e8df47a6fdbda2ee42a063f97a6f5a7b`

### 5. Safeguards and next point

- The ordinary Embodied Agent workflow for commit `fbcf3e497c88c0bd386e3d436d63955a9c348f5de112057d7920956845638dc4` completed Environment tests SUCCESS; all conditional PPO/training jobs were SKIPPED. ATen audit Run #50 itself completed 16/16 SUCCESS.
- Working branch remains `feature/core-evolution`; current commit after the audit workflow update is `c7a221f82266dfeac4682289c29782b1d4973c150ba1ca9f184f5ba2fcddc8d9`. Main HEAD remains `b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6`. Main, Production, browser simulation and original checkpoints remain untouched.
- The ATen Tanh forward source path is now directly confirmed as oneMKL VML `vmsTanh` in PyTorch's HA mode. The Intel/AMD one-ULP difference is processor-specific and within the published HA bound. Do not replace the training path with NumPy/libm or alter training/acceptance/checkpoint state based on this finding.
- Continue the separate normalization/reduction investigation (softmax, log-softmax, entropy and gradients); do not conflate its DEFAULT/AVX2 behavior with the now-isolated Tanh forward path. No portable training-path change is established or authorized by this diagnostic result.
- Next operational journal section: **Section 300**, after the next verified diagnostic result.


---

## Section 300 — 2026-12-25: direct oneMKL VML Ln confirmed; normalization drift split into VML and CPU-capability paths

### 1. Direct VML Ln audit

- Added `experiments/embodied-agent/audit_aten_log_mkl_vml.py` and wired it into the ATen CPU audit workflow. It reproduces the exact fixed 128×10 normalization inputs, computes the same `exp_sum` used by the manual log-softmax path, and directly calls `vmsLn` using the matching oneMKL headers and `VML_HA | VML_FTZDAZ_OFF | VML_ERRMODE_IGNORE`.
- Exact PyTorch `v2.16.0` source inspection:
  - `aten/src/ATen/native/cpu/UnaryOpsKernel.cpp`: the float `log` iterator uses the VML unary-operation macro.
  - `aten/src/ATen/cpu/vml.h`: `IMPLEMENT_VML_MKL(log, Ln)` maps the float path to `vmsLn` with the same HA/FTZDAZ/error mode used in this audit.
  - The exported `vmsLn` symbol was found in the CPU wheel's `torch/lib/libtorch.so`; direct calls used the release-matched `mkl-include==2026.2.0` headers and the PyTorch build's oneMKL `2026.2` release.
- **ATen audit Run #55**: GitHub Actions Run ID `51722488292`, commit `66fcfa4db97daae00868bb4e9f09cacc9c4a2419d0480b2b21209291d389681a`, 16/16 jobs SUCCESS. All 16 jobs executed the direct `vmsLn` probe successfully; all recorded `training_performed=false`, optimizer steps=0 and environment steps=0.
- Direct `vmsLn` HA output matched `torch.log(exp_sum)` bit-for-bit on all 128 inputs in all 16 runner jobs. The manual log-softmax reconstructed with direct VML HA also matched the original `torch_manual_log_softmax` bit-for-bit on every runner.
- The direct VML result exposes a vendor-specific path in the manual log-softmax:
  - Five Intel jobs (Xeon 6973P-C, Xeon 6975P-C, Xeon Platinum 8573C) matched NumPy/scalar `log` on all 128 inputs.
  - Eleven AMD jobs (EPYC 9V45, 9V74, 7763) differed from NumPy/scalar `log` at 51/128 values, maximum absolute difference `1.1920928955078125e-7`; direct VML HA still matched PyTorch exactly.
  - On Intel, LA differed from HA/Torch at 50/128 values and EP at 26/128. On the sampled AMD inputs, LA and EP happened to match HA for all 128 values.
- Therefore the Intel/AMD split in `torch_manual_log_softmax` is accounted for by the direct oneMKL `vmsLn` result: `exp_sum` itself was bitwise identical across the full runner matrix, while the logarithm is the first differing operation. The cross-vendor manual log-softmax arrays differed at 356/1280 elements (maximum absolute difference `2.384185791015625e-7`); there was no DEFAULT-vs-AVX2 difference in the manual log-softmax on the same CPU model.
- This is a fixed-input, fixed-release observation, not a claim about every possible argument or processor. Intel's VML documentation describes HA as a maximum 1-ULP mode and explicitly notes processor-specific accuracy behavior; these observed one-ULP results are within that bound.

### 2. Native softmax/log-softmax/reduction path isolated separately

- Re-analyzed the 16 verified Run #50 normalization artifacts from Section 299. The following intermediate arrays were bitwise identical across all 16 runners: fixed logits, `torch_exp_shifted`, `torch_exp_sum`, NumPy/scalar references and `torch_manual_softmax`.
- In contrast, native `torch_softmax`, `torch_log_softmax` and `torch_entropy` each had exactly two output hashes across the 16 runners: one shared by every DEFAULT job and one shared by every AVX2 job. The same capability split occurred on five CPU models represented in both modes:
  - Native softmax: 675/1280 differing values between DEFAULT and AVX2, max absolute difference `5.960464477539063e-8`.
  - Native log-softmax: 188/1280 differing values, max absolute difference `2.384185791015625e-7`.
  - Entropy: 62/128 differing values, max absolute difference `4.76837158203125e-7`.
- Exact source paths support this separation:
  - `aten/src/ATen/native/cpu/SoftMaxKernel.cpp`, `_vec_softmax_lastdim`: vectorized max reduction, `Vectorized::exp`, vectorized sum reduction, reciprocal and vectorized multiply.
  - `aten/src/ATen/native/cpu/LogSoftmaxKernelImpl.h`, `log_softmax_sum` and `serial_vec_log_softmax_lastdim_range`: vectorized map/reduce of exponentials, vectorized log, and ordered subtraction.
- The native DEFAULT/AVX2 differences therefore belong to the custom vectorized softmax/log-softmax and entropy reduction path, not to the separate manual `torch.exp`/sum/division path. The manual log-softmax's CPU-vendor split is a different mechanism: VML Ln.
- Current decomposition of the numerical drift:
  1. Tanh forward: direct `vmsTanh` HA reproduces PyTorch; one-ULP vendor difference relative to libc/NumPy (Section 299).
  2. Manual log-softmax logarithm: direct `vmsLn` HA reproduces PyTorch; one-ULP vendor-specific difference on the tested AMD inputs.
  3. Native softmax/log-softmax/entropy: custom vectorized kernels vary by ATen CPU capability DEFAULT vs AVX2, with stable outputs within each capability group in this matrix.
- Do not collapse these into one generic “MKL drift” explanation. The native softmax capability path and the VML unary-operation path are separate and need separate tests.

### 3. Artifact verification

- All 16 Run #55 artifacts were downloaded; every ZIP passed `zipfile.testzip() == None`; all locally calculated SHA-256 digests matched GitHub artifact metadata.
- Artifact ID and GitHub SHA-256 digest:

- `17824425021` — `d8a438dd5ab395da04e726344f7f8b59c9cc1fbe77ea7f52a0cc5006e7b4d20c`
- `17824405240` — `81678868951ec8ffc24b3b951c323b6893b8eb0c6784272efee806b4959f3261`
- `17824131315` — `b23e95b0e423169ab66f148abb5486a3a80550346ffbab3b988007687bfe8d12`
- `17824081827` — `a06e36ea3d2d9e5a654256f078b02781c2d1db8722cbe30712267ae7c5b46498`
- `17823836632` — `61185b03ea4a2c588d3f24a41ac79c96aee227440e161b33d166d71aefbd3712`
- `17823742905` — `2619f970edc4d7e7018db58db2e6fdb488cb41811a2b76cc2a959cfdd8fd2ce4`
- `17823686996` — `ef81527d4d4530f74d557cd7e8f957a2d4f9e5762d6c5e1bc436a9f31cb8fa4e`
- `17823678051` — `ad5f714e3648453a6dce5bc6f5b24f10e365baa68a52c24964a4d0c08f10a56a`
- `17823607083` — `a7cc7189250f6427f16504d34f0c6c4e9564e85b39c92e44f6b55d54dca68b80`
- `17823517354` — `a656198da179d6b020c159817fa8dd4557bbbcec9c69b84b0f4fe6db355c423c`
- `17823508232` — `f37b1a51269ba1bfe43df180384caf80ddc8c0dc5cfea92639323d0fadf0a148`
- `17823248036` — `dc3e1328864a998da2338e1a894f399254790c591907378b8f0fb127c3f6f66a`
- `17823239950` — `9410fa5bfb50edfafe8d3ec7e23fba62fe986d244c194f85c886fed4b328c40a`
- `17823154386` — `11c950c3b3ac08613fea8f1fca81df73d34bb786e658fb23c179af31c65c9c37`
- `17823063509` — `ba4b961cd7f0b71ba7e6b0964937f51771c7212022d6c0c6b754ef87cbc35c4c`
- `17822984126` — `c861693114eb4db79cd9289ea81b083e82ea86a8379b75ac7146af47b06e6c22`

### 4. Safeguards and next point

- The Embodied Agent workflow for commit `8548a5dc94a7df9de04b8a2df9660969bd166c1f0cc490816a03236e751da253` completed Environment tests SUCCESS; all PPO/training jobs were SKIPPED. ATen audit Run #55 completed 16/16 SUCCESS.
- Current branch is `feature/core-evolution`, commit `66fcfa4db97daae00868bb4e9f09cacc9c4a2419d0480b2b21209291d389681a`. Main HEAD remains `b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6`. Main, Production, browser simulation and original checkpoints remain untouched.
- No training, optimizer steps, environment steps, checkpoint writes, promotions or acceptance-gate changes occurred.
- Next: isolate the AVX2-vs-DEFAULT vectorized exp/reduction behavior in the native softmax/log-softmax and entropy kernels. Keep VML Tanh/Ln and native normalization kernels as separate causes. No training-path change is established.
- Next operational journal section: **Section 301**, after the next verified diagnostic result.


---

## Section 301 — 2026-12-25: source-faithful DEFAULT/AVX2 softmax reproduced; entropy reduction separated from upstream drift

### 1. C++ reproduction of PyTorch's exact vector softmax/log-softmax paths

- Added `experiments/embodied-agent/audit_aten_vec_softmax_dispatch.py`. On each runner it compiles two temporary C++ shared libraries against the pinned PyTorch 2.16.0 CPU headers/runtime:
  - DEFAULT: `CPU_CAPABILITY_DEFAULT`, generic `Vectorized<float>`.
  - AVX2: `CPU_CAPABILITY_AVX2`, compiled with `-mavx2 -mfma`.
- The helper calls the same PyTorch vector abstractions and operations used by the source kernels: `Vectorized<float>`, `vec::reduce_all`, `vec::map`, and `vec::map_reduce_all`. It reproduces both softmax and log-softmax for the fixed 128×10 logits.
- **ATen audit Run #69**: GitHub Actions Run ID `51723663463`, commit `d8480da191c6f0e9c922bfcf7d25ae94cff0716e2a7a4ea029a2455c259d4eab`, 16/16 jobs SUCCESS. Both DEFAULT and AVX2 C++ variants compiled on all 16 runners.
- The C++ DEFAULT helper matched native `torch.softmax` and `torch.log_softmax` bit-for-bit on every DEFAULT runner; the C++ AVX2 helper matched both native operators bit-for-bit on every AVX2 runner. This directly confirms that the source-faithful vector implementation reproduces the observed ATen dispatch outputs, rather than merely correlating with them.
- Exact source paths:
  - `aten/src/ATen/cpu/vec/vec_base.h`: generic `Vectorized<T>::exp()` and `log()` map scalar `std::exp` and `std::log`; the generic `vec_reduce_all` accumulates lanes sequentially.
  - `aten/src/ATen/cpu/vec/vec256/vec256_float.h`: AVX2 float `exp()` uses `Sleef_expf8_u10`; AVX2 `log()` uses the corresponding SLEEF vector logarithm.
  - `aten/src/ATen/cpu/vec/vec256/vec256.h`: AVX2 `VecReduceAllSIMD` uses a shuffle/tree reduction rather than the generic sequential lane accumulation.
  - `aten/src/ATen/native/cpu/SoftMaxKernel.cpp`: the last-dimension softmax uses `Vec::exp`, vector reduction, reciprocal and vector multiplication.
  - `aten/src/ATen/native/cpu/LogSoftmaxKernelImpl.h`: the last-dimension log-softmax uses vectorized map/reduce of exponentials and `Vec::log`.
- DEFAULT-vs-AVX2 results from the source-faithful C++ helper, identical across all 16 runners:
  - Vectorized exponentials: 22/1280 differing values; max absolute difference `5.960464477539063e-8`.
  - Softmax sum: 104/128 differing row sums; max absolute difference `4.76837158203125e-7`.
  - Log-softmax sum: 104/128 differing row sums; max absolute difference `4.76837158203125e-7`.
  - Log of the sum: 48/128 differing values; max absolute difference `1.1920928955078125e-7`.
  - Final softmax: 675/1280 differing values; max absolute difference `5.960464477539063e-8`.
  - Final log-softmax: 188/1280 differing values; max absolute difference `2.384185791015625e-7`.
- The capability-dependent drift is therefore explained by two explicit implementation changes together: generic scalar math vs AVX2 SLEEF vector math, and sequential lane accumulation vs AVX2 shuffle/tree reduction. The C++ helper reproduces the exact native output for both dispatch modes on every runner.
- Two interim cleanup attempts (ATen audit Runs #65 and #67) failed only because the Python loader still looked up an `entropy_probe` symbol after that auxiliary function had been removed from the C++ helper. No scientific result was taken from those failed jobs. The stale binding was removed; the clean Run #69 above completed 16/16 SUCCESS. The helper is now deliberately limited to exact softmax/log-softmax reproduction; entropy reduction is audited separately.

### 2. Fixed-input sum reduction and entropy decomposition

- Extended `audit_aten_normalization_kernels.py` with two deterministic 128×10 sum inputs:
  1. A fixed mixed-sign reduction matrix.
  2. An entropy-shaped fixed product matrix built from the same NumPy softmax/log-softmax reference arrays, so the exact product input is identical across DEFAULT and AVX2 jobs.
- **ATen audit Run #71**: GitHub Actions Run ID `51723988113`, commit `b960571b75ebea97ed84e4d8ce78df29551359c458b687e0d65072a2defd7b0f`, 16/16 jobs SUCCESS.
- For the generic fixed matrix, `torch.sum` produced one identical hash across all 16 runners/capabilities (`2679ac4c0bd241d972a2e327148172c2a4cbe4a7aa98c8ac100545d8653c20a4`). It differed from the float64 NumPy/scalar reference at 72/128 values, max absolute difference `5.960464477539063e-8`, but showed no DEFAULT-vs-AVX2 or cross-runner variation for this input.
- For the fixed entropy-shaped product matrix, `torch.sum` also produced one identical hash across all 16 runners/capabilities (`a7a643b5c289a5614c8c8d7e07ad2040af9333bd0c92cffa3c45002295149f5f)). It differed from the float64 NumPy/scalar sum at 88/128 values, max absolute difference `2.384185791015625e-7`, but again showed no DEFAULT-vs-AVX2 or cross-runner variation for the identical input.
- The native `torch_entropy` output itself still has two capability-group hashes (DEFAULT vs AVX2), with the previously measured 62/128 differences and max absolute difference `4.76837158203125e-7`. Since the same entropy-shaped product fed to `torch.sum` yields identical results across the two capabilities, the observed entropy drift in this fixed probe is upstream: the native softmax/log-softmax probabilities and log-probabilities differ before the sum. The sum kernel can differ from NumPy rounding, but it did not introduce a capability-dependent result for these fixed inputs.
- Keep this conclusion bounded to the tested 128×10 inputs. It does not prove that every possible reduction shape or value distribution is capability-invariant.

### 3. Artifact verification

- All 16 Run #69 artifacts and all 16 Run #71 artifacts were downloaded. All 32 ZIPs passed `zipfile.testzip() == None`; all 32 local SHA-256 values matched GitHub artifact metadata.
- Run #69 artifact ID and SHA-256:

- `17824830113` — `a2be7f4077d1cb3636c55c94b915a8f339e0a3c867169587dee3ef140c4fb5f0`
- `17824661193` — `512c89a2c2e00ba3b64bb1a390be9e0a18346dac694452050735865c2915518e`
- `17824476089` — `9b57a2524f24f7cbbd5f98922b1468911c659527f11b68c0b4fb8145b5f41b57`
- `17824322548` — `e299933f0065b45d87df8a2d46f8591fd6c5f42cd37288d25af1854d59eb2c8c`
- `17824318295` — `c6903d7e83333dfb46f8030d1b1de204d0a8e0003130e8652beae75b21b95921`
- `17824311631` — `fc29cecbcd7ccf2332a7c394880fa63d10fd9d6a427bf00d198d397aba10cc55`
- `17824276487` — `7542efc35e798497873a7afc4af8010cee245835ff1d5679fba9c51db1a65b57`
- `17824188865` — `5e18a5a69c9379e4a0638aaf0b29b7fb8278342bbc7a35df2af1520a9a89318e`
- `17824163169` — `1c13092f460dc4bc700149d8c0e8b29ddd213aa3b5be895aadc7e4f83b3e30f6`
- `17824107086` — `74ae3cadd84aac0818e576412dbb6a33e3366bce05d9784bee9f781666f235e0`
- `17823862806` — `685aa4a1770ada555b00aaa89810ec548c95953a0e64b2226b26d40b4bde5bf4`
- `17823823820` — `f54cff5f53b98d409bce0ea7833dff10da34bae9acb4398225c655e808d31639`
- `17823759625` — `c99d03a7b3fe9489109942286b251dc5353f5c78e4bf7dd68818fe9ed086d2f6`
- `17823563583` — `df5dff8068ae0788cfddaab3aaac6b219db75c4e37eff9fbc0b32bfeaf715e2a`
- `17823433929` — `5db821981354f233d91809f0778c0ea83c5c32aef248453074399bcb802d0f53`
- `17823074926` — `9e441dace3e457530cbaa5f3ef873abf3e578559d5d993d8e5dfef9e10bee829`

Run #71 artifact ID and SHA-256:

- `17824826344` — `74836af3d783946b0bfd546e82fd0c5ae266968860153bfddd45ab4244789a0b`
- `17824785796` — `eacf8eaf52872c141da1c328223ea53d2d7c1ec5247a8cd620c3dbdfae41b1e4`
- `17824716876` — `b4a2343fc2c921d6925781276561c1c98ba00d2cec1548977526eca63035d0f8`
- `17824621798` — `39c3d4b785cc4c8697da84534bd9054f1bb4d8daed5bbdf415a907963b06bcdd`
- `17824617389` — `74fd8f3d7d32c2c554c78fd66d1acd35ab949b9b476fb4ebd2dedcf6035725dc`
- `17824581112` — `f4576961ee13bdfc1b015c69100a918c9f5e7f8d2655c4be981f96dfcf5baaa3`
- `17824502979` — `f5314d95a70f65dc6e3b3ca639ecaf4c57c75b93a073c8e6441b373c8c846be7`
- `17824502941` — `7a112fc6d1c9fe7077e3aa78f1385be0e3d83f0a0635b14be09d307ef8b2f51f`
- `17824347777` — `bf6a4bb9f13983018da75cf53f69a092c7068e9c41b3ef2af0843eb370012eed`
- `17824283125` — `8ee2fa25586c09a89533dd72bf930c8b7541deccdea1c6d6ce44cc340ef44c52`
- `17823992606` — `d87af180f4ab642e8584b88d78bc75285bfadbfae6d7e307c23b0100ef518934`
- `17823824205` — `c4916bd7c1003fa4129e923201b2e5bbb8b58f055f992fc4d0c1d99699a35418`
- `17823793214` — `2c123de74c8f1fdb9cdbe7427f124c24a975fa0c5b71633be91113e0361918b9`
- `17823778521` — `d7023475ab1499db27fd20218454d71c05a5e52cec416632f205e23891125b26`
- `17823504047` — `8b0b4d8363f813a6b360065b88d14b02510fd4ec58941ef7cc3c6b6dac998844`
- `17823249465` — `5601db31cf1bcfba925cfef9952ca956b797ae722d003a076cc39af11fdf8e2f`

### 4. Safeguards and next point

- The Embodied Agent workflow for commit `21198e3704c75ba769102e24da71bd26ca0042693b3b22da16f69623de12eee6` completed Environment tests SUCCESS; every conditional PPO/training job was SKIPPED. ATen audit Runs #69 and #71 both completed 16/16 SUCCESS.
- Current branch remains `feature/core-evolution`, commit `b960571b75ebea97ed84e4d8ce78df29551359c458b687e0d65072a2defd7b0f`. Main HEAD remains `b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6`. Main, Production, browser simulation and original checkpoints remain untouched.
- No optimizer steps, environment steps, training, checkpoint loads/writes, promotions or acceptance-gate changes occurred.
- Numerical causes now separated:
  1. Tanh forward: oneMKL VML `vmsTanh` HA (Section 299).
  2. Manual log-softmax logarithm: oneMKL VML `vmsLn` HA (Section 300).
  3. Native softmax/log-softmax: generic-vs-AVX2 `Vectorized<float>` math and reduction order, directly reproduced by the C++ helper above.
  4. Native entropy: capability-dependent upstream softmax/log-softmax values; the same fixed entropy-shaped product summed identically across capabilities in this probe.
- Next: expand the source-faithful vector softmax/log-softmax probe over multiple last-dimension sizes (especially small action-like dimensions and vector-width boundaries) to map when the DEFAULT/AVX2 difference appears. Keep all work diagnostic-only; do not modify the training path, checkpoints, or acceptance gates.
- Next operational journal section: **Section 302**, after the next verified diagnostic result.


---

## Section 302 — 2026-12-25: DEFAULT/AVX2 softmax drift mapped across 11 last-dimension sizes

### 1. Shape-matrix audit

- Expanded `experiments/embodied-agent/audit_aten_vec_softmax_dispatch.py` to test contiguous 128-row inputs with last dimensions `2, 3, 4, 5, 7, 8, 9, 10, 16, 32, 64`.
- Each runner compiles the source-faithful DEFAULT and AVX2 C++ variants once, then evaluates both variants for every dimension. For every dimension, the matching C++ variant reproduced native `torch.softmax` and `torch.log_softmax` bit-for-bit on the runner's selected capability.
- **ATen audit Run #75**: GitHub Actions Run ID `51724410532`, commit `36b68df3dd4e1b50867f1d41bf9f3f4bb62e1ec9c3e7ba657a58e2116a94cbd3`, 16/16 jobs SUCCESS. The matrix covered eight CPU/capability combinations across five CPU models: AMD EPYC 7763, 9V45, 9V74 and Intel Xeon 6975P-C, Xeon Platinum 8573C.
- All 16 runners produced identical DEFAULT-vs-AVX2 difference counts for every tested dimension. Both C++ variants matched their corresponding native PyTorch output for all 11 dimensions on all 16 runners.

### 2. Exact DEFAULT-vs-AVX2 differing element counts

Counts below are for 128 rows; softmax/log-softmax/Vec-exp arrays have `128 × dim` elements, and the sum/log-sum arrays have 128 elements.

| Last dimension | Vec exp | Softmax sum | Log-softmax sum | Log(sum) | Softmax output | Log-softmax output |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 21 | 0 | 0 | 0 | 21 | 0 |
| 3 | 27 | 12 | 12 | 12 | 27 | 24 |
| 4 | 31 | 0 | 0 | 0 | 31 | 0 |
| 5 | 24 | 0 | 0 | 0 | 0 | 0 |
| 7 | 29 | 0 | 0 | 0 | 0 | 0 |
| 8 | 23 | 30 | 30 | 18 | 235 | 96 |
| 9 | 53 | 62 | 62 | 66 | 505 | 279 |
| 10 | 22 | 104 | 104 | 48 | 675 | 188 |
| 16 | 48 | 65 | 65 | 56 | 754 | 705 |
| 32 | 76 | 74 | 74 | 12 | 1388 | 273 |
| 64 | 615 | 90 | 90 | 17 | 3678 | 686 |

- Maximum absolute output differences remained small but increased in the intermediate row sums with larger dimensions. At dim 64, DEFAULT-vs-AVX2 max absolute differences were `3.814697265625e-6` for the sums, `2.384185791015625e-7` for log(sum), `7.450580596923828e-9` for softmax output and `4.76837158203125e-7` for log-softmax output.
- The result is not a simple “dimension ≥ 8” threshold:
  - Dims 5 and 7 had different vector-exp intermediates but identical sums and final softmax/log-softmax outputs.
  - Dims 2 and 4 had softmax output differences while log-softmax remained bitwise identical.
  - Drift becomes much larger for dims 8–64, but its exact propagation depends on the input shape and reduction result.
- This reinforces the earlier source-level conclusion: different vector exp implementations and reduction order can produce an intermediate difference that either cancels during normalization or propagates into the final distribution. A dimension alone does not determine the final drift.

### 3. Artifact verification

- All 16 Run #75 artifacts were downloaded; every ZIP passed `zipfile.testzip() == None`; all 16 local SHA-256 values matched GitHub artifact metadata.
- Artifact ID and GitHub SHA-256 digest:

- `17825041185` — `abe3f6b91ee40f222760a5194f8a21db3fd751589841511c9ed6b8588b120129`
- `17824995460` — `8586aae2e4f7769b4343797829a8046bfc52cb07766c9cbc006da4f1f64931ef`
- `17824975527` — `cbfa28499ccd6a626b9eec81a21c6ca667872308d516e86a18db704848d8ec1b`
- `17824841228` — `968a83b673048d4c14ceb47dafaf897886c069a70bcda59f4ba26f2c230bbf80`
- `17824776710` — `820e83ceed7771f43c9969feae9003d44e6b0d5c4deda4f6abdc77ae9beed369`
- `17824746129` — `8dc54c6b0a485c7eb7738fe1d06ad04f171ca0e5b6e1ed3ee32aa536ff61dc3b`
- `17824717723` — `d6d5f9b83bcbee4ca0d510c5f760f3875d69db742ea8ae1f6ecf38ba832704d7`
- `17824702665` — `c8b61e0ab1574597bc5b3ab937dbdafe36633a254f44ad516ce10525556a3d57`
- `17824631454` — `70a6d0e1c197288e33a3d034b3116a569edf2537f52091aa803b46e2c5ccf407`
- `17824626982` — `6bc9fd49d51c49114b16a421782f61f6f10dd43bda9759c1e5a3c92989ce844d`
- `17824319533` — `51701ca016fc352b10ba51dac8e07d7274c0ecb083eea5c88b09e86124a5bfa1`
- `17823998243` — `20b76c49f9009c9956d1c9660b323ad924fb48d35b81efabd8f935b857b64f67`
- `17823944307` — `80dda2856842f8e7c4997c519942306bbe864e38e46f03ab8f5dd2c8bf5467a6`
- `17823904554` — `75b7836a605832fdf55757af8c83e766f552474d69942848b296dbf5a0688c07`
- `17823723979` — `c468f2630b76987235958527676d54a939b9d896d6606cfabaa15c4fa277b906`
- `17823519578` — `576b90e02fd03608ecfbce43568191f38ad7f556fdd4d8b62a86e0699a5cf8ec`

### 4. Safeguards and next point

- The Embodied Agent workflow for commit `bba9cd2f6024bc8a0991794e3fe8c56b9ff949bd8a2ff44180f7c091ca8e6b53` completed Environment tests SUCCESS; all conditional PPO/training jobs were SKIPPED. ATen audit Run #75 completed 16/16 SUCCESS.
- Current branch is `feature/core-evolution`, commit `36b68df3dd4e1b50867f1d41bf9f3f4bb62e1ec9c3e7ba657a58e2116a94cbd3`. Main HEAD remains `b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6`. Main, Production, browser simulation and original checkpoints remain untouched.
- No training, optimizer steps, environment steps, checkpoint loads/writes, promotions or acceptance-gate changes occurred.
- Next: add dimensions around the remaining gaps (especially 6, 11–12, 15–17, 24 and 48) and compare contiguous versus strided layouts. Continue to keep all changes in the diagnostic-only path.
- Next operational journal section: **Section 303**, after the next verified diagnostic result.


---

## Section 303 — 2026-12-25: expanded softmax shape sweep and strided-layout normalization

### 1. Audit design and source-level interpretation

- Extended `experiments/embodied-agent/audit_aten_vec_softmax_dispatch.py` from 11 to 18 last-dimension sizes:
  `2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16, 17, 24, 32, 48, 64`.
- For each shape, the same deterministic logical 128×dim input was tested in four memory layouts:
  1. contiguous;
  2. row-padded (row stride = dim + 3);
  3. transposed storage (logical strides = 1, 128);
  4. column-strided (logical strides = 2×dim, 2).
- Source inspection of PyTorch v2.16.0 `aten/src/ATen/native/SoftMax.cpp` confirms both `softmax_cpu_out` and `log_softmax_cpu_out` call `input.contiguous()` before selecting the last-dimension kernel. Therefore a non-contiguous input is first copied to contiguous storage; the last-dimension vector kernel does not directly consume the original strided input. This is the expected source behavior the layout audit checks.
- The C++ DEFAULT/AVX2 helpers still compile the exact `Vectorized<float>` operations used by the last-dimension kernels. Each runner also compares the selected helper against native PyTorch output.

### 2. Run result and coverage

- **ATen audit Run #79**: GitHub Actions Run ID `51725696620`, workflow commit `fa6c375d817a0524dec8429a7dc2a05438b270a421f7174c31cf68e17a706fab`; all 16/16 jobs SUCCESS.
- The 16 jobs cover DEFAULT and AVX2 variants across six CPU models: AMD EPYC 7763, AMD EPYC 9V74, Intel Xeon 6975P-C, Intel Xeon Platinum 8573C, Intel Xeon Platinum 8370C and Intel Xeon 6973P-C.
- Every runner compiled both DEFAULT and AVX2 C++ variants. For every tested dimension, the C++ helper corresponding to the runner's selected CPU capability reproduced native `torch.softmax` and `torch.log_softmax` bit-for-bit.
- All 16 runners reported the exact same DEFAULT-vs-AVX2 differing-element counts for all 18 dimensions. There was no runner-specific variation in this fixed-input matrix.

### 3. DEFAULT-vs-AVX2 differing element counts

Counts below are for 128 rows. Vec-exp, softmax and log-softmax arrays have 128×dim elements; reduction and log-sum arrays have 128 elements.

| Last dimension | Vec exp | Softmax sum | Log-softmax sum | Log(sum) | Softmax output | Log-softmax output |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 21 | 0 | 0 | 0 | 21 | 0 |
| 3 | 27 | 12 | 12 | 12 | 27 | 24 |
| 4 | 31 | 0 | 0 | 0 | 31 | 0 |
| 5 | 24 | 0 | 0 | 0 | 0 | 0 |
| 6 | 25 | 0 | 0 | 0 | 25 | 0 |
| 7 | 29 | 0 | 0 | 0 | 0 | 0 |
| 8 | 23 | 30 | 30 | 18 | 235 | 96 |
| 9 | 53 | 62 | 62 | 66 | 505 | 279 |
| 10 | 22 | 104 | 104 | 48 | 675 | 188 |
| 11 | 20 | 106 | 106 | 17 | 301 | 96 |
| 12 | 47 | 105 | 105 | 14 | 1199 | 120 |
| 15 | 48 | 100 | 100 | 78 | 1205 | 984 |
| 16 | 48 | 65 | 65 | 56 | 754 | 705 |
| 17 | 53 | 37 | 37 | 18 | 560 | 238 |
| 24 | 57 | 40 | 40 | 22 | 879 | 453 |
| 32 | 76 | 74 | 74 | 12 | 1388 | 273 |
| 48 | 302 | 60 | 60 | 24 | 2675 | 807 |
| 64 | 615 | 90 | 90 | 17 | 3678 | 686 |

- The new gap dimensions show that drift is not controlled by one vector-width threshold. For example, dim 6 has 25 differing exponential intermediates and 25 differing softmax outputs but identical sums and log-softmax outputs; dim 11 has differences in all reduction stages and 301/1408 softmax outputs; dim 12 has 1199/1536 softmax outputs differing, while log-softmax differs at only 120/1536 values.
- The differing values do not imply a large numerical error; the exact counts measure bitwise inequality. The output differences remain in the low floating-point range observed in prior shape sweeps. The main finding is the shape-dependent propagation/cancellation of the different DEFAULT and AVX2 vector math/reduction paths.

### 4. Strided-layout results

- Across all 18 dimensions × four layouts × 16 runners:
  - Every non-contiguous input layout produced softmax output bitwise identical to the contiguous-input result.
  - Every non-contiguous input layout produced log-softmax output bitwise identical to the contiguous-input result.
  - There were zero layout mismatches and zero selected-capability C++-versus-native-PyTorch mismatches.
- This matches the source-level `input.contiguous()` call in `SoftMax.cpp`: the layout affects the input copy, but after normalization the same contiguous last-dimension kernel receives the same logical float32 values. This conclusion is specific to the tested float32 API paths and shapes.

### 5. Artifact integrity

- All 16 Run #79 artifacts were downloaded. Every ZIP passed `zipfile.testzip() == None`; all 16 local SHA-256 digests matched GitHub artifact metadata.
- Artifact ID — SHA-256:

- `17825785066` — `a82a5d2ed5f59a058604e27f66a1205f435f68df25de36b8928f7e36cd471147`
- `17825760143` — `7ee94e0421e85ddcaff507f6e33f248c96ddf0a42aa3e2e7eb304c651e42c22a`
- `17825650820` — `8cc2f2f2f36faadf05bec37038b552ece833e94908934a9e31e1005b39e85900`
- `17825570691` — `b26794dc0ea86fd64f036875aa32f33656810872700c4154c2ec21738dbb6125`
- `17825570687` — `66f9931f42933eeb764b0453e193f7717cb45ceac4097983cc11e90755354b47`
- `17825541097` — `e2bd017395050761c1a7e09bc65f5db7a42b501d8a3819649abe391bea081c99`
- `17825541089` — `2e8bc647537ee955583a6bcdf5f034e1c4b0ceb741ed8f8ead85d63cc7518dd7`
- `17825470353` — `83d19220d8b3af45acc2d3d5b5478f819a63bde104ec16b2b2cfdeebee4c4775`
- `17825275918` — `eb8378a46fb7467f0be8738646c25574de03fb42774496a79b453dfb4bf8d6bc`
- `17825261489` — `c071f873c244a3c7e63df8a9220c06edb32d267a8524d6243fdf6df6f9e723d6`
- `17825240952` — `9fe9b5ee2a07bf352923af23cc3371cae48c78a53c104a82576072362b9362a7`
- `17825177691` — `b05d7be3a01aec0712abf6bd21ee876ce9bdfec32da42e74f4aeb7708765ff92`
- `17825067676` — `f033f03853df200373d014b6fe02968243775054a80a46f4b99a12f4cf1c60ad`
- `17824794514` — `7ece85021e5239bfdc24d8fecfe18e0c0e3be1b48a97d505ea661fd5fb89de55`
- `17824784624` — `5577dabaa87b910757f16c34f355e472f6223dc0bd307d0f0fab27fab9c5a36e`
- `17824658583` — `7e762ec2298d86cb3da04347700e8c86c0c0749b2523ee38999b2a7ab7e578cc`

### 6. Safeguards and next point

- The Embodied Agent workflow for this diagnostic update completed Environment tests SUCCESS; all conditional PPO jobs, including the explicit PPO training job, were SKIPPED.
- Current working branch is `feature/core-evolution`, HEAD `920f8e612f698ac8eaed9c38064ae249e5c1964acd22f362c5d5b272cdbe0ed6`. Main HEAD remains `b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6`. Production, browser simulation and original checkpoints remain untouched.
- No training, optimizer steps, environment steps, checkpoint loads/writes, promotions or acceptance-gate changes occurred.
- Next: investigate whether the DEFAULT/AVX2 difference persists for action-vector dimensions under batch sizes representative of the policy's inference path (including one-row and small-batch inputs). Keep this read-only and separate from any training or acceptance decision.
- Next operational journal section: **Section 304**, after the next verified result.


---

## Section 304 — 2026-12-25: action-vector batch sizes and native CPU thread-count audit

### 1. Audit design

- Extended `experiments/embodied-agent/audit_aten_vec_softmax_dispatch.py` with a batch-size sweep for action-vector-like last dimensions `2, 3, 4, 6, 8, 10, 12, 16, 24, 32, 64`.
- For each dimension, evaluated batch sizes `1, 2, 4, 8, 16, 32, 128` using prefixes of the same deterministic 128-row input. Both DEFAULT and AVX2 source-faithful C++ helpers were compared with native PyTorch.
- Added a native PyTorch intra-op thread-count sweep for dimensions `2, 4, 8, 10, 16, 32, 64`, batch sizes `1, 4, 16, 128`, and thread counts `1, 2, 4`.
- The audit remains fixed-input and read-only; it does not load a policy checkpoint, execute an environment, or perform optimizer/training work.

### 2. Run result

- **ATen audit Run #84**: GitHub Actions Run ID `51726128400`, workflow commit `1de94ce50fe094d523bcc194ceb3e65f065dd13835e1d916d632181d05f218b0`; all 16/16 jobs SUCCESS.
- Coverage: six CPU models — AMD EPYC 9V74, EPYC 7763, EPYC 9V45, Intel Xeon 6975P-C, Xeon Platinum 8370C and Xeon Platinum 8573C — with DEFAULT and AVX2 selected-capability configurations represented.
- Every runner compiled both C++ variants. For every tested dimension and batch size, the selected-capability C++ softmax/log-softmax output matched native PyTorch bit-for-bit.

### 3. Batch-size invariance

- Across all 16 runners × 11 dimensions × 7 batch sizes:
  - Native softmax output was bitwise identical to the corresponding prefix of the 128-row reference batch.
  - Native log-softmax output was bitwise identical to the corresponding prefix of the 128-row reference batch.
  - There were zero batch-prefix mismatches and zero selected-capability C++-versus-native mismatches.
- DEFAULT-vs-AVX2 difference counts were also identical across all 16 runners for every dimension and batch size. The count grows with the number of rows because additional independent rows are included; the values for any given row do not change when the batch is enlarged.
- Example: for dim 10, DEFAULT-vs-AVX2 softmax/log-softmax differences were 0/4 at batch 1, 20/4 at batch 4, 80/32 at batch 16, 172/48 at batch 32, and 675/188 at batch 128. These are counts of bitwise-different output elements, not error magnitudes.

### 4. Intra-op thread-count invariance

- Across all 16 runners × 7 dimensions × 4 batch sizes, native PyTorch outputs with 2 and 4 intra-op threads were bitwise identical to the corresponding 1-thread outputs.
- There were zero softmax mismatches and zero log-softmax mismatches across thread counts 1, 2 and 4.
- This is consistent with the last-dimension kernel's row-wise work partition: each row's reduction is local to that row, so changing the number of rows assigned to workers does not alter the per-row reduction order for the tested float32 inputs.
- The result is bounded to the tested dimensions, batch sizes, PyTorch 2.16.0 CPU build, and thread counts. It does not prove every ATen reduction or every CPU kernel is thread-count invariant.

### 5. Artifact integrity

- All 16 Run #84 artifacts were downloaded. Every ZIP passed `zipfile.testzip() == None`; all 16 local SHA-256 digests matched GitHub artifact metadata.
- Artifact ID — SHA-256:

- `17825940039` — `34c609f025238e98300d0f0cd1ba678f10cda32027a39c818c510a9b33ec49c8`
- `17825860014` — `c4fa1a4019a5322718a7bf2c619880c6532ad577c117b2a83dc10e45c37f73a2`
- `17825795012` — `17352ba5a0406cf9a1d77857dc80094cdeee5987c54b1d71f42591fbfd9cb91f`
- `17825670469` — `4d7929312ded5d70717b35a97987be268cfd12312dcd6a4943f54ff23583cf3a`
- `17825610964` — `a8b9c29a03d5ef8786f60f4f9676bd6bcbd02d2052b56f9d80d68aaf0de957e2`
- `17825576336` — `a81f868da0dbf0818d82218d3ad350fe9c9a17e0c39160c0c33cbdba30ab426c`
- `17825357863` — `1affbffcd663bde2c39a72feacb3fb77d448473d244c35f44beffdcf06a728cc`
- `17825331940` — `e0f1879857b9332213985561ab8351359d7f902f52d71134a583cd92cd1377c9`
- `17825296440` — `3de37242112b3a3f8e5bf8e2b4f60182536f9a25b5bf2ec1dd5559ea2381824e`
- `17825232109` — `c2294fea04286c90f036bbaca58e794b9ed9e399673a5e14e41ca2c74d368de1`
- `17825138976` — `f7abc56c72b7597d2f001a263dbce2c12f96f188aa3184e476170476b8d1c897`
- `17825078258` — `7c5ce8f85f9cb06524728e9e63588deaedc48835d85aae439e286d5c2df672e6`
- `17824992339` — `f4ae39224c56b13d3c490dbb452c4d269b6626942cf5eca81bb45550f357f8ce`
- `17824904011` — `c816cd089733112f85cf1775bbe15bc53825de477e45d4f377e5c0265f29de06`
- `17824518736` — `41871411259954665a111ea8a79bd19d857f59c8c00a31323b580ddee1f18ffd`
- `17824483986` — `88214d8390d68a93d88af1662a36f1f607c0e3a2324ce80c3f5e2f4882c7d5bd`

### 6. Safeguards and next point

- The Embodied Agent workflow completed Environment tests SUCCESS; all conditional PPO jobs, including the explicit PPO training job, were SKIPPED.
- Current working branch is `feature/core-evolution`; Main remains unchanged. Production, browser simulation and original checkpoints remain untouched.
- No training, optimizer steps, environment steps, checkpoint loads/writes, promotions or acceptance-gate changes occurred.
- Next: use a small fixed set of policy-like action dimensions to audit the native last-dimension softmax backward kernel, separating its reduction and elementwise stages. Keep the experiment synthetic and diagnostic-only; do not connect it to policy training or checkpoint evaluation.
- Next operational journal section: **Section 305**, after the next verified result.


---

## Section 305 — 2026-12-25: exact backward-kernel reproduction after isolating FP contraction

### 1. First backward probe and the compiler-mode confound

- Added `experiments/embodied-agent/audit_aten_vec_softmax_backward.py`, implementing the PyTorch v2.16.0 last-dimension backward expressions with the same ATen vector helpers:
  - Softmax: `vec::map2_reduce_all(grad, output, multiply, add)`, followed by `vec::map2((grad - sum) * output)`.
  - Log-softmax: `vec::reduce_all(grad, add)`, followed by `vec::map2(grad - exp(output) * sum)`.
- The first version compiled only with default compiler contraction behavior. Its forward inputs were native PyTorch outputs held fixed while both DEFAULT and AVX2 backward helpers ran, so the test isolated backward math from forward-dispatch differences.
- That first pass showed the AVX2 helper matched native AVX2 backward, but the DEFAULT helper differed by small float32 amounts. This was not treated as an ATen-kernel scientific conclusion: the helper's compiler floating-point contraction mode had not yet been matched to the native build.

### 2. Controlled FP-contraction ablation

- Added separate `DEFAULT_NO_FMA` and `AVX2_NO_FMA` helper builds using `-ffp-contract=off`, retaining the original DEFAULT and AVX2 builds as the contraction-enabled comparison.
- **ATen audit Run #93**: GitHub Actions Run ID `51727004970`, commit `21a8170589d3e1b18ddb1fe1fefd44b1af9d5e1e5f73ef9ac292462d0d984d6c`; all 16/16 jobs SUCCESS.
- Each runner tested 12 last dimensions `2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32, 64` and batch sizes `1, 4, 16, 128`: 48 fixed cases per runner, 768 runner/case combinations across 16 runners.
- For every DEFAULT-selected runner, `DEFAULT_NO_FMA` matched native PyTorch softmax-backward and log-softmax-backward outputs bit-for-bit across all 48 cases.
- For every AVX2-selected runner, the contraction-enabled `AVX2` helper matched native PyTorch softmax-backward and log-softmax-backward outputs bit-for-bit across all 48 cases.
- Therefore, the native backward paths in this pinned PyTorch CPU build are reproduced when the helper uses the matching contraction behavior: DEFAULT with contraction disabled; AVX2 with contraction enabled. This is an observed equivalence for the tested build/paths, not a claim about every compiler or PyTorch release.

### 3. What happens when the contraction mode is inverted

- Across the eight DEFAULT-selected runner configurations (384 cases):
  - The contraction-enabled DEFAULT helper differed from native softmax backward in 168/384 cases, with 26,904 output elements differing in aggregate.
  - It differed from native log-softmax backward in 384/384 cases, with 37,640 output elements differing in aggregate.
  - The `DEFAULT_NO_FMA` helper had zero differing outputs for both backward operators.
- Across the eight AVX2-selected runner configurations (384 cases):
  - The no-contraction `AVX2_NO_FMA` helper differed from native softmax backward in 48/384 cases, with 1,904 output elements differing in aggregate.
  - It differed from native log-softmax backward in 384/384 cases, with 37,160 output elements differing in aggregate.
  - The contraction-enabled `AVX2` helper had zero differing outputs for both backward operators.
- These counts are bitwise mismatch counts; observed maximum absolute errors remained small. The result explains why an apparently source-identical C++ expression can fail to reproduce ATen backward until the target-specific floating-point contraction behavior is matched.

### 4. Artifact integrity

- All 16 Run #93 artifacts were downloaded. Every ZIP passed `zipfile.testzip() == None`; all 16 local SHA-256 digests matched GitHub artifact metadata.
- Artifact ID — SHA-256:

- `17826255044` — `b4a315459281c0537b3a68d9c8ab3f4eca254709eaaeeeebd63aea5933955b00`
- `17825990650` — `09d24c9741edd246ca3351b4f481edb6816bbee5e73fc5511956e0a5c5d9fe1c`
- `17825941592` — `07a123dfae9c4748dff98a1559497af5b0be481e24028901432bb633315ad78a`
- `17825916755` — `5bacca9a02711a7af54a0a0ebc562c3fd5aeec26921ca37c63fccb92ea732c0f`
- `17825911880` — `d1bd09d503fb3eb3a36616094fb1812bd217a70a052048bdcc6792656ad3749b`
- `17825836740` — `5ea26f8b5ac87918757e9930825888d282e2a93ac0d366427d6c578b7947efa4`
- `17825547311` — `f98f475b73fdc74b0635621dec1c3313ee5fb09858a2cbd6de231d80b035c6f8`
- `17825456992` — `0cd394d61cd113e1cdcd020ece16f1565ab1cdf1ba3c23a2dbfeaa04a3d5dcb8`
- `17825423948` — `9cfa54665bb8638c743b5ad9e3ee1999c62735349ee4aa193c2eefa7ae487802`
- `17825333042` — `23c1e83e234b67504dc96e641967a5637e6e2187d79d28ea25e3a696e7e0a12c`
- `17825323030` — `d038e87afa6ba8a0a85bda4e28e96ba0d55d7290c4bdcec6839567adca4f36e7`
- `17825053222` — `21a4348853bc50bb809704c8a4be6457ad7f79b0db32b102ce38c1dd1e42b39f`
- `17825023482` — `d09788a8165b20ba5f4bea092a207ae5c64bddc0040d54aff70c43fe60a7397b`
- `17824849747` — `75cf3e70c4bc7a6127d4fadd432a851b5bdcf75b18d907e2e3c7f2cf92c8b20a`
- `17824844731` — `8e1af99f2f307b73e44d0de44d1d14aca9e7249e3832cf8a7e3c31b3899572e7`
- `17824813598` — `6ba3cf65312a3ac1354fe3acb221063d0da7898db132e543b0a26472b9b08181`

### 5. Safeguards and next point

- The Embodied Agent workflow completed Environment tests SUCCESS; all conditional PPO jobs, including the explicit PPO training job, were SKIPPED.
- Work remains on `feature/core-evolution`. Main, Production, browser simulation and original checkpoints remain untouched.
- No training, optimizer steps, environment steps, checkpoint loads/writes, promotions or acceptance-gate changes occurred.
- The forward and backward last-dimension softmax/log-softmax paths are now source-faithfully reproduced for the tested float32 inputs when the per-capability compiler contraction behavior is matched. Keep the two separate: forward drift comes from vector math/reduction dispatch; backward reproduction additionally requires matching floating-point contraction.
- Next: inspect the backward helper's intermediate reduction sums against an independent high-precision reference and map which mismatches arise from the reduction stage versus the elementwise stage. Keep all probes fixed-input and read-only.
- Next operational journal section: **Section 306**, after the next verified result.


---

## Section 306 — 2026-12-25: backward reduction and elementwise stages separated

### 1. Controlled stage-isolation probe

- Extended `experiments/embodied-agent/audit_aten_vec_softmax_backward.py` with separate C++ elementwise-only functions for softmax and log-softmax backward. Both compiler variants receive the exact same precomputed reduction sum, so this comparison changes only the elementwise implementation's floating-point contraction mode.
- Added independent float64 references for the two reduction sums:
  - Softmax backward sum: float64 accumulation of float32 `grad × output`, rounded once to float32.
  - Log-softmax backward sum: float64 accumulation of float32 `grad`, rounded once to float32.
- **ATen audit Run #97**: GitHub Actions Run ID `51727583526`, commit `0966716b28902438d025c6a2eae72fbf26fd62194a5a82ada6148edb08bc2a00`; all 16/16 jobs SUCCESS.
- The matrix remains 12 last dimensions × 4 batch sizes = 48 fixed cases per runner, across 16 runner artifacts.

### 2. Softmax backward: contraction effect is in the reduction stage

- With the same reduction sum supplied to both elementwise-only variants, DEFAULT FMA vs no-FMA softmax elementwise outputs were bitwise identical across all 16 artifact sets: zero differing values.
- The same-sum AVX2 FMA vs no-FMA softmax elementwise outputs were also bitwise identical: zero differing values.
- The reduction sums themselves did change with contraction:
  - DEFAULT FMA vs no-FMA: 5,600 differing row-sum values in the aggregate across the 16 artifacts.
  - AVX2 FMA vs no-FMA: 928 differing row-sum values in the aggregate across the 16 artifacts.
- Therefore, for this fixed-input matrix, the softmax-backward contraction effect is localized to the `grad × output` reduction stage. Once the same sum is supplied, the elementwise `(grad - sum) × output` stage is invariant to the contraction flag.

### 3. Log-softmax backward: contraction effect is in the elementwise stage

- Log-softmax backward reduction is a sum of `grad` values. Its output was bitwise identical between FMA and no-FMA builds for every tested row: zero FMA-dependent reduction-sum differences.
- With the same reduction sum supplied to both elementwise-only variants:
  - DEFAULT FMA vs no-FMA elementwise outputs differed at 74,720 elements in the aggregate; maximum absolute difference `1.1920928955078125e-7`.
  - AVX2 FMA vs no-FMA elementwise outputs differed at 74,912 elements in the aggregate; maximum absolute difference `5.960464477539063e-8`.
- Thus the log-softmax-backward contraction effect is localized to the elementwise `grad - exp(output) × sum` expression, not its reduction sum. This directly separates the two sources rather than inferring them from final gradients alone.

### 4. Float64 reduction reference checks

- The selected DEFAULT/no-FMA softmax-backward sum differed from the float64 reference at 7,000 row sums across the DEFAULT-selected runner set; maximum absolute difference `5.960464477539063e-8`.
- The selected AVX2/FMA softmax-backward sum differed from the float64 reference at 6,368 row sums across the AVX2-selected runner set; maximum absolute difference `4.470348358154297e-8`.
- The selected DEFAULT/no-FMA log-softmax-backward sum differed from the float64 reference at 6,328 row sums; maximum absolute difference `4.76837158203125e-7`.
- The selected AVX2/FMA log-softmax-backward sum differed from the float64 reference at 5,488 row sums; maximum absolute difference `2.384185791015625e-7`.
- These are expected finite-precision reduction differences against a high-precision reference, not failures of the native-kernel reproduction. The matched C++ helper continues to reproduce native PyTorch backward outputs bit-for-bit.

### 5. Artifact integrity

- All 16 Run #97 artifacts were downloaded. Every ZIP passed `zipfile.testzip() == None`; all 16 local SHA-256 digests matched GitHub artifact metadata.
- Artifact ID — SHA-256:

- `17826335477` — `ee14ca20a707ca3821eae85ceb1faf14e86967891bebdd2d9c485d15b015bc0d`
- `17826290910` — `6b9710cd9dd98b0e4eb0efd6352c72f32cdf261b249733dc27b09478a1c77098`
- `17826091828` — `af0b6026265eb06c6b2251c8fb91d7735176133126531dbbfde0828b70d9fbbe`
- `17825962299` — `6db0184167f699ae451e182b37075db12fd5fa4d426a5b1367d076d3267a3ef2`
- `17825912935` — `ef86eb05899404d6b4a0d69c570b141ab08236a38aed060e7879858936d46880`
- `17825893034` — `2caca5d849ebb004d8b9da1117c78def4c0ee4e38525ffa2e3e61b5d5fe7830d`
- `17825733006` — `04539e3e452731aba113a8afbc37da5246b9ef1d811f859bc239687346e61f00`
- `17825629219` — `1592ec9c8fa064261e5a52ff11082297b00d5e932ed74b9f3a9d3564a0777609`
- `17825522453` — `b4aeb93ecb3be7730e0e1dffb101f71a70aa937af0fd3de10184097c90920d7f`
- `17825442445` — `b2cc6e8dff8bfe76aeddac71a22b22614294a270c46a8fbd96755cdef489b314`
- `17825277976` — `60e9f703386c3aa0cc766e662b2bbc22dfd06b3b1228d624de06253c8f492cdc`
- `17825268159` — `0f9d65ddb30c6329ef24f4d3d9e456ae72770ba6b1c964ada0db2e69cd32b5d1`
- `17825109531` — `e97da151489b45d8257fbbfd9d46dbb7e558a5bf84f9e93c0e0c21cad8dc3c4e`
- `17825088867` — `3983e0f72914b1aed5c076d20f4790a94e68edde70f70ec6d7eb593192371b81`
- `17824709797` — `65fda6e04e80c42490a0abb001e87d39fdb862647c6265d35d666d8f4b61d342`
- `17824709788` — `87a223c1f833ebc5afc7edc8ab8ba662e1667c532c58fb1922c541f4c8d9548a`

### 6. Safeguards and next point

- The Embodied Agent workflow completed Environment tests SUCCESS; all conditional PPO jobs, including the explicit PPO training job, were SKIPPED.
- Work remains on `feature/core-evolution`. Main, Production, browser simulation and original checkpoints remain untouched.
- No training, optimizer steps, environment steps, checkpoint loads/writes, promotions or acceptance-gate changes occurred.
- Next: audit non-contiguous `grad` and forward-output tensors for the backward API, confirming whether the CPU wrapper's contiguous copies normalize layout before the backward last-dimension kernel. Keep the tests synthetic and read-only.
- Next operational journal section: **Section 307**, after the next verified result.


---

## Section 307 — 2026-12-25: backward API strided-input normalization verified

### 1. Audit design and source basis

- Extended `experiments/embodied-agent/audit_aten_vec_softmax_backward.py` to call the low-level ATen CPU backward operators directly with non-contiguous upstream-gradient and forward-output tensors.
- Five input-layout combinations were tested for both softmax and log-softmax backward:
  1. both inputs contiguous;
  2. row-padded gradient, contiguous output;
  3. contiguous gradient, transposed-storage output;
  4. column-strided gradient, row-padded output;
  5. transposed-storage gradient, column-strided output.
- This follows the PyTorch v2.16.0 source in `aten/src/ATen/native/SoftMax.cpp`: `softmax_backward_cpu_out` and `log_softmax_backward_cpu_out` each call `grad.contiguous()` and `output.contiguous()` before selecting the last-dimension backward kernel. The experiment checks that this normalization preserves the same logical float32 values and result.

### 2. Run result

- **ATen audit Run #102**: GitHub Actions Run ID `51728334074`, commit `82bf7084c41cc87efea7f661eedb466ad84c1418b2235377a4f55da4757658b5`; all 16/16 jobs SUCCESS.
- Coverage: 12 last dimensions × 4 batch sizes × 5 layout combinations × 2 backward operators × 16 runner artifacts = 3,840 layout/operator/runner comparisons.
- Across all 3,840 comparisons, the strided-input backward result was bitwise identical to the contiguous-input baseline. There were zero softmax-backward mismatches and zero log-softmax-backward mismatches.
- The result held for every tested batch size (1, 4, 16, 128), dimension (2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32, 64), and tested CPU/capability runner.
- Together with the source-level `contiguous()` calls, this confirms that for these float32 last-dimension paths, the original gradient/output strides do not change the backward kernel's logical input values or output.

### 3. Artifact integrity

- All 16 Run #102 artifacts were downloaded. Every ZIP passed `zipfile.testzip() == None`; all 16 local SHA-256 digests matched GitHub artifact metadata.
- Artifact ID — SHA-256:

- `17826590218` — `2a4d7e91c1aeb2331f40ab2824dd19791325624579065ad71d4620c5f892adf5`
- `17826491377` — `f7a66749bdf471fbf76e1b08915b46a9b5229e054b28c1f3c0728dafe004d03a`
- `17826485979` — `f41a327c7f2b2ed8029b782260b742518f146d9a7641d75a83640be8d88a40b0`
- `17826480566` — `b975bf9f36c2c29643ebd8a37cd3220e2f92be756169af571b3cadc4514062f8`
- `17826441649` — `8bf7b162ffc38c878e75c1b01ecde9cd39ce25f072062e7932ccfc3868f4d8f6`
- `17826331126` — `70965c0b76867b365d7cd68cfd35454f6e6bacc62a04f8df7d4bdfc7fdbb8c2e`
- `17826101502` — `f696319264949743ebed050d0e59b72fd8bfa4e243635d2896fca3d48c540d2a`
- `17826001778` — `b076336c862e426126edb463bc26c7727f393a6ae26357370da616976c0495aa`
- `17825927101` — `49c386d1db9c59ac9f4d224c357b21be946eff82d6758d2c61df9c7392d1a9a3`
- `17825827583` — `3973dd83e71d8e882597c988221ce26f8a813808cf52fa34d37cbc745af48cdf`
- `17825802374` — `b10528ba0e718e699598302149fbf3375cc5a1f8ae1c9ec8aeb39250b4c37365`
- `17825659575` — `8a0d7f75ad2960b6140e5171b5db8b4bc44b24d482c0ede14774f918aca872dd`
- `17825633010` — `07eb83e03f852744fb3dfbc1dda5a5bfc32576e3c319e15d3c152bb29806fe2e`
- `17825298914` — `5ddd401addf68b1ca6248e67ee4d43a548150faeeea3773c7ac42b82a9fb7c75`
- `17825084363` — `961ac4c72834377deb4048aae5bfcddb9c301916e601a8e92b5c755a7504f255`
- `17825009851` — `d24fba5d1b55e9e3ee7e42116122159dd43486fe2da95f39547b62d70ebeafb3`

### 4. Safeguards and next point

- The Embodied Agent workflow completed Environment tests SUCCESS; all conditional PPO jobs, including the explicit PPO training job, were SKIPPED.
- Work remains on `feature/core-evolution`; Main remains unchanged. Production, browser simulation and original checkpoints remain untouched.
- No training, optimizer steps, environment steps, checkpoint loads/writes, promotions or acceptance-gate changes occurred.
- Next: test whether native softmax/log-softmax backward remains bitwise invariant when the CPU thread count changes from 1 to 2 or 4 across the same action-vector dimensions and batch sizes. Keep this read-only and synthetic.
- Next operational journal section: **Section 308**, after the next verified result.


---

## Section 308 — 2026-12-25: AVX2 softmax-backward output depends on native thread count; standalone parallel replicas do not

### 1. Native thread-count result

- **ATen audit Run #106**: GitHub Actions Run ID `51728853626`, commit `d3c6ef2900d76b370087c3ae75369d60d4de7258e280afae5ada359ad593d0d2`, 16/16 jobs SUCCESS.
- Tested native ATen softmax and log-softmax backward at thread counts 1, 2 and 4, across the same 12 dimensions and four batch sizes (1, 4, 16, 128).
- DEFAULT-selected runners were bitwise invariant across all three thread counts for both backward operators.
- AVX2-selected runners showed a narrowly bounded exception:
  - Softmax backward changed between 1 thread and 2/4 threads only for dimensions 10 and 12, at batch sizes 4, 16 and 128.
  - Log-softmax backward remained bitwise invariant across 1, 2 and 4 threads.
  - Thread-2 and thread-4 softmax outputs were themselves bitwise identical.
  - Across the 8 AVX2-selected runner artifacts, the two multi-thread settings produced 3,808 differing output elements in aggregate versus the one-thread output; maximum absolute difference was `7.450580596923828e-9`.
- Every observed AVX2 thread-1 result matched the AVX2 FMA-enabled C++ helper. Every AVX2 thread-2/thread-4 result matched the AVX2 `-ffp-contract=off` helper. DEFAULT results at all thread counts matched the DEFAULT no-contraction helper.
- This is a real native-kernel thread-count sensitivity in the tested build, not a forward softmax effect: the separate forward thread sweep in Section 304 was bitwise invariant.

### 2. OpenMP and ATen parallel replicas

- Added three diagnostic replicas to `audit_aten_vec_softmax_backward.py`:
  1. a direct OpenMP parallel loop using the same ATen `Vec` operations;
  2. a helper using the actual `at::parallel_for` template;
  3. a source-shaped template clone of PyTorch's `_vec_host_softmax_backward_lastdim<scalar_t, false>`, including `c10::irange`, `Vectorized<opmath_type<scalar_t>>`, and the same reduction/map expressions.
- **ATen audit Run #109** (OpenMP replica), **Run #111** (ATen `parallel_for` replica), and **Run #113** (source-shaped template clone) all completed 16/16 jobs SUCCESS. Run #113 commit: `f12f2b535b48508a4170f941e1b97d7dc04c8f63d336bb70ea4a8588d5228d71`.
- All four standalone helper builds (DEFAULT, DEFAULT no-FMA, AVX2, AVX2 no-FMA) were bitwise invariant across helper thread counts 1, 2 and 4. The manual OpenMP helper and both `at::parallel_for` replicas did not reproduce the native thread-dependent output.
- The source-shaped helper nevertheless reproduced the native output exactly when the corresponding contraction mode was selected:
  - DEFAULT: DEFAULT no-FMA matched native at 1, 2 and 4 threads — 1,152/1,152 runner/case/thread comparisons.
  - AVX2: AVX2 FMA matched native at 1 thread; AVX2 no-FMA matched native at 2 and 4 threads — 1,152/1,152 comparisons.
- Interpretation is deliberately bounded: the difference is not reproduced by a generic OpenMP loop or a standalone copy of ATen's `parallel_for` template. The behavior appears specific to the shipped PyTorch softmax-backward kernel's compiled execution path/build context. The precise binary-level cause remains unresolved; do not claim that OpenMP itself is the cause.

### 3. Artifact integrity

- Run #106 and Run #113 artifacts were downloaded; all 32 ZIPs passed integrity checks and their local SHA-256 digests matched GitHub artifact metadata.
- Run #113 artifact ID — SHA-256:

- `17827650058` — `d8772ea12650a12a1eabe26902b16e6b19f64be19fad9ef2c5e3f0d4f464560a`
- `17827565458` — `50f3cc28f6f4d0d0582c839d2878bf4f748c26811cb4dbc6eb8982f324461bb2`
- `17827500415` — `f6f1d8982c3ffe4276df3e79a4691f87fc1664cfd00c28b277da77e51cc52118`
- `17827495537` — `56b101bca7e0e9d34442862f643087e4720c544ef0f422f67ecd02a6df3197ae`
- `17827410638` — `2cd4d4b1c8d1eb16a4fcf4fb53da668bb2a43285a51437b8a632cc7d468519dc`
- `17827311022` — `2fa7af55da89b57ed8a468cce42d306db708c82f28f6bf60c88149b91e403ee9`
- `17827187489` — `23326d6954f7416b74c0a5b470048684044b8c23b2a0093e6561daef31115d2b`
- `17827161339` — `74913465e45b75dcc652a154d71959d87f7f950f8d1b4cb465faf114eec7877b`
- `17827098091` — `a8aa1ca8affeb4787be17b6d45e307864dc9abb020748ac39fb1b06d690c21f5`
- `17827032435` — `ab32c7124d3f8d795c6df84c68a924d1a08950fbab538d668f545cd99cf803ff`
- `17826998681` — `7fa84d10a1b4211076364aecdb826999a46ac6ef92f65c180390fc37edb1bcae`
- `17826952151` — `d1dc7b493037e9fe9dd457aee9b7d7e258d4f466c9c5d68af77da7e8b786a0be`
- `17826949147` — `8b456277bcabf2a5aee4b14e931a1aaffc6c4b741770d85dfecb257d928f7f1f`
- `17826613986` — `b59117f056d4338b8fd5ec34f665a212ca83ca45fdef005ac63bf7c1673bd0fa`
- `17826378695` — `0175f5d643efcc107d62ea793b114ab3136f0bd5f5ffef6db1a7f9b81e904cf2`
- `17826249294` — `609d379212a56ed4e06ff59f66b2857ba1bb0b0c547b8a84f83e92d68a63274b`

### 4. Safeguards and next point

- The Embodied Agent workflow for Run #106 and Run #113 completed Environment tests SUCCESS; all conditional PPO jobs, including the explicit PPO training job, were SKIPPED.
- Work remains on `feature/core-evolution`; Main, Production, browser simulation and original checkpoints remain untouched.
- No training, optimizer steps, environment steps, checkpoint loads/writes, promotions or acceptance-gate changes occurred.
- Next: inspect the shipped `libtorch_cpu.so` symbols/disassembly and compiler/build metadata around the AVX2 last-dimension softmax-backward kernel. Determine whether the serial and parallel paths contain different generated arithmetic. Keep this diagnostic-only; do not change thread settings in the training workflow or patch the kernel.
- Next operational journal section: **Section 309**, after the next verified result.


---

## Section 309 — 2026-12-25: shipped AVX2 backward-kernel binary fingerprinted and disassembled

### 1. Binary and build identity

- **ATen audit Run #126**: GitHub Actions Run ID `51733680082`, commit `3abb5e11aafbc87a31d2a8961189ff5b58d10462b2be93b7dc12a22a453d0b50`; all 16/16 jobs SUCCESS.
- All 16 runners reported the same `libtorch_cpu.so` SHA-256: `a5c589a3f16b1784c8b340f1a94b1568da1342c88cf0badf94a07356c1f016e0`. The binary is therefore identical across the tested runner/capability matrix.
- Captured build metadata: PyTorch `2.16.0`, GCC `13.3`, OpenMP `4.5`, MKL `2026.2`; AVX2 jobs report CPU capability usage `AVX2`.
- Reported C++ flags include `-O2`, `-fno-math-errno`, and `-fno-trapping-math`; the captured `CXX_FLAGS` string does not explicitly list `-ffp-contract`.

### 2. Native kernel symbols

The size-bounded `nm -S` and `objdump` inspection identified three compiled softmax-backward kernel bodies in the same binary:

| Dispatch body | Address | Size | FMA / vector instruction counts |
|---|---:|---:|---|
| DEFAULT | `0x40d03a0` | 11,770 bytes | No AVX `vfmadd`, `vmulps`, `vaddps` or `vsubps` instructions in this body |
| AVX2 | `0x736cde0` | 10,606 bytes | 11 `vfmadd`, 23 `vmulps`, 47 `vaddps`, 11 `vsubps` |
| AVX512 | `0x7fbb6e0` | 13,647 bytes | 10 `vfmadd`, 24 `vmulps`, 91 `vaddps`, 11 `vsubps` |

- The AVX2 softmax-backward body contains both fused multiply-add instructions and separate multiply/add/subtract sequences. Its disassembly also contains calls to `at::in_parallel_region()`, `at::get_thread_num()`, `at::internal::set_thread_num(int)`, and `c10::ParallelGuard`.
- The AVX2 log-softmax-backward body at `0x736a730` (9,904 bytes) contains 13 `vfnmadd` and 57 `vaddps` instructions, with no `vfmadd`. The AVX512 log-softmax body at `0x7fb80f0` (13,804 bytes) contains 13 `vfnmadd` and 100 `vaddps`.
- These binary observations are consistent with the earlier stage-isolation result: softmax backward has a fused multiply/add reduction path, while log-softmax backward has fused negative multiply-add in its elementwise expression.

### 3. What the disassembly does and does not establish

- The binary confirms that the shipped AVX2 softmax-backward implementation contains both FMA and separate vector arithmetic sequences, and that it manages parallel-region/thread state inside the kernel body.
- Combined with Section 308, the native thread-1 output matches the FMA-enabled helper, while native thread-2/thread-4 output matches the no-FMA helper for the affected AVX2 shapes.
- The disassembly captured the relevant instructions and parallel-state calls, but did not yet prove which exact branch is taken for each thread count. Do not claim that the FMA instruction is always executed, or that OpenMP itself is the root cause. The precise branch-to-thread mapping remains open.
- No kernel patch or workaround was applied.

### 4. Artifact integrity

- All 16 Run #126 artifacts were downloaded; every ZIP passed `zipfile.testzip() == None`; all 16 local SHA-256 digests matched GitHub artifact metadata.
- Artifact ID — SHA-256:

- `17828730572` — `735657f162a0ef81fed927fe36f9100ae7f1c91910b802f5983aa3052d0edb8c`
- `17828700758` — `de64ced57fc9f0027aac0c2c87509ea0a22e54238a97d36ba86309853290948d`
- `17828422359` — `50308ccd564036001938ffd3c7bcb69c00bbbaedfabdd6d0a82b4e3f7347a846`
- `17828206474` — `2be551c1b7ad915cd02c0ba51341dad4f365876d187ff1f4c2aa2379f5b915f9`
- `17828176569` — `9dfa77332286d92aed49124b7ac22be8cc804c23a8e9d25dd80e73859add0f3a`
- `17828171549` — `dd9dd0a7cd7c0c192db57815952b9cce2be65425e614efb40ed57fa06d696d77`
- `17828118372` — `cf45077fc549481f47977832a17de34862ae3d7d3de6655e77569b045a15c2ee`
- `17828118311` — `c8748fbe7f21179a69d2ebd60fc3ce16050e92414d777f1c0343b218a6da057e`
- `17828013512` — `4838471018e65a191a040f43d1a8f3062687f14437936bfd52db8f57cd7b5031`
- `17827971942` — `cb189af3ed8412508c728f6cb7ef64f35e055fcb6d361d9abc9b4a01628146c7`
- `17827693768` — `a426481a08bc84770c33b7810f83b92bf90426d48f18a8c67f6ee7f91ebaedda`
- `17827559364` — `ef2ee9f9ad13b239313e6238841095faca70bb7a3d648872425b313ccada3c9c`
- `17827463450` — `f194ae10a3dd697601742fe72d8630f4af15f59febdcbdc8eede4725a00271eb`
- `17827433813` — `c56fea75cccd9bc28f3a11ad1b5a73c630ada0428adc0477f49c4598277ef725`
- `17827129500` — `7ffae7f9f148295aadf00afd5e827e7b84bd469fdc544bd4f072216212e2b264`
- `17827074964` — `2655275ce618ba93a0348bc28d123bd9f5da0e0b5d738f0d8edccc84a91243d8`

### 5. Safeguards and next point

- The Embodied Agent workflow completed Environment tests SUCCESS; all conditional PPO jobs, including the explicit PPO training job, were SKIPPED.
- Work remains on `feature/core-evolution`; Main, Production, browser simulation and original checkpoints remain untouched.
- No training, optimizer steps, environment steps, checkpoint loads/writes, promotions or acceptance-gate changes occurred.
- Next: use the captured AVX2 disassembly to trace the exact branch conditions and arithmetic sequence selected at thread counts 1 versus 2/4 for dimensions 10 and 12. Compare the selected path with the C++ FMA/no-FMA helpers. Keep the work diagnostic-only.
- Next operational journal section: **Section 310**, after the next verified result.

---

## Section 310 — 2026-12-25: восстановление основного workflow Runs #451–#501 и актуализация контрольной точки

### 1. Объём и метод сверки

- Повторно проверен GitHub Actions API репозитория zubod/neuroverse для основной workflow NEURO CORE Embodied Agent (workflow ID 464239744), диапазон #450–#501 включительно.
- Найдены все 52 runs диапазона; ни один номер внутри диапазона не отсутствует. Run #450 уже разобран в Sections 294–295. Новая сверка добавляет основной workflow Runs #451–#501 (51 запуск).
- Все 51 run #451–#501 имеют status completed и conclusion success. Это conclusion всего workflow; его нельзя трактовать как доказательство выполнения PPO или научного эксперимента.
- В jobs API дополнительно проверены Runs #451, #460, #470, #480, #490 и #501. В них Environment tests завершались SUCCESS; условные PPO/обучающие jobs были SKIPPED. Run #501 проверен отдельно полностью: 100 jobs в ответе API, Environment tests SUCCESS, четыре ATen CPU kernel/build fingerprint jobs SUCCESS, остальные 95 jobs SKIPPED. Failed jobs отсутствуют.
- Run #451 включал четыре успешных ATen CPU kernel/build fingerprint jobs. Для Runs #451 и #501 GitHub API показывает по четыре небольших audit artifacts. Их metadata зафиксированы ниже, но сами ZIP здесь не скачивались и локальный SHA-256/ZIP integrity не пересчитывались; не считать их независимо проверенными.
- Для Run #501: ID 51733680163, commit 3abb5e11aafbc87a31d2a8961189ff5b58d10462b2be93b7dc12a22a453d0b50. Четыре artifact IDs: 17827994263, 17827914065, 17827857505, 17827119417.
- Для Run #451: ID 51721394299, commit ab6eaacd596d07bb938d33cff799439ec6db9cd2631b6576d116dc2faa96a53a. Четыре artifact IDs: 17823920155, 17823895544, 17823293823, 17823162266.
- Не путать номера основного Embodied Agent workflow (#451–#501) с независимыми номерами специализированного ATen CPU Kernel Audit workflow (#48, #50, #55, #69, #71, #75, #79, #84, #93, #97, #102, #106, #109, #111, #113, #126 и др.). Научные выводы принадлежат конкретным ATen audit runs, а не автоматически одноимённым push-triggered Embodied Agent runs.

### 2. Основной workflow — полный ledger Runs #451–#501

Все строки ниже — GitHub Actions run ID, полный head commit SHA и commit subject. Все 51 workflow runs завершились SUCCESS; для научного статуса см. разделы 3–4.

| Run | GitHub Actions ID | Head commit SHA | Commit subject |
|---:|---:|---|---|
| 451 | 51721394299 | ab6eaacd596d07bb938d33cff799439ec6db9cd2631b6576d116dc2faa96a53a | Add read-only direct oneMKL VML Tanh audit |
| 452 | 51721414049 | d72b050eef0efc55046b6633c3e59f55394b58d6a0ca9e7742721d397efdd1fd | Normalize oneMKL header/runtime version check |
| 453 | 51721551550 | 2e407fe85392b9322e4692d788c81cc08ef6173574ef071c81219dd5130a2286 | Bound VML header discovery to known include roots |
| 454 | 51721598181 | 96b19980e256911db999437ec41a92b9c11fc5ffd1764f18bc3bcde1c5ad9a0b | Use package metadata for bounded VML header discovery |
| 455 | 51721712378 | 6ab2193b877b166e52e508a0f63430d52bd0f8c60651d7c155cf72c752354867 | Repair VML probe and compare matching package release |
| 456 | 51721926816 | fbcf3e497c88c0bd386e3d436d63955a9c348f5de112057d7920956845638dc4 | Use actual ATen Tanh backward kernel for local gradient audit |
| 457 | 51722465839 | 0e2f789bc387d73e206f7738079585e7f845cde6ad7ec4682d3a63fa4cfd7900 | Add read-only direct oneMKL VML log audit |
| 458 | 51722482099 | 8548a5dc94a7df9de04b8a2df9660969bd166c1f0cc490816a03236e751da253 | Keep direct VML manual log-softmax comparison on ATen tensor path |
| 459 | 51723167700 | a7d066aa3a243248dd66158767e53e719dabbbadc765d3a0e5487f01c6958a41 | Add read-only source-faithful vector softmax probe |
| 460 | 51723190059 | d8790a26122dfb7d9353e448984443182b71d90356e06e897066477db7eacca4 | Keep separate softmax and log-softmax reduction outputs |
| 461 | 51723216501 | de26adae67f993dedf045281a9e4515a926c683fa358a3dc273a70c5ab829318 | Separate log-softmax sum and log-sum buffers |
| 462 | 51723381131 | 7a90accc46f326fdca8035aa7884063d1cef3dd9658b9cc7e0818645f40803aa | Limit C++ vector probe to exact softmax and log-softmax kernels |
| 463 | 51723404407 | ca448db6b1d9f364804e0fea653a307177ca8c22a9148a873b20b1d1338e51cf | Clarify vector probe scope to softmax and log-softmax only |
| 464 | 51723587330 | 580775368a9f477722ee8f3bc2fc23c85a9e96ba34dca48381a0bc27a311d4ff | Add fixed-input ATen sum reduction isolation probe |
| 465 | 51723657546 | 11f1deb018b0b30b8cee29a4e5640321a139d5ee51bbc6afaf5b470500312e39 | Remove stale entropy symbol binding from vector softmax probe |
| 466 | 51723980113 | 21198e3704c75ba769102e24da71bd26ca0042693b3b22da16f69623de12eee6 | Add fixed NumPy entropy-product sum isolation probe |
| 467 | 51724404151 | bba9cd2f6024bc8a0991794e3fe8c56b9ff949bd8a2ff44180f7c091ca8e6b53 | Expand vector softmax audit across last-dimension sizes |
| 468 | 51725691499 | b1c14819a9b1665cc1852ee387104014798ee52f1853fe5784169cde82108b35 | Extend softmax audit to gap dimensions and strided inputs |
| 469 | 51725742901 | 920f8e612f698ac8eaed9c38064ae249e5c1964acd22f362c5d5b272cdbe0ed6 | Execute expanded softmax layout matrix |
| 470 | 51726122296 | ad294b5dc62f81ef98d8215d81e24b4b07e7d7780002a02e6d8aeb8c990f57b0 | Add action-vector batch and CPU thread sweeps |
| 471 | 51726141621 | 53ee226ab9e149e457c631ba0737266ca85a0f91e6bdcefb44600de3cd2c3b61 | Execute action-vector batch/thread audit |
| 472 | 51726560509 | 736da9fef921ed5dda4c0cc77efd3350b86ae3d9f82a7b2d5406b063eed32ac9 | Add source-faithful ATen softmax backward audit |
| 473 | 51726589775 | bf8e8da41585c5670806f32df642d794ff226207ef3a00db0b7b4d70fbfe1552 | Keep softmax backward input variants distinct |
| 474 | 51726609068 | d3468b0825e54f0b4609ea28b820ab746b3f45ce6850f7617a7db1ee55acb5df | Execute ATen softmax backward audit |
| 475 | 51726992326 | 3351fd91767fdae0a5c60badec087eb802b1b470bd7238647ca4fa3447ef855c | Isolate floating-point contraction in backward kernel audit |
| 476 | 51727005201 | 21a8170589d3e1b18ddb1fe1fefd44b1af9d5e1e5f73ef9ac292462d0d984d6c | Rerun backward audit with FP contraction ablation |
| 477 | 51727559779 | 138db4251a286dbfe03d33f8d7b5c9c8289d30bc4de52b0fa2dc79ed8f88efcd | Separate backward reduction and elementwise contraction stages |
| 478 | 51727583619 | 0966716b28902438d025c6a2eae72fbf26fd62194a5a82ada6148edb08bc2a00 | Run isolated backward reduction/elementwise audit |
| 479 | 51728257038 | c1eb8b6c55af631fa0c6a50eb8c86f1dce5c7aee82122cdd13f2a033bc8585b7 | Add strided grad/output layout audit for backward kernels |
| 480 | 51728301038 | 7abd21fb782cc36d60e9b3e51452ab94370b986714656400e742e3f709905416 | Run backward strided layouts at every tested batch size |
| 481 | 51728334172 | 82bf7084c41cc87efea7f661eedb466ad84c1418b2235377a4f55da4757658b5 | Run backward input stride normalization audit |
| 482 | 51728837472 | 08c8daa22911f72367b67cd6c8ff7823f3eb167bba2a0310e6d12c3ac4e594b7 | Add native backward thread-count invariance sweep |
| 483 | 51728853732 | d3c6ef2900d76b370087c3ae75369d60d4de7258e280afae5ada359ad593d0d2 | Run backward thread-count audit |
| 484 | 51729603490 | f7f58d112aa39d4dd5d6354d18e439c27c37645a1ec6080b1da47736b502192f | Add OpenMP-parallel C++ backward path probe |
| 485 | 51729648483 | 098f14f1fb54fdd3ae3cbc51681a55bd2283ee7808fffff5b53fdd0eb701c043 | Compare ATen backward OpenMP path with source-equivalent helper |
| 486 | 51729675585 | d0cf815a2ecc3176e80c18a34db56b55cb9b9946c6cf2d184c52345ed5a7393e | Run ATen OpenMP backward context comparison |
| 487 | 51730397859 | a34de65400928b3276a7e4032d87382d6cf40598b728979cb84a7e0b1b7d7581 | Add exact ATen parallel_for helper reproduction |
| 488 | 51730427346 | f6dd51cfeed9962c97b3f8ad834804ee2ac713af5afa4375e9eb55d1b066b163 | Run exact ATen parallel_for backward comparison |
| 489 | 51730938951 | 4df8251950d6ed33a3e45bef9f04e188c47bfb015e95d3af9ee4146a11d85443 | Mirror ATen backward template and irange exactly |
| 490 | 51730956757 | f12f2b535b48508a4170f941e1b97d7dc04c8f63d336bb70ea4a8588d5228d71 | Rerun exact ATen backward template clone |
| 491 | 51731873891 | 895cee46589c91982719850c49ef265c32dbbdf6318c027b807d3a556e7cb1fa | Inspect shipped ATen backward kernel binary symbols |
| 492 | 51731897130 | d23cd140f6e00db5b107d1cfda743b52bbc3f8243b9545b682cadddd892b8580 | Stream hash for large CPU runtime binary |
| 493 | 51731916746 | 6328f4d5b0b25fa071343852cff3573614514da379e874fde1b128732ae65898 | Run native ATen backward binary inspection |
| 494 | 51732311528 | 66b7484a56b42159f86d665b8983b728e71d8049db06865393743eca43cbee76 | Fix JSON newline in binary inspection artifact |
| 495 | 51732332434 | d79855bdb2df20611f30b30ebb6e5846e45cd08f21e8e23924655959b0fb6bc7 | Rerun binary inspection after JSON serialization fix |
| 496 | 51732426559 | c790fe239305789035573ffbc8beff50181541bd36e83efc32dfa6ccae9534f9 | Prioritize actual softmax backward kernel symbols in disassembly |
| 497 | 51732445122 | 31e3db147aa0aae8d2cd08b244d7547238233361a6c626d03091c9bc082da605 | Rerun targeted ATen backward symbol disassembly |
| 498 | 51733110974 | 29e1fb02214bc72c03b856713e5fe3815339d73be38984328608a06bc79d756b | Disassemble sized native kernel and float vector symbols |
| 499 | 51733129632 | b56c014f0427268e2266f3eba8a885e4d43ddba84d41e21742ecf9b71a2d1aff | Rerun size-bounded native kernel disassembly |
| 500 | 51733661647 | 8625eb56e07fd9fbf59939a215460d26fe7f3d6d4c872c133a76f7aba3a4b697 | Capture full AVX2 kernel branch context in disassembly |
| 501 | 51733680163 | 3abb5e11aafbc87a31d2a8961189ff5b58d10462b2be93b7dc12a22a453d0b50 | Rerun full native kernel branch disassembly |

### 3. Содержательная последовательность и подтверждённые результаты

- Runs #451–#456: direct oneMKL VML Tanh probe, исправление сверки версий PyTorch oneMKL runtime и mkl-include headers, ограничение поиска заголовков известными include roots, использование package metadata, исправление probe и отдельный вызов фактического ATen Tanh backward kernel.
- Runs #457–#458: direct oneMKL VML Ln probe и сохранение manual log-softmax сравнения на ATen tensor path.
- Runs #459–#466: source-faithful C++ vector softmax/log-softmax probe; отдельные buffers для softmax и log-softmax reductions; изоляция fixed-input sum и entropy-product reductions.
- Runs #467–#471: расширение размерностей, strided layouts, action-vector batch sizes и CPU thread-count matrix.
- Runs #472–#483: backward kernels, FP-contraction ablation, разделение reduction/elementwise stages, strided grad/output layouts и native thread-count sensitivity.
- Runs #484–#490: OpenMP, ATen parallel_for и source-shaped template-clone comparisons. Generic OpenMP и standalone parallel_for replicas не воспроизвели native thread-dependent output; source-shaped clone воспроизвёл native result при соответствующем FMA/no-FMA режиме.
- Runs #491–#501: inspection shipped libtorch_cpu.so symbols, исправление streaming/hash и JSON serialization, выбор фактических backward kernel symbols, size-bounded disassembly и расширение branch context.
- Подробные численные результаты, конфигурации, artifact manifests и ограничения уже записаны в Sections 296–309; этот раздел добавляет недостающую связку между push-triggered основными Runs #451–#501 и отдельной ATen audit series, не дублируя их научные таблицы.
- Ключевой подтверждённый итог Section 299: direct oneMKL VML HA reproduces torch.tanh bit-for-bit на всех 128 fixed inputs во всех 16 runner jobs; Intel sample имеет 1-ULP difference от libc/NumPy на index 125, AMD sample совпадает с reference.
- Ключевой подтверждённый итог Section 300: direct oneMKL vmsLn HA reproduces torch.log(exp_sum) bit-for-bit; manual log-softmax vendor split объясняется logarithm path, а native softmax/log-softmax/entropy отдельно зависят от DEFAULT vs AVX2.
- Ключевой итог Sections 301–308: source-faithful C++ helpers reproduce DEFAULT/AVX2 softmax paths; backward FP contraction effects локализованы по стадиям; strided inputs нормализуются без изменения результатов; AVX2 native softmax backward меняется между 1 и 2/4 threads только для ограниченных shapes, тогда как generic parallel replicas этого не воспроизводят.
- Ключевой итог Section 309: один и тот же libtorch_cpu.so SHA-256 на 16 runners; AVX2 backward symbol содержит FMA и non-FMA vector sequences, а также parallel-state calls. Точная branch-to-thread mapping ещё не доказана.

### 4. Последние workflow runs и artifacts

- Последний основной Embodied Agent run на момент этой сверки — #501, ID 51733680163, conclusion SUCCESS, commit 3abb5e11aafbc87a31d2a8961189ff5b58d10462b2be93b7dc12a22a453d0b50. Run #501 выполнил Environment tests и четыре ATen CPU kernel/build fingerprint jobs; 95 остальных jobs были SKIPPED. Artifact IDs и GitHub digests присутствуют в API; ZIP integrity и локальные SHA-256 для этих четырёх небольших artifacts в этой сверке не проверялись.
- Последний специализированный ATen CPU Kernel Audit run с реальной матрицей — #126, ID 51733680082, commit тот же 3abb5e11aafbc87a31d2a8961189ff5b58d10462b2be93b7dc12a22a453d0b50, 16/16 jobs SUCCESS. Все 16 крупных artifacts скачаны, ZIP integrity прошла, локальные SHA-256 совпали с GitHub digest; манифест уже приведён в Section 309.
- ATen audit Runs #127–#132: все шесть завершились conclusion SKIPPED, artifacts отсутствуют. #127 (ID 51734327403, commit 78558b22ff5a210ab876e72195bc01d2daf4d58cb2e334fddd421037fd9121f9) и #128 (ID 51734356476, commit efc3c2b1b5e6d34c95f70187fd69fe55da1824223250e07075edec5e15b3d875) были документационными/recording pushes. #129 (ID 51738330852, commit 7ecae844c15402bf804cfd6dcaac0777c5dba8007f704f5176a2c57f61d46646), #130 (ID 51738339557, commit 9f02a483caa0c248a78dd630afed20493dc0435659d8bb2a1d233387d3c0bed6), #131 (ID 51738374918, commit cf9e3911f09b6648a53c338eda217c0164620626a6db027abd568ecd1817b8c0) и #132 (ID 51738382216, commit 6a6f8f34f1333c3e4b5f0eab39f4cca1705073ab2d496a6f5f68488ec4ca2ccf) были вызваны непосредственно обновлением этих двух журналов и исправлением SHA Run #466. Все шесть — documentation-only workflow outcomes, не scientific failures и не новые эксперименты. Поскольку последующие journal-sync commits сами запускают такой же skipped workflow, такие чисто рекурсивные sync runs не следует бесконечно добавлять в историю экспериментов.

### 5. Точка продолжения и safeguards

- Следующий технический шаг остаётся тем же, что в Section 309: по сохранённому disassembly установить точные условия ветвления AVX2 softmax-backward kernel и доказать, какая арифметическая последовательность выбирается при native thread counts 1 против 2/4 для affected dimensions 10 и 12.
- Сопоставить найденные ветви с FMA-enabled и -ffp-contract=off helpers; не объявлять OpenMP причиной без прямого доказательства.
- Не менять kernel, training recipe, global thread settings, acceptance gates или checkpoints на основании одной только disassembly. Сначала получить точный branch-to-thread mapping и повторяемую проверку.
- Рабочая ветка остаётся feature/core-evolution. Main, Production, browser simulation и original checkpoints не изменялись; promotion не выполнялся. PPO/optimizer/environment training steps не подтверждены Runs #451–#501; conditional training jobs были skipped в проверенных representative runs, а Run #501 полностью проверен.
- Следующий operational journal section: **Section 311** после следующего проверенного результата. Сначала обновлять Part 2, затем синхронизировать полный recovery archive.


## Section 311 — 2026-12-25: точная привязка AVX2 softmax-backward FMA/no-FMA к serial и OpenMP worker paths

### 1. Run #140 и проверка artifacts

- Специализированный workflow NEURO CORE ATen CPU Kernel Audit Run #140: GitHub Actions ID 51741187926, conclusion SUCCESS, 16/16 ATen CPU kernel/build fingerprint jobs SUCCESS. Commit: 669574fc01fb4feaeb68830eaecba2d92c923f423a69d7031a2d507ebca05d3d.
- Основной Embodied Agent Run #507 на том же commit: ID 51741187975, conclusion SUCCESS, 30 jobs завершены: Environment tests SUCCESS, 29 условных PPO/прочих jobs SKIPPED, failures отсутствуют. Это не training run и не научный результат.
- Run #140 создал 16 artifacts. Для двух AVX2 runner artifacts выполнены независимое скачивание, ZIP integrity и сравнение локального SHA-256 с GitHub digest:
  - artifact 17831775536, runner a / AVX2, 4,738,477 bytes, SHA-256 66731dd13e5f79b9b5a158614193715d7e5b979c85ca2d2628c3e9a6485d2418;
  - artifact 17831660332, runner g / AVX2, 4,738,477 bytes, SHA-256 720d220b21d5a25ef453a775eaf9d393436f3c61f83d281cd53ab3a14de61cf0.
- В обоих артефактах JSON parsing успешен. Binary-inspection JSON побайтно одинаков: SHA-256 002058309a20640537fd3967b861eb4b985ed6ddb3691d8adc8a177636c3a5b0. В обоих одинаковый libtorch_cpu.so SHA-256 a5c589a3f16b1784c8b340f1a94b1568da1342c88cf0badf94a07356c1f016e0. Содержимое ключевых матриц aten_parallel_helper_thread_sweep, openmp_helper_thread_sweep, shapes и списков tested dimensions/batches/thread counts также совпало полностью. Это подтверждает повторяемость на двух runner instances одного CPU/build; остальные 14 ZIP не скачивались и не объявляются независимо проверенными.
- Аппаратная/программная конфигурация выбранных артефактов: Intel Xeon 6975P-C, PyTorch 2.16.0+cpu, ATen AVX2 capability, GCC 15.2.0. Training, optimizer steps, environment steps не выполнялись; checkpoint_loaded=false и checkpoint_modified=false.

### 2. Воспроизведение переключения арифметики

- Для last dimensions 10 и 12, batch sizes 4, 16 и 128, thread counts 1, 2 и 4 проверена матрица source-shaped ATen parallel helper и OpenMP helper.
- Во всех шести сочетаниях dimension × batch при 1 thread AVX2/FMA helper совпадает с native bit-for-bit (0 differing values). При 2 и 4 threads с native bit-for-bit совпадает AVX2_NO_FMA helper (0 differing values); AVX2/FMA helper отличается. Это 18 проверенных dimension/batch/thread cases.
- Размер максимального расхождения у неверного для данного режима helper остаётся малым, но ненулевым: dimension 10 — 9.313225746154785e-10 (batch 4), 3.725290298461914e-09 (batch 16), 7.450580596923828e-09 (batch 128); dimension 12 — 2.3283064365386963e-10, 7.450580596923828e-09 и 7.450580596923828e-09 соответственно.
- Для каждой пары dimension/batch helper result при 2 и 4 threads совпал; переключение режима возникает между serial thread-count=1 и parallel thread-count=2/4, а не между 2 и 4.
- Тот же полный matrix result и binary-inspection JSON воспроизведены в обоих независимо скачанных AVX2 artifacts (runner a и g).

### 3. Branch-to-thread mapping в native AVX2 kernel

- Проверен AVX2 symbol softmax_backward_lastdim_kernel_impl по адресу 0x736cde0 и соответствующий float32 worker symbol invoke_parallel...vec_host_softmax_backward_lastdim<float, false>...omp_fn.0 по адресу 0x7363440.
- В float32 ветви kernel call at::in_parallel_region() расположен на 0x736d3b0. Если выполнение уже находится внутри parallel region, native kernel идёт в inline body. Если нет, управление переходит к проверке at::get_num_threads() около 0x736f428: при количестве потоков <=1 выполняется возврат в inline body; при количестве потоков >1 вызывается GOMP_parallel с worker function pointer 0x7363440.
- Outlined worker на 0x7363440 устанавливает ParallelGuard около 0x7363513. Для dimension 10/12 после начального 8-lane AVX2 vector chunk остаётся masked tail из 2/4 элементов. В worker этот tail проходит через отдельные vmulps (0x736382b) и vaddps (0x736382f). FMA instruction worker function на 0x736371e находится в ветви для дополнительного полного vector block; при tail из 2/4 элементов эта ветвь не выбирается.
- В inline serial path та же source-level map2_reduce_all операция с размером 10/12 идёт через masked-tail sequence: ветвь от 0x736d5a8 приходит к 0x736ed08; остаток 2/4 обрабатывается masked loads около 0x736ed2c–0x736ed31, затем управление переходит к vfmadd132ps на 0x736d614. Следовательно, для этих размеров inline path контрактирует tail multiply-add в FMA, а outlined worker path выполняет умножение и сложение раздельно.
- Сверка с PyTorch v2.16.0 source подтверждает общий source-level маршрут: _vec_host_softmax_backward_lastdim вызывает parallel_for(0, outer_size, 0, ...), внутри которого вызывается vec::map2_reduce_all; functional_base.h инициализирует acc_vec через map_fun, затем обрабатывает vector tail через Vec::set(acc_vec, red_fun(acc_vec, data_vec), size-d). Различие обнаружено в сгенерированном native code для inline и outlined copies, а не в различной математической формуле исходника.
- Вывод: причина thread-dependent numerical output для исследованных AVX2 float32 shapes установлена на уровне branch/codegen mapping. Параллельная dispatch path выбирает отдельно скомпилированный OpenMP worker, в котором masked tail не использует FMA; serial inline path использует FMA. OpenMP dispatch является механизмом выбора копии кода, но это не свидетельство общего недетерминированного OpenMP reduction order. FMA/no-FMA helper matches подтверждают именно соответствующие арифметические пути.
- Уточнение к Section 309: прежняя формулировка о неустановленном branch-to-thread mapping теперь закрыта результатами Run #140. При этом доказательство относится к указанным PyTorch build, AVX2 float32 kernel и dimensions 10/12; его нельзя автоматически переносить на другие dtypes, dimensions, ISA builds или PyTorch versions.

### 4. Следующий шаг и safeguards

- Следующий технический шаг: провести targeted verification для соседних размеров, которые меняют размер masked tail и число полных vector blocks (например 8, 9, 15, 16, 17), с batch sizes, достаточными для фактического parallel dispatch. Проверить, где именно FMA/no-FMA path начинает/перестаёт различаться, и сопоставить результаты с теми же assembly branches.
- Затем проверить этот механизм на других AVX2 runner artifacts и DEFAULT/AVX512 variants, не смешивая разные ISA builds. Если ветвление и numerical mapping подтверждаются, оформить компактный reusable audit assertion, а не менять PyTorch kernel.
- Не менять kernel, training recipe, global thread settings, acceptance gates, checkpoints, main или Production. Никаких PPO/optimizer/environment training steps не выполнялось; promotion не выполнялся.
- Текущая рабочая ветка остаётся feature/core-evolution. Следующий operational journal section — Section 312 после нового проверенного результата. Сначала обновлять Part 2, затем синхронизировать полный recovery archive.

## Section 312 — 2026-12-25: граничная проверка AVX2 softmax-backward для размеров 8, 9, 15, 16 и 17

### 1. Workflow и воспроизводимость artifacts

- Специализированный NEURO CORE ATen CPU Kernel Audit Run #143: GitHub Actions ID 51743458240, conclusion SUCCESS, все 16/16 jobs SUCCESS. Commit: bd17a4a83154d4d019c9db133dc04e607528a1caeb1f6526d721f4f9fe485ab0.
- Основной Embodied Agent Run #508: ID 51743458260, conclusion SUCCESS. Environment tests SUCCESS; 29 PPO/training/прочих conditional jobs SKIPPED. Это не training run.
- В Run #143 опубликовано 16 artifacts. Для независимой сверки скачаны и проверены ZIP artifacts двух AVX2 runners:
  - runner a, artifact ID 17832292162, CPU INTEL(R) XEON(R) PLATINUM 8573C; ZIP 5,327,866 bytes, SHA256 759b47bec621eb673e2d2ca9c8686aff531acde625adaab1a2cd3f3fb88bec8e;
  - runner b, artifact ID 17831723093, CPU AMD EPYC 7763 64-Core Processor; ZIP 5,307,809 bytes, SHA256 4e8c705e6664d1f413ebcd76148438b4d288185ff2956b6a14023d6d75c1926d.
- Оба ZIP прошли zipfile.testzip() без ошибок. JSON audit files распарсены. Файл aten_softmax_backward_binary_inspection.json идентичен между двумя runners: SHA256 002058309a20640537fd3967b861eb4b985ed6ddb3691d8adc8a177636c3a5b0. Основные поля aten_parallel_helper_thread_sweep, openmp_helper_thread_sweep, shapes и backward_thread_count_sweep побитово/структурно идентичны; различаются только runner-specific сведения окружения и CPU.
- В обоих artifacts: PyTorch 2.16.0+cpu, AVX2 capability, thread counts [1, 2, 4]. В проверенных диагностических JSON: training_performed=false, optimizer_steps_performed=0, environment_steps_performed=0, checkpoint_modified=false. Остальные 14 ZIP не скачивались и отдельно не проверялись.

### 2. Граничная матрица FMA/no-FMA

Проверка AVX2 source-faithful helper против native ATen повторена на обоих runners; результаты матрицы совпали полностью.

- Размеры 8 и 16: для batch 4, 16 и 128, при 1/2/4 потоках AVX2 FMA и AVX2_NO_FMA варианты совпали с native побитово (0 differing values). Эти размеры заполняют вектор ширины 8 без masked tail: один полный AVX2 vector для 8 и два для 16.
- Размер 9: batch 4 и 16 — оба варианта совпадают; batch 128 — при 1 потоке native совпадает с FMA, а при 2/4 потоках native совпадает с no-FMA. Переключение подтверждено 36 различающимися значениями, max abs difference 3.725290298461914e-09 для альтернативного арифметического пути.
- Размер 15: batch 4 — оба варианта совпадают; batch 16 — переключение FMA → no-FMA при переходе от 1 к 2/4 потокам, 10 различающихся значений, max abs difference 9.313225746154785e-10; batch 128 — 202 различающихся значения, max abs difference 3.725290298461914e-09.
- Размер 17: переключение FMA → no-FMA наблюдается уже на batch 4: 14 различающихся значений, max abs difference 1.862645149230957e-09; batch 16 — 26 значений, max 3.725290298461914e-09; batch 128 — 126 значений, max 7.450580596923828e-09.
- В каждом переключившемся случае 2- и 4-поточные результаты совпадают с native через AVX2_NO_FMA, тогда как FMA helper даёт приведённое выше малое численное отличие. При одном потоке native совпадает с FMA helper. Это воспроизводит тот же branch-dependent arithmetic mapping, что установлен в Run #140 для размеров 10 и 12.
- Порог фактического переключения зависит от размера работы: среди проверенных batch sizes для dim17 оно уже видно на 4, для dim15 — на 16, для dim9 — на 128. Это наблюдение ограничено данным build/runner/matrix и не является универсальной формулой dispatch threshold.

### 3. Область вывода и следующий шаг

- Run #143 усиливает гипотезу, что различие связано с masked-tail арифметикой в отдельно скомпилированных inline и OpenMP worker paths, а не с общим nondeterministic reduction order. Для размеров 8 и 16 без хвоста переключения нет; для размеров 9, 15, 17 с хвостом оно воспроизводится на двух разных CPU runners.
- Вывод пока относится к float32 AVX2 helper/native path в PyTorch 2.16.0+cpu и к указанной матрице. Не переносить автоматически на другие dtype, ISA, PyTorch builds или размеры.
- Следующий технический этап: проверить DEFAULT и доступные AVX-512 builds раздельно, затем добавить небольшой read-only regression assertion, который явно проверяет mapping serial FMA ↔ parallel no-FMA для tail dimensions и отсутствие такого расхождения для полных векторных размеров. Не менять PyTorch kernel.
- Не менять kernel, training recipe, global thread settings, acceptance gates, checkpoints, main или Production. PPO/optimizer/environment training steps не выполнялись; promotion не выполнялся. Рабочая ветка — feature/core-evolution.

## Section 313 — 2026-12-25: подтверждение DEFAULT и AVX-512 dispatch; смешанный FMA только на masked tail

### 1. Два завершённых специализированных workflow

- ATen CPU Kernel Audit Run #148: GitHub Actions ID 51745722479, SUCCESS, 24/24 jobs; head commit 49f5ff684a4e6dceff7ceb56d7af38996ce2428a75d52ffafb65d2bc1bc3642b.
- ATen CPU Kernel Audit Run #149: ID 51745771756, SUCCESS, 24/24 jobs; head commit 36334b021c503e674c5161be68a59c7422e6771008f8a7dae3fa0f05d5ec4b02.
- Основные Embodied Agent Run #509 (ID 51745722608) и #510 (ID 51745772014): Environment tests SUCCESS; все 29 conditional PPO/training/прочих jobs SKIPPED. Ни один из этих запусков не был training run.
- Run #148: 6 из 8 AVX-512 jobs выполнили тесты; 2 корректно пропущены CPU feature gate. Run #149: 5 из 8 выполнили тесты; 3 корректно пропущены. Все jobs в обоих workflows завершились SUCCESS.
- AVX-512 gate проверяет avx512f/cd/dq/bw/vl до импорта PyTorch. Все пропуски имеют артефакт с причиной CPU lacks avx512f; это штатный SKIPPED probe, не ошибка.

### 2. Коррекция вывода Section 312 и AVX-512 воспроизводимость

- Примечание Section 312 о невозможности проверить AVX-512 из-за строки CPU capability usage: AVX2 в build config было преждевременным выводом. Эта строка не доказывает отсутствие AVX-512 dispatch code.
- В libtorch_cpu.so присутствуют нативные AVX-512 варианты softmax-backward. На CPU с нужными флагами ATEN_CPU_CAPABILITY=avx512 успешно выбирает current_cpu_capability=AVX512, а диагностический код компилирует AVX512 и AVX512_NO_FMA helpers.
- Run #148: 6 поддерживаемых AVX-512 artifacts, включая artifact 17832063672 (AMD EPYC 9V45, 20,046,498 bytes, ZIP SHA256 3b135a005d54664b8311170eb67e09e7556027522b806fc9058e3e8be526e255) и 17832991134 (Intel Xeon 6975P-C, 20,066,512 bytes, SHA256 c2a50dbc30d09d6c3d1ba563ec63e9b7bc3d461cc62459bc78985d7e1a526bef).
- Run #149: 5 поддерживаемых AVX-512 artifacts, включая 17832274117 (AMD EPYC 9V45, 21,949,521 bytes, SHA256 2de4184ff3e8d52fb136ebc180a744ccd9f3e924b4262e2d7c7abf16f113cbee) и 17831964044 (Intel Xeon 6975P-C, 21,969,532 bytes, SHA256 5260563e1b0ea58f7ac296e2c64066d6c0056a997c7373eb4b1cf2824abab329).
- Все 11 скачанных AVX-512 artifacts из Runs #148/#149 имеют одинаковые backward helper/OpenMP matrices и одинаковый binary inspection. SHA256 libtorch_cpu.so во всех: a5c589a3f16b1784c8b340f1a94b1568da1342c88cf0badf94a07356c1f016e0. Различия ZIP обусловлены runner/артефактным содержимым, не численной матрицей.
- Следовательно, AVX-512 path реально протестирован на AMD EPYC 9V45, AMD EPYC 9V74 и Intel Xeon 6975P-C. Нельзя обобщать результат на CPU без этих ISA-флагов.

### 3. DEFAULT path: отдельный стабильный результат

- В Run #143 проверены 8 DEFAULT runner artifacts. Их backward helper matrix, OpenMP matrix и binary inspection идентичны.
- Для каждой из 180 комбинаций dimension × batch × thread (1/2/4) DEFAULT_NO_FMA helper совпал с native побитово: 180/180.
- DEFAULT helper с разрешённым compiler contraction отличался от native в 87 cells, то есть в 29 dimension×batch комбинациях, причём одни и те же отличия наблюдались при всех трёх thread counts. Это не thread-dispatch эффект.
- В native DEFAULT float32 kernel symbol 0x40d03a0 захваченный disassembly содержит 0 FMA instructions. Это согласуется с точным совпадением DEFAULT_NO_FMA helper.
- Для DEFAULT в этой сборке подтверждён единый no-FMA arithmetic path для проверенной матрицы; не смешивать его с AVX2/AVX512 поведением.

### 4. AVX-512: branch-dependent arithmetic и смешанный serial path

- В AVX-512 binary inspection нативный kernel softmax_backward_lastdim_kernel_impl находится по адресу 0x7fbb6e0; float32 OpenMP worker lambda — 0x7faed50.
- Inline serial masked-tail участок содержит vfmadd132ps по адресу 0x7fbd5ea. В OpenMP worker для tail size меньше 16 видны раздельные vmulps по адресу 0x7faf2b0 и vaddps по адресу 0x7faf2b6. Отдельная FMA-ветвь worker по 0x7faf2d6 относится к special-case размера ровно 16, а не к masked tails меньше 16.
- Source v2.16.0 functional_base.h подтверждает структуру map2_reduce_all: первый полный vector задаёт accumulator; следующие полные vectors идут через red_fun(acc, map_fun(data)); неполный хвост обрабатывается отдельно через Vec::set(acc, red_fun(acc, data), tail_size). В inline serial AVX-512 code contraction происходит на masked tail, тогда как full-vector loop в этой сборке остаётся раздельным multiply/add.
- Численная матрица совпала на всех 11 AVX-512 artifacts:
  - Размеры 8, 9, 10, 12, 15 и 16: AVX512 и AVX512_NO_FMA оба совпадают с native при batch 4/16/128 и 1/2/4 threads.
  - Размеры 17, 23, 24, 25 и 31: при 1 thread AVX512 helper совпадает с native; при 2/4 threads совпадает AVX512_NO_FMA. Для dim24/batch4 оба helper варианта совпадают.
  - Размеры 32, 48 и 64 без masked tail: AVX512_NO_FMA совпадает с native при всех thread counts; глобальный FMA helper отличается.
  - Размеры 33, 47, 49, 63 и 65, где есть несколько полных vectors и masked tail: serial path смешанный. Ни глобальный FMA, ни глобальный no-FMA helper не всегда воспроизводит его целиком; многопоточный native path воспроизводится AVX512_NO_FMA.
  - Примеры batch 128: dim33 serial FMA/no-FMA helpers отличаются на 641/57 values, а при 2/4 threads no-FMA совпадает; dim47 — 700/640 serial и 892/0 threaded; dim49 — 921/127 serial и 935/0 threaded; dim63 — 1099/798 serial и 1291/0 threaded; dim65 — 1183/50 serial и 1182/0 threaded.
- Это объясняет, почему глобальные флаги -ffp-contract=fast и -ffp-contract=off недостаточны для точной модели serial AVX-512 path при двух и более полных vectors плюс tail. Нужен helper с раздельным multiply/add в полном-vector loop и явным FMA только в masked-tail ветке.
- В Run #149 dispatch audit также успешно скомпилировал варианты DEFAULT, AVX2 и AVX512. Проверены 26 last-dimension values и 18 thread-sweep dimensions; результаты dispatch/thread sweep совпали на всех пяти поддерживаемых AVX-512 artifacts.

### 5. Следующий технический шаг и safeguards

- Добавить отдельный диагностический mixed-tail helper: full-vector accumulation без contraction, masked tail через явный AVX2/AVX-512 FMA intrinsic. Проверить его побитовую эквивалентность с native serial path, а no-FMA helper — с native OpenMP worker path. После этого добавить regression assertions для обеих ISA.
- Не менять ATen/PyTorch kernel, training recipe, optimizer, environment, global thread defaults, acceptance gates, checkpoints, main или Production. Все изменения — только read-only audit workflow/scripts в feature/core-evolution.
- Во всех новых AVX-512 artifacts: training_performed=false, optimizer_steps_performed=0, environment_steps_performed=0, checkpoint_modified=false. Promotion не выполнялся.

## Section 314 — 2026-12-25: mixed-tail FMA helper, exact path reproduction и regression assertion

### 1. Исправление диагностического harness после Run #152

- ATen CPU Kernel Audit Run #152: GitHub Actions ID 51747189961, итог FAILURE в 15/24 jobs. Ошибка была в Python-обвязке нового helper, не в PyTorch kernel и не в C++ компиляции: tail-FMA arrays были вычислены в предыдущем OpenMP sweep для последней формы (128,65), а затем повторно использованы в следующем цикле для других форм. Первый stats() вызов обнаружил shape mismatch (1,2) против (128,65).
- Логи подтверждают, что C++ tail-FMA function скомпилировалась и исполнилась; падение произошло при сравнении массивов неверных размеров. DEFAULT jobs и AVX-512 CPU-gate jobs завершились штатно.
- Исправление: вычислять tail-FMA helper внутри того же dim×batch цикла, в котором сравнивается native output. Commit с исправлением: 2a0ca72274a801d20fb9159bf10a624d58a1873aed8d26c02a186d9a4bf9777e. Run #152 не является численным опровержением; это harness scoping bug, исправленный до следующей успешной проверки.
- Основной Embodied Agent Run #511 (ID 51747190022): Environment tests SUCCESS; 29 conditional PPO/training jobs SKIPPED.

### 2. Run #153: подтверждение смешанного helper

- ATen CPU Kernel Audit Run #153: ID 51747412996, SUCCESS, 24/24 jobs; все 24 artifacts опубликованы.
- В 7 поддерживаемых AVX-512 artifacts и 3 выбранных AVX2 artifacts результаты tail-FMA helper воспроизвелись одинаково. AVX-512 artifacts также совпали по binary inspection и backward/OpenMP matrices.
- Проверены 26 last dimensions: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16, 17, 23, 24, 25, 31, 32, 33, 47, 48, 49, 63, 64, 65; batch sizes 1, 4, 16, 128; threads 1, 2, 4.

### 3. Run #154: автоматическая регрессионная проверка

- ATen CPU Kernel Audit Run #154: ID 51748001532, SUCCESS, 24/24 jobs, 24 artifacts. Основной Embodied Agent Run #513 (ID 51748001561): Environment tests SUCCESS; все 29 conditional PPO/training/прочих jobs SKIPPED.
- В Run #154 скачаны и проверены 8 AVX2 artifacts и 4 AVX-512 artifacts. Все 12 ZIP прошли zipfile.testzip() без CRC errors. Матрицы backward/OpenMP совпали внутри каждой capability-группы.
- Representative AVX2 artifact 17832639170 (Intel Xeon 6973P-C): 16,508,819 bytes, SHA256 253b78b10dfe0accc38bdafc0cfbd00e62b8505ae2cc6b9fc098d8e35b624e9b. Второй AVX2 artifact 17834011164 (Intel Xeon Platinum 8573C): SHA256 75d586f9926fd3f19273199e5477149eb155be18b8d8ef7d216f084c9c4840b6.
- Representative AVX-512 artifact 17833940856 (AMD EPYC 9V74): 22,261,448 bytes, SHA256 7b521d67ffedc4edecbfc6a618df437c33ebf23b90be9f54c4da41223af21433. Второй AVX-512 artifact 17833397372 (Intel Xeon Platinum 8370C): SHA256 8e3915fd064619012aa7490bd9296662b44ee538de1ec7655a8f4bb7dec65946.
- AVX2: serial_tail_fma_cases=104, serial_tail_fma_mismatches=0; native_either_path_cases=312, native_either_path_mismatches=0. tail-FMA matches native по thread counts {1:104, 2:71, 4:71}; no-FMA matches {1:67, 2:100, 4:100}.
- AVX-512: serial_tail_fma_cases=104, serial_tail_fma_mismatches=0; native_either_path_cases=312, native_either_path_mismatches=0. tail-FMA matches native {1:104, 2:79, 4:79}; no-FMA matches {1:76, 2:101, 4:101}.
- Следовательно, во всех 8 AVX2 и 4 AVX-512 artifacts однопоточный native result точно воспроизводится mixed-tail helper; каждый native result при 1/2/4 threads точно воспроизводится либо tail-FMA, либо no-FMA helper. В проверенной матрице нет ни одного случая, где оба helper варианта не совпали бы с native.
- Четыре из восьми AVX-512 slots Run #154 корректно пропущены CPU gate. Проверенный skip artifact 17834350555 содержит status=skipped, reason="CPU lacks avx512f". Остальные четыре AVX-512 jobs выполнили тесты.
- В audit script добавлены явные assertions: при 1 thread tail-FMA helper обязан совпасть с native; для каждого dim×batch×thread native обязан совпасть хотя бы с одним из tail-FMA/no-FMA helpers. В JSON записывается path_reproduction_summary с числами cases/mismatches и числом совпадений по каждому thread count. Assertions прошли на всех 8 AVX2 и 4 AVX-512 artifacts.
- Основной результат: source-faithful serial model — no-FMA в полных vector loop + explicit AVX2/AVX-512 FMA только на masked tail; worker/parallel path воспроизводится no-FMA helper. Это теперь проверяется автоматически, а не только анализируется вручную.

### 4. Safeguards и следующий шаг

- Изменения находятся только в feature/core-evolution: audit workflow и read-only диагностические scripts. ATen/PyTorch kernel, PPO, optimizer, environment, training recipe, global thread settings, checkpoints, main и Production не изменялись.
- В artifacts: training_performed=false, optimizer_steps_performed=0, environment_steps_performed=0, checkpoint_modified=false. Promotion не выполнялся.
- Следующий этап: расширить batch-size sweep вокруг наблюдаемого переключения serial/OpenMP path (добавить промежуточные размеры batch) и сохранить path classification по dim×batch×thread. После этого рассмотреть отдельную dtype-матрицу float64/float16/bfloat16, не переносить float32 выводы на другие dtype без проверки.

## Section 315 — 2026-12-25: batch-size path classification и наблюдаемые serial/OpenMP transitions

### 1. Run #158

- ATen CPU Kernel Audit Run #158: GitHub Actions ID 51748740845, SUCCESS, 24/24 jobs, 24 artifacts; commit 3aea355873cbed4082ad211f8e7957cde19824d499ff644c8dc1ddefda51e943.
- Main Embodied Agent Run #514: ID 51748741054, Environment tests SUCCESS; все 29 conditional PPO/training/прочих jobs SKIPPED.
- Sweep расширен до 10 batch sizes: 1, 2, 3, 4, 5, 8, 16, 32, 64, 128; 26 last dimensions; thread counts 1/2/4. В report добавлен path_classification_by_shape с метками both_exact, tail_fma_only, no_fma_only, unmatched.
- Все 24 jobs и artifacts завершились штатно. AVX-512 gate: 6 из 8 jobs выполнили тесты, 2 пропущены из-за отсутствия avx512f.

### 2. Независимая воспроизводимость

- Скачаны и проверены 4 AVX2 artifacts с четырёх runner CPU: Intel Xeon 6973P-C (17833916587, 25,836,270 bytes, SHA256 7496b20ab4d080e58771d512807d32426b819852b35907c01d99710265e55028), AMD EPYC 9V45 (17834011965, SHA256 731782ee645026b2bd66517558c24cbcffb62df056a7215c0d780b11a3bf1778), AMD EPYC 9V74 (17834167970, SHA256 c56063117136162a7c444d25d0b2961c2472edd3f5f52e201e506b704c6ba16a), AMD EPYC 9V45 (17834650023, SHA256 eb186147abdbb609d15a62dc768c05cfe921c0e67e577f0629e25cadd611e139).
- Скачаны и проверены 3 AVX-512 artifacts: AMD EPYC 9V74 (17834710233, 35,959,775 bytes, SHA256 7577919bd310083b7ea174f4830b00720858c51c20c80dd4d69201c4a1afd63c), AMD EPYC 9V74 (17834371968, SHA256 5a898577c26ed9e431e109f784a550760423332e068004341eb62b75b39b8425), Intel Xeon 6975P-C (17834002049, SHA256 a4c00e66c7adce23ff5c42b6674c6181ff7be709c6f0e15372646e3919a67ab3).
- Все 7 ZIP прошли CRC/integrity check. Внутри каждой capability-группы backward/OpenMP matrices и path_classification_by_shape идентичны между sampled runners.

### 3. Регрессионная модель подтверждена на расширенной матрице

- AVX2: serial_tail_fma_cases=260, mismatches=0; native_either_path_cases=780, mismatches=0. tail-FMA совпадения по thread counts: 1/2/4 = 260/177/177; no-FMA: 173/256/256.
- AVX-512: serial_tail_fma_cases=260, mismatches=0; native_either_path_cases=780, mismatches=0. tail-FMA: 260/190/190; no-FMA: 187/257/257.
- На всех sampled AVX2 и AVX-512 artifacts каждый однопоточный native result совпал с tail-FMA helper. Для каждого native result при 1/2/4 threads совпал хотя бы один helper — tail-FMA или no-FMA. Ни одного unmatched случая.
- Для thread counts 2 и 4 первый batch с классификацией no_fma_only точно совпал с первым batch, где native backward result перестал совпадать с однопоточным. Это наблюдение одинаково для thread2/thread4 и всех sampled runners внутри каждой ISA-группы.
- Важно: это первый *численно наблюдаемый* batch, где worker/no-FMA signature становится уникальной. Для размеров, где оба helper варианта дают одинаковый результат, нельзя по одним числам утверждать, что внутренний dispatch ещё не переключился.

### 4. Первый наблюдаемый worker/no-FMA batch

- AVX2: dim9 → 64; dim10 → 4; dim11 → 16; dim12 → 3; dim15 → 16; dim17 → 2; dim23 → 2; dim25 → 16; dim31 → 2; dim33 → 32; dim47 → 4; dim49 → 16; dim63 → 2; dim65 → 16.
- AVX-512: dim17 → 2; dim23 → 2; dim24 → 8; dim25 → 4; dim31 → 2; dim33 → 32; dim47 → 3; dim49 → 2; dim63 → 3; dim65 → 32.
- Для остальных проверенных dimensions в диапазоне batch 1–128 уникальный no-FMA signature не наблюдался. Это не доказывает отсутствия parallel dispatch: для этих конкретных входов обе арифметические модели могут совпадать.

### 5. Forward/backward distinction и safeguards

- Forward softmax/log-softmax thread sweep: 540 сравнений на AVX2 и 540 на AVX-512, zero differing values в обеих группах. Наблюдаемая thread-dependent numerical divergence относится к backward path, не к forward sweep.
- Все результаты относятся к PyTorch 2.16.0+cpu, float32, проверенным dimensions/batches/threads и runner CPU. Не переносить выводы на float64/float16/bfloat16 или другие сборки без отдельной проверки.
- Изменялись только read-only audit scripts/workflow в feature/core-evolution. Kernel, PPO, optimizer, environment, training recipe, global thread settings, checkpoints, main и Production не изменялись. training_performed=false, optimizer_steps_performed=0, environment_steps_performed=0, checkpoint_modified=false.
- Следующий этап: отдельная dtype-матрица, начиная с float64, затем float16/bfloat16; сохранить отдельные vector-width и contraction модели, не смешивать их с доказанным float32 результатом.

## Section 316 — 2026-12-25: первый float64 softmax-backward audit

### 1. Run #161

- ATen CPU Kernel Audit Run #161: GitHub Actions ID 51749679312, SUCCESS, 24/24 jobs; commit 88c750289f7f6faf5de98ac856a772ca85308f901b9f0c9eeea7e4e9c8e5e89b.
- Main Embodied Agent Run #516: ID 51749679469, Environment tests SUCCESS; все 29 conditional PPO/training/прочих jobs SKIPPED.
- Добавлен отдельный float64 helper path: VecD=Vectorized<double>, стандартный map2_reduce_all, no-FMA и explicit tail-FMA helper с AVX2/AVX-512 double intrinsics. Проверены 17 dimensions (1,2,3,4,5,7,8,9,15,16,17,31,32,33,63,64,65), 10 batch sizes (1,2,3,4,5,8,16,32,64,128), threads 1/2/4. Это 170 shape×batch cases и 510 native comparisons на runner.

### 2. Float64: native path — no-FMA во всей проверенной матрице

- AVX2: 3 sampled runner artifacts — Intel Xeon 6973P-C (17834436813, SHA256 ae198c47e79881b1b2018270d98e5bac4c6c9d884478eba05caf2220b82b47ca), Intel Xeon 6975P-C (17834627395, SHA256 6cf529fec7f51861e4f62f942fe37f6d1338c042c9971d18c1ac8747d5b53035), AMD EPYC 7763 (17834975708, SHA256 ac61a894dc0cabbeceb047217c689ac55a489e8dcee5d8bee025c564b314145a).
- Во всех трёх AVX2 artifacts no-FMA helper совпал с native для всех 170 cases при каждом thread count 1/2/4: 170/170 на каждый thread. Tail-FMA helper отличался в 31/170 cases; количество и матрица совпали на всех трёх runners.
- AVX-512: 3 sampled runner artifacts — AMD EPYC 9V45 (17833982415, SHA256 950dadad1bf7cdc4636db468698287400f428582b80c86038a670139ba4d108c), Intel Xeon Platinum 8573C (17834114689, SHA256 98e317a41d759891c2b3f8340a4b131319f353c42611b138fd67be4067cc73c), Intel Xeon Platinum 8573C (17834366440, SHA256 6d4e2fa562c53a69cca321f544aaf6e056317647a0ad96dad4be4d9caa883864).
- Во всех трёх AVX-512 artifacts no-FMA helper совпал с native 170/170 cases при каждом thread count 1/2/4. Tail-FMA helper отличался в 47/170 cases; матрицы совпали между runners.
- DEFAULT: два Intel runner artifacts — 17834637367 (SHA256 6eb7e14989bea42b28a7ad051ce46dd784b8658f2b70c2e2b9e0deabb8d544ab) и 17834672248 (SHA256 e1697f0fa0817e406adfdf2592b0b137584a629aa225bf4903fcb559a825305). DEFAULT_NO_FMA совпал с native 170/170 cases для каждого thread count; DEFAULT helper с compiler contraction отличался в 100/170 cases для каждого thread count.
- Все перечисленные ZIP прошли integrity check; double helper matrices идентичны внутри каждой capability-группы.
- Итого для проверенного float64 native path: no-FMA helper точно воспроизводит native при 1/2/4 threads на DEFAULT, AVX2 и AVX-512. В отличие от float32, serial tail-FMA модель не требуется и в части cases даёт отличия. Наблюдаемого thread-dependent переключения FMA/no-FMA для float64 в этой матрице нет.

### 3. Ограничения и следующий шаг

- Результат ограничен float64, PyTorch 2.16.0+cpu, указанными dimensions/batches/threads и проверенными runner CPU. Не переносить его на float16/bfloat16, другие версии PyTorch или другие compiler builds без проверки.
- Следующий шаг: добавить explicit regression assertion, что float64 native всегда совпадает с no-FMA helper на всей матрице, затем перейти к отдельным float16 и bfloat16 helper paths с их opmath/vector-width semantics.
- Все изменения — только read-only audit scripts/workflow в feature/core-evolution. Kernel, PPO, optimizer, environment, training recipe, global thread settings, checkpoints, main и Production не изменялись. training_performed=false, optimizer_steps_performed=0, environment_steps_performed=0, checkpoint_modified=false.

## Section 317 — 2026-12-25: float64 no-FMA regression assertion passed

### 1. Run #166 failure and repair

- ATen CPU Kernel Audit Run #166: GitHub Actions ID 51750480508, FAILURE in 23/24 jobs. All failures were the same Python NameError: double_no_fma_key was not defined. The intended assignment had accidentally been placed on the same comment line by a literal escaped newline, so it was commented out.
- This was a script assembly/line-break defect, not a C++ compile issue or numerical mismatch. The C++ float64 helpers compiled; artifacts were uploaded.
- Corrected by writing an actual newline before the assignment. Fix commit: d5ad24f0817c69eee63fcfc4d99737bab6cc50e15aa9e042d2e0148f09c8084a.

### 2. Run #167: assertion and full workflow success

- ATen CPU Kernel Audit Run #167: ID 51750920453, SUCCESS, 24/24 jobs. One AVX-512 slot was skipped by the CPU feature gate; all 23 executing jobs succeeded.
- Main Embodied Agent Run #520: ID 51750920546, Environment tests SUCCESS; all 29 conditional PPO/training/other jobs SKIPPED.
- Added double_no_fma_summary assertion: every float64 native output across all tested dimensions, batches and thread counts must match the no-FMA helper bitwise. Any mismatch now fails the audit with dimension, rows and thread count.
- Verified report dimensions: 17 dimensions × 10 batch sizes × 3 thread counts = 510 comparisons per runner. In all sampled capability artifacts: cases=510, mismatches=0, matches_by_thread={1:170, 2:170, 4:170}.
- AVX2 sample artifact 17834714104 (AMD EPYC 9V45): 29,746,796 bytes, SHA256 7ce7237a7bbcaad15bcea1b294feed8c6ea22afac0aa98a540bd45f423c683c7.
- AVX-512 sample artifact 17834513065 (AMD EPYC 9V45): 40,612,807 bytes, SHA256 ceaab259e483d83322222d7bbbfe495aeffbf3c0cfe9fef21ef590a3b1eeee1f.
- DEFAULT sample artifact 17833759518 (AMD EPYC 9V74): 29,182,934 bytes, SHA256 6367905f74f48f0aaa0e2e5cfaa85fddab5a061ec22ac9d4598a8dacc02cf210.
- AVX2 and AVX-512 double_path_reproduction_summary additionally shows no-FMA matching all 170 cases at each thread count. Tail-FMA helper differs in 31/170 AVX2 cases and 47/170 AVX-512 cases at each thread count. DEFAULT_NO_FMA also matches native; this confirms the float64 path is no-FMA in the tested build, unlike the float32 serial tail behavior.

### 3. Low-precision preparation (not yet a repository result)

- Read PyTorch v2.16.0 functional_bfloat16.h: Half/BFloat16 map2_reduce_all uses Vectorized<scalar_t> loads, converts to two Vectorized<float> accumulators, and handles a possible partial second float-vector tail separately. This differs structurally from float32/double and requires its own helper.
- A local, non-repository C++ compile check succeeded for source-faithful Half and BFloat16 map2_reduce_all helpers. On the local PyTorch 2.10 AVX-512 build, the no-FMA helper matched native Half and BFloat16 outputs bitwise in 255 tested cases per dtype. This is preliminary only; it is not evidence for the repository's PyTorch 2.16 build.
- Next: add Half/BFloat16 helpers with raw 16-bit input/output handling and explicit no-FMA comparisons, then verify on the repository's PyTorch 2.16 runner matrix before recording any conclusion.

### 4. Safeguards

- Only read-only audit scripts/workflow changed in feature/core-evolution. No ATen/PyTorch kernel, PPO, optimizer, environment, training recipe, global thread settings, checkpoints, main or Production changes.
- training_performed=false, optimizer_steps_performed=0, environment_steps_performed=0, checkpoint_modified=false. No promotion.

## Section 318 — 2026-12-25: float16/BFloat16 source-faithful helper matrix

### 1. Run #170

- ATen CPU Kernel Audit Run #170: GitHub Actions ID 51751496192, SUCCESS, 24/24 jobs, 24 artifacts; commit cf501202ac69bfec7e0ed6495eb0562f512128d90a5cb55edd2397e1379b6ac1.
- Main Embodied Agent Run #521: ID 51751496359, Environment tests SUCCESS; все 29 conditional PPO/training/прочих jobs SKIPPED.
- Добавлены source-faithful Half и BFloat16 helpers, использующие map2_reduce_all<at::Half>/map2_reduce_all<c10::BFloat16> и float opmath Vectorized path. Для входов/выходов используется raw uint16 view, сравнение native/helper выполняется побитово.
- Матрица: 17 dimensions (1,2,3,4,5,7,8,9,15,16,17,31,32,33,63,64,65), 10 batch sizes (1,2,3,4,5,8,16,32,64,128), threads 1/2/4. Это 170 shape×batch cases и 510 native comparisons на dtype и runner.

### 2. Проверенный результат для float16 и bfloat16

- Добавлена обязательная no-FMA helper assertion для обоих dtype. Run #170 завершился SUCCESS 24/24, следовательно assertion прошёл на всех выполнявшихся CPU jobs.
- В sampled AVX2 artifact 17835211105 (AMD EPYC 9V45, SHA256 08afbd629282447676ca2faaf72195a338307840dbe32c72816da2a6e1515aaa), DEFAULT artifact 17834444120 (AMD EPYC 9V45, SHA256 1e1f65ffc7fd8ebfecf7bcd478a34f854e8545c74ffaa50deb83e20d178a1b50), AVX-512 artifact 17835645056 (Intel Xeon Platinum 8370C, SHA256 304254bb6d3c0eecb8d999b187bb44d7347404469284d6a50674a5dc540acd7e) и AVX-512 artifact 17834727917 (Intel Xeon Platinum 8573C, SHA256 62af73c83c56cc4eafd4457ab544641a7421ed6fe872aea1e1c42d7a99368ab9):
  - float16: no-FMA helper совпал с native 510/510 comparisons, matches_by_thread={1:170, 2:170, 4:170}, mismatches=0.
  - bfloat16: no-FMA helper совпал с native 510/510 comparisons, matches_by_thread={1:170, 2:170, 4:170}, mismatches=0.
- Дополнительная проверка тех же artifacts: обычный FMA-compiled helper тоже совпал с native 510/510 для каждого dtype. Его output был побитово идентичен no-FMA helper output во всех 170 shape×batch cases и на каждом thread count.
- Поэтому корректный вывод не в том, что native Half/BFloat16 обязательно выполняет no-FMA. Для проверенных входов FMA/no-FMA arithmetic differences полностью исчезли после округления результата в 16-bit dtype; по итоговым Half/BFloat16 output нельзя определить, какой contraction path выбрал native kernel. No-FMA helper является точной моделью, но не уникальной.
- Выбранные ZIP artifacts прошли CRC/integrity check. Run #170 full workflow — 24/24 success.

### 3. Следующий шаг и safeguards

- Следующий шаг: добавить assertion, что FMA-compiled и no-FMA helper outputs для Half/BFloat16 совпадают побитово на всей матрице; затем расширить набор deterministic inputs, чтобы проверить, не скрывает ли текущая выборка редкие округлительные расхождения.
- Все изменения — только read-only audit scripts/workflow в feature/core-evolution. Kernel, PPO, optimizer, environment, training recipe, global thread settings, checkpoints, main и Production не изменялись. training_performed=false, optimizer_steps_performed=0, environment_steps_performed=0, checkpoint_modified=false. No promotion.

## Section 319 — 2026-12-25: Half/BFloat16 FMA/no-FMA agreement assertion passed

### 1. Run #173

- ATen CPU Kernel Audit Run #173: GitHub Actions ID 51752282282, SUCCESS, 24/24 jobs, 24 artifacts; commit 901f76cbf7cfd9a074e58c2e181c9a905d32f6121bb8e45d2dcf6962fd9aecf4.
- Main Embodied Agent Run #522: ID 51752282419, Environment tests SUCCESS; все 29 conditional PPO/training/прочих jobs SKIPPED.
- Добавлена обязательная FMA/no-FMA agreement assertion для float16 и bfloat16: helper outputs должны быть побитово одинаковыми для каждой формы, batch и thread count. Assertions прошли во всех 24 jobs.

### 2. Проверенные summary values

- На каждый dtype проверяются 17 dimensions × 10 batches × 3 thread counts = 510 comparisons на runner.
- Sample AVX2 artifact 17835378353 (Intel Xeon 6973P-C): 30,211,945 bytes, SHA256 499a3cbc88897859e9aa07ca855067e6415a1e104ca5660936ccc32e3180f382.
- Sample AVX-512 artifact 17835129483 (AMD EPYC 9V45): 41,056,155 bytes, SHA256 5eeb2df66f7b9ee709f6a66f19507a2aa75170ad4e744a885f58360c9e51bf94.
- Sample DEFAULT artifact 17835139516 (AMD EPYC 9V45): 29,628,676 bytes, SHA256 3c534a5217ec44fe540443f6bde176e3d6ddd5961de796f29900e5ff0cb780b2.
- Во всех трёх sampled artifacts, для обоих dtype:
  - no-FMA helper vs native: cases=510, matches_by_thread={1:170, 2:170, 4:170}, mismatches=0.
  - FMA/no-FMA helper agreement: cases=510, matches_by_thread={1:170, 2:170, 4:170}, mismatches=0.
- Таким образом, в этой матрице оба helper варианта дают одинаковый 16-bit результат и оба совпадают с native. Это означает, что округление float opmath результата до Half/BFloat16 скрывает различия FMA/no-FMA для проверенных входов. Это не доказывает, что native kernel внутри использует конкретно один из этих двух arithmetic paths.

### 3. Следующий шаг и safeguards

- Следующий этап: расширить low-precision matrix несколькими независимыми deterministic input patterns и seeded random patterns, чтобы проверить, не скрывает ли текущая выборка редкие расхождения около Half/BFloat16 rounding boundaries.
- ZIP samples прошли integrity check. Все изменения — только read-only audit scripts/workflow в feature/core-evolution. Kernel, PPO, optimizer, environment, training recipe, global thread settings, checkpoints, main и Production не изменялись. training_performed=false, optimizer_steps_performed=0, environment_steps_performed=0, checkpoint_modified=false. No promotion.

## Section 320 — 2026-12-25: расширенная low-precision matrix и ISA-различия worker code

### 1. Run #176

- ATen CPU Kernel Audit Run #176: GitHub Actions ID 51752945815, SUCCESS, 24/24 jobs, 24 artifacts; commit fa46bfe39c9410dc664b09f5e92a68b1fa1fdabfd48173617cc6b5d80903fc08.
- Main Embodied Agent Run #523: ID 51752945848, Environment tests SUCCESS; все 29 conditional PPO/training/прочих jobs SKIPPED.
- Low-precision input matrix расширена до четырёх независимых patterns: modular-baseline, alternate-modular, seeded-normal и alternating-high-range.
- На каждый dtype: 17 dimensions × 10 batches × 4 patterns × 3 thread counts = 2,040 comparisons на runner.

### 2. Результат FMA/no-FMA agreement

- Для float16 и bfloat16 обязательные assertions прошли во всех 24 jobs:
  - no-FMA helper vs native: cases=2040, matches_by_thread={1:680, 2:680, 4:680}, mismatches=0.
  - FMA/no-FMA helper outputs: cases=2040, matches_by_thread={1:680, 2:680, 4:680}, mismatches=0.
- Sample AVX2 artifact 17835691469 (AMD EPYC 9V45): 31,572,686 bytes, SHA256 efd0622387f7cd049b8a43090176c262c82ac37b36c9885160029d6bda5830cb.
- Sample AVX-512 artifact 17835892392 (AMD EPYC 9V74): 42,434,835 bytes, SHA256 b24f5b10352ca8149b7e342c496613640bf3a53c7136b63801f5404bf6efe763.
- Sample DEFAULT artifact 17835922289 (AMD EPYC 7763): 31,009,445 bytes, SHA256 4c00cfe8241ca22de9dc14494b46ee9b047a65a45e37ba9fc6c6363996718092.
- Все три ZIP прошли integrity check. В каждом sampled artifact FMA/no-FMA helper sum_sha256 также совпадал во всех 680 shape×batch×pattern cases на каждом thread count. Sum equality пока проанализирована на sampled artifacts, но ещё не закреплена отдельной assertion.

### 3. Native binary observation

- В binary inspection того же libtorch_cpu.so (SHA256 a5c589a3f16b1784c8b340f1a94b1568da1342c88cf0badf94a07356c1f016e0) найдены outlined worker lambda для Half и BFloat16.
- AVX2 softmax worker lambda:
  - Half, symbol 0x7364300, size 0x0c2e: vfmadd=5, vaddps=18, vmulps=8, vsubps=4.
  - BFloat16, symbol 0x7365a70, size 0x0dec: vfmadd=5, vaddps=18, vmulps=8, vsubps=4.
- AVX-512 softmax worker lambda:
  - Half, symbol 0x7fb2bc0, size 0x0388: vfmadd=0, vaddps=0, vmulps=4, vsubps=4.
  - BFloat16, symbol 0x7fb39b0, size 0x04af: vfmadd=0, vaddps=0, vmulps=4, vsubps=4.
- DEFAULT worker symbols 0x40c9150 (Half) и 0x40c73c0 (BFloat16) не содержат посчитанных vector FMA/AVX arithmetic instructions в captured excerpt.
- Caveat: AVX-512 worker may call a separately emitted map2_reduce_all function; its disassembly was not yet included in selected_disassembly_symbols. Поэтому counts выше описывают captured worker lambda body, но пока не доказывают отсутствие FMA во всей вызываемой reduction chain.
- Несмотря на наличие пяти FMA instructions в AVX2 worker lambda, все четыре input patterns дали bit-identical native/FMA-helper/no-FMA-helper Half и BFloat16 outputs. В этих тестах различие внутреннего arithmetic path не проявилось в итоговых 16-bit tensors.

### 4. Следующий шаг и safeguards

- Добавить assertion о bitwise equality FMA/no-FMA helper sum arrays и расширить native disassembly selection для Half/BFloat16 map2_reduce_all symbols, особенно AVX-512.
- После этого подготовить более прицельные rounding-boundary inputs, если они способны выявить observable 16-bit divergence.
- Все изменения — только read-only audit scripts/workflow в feature/core-evolution. Kernel, PPO, optimizer, environment, training recipe, global thread settings, checkpoints, main и Production не изменялись. training_performed=false, optimizer_steps_performed=0, environment_steps_performed=0, checkpoint_modified=false. No promotion.

## Section 321 — 2026-12-25: low-precision sum assertion и reduction disassembly

### 1. Run #179

- ATen CPU Kernel Audit Run #179: GitHub Actions ID 51753858088, SUCCESS, 24/24 jobs, 24 artifacts; commit 929c12d0ecdc5bf8059adbb79967bcc1b9909285bef324a8ff8e05bacaa3c78a.
- Main Embodied Agent Run #524: ID 51753858275, Environment tests SUCCESS; все 29 conditional PPO/training/прочих jobs SKIPPED.
- Добавлена обязательная assertion побитового равенства float32 sum arrays между FMA/no-FMA helpers для Half/BFloat16. В binary inspection добавлен выбор map2_reduce_all symbols для Half/BFloat16; lowp_vec_symbols=4.
- На каждый lowp dtype: 17 dimensions × 10 batches × 4 input patterns × 3 thread counts = 2,040 cases на runner. Для обоих dtype no-FMA/native, FMA/no-FMA output и FMA/no-FMA sum assertions прошли во всех 24 jobs:
  - cases=2040; matches_by_thread={1:680, 2:680, 4:680}; mismatches=0;
  - sum_cases=2040; sum_matches_by_thread={1:680, 2:680, 4:680}; sum_mismatches=0.

### 2. Captured native reduction instructions

- Все три sampled ZIP прошли integrity check; все используют libtorch_cpu.so SHA256 a5c589a3f16b1784c8b340f1a94b1568da1342c88cf0badf94a07356c1f016e0.
- AVX2 artifact 17835603132 (Intel Xeon 6973P-C): 31,719,546 bytes, ZIP SHA256 5dd4e31efe44d1626ace3d0cd668263b9b967d48032cf4161e39b884a1a66196.
- DEFAULT artifact 17835942102 (AMD EPYC 9V45): 31,136,405 bytes, ZIP SHA256 febfe40dec6199d630a23992495871beb8a88fe532a24d489a7cb83669eb8cf3.
- AVX-512 artifact 17836595220 (AMD EPYC 9V74): 42,562,285 bytes, ZIP SHA256 fed9bb10d9bcccb3067fa7f65f1c62e62013b90d20c3b3509f8cf32903579724.
- Disassembly теперь показывает обе части reduction chain:
  - AVX2: Half worker lambda 0x7364300, size 0x0c2e, vfmadd=5; BFloat16 worker lambda 0x7365a70, size 0x0dec, vfmadd=5. Reduction code inlined в outlined worker.
  - AVX-512: worker lambdas Half 0x7fb2bc0 (size 0x0388) и BFloat16 0x7fb39b0 (size 0x04af) имеют vfmadd=0, но вызываемые map2_reduce_all functions содержат FMA: Half 0x7fb21e0 (size 0x09e0), vfmadd=6; BFloat16 0x7fb2f50 (size 0x0a5e), vfmadd=6.
  - DEFAULT: map2_reduce_all Half 0x40c7580 (size 0x1bc7) и BFloat16 0x40c6910 (size 0x0aae) имеют vfmadd=0; captured DEFAULT worker lambdas также не содержат vector FMA instructions.
- Значит, в этой PyTorch build low-precision reduction использует FMA в AVX2 и AVX-512, но не в DEFAULT. AVX2 reduction inlined в worker; AVX-512 reduction вынесен в отдельные map2_reduce_all functions.

### 3. Почему FMA/no-FMA результаты совпадают

- В проверенных finite/moderate input ranges Half и BFloat16 operands сначала преобразуются в float32. Произведение двух 16-bit significands укладывается в точность float32: для Half максимум 11+11=22 significand bits, для BFloat16 — 8+8=16, тогда как float32 имеет 24. Поэтому продукт в этих случаях представим точно; FMA и отдельное multiply-then-add дают одинаковый float32 accumulator result. Это согласуется с побитово одинаковыми sum arrays и outputs, даже когда native binary содержит FMA.
- Ограничение: вывод не распространяется автоматически на BF16 крайние exponent values, где произведение может выйти за диапазон float32, и на другие build/compiler/rounding modes. Такие случаи ещё не тестировались.

### 4. Следующий шаг и safeguards

- Следующий targeted experiment: BF16 extreme exponent/subnormal/overflow boundaries, отдельно от обычной softmax matrix; сохранить moderate-range assertions как baseline. Half можно оставить как контрольный dtype.
- Изменялись только read-only audit scripts/workflow в feature/core-evolution. Kernel, PPO, optimizer, environment, training recipe, global thread settings, checkpoints, main и Production не изменялись. training_performed=false, optimizer_steps_performed=0, environment_steps_performed=0, checkpoint_modified=false. No promotion.


## Section 322 — 2026-12-25: BF16 overflow/cancellation boundary — FMA path verified across ISA

### 1. Workflow and source state

- ATen CPU Kernel Audit Run #183, GitHub run ID `51766171465`, завершён: **SUCCESS, 24/24 jobs completed successfully**. Использован исправленный тестовый commit `41e4ac2116efdfd853709c5790494b5b88a57f661a51819de3cebca2a1012554` на `feature/core-evolution`.
- Предыдущий Run #183 attempt с некорректным DEFAULT assertion не является научным отрицательным результатом; условие было исправлено. В текущем успешном прогоне DEFAULT проверяется против no-FMA helper, а AVX2/AVX-512 — против FMA helper.
- Отдельный Main Embodied Agent Run #526, ID `51766171422`: 1 Environment tests job SUCCESS; 29 условных PPO/training/прочих jobs SKIPPED. Это не запуск обучения и не результат PPO-эксперимента.

### 2. BF16 extreme test design and results

- Добавлены четыре синтетические позиции BF16 max-value product overflow с cancellation между vector chunks: `tail_one`, `full_second_vector`, `tail_after_two_vectors`, `full_third_vector`.
- Для каждой позиции проверены batch rows 1 и 128, thread counts 1/2/4: **24 сравнения на capability runner**. Это намеренно ненормализованный backward-вход (`output_is_normalized=false`), специально изолирующий поведение float32 accumulation; это не утверждение о частоте такого случая в обычной модели.
- Представительные успешно завершённые артефакты подтвердили:
  - **AVX2**, artifact `17841580097`, CPU AMD EPYC 9V45: vector width 16; 24/24 native outputs побитово совпали с FMA helper, 0/24 с no-FMA; FMA/no-FMA helpers различались во всех 24 случаях. В FMA helper первый row sum конечен (`3.3895313892515355e+38`), no-FMA sum — `inf`.
  - **AVX-512**, artifact `17841152347`, CPU AMD EPYC 9V74: vector width 32; 24/24 native outputs совпали с FMA helper, 0/24 с no-FMA; helpers различались во всех 24 случаях.
  - **DEFAULT**, artifact `17841565503`, CPU AMD EPYC 9V45: vector width 16; 24/24 native outputs совпали с no-FMA helper, 0/24 с FMA; helpers различались во всех 24 случаях. No-FMA sum в synthetic cancellation case равен `inf`, FMA sum конечен.
- Все три representative ZIP прошли `ZipFile.testzip() == None`; локальные SHA-256 совпали с GitHub artifact digests:
  - AVX2 `f2d99a8b323eda47fd8ee0b4b7eaf7a3de22fb7f8b0357b6b0f90c9c04d7ffeb`.
  - DEFAULT `d0ab56253ee549d213601963269a4c2df7b560213c2d531992eb1d6724b88e52`.
  - AVX-512 `5a39ef3afdecc9ac54cc4802fbf1d4a69a13fbef7ae6effea5142eabc4dcd83b`.
- Each inspected JSON report additionally records `checkpoint_loaded=false`, `checkpoint_modified=false`, `optimizer_steps_performed=0`, `environment_steps_performed=0`. These are audit-only runs.

### 3. Interpretation and limits

- The targeted test now demonstrates a real, bitwise-visible FMA vs separate multiply/add divergence at BF16 extreme exponent values. For this PyTorch build, AVX2 and AVX-512 native paths follow the FMA helper; DEFAULT follows the no-FMA helper. This agrees with the prior binary inspection and resolves the earlier moderate-range equality caveat.
- The divergence is caused by float32 intermediate overflow/cancellation: separate multiplication can overflow to infinity before the cancelling add, while fused multiply-add evaluates product-plus-add with a single final rounding and preserves the finite result in this constructed case.
- Scope is limited to this build, these BF16 synthetic patterns, vector widths/capabilities and tested thread counts. It does not imply that every BF16 workload or all CPUs behave identically; no claim is made about normalized training distributions.

### 4. Safeguards and next step

- Only the audit script/workflow and documentation on `feature/core-evolution` were changed. PyTorch kernels, PPO, optimizer, environment, training configuration, checkpoints, `main`, and Production remain untouched; no promotion performed.
- Next useful audit: construct controlled BF16 subnormal/underflow and near-overflow rounding boundaries (including signed zero/Inf behavior), retain this overflow/cancellation test as a regression check, and compare native results against FMA/no-FMA references across the same ISA/thread matrix.

---

## Section 323 — 2026-12-25: BF16 subnormal-product cancellation — FMA divergence reproduced

### 1. Workflow and verification

- ATen CPU Kernel Audit Run #189, GitHub run ID `51767329271`, завершён: **SUCCESS, 24/24 jobs**. Commit `6478384a8becebd836fc8b25592ef0dd7b92036f1bb273d8c7ad5f4d2abe4a7b` на `feature/core-evolution`.
- Предварительный Run #188, ID `51767291079`, также завершился SUCCESS 24/24; Run #189 — итоговый прогон, в котором результаты underflow probe дополнительно сериализованы в JSON report и NPZ tensors.
- Main Embodied Agent Run #528, ID `51767329315`: 1 Environment tests job SUCCESS; 29 условных PPO/training/прочих jobs SKIPPED. Это не обучение и не PPO-эксперимент.

### 2. Synthetic subnormal boundary and results

- Добавлен diagnostic-only BF16 probe без pass/fail assertion, чтобы одновременно проверить численный путь и возможный FTZ/DAZ behavior. Два float32 произведения до округления: `-1.0 * 2^-149` и `+1.5 * 2^-149`; второе находится ровно на половинном subnormal rounding boundary. Слагаемые расположены в разных vector chunks, чтобы fused accumulation мог объединить product с предыдущим accumulator.
- Проверены четыре структуры размещения (`tail_one`, `full_second_vector`, `tail_after_two_vectors`, `full_third_vector`), batch rows 1/128 и thread counts 1/2/4: **24 сравнения на capability runner**.
- Во всех трёх представительных артефактах получено одно и то же:
  - **AVX2**, AMD EPYC 7763, vector width 16: native совпал с FMA 24/24, с no-FMA 0/24; FMA/no-FMA outputs различались 24/24.
  - **AVX-512**, Intel Xeon 6975P-C, vector width 32: native совпал с FMA 24/24, с no-FMA 0/24; outputs различались 24/24.
  - **DEFAULT**, AMD EPYC 7763, vector width 16: native совпал с no-FMA 24/24, с FMA 0/24; outputs различались 24/24.
- FMA helper sum в этих synthetic cases — `0.0`; no-FMA helper sum — `1.401298464324817e-45`, то есть минимальный положительный float32 subnormal. Значит, separate multiply округляет `1.5 * 2^-149` к двум subnormal units до cancellation, тогда как fused multiply-add выполняет cancellation до единственного округления. Проверка NPZ подтверждает побитовые различия BF16 grad-input arrays; native output следует FMA path на AVX2/AVX-512 и no-FMA path на DEFAULT.
- Все три representative ZIP прошли `ZipFile.testzip() == None`; локальные SHA-256 совпали с GitHub artifact digests:
  - AVX2 artifact `17841971170`: `1923bd6a2bcb8eac84581d2538ad6091bd52c091984bbf738acd0cfba146d901`.
  - DEFAULT artifact `17841906718`: `194d668631a34666016fbaea6e68cd8413988fcbb6eeba205f08e5cd2b92954d`.
  - AVX-512 artifact `17842155658`: `d13fc28b58d18a4e6e86045a0861dadb884040e2bbf6d40df7dbc926cca453da`.
- Все три inspected JSON reports: `training_performed=false`, `optimizer_steps_performed=0`, `environment_steps_performed=0`, `checkpoint_loaded=false`, `checkpoint_modified=false`.

### 3. Interpretation and limits

- Это второе независимое BF16 численное свидетельство FMA/no-FMA divergence: помимо overflow/cancellation из Section 322, различие воспроизведено на границе float32 subnormal rounding. Результат согласуется с ISA-disassembly: native AVX2/AVX-512 использует FMA, DEFAULT — отдельные multiply/add в проверенной сборке.
- Probe намеренно synthetic и output не нормализован. Он подтверждает поведение arithmetic path для точно заданных BF16 operands, но не измеряет частоту подобных значений в реальных logits/gradient distributions и не переносится автоматически на другие PyTorch builds, компиляторы или CPU dispatch paths.
- Отсутствие hard assertion в этом probe преднамеренно: underflow/FTZ/DAZ может отличаться между платформами; фактическое наблюдение записывается, а не превращается в универсальное ожидание.

### 4. Safeguards and next step

- Изменялся только read-only audit script и его результаты на `feature/core-evolution`. PyTorch kernels, PPO, optimizer, environment, training configuration, checkpoints, `main`, Production не изменялись; promotion не выполнялся.
- Следующий этап: расширить диагностическую матрицу на signed-zero, BF16 min-subnormal input operands, near-overflow finite boundaries и различия rounding ties; сохранять отдельные per-case bit patterns и не вводить универсальные assertions до проверки на разных CPU capabilities.

---

## Section 324 — 2026-12-25: BF16 minimum-subnormal input operands — DAZ-sensitive path confirmed

### 1. Workflow and source state

- ATen CPU Kernel Audit Run #192, GitHub run ID `51768239099`, завершён: **SUCCESS, 24/24 jobs**. Commit `af594ed1e79e4ee1bfd442ed47321f67ea74ae56b3dfd6b4e1d23068051b4a3e` на `feature/core-evolution`.
- Main Embodied Agent Run #529, ID `51768239403`: 1 Environment tests job SUCCESS; 29 условных PPO/training/прочих jobs SKIPPED. Обучение не запускалось.

### 2. BF16 subnormal-input probe

- Добавлен diagnostic-only вариант предыдущего subnormal cancellation test, в котором сами BF16 gradient operands — minimum subnormal `2^-133`, а multipliers — normal BF16 `2^-16` и `1.5 * 2^-16`. Получаются те же точные float32 products `-1.0 * 2^-149` и `+1.5 * 2^-149`, но теперь тест также чувствителен к преобразованию BF16 subnormal operands и DAZ (denormals-are-zero).
- Четыре размещения по vector chunks × batch rows 1/128 × threads 1/2/4 дают 24 сравнения на capability runner. Assertions намеренно отсутствуют: результат фиксирует фактический путь без предположения о глобальном FTZ/DAZ режиме.
- Представительные артефакты подтвердили идентичную картину:
  - **AVX2**, Intel Xeon Platinum 8573C, vector width 16: native=FMA 24/24, native=no-FMA 0/24, FMA/no-FMA outputs differ 24/24.
  - **AVX-512**, Intel Xeon 6973P-C, vector width 32: native=FMA 24/24, native=no-FMA 0/24, helpers differ 24/24.
  - **DEFAULT**, AMD EPYC 9V74, vector width 16: native=no-FMA 24/24, native=FMA 0/24, helpers differ 24/24.
- Для всех четырёх размещений FMA helper sum равен `0.0`, no-FMA helper sum равен минимальному положительному float32 subnormal `1.401298464324817e-45`. Это показывает, что на проверенных CPU subnormal BF16 input operands дошли до арифметики и сохранили ту же FMA/no-FMA divergence; результат не похож на сценарий, где все такие входы были бы безусловно обнулены до умножения.
- Три representative ZIP прошли `ZipFile.testzip() == None`; локальные SHA-256 совпали с GitHub artifact digests:
  - AVX2 artifact `17841811774`: `fed7ba665343c52cc57102970e350eecaa474e358733563e60fb8b69201334cd`.
  - DEFAULT artifact `17842340621`: `c4d1e6167ff49d12e4c46bc4e8bc77a4b37cd23083989429248493d70f5f74c8`.
  - AVX-512 artifact `17842160362`: `7dded02d78d4542001258bd4eb56bb183cc23af3a50b7e8bb097541a18132a36`.
- В каждом inspected JSON report: `training_performed=false`, `optimizer_steps_performed=0`, `environment_steps_performed=0`, `checkpoint_loaded=false`, `checkpoint_modified=false`.

### 3. Interpretation and limits

- Теперь FMA/no-FMA divergence воспроизведена не только с BF16 normal operands, создающими float32 subnormal products (Section 323), но и с BF16 minimum-subnormal input operands. В этой сборке AVX2/AVX-512 native path совпадает с FMA helper, DEFAULT — с no-FMA helper.
- Это подтверждает поведение на проверенных рантаймах, но не доказывает отсутствие DAZ/FTZ во всех кодовых путях, CPU или процессных состояниях. Probe намеренно диагностический, без universal pass/fail assertion, и использует ненормализованные synthetic backward inputs.

### 4. Safeguards and next step

- Менялся только read-only audit script и соответствующие артефакты в `feature/core-evolution`. Kernel implementation, PPO, optimizer, environment, training configuration, checkpoints, `main` и Production не изменялись; promotion не выполнялся.
- Следующий шаг: проверить BF16 signed-zero и точные normal-range rounding ties, а затем провести короткую cross-runner consistency check для всех подтипов BF16 boundary probes. Сохранять отдельные per-case bit patterns; не расширять вывод за пределы протестированных ISA/builds.

---

## Section 325 — 2026-12-25: восстановление контекста и практический переход от BF16-диагностики к проверке реального PPO-пути

### 1. Восстановление журналов и контрольной точки

- Восстановление выполнено по двум основным документам: NEURO_CORE_CHAT_CONTINUITY_LOG_PART_2_FROM_RUN_360.md и NEURO_CORE_FULL_RECOVERY_ARCHIVE_RUNS_001-360.md.
- Правила ведения сохранены: добавлять только датированные последовательные Sections; фиксировать точные run/commit/artifact IDs, статусы и метрики; разделять подготовку, запуск, завершение и проверку; не реконструировать отсутствующие данные; не считать workflow SUCCESS научным подтверждением.
- Стратегическая цель NEURO CORE из Section 271 остаётся главным ориентиром: автономное освоение меняющегося мира, исследование, гипотезы, модель мира, планирование, обучение, перенос и калибровка. PPO/DAgger/Reptile — инструменты, а не конечная цель.
- Рабочая ветка — feature/core-evolution. main, Production, browser simulation и эталонные checkpoints защищены; promotion не выполнялся.
- На момент начала практического этапа branch HEAD был 0f1436666e3c6e69a6c36c84557bd205742761ed27a59ccee45bb8ddc7b820bc. В рамках текущей работы добавлены только диагностические файлы/документация; latest code commit на момент записи — 7101a702e833c46e81a7065118c2ee444ecca95acfc9db67c5b77e2d9fc37b0d.

### 2. Последняя подтверждённая BF16-контрольная точка

- Run #183: overflow/cancellation FMA divergence подтверждена на AVX2/AVX-512 против FMA helper и DEFAULT против no-FMA helper.
- Run #189: subnormal-product cancellation воспроизведена; native AVX2/AVX-512 следует FMA helper, DEFAULT — no-FMA helper.
- Run #192, GitHub Actions ID 51768239099, commit af594ed1e79e4ee1bfd442ed47321f67ea74ae56b3dfd6b4e1d23068051b4a3e: SUCCESS, 24/24 jobs. BF16 minimum-subnormal input operands 2^-133 с normal multipliers также воспроизвели divergence; AVX2/AVX-512 native=FMA 24/24, DEFAULT native=no-FMA 24/24; helper outputs различались 24/24. В inspected reports: training=false, optimizer_steps=0, environment_steps=0, checkpoint_loaded=false, checkpoint_modified=false.
- Main Embodied Agent Run #529, ID 51768239403: Environment tests SUCCESS; 29 conditional PPO/training/прочих jobs SKIPPED. Это не обучение.
- Runs #193/#194 (IDs 51768894477 / 51768912559) были documentation pushes и получили conclusion SKIPPED в ATen audit workflow; это не научные неудачи и не новые BF16 measurements.

### 3. Проверка применимости к текущему агенту — исходный код

- В experiments/embodied-agent/train_maskable_ppo_v2.py make_maskable_ppo() создаёт MaskablePPO с MLP pi=[64,64], vf=[64,64] и device=cpu; configure_determinism() фиксирует intra/inter-op threads и включает deterministic algorithms / MKLDNN deterministic.
- В том же тренере сбор observations явно приводит их к np.float32. environment_v2.py объявляет 25-dimensional observation space с dtype np.float32.
- В просмотренных файлах PPO v2 и DAgger не обнаружено явного bfloat16, BF16 autocast или преобразования policy weights/observations в BF16. Это сильное свидетельство, что текущий проверенный PPO training path использует FP32, но source inspection само по себе ещё не заменяет runtime verification.
- Поэтому пока нет доказательства, что synthetic BF16 backward divergence из Sections 322–324 затрагивает фактические вычисления NEURO CORE.

### 4. Практическое решение и ограничение дальнейшего расследования

- Не вводить глобальный no-FMA режим, не менять PyTorch kernels, глобальные CPU flags, PPO/optimizer или training recipe: это было бы несоразмерным вмешательством без подтверждённого BF16 use в агенте.
- Не продолжать полный перебор всех BF16 rounding/subnormal комбинаций. Существующие synthetic probes сохранить как regression evidence и закрыть глубокое исследование на текущем уровне, если runtime-проверка подтвердит отсутствие BF16 в реальном PPO path.
- Выполнить один bounded smoke audit реального MaskablePPO policy forward + backward на одинаковой инициализации в CPU dispatch modes DEFAULT, AVX2 и AVX-512 (если runner поддерживает ISA). Проверить dtype параметров/наблюдений/outputs/gradients, finite values, одинаковый initial parameter hash и величину численных расхождений outputs/gradient norm.
- Smoke audit не делает optimizer step, не вызывает environment.step(), не сохраняет/изменяет checkpoints и не выполняет training. Это проверка фактического вычислительного пути, а не доказательство качества обучения.
- Если все tensors остаются FP32 и BF16 tensors отсутствуют, принять простое решение: оставить текущий FP32 режим без изменений; BF16 FMA/no-FMA divergence документировать как ограничение synthetic BF16 ATen path, не блокирующее разработку агента. Вернуться к BF16 только если будущая архитектура реально включит BF16.
- Если runtime audit обнаружит BF16 tensors или другой низкоточный путь, изолировать конкретную операцию и только затем рассмотреть локальную reference/fallback стратегию. Не менять глобальные настройки PyTorch.

### 5. Диагностические изменения и запуски

- Добавлен workflow .github/workflows/ppo-fp32-dispatch-audit.yml, commit f6c403622b39ebf43a78dac763bdd943bb6bb67ba57982d3d67f8e3e7d939e86.
- Добавлен experiments/embodied-agent/audit_ppo_fp32_dispatch.py, commit 7101a702e833c46e81a7065118c2ee444ecca95acfc9db67c5b77e2d9fc37b0d. Скрипт запускает отдельные процессы для поддерживаемых CPU capabilities, чтобы ATEN_CPU_CAPABILITY применялся до импорта PyTorch; использует настоящую модель MaskablePPO и делает policy evaluate_actions + backward.
- PPO FP32 dispatch smoke audit Run #2, ID 51775884772, и общий Embodied Agent Run #530, ID 51775884856, созданы на commit 7101a702e833c46e81a7065118c2ee444ecca95acfc9db67c5b77e2d9fc37b0d; на момент записи оба имеют status in_progress, итог и artifact ещё не получены.
- ATen workflow Run #196, ID 51775884751, для этого push завершился skipped из-за отсутствия своего trigger marker; это ожидаемо.
- До завершения Run #2 не объявлять runtime-проверку успешной и не закрывать BF16 issue окончательно.

### 6. Safeguards

- Все изменения — диагностические и документационные, только в feature/core-evolution.
- Нет optimizer steps, environment steps, training, checkpoint writes или promotion в рамках нового smoke audit по его протоколу; фактическое выполнение будет подтверждено только итоговым artifact.
- main, Production, browser simulation и immutable reference checkpoints не изменялись.
- Следующий шаг: дождаться Run #2 и Run #530, проверить job conclusions и audit artifact; затем внести отдельную подтверждённую запись с результатом и принять решение о возврате к развитию агента.

---

## Section 326 — 2026-12-25: первый runtime smoke audit выявил дефект сравнения и исправлен тестовый протокол

### 1. Run #2 — результат и проверка artifact

- PPO FP32 dispatch smoke audit Run #2, GitHub Actions ID 51775884772, head commit 7101a702e833c46e81a7065118c2ee444ecca95acfc9db67c5b77e2d9fc37b0d, завершился conclusion FAILURE.
- Artifact ID 17845440075, размер 1,144 bytes, GitHub digest sha256:a2f6d4439e03fdcb11c06734ced270bd32b44bc64a29ac0b1af883bd195e2fae. ZIP скачан; локальный SHA-256 совпал с GitHub digest; zip integrity test прошёл.
- Общий Embodied Agent Run #530, ID 51775884856, завершился SUCCESS. Это подтверждает штатный Environment tests workflow, но не отменяет отдельный failure smoke-audit Run #2.

### 2. Что Run #2 фактически показал

- На GitHub runner поддерживались DEFAULT и AVX2; AVX-512 был пропущен по CPU capability gate.
- Для обоих dispatch modes фактические tensors модели, наблюдений, outputs и gradients имели только dtype torch.float32; bf16_tensor_count=0; все проверенные tensors finite.
- Action mask и loss совпали; max absolute output delta AVX2 vs DEFAULT составил 4.76837158203125e-07; relative delta gradient L2 — 1.4755066954664719e-08.
- Однако initial parameter hashes DEFAULT и AVX2 различались. Поэтому сравнение outputs/gradients не начиналось с побитово одинаковых весов, а acceptance flag same_initial_parameters_across_dispatch_modes=false. Итоговый status теста закономерно FAILURE.
- Это дефект тестового протокола/инициализации, а не свидетельство BF16 use, не доказательство деградации агента и не основание менять PyTorch. Данные о малых output deltas не считать чистым cross-ISA сравнением, пока одинаковые веса не обеспечены.

### 3. Исправление протокола

- В audit_ppo_fp32_dispatch.py добавлено явное детерминированное заполнение каждого policy parameter из фиксированного NumPy RNG seed после создания MaskablePPO. Это устраняет зависимость стартовых весов от различий CPU-dispatch при Torch initialization.
- Исправление commit 725464b74ef2d855311cb5550c62accf7725389cd734b816fb4d51159cdbf503 на feature/core-evolution.
- Новый PPO FP32 dispatch smoke audit Run #3, ID 51776149528, и Embodied Agent Run #531, ID 51776149485, созданы на исправленном commit; на момент записи Run #3 queued/in_progress, итог и artifact ещё не получены.

### 4. Safeguards and interpretation

- Run #2 выполнял только реальный MaskablePPO policy evaluate_actions + backward; optimizer_steps=0, environment_steps=0, training=false, checkpoint_loaded=false, checkpoint_modified=false.
- Run #530 — Environment tests SUCCESS; он не выполнял PPO training в рамках условных jobs.
- Изменён только диагностический скрипт. Model architecture, PPO/optimizer, training recipe, checkpoints, main, Production и browser simulation не менялись.
- До Run #3 с одинаковыми весами вывод остаётся ограниченным: source inspection и Run #2 подтверждают отсутствие BF16 tensors в проверенном runtime sample; cross-dispatch FP32 numerical comparison пока не прошёл acceptance gate.
- Следующий шаг: дождаться Run #3, проверить все отчёты и только после успешной проверки одинаковых parameter hashes решить, можно ли завершить BF16 investigation как не относящееся к текущему FP32 PPO path.

---

## Section 327 — 2026-12-25: реальный MaskablePPO FP32 smoke audit прошёл; BF16 issue снята с блокирующих задач агента

### 1. Run #3 и artifact verification

- PPO FP32 dispatch smoke audit Run #3, GitHub Actions ID 51776149528, commit 725464b74ef2d855311cb5550c62accf7725389cd734b816fb4d51159cdbf503, завершился SUCCESS.
- Artifact ID 17844609309, размер 1,001 bytes, GitHub digest sha256:bf8e7570615274f235d5cf3abc7ee27a579fdee2172ddb631970b2dc96ccb365. ZIP скачан; локальный SHA-256 совпал с GitHub digest; ZIP integrity test прошёл.
- Embodied Agent Run #531, ID 51776149485, завершился SUCCESS: Environment tests job 160064641738 SUCCESS; 29 conditional PPO/training/прочих jobs SKIPPED. Это не обучение и не новый PPO benchmark.

### 2. Подтверждённый результат реального PPO пути

- Smoke audit использовал реальную MaskablePPO policy архитектуру текущего train_maskable_ppo_v2.py (actor/critic MLP 64×64), вызвал evaluate_actions и backward на одном действительном observation/action-mask sample. Optimizer не запускался.
- Проверены все три dispatch modes: DEFAULT, AVX2 и AVX-512; capabilities_skipped=[] на runner.
- После исправления harness все три режима стартовали с одинаковыми policy parameters: общий parameter SHA-256 ee4cdfae1b6da9c9fc110f04920b271929bb339168c1542c63a09b65de01e2ca.
- Во всех трёх режимах все model parameters, observations, outputs и gradients имели dtype torch.float32; bf16_tensor_count=0; все tensors finite.
- Между DEFAULT, AVX2 и AVX-512 получено полное побитовое совпадение проверенного sample: одинаковые output SHA-256 79edcf9a72d6e763518cb88c73d6ee40bebb7f75c6373fc785b801c73b5e15e4 и gradient SHA-256 df0d430678b00a5a0868a22c51af1bcde102a7db2ad5ad24ca1347fd304cc516; max_abs_output_delta=0.0; gradient_l2_relative_delta=0.0. Gradient L2 во всех режимах 0.9782097139087441; loss 2.099351644515991.
- Run #3 summary status=passed; acceptance flags: all tensors FP32=true, BF16 tensors=0, same initial parameters=true. Это bounded forward/backward smoke test на одном sample, а не доказательство побитовой идентичности всего обучения, всех shapes или других сборок.

### 3. Практическое решение по BF16

- Для текущего PPO v2 пути нет обнаруженного BF16/autocast использования; source inspection и runtime smoke audit согласуются: реальный policy path в проверенном sample полностью FP32.
- Synthetic BF16 FMA/no-FMA divergences из Sections 322–324 остаются достоверным свойством проверенных BF16 ATen kernels и искусственных граничных inputs, но их влияние на текущий FP32 PPO путь не обнаружено.
- Практическое решение: **не вводить no-FMA режим**, не менять PyTorch kernels, глобальные CPU settings, PPO, optimizer или training recipe. Сохранить FP32 и существующий deterministic/thread configuration. Не продолжать signed-zero/rounding-tie sweep ради текущего агента.
- BF16 investigation переводится из блокирующих задач в documented/non-blocking limitation. Возвращаться к нему следует только если NEURO CORE реально начнёт использовать BF16/mixed precision или появится runtime evidence, связывающее эту арифметику с регрессией модели.

### 4. Safeguards и возврат к основной цели

- Run #3: training_performed=false, optimizer_steps_performed=0, environment_steps_performed=0, checkpoint_loaded=false, checkpoint_modified=false, production_or_browser_simulation_changed=false.
- Run #531: только Environment tests SUCCESS; условные PPO/training jobs SKIPPED. Эталонные checkpoints не загружались/не изменялись; promotion не выполнялся.
- Изменения остались в диагностическом скрипте/workflow и двух журналах на feature/core-evolution. main, Production и browser simulation не менялись.
- Следующий приоритет — вернуться к стратегическому плану Section 271: развитие автономного агента для исследования расширяющегося мира, обнаружения новизны, формулирования и проверки гипотез, модели мира, планирования, обучения навыкам, переноса и метаобучения. Не подменять эту цель новыми инфраструктурными или численными аудитами.
- При возобновлении agent work сохранять текущие подтверждённые базовые политики/checkpoints неизменными, работать на feature/core-evolution, начинать с одного узкого модуля/способности и заранее задавать baseline, held-out условия, seeds и acceptance gate. Не запускать новый крупный PPO/Reptile sweep без конкретной проверяемой гипотезы.

---

## Section 328 — 2026-12-25: отделение BF16 synthetic issue от прежней FP32 cross-CPU reproducibility проблемы; следующий этап — V3 Stage A без обучения

### 1. Важное уточнение границ вывода

- Успешный Run #3 из Section 327 закрывает только узкий практический вопрос: в одном sample реальной MaskablePPO FP32 policy evaluate_actions + backward на одном runner DEFAULT/AVX2/AVX-512 дали одинаковые outputs и gradients при идентичных весах.
- Это НЕ отменяет более ранние подтверждённые результаты Sections 276–310 о межCPU расхождениях FP32 PPO adaptation и отдельных ATen paths. В частности, Run #416 зафиксировал hardware-sensitive Reptile Task2 adaptation и не прошёл acceptance gate; Run #420 подтвердил точную повторяемость внутри runner, но разные policy states между CPU groups; Runs #434/#435 и fixed-input Run #439 локализовали различия в FP32 forward/backward numeric path; Sections 296–309 исследовали Tanh, Ln, softmax/log-softmax, backward reduction и thread-count effects.
- BF16 FMA/no-FMA divergence Sections 322–324 — отдельное явление. Оно не подтверждено в текущем FP32 MaskablePPO sample и не должно использоваться как объяснение прежней FP32 hardware sensitivity.
- Следовательно, нельзя заявлять, что полная cross-CPU determinism проблема NEURO CORE решена. Её статус остаётся documented/hardware-sensitive. Но это не повод продолжать бесконечный kernel audit или менять PyTorch без конкретного агентского blocker.

### 2. Практическая политика для оставшейся FP32 hardware sensitivity

- Сохранить подтверждённую базовую модель и исходные checkpoints без изменений; не продвигать Reptile, acceptance gate Run #416 не менять.
- Для будущих adaptation/training comparisons фиксировать полный runtime fingerprint и сравнивать результаты внутри одинаковой CPU/runtime группы. Не объединять разные CPU execution paths в один aggregate без отдельной стратификации.
- Не вводить глобальный no-FMA или другие новые low-level overrides по мотивам BF16 synthetic probes. Не продолжать полный низкоуровневый аудит, пока не появится конкретный reproducible regression в текущей работе агента.
- Run #3 оставить как узкий smoke evidence, а не как замену fixed-input batch/optimizer-update audits из Sections 288–310.

### 3. Возврат к развитию автономного агента — Stage A

- По Section 276 novel-parameter adaptation Protocol v4 benchmark завершён и интерпретирован: corrected Run #416 не прошёл заранее заданный acceptance gate; DAgger round3 остаётся frozen reference, Reptile checkpoint не продвигается.
- По OPEN_WORLD_WORLD_MODEL_ROADMAP.md следующий архитектурный этап — Stage A: отдельный V3 prototype с object-centric entity schema, generic interaction/action API, hidden simulator-only properties, deterministic seeded worlds, replayable event logs и leakage tests.
- Начать Stage A без обучения большой policy: сначала контракт сущностей/наблюдений/действий, тесты, доказывающие отсутствие утечки скрытых свойств в observations/rewards/action masks/helper metadata, и подтверждение, что V2 и его поведение не изменились.
- V3 держать в новых отдельных файлах/модулях и отдельной версии environment; V2, текущие checkpoints, Main, Production и browser simulation остаются immutable. После прохождения интерфейсных/leakage tests можно добавлять один unknown mechanic; только затем — world-model prediction и active exploration.
- Это позволяет продолжить основную цель NEURO CORE, не выдавая unresolved FP32 hardware sensitivity за решённую и не блокируя архитектурную работу из-за BF16 synthetic edge cases.

### 4. Следующий шаг

- Следующая рабочая задача: read-only inventory текущего environment V2 API/tests и подготовка минимального V3 Stage A contract/schema с точными acceptance tests; после этого — отдельный implementation commit на feature/core-evolution. Не запускать training/PPO/Reptile sweep на этом этапе.
- Сохранять два журнала: сначала оперативный Part 2, затем synchronised full recovery archive; добавлять только подтверждённые факты и явные решения.

---

## Section 329 — 2026-12-25: V3 Stage A contract skeleton added; V2 remains untouched; CI validation pending

### 1. Read-only inventory of V2

- Reviewed environment.py, environment_v2.py and test_environment_v2.py before adding a separate prototype.
- V1 exposes a fixed 17-dimensional observation; V2 extends it to 25 float32 values, keeps a fixed 10-action space and inherits V1 transition/reward implementation. V2 includes explicit action masks and affordance flags.
- Existing V2 tests cover observation shape/dtype/bounds, translation invariance, nearest edible plant selection, affordance/action-mask consistency, no absolute-coordinate channels, reward reconciliation and V1/V2 transition preservation.
- No existing V3 object-centric world prototype or Stage A contract module was found in the repository tree. V2 is therefore retained as the immutable behavioral baseline.

### 2. New isolated Stage A contract files

- Added experiments/embodied-agent/v3_stage_a_contract.py, commit 8b51e24f88deb519b6b3c811960ca9d9da88d298578b3181b69ffa4a1e3a2666.
- Contract types: SimulatorEntity (trusted hidden simulator properties), ObservedEntity (explicit visible projection only), EntityRelation, WorldObservation with schema version and state version, GenericAction (move/inspect/interact/wait), ReplayEvent and canonical observation hashing.
- Unknown type tokens and parameterized generic interactions are supported without a hardcoded action for each future object type. Observations/replay use explicit field-by-field serializers; hidden/private fields are rejected from public maps, and hidden/visible attribute name collisions are rejected.
- Added deterministic seeded fixture builder for schema tests; it is a contract fixture, not a complete world simulator and not a trained agent.
- Added experiments/embodied-agent/test_v3_stage_a_contract.py, commit 0ebd7deb62f5cfbd9ce14a92423d9d558935fe9521c2b8741d435216999967b9. Tests cover hidden-property leakage, public schema shape/version, unknown type tokens, generic interaction tokens, action validation/preconditions, private-field rejection, relation integrity, state-version checks, seeded fixture reproducibility and replay event serialization.
- Tightened reserved-key validation to reject hidden_/true_/internal_/simulator_ prefixes in commit 0cdec0d08bdb2980e513de6ce9aa0be72ea222869ffb5de3df76fa831b883a22.
- Updated .github/workflows/embodied-agent.yml to compile the new module and run the V3 contract tests as part of Environment tests, commit 07d5080824bd9d032dea2548165fc57a2b382948c1311c141f251a7fce5575b8.

### 3. CI status at time of record

- Latest validation-triggering commit: 0cdec0d08bdb2980e513de6ce9aa0be72ea222869ffb5de3df76fa831b883a22.
- Main Embodied Agent Run #535, GitHub Actions ID 51776855543: Environment tests job 160066906693 was in_progress when this section was written. No SUCCESS/FAILURE or test result is claimed yet.
- Earlier push-triggered runs #532–#534 were created on intermediate commits while files/workflow were being added. They are not substitutes for the latest Run #535 against the corrected final contract.
- ATen CPU Kernel Audit Run #211 was queued for the same push but has no matching audit marker; it is not part of V3 Stage A validation.

### 4. Safeguards and scope

- No V2 environment code, reward, action space, policy, training recipe, source checkpoint or recovery checkpoint was modified.
- No PPO/Reptile/DAgger training, optimizer step, environment training rollout or checkpoint promotion was performed for Stage A.
- Main, Production and browser simulation remain untouched. All new code is isolated under experiments/embodied-agent on feature/core-evolution.
- This is only the Stage A contract skeleton. A complete V3 Gymnasium environment, simulator transition rules, action executor and end-to-end replay are not yet implemented.
- Next step: wait for latest Run #535; inspect unit-test and Gymnasium-checker results; fix any issues before implementing V3 world transitions. Do not start policy training until the interface and hidden-property leakage gates pass.

---

## Section 330 — 2026-12-25: V3 Stage A contract CI passed; 69 tests and Gymnasium environment checks successful

### 1. Final validation run

- Main Embodied Agent Run #535, GitHub Actions ID 51776855543, head commit 0cdec0d08bdb2980e513de6ce9aa0be72ea222869ffb5de3df76fa831b883a22, conclusion SUCCESS.
- Environment tests job ID 160066906693 завершился SUCCESS. Все шаги job прошли: dependency install, unit tests, py_compile, serverless self-repair write guard, Gymnasium environment checker.
- Unit test suite: 69 tests ran in 6.644 seconds; result OK. Это включает полный существующий V1/V2/transfer/PPO helper regression suite и 12 новых V3 Stage A contract tests.
- Compile check прошёл для v3_stage_a_contract.py, environment.py, environment_v2.py и перечисленных PPO/DAgger/Reptile diagnostic/training scripts.
- Gymnasium checker вывел GYMNASIUM_ENVIRONMENT_CHECK_PASSED_FOR_DEFAULT_META_AND_HELD_OUT_TASKS.
- Run #535 был validation-only: conditional PPO training/adaptation jobs не запускались. Не считать его новым training или policy benchmark.

### 2. Что подтверждено

- Hidden simulator properties не попадают в публичный observation serializer и replay outcome; reserved private keys/prefixes и visible/hidden name collisions отклоняются.
- Unknown type tokens и generic parameterized interaction tokens проходят контракт без добавления отдельного action type для каждого нового объекта.
- Проверены relation target integrity, action preconditions, state-version matching, deterministic fixture generation, canonical serialization и replay event hashing.
- Все существующие V1/V2 tests также прошли в том же 69-test suite; это regression evidence, что текущий V2 contract не был сломан добавлением изолированного V3 schema module.

### 3. Ограничения результата

- Это подтверждает только schema/contract skeleton и тесты. Полноценный V3 Gymnasium world, simulator transition rules, generic action executor, event replay engine и unknown-mechanic experiment ещё не реализованы.
- Ни одной новой policy не обучали; ни один checkpoint не загружали, не меняли и не продвигали. Main, Production и browser simulation не менялись.
- Следующий этап: реализовать минимальный isolated V3 world state + deterministic seeded reset + observation projection + versioned action executor/replay, используя текущий контракт. Сначала unit tests и hidden-state leakage tests; policy training — только после их прохождения.

---

## Section 331 — 2026-12-25: V3 Stage A deterministic world executor, seeded fixtures and replay verified

### 1. Stage A implementation

- Added experiments/embodied-agent/v3_stage_a_world.py. It is an isolated V3 prototype; V1/V2 and browser simulation are not imported for state transitions or modified.
- The world executor supports versioned move/inspect/interact/wait actions, grid-boundary checks, nearby-target preconditions, affordance-based interaction legality, public observation projection and measured public outcomes.
- Generic interactions accept parameterized scalar inputs while keeping a generic action type; new mechanic affordances do not require a new action enum per object.
- Added deterministic from_seed fixture construction (currently 32×32 contract fixture worlds), event-log recording, canonical pre-action observation hashes, replay() and verify_replay().
- Replay outcomes support nested JSON-compatible public data. Recursive validation rejects reserved hidden_/true_/internal_/simulator_ keys at any depth. SimulatorEntity.hidden_properties and true_type remain simulator-only and are not serialized into observations, snapshots or replay logs.
- Added/expanded test_v3_stage_a_world.py and test_v3_stage_a_contract.py for visible/hidden separation, nested private-field rejection, movement and stale-action rejection, inspection, parameterized generic interactions, illegal affordances, deterministic seeded worlds and replay equivalence.

### 2. CI findings and verified result

- Intermediate Embodied Agent Run #539 (ID 51777978397) failed in 2 world tests because ReplayEvent initially restricted measured_outcome to scalar values while inspection correctly returned a nested visible_attributes mapping. This was a real test failure, not hidden-state leakage.
- Fixed the boundary by adding recursive JSON-value validation for measured outcomes, preserving scalar-only validation for observation/agent attribute maps and rejecting reserved private keys recursively.
- Embodied Agent Run #540 (ID 51778011000) SUCCESS: 78 tests, compile checks, self-repair write guard and Gymnasium checker passed.
- Embodied Agent Run #542 (ID 51778125542) SUCCESS: replay verification test passed; 78 tests; Gymnasium checker passed.
- Embodied Agent Run #543 (ID 51778219327) SUCCESS: nested hidden-key rejection test passed; 78 tests.
- Embodied Agent Run #545 (ID 51778264961) SUCCESS: deterministic seeded-world factory test passed; 79 tests; compile, write-guard and Gymnasium checks passed.
- Final parameterized-interaction validation: Embodied Agent Run #547 (ID 51778355463), head commit 6b5c51d4301d508047179aee6cd156b08835d9e3d816411265c1f023b1b75f6c, SUCCESS. 79 tests passed; compile checks, self-repair write guard and Gymnasium checker passed.
- Run #547 conditional PPO/training/benchmark jobs were all SKIPPED. No training, optimizer steps, environment training rollouts or checkpoint changes occurred.

### 3. Stage A completion boundary

- Verified: object-centric observation contract, simulator/observation separation, generic versioned actions, affordance/precondition checks, deterministic seeded contract worlds, public event logs, nested-safe serialization and deterministic replay verification.
- Not yet implemented: full ecology/resource dynamics, hidden-mechanic transition rules, unknown-mechanic experiment protocol, learned world model, active hypothesis selection, V3 policy or training. Do not describe the current prototype as an open-world agent yet.
- V2, V2 policies/checkpoints, Main, Production and browser simulation remain unchanged. All work remains on feature/core-evolution.

### 4. Next stage — Stage B

- Begin one isolated unknown-mechanic experiment, following OPEN_WORLD_WORLD_MODEL_ROADMAP.md: filterable resource with raw/processed outcomes and multiple hidden variants plus matched controls sharing the same visible appearance.
- Keep true effect and processing cost simulator-only. Agent-facing outcomes should expose only measured consequences; no labels or helper metadata may reveal the hidden rule.
- Define bounded experiments, explicit preconditions and survival/resource costs; test whether observations distinguish variants and whether the same visible object can yield different outcomes across control worlds.
- Keep this environment separate from V2 and the generic Stage A contract. First implement simulator and leakage/control tests; only after those pass add hypothesis-learning logic. Do not train PPO or promote checkpoints at this stage.

---

## Section 332 — 2026-12-25: Stage B unknown filter-mechanic simulator and matched controls passed CI

### 1. Stage A extension hooks

- Refactored experiments/embodied-agent/v3_stage_a_world.py with overridable _available_affordances() and _handle_interaction() hooks. Base Stage A behavior remains registration-only; subclasses can expose state-dependent public affordances and simulator-side outcomes without changing generic action types.
- Action legality now checks the current dynamic affordance set, so a previously available interaction is rejected once its preconditions/state no longer permit it.
- Replay constructs self.__class__ rather than hardcoding V3StageAWorld, allowing isolated derived environments to replay using their own deterministic interaction logic.

### 2. Stage B filter-mechanic prototype

- Added experiments/embodied-agent/v3_stage_b_filter_world.py. It models one unfamiliar filterable resource with simulator-only raw_effect, processed_effect and processing_cost.
- The agent sees an unclassified object with stable visible attributes and public affordances: sample_raw, process, sample_processed. Hidden effect values and hidden type labels are never emitted.
- Outcomes expose measured energy_delta/energy_after only. The bounded sequence allows at most one raw sample, one processing action and one processed sample; dynamic affordances remove consumed options and stale/repeated interactions are rejected.
- Multiple control variants can share the same world ID, entity ID, visible type token, visible attributes, location and initial agent state while differing in hidden effect/cost values. Tests confirm identical initial observations but different measured consequences.
- Added experiments/embodied-agent/test_v3_stage_b_filter_world.py: matched-control observation equality, raw/processed outcome measurement, processing cost measurement, bounded affordances, different hidden variants, hidden-state serialization checks, deterministic replay, hidden-parameter bounds and required-affordance validation.
- Updated .github/workflows/embodied-agent.yml to compile Stage B module and execute its tests in the existing validation job.

### 3. Verified results

- Final Stage A implementation validation: Embodied Agent Run #547, ID 51778355463, SUCCESS; 79 tests passed; compile, self-repair write guard and Gymnasium checker passed.
- Stage B validation: Embodied Agent Run #555, ID 51778842197, head commit ddd968591afbf5b9f84eed451a6e07126842dd6021a82775b57961df99d631e7, SUCCESS; 88 tests passed; compile, self-repair write guard and Gymnasium checker passed.
- Run #555 PPO, Reptile, DAgger, training and benchmark jobs were all SKIPPED. No optimizer steps, training rollouts or checkpoint writes occurred.

### 4. Honest capability boundary and next work

- Confirmed: isolated Stage A contract/executor, seeded test worlds, public event replay, generic parameterized interactions, hidden-property isolation and Stage B bounded unknown-mechanic simulator with matched controls.
- Not yet confirmed/implemented: an agent independently proposing hypotheses, choosing a discriminating experiment, predicting its outcome, updating calibrated beliefs, selecting the next experiment by information gain/resource cost, or transferring a discovered rule to held-out worlds. The current Stage B code is a testable simulator, not autonomous discovery.
- Next step: implement a small explicit hypothesis state and experiment planner over the Stage B action/outcome stream. Keep simulator truth inaccessible to the learner; compare predictions before actions with measured outcomes; evaluate on held-out hidden variants and matched visible controls. Begin with deterministic baseline inference/tests before training any policy.
- V2, V2 checkpoints, Main, Production and browser simulation remain unchanged. No promotion or integration performed.

---

## Section 333 — 2026-12-25: первый Bayesian hypothesis-and-experiment loop прошёл CI; out-of-model novelty останавливает эксперименты

### 1. Hypothesis model and planner

- Added experiments/embodied-agent/v3_stage_b_hypothesis.py. The learner receives only GenericAction, WorldObservation and measured public outcomes; it has no simulator/world reference and never reads hidden properties.
- MechanicHypothesis defines a finite explicit candidate set over raw effect, processed effect and processing cost. HypothesisBelief maintains a Bayesian posterior using measured energy_delta and a configurable measurement sigma.
- ExperimentPlanner ranks only currently legal interaction actions by expected information value minus expected downside. It evaluates the full raw→process→processed sequence so it preserves the raw sample when that sequence has higher total information value.
- Verified default sequence: sample_raw first (splits four hypotheses into two pairs), process second (unlocks processed sample), sample_processed third (distinguishes the remaining pair). For matching variants, posterior confidence exceeds 0.999 after the final measured outcome.
- Out-of-model detection compares the measured consequence with all current candidate predictions. If minimum prediction residual exceeds novelty_threshold, it flags novelty, leaves posterior weights unchanged and planner.choose() returns None. This avoids silently forcing an unfamiliar effect/cost into the nearest known hypothesis.

### 2. Validation

- Added experiments/embodied-agent/test_v3_stage_b_hypothesis.py: 8 tests for information scoring, raw-first sequence, posterior narrowing, matched visible controls, processing as an information-enabling step, current-action legality, invalid evidence, duplicate hypotheses and held-out novelty stop.
- Embodied Agent Run #559 (ID 51779262856), SUCCESS: 96 tests, compile checks, self-repair write guard and Gymnasium checker passed for the initial Bayesian planner.
- Added novelty detection and two held-out tests: unfamiliar raw effect and unfamiliar processing cost must be flagged; the posterior must remain unchanged and the planner must stop.
- Final Embodied Agent Run #561 (ID 51779463379), head commit 6b43f6b888d813d71404ff67ac8dc0f8e1c14f62d6387f136dd4f47bb0575ff0, SUCCESS. 98 tests passed; compile checks, self-repair write guard and Gymnasium checker passed.
- Run #561 PPO, Reptile, DAgger, training and benchmark jobs were SKIPPED. No training rollouts, optimizer steps or checkpoint changes occurred.

### 3. Honest capability boundary

- Verified: a deterministic, finite-hypothesis Bayesian baseline can choose a bounded discriminating experiment sequence, update beliefs from measured outcomes, identify the included H1/H3 variants and stop safely on tested out-of-model outcomes.
- Not verified: arbitrary hypothesis generation, general causal rule induction, noisy/stochastic calibration, learned world-model prediction, multi-step planning beyond the fixed experiment template, transfer to held-out mechanic combinations, or autonomous neural-policy learning.
- This is the first tested research loop for discovery, not yet the final NEURO CORE cognitive architecture or language model.

### 4. Next step

- Expand the baseline into a held-out evaluation harness: use hidden variants absent from the learner's candidate set, multiple independent seeds and controlled measurement noise. Measure novelty detection, posterior calibration, experiment information gained, energy cost and safe-stop behavior.
- Then introduce a learned predictive model that predicts outcomes before action and updates from prediction error, while retaining the deterministic Bayesian baseline as a control. Do not start PPO training until the held-out protocol and acceptance thresholds are defined.
- Continue on feature/core-evolution only. V2, checkpoints, Main, Production and browser simulation remain unchanged.

---

## Section 334 — 2026-12-25: held-out noisy evaluation and posterior calibration gates passed

### 1. Evaluation harness

- Added experiments/embodied-agent/v3_stage_b_eval.py. The evaluator owns scenario truth, but the learner receives only public observations, generic actions and noisy measured energy outcomes. Evaluation reports omit raw_effect, processed_effect, processing_cost and true_type.
- Evaluation suite contains 4 known hypotheses × 3 independent seeds plus 2 held-out hidden variants × 3 seeds = 18 trials.
- Controlled Gaussian measurement noise uses standard deviation 0.005. Per-trial metrics include action sequence, experiment count, novelty/stop state, posterior confidence/entropy, information gain, prediction error, actual energy cost and final energy.
- Aggregate metrics include known-hypothesis accuracy, multiclass Brier score, posterior confidence, held-out novelty recall, safe-stop rate, mean information gain, prediction error, energy cost and experiment count.

### 2. Acceptance gates and result

- Known-hypothesis accuracy: 1.0 across the 12 known-variant trials.
- Mean known Brier score: <0.001; mean known posterior confidence: >0.999.
- Held-out novelty recall: 1.0 across the 6 held-out trials; unfamiliar raw effect was rejected after the first experiment, and unfamiliar processed effect after the processed sample.
- Safe-stop rate: 1.0. No held-out outcome was silently forced into a known candidate hypothesis.
- Embodied Agent Run #566 (ID 51779857027) SUCCESS: 105 tests; initial noisy held-out evaluation passed.
- Calibration gate final validation: Embodied Agent Run #568 (ID 51780061960), head commit 70fa29fec7f9aa732827464333bfaa70eca81c7250bb260ad1b89d1cfcff02d2, SUCCESS. 105 tests passed; compile checks, self-repair write guard and Gymnasium checker passed.
- Run #568 PPO/training/benchmark jobs were SKIPPED. No training rollouts, optimizer steps or checkpoint changes occurred.

### 3. Interpretation and limits

- The finite Bayesian baseline is now evaluated under controlled observation noise and held-out parameter variants. It distinguishes the four included candidate rules, detects the two tested out-of-set variants and halts safely.
- This does not establish general novelty detection, calibrated probabilities for arbitrary worlds, causal rule induction, or transfer to a new mechanic family. The evaluation uses two held-out variants and a small fixed noise level.
- The learner remains a deterministic Bayesian hypothesis engine, not a neural world model, autonomous language model or trained policy.

### 4. Next stage

- Move to Stage C by building a compact predictive transition model that predicts measured outcomes and next observable state before actions, carries explicit uncertainty, and updates from prediction error.
- Keep the Bayesian baseline as a control. Evaluate one-step and multi-step prediction on unseen hidden variants, noise levels and independent seeds; report calibration, prediction error and energy/survival cost. Do not start PPO training until the predictor beats the baseline on held-out acceptance gates.
- Preserve V2, checkpoints, Main, Production and browser simulation. Continue all prototype work on feature/core-evolution.

---

## Section 335 — 2026-12-25: Stage C online one-step transition predictor and structural novelty detection passed CI

### 1. Initial predictive transition model

- Added experiments/embodied-agent/v3_stage_c_transition_model.py. OnlineTransitionModel predicts before acting: measured energy delta, next energy, next public affordance set and next state version.
- Numeric outcomes are modeled by per-action/per-visible-entity running statistics (Welford updates) with explicit prior uncertainty and a non-zero uncertainty floor. Public affordance transitions are tracked separately and conditioned on action token, visible entity signature and current affordances.
- After an action, update() compares predicted and measured energy delta, reports prediction error and normalized surprise, updates outcome statistics and learns the next public affordance set.
- Novelty is detected both from sufficiently large numeric prediction surprise and from a mismatch between predicted and observed public affordances. Hidden simulator properties are never part of the model input or model summary.

### 2. Tests and CI

- Added experiments/embodied-agent/test_v3_stage_c_transition_model.py. Tests cover prior uncertainty, repeated-context outcome prediction, next-affordance prediction, unseen hidden-variant surprise, structural affordance novelty, prediction/affordance errors, hidden-field isolation, illegal action rejection and state-version checks.
- Embodied Agent Run #573 (ID 51780517669) SUCCESS: 112 tests; initial predictor baseline and validation passed.
- Structural novelty extension initially caused Runs #575/#576 to fail with UnboundLocalError because the novelty counter was checked before the combined numeric/structural novelty flag was assigned. The counter update was moved after flag computation.
- Final Embodied Agent Run #577 (ID 51780918062), head commit 52fc6b470fe902d52b67473eb49ffabb11dd2f55f06a03e7ceba52337829dee4, SUCCESS: 113 tests passed; compile checks, self-repair write guard and Gymnasium checker passed.
- Run #577 PPO/training/benchmark jobs were SKIPPED. No training rollouts, optimizer steps or checkpoint changes occurred.

### 3. Interpretation and limits

- Verified: the first online one-step predictor can forecast a measured scalar consequence and a public affordance transition, update from prediction error, represent uncertainty and flag numeric or structural surprise.
- This remains a statistical per-visible-context baseline. It is not a neural world model, does not yet predict arbitrary multi-step world dynamics, and has not been evaluated against the Bayesian baseline on a held-out transition benchmark.
- The prior/floor and surprise thresholds are initial engineering defaults; they require calibration across more seeds, noise levels and mechanic families.

### 4. Next step

- Build a held-out Stage C evaluation harness: train the empirical predictor on selected known variants, evaluate one-step energy/affordance predictions on held-out variants and seeds, and measure absolute error, uncertainty coverage, surprise recall, structural-transition accuracy and energy cost.
- Compare against a simple prior-only predictor and the Stage B Bayesian hypothesis baseline. Require improvement or a clearly justified uncertainty advantage before adding a neural predictor or multi-step rollout model.
- Continue on feature/core-evolution only. V2, checkpoints, Main, Production and browser simulation remain unchanged.

---

## Section 336 — 2026-12-25: Stage C held-out one-step transition evaluation passed

### 1. Evaluation design

- Added experiments/embodied-agent/v3_stage_c_eval.py. The empirical transition model is trained online on two known variants (H1/H2), then evaluated on H1/H2, two shifted variants (H3/H4) and two moderate held-out variants.
- Evaluation uses 3 independent seeds per scenario (18 trials total) and controlled Gaussian measurement noise with standard deviation 0.005.
- Before each action, the model predicts energy delta/uncertainty and next public affordances; after action, the harness compares noisy measured outcome and observed affordance transition. Held-out trial outputs omit hidden simulator parameters.
- Metrics include pooled 95% prediction-interval coverage, absolute prediction error, affordance accuracy, novelty recall, false-positive rate, safe-stop rate, energy cost and experiment count.

### 2. Verified results

- Strong shifted variants H3/H4: novelty detected at the first raw sample in all 6 trials; no follow-up experiments were executed after the surprise.
- Known plus moderate held-out variants: false-positive rate 0.0. Moderate shifts remained within the model's wider uncertainty interval and were not incorrectly labeled as strong novelty.
- Safe-stop rate: 1.0; public affordance transition accuracy: 1.0.
- Pooled prediction-interval coverage: 36/42 = 0.857. Coverage is pooled over individual predictions, not averaged equally by episode.
- Embodied Agent Run #583 (ID 51781559960), head commit eb230f23d7b27a4ce6964fc18d2d99fbdc73b07a9f9ead54b09f9853a009aac3, SUCCESS. 119 tests passed; compile checks, self-repair write guard and Gymnasium checker passed.
- Run #583 PPO/training/benchmark jobs were SKIPPED. No policy training, optimizer steps or checkpoint changes occurred.

### 3. Evaluation corrections and limits

- Run #582 initially failed because prediction-interval coverage was averaged equally per trial. That underweighted longer episodes and yielded 0.667. The evaluator now pools individual interval hits/counts; Run #583 passed with 0.857 coverage.
- This is still a small synthetic benchmark: two training variants, two strong shifted variants, two moderate held-out variants and one controlled noise level. It does not establish broad world-model generalization.
- The online predictor is empirical and one-step. It is not a neural model and does not yet predict multi-step world trajectories, arbitrary object interactions or delayed causal effects.

### 4. Next step

- Compare the Stage C predictor against the Stage B Bayesian hypothesis model and a prior-only baseline on the same held-out scenarios. Measure which model gives better error/calibration/novelty trade-offs at equal interaction cost.
- Then extend to multi-step prediction and delayed outcomes while preserving explicit uncertainty and replayability. Only after a stable held-out advantage should a compact learned/neural predictor be considered.
- Keep all work on feature/core-evolution. V2, checkpoints, Main, Production and browser simulation remain unchanged.

---

# E. Как формировался архив и как его продолжать

## E1. Исходная сборка (Runs #1–#360); оперативная Part 2 snapshot synchronised through Section 337

1. За основу взят полный исходный журнал непрерывности проекта; его исторические разделы включены в архив без сокращения. Архивный commit исходной сборки: ab78ea7e658ca587f9ef7f82dc62587b888c53a09ed8551c0974d1729fb63888.
2. Отдельно создан паспорт восстановления GitHub Actions Runs #1–#360: учтены статусы runs/jobs, различия success/failure/cancelled/skipped, связи run → job → artifact, ключевые конфигурации, seeds, метрики, ошибки, исправления и выводы.
3. В рамках того аудита скачано130 доступных ZIP artifacts; все130 прошли ZIP integrity test; из них извлечено и разобрано447 JSON-файлов. Содержательные training/diagnostic/failure logs были проверены. Бинарные checkpoint weights не трактовались как текст: использовались структура ZIP, SHA-256, загрузка checkpoint и fixed-state/model audits.
4. Повторяющиеся setup logs не переписывались построчно, если не содержали диагностически важной информации. Отсутствующие job-line logs не реконструировались и не выдумывались.
5. В архив включены словарь используемых методов (PPO, MaskablePPO, BC, DAgger, Reptile, transfer, fixed-state audit, reward shaping, paired evaluation, acceptance gate), ключевые подтверждённые выводы и инструкция восстановления в новом чате.

## E2. Что обязательно переносить в каждую новую запись

- Дата и последовательный Section; точный Run number, GitHub Actions Run ID, head commit SHA, workflow/job IDs и статусы.
- Гипотеза/цель эксперимента; baseline и контрольные варианты; метод обучения или read-only/inference-only статус.
- Конфигурация среды и модели, версии библиотек/runtime, hardware/CPU, determinism/MKLDNN/thread flags.
- Training/evaluation seeds, held-out tasks, adaptation budgets, planned и actual interactions/optimizer steps, число эпизодов и способ агрегации.
- Artifact IDs, имена, размеры, GitHub digest и независимо пересчитанный SHA-256; ZIP integrity и JSON parse status.
- Checkpoint source mapping, state hashes, reload checks, absolute timesteps и фактическая разница adaptation steps.
- Сырые/агрегированные метрики, paired deltas, per-seed/per-task результаты, confidence/bootstrap intervals, failures и отрицательные результаты.
- Разделение инфраструктурных ошибок, ошибок валидатора, проблем воспроизводимости и собственно научного результата.
- Вывод с ограничениями, acceptance-gate status, факт promotion/integration или явное отсутствие такового, неизменённые защищённые ветки/системы и следующий проверяемый шаг.

## E3. Правила достоверности и обновления

1. Сначала обновлять оперативный журнал Part 2 после проверки результата; только затем создавать новый полный снимок Part 2 внутри этого единого архива.
2. Историю Runs #1–#360 и первоначальные Section не переписывать задним числом. Новые факты, уточнения и исправления добавлять новыми датированными Section, явно отмечая, какой более ранний предварительный результат уточняется.
3. Проверять artifact downloads по GitHub metadata, локальному SHA-256, ZIP integrity и JSON parsing. Не называть artifact проверенным, если проверка не выполнялась.
4. Различать workflow SUCCESS и научное подтверждение; фиксировать отрицательные результаты и проваленные acceptance gates так же подробно, как положительные.
5. Отменённые/superseded runs не классифицировать как научные неудачи; skipped jobs не считать проваленными; учитывать отдельно conclusion всего run и каждого существенного job.
6. Не утверждать, что бинарные веса полностью исследованы, если были проверены только ZIP/hash/load/state summaries. Не придумывать отсутствующие логи и конфигурации.
7. Для нового чата читать единый архив целиком, затем сверять актуальную часть 2 и GitHub branch/run/artifact state; архивный снимок может отставать от оперативного журнала.
8. Текущая рабочая ветка — feature/core-evolution; Main, Production и browser simulation защищены. Checkpoint promotion/integration требуют отдельного разрешения.

