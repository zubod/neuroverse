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



## Journal handoff — 2026-12-25

Part 2 is closed as the historical operational journal through Section 337. The active continuation journal is now [`NEURO_CORE_CHAT_CONTINUITY_LOG_PART_3_FROM_RUN_360.md`](NEURO_CORE_CHAT_CONTINUITY_LOG_PART_3_FROM_RUN_360.md). Part 3 begins at Section 330, the post-computation-investigation return to embodied-agent development, and carries the recovery instructions, project decisions, Sections 330–337 and the new Section 338. From this handoff onward, add all new operational entries to Part 3 only. Preserve Part 2 and the full recovery archive as historical sources.
