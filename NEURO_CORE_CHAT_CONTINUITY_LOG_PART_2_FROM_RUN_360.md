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
