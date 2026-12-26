# NEURO CORE — журнал непрерывности Part 3 (контрольная точка восстановления после исследования вычислений)

> **Назначение:** третий оперативный журнал непрерывного чата NEURO CORE. Он фиксирует продолжение проекта с момента завершения отдельного расследования численных различий BF16 CPU FMA / no-FMA и перехода обратно к развитию embodied agents и world-model. Это самостоятельная контрольная точка для быстрого восстановления логики в новом чате.
>
> **Имя предыдущего оперативного журнала:** `NEURO_CORE_CHAT_CONTINUITY_LOG_PART_2_FROM_RUN_360.md`.
> **Имя текущего журнала:** `NEURO_CORE_CHAT_CONTINUITY_LOG_PART_3_FROM_RUN_360.md`.
> **Рабочая ветка:** `feature/core-evolution` в репозитории `zubod/neuroverse`.
> **Язык журнала:** русский; имена файлов, классов, функций, метрик, веток, commit SHA и workflow IDs сохранять дословно.
> **Статус:** Part 3 — активный журнал для всех новых записей. Part 2 остаётся историческим источником до контрольной точки Section 337; не добавлять туда новые текущие записи. Единый recovery archive сохраняется отдельно и не заменяет оперативный журнал.

## 0. Контрольная точка и причина разделения журналов

Работа над численной проблемой вычислений была ограничена практическим расследованием различий BF16 CPU FMA vs no-FMA. Механизм численных расхождений был подтверждён, но практическая значимость для поведения/результатов агента не была доказана. Пользователь согласовал прекратить углублённое расследование этой темы и вернуться к развитию автономного агента. Не менять PyTorch kernels, глобальные CPU settings или аппаратно-зависимые вычислительные параметры ради продолжения старого расследования без отдельного основания и разрешения.

**Начало записей Part 3 — Section 330 от 2026-12-25:** V3 Stage A contract CI прошёл, затем последовательно выполнены Stage A (world executor/replay), Stage B (unknown-mechanic experiment + Bayesian hypothesis baseline), Stage C (online one-step transition model), held-out evaluation и matched predictor comparison. Таким образом, Part 3 начинает историю с момента, когда вычислительная проблема была закрыта как отдельная ветка исследования и работа вернулась к агентам.

## 1. Краткий паспорт проекта — обязательно восстановить перед продолжением

### 1.1 Цель NEURO CORE

NEURO CORE — автономный embodied agent, а не обычный чат-бот и не просто policy, максимизирующая reward. Агент должен:
- наблюдать мир через ограниченный публичный observation, не читая скрытые свойства симулятора;
- самостоятельно выбирать цели, задачи и действия в рамках среды;
- строить и сравнивать гипотезы о неизвестных объектах/механиках;
- безопасно выбирать эксперименты, предсказывать последствия до действия и сравнивать прогноз с измеренным результатом;
- обновлять модель мира по prediction error, распознавать novelty и uncertainty;
- переносить найденные правила и навыки на новые контексты;
- сохранять опыт и навыки между разными задачами/жизнями с корректным разделением личной памяти, reusable skills и наследуемых priors.

Это исследовательский проект. Нельзя называть текущий Stage A/B/C прототип готовым автономным агентом, сознанием или готовой языковой моделью.

### 1.2 Архитектурное решение о жизнях и lineage

Каждый персонаж/контролируемый организм — отдельная жизнь с собственной генетикой, опытом, навыками и возрастными стадиями. После смерти агент **не переносится в уже существующего потомка**. Он ожидает рождения нового потомка в одной из подходящих ветвей lineage и начинает управление только с новорождённым. Если доступно несколько новорождённых в разных подходящих ветвях, выбор делается по ранее согласованным критериям lineage/eligibility; нельзя смешивать личную память умершей жизни с личной памятью уже живущего потомка. Разделять:
- personal lifetime memory;
- reusable learned skills / world knowledge;
- inherited priors / lineage-level information.

### 1.3 Текущая техническая стадия

- Stage A: изолированный детерминированный world executor, public observation contract, generic actions, affordances, state versioning, replay.
- Stage B: unknown-mechanic filter world, bounded experiments, Bayesian finite-hypothesis learner, novelty detection, noisy held-out evaluation.
- Stage C: empirical online one-step transition model, uncertainty, numeric/structural novelty, held-out evaluation и matched controls.
- Stage C **не является neural world model и не является multi-step model**. Это статистическая модель одного шага по видимому контексту.
- Stage D (следующий логический этап): улучшить uncertainty calibration и robustness; расширить validation на noise levels, independent seeds и разные mechanic families; затем active exploration / hypothesis testing.
- Stage E: transfer, continual learning и lineage memory separation.

### 1.4 Защищённые границы и разрешения

Все новые исследования и код — только в `feature/core-evolution`.
Без отдельного явного разрешения запрещено:
- менять `main`, Production или live website;
- продвигать/перезаписывать V2, recovery или source checkpoints;
- менять browser simulation;
- запускать PPO/training/optimizer updates или менять checkpoints без обоснованного acceptance milestone и соответствующего разрешения;
- менять глобальные CPU settings или PyTorch kernels ради старого BF16/FMA исследования.

Пользователь разрешил обычные безопасные, обратимые изменения кода, read-only аудиты, тесты и небольшие изолированные эксперименты без отдельного согласования каждого шага. Продолжать автономно, не останавливаться на каждом промежуточном действии и не присылать подробные отчёты без необходимости. Не делать рискованных/необратимых действий. Сохранять резервные копии при изменениях с риском и фиксировать только проверенные результаты.

### 1.5 Правила научной достоверности

- GitHub Actions SUCCESS означает, что workflow/tests прошли; это не доказывает научную гипотезу.
- Skipped jobs — не провал. Отдельно проверять итог run и conclusion существенных jobs.
- Отделять инфраструктурную ошибку, ошибку теста/валидатора, воспроизводимость и собственно научный результат.
- Не выдавать подготовленный код или запущенный, но незавершённый workflow за проверенный результат.
- Для benchmark использовать matched scenarios, одинаковые seeds/noise/action budget, held-out variants и независимые повторения.
- Показывать MAE вместе с interval coverage и interval width; полное покрытие широким интервалом само по себе не означает хороший predictor.
- Фиксировать false positives, false negatives, safe-stop behavior, interaction count, energy/survival cost, affordance accuracy.
- Не делать вывод о значимом преимуществе по малой разнице без доверительных интервалов/достаточной выборки.
- Скрытые simulator truth/parameters не должны попадать в observation, learner input, replay или отчёт.
- Записывать отрицательные результаты, промежуточные ошибки и исправления; не переписывать историю задним числом.
- Перед существенной работой перечитать Part 3, актуальный roadmap и при необходимости единый recovery archive; проверить текущую ветку, HEAD, workflow и артефакты GitHub.
- В каждом новом чате восстановить: текущий active journal, roadmap, текущий branch/run status, последний проверенный commit и следующий конкретный шаг.

### 1.6 Источники и связанные файлы

- Активный журнал: `NEURO_CORE_CHAT_CONTINUITY_LOG_PART_3_FROM_RUN_360.md`.
- Исторический журнал: `NEURO_CORE_CHAT_CONTINUITY_LOG_PART_2_FROM_RUN_360.md` (до Section 337).
- Полный recovery archive: `NEURO_CORE_FULL_RECOVERY_ARCHIVE_RUNS_001-360.md` (исторический полный контекст Runs #1–#360 плюс более поздние восстановительные снимки; название файла историческое, фактическое содержимое расширено).
- Roadmap: `experiments/embodied-agent/OPEN_WORLD_WORLD_MODEL_ROADMAP.md`.
- Stage A/B/C implementation and tests live under `experiments/embodied-agent/`.
- Repository: `https://github.com/zubod/neuroverse`.
- Branch: `feature/core-evolution`.

### 1.7 Предыдущая численная проблема — что не делать заново без новых данных

BF16 CPU FMA/no-FMA numerical difference mechanism was confirmed. The practical impact on the agent's learning/outcomes was not established. The agreed decision was to stop deep numeric analysis and prioritize agent development. Do not restart a broad CPU-kernel investigation, do not claim the issue was proven harmless, and do not modify kernels/global settings. Reopen only if a reproducible agent-level regression directly implicates this difference.

---

## 2. История после вычислительной контрольной точки

Ниже без сокращения перенесены записи Sections 330–337 из Part 2. Это сохраняет фактическую последовательность работ и проверенные CI results. Новые записи после создания Part 3 добавляются только сюда.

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

## Section 338 — 2026-12-25: expanded Stage C noise robustness sweep passed CI

### 1. Expanded evaluation

- Expanded `evaluate_noise_sweep()` in `experiments/embodied-agent/v3_stage_c_comparison.py` to five measurement-noise levels: 0.0025, 0.005, 0.01, 0.02 and 0.04.
- Each noise level uses six scenario variants and five evaluation seeds (30 trials per method per noise level). Each trial has a maximum budget of three generic interactions.
- Compared prior-only, Bayesian H1/H2 and online transition predictors. The online model is separately trained on H1/H2 at each noise level; the Bayesian baseline retains fixed measurement sigma 0.01 and novelty threshold 0.025 rather than being retuned for each test level.
- Reports include pooled MAE, 95% interval coverage and mean interval width, novelty recall, false-positive rate, novelty decision accuracy, safe early stopping, public affordance accuracy, interaction count and energy cost. The evaluator report omits hidden simulator parameters.

### 2. Verified CI result

- Embodied Agent Run #596, GitHub Actions ID 51785321230, head commit `4104d9a9ebc39f526ede31f644d43962474a10cdaf0fe5ed7e917c5656943e0e`, SUCCESS.
- Environment tests job ID 160094026680 SUCCESS. 128 tests ran in 7.271 seconds; result OK. Python compile checks, serverless self-repair write guard and Gymnasium environment checker passed.
- All conditional PPO/training/benchmark jobs in Run #596 were SKIPPED. No training rollouts, optimizer steps, policy updates or checkpoint changes occurred.
- ATen CPU Kernel Audit Run #300 (ID 51785321140) was SKIPPED; this was not a new CPU-kernel experiment.

### 3. Verified noise-sweep results

Values below are for the Stage C `online_transition` model, 30 trials per noise level:

| Measurement noise std | Novelty recall | False-positive rate | 95% interval coverage | Mean absolute prediction error |
|---:|---:|---:|---:|---:|
| 0.0025 | 1.00 | 0.00 | 0.857 | 0.08078 |
| 0.005 | 1.00 | 0.00 | 0.857 | 0.08228 |
| 0.01 | 1.00 | 0.00 | 0.857 | 0.08528 |
| 0.02 | 0.60 | 0.00 | 0.872 | 0.09378 |
| 0.04 | 0.20 | 0.00 | 0.814 | 0.11025 |

- Online model public affordance accuracy was 1.0 at all five noise levels.
- At noise 0.02, safe early-stop rate on strong novel trials was 0.60; at noise 0.04 it was 0.20. No false positives were observed in the tested scenarios.
- Bayesian H1/H2 novelty recall remained 1.0 at every noise level, but false-positive rate rose from 0.50 at 0.0025/0.005 to 0.60 at 0.01, 0.85 at 0.02 and 1.00 at 0.04. Its 95% interval coverage fell from 0.75 at low noise to 0.31 at noise 0.04.
- Prior-only recall remained 0.0 at every level; it avoided false positives but did not detect the strong novel variants. Its broad prior interval gave coverage 1.0 through noise 0.02 and 0.978 at noise 0.04; this is not evidence of a useful predictive model.
- Online model's interval width increased from 0.4588 at noise 0.0025 to 0.5290 at noise 0.04, reflecting a cautious uncertainty range. At high noise the model still avoids false alarms, but misses more true novelty.

### 4. Interpretation and limits

- Stage C is robust on this synthetic mechanic family at noise std up to 0.01 under the tested protocol: it retained full novelty recall, zero false positives and 1.0 affordance accuracy.
- At higher noise the model degrades conservatively: recall falls to 0.60 at 0.02 and 0.20 at 0.04 while false-positive rate remains zero. This is a false-negative / under-detection problem, not an overconfident false-alarm problem.
- The Bayesian finite H1/H2 baseline becomes over-sensitive under mismatch between its fixed sigma/threshold and increased observation noise. This comparison does not prove Stage C is universally superior; it identifies a clear calibration weakness in the fixed Bayesian baseline under this noise sweep.
- The sweep still uses one synthetic mechanic family, six scenario variants, five seeds and fixed action sequence. It does not establish transfer to independent mechanic families, long-horizon prediction or real embodied environments. No statistical confidence intervals were calculated for recall/MAE differences.
- The online predictor remains empirical and one-step; no neural model, multi-step rollout model or autonomous language model has been trained.

### 5. Next step and acceptance gates

- Improve Stage C uncertainty calibration / noise awareness so high measurement noise does not suppress novelty detection excessively. Candidate approaches: estimate measurement noise from repeated residuals, separate aleatoric measurement noise from model uncertainty, and calibrate novelty thresholds using only training/validation data (never evaluation hidden truth).
- Add independent mechanic families and held-out combinations, with paired seeds and a small set of preregistered noise levels. Keep prior-only and Bayesian H1/H2 controls.
- Report per-family MAE, interval coverage and width, novelty precision/recall, false-stop cost, affordance accuracy, action count and energy cost. Use bootstrap/confidence intervals when comparing methods.
- Do not add multi-step rollout or neural model until uncertainty calibration and generalization are validated across independent mechanic families. Do not launch PPO training on the strength of this single-family synthetic sweep.
- Continue on `feature/core-evolution` only. Main, Production, V2, browser simulation and checkpoints remain unchanged.

---

## Section 339 — 2026-12-25: Part 3 created as the new recovery checkpoint and active journal

### 1. Journal handoff

- Created `NEURO_CORE_CHAT_CONTINUITY_LOG_PART_3_FROM_RUN_360.md` on `feature/core-evolution`; initial creation commit: `20ddca684b87af27a82a74c54efad0a6647ffd47d4b759176b65d3a4ab619507`.
- Part 3 begins at Section 330, immediately after the agreed stop point for the BF16 CPU FMA/no-FMA numerical investigation and the return to embodied-agent development. It contains the recovery passport, project architecture/lineage decisions, safety boundaries, scientific-recording rules, copied Sections 330–337 and new Section 338.
- Part 2 is now a historical journal closed through Section 337. Its handoff pointer was committed as `c53e08ad922ad9876212260ca71b8825a25ece09509b3c79bf7ad44949c2e7a2`.
- The full recovery archive now points to Part 3 as the active journal; pointer commit: `812b3f951d778fdf8f1fad7ebe44fb107bf783c735b9bf0a31c188cfe2e284fa`.
- The roadmap includes the verified Run #596 noise-sweep result and calibration follow-up; update commit: `2831fd26a91ec4f8e61911a486a2fd268d850f41a470ccc4e8c0439696be0594`.
- Verified that Part 3 contains Sections 330–339 and Section 338 includes the final expanded noise sweep; Part 2 and the archive contain the Part 3 handoff pointer.

### 2. Rule for future chats and future records

- At the start of a new chat, read Part 3 first, then consult the full recovery archive for older history, and verify current GitHub branch/HEAD, roadmap and latest workflow state.
- All new continuity records from this point forward go into Part 3 only. Do not append new operational entries to Part 2. Keep the full recovery archive as a historical consolidated recovery source; update its pointer/summary when needed, but do not confuse it with the active journal.
- Current code validation anchor: Embodied Agent Run #596, commit `4104d9a9ebc39f526ede31f644d43962474a10cdaf0fe5ed7e917c5656943e0e`, SUCCESS, 128 tests; PPO/training/benchmark jobs SKIPPED.
- Immediate next research task: improve Stage C measurement-noise estimation and uncertainty calibration (separate measurement/aleatoric noise from model uncertainty), then validate on independent mechanic families and held-out combinations. Keep the current prior-only, Bayesian H1/H2 and online transition predictors as controls. Do not start multi-step/neural world-model work or PPO training until independent-family acceptance gates pass.
- Scope remains `feature/core-evolution`; Main, Production, V2, browser simulation and checkpoints remain unchanged.

---



## Section 340 — 2026-12-25: восстановление логики в новом чате и сверка актуального состояния

### 1. Восстановление журналов и правил ведения

- В новом чате повторно найдены и прочитаны оба документа в репозитории `zubod/neuroverse`, ветка `feature/core-evolution`: активный `NEURO_CORE_CHAT_CONTINUITY_LOG_PART_3_FROM_RUN_360.md` и единый исторический `NEURO_CORE_FULL_RECOVERY_ARCHIVE_RUNS_001-360.md`.
- Подтверждено, что существует три оперативных журнала; Part 3 является единственным активным, Part 1 и Part 2 — исторические. Part 2 закрыт на Section 337. Новые оперативные записи в Part 1/2 не добавлять.
- Восстановленное правило: Part 3 — последовательная оперативная история; recovery archive — полный исторический источник/паспорт восстановления с указателем на активный Part 3. Не переписывать и не «исправлять задним числом» историю. Записывать только проверенные факты; подготовку/запуск/незавершённый workflow не выдавать за результат.
- Перед существенной работой перечитывать Part 3, при необходимости соответствующие части recovery archive и roadmap; проверять branch/HEAD, workflow conclusion, существенные jobs и artifacts. Успешный CI не означает, что PPO/training выполнялся; SKIPPED jobs не являются провалом.
- Сохранены прежние ограничения: все изменения только в `feature/core-evolution`; не менять `main`, Production, browser simulation, V2, исходные/recovery checkpoints и не выполнять training/optimizer updates или checkpoint promotion без отдельного основания и разрешения. Допускаются безопасные обратимые изменения, read-only аудиты и тесты. Не возобновлять глубокое BF16 CPU FMA/no-FMA расследование без воспроизводимой связи с регрессией агента.

### 2. Сверка Git и CI на момент восстановления

- Проверена ветка `feature/core-evolution`. Текущий HEAD на момент восстановления: `59d439d9f4b2ff2d6bc718087d9a918e34a0c07f5cdc6f4d17c8220ef18e8f55`, commit subject: `Record Part 3 journal handoff and recovery checkpoint`, timestamp 2026-12-25T12:45:38Z.
- Последний подтверждённый кодовый acceptance anchor остаётся Embodied Agent Run #596, GitHub Actions ID `51785321230`, commit `4104d9a9ebc39f526ede31f644d43962474a10cdaf0fe5ed7e917c5656943e0e`, SUCCESS: 128 tests; compile checks, serverless self-repair write guard и Gymnasium checker прошли. Все PPO/training/benchmark jobs SKIPPED; optimizer steps и checkpoint changes отсутствовали.
- После него Embodied Agent Run #597, GitHub Actions ID `51787113200`, commit `2831fd26a91ec4f8e61911a486a2fd268d850f41a470ccc4e8c0439696be0594`, SUCCESS. Environment tests job `160099705504` прошёл полностью: unit tests, compile checks, self-repair write guard и Gymnasium checker SUCCESS. Все условные PPO/training/benchmark jobs, включая явный PPO training job, SKIPPED. Run #597 не является новым обучающим экспериментом и не меняет acceptance anchor/метрики.
- Последний HEAD `59d439d...` — запись/контрольная точка журналов; push-triggered ATen CPU Kernel Audit Run #305 (ID `51787205839`) завершился SKIPPED. Это ожидаемо и не является неудачей научного эксперимента.
- Roadmap прочитан. Текущая исследовательская точка остаётся Stage C: улучшить оценку измерительного шума и калибровку неопределённости; отделить aleatoric/measurement noise от model uncertainty; затем проверить независимые mechanic families и held-out combinations.

### 3. Подтверждённая научная точка и следующий шаг

- Последний содержательный результат Stage C — Section 338 / Run #596: на одной синтетической mechanic family online one-step predictor сохранял novelty recall 1.0 при noise std 0.0025/0.005/0.01, затем recall снижался до 0.60 при 0.02 и 0.20 при 0.04; false-positive rate оставался 0, affordance accuracy — 1.0. Это указывает на консервативные false negatives при высоком measurement noise, а не на ложные тревоги.
- Обобщение на независимые mechanic families, long-horizon prediction или реальные embodied environments не доказано. Predictor остаётся эмпирической одношаговой моделью; neural/multi-step world model и автономная языковая модель не обучались.
- Следующий конкретный шаг: read-only/изолированно исследовать оценивание measurement noise по повторным residuals, разделение aleatoric и epistemic/model uncertainty и калибровку novelty threshold только на train/validation data. Затем добавить независимые mechanic families, paired seeds и held-out combinations с сохранением prior-only и Bayesian H1/H2 controls. PPO/training и multi-step/neural expansion не запускать до прохождения acceptance gates.
- Восстановление логики само по себе не изменяло код среды, модели, checkpoints, training recipe, Main, Production или browser simulation; training_performed=false, optimizer_steps_performed=0, checkpoint_modified=false.

### 4. Следующая точка продолжения

- Следующая запись Part 3: **Section 341**, только после нового проверенного результата.
- До начала эксперимента повторно проверить актуальный HEAD/workflow и текущие файлы Stage C. Не дублировать уже завершённый noise sweep; начать с узкого анализа noise estimation/calibration.


## Section 341 — 2026-12-25: read-only audit выявил смешение measurement noise и вариативности механики в Stage C

### 1. Проверенные исходники

- Прочитаны текущие `v3_stage_c_transition_model.py`, `v3_stage_c_eval.py`, `v3_stage_c_comparison.py`, `v3_stage_b_filter_world.py`, `v3_stage_b_hypothesis.py` и соответствующие Stage C tests на `feature/core-evolution`.
- Зафиксированные blob SHAs: transition model `a2299a364df58fb12ee1deda795927b630247eac74d4a7bb577b3b4c7ecbfb99`; eval `199e13792c9c021159ac35dd0e0e605bfbb7fde64bef7e6c8c6969e9bd5b2757`; comparison `e91cc1a638bbac4543d5958cd0b1ee6769fcf1de637f7c9013485621923102f0`; Stage B world `118a3529c78bf6bf47bef8420bec227cd64df39f2668b22237634f53566fec97`; Bayesian hypothesis model `c9f05461c4293896b5c30b1075b74be6b23da966d127b1932eeffd44cbdd6a6d`.

### 2. Source-level findings

- `OnlineTransitionModel` хранит один Welford `_RunningStats` на ключ `(action_token, visible_signature)`. В `predict()` uncertainty задаётся как `max(uncertainty_floor, sample_std)`; отдельные компоненты measurement/aleatoric variance и model/epistemic uncertainty отсутствуют.
- `_train_model()` последовательно обучает один и тот же model на H1 и H2, добавляя Gaussian measurement noise к каждому outcome. Обе скрытые механики имеют одинаковый публичный type token и visible attributes, поэтому результаты объединяются в одну статистику.
- Для `sample_processed` H1 и H2 имеют разные истинные эффекты (+0.20 и −0.20). Следовательно, pooled sample_std для этого видимого контекста включает как минимум два источника вариативности: различие скрытых mechanic outcomes и добавленный measurement noise. Его нельзя интерпретировать как оценку одного только sensor/measurement noise.
- Для `sample_raw` и `process` значения H1/H2 совпадают в текущем train set; разброс там в основном связан с injected noise и численной/контекстной вариативностью. Это не даёт общей декомпозиции для всех действий.
- `evaluate_noise_sweep()` обучает online model отдельно на каждом noise level и оценивает на том же noise level. Это проверяет matched-noise robustness, но само по себе не проверяет перенос оценки шума с одного уровня на другой или online adaptation к изменившемуся шуму.
- Novelty decision использует `abs(error) / energy_uncertainty` и абсолютный порог. Поэтому смешение источников variance непосредственно влияет на чувствительность novelty detector; особенно для действий, у которых train mechanics расходятся.
- Эти выводы — read-only анализ исходного кода, не новый численный benchmark и не доказательство конкретной будущей калибровочной схемы.

### 3. Следующий узкий эксперимент

- Сначала создать изолированный synthetic calibration probe, где одна и та же underlying transition сопровождается несколькими независимыми noisy sensor readings без повторного world action. Это даёт контролируемую оценку within-transition measurement variance, не смешивая её с различиями скрытых mechanic variants.
- Отдельно оценить between-transition / between-mechanic residual variance после вычитания оценённой measurement component; сравнить с текущим pooled Welford sample_std.
- Проверить режимы: constant noise, noise shift после обучения, разные noise levels и скрытые H1/H2 differences при одинаковом public signature. Не передавать hidden labels/true values learner-у; использовать их только в evaluator для раздельной разметки контрольных групп.
- Сравнить calibration, interval coverage/width, novelty recall/false positives и false-stop cost с текущим baseline при равном interaction budget. Сохранить prior-only и Bayesian H1/H2 controls.
- Не менять текущую Stage C модель до прохождения probe tests; не запускать PPO/training/optimizer и не продвигать checkpoints.

### 4. Safeguards и статус

- Аудит только read-only. Код, tests, environment, training recipe, checkpoints, Main, Production и browser simulation не менялись.
- Training/optimizer/environment steps не выполнялись; checkpoint_modified=false.
- Следующая точка: **Section 342** — только после реализации изолированного calibration probe и проверки его тестами/CI.


## Section 342 — 2026-12-25: isolated variance decomposition and matched Stage C comparison

### 1. Реализация и границы эксперимента

- Добавлены изолированные файлы v3_stage_c_calibration_probe.py и test_v3_stage_c_calibration_probe.py. Оценщик разделяет within-transition measurement variance по повторным независимым sensor readings и between-transition variance по групповым средним с поправкой на measurement component; отдельно сохраняет pooled Welford variance для сравнения.
- Synthetic evaluator использует H1/H2 с одинаковым public signature и различающимися истинными sample_processed effects. В каждом noise sweep — 40 переходов на механику (80 групп всего), 12 sensor readings на один уже совершённый переход. Повторных world actions нет; скрытые метки и truth остаются evaluator-only и не передаются estimate_variance_components().
- Проверены noise std 0.005 и 0.02, а также отдельный shift measurement noise 0.005 → 0.02. Probe явно сообщает hidden_mechanic_labels_used_by_estimator=false, world_actions_repeated_for_sensor_replicates=false, predictor_modified=false, training_performed=false, optimizer_steps=0, checkpoint_modified=false.
- В v3_stage_c_comparison.py добавлен evaluator-only decomposed_online_transition: модель получает средние повторных измерений, а её uncertainty заменяется на sqrt(measurement_variance + between_transition_variance) с сохранением uncertainty floor. Существующий production OnlineTransitionModel не менялся. Сравнение включает prior-only, Bayesian H1/H2, исходный online transition и decomposed online transition на одинаковых шести сценариях, пяти seeds и лимите трёх interactions (30 trials на predictor/noise level).
- В обоих comparison reports добавлены mean_false_stop_interaction_cost и total_false_stop_interaction_cost. Единица — потерянные оставшиеся interaction slots при ошибочной остановке на known/non-novel scenario; это не энергетическая цена и не оценка долгосрочной полезности.

### 2. Подтверждённые результаты variance probe

- Финальный CI Run #608 (ID 51794150395, commit 44fbbb4a8e5ba54804461ce856c9f31f78f4661de9c8bd3bd8f59ac76921bb3f) SUCCESS; Environment tests job 160122156600 прошёл все шаги.
- При noise std 0.005 оценка measurement std = 0.0050403, between-transition std = 0.201295, pooled std = 0.200201, decomposed predictive std = 0.201358.
- При noise std 0.02 measurement std = 0.0199668, between-transition std = 0.202409, pooled std = 0.202233, decomposed predictive std = 0.203392.
- В отдельном noise shift probe измерительная компонента изменилась с 0.005139 (истинное 0.005) до 0.020121 (истинное 0.02), в то время как between-transition std оставался около 0.201–0.202. Это показывает recovery measurement component в данном synthetic design, но не доказывает online adaptation novelty policy к изменившемуся шуму.
- Pooled и decomposed 95% intervals оба покрыли 100% held-out readings в данном симметричном H1/H2 mixture; decomposed widths были около 0.788 против pooled около 0.784. Это широкие консервативные интервалы; probe доказывает разделение компонентов, но не улучшение interval sharpness/coverage.

### 3. Matched comparison: decomposed uncertainty vs current Stage C

- При noise std 0.005: decomposed online — novelty recall 1.0, false-positive rate 0, interval coverage 0.857, mean 95% width 0.4551, MAE 0.08159, false-stop cost 0; исходный online — те же recall/FPR/coverage, width 0.4607, MAE 0.08234, false-stop cost 0.
- При noise std 0.02: decomposed online — recall 1.0 против 0.60 у исходного online; FPR 0 у обоих; coverage 0.857 против 0.872; width 0.4510 против 0.4938; MAE 0.08809 против 0.09378; среднее число interactions 2.333 против 2.600; false-stop cost 0 у обоих.
- При noise std 0.04: decomposed online — recall 0.80 против 0.20 у исходного online; FPR 0 у обоих; coverage 0.851 против 0.814; width 0.4576 против 0.5290; MAE 0.09929 против 0.11025; mean interactions 2.467 против 2.867; false-stop cost 0 у обоих.
- В этом benchmark decomposed variant сохранил нулевой false-positive rate и уменьшил under-detection при noise 0.02/0.04, одновременно показав более узкие intervals и меньший MAE. Это promising evaluator-only result, не доказательство generalization или статистической значимости.
- Bayesian H1/H2 сохранял recall 1.0, но его false-positive rate возрастал от 0.5 при noise 0.005 до 0.85 при 0.02 и 1.0 при 0.04; mean false-stop interaction cost рос соответственно от 0.5 до 1.05 и 1.4. Prior-only сохранял FPR 0, но recall оставался 0. Это подчёркивает разницу между безопасным отказом от исследования и полезным обнаружением новизны.

### 4. CI, промежуточные ошибки и safeguards

- Run #599 (ID 51792923815) выявил один некорректный test fixture: тест ожидал balanced, хотя validator раньше правильно отклонял группу с одним reading. Fixture исправлен; Run #600 (ID 51793590761) SUCCESS, 134 tests.
- При добавлении evaluator-only decomposed variant промежуточный Run #607 (ID 51794130675) завершился FAILURE из-за отсутствовавшего импорта OnlineTransitionModel; импорт и TRAINING_SCENARIOS добавлены. Финальный Run #608 прошёл 135 tests, Python compile, serverless self-repair write guard и Gymnasium checker — SUCCESS.
- Run #608: 1 Environment tests job SUCCESS; все остальные 111 jobs SKIPPED, включая PPO training, Reptile, MaskablePPO, optimizer/benchmark jobs. SKIPPED не является научной неудачей; PPO/training не запускались.
- Кодовый CI acceptance anchor находится только в feature/core-evolution: commit 44fbbb4a8e5ba54804461ce856c9f31f78f4661de9c8bd3bd8f59ac76921bb3f; последующие commits обновили только continuity log, recovery summary и roadmap. main SHA при сверке: b7a7cb35ba3e14569bee860c4360b1983ed38072eb8a69d972e52b6556ba4ff6; main не изменялся.
- Не менялись production predictor, environment, training recipe, checkpoints, Main, Production, V2 и browser simulation. PPO training, optimizer steps и checkpoint promotion не выполнялись.

### 5. Интерпретация и следующая точка

- Section 342 завершает запланированный isolated synthetic calibration probe и matched-noise comparison для одной synthetic mechanic family. Он показывает, что повторные sensor readings могут отделить measurement component от between-transition variation, а evaluator-only decomposed uncertainty в текущем benchmark снижает under-detection при высоком noise без роста false positives.
- Ограничения остаются существенными: одна mechanic family; H1/H2 mixture; synthetic Gaussian sensor noise; пять evaluation seeds; matched train/evaluation noise для predictor comparison. Noise shift проверял recovery estimator, но не policy adaptation после смены шума. Интервалы probe широкие и покрыли все held-out readings; независимые families, held-out combinations и реальные embodied environments не проверены.
- Не переносить decomposed uncertainty в production OnlineTransitionModel, не продвигать checkpoints и не запускать PPO/training. Следующий шаг — расширить evaluator на независимые mechanic families и held-out combinations, добавить train-noise/evaluation-noise shift (например 0.005 → 0.02/0.04), paired seeds и per-family calibration/novelty/false-stop metrics. Сохранить исходный online, Bayesian H1/H2 и prior-only controls.
- Следующая запись Part 3: Section 343, только после нового подтверждённого результата.

---

## Оперативный журнал действий — 2026-12-25 (режим непрерывной фиксации)

> Этот блок дополняется по ходу работы, а не только после успешного acceptance gate. Перед каждым существенным действием сначала фиксируется намерение/статус, после действия — фактический результат. Новый чат должен продолжать с последней незавершённой записи и не повторять уже пройденные тесты без причины.

### Запись OJ-001 — восстановление контекста и подготовка проверки Run #620

- Статус: **выполнена подготовка; CI-проверка Run #620 ещё не начата в рамках этого возобновления**.
- Прочитан активный Part 3; подтверждено, что последняя содержательная запись — Section 342, а Section 343 ещё не завершён.
- Восстановлена точка продолжения: commit `ef0358ec7c6b0badfe1aaff91ac94bcc726b6bbafe54c1c2f9f47e1a932c32ab`, branch `feature/core-evolution`; Run #620 ID `51816621833`; Environment tests job ID `160193724927`.
- Предшествующее состояние Run #620 из handoff: `in_progress`; dependency installation было `IN_PROGRESS`, unit tests и последующие проверки — `PENDING`. Это исторически зафиксированное состояние на момент предыдущего чата, не текущее подтверждение.
- Текущее действие, которое следует выполнить следующим: запросить актуальные jobs/steps Run #620 и, только если job завершился, извлечь его логи и строку `STAGE_C_FAMILY_GENERALIZATION=`. Не запускать повторные тесты и не создавать новый workflow, пока не выяснен результат уже существующего run.
- Причина: исключить повторное прохождение уже запущенной CI-проверки при случайном завершении чата.
- Safeguards: только `feature/core-evolution`; `main`, Production, browser simulation, PPO/training, optimizers и checkpoints не трогать.

### Правило дальнейших записей OJ

- Записывать read-only проверки, чтение файлов, запросы CI, результаты шагов, ошибки, исправления, commits и handoff.
- Для каждого workflow указывать run ID, commit SHA, job ID, итоговый conclusion и тестовые/метрические результаты, если они реально получены.
- При незавершённом действии оставлять явную запись `IN_PROGRESS/PENDING` с точным следующим действием.
- При ошибке записывать причину и исправление отдельными строками; не стирать историю неудачной попытки.
- После каждого значимого изменения журнала проверять, что commit записи находится в `feature/core-evolution`. Recovery Archive и roadmap обновлять после подтверждённого исследовательского этапа, но активный Part 3 вести непрерывно.


### Запись OJ-002 — Run #620 завершён: CI SUCCESS и извлечены family-generalization metrics

- Статус: **CI завершён успешно; анализ метрик начат, Section 343 пока не закрывать**.
- Run #620: GitHub Actions ID `51816621833`; тестируемый commit `ef0358ec7c6b0badfe1aaff91ac94bcc726b6bbafe54c1c2f9f47e1a932c32ab`; branch `feature/core-evolution`.
- Environment tests job ID `160193724927`: `completed / success`. Все 8 основных шагов завершены успешно: setup, checkout, Python setup, dependencies, unit tests, py_compile, self-repair write guard, Gymnasium checker.
- Unit suite: **139 tests**, 5.768 s, без ошибок. Py_compile завершился без ошибки; `SELF_REPAIR_MAIN_WRITE_GUARD_PASSED` и `GYMNASIUM_ENVIRONMENT_CHECK_PASSED_FOR_DEFAULT_META_AND_HELD_OUT_TASKS` присутствуют в логах.
- Все conditional PPO/MaskablePPO/Reptile/training/benchmark jobs завершились `SKIPPED`; в частности PPO training explicit commit trigger — SKIPPED. Никакого PPO training или optimizer run этим workflow не подтверждено.
- Из job log извлечена строка `STAGE_C_FAMILY_GENERALIZATION=`. Эксперимент: training noise std 0.005; evaluation noise std 0.005 / 0.02 / 0.04; 3 seeds; 24 trials на метод и noise level; family-a=9 trials, family-b=9, family-c=6; методы `online_transition` и `decomposed_online_transition`.
- Per-family результаты (recall; FPR; 95% interval coverage; MAE):
  - Noise 0.005, обе модели: family-a 1.00; 0.00; 0.857; MAE 0.0867 online / 0.0858 decomposed. family-b 1.00; 0.00; 0.857; MAE 0.0730 / 0.0722. family-c 0.00 recall; FPR неприменим (нет known/non-novel cases); coverage 1.00; MAE 0.1511.
  - Noise 0.02, обе модели: family-a recall 1.00, FPR 0, coverage 0.857; family-b recall 0.667, FPR 0, coverage 0.870; family-c recall 0, coverage 1.00. MAE online/decomposed: family-a 0.0945/0.0941; family-b 0.0786/0.0793; family-c 0.1542.
  - Noise 0.04, обе модели: family-a recall 0.667, FPR 0, coverage 0.870; family-b recall 0.667, FPR 0, coverage 0.913; family-c recall 0, coverage 0.944. MAE online/decomposed: family-a 0.1033/0.1033; family-b 0.0881/0.0889; family-c 0.1584.
- В family-c обе модели не распознали novelty ни в одном из 6 trials на каждом noise level (recall 0.0). У family-c FPR и false-stop cost = null, потому что в этой группе нет known/non-novel контрольных сценариев; нельзя трактовать null как нулевой FPR.
- На family-a/b при noise 0.005 обе модели дали recall 1.0; при noise 0.02 recall family-b упал до 0.667; при noise 0.04 recall family-a/b упал до 0.667. FPR на family-a/b остался 0. Это ограниченные synthetic результаты с тремя seeds, не доказательство статистической значимости или реального переноса.
- Decomposed variant не показывает универсального превосходства: при noise 0.02 на family-b его MAE немного выше online (0.07935 против 0.07858), а при noise 0.04 различия малы и разнонаправленны. Не заявлять, что decomposition исправила generalization.
- Предварительная интерпретация: текущий predictor умеет обнаруживать изменения в известных видимых семействах, но при полностью новой видимой сигнатуре family-c остаётся prior-only и пропускает novelty. Это указывает на проблему cold-start novelty policy / prior uncertainty для новых contexts, которую нужно отдельно исследовать. Нельзя автоматически повышать uncertainty без оценки последствий для false positives и false-stop cost.
- Метрики подтверждены CI job log, но требуется read-only аудит evaluator и source contracts (особенно learner-visible inputs, held-out split, calibration key, unknown-family fallback) перед закрытием Section 343.
- Следующий шаг: source audit + проверка тестовых assertions/семантики family-c; затем отдельный узкий evaluator-only experiment для cold-start novelty calibration, сохраняя equal budget и FPR/false-stop controls.
- Журнальная запись OJ-001 была добавлена отдельным log-only commit `22ba5e3918fe027575b00f83a3b9e7478389b938a6ad5d9a364bb4ab38449a14`. Настоящая запись добавляется после подтверждённого завершения Run #620; CI run сам не перезапускался.
- Safeguards: `main`, Production, browser simulation, PPO training, optimizers и checkpoints не менялись.



### Запись OJ-003 — подготовка read-only аудита family evaluator

- Статус: **PENDING → далее read-only чтение исходников и тестов**.
- Цель: проверить, что семейства и held-out combinations действительно разделены; learner не получает hidden family labels/true mechanic values; calibration lookup использует только допустимую публичную сигнатуру; unseen family fallback объясняет recall 0.0; тесты проверяют нужные safeguards, а не только форму отчёта.
- Файлы для чтения: `experiments/embodied-agent/v3_stage_c_eval.py`, `v3_stage_c_comparison.py`, `test_v3_stage_c_family_generalization.py`, а также соответствующий noise-sweep test.
- Метод: только fetch/read source и тестов; никаких изменений production predictor, среды, training recipe, checkpoints или запуска training.
- Не повторять Run #620 и его 139 unit tests: он уже завершился SUCCESS на commit `ef0358ec7c6b0badfe1aaff91ac94bcc726b6bbafe54c1c2f9f47e1a932c32ab`.


### Запись OJ-004 — read-only source audit family evaluator завершён

- Статус: **read-only audit завершён; Section 343 остаётся открытым**.
- Проверены source blobs:
  - `v3_stage_c_eval.py`: `290bc9bc0c273a709d04893117c6cb69aec443a2544bb67f9a238ac358837680`.
  - `v3_stage_c_comparison.py`: `a7ff20bc93e2267d939c67641488541c4561590b116ecd817b97c9b356bd039a`.
  - `test_v3_stage_c_family_generalization.py`: `8b6860c5988db16e15077976252e87782cec29c5a492fd69ed220a5d7535b352`.
  - `test_v3_stage_c_noise_sweep.py`: `866a35a6645be4b50321e76f1876df43465fa6c99e46ac5e98c93e0d548badd0`.
  - `v3_stage_c_transition_model.py`: `a2299a364df58fb12ee1deda795927b630247eac74d4a7bb577b3b4c7ecbfb99`.
  - `v3_stage_b_filter_world.py`: `118a3529c78bf6bf47bef8420bec227cd64df39f2668b22237634f53566fec97`.
- Data-flow audit: `family_id` и `expected_novelty` хранятся в evaluator-side `TransitionScenario`, но не передаются в `OnlineTransitionModel`. Training path передаёт модели публичные before/action/after observations и measured `energy_delta`; Stage B world формирует measured outcome с action metadata и фактическим energy delta, но не включает hidden raw/processed effects, processing cost или family label. `_visible_signature` строится из public type token и visible attributes.
- Разделение family-a/b и held-out combinations действительно реализовано по scenario split. Family-c имеет новую пару visible attributes (`violet`, `crystalline`), отсутствующую в training; calibration lookup по ключу `(action_token, visible_signature)` не находит для неё калибровки и использует model prediction uncertainty fallback.
- Объяснение family-c recall=0.0 подтверждено кодом: cold-start prediction = 0.0, prior std = 0.15; energy novelty требует одновременно абсолютную ошибку >0.10 и normalized surprise >3.0. Эффект +0.24/−0.24 даёт примерно 1.6 sigma, поэтому detector не срабатывает. Это пороговый cold-start blind spot, а не случайная поломка теста.
- Ограничение тестов: report flags `hidden_family_labels_used_by_learner=false` и `heldout_combinations_used_for_training=false` возвращаются как константы, а тест в основном проверяет отсутствие скрытых ключей в итоговом JSON. Source trace подтверждает отсутствие передачи этих меток в текущем learner path, но автоматический spy/assertion на реальные аргументы learner пока отсутствует. Добавить прямой regression test на learner input boundary.
- Найдена небольшая типовая неточность: `_run_trial(... calibrated_uncertainty_by_action)` аннотирует mapping как `dict[str, float]`, тогда фактический ключ — tuple `(action_token, visible_signature)`. На runtime не влияет, но следует исправить annotation на `dict[tuple[str, str], float] | None`.
- Научный вывод пока ограничен: две обученные видимые семьи и одна полностью новая семья; три seeds; synthetic Gaussian noise; family-c не содержит known/non-novel control cases, поэтому её FPR и false-stop cost закономерно `null`. Не интерпретировать это как FPR=0.
- Следующий узкий эксперимент: отдельный evaluator-only cold-start threshold sweep, где в unseen family-c будут как known-control outcomes, так и novel outcomes с тем же новым visible signature. Сравнить исходный sigma threshold 3.0 с более чувствительными значениями при неизменной predictive prior uncertainty; измерять recall, FPR, false-stop interaction cost и interval coverage. Это позволит проверить trade-off до любых production изменений. Сохранить исходные family-generalization results неизменными.
- Дополнительно усилить тест learner input boundary через spy/mock и исправить type annotation. Всё остаётся в `feature/core-evolution`; production predictor, world, PPO/training, optimizers и checkpoints не менялись.


### Запись OJ-005 — подготовка evaluator-only cold-start threshold sweep

- Статус: **PENDING → далее изолированное изменение evaluator/test files**.
- На основании OJ-004 выбран следующий эксперимент: оставить predictive prior std=0.15 и сравнить только sigma novelty threshold. Это позволяет отдельно измерить чувствительность detector, не сужая prediction intervals и не меняя production uncertainty.
- В unseen family-c добавить два known-control scenario с теми же по величине transition effects, что уже встречались в train families, и два novel scenario с более сильными effects; у всех четырёх одинаковая новая public signature. Evaluator labels остаются только у harness.
- Сравнить threshold 3.0 (baseline) и candidates 1.25/1.4/1.45/1.5/1.6/2.0 на evaluation noise 0.005/0.02/0.04; одинаковые seeds/action budget; измерять recall, FPR, false-stop interaction cost, interval coverage/width, MAE.
- Отдельно добавить spy-based test, который проверяет реальные аргументы `OnlineTransitionModel.update` во время family evaluator: observations/actions/measured outcomes не содержат `family_id`, `expected_novelty`, hidden effect fields или true type. Это заменит reliance только на hard-coded report flags.
- Исправить только неверную type annotation mapping ключа calibration: tuple `(action_token, visible_signature)`. Runtime semantics не менять.
- Изменения разрешены только в evaluator/test files на `feature/core-evolution`; production predictor, Stage B world, training recipe, PPO, optimizers и checkpoints не менять.


### Запись OJ-006 — evaluator-only cold-start sweep добавлен; CI validation ожидается

- Статус: **код и тесты добавлены; CI ещё не проверен**.
- В `v3_stage_c_comparison.py` добавлен отдельный `COLD_START_EVALUATION_SCENARIOS`: четыре сценария с одинаковой новой visible signature — два known controls с эффектами, уже представленными в train families, и два stronger novel outcomes.
- Добавлена `evaluate_cold_start_novelty_sweep()`: фиксирует predictive prior std=0.15, обучает на family-a/b, затем сравнивает sigma novelty thresholds 1.25, 1.4, 1.45, 1.5, 1.6, 2.0, 3.0 при eval noise 0.005/0.02/0.04; считает recall/FPR/false-stop cost/coverage/interval width/MAE/interactions для online и decomposed variants.
- Production `OnlineTransitionModel` и его default thresholds не менялись. Threshold sweep меняет параметр только у копий evaluator model. Существующая family-generalization function/results не переписаны.
- Исправлена type annotation `calibrated_uncertainty_by_action` на tuple-key mapping `dict[tuple[str, str], float] | None`; runtime behavior не изменён.
- В `test_v3_stage_c_family_generalization.py` добавлены: spy-based learner-input boundary test; deterministic cold-start control test (при noise 0.005, threshold 1.4 ожидается recall 1.0/FPR 0, при baseline threshold 3.0 recall 0); validation tests invalid threshold inputs.
- Изменения commits: comparison file commit `9f9fdc78022daef4ae47839d990161e047e7ff614f3b4a8aa5d39831f54176c7`; test file commit / current feature branch update `c794798f8012d984acbdd5a904b44f072f207e8624b7ecc281d18aed582afa52`.
- Следующее действие: проверить автозапущенный GitHub Actions run для commit `c794798f8012d984acbdd5a904b44f072f207e8624b7ecc281d18aed582afa52`; дождаться завершения и извлечь метрики. Не повторять Run #620.
- До CI confirmation не считать cold-start sweep прошедшим; Section 343 остаётся открытым.
- Safeguards: evaluator/test files only; main, Production, Stage B world, production predictor, PPO/training, optimizers и checkpoints не менялись.


### Запись OJ-007 — Run #622 создан и выполняется

- Статус: **IN_PROGRESS**.
- Push workflow для code/test commit `c794798f8012d984acbdd5a904b44f072f207e8624b7ecc281d18aed582afa52`: Embodied Agent Run #622, GitHub Actions ID `51817553396`.
- Environment tests job ID `160196682558`: `in_progress`; setup job и checkout SHA-256 feature branch завершились SUCCESS; Set up Python выполнялся; dependency install, unit tests, compile, self-repair guard и Gymnasium checker ещё PENDING на момент записи.
- Сопутствующий ATen CPU Kernel Audit Run #342 ID `51817553333` — `SKIPPED` (ожидаемо, не относится к текущему эксперименту).
- Следующее действие: повторно запросить статус job `160196682558`; не запускать повторные тесты и не создавать ручной rerun, пока исходный Run #622 выполняется.
- Результаты cold-start threshold sweep пока отсутствуют; Section 343 не завершён.


### Запись OJ-008 — CI polling и временная недоступность job logs

- Статус: **Run #622 всё ещё IN_PROGRESS; unit tests выполняются**.
- Повторная проверка job `160196682558`: dependency installation завершилась SUCCESS; `Run unit tests` находится IN_PROGRESS; compile, self-repair guard и Gymnasium checker ещё PENDING.
- Попытка получить job logs до завершения job вернула GitHub API `404 BlobNotFound`. Это означает, что log artifact ещё не доступен для скачивания на момент запроса; не является conclusion FAILURE и не доказывает ошибку тестов.
- Повторный fetch job status подтвердил, что job остаётся IN_PROGRESS. Не запускать повторный workflow; дождаться завершения текущего.
- Следующий шаг: снова проверить job status, затем получить логи после completion и извлечь test count + `STAGE_C_COLD_START_SWEEP=` metrics (если печать метрик будет добавлена в последующей итерации; текущие тесты пока проверяют acceptance point для threshold 1.4 и baseline 3.0 при noise 0.005).


### Запись OJ-009 — Run #622 SUCCESS: learner-boundary test и cold-start acceptance point прошли

- Статус: **CI validation успешна; полный noise/threshold grid ещё не выведен**.
- Run #622 ID `51817553396`, code/test commit `c794798f8012d984acbdd5a904b44f072f207e8624b7ecc281d18aed582afa52`.
- Environment tests job `160196682558`: SUCCESS. Unit suite: **142 tests**, 8.485 s. Python compile, serverless self-repair write guard и Gymnasium environment checker — SUCCESS.
- Новые spy-based learner-input boundary test и cold-start threshold test прошли.
- Проверенная точка при training/evaluation noise 0.005: predictive prior std остаётся 0.15; threshold 1.4 дал novelty recall 1.0 и FPR 0.0 для 6 novel + 6 known-control trials на каждый predictor; baseline threshold 3.0 дал novelty recall 0.0 и FPR 0.0. Это только deterministic low-noise acceptance point, не результат всего noise grid.
- В CI test пока не печатает полный grid `STAGE_C_COLD_START_SWEEP`; уровни noise 0.02/0.04 и промежуточные thresholds не были проверены в этом Run #622. Следующий небольшой шаг — расширить этот же test на весь запланированный grid и вывести JSON metrics в logs, затем запустить новый CI только для нового commit.
- Все conditional PPO/MaskablePPO/Reptile/training/benchmark jobs в Run #622 завершились SKIPPED; explicit PPO training job также SKIPPED. Ни PPO training, ни optimizer updates, ни checkpoint changes не выполнялись.
- Временный 404 BlobNotFound при попытке прочитать логи до завершения job разрешился после completion; итоговые логи успешно получены. Это была недоступность незавершённого log artifact, не CI failure.
- Section 343 остаётся открытым до полной таблицы cold-start trade-off и анализа результата. Не переносить thresholds в production predictor.


### Запись OJ-010 — расширение cold-start проверки на полный noise × threshold grid

- Статус: **код/test обновлены; новый CI ожидается**.
- В `evaluate_cold_start_novelty_sweep()` добавлена строгая проверка numeric inputs: bool и нечисловые значения теперь отклоняются для `noise_levels` и `sigma_thresholds`; значения должны быть finite, noise non-negative, sigma threshold positive, levels/thresholds unique.
- Test `test_cold_start_threshold_sweep_measures_known_controls_and_novel_cases` расширен на 3 evaluation noise levels (0.005/0.02/0.04) × 7 thresholds (1.25/1.4/1.45/1.5/1.6/2.0/3.0) × 2 methods × 12 trials. Полная JSON-строка печатается как `STAGE_C_COLD_START_SWEEP=` для сохранения метрик в CI logs.
- Добавлены negative tests для bool noise и bool sigma threshold.
- Commits: comparison validation update `d31523112a7c4825e28430a766382e031d3c11f0a264e64db7a8419c7a6ecc40`; full-grid test update/current code-test commit `42a389ab48d9b2981e0d75a192b8e7601fbe8f7851410f8d082eec25a34c2395`.
- Следующий шаг: проверить push workflow для commit `42a389ab48d9b2981e0d75a192b8e7601fbe8f7851410f8d082eec25a34c2395`; дождаться CI и извлечь все metrics. Run #622 остаётся отдельным успешно завершённым validation anchor для предыдущей версии кода; не перезапускать его.
- Не менять production predictor и не запускать PPO/training/optimizers/checkpoint promotion.


### Запись OJ-011 — Run #624 создан для полного cold-start grid

- Статус: **IN_PROGRESS**.
- Embodied Agent Run #624, GitHub Actions ID `51817835025`, head commit `42a389ab48d9b2981e0d75a192b8e7601fbe8f7851410f8d082eec25a34c2395`.
- Environment tests job ID `160197583892`: job IN_PROGRESS; setup job и checkout SHA-256 feature branch SUCCESS; Set up Python IN_PROGRESS; dependency install, unit tests, compile, self-repair guard, Gymnasium checker ещё PENDING.
- ATen CPU Kernel Audit Run #348 ID `51817834847` завершился SKIPPED (не относится к текущему Stage C experiment).
- Следующее действие: дождаться job `160197583892`, затем извлечь test count и `STAGE_C_COLD_START_SWEEP=` из job logs. Не rerun-ить workflow.


### Запись OJ-012 — Run #624 ожидает завершения Set up Python

- Статус: **IN_PROGRESS; новых результатов тестов пока нет**.
- Несколько read-only polls job `160197583892` подтвердили одинаковое состояние: Set up job SUCCESS, checkout SUCCESS, Set up Python IN_PROGRESS; dependency installation и все тестовые/compile/guard/checker steps PENDING.
- Это задержка на setup/runner stage; unit tests ещё не стартовали. Не объявлять failure и не запускать дубликат.
- Следующий шаг: продолжить наблюдение за тем же Run #624 и получить логи после завершения job.


### Запись OJ-013 — Run #624 перешёл к установке зависимостей

- Статус: **IN_PROGRESS**.
- Последний подтверждённый job state для `160197583892`: Set up job SUCCESS, checkout SUCCESS, Set up Python SUCCESS, Install dependencies IN_PROGRESS; unit tests и последующие проверки PENDING.
- Это прогресс того же workflow #624, не новый запуск. Никакие тесты повторно не стартовали.
- Следующая точка восстановления: продолжить наблюдать Run #624 / job `160197583892`; после завершения извлечь 143+ test results и `STAGE_C_COLD_START_SWEEP=` JSON, затем проверить все noise × threshold outcomes. Не закрывать Section 343 до этого анализа.


### Запись OJ-014 — Run #624 SUCCESS; полный cold-start threshold grid извлечён

- Статус: **CI SUCCESS; полный grid получен; найдено несоответствие метрики false-stop cost, требуется read-only аудит до выводов**.
- Run #624 ID `51817835025`, commit `42a389ab48d9b2981e0d75a192b8e7601fbe8f7851410f8d082eec25a34c2395`. Environment tests job `160197583892`: SUCCESS; 142 tests за 4.707 s; Python compile SUCCESS; self-repair main-write guard SUCCESS; Gymnasium checker SUCCESS.
- Все остальные 29 conditional jobs, включая PPO training, PPO/Reptile/MaskablePPO experiments и benchmarks, завершились SKIPPED. Ни PPO training, ни optimizer updates, ни checkpoint changes не выполнялись.
- Из логов извлечены обе строки `STAGE_C_COLD_START_SWEEP=` и `STAGE_C_FAMILY_GENERALIZATION=`; результаты cold-start sweep — 3 eval noise × 7 thresholds × 2 methods × 12 trials (6 known + 6 novel на комбинацию).
- Cold-start sweep — одинаковые результаты у online и decomposed variants:
  - Noise 0.005: threshold 1.25 → recall 1.0 / FPR 1.0; thresholds 1.4, 1.45, 1.5 → recall 1.0 / FPR 0; threshold 1.6 → recall 0.5 / FPR 0; 2.0 и 3.0 → recall 0 / FPR 0.
  - Noise 0.02: threshold 1.25 → recall 1.0 / FPR 0.667; 1.4 → 1.0 / 0.333; 1.45 → 0.833 / 0.333; 1.5 → 0.667 / 0.167; 1.6 → 0.5 / 0; 2.0 и 3.0 → 0 / 0.
  - Noise 0.04: threshold 1.25 → recall 0.833 / FPR 0.5; 1.4 → 0.667 / 0.5; 1.45 и 1.5 → 0.667 / 0.333; 1.6 → 0.5 / 0.167; 2.0 и 3.0 → 0 / 0.
- Таким образом, порог 1.4 не является устойчивым решением: при noise 0.005 даёт recall 1/FPR 0, но при noise 0.02 FPR=0.333, при noise 0.04 FPR=0.5. Более консервативный threshold 1.6 убирает FPR при noise 0.02, но recall снижается до 0.5; при noise 0.04 FPR=0.167 и recall=0.5. При threshold 2.0/3.0 ложных срабатываний нет, но novelty recall=0.
- Prediction interval coverage по cold-start grid: 1.0 при noise 0.005 и 0.02; при noise 0.04 около 0.969 для thresholds 1.25–1.5 и 0.972 для 1.6–3.0. Mean 95% interval width остаётся 0.588 на всех порогах, что подтверждает threshold sweep не меняет predictive uncertainty.
- Family-generalization повторно подтверждён: family-a/b при noise 0.005 recall=1/FPR=0; при noise 0.02 family-b recall=0.667; при noise 0.04 family-a/b recall=0.667; family-c recall=0 на всех уровнях. Family-c FPR/cost/affordance остаются null, так как в этом отдельном split не было known controls. Affordance accuracy для family-a/b =1.
- **Обнаружено противоречие в cold-start metrics:** при некоторых thresholds FPR > 0, но `mean_false_stop_interaction_cost` и `total_false_stop_interaction_cost` во всех случаях равны 0. Это не позволяет заключать, что ложные novelty triggers не вызывают лишних остановок. Требуется read-only audit определения `false_stop_interaction_cost`, порядка взаимодействий/early stop и evaluator aggregation. Не интерпретировать zero cost как подтверждённую безопасность.
- Также оба predictor variants дали полностью идентичные cold-start detection metrics в этом grid; это не доказывает превосходство decomposed estimator.
- Следующий шаг: read-only audit source для false-positive/false-stop cost semantics; определить, является ли нулевой cost ожидаемым следствием того, что novelty trigger не прекращает trial, либо ошибкой подсчёта/неполной метрикой. Затем добавить контрольные тесты на сценарий, где ложное обнаружение должно реально стоить interaction, если такая цена соответствует intended policy.
- Section 343 остаётся открытым. Production predictor и default threshold не менять; main/Production, PPO/training, optimizers и checkpoints не трогать.


### Запись OJ-015 — read-only аудит false-stop metric: причина нулевой стоимости установлена

- Статус: **read-only аудит завершён; подготовка исправления evaluator reporting**.
- Проверен `_run_trial()` в `v3_stage_c_comparison.py`.
- Loop прекращает trial сразу после `novelty_detected`; итоговое поле `false_stop_interaction_cost` рассчитывается как `len(ACTION_SEQUENCE) - len(actions)` только если novelty detected на known/non-novel scenario.
- Поэтому FPR может быть >0 при false-stop cost=0, если ложный сигнал возникает на последнем действии. Это не ошибка арифметики: текущая cost metric измеряет только число оставшихся, пропущенных взаимодействий, а не количество ложных тревог.
- На текущем cold-start grid FPR>0 и mean_interactions близко к 3; это согласуется с ложными сигналами на последнем шаге. Но агрегированный report не раскрывает first-detection position/early-stop false-positive rate, поэтому нельзя делать вывод о точной позиции каждого случая без trial-level output.
- Семантическая проблема отчётности: название `false_stop_interaction_cost` может ошибочно восприниматься как общая стоимость ложного сигнала. На деле это opportunity cost (unperformed interactions), и нулевое значение не означает отсутствия false positives.
- Следующее действие: evaluator-only reporting enhancement — сохранить исходную метрику для совместимости, явно документировать её смысл, добавить `false_positive_count`, `false_positive_early_stop_count`, `false_positive_early_stop_rate`, `mean_false_positive_detection_step` и `false_positive_detection_step_counts` для known-control trials. В cold-start report добавить эти поля per method/threshold/noise. Добавить тест, который создаёт false positive на последнем действии (FPR=1, early-stop FPR=0, opportunity cost=0) и на более раннем действии (early-stop FPR>0, opportunity cost>0).
- Не менять production predictor, detector thresholds или world. Изменения только evaluator/test files в feature branch.


### Запись OJ-016 — evaluator false-positive reporting обновлён; CI ожидается

- Статус: **код/test изменены; CI ещё не проверен**.
- В `_run_trial()` добавлено `novelty_detection_step` (1-based interaction index; null если detector не сработал).
- Добавлен helper `_summarize_false_positive_trials()`, отдельно возвращающий: `false_positive_count`, `false_positive_early_stop_count`, `false_positive_early_stop_rate` (доля early false stops от всех known controls), `mean_false_positive_detection_step`, `false_positive_detection_step_counts`.
- Новые поля добавлены в cold-start threshold sweep per noise/threshold/method, family-generalization per family, а также aggregate method metrics. Существующая `false_stop_interaction_cost` сохранена для backward compatibility и означает только число неисполненных взаимодействий после ложного сигнала.
- Добавлен regression test с управляемым fake predictor: ложный сигнал на последнем (3-м) действии должен иметь FPR event=1, early-stop=false, opportunity cost=0; ложный сигнал на первом действии должен иметь early-stop=true и opportunity cost=2. Проверяются также aggregate counts и detection-step histogram.
- Cold-start grid test дополнен cross-check: сумма detection-step counts должна равняться false_positive_count; ранних ложных остановок не может быть больше ложных срабатываний.
- Изменения: comparison commit `4aa5f8d212e0fa5bf767175628a2cc4b6615ec586d833bab3dcf81eac0a849bc`; test commit/current code-test SHA `8ba58dd541c03949091940b292fa63edaa18231c2664d3853748a2dbbc39f259`.
- Следующий шаг: проверить push workflow для commit `8ba58dd541c03949091940b292fa63edaa18231c2664d3853748a2dbbc39f259`; дождаться CI, проверить новую строку метрик и подтвердить false-positive accounting. Не повторять Run #624.
- Только evaluator/test files в feature branch; production predictor, Stage B world, main/Production, PPO/training, optimizers и checkpoints не менялись.


### Запись OJ-017 — Run #626 создан для false-positive accounting regression

- Статус: **QUEUED**.
- Embodied Agent Run #626, GitHub Actions ID `51818265755`, commit `8ba58dd541c03949091940b292fa63edaa18231c2664d3853748a2dbbc39f259`.
- ATen CPU Kernel Audit Run #356 ID `51818265610` завершился SKIPPED (не относится к текущему evaluator check).
- Следующее действие: запросить jobs Run #626, дождаться Environment tests, извлечь unit logs и новые `STAGE_C_COLD_START_SWEEP=` / family metrics. Не rerun-ить.


### Запись OJ-018 — Run #626 setup stage

- Статус: **IN_PROGRESS**.
- Environment tests job ID `160198987149`: setup job и checkout SHA-256 feature branch SUCCESS; Set up Python IN_PROGRESS; dependency install, unit tests, compile, self-repair guard и Gymnasium checker ещё PENDING.
- Unit tests ещё не запускались. Не считать regression tests пройденными; не создавать duplicate workflow.
- Следующее действие: продолжить наблюдать этот же job и получить логи после completion.


### Запись OJ-019 — Run #626 всё ещё на Set up Python

- Статус: **IN_PROGRESS; новых test results нет**.
- Последний job poll для `160198987149` повторно подтвердил: setup job SUCCESS, checkout SUCCESS, Set up Python IN_PROGRESS, dependency install и остальные проверки PENDING.
- Unit tests ещё не стартовали; CI logs до завершения не запрашивать как итоговые. Состояние не является failure.
- Resume: проверить Run #626 / job `160198987149`; после завершения извлечь test count, новую `STAGE_C_COLD_START_SWEEP=` и `STAGE_C_FAMILY_GENERALIZATION=` строки, сверить false-positive count / early-stop count / detection step histogram с FPR.


### Запись OJ-020 — Run #626 SUCCESS; false-positive accounting подтверждён

- Статус: **CI SUCCESS; regression тесты прошли; полные метрики извлечены**.
- Run #626 ID `51818265755`, head commit `8ba58dd541c03949091940b292fa63edaa18231c2664d3853748a2dbbc39f259`. Environment tests job `160198987149`: SUCCESS; **143 tests** за 5.458 s; Python compile SUCCESS; self-repair main-write guard SUCCESS; Gymnasium checker SUCCESS.
- Regression `test_false_alarm_count_is_separate_from_early_stop_opportunity_cost` прошёл. В тесте ложный сигнал на шаге 3/3 даёт false-positive event, но не early stop и opportunity cost=0; ложный сигнал на шаге 1/3 даёт early stop и cost=2. Aggregation counts и detection-step histogram совпали.
- Все 29 conditional PPO/Reptile/MaskablePPO/training/benchmark jobs, включая explicit PPO training, завершились SKIPPED. Ни PPO training, ни optimizer updates, ни checkpoint changes не выполнялись.
- Новые cold-start metrics подтвердили, что **все false positives во всём noise × threshold grid случались только на шаге 3 (последнее действие)**: `false_positive_early_stop_count=0`, `false_positive_early_stop_rate=0` при каждом threshold/noise/method. Значит прежняя нулевая opportunity cost корректна для этих данных; это не скрытая ранняя остановка. Новые поля сделали это явным.
- Corrected cold-start summary (оба methods дали идентичные counts/recall/FPR):
  - noise 0.005: threshold 1.25 recall 1.0/FPR 1.0; 1.4–1.5 recall 1.0/FPR 0; 1.6 recall 0.5/FPR 0; 2.0–3.0 recall 0/FPR 0.
  - noise 0.02: threshold 1.25 recall 1.0/FPR 0.667; 1.4 recall 1.0/FPR 0.333; 1.45 recall 0.833/FPR 0.333; 1.5 recall 0.667/FPR 0.167; 1.6 recall 0.5/FPR 0; 2.0–3.0 recall 0/FPR 0.
  - noise 0.04: threshold 1.25 recall 0.833/FPR 0.5; 1.4 recall 0.667/FPR 0.5; 1.45 recall 0.667/FPR 0.333; 1.5 recall 0.667/FPR 0.333; 1.6 recall 0.5/FPR 0.167; 2.0–3.0 recall 0/FPR 0.
- На уровне текущего synthetic cold-start setup нет единого sigma threshold, который обеспечивает одновременно высокий recall и нулевой FPR на всех noise levels. FPR — это ложный detection event; early-stop FPR здесь 0, так как события были на последнем шаге. Не смешивать эти две метрики.
- Family-generalization output: family-a/b при noise 0.005 recall 1.0/FPR 0, но interval coverage только 0.857 (9 trials/family); family-b recall 0.667 при noise 0.02; family-a/b recall 0.667 при noise 0.04. Unseen family-c recall 0 при всех noise levels, 6 trials/level; FPR undefined/null (no known controls), affordance accuracy null. Это остаётся синтетическим ограниченным свидетельством, не реальным переносом.
- Online и decomposed variants в cold-start detection дали одинаковые показатели на всех 42 комбинациях; преимущества decomposed variant по detection не установлено. Predictor intervals в cold-start grid width около 0.588; noise 0.04 coverage ~0.969–0.972, noise 0.005/0.02 coverage 1.0.
- Коррекция предыдущей интерпретации: ранее zero cost могло выглядеть как неучтённые false positives; Run #626 trial-level detection step подтвердил, что в этом grid все ложные срабатывания действительно были на финальном действии. Regression test также отдельно гарантирует, что раннее ложное срабатывание получает положительную opportunity cost.
- Следующий исследовательский шаг: не подбирать threshold под эти 3 seeds. Провести evaluator-only paired-seed robustness расширение (например 10–20 deterministic seeds) для cold-start grid, добавить confidence intervals/counts и сохранить fixed train noise=0.005 с eval noise 0.005/0.02/0.04. Проверить held-out семейства/комбинации отдельно; family-c recall=0 требует выяснить, является ли это фундаментальным prior cold-start blind spot. Сначала read-only review стоимости/объёма grid и CI budget, затем добавить тесты; production threshold/predictor не менять.
- Section 343 пока не закрывать: нужны более широкие seed-level результаты и интерпретация family-c failure.
- Работа только в `feature/core-evolution`; main/Production, Stage B world, PPO/training, optimizers и checkpoints не менялись.


### Запись OJ-021 — read-only review следующего statistical robustness gate

- Статус: **read-only audit завершён; следующий evaluator-only change спроектирован, но ещё не внесён**.
- Проверен текущий `evaluate_cold_start_novelty_sweep()`: принимает произвольный список уникальных integer seeds, default 5 seeds; test grid пока явно задаёт только 3 seeds `(11, 23, 37)`, поэтому каждая комбинация имеет 12 trials (4 scenarios × 3 seeds), из них 6 known и 6 novel.
- В report есть point estimates recall/FPR и counts, но нет uncertainty intervals. Малые знаменатели (6 known / 6 novel) означают, что разница в одном trial меняет метрику на 16.7 процентного пункта; нельзя воспринимать текущие decimals как точные оценки.
- Семейный evaluator использует также 3 seeds, family-a/b по 9 trials (3 scenarios × 3 seeds), family-c по 6 trials (2 scenarios × 3 seeds). Coverage 0.857 при 9 trials нельзя трактовать как надёжную калибровочную оценку.
- Предлагаемое безопасное расширение: только cold-start evaluator/test — 10 заранее фиксированных seeds, Wilson 95% intervals для novelty recall и false-positive rate; сохранить все исходные scenarios, fixed train noise=0.005, evaluation noise 0.005/0.02/0.04, все 7 sigma thresholds и оба predictor variants. Никаких изменений в production predictor/threshold.
- Wilson intervals будут описательной оценкой биномиальной неопределённости; сценарии повторяются по seeds и не являются 42 независимыми семействами. Результаты останутся synthetic, малой выборки и не докажут универсальность. При желании можно позднее добавить scenario-stratified analysis.
- Оценка нагрузки: 4 scenarios × 10 seeds × 3 noise × 7 thresholds × 2 methods = 1,680 trials (против 504 сейчас), при 3-step budget; допустимый небольшой CPU-only evaluator run. Training models остаётся один раз на method, noise shift фиксирован.
- Следующий шаг: добавить helper для Wilson interval с edge-case tests (0/n, n/n, invalid counts), вывести lower/upper bounds per method/threshold/noise, увеличить CI test seeds до 10 и вывести JSON metrics. Перед запуском нового CI записать commit/run/job IDs. Не запускать PPO/training/optimizers/checkpoint promotion.


### Запись OJ-022 — Wilson 95% intervals и 10-seed cold-start grid добавлены; CI ожидается

- Статус: **код/test изменены; новый CI ещё не проверен**.
- В `v3_stage_c_comparison.py` добавлен evaluator helper `_wilson_interval(successes, trials, z=1.96)`: Wilson score interval для binomial proportion, с проверками integer counts, исключением bool, границами `0 <= successes <= trials`, positive finite z. Helper не меняет model/predictor.
- В cold-start report добавлены `novelty_recall_wilson_95` и `false_positive_rate_wilson_95` с lower/upper bounds per noise/threshold/method. Point estimates и event counts сохранены.
- CI test теперь использует 10 deterministic seeds: 11, 23, 37, 53, 71, 89, 101, 131, 151, 181. Каждая комбинация имеет 40 trials (4 scenarios × 10), 20 known controls и 20 novel cases; grid остаётся 3 noise × 7 thresholds × 2 methods = 42 evaluations / 1,680 trials.
- Добавлены assertions на границы Wilson intervals, соответствие trial counts и coverage point estimate. Добавлен отдельный test Wilson helper для 0/n, n/n, середины и invalid counts / z.
- Изменения: comparison commit `56d6eeded205e68da5b60896dc8810ee7c3a6c6c73212b44b56ab2ccd6eb0778`; test/current code SHA `223dff0f5cd5dba3ea3966c0f05701adca49013ad3331e6f5c39585a15cbff1a`.
- Следующий шаг: проверить push workflow для commit `223dff0f5cd5dba3ea3966c0f05701adca49013ad3331e6f5c39585a15cbff1a`; дождаться CI, проверить Wilson bounds и 10-seed metrics. Не rerun-ить Run #626.
- Изменения только evaluator/test files в feature branch; production predictor/threshold, Stage B world, main/Production, PPO/training, optimizers и checkpoints не менялись.


### Запись OJ-023 — Run #628 запущен для 10-seed Wilson robustness grid

- Статус: **IN_PROGRESS**.
- Embodied Agent Run #628, GitHub Actions ID `51818675538`, head commit `223dff0f5cd5dba3ea3966c0f05701adca49013ad3331e6f5c39585a15cbff1a`.
- Сопутствующий ATen CPU Kernel Audit Run #364 ID `51818675505` завершился SKIPPED (не относится к текущему эксперименту).
- Следующее действие: проверить jobs Run #628, дождаться Environment tests, извлечь test count и `STAGE_C_COLD_START_SWEEP=` JSON с Wilson bounds. Не rerun-ить.


### Запись OJ-024 — Run #628 Environment tests на setup stage

- Статус: **IN_PROGRESS**.
- Environment tests job ID `160200266324`: setup job и checkout SHA-256 feature branch SUCCESS; Set up Python IN_PROGRESS; dependency install, unit tests, compile, self-repair guard и Gymnasium checker ещё PENDING.
- Unit tests ещё не запускались. Не считать Wilson/10-seed эксперимент проверенным и не создавать duplicate workflow.
- Resume: наблюдать тот же Run #628 / job `160200266324`; после completion извлечь unit logs и Wilson bounds.


### Запись OJ-025 — Run #628 перешёл к установке зависимостей

- Статус: **IN_PROGRESS**.
- Последний подтверждённый state job `160200266324`: Set up job SUCCESS, checkout SUCCESS, Set up Python SUCCESS, Install dependencies IN_PROGRESS; unit tests и последующие проверки PENDING.
- Это прогресс существующего Run #628, повторный запуск не выполнялся.
- Resume: продолжить наблюдать job `160200266324`; после завершения извлечь unit results и `STAGE_C_COLD_START_SWEEP=` output.


### Запись OJ-026 — Run #628 unit tests запущены

- Статус: **IN_PROGRESS**.
- Job `160200266324`: setup, checkout, Python setup и dependency installation завершились SUCCESS; `Run unit tests` теперь IN_PROGRESS; compile, self-repair guard и Gymnasium checker ещё PENDING.
- Следующий шаг: дождаться завершения текущего unit test step, получить итоговый job conclusion и логи с 10-seed Wilson grid. Не запускать повторные тесты.


### Запись OJ-027 — Run #628 обнаружил устаревшее acceptance assertion, полный 10-seed grid получен

- Статус: **unit test step FAILED по одному устаревшему ожиданию; evaluator/Wilson calculations исполнились и вывели полный grid; требуется обновить acceptance point**.
- Run #628 ID `51818675538`, commit `223dff0f5cd5dba3ea3966c0f05701adca49013ad3331e6f5c39585a15cbff1a`; Environment tests job `160200266324`.
- Unit test suite: **144 tests, 1 failure**, 6.865 s. Единственная ошибка: `test_cold_start_threshold_sweep_measures_known_controls_and_novel_cases` по-прежнему требовал FPR=0 при noise 0.005 / threshold 1.4. 10-seed output показал FPR=0.1 (2/20 known controls), поэтому прежнее ожидание от 3-seed test больше не верно. Wilson helper test прошёл; learner-boundary и false-alarm/early-stop regression tests прошли.
- Извлечён полный 10-seed grid; оба methods совпали по detection counts в каждой комбинации:
  - noise 0.005: threshold 1.25 recall 1.0/FPR 0.95; 1.4 recall 1.0/FPR 0.10; 1.45 и 1.5 recall 1.0/FPR 0; 1.6 recall 0.5/FPR 0; 2.0–3.0 recall 0/FPR 0.
  - noise 0.02: threshold 1.25 recall 0.95/FPR 0.65; 1.4 recall 0.85/FPR 0.40; 1.45 recall 0.75/FPR 0.30; 1.5 recall 0.70/FPR 0.25; 1.6 recall 0.50/FPR 0.10; 2.0–3.0 recall 0/FPR 0.
  - noise 0.04: threshold 1.25 recall 0.75/FPR 0.50; 1.4 recall 0.70/FPR 0.50; 1.45 recall 0.65/FPR 0.45; 1.5 recall 0.55/FPR 0.35; 1.6 recall 0.50/FPR 0.25; 2.0 recall 0.15/FPR 0.05; 3.0 recall 0/FPR 0.
- При noise 0.005 threshold 1.45 — корректная zero-FPR/high-recall acceptance point на 10 seeds (20 known + 20 novel): recall=1.0, FPR=0.0. Threshold 1.4 даёт recall=1.0, но 2/20 false positives; их detection step — только 3/3, early-stop count=0. Все false positives в полном grid остаются на последнем действии, early-stop rate=0.
- Wilson 95% intervals рассчитаны. Пример для noise 0.005 / threshold 1.45: recall 20/20, CI [0.839, 1.000]; FPR 0/20, CI [0.000, 0.161]. Нулевой observed FPR при 20 controls не означает доказанный true FPR=0.
- Следующий шаг: заменить stale assertion на threshold 1.45 и отдельно зафиксировать ожидаемое поведение threshold 1.4 (FPR 2/20, all detections at final step, no early stop); повторно запустить только новый commit CI. Не повторять Run #628.
- CI не завершил последующие compile/self-repair/Gymnasium steps, так как unit-test command завершился с exit code 1. Job summary может показывать wrapper conclusion отдельно от step failure; считать run validation неполной/неуспешной до исправления.
- Main/Production, production predictor/threshold, Stage B world, PPO/training, optimizers и checkpoints не менялись.


### Запись OJ-028 — acceptance test обновлён по 10-seed evidence; новый CI ожидается

- Статус: **исправление внесено; CI ещё не проверен**.
- В `test_cold_start_threshold_sweep_measures_known_controls_and_novel_cases` zero-FPR acceptance point перенесён с threshold 1.4 на empirically verified threshold 1.45 при eval noise 0.005.
- Добавлены точные assertions для threshold 1.4: recall 1.0, FPR 0.1 (2/20 known controls), обе false positives на шаге 3/3, early-stop count 0. Threshold 1.45 должен иметь recall 1.0, FPR 0, 20 known и 20 novel trials. Baseline threshold 3.0 остаётся recall 0/FPR 0.
- Test-only commit/current branch code-test SHA `7bde7b730f145ba5dc0f974c28b8fe7f0a2633575ff0b7aaaa872499dca6dccf`.
- Следующий шаг: проверить новый push workflow для commit `7bde7b730f145ba5dc0f974c28b8fe7f0a2633575ff0b7aaaa872499dca6dccf`; Run #628 остаётся неуспешной validation попыткой и не rerun-ится.
- No production/threshold changes; main/Production, Stage B, PPO/training, optimizers и checkpoints не менялись.


### Запись OJ-029 — Run #629 создан для проверки исправленного 10-seed acceptance

- Статус: **IN_PROGRESS**.
- Embodied Agent Run #629, GitHub Actions ID `51818901717`, head commit `7bde7b730f145ba5dc0f974c28b8fe7f0a2633575ff0b7aaaa872499dca6dccf`.
- Сопутствующий ATen CPU Kernel Audit Run #371 ID `51818901600` завершился SKIPPED.
- Следующее действие: проверить Environment tests job Run #629, дождаться unit tests, compile, self-repair guard и Gymnasium checker. Не rerun-ить Run #628.


### Запись OJ-030 — Run #629 setup stage

- Статус: **IN_PROGRESS**.
- Environment tests job ID `160200984485`: setup job и checkout SHA-256 feature branch SUCCESS; Set up Python IN_PROGRESS; dependency installation и все test/compile/guard/checker steps PENDING.
- Unit tests ещё не стартовали. Resume: дождаться того же job `160200984485`, затем извлечь test count и cold-start Wilson JSON. Не создавать повторный запуск.


### Дополнение OJ-027 — итог Run #628 подтверждён через jobs API

- Run #628 Environment tests job `160200266324` имеет окончательный conclusion **FAILURE** (не только step failure). Все остальные 29 PPO/Reptile/MaskablePPO/training/benchmark jobs имеют conclusion SKIPPED.
- Следовательно compile, self-repair guard и Gymnasium checker в Run #628 не выполнялись после unit-test failure; не засчитывать их как успешные.
- Причина единственная и конкретная: устаревшее test assertion на FPR=0 при threshold 1.4; test suite 144 tests, 1 failure. Новый Run #629 проверит скорректированный acceptance.


### Запись OJ-031 — Run #629 перешёл к установке зависимостей

- Статус: **IN_PROGRESS**.
- Job `160200984485`: setup job, checkout и Set up Python завершились SUCCESS; Install dependencies IN_PROGRESS; unit tests и дальнейшие проверки PENDING.
- Следующая точка: ждать завершения dependency installation и unit suite в том же Run #629. Не rerun-ить.


### Запись OJ-032 — Run #629 unit tests запущены

- Статус: **IN_PROGRESS**.
- Job `160200984485`: setup, checkout, Python setup и dependency installation SUCCESS; `Run unit tests` IN_PROGRESS; compile, self-repair guard и Gymnasium checker ещё PENDING.
- Следующий шаг: получить итог unit suite и JSON cold-start metrics из этого же job после завершения; не создавать duplicate run.


### Запись OJ-033 — Run #629 SUCCESS; 10-seed Wilson robustness grid подтверждён

- Статус: **CI SUCCESS; 144 tests прошли; Wilson grid извлечён и проверен**.
- Run #629 ID `51818901717`, commit `7bde7b730f145ba5dc0f974c28b8fe7f0a2633575ff0b7aaaa872499dca6dccf`. Environment tests job `160200984485`: SUCCESS; 144 tests за 5.354 s. Python compile, serverless self-repair main-write guard, Gymnasium checker — SUCCESS.
- Все 29 conditional PPO/Reptile/MaskablePPO/training/benchmark jobs, включая explicit PPO training, завершились SKIPPED. Ни PPO training, ни optimizer updates, ни checkpoint changes не выполнялись.
- Полный cold-start grid выполнен: 3 eval noise × 7 thresholds × 2 methods × 40 trials = 1,680 trials; 20 known controls + 20 novel cases на комбинацию. Wilson 95% intervals для recall/FPR записаны в JSON. Оба methods дали идентичные detection counts/recall/FPR во всех 42 комбинациях; преимущества decomposed variant по cold-start novelty detection не установлено.
- Подтверждённые point estimates (оба methods одинаковы):
  - noise 0.005: threshold 1.25 recall 1.00/FPR 0.95; 1.4 recall 1.00/FPR 0.10; 1.45 и 1.5 recall 1.00/FPR 0; 1.6 recall 0.50/FPR 0; 2.0–3.0 recall 0/FPR 0.
  - noise 0.02: threshold 1.25 recall 0.95/FPR 0.65; 1.4 recall 0.85/FPR 0.40; 1.45 recall 0.75/FPR 0.30; 1.5 recall 0.70/FPR 0.25; 1.6 recall 0.50/FPR 0.10; 2.0–3.0 recall 0/FPR 0.
  - noise 0.04: threshold 1.25 recall 0.75/FPR 0.50; 1.4 recall 0.70/FPR 0.50; 1.45 recall 0.65/FPR 0.45; 1.5 recall 0.55/FPR 0.35; 1.6 recall 0.50/FPR 0.25; 2.0 recall 0.15/FPR 0.05; 3.0 recall 0/FPR 0.
- At noise 0.005 / threshold 1.45: 20/20 novel detections, 0/20 false positives; Wilson 95% recall CI [0.839, 1.000], FPR CI [0.000, 0.161]. Это empirical operating point only for this synthetic family/noise/seed set; zero observed false positives does not prove true FPR=0.
- At noise 0.005 / threshold 1.4: 20/20 novel recall but 2/20 false positives (FPR 0.10, Wilson CI [0.028, 0.301]); both false alarms occurred at step 3/3, early-stop count=0. Across the entire grid all false positives occurred only at the final action; false-positive early-stop count/rate remained zero.
- At noise 0.02/0.04 no tested threshold achieves both high recall and low FPR. Raising threshold suppresses false positives but loses novelty recall sharply. This confirms measurement-noise shift sensitivity and no single global threshold for all three noise regimes.
- Wilson intervals are binomial intervals over repeated scenario-seed trials; the same four synthetic scenarios recur across seeds, so they are not 40 independent mechanic families. Treat intervals as descriptive, not universal/generalization proof.
- Run #628 stale assertion was corrected, not an algorithm failure: 10-seed evidence changed low-noise zero-FPR threshold from 1.4 to 1.45. Run #629 confirms the updated test.
- Section 343 remains open for next gate: address cold-start blind spot on wholly unseen family-c (recall 0 in earlier 3-seed family test), inspect whether the novelty detector can distinguish "unknown visible signature" from "known signature with shifted outcome" without leaking hidden labels; design evaluator-only prior/uncertainty adaptation experiments with controls and held-out families. Keep production predictor and threshold unchanged.
- Work only on `feature/core-evolution`; Main/Production, Stage B world, PPO/training, optimizers and checkpoints unchanged.


### Запись OJ-034 — read-only cold-start prior audit; hierarchical action fallback experiment designed

- Статус: **read-only source audit завершён; следующий evaluator-only experiment спроектирован**.
- Проверен `OnlineTransitionModel.predict()`: статистика и uncertainty привязаны к ключу `(action_token, visible_signature)`. Если signature ранее не встречалась, predictor возвращает mean=0 и `prior_std=0.15`; статистика других visible signatures не используется. Это напрямую объясняет cold-start blind spot family-c.
- `update()` вычисляет novelty по `abs(error) > novelty_absolute_threshold` (0.10) и `abs(error)/energy_uncertainty > novelty_sigma_threshold`, после чего записывает outcome только в локальный `(token, signature)` bucket. Скрытые механики/family_id не нужны для этой логики.
- В family-c known controls имеют эффекты, представленные в обучающих семьях, но новую visible signature. Novel family-c outcomes имеют немного более сильные эффекты. Current per-signature prior не переносит опыт между внешне различными объектами.
- Спроектирован отдельный **evaluator-only hierarchical action-level fallback**: при отсутствии local `(action_token, signature)` observations использовать pooled action-token statistics, агрегированные из обучающих outcome buckets; как только local signature получает собственные observations, использовать local statistics. Aggregation использует только count/mean/M2 обучающих результатов, без family_id, hidden values или evaluator novelty labels.
- Сравнить current signature-local predictor против action-level fallback на тех же 4 family-c scenarios, fixed train noise=0.005, eval noise 0.005/0.02/0.04, 10 paired seeds, thresholds около 0.9–1.5. Метрики: recall/FPR + Wilson CI, early false stops, interactions, MAE, interval coverage. Это исследует перенос статистики между видимыми сигнатурами; не меняет production model, thresholds или world.
- Риск/ограничение: pooled action-level variance может объединять реальные разные механики и стать слишком широкой; fallback может уменьшить false positives ценой пропуска novelty. Нужно сравнить фактические метрики, не предполагать успех.
- Следующий шаг: реализовать изолированный evaluator class/function и тесты в feature branch, затем CI. Не запускать PPO/training/optimizers/checkpoint promotion; Main/Production и Stage B world остаются нетронутыми.


### Запись OJ-035 — evaluator-only action-level fallback sweep добавлен; CI ожидается

- Статус: **код/test изменены; CI ещё не проверен**.
- В `v3_stage_c_comparison.py` добавлен evaluator-only `_ActionLevelFallbackModel`: при отсутствии local `(action_token, visible_signature)` observations predictor временно использует pooled action-token training mean/sample std, агрегированные из per-signature Welford count/mean/M2. При появлении local observations снова используется local model. Это реализовано как отдельный подкласс/копия; production `OnlineTransitionModel` не изменён.
- Pooled variance корректно объединяет within-bucket M2 и between-bucket mean offsets; fallback не использует scenario.family_id, hidden simulator values или expected novelty labels.
- Добавлена `evaluate_action_fallback_sweep()`: current signature-local baseline vs pooled action fallback; 4 family-c cold-start scenarios, train noise 0.005, eval noise 0.005/0.02/0.04, 10 paired seeds, thresholds 0.9–1.5 (7 levels), 40 trials per noise/threshold/method, Wilson 95% recall/FPR intervals, false-stop and interaction/coverage/MAE metrics.
- `_run_trial()` расширен так, чтобы evaluator method `action_fallback_transition` использовал predictor/update loop, не меняя environment/action sequence.
- Tests: проверка pooled public action tokens, fallback prediction на новой visible signature, report flags/no hidden-label leakage, 10-seed trial counts/intervals, detection-step aggregation, duplicate-seed rejection. JSON output tag: `STAGE_C_ACTION_FALLBACK_SWEEP=`.
- Commits: comparison implementation `d9f0a1c48f4a325e0b3a668d6dc76712bfef5be2af954618fbd534417343e649`; tests `ad0b23896ce45bd2c9eaf22c38d773d49debee83b9a522fc785a77205797fb4a`; final comparison cleanup/current code-test SHA `03384409d2dc536442f902521cf2a98dd7665e706e44c64dfd0257d8b89de781`.
- Следующий шаг: проверить push workflow для commit `03384409d2dc536442f902521cf2a98dd7665e706e44c64dfd0257d8b89de781`, дождаться CI и извлечь action-fallback metrics. Не rerun-ить Run #629.
- Only evaluator/test files changed; production predictor/threshold, Stage B world, main/Production, PPO/training, optimizers and checkpoints unchanged.


### Запись OJ-036 — Run #632 создан для action-level fallback sweep

- Статус: **IN_PROGRESS**.
- Embodied Agent Run #632, GitHub Actions ID `51819424326`, head commit `03384409d2dc536442f902521cf2a98dd7665e706e44c64dfd0257d8b89de781`.
- Сопутствующий ATen CPU Kernel Audit Run #382 ID `51819424243` завершился SKIPPED.
- Следующее действие: проверить Environment tests job Run #632, дождаться unit tests, извлечь `STAGE_C_ACTION_FALLBACK_SWEEP=` и завершение compile/self-repair/Gymnasium checks. Не rerun-ить Run #629.


### Запись OJ-037 — Run #632 setup stage

- Статус: **IN_PROGRESS**.
- Environment tests job ID `160202642127`: setup job и checkout SHA-256 feature branch SUCCESS; Set up Python IN_PROGRESS; dependency installation, unit tests, compile, self-repair guard и Gymnasium checker ещё PENDING.
- Unit tests ещё не запускались. Следующая точка: наблюдать этот же job, затем получить metrics/logs. Не создавать повторный workflow.


### Запись OJ-038 — Run #632 перешёл к установке зависимостей

- Статус: **IN_PROGRESS**.
- Job `160202642127`: setup, checkout и Set up Python SUCCESS; Install dependencies IN_PROGRESS; unit tests и последующие проверки PENDING.
- Продолжать наблюдение того же Run #632; не rerun-ить и не считать эксперимент завершённым.


### Запись OJ-039 — Run #632 SUCCESS; action-level fallback metrics извлечены

- Статус: **CI SUCCESS; 147 tests прошли; evaluator sweep полностью выполнен**.
- Run #632 ID `51819424326`, head commit `03384409d2dc536442f902521cf2a98dd7665e706e44c64dfd0257d8b89de781`; Environment tests job `160202642127` SUCCESS. Unit suite: **147 tests, 10.629 s**. Compile PPO v2 candidate scripts, serverless self-repair main-write guard и Gymnasium environment checker — SUCCESS.
- Все 29 conditional PPO/Reptile/MaskablePPO/training/benchmark jobs завершились SKIPPED. Ни PPO training, ни optimizer updates, ни checkpoint changes не выполнялись.
- Action fallback grid: 3 eval noise × 7 thresholds × 2 methods × 40 trials = **1,680 trials**. 4 cold-start scenarios, 10 fixed seeds, 20 known + 20 novel cases per method/threshold/noise. Wilson intervals, detection step, early-stop counts, interactions, MAE, coverage included in CI log JSON `STAGE_C_ACTION_FALLBACK_SWEEP=`.
- **Low noise 0.005:** local-only baseline has severe false positives for lower thresholds: threshold1.4 recall1/FPR0.10; threshold1.5 recall1/FPR0. Fallback at threshold1.1 gives recall1/FPR0, while at threshold1.2 recall falls to0.2/FPR0 and >=1.3 recall0. This is a strong synthetic cold-start improvement at one operating point, but highly threshold-sensitive.
- **Noise 0.02:** fallback reduces FPR compared with local-only across useful mid/high thresholds, but sacrifices recall: threshold1.2 local recall1/FPR0.75 vs fallback recall0.60/FPR0.05; threshold1.3 local0.95/0.50 vs fallback0.35/0.0; threshold1.4 local0.85/0.40 vs fallback0.15/0.0. No high-recall/low-FPR solution.
- **Noise 0.04:** fallback improves FPR at thresholds1.1–1.5 but also lowers recall: threshold1.3 local0.75/FPR0.50 vs fallback0.50/FPR0.20; threshold1.4 local0.70/FPR0.50 vs fallback0.45/FPR0.05; threshold1.5 local0.55/FPR0.35 vs fallback0.30/FPR0.05.
- Pooled fallback has lower MAE than local-only in every reported comparison and 100% interval coverage in this grid; however lower MAE/coverage do not imply better novelty discrimination. It increases early false stops at low thresholds under noise0.02/0.04 (e.g. 14 and 16 known trials respectively at threshold0.9). Thresholds that suppress those false alarms can miss novel cases.
- Interpretation: action-level pooled prior transfers useful prediction magnitude/variance to unseen visible signatures, but overgeneralizes across distinct mechanics and blurs epistemic novelty. It is not a production-ready replacement and must remain evaluator-only. The main scientific result is a calibrated tradeoff, not a win: better prediction error, lower false-positive rate at conservative thresholds, but reduced novelty recall and occasional early false stops.
- Next evaluator-only investigation: separate local-data uncertainty from action-level prior uncertainty and test shrinkage/hierarchical blending (local evidence dominates as it accumulates; pooled prior contributes only with explicit uncertainty penalty). Use same fixed family split/seeds/noise; add ablation against current local and full pooled baselines, Wilson intervals and false-stop metrics. Do not select or promote a production threshold from this synthetic sweep.
- Section 343 remains open. Production `OnlineTransitionModel`, novelty thresholds, Stage B world, main/Production, PPO/training, optimizers and checkpoints unchanged.


### Запись OJ-040 — hierarchical shrinkage evaluator и regression tests добавлены; CI ожидается

- Статус: **код/test изменены; CI ещё не проверен**.
- Добавлен `_HierarchicalShrinkageModel` — evaluator-only predictor, который смешивает локальную статистику `(action_token, visible_signature)` с pooled action prior. Вес локальной статистики `n/(n+kappa)`, prior `kappa/(n+kappa)`; default strength=4.0. Предиктивная дисперсия включает within-source variance и between-mean disagreement, чтобы расхождение local/prior увеличивало uncertainty, а не скрывалось усреднением.
- При отсутствии local observations используется pooled prior; с ростом локальных observations вес local evidence плавно возрастает. Это устраняет резкий переключатель прежнего fallback после первого локального observation.
- Добавлена `evaluate_hierarchical_shrinkage_sweep()`: local-only baseline, full pooled fallback, shrinkage strengths 1/4/8; 3 noise levels (0.005/0.02/0.04), thresholds 1.0/1.2/1.4, 10 paired seeds, 40 trials per cell, Wilson intervals, false-stop/interaction/MAE/coverage metrics. 1,800 trials total.
- Regression tests проверяют веса при 0, 1 и 4 local observations, отсутствие family-label leakage, counts/CI/report flags для всех 45 method-cells. JSON output tag `STAGE_C_HIERARCHICAL_SHRINKAGE_SWEEP=`.
- Commits: implementation `2bce5d33fc2f265f030d014b95ec3b3a9797a21db32bc80df25991e19c2e4feb`; test commit/current code-test SHA `3186259480bc78f99b767dd4f3f4bab9585e309ce2b40682c937f09b9b1569e2`.
- Следующий шаг: проверить push workflow для commit `3186259480bc78f99b767dd4f3f4bab9585e309ce2b40682c937f09b9b1569e2`, дождаться CI, проверить hierarchical metrics и regression tests. Не rerun-ить Run #632.
- Изменения только evaluator/test files в feature branch; production predictor/threshold, Stage B world, main/Production, PPO/training, optimizers и checkpoints unchanged.


### Запись OJ-041 — Run #634 создан для hierarchical shrinkage sweep

- Статус: **IN_PROGRESS**.
- Embodied Agent Run #634, GitHub Actions ID `51819916469`, head commit `3186259480bc78f99b767dd4f3f4bab9585e309ce2b40682c937f09b9b1569e2`.
- Сопутствующий ATen CPU Kernel Audit Run #389 ID `51819916341` завершился SKIPPED.
- Следующее действие: проверить Environment tests job, дождаться 149+ tests и извлечь `STAGE_C_HIERARCHICAL_SHRINKAGE_SWEEP=`. Не rerun-ить Run #632.


### Запись OJ-042 — Run #634 setup stage

- Статус: **IN_PROGRESS**.
- Environment tests job ID `160204229039`: setup job и checkout SHA-256 feature branch SUCCESS; Set up Python IN_PROGRESS; dependency installation, unit tests, compile, self-repair guard и Gymnasium checker PENDING.
- Unit tests ещё не запускались. Продолжать наблюдение того же job, не создавать duplicate workflow.


### Запись OJ-043 — Run #634 наблюдается без продвижения; logs endpoint пока недоступен

- Статус: **IN_PROGRESS; unit tests ещё не начались**.
- Environment tests job `160204229039`: setup job и checkout SUCCESS; Set up Python остаётся IN_PROGRESS; dependency installation и все проверки PENDING. Повторные запросы steps/jobs показывают то же состояние.
- Запрос job logs вернул GitHub API 404 `BlobNotFound` (логи ещё не опубликованы/не доступны); это не свидетельство тестовой ошибки.
- Повторный запуск не выполнялся. Следующее действие: повторно проверить Run #634/job `160204229039`; при завершении получить итог и JSON `STAGE_C_HIERARCHICAL_SHRINKAGE_SWEEP=`. Если setup зависнет/runner завершится без logs, расследовать CI runner/setup отдельно, не объявлять код тестированным.


### Дополнение OJ-043 — Run #634 setup восстановился и перешёл к dependency installation

- Set up Python завершился SUCCESS; Install dependencies теперь IN_PROGRESS. Unit tests, compile, self-repair guard и Gymnasium checker пока PENDING.
- Предыдущий 404 при получении job logs относится к недоступному артефакту на момент запроса; workflow продолжает работать, ошибки тестов не зафиксированы.


### Запись OJ-044 — возобновление наблюдения Run #634

- Статус: **read-only CI polling; Run #634 остаётся незавершённым до подтверждения итогового conclusion**.
- Восстановление контекста в новом чате: проверен конец Part 3; последняя запись OJ-043 подтверждает, что Run #634 (Actions ID `51819916469`), job `160204229039`, перешёл от Python setup к dependency installation. Unit tests и последующие проверки на тот момент ещё PENDING.
- Текущее действие: запросить актуальные jobs/steps того же Run #634, не запускать повторный workflow и не повторять завершённые Runs #629/#632.
- Никаких изменений кода, PPO/training, optimizer updates, checkpoint changes, main или Production в рамках этого read-only шага не выполняется.


### Запись OJ-045 — Run #634 Environment tests job завершён SUCCESS

- Run #634 (Actions ID `51819916469`), job `160204229039`: **completed / SUCCESS**. Все 8 основных шагов завершились SUCCESS: setup, checkout, Python, dependencies, unit tests, compile, self-repair write guard, Gymnasium checker.
- Все 29 conditional PPO/Reptile/MaskablePPO/training/benchmark jobs завершились SKIPPED; это ожидаемое условное поведение, не провал. PPO training не запускался.
- Следующее действие: получить job logs для `160204229039`, извлечь точное число тестов и JSON `STAGE_C_HIERARCHICAL_SHRINKAGE_SWEEP=`; до извлечения метрик эксперимент не считать полностью проанализированным.
- Изменения кода и production model не выполнялись; main/Production/checkpoints не затронуты.


### Запись OJ-046 — Run #634 SUCCESS; hierarchical sweep дал идентичные варианты

- Статус: **CI SUCCESS; 149 tests; метрики извлечены; требуется read-only аудит отсутствия эффекта shrinkage strength**.
- Run #634 ID `51819916469`, commit `3186259480bc78f99b767dd4f3f4bab9585e309ce2b40682c937f09b9b1569e2`; Environment tests job `160204229039` SUCCESS. Unit suite: 149 tests in 8.437 s, OK. Compile, serverless self-repair main-write guard, Gymnasium checker SUCCESS. Все 29 conditional PPO/Reptile/MaskablePPO/training/benchmark jobs SKIPPED.
- Извлечён `STAGE_C_HIERARCHICAL_SHRINKAGE_SWEEP=`: 3 noise levels (0.005/0.02/0.04) × 3 thresholds (1.0/1.2/1.4) × 5 methods × 40 trials = 1,800 trials.
- Критическое наблюдение: `hierarchical_shrinkage_1`, `hierarchical_shrinkage_4`, `hierarchical_shrinkage_8` и `action_fallback_transition` имеют полностью идентичные detection/MAE/coverage/interactions metrics во всех 9 noise-threshold cells. Следовательно, изменяемый shrinkage strength не повлиял на результаты; нельзя утверждать, что hierarchical blending улучшает predictor.
- Action fallback vs online baseline показывает tradeoff: при noise 0.02 / threshold1.2 recall 0.60/FPR0.05 vs online 1.00/0.75; при noise0.04 / threshold1.4 recall0.45/FPR0.05 vs online0.70/0.50. При noise0.04 / threshold1.0 fallback имеет 16 FP, 12 ранних ложных остановок; online имеет 16 FP, 2 ранних остановки. Никакого production selection.
- Следующее действие: read-only audit class `_HierarchicalShrinkageModel`, factory/dispatch и state update path, чтобы выяснить, почему strengths 1/4/8 идентичны fallback. Проверить, создаются ли вообще объекты shrinkage и применяется ли local bucket статистика; не менять production model и не повторять Run #634.
- Все изменения остаются evaluator/test-only; main/Production, PPO/training, optimizers и checkpoints не затронуты.


### Запись OJ-047 — причина нулевого эффекта shrinkage strength найдена в протоколе evaluator

- Статус: **read-only code-path audit; причина подтверждена по текущему коду, требуется проверить детали signature/update перед новым дизайном теста**.
- _HierarchicalShrinkageModel.predict() действительно использует prior_strength в весе local.count / (local.count + prior_strength). Прямой unit test вручную добавляет 1 и 4 local observations и проверяет изменение предсказания.
- Но evaluate_hierarchical_shrinkage_sweep() создаёт один обученный model на method, затем передаёт deepcopy(trained) в _run_trial() для каждого scenario/seed. Внутри _run_trial() каждая trial снова получает отдельный deepcopy(trained_online). Следовательно, local updates одной trial не переходят в следующую trial.
- В COLD_START_EVALUATION_SCENARIOS каждое действие token встречается один раз в трёхшаговой последовательности (sample_raw, process, sample_processed). Поэтому в пределах каждой trial нет повторного наблюдения той же пары (action_token, visible_signature), и local.count остаётся 0 непосредственно перед prediction каждого шага. При local.count==0 shrinkage по коду обязан выродиться в pooled prior независимо от strength. Это объясняет полное совпадение всех strength 1/4/8 с action fallback; это ограничение дизайна evaluator, а не доказанный дефект формулы.
- Следующее действие: проверить OnlineTransitionModel._visible_signature() и update() semantics, затем спроектировать отдельный evaluator для repeated same-signature adaptation / sequential held-out episodes, который реально создаёт local evidence до следующего prediction. Не менять production predictor и не переинтерпретировать Run #634 как проверку динамического shrinkage.
- Main/Production, Stage B world, PPO/training, optimizers и checkpoints unchanged.


### Запись OJ-048 — проект evaluator для реального online shrinkage adaptation

- Статус: **design decision; implementation ещё не выполнена**.
- Причина: текущий cold-start sweep корректно проверяет первое столкновение с новой signature, но не динамическое shrinkage: каждый trial изолирован deepcopy, а внутри короткого action sequence нет повторного `(action_token, visible_signature)`. Strength 1/4/8 поэтому не активируется.
- Новый evaluator-only protocol: для каждой held-out scenario создать отдельную копию train-only prior; последовательно прогнать несколько независимых reset episodes этой же scenario с разными фиксированными seeds, сохраняя один learner state только между episodes данной scenario. Между разными scenarios learner state сбрасывать, чтобы не смешивать скрытые mechanics. Learner получает только обычные observations/actions/measured noisy outcomes; scenario IDs/expected_novelty остаются только evaluator-side.
- Разделить метрики первого столкновения (novelty recall / known-control FPR) и повторных episodes после первого exposure (novelty re-detection / false alarms / MAE / interactions). Не трактовать снижение novelty re-detection на уже изученном novel scenario как снижение first-encounter recall.
- Добавить опцию `_run_trial` сохранять переданный learner state (default остаётся deepcopy для всех старых evaluators), а в hierarchical sweep явно использовать persistent model на уровне scenario. Добавить тесты на сохранение состояния между episodes, reset между scenarios, episode counts и first-vs-post metrics.
- Всё остаётся evaluator/test-only; production predictor/threshold, Stage B world, main/Production, PPO/training, optimizers и checkpoints не меняются.


### Запись OJ-049 — persistent-episode evaluator и regression tests добавлены; CI ожидается

- Статус: **код/test изменены; CI ещё не проверен**.
- В `_run_trial()` добавлен параметр `copy_trained_online` (default `True`, сохраняет старое изолированное поведение всех прежних evaluators). Для нового adaptation evaluator он выставляется в `False`, чтобы learner state сохранялся между episodes одной held-out scenario.
- `evaluate_hierarchical_shrinkage_sweep()` теперь для каждой scenario создаёт отдельную копию train-only model и последовательно прогоняет fixed-seed reset episodes с общим состоянием только внутри этой scenario. Между scenario состояние сбрасывается, скрытые scenario labels не передаются learner.
- Метрики разделены: `first_encounter_metrics` (первый exposure) и `post_adaptation_metrics` (повторные episodes), отдельно novelty detection/false-positive rates, Wilson intervals, MAE и interactions. Для adaptation требуется минимум два seed/episode.
- Добавлены regression tests: persistent state действительно обновляется между двумя episodes при `copy_trained_online=False`, default deepcopy изолирует состояние; sweep reports first/post counts и reset/persistence flags.
- Commits: implementation `68a877475242b3a0662929290e28209f459b5b5274954e630036a9964d3dabff`; tests/current code-test commit `7b3fd4302791e871d93d0bd36d876e7c778c1282db4b7a4eae2a8f6a382bc23f`.
- Следующее действие: проверить push workflow для commit `7b3fd4302791e871d93d0bd36d876e7c778c1282db4b7a4eae2a8f6a382bc23f`; дождаться CI, проверить tests и извлечь новый `STAGE_C_HIERARCHICAL_SHRINKAGE_SWEEP=` с разделёнными first/post adaptation metrics. Не rerun-ить Run #634.
- Все изменения evaluator/test-only; production predictor/threshold, Stage B world, main/Production, PPO/training, optimizers и checkpoints unchanged.


### Запись OJ-050 — Run #636 создан для persistent shrinkage adaptation evaluator

- Статус: **IN_PROGRESS**.
- Embodied Agent Run #636, GitHub Actions ID `51821129619`, head commit `7b3fd4302791e871d93d0bd36d876e7c778c1282db4b7a4eae2a8f6a382bc23f`.
- Сопутствующий ATen CPU Kernel Audit Run #401 ID `51821129376` завершился SKIPPED.
- Следующее действие: проверить Environment tests job того же Run #636 и дождаться unit tests/compile/self-repair/Gymnasium; затем извлечь adaptation metrics. Не запускать повторный workflow.
- Main/Production, PPO/training, optimizers и checkpoints не затронуты.


### Запись OJ-051 — Run #636 setup stage

- Environment tests job ID `160208101547`: setup и checkout SHA-256 feature branch SUCCESS; Set up Python IN_PROGRESS; dependency installation, unit tests, compile, self-repair guard и Gymnasium checker PENDING.
- Unit tests ещё не запускались. Продолжать наблюдение того же Run #636; не создавать duplicate workflow и не считать код проверенным.


### Запись OJ-052 — повторный poll Run #636 без продвижения

- Environment tests job `160208101547` всё ещё IN_PROGRESS на шаге Set up Python; setup и checkout остаются SUCCESS; dependency installation/unit tests/compile/self-repair/Gymnasium всё ещё PENDING.
- Повторный poll того же workflow показал прежнее состояние. Ошибок тестов нет, поскольку unit tests ещё не стартовали; duplicate run не создавался.
- Следующее действие: продолжить наблюдать Run #636, затем извлечь unit test count и persistent adaptation sweep JSON после завершения job.


### Запись OJ-053 — Run #636 остаётся на Python setup; unit tests ещё не начались

- Latest poll после OJ-052: Run #636 / job `160208101547` всё ещё IN_PROGRESS; Set up job, checkout SUCCESS; Set up Python IN_PROGRESS; все дальнейшие steps PENDING.
- Зафиксировано отсутствие unit test execution и отсутствие CI failure. Продолжить только этот run; не повторять предыдущие acceptance runs.


### Запись OJ-054 — Run #636 SUCCESS; persistent shrinkage adaptation metrics extracted

- Run #636 ID `51821129619`, head commit `7b3fd4302791e871d93d0bd36d876e7c778c1282db4b7a4eae2a8f6a382bc23f`; Environment tests job `160208101547` completed SUCCESS. Unit suite: **151 tests in 11.348s, OK**. Compile PPO v2 candidate scripts, serverless self-repair main-write guard, Gymnasium checker all SUCCESS. 29 conditional PPO/Reptile/MaskablePPO/training/benchmark jobs SKIPPED.
- `STAGE_C_HIERARCHICAL_SHRINKAGE_SWEEP=` extracted: 3 noise levels (0.005/0.02/0.04) × 3 thresholds (1.0/1.2/1.4) × 6 methods × 40 trials = **2,160 trials**. Each held-out scenario has 10 episodes; state persists within scenario and resets between scenarios. First encounter totals 4 trials per method/cell (2 known, 2 novel); post-adaptation totals 36 (18 known, 18 novel).
- Strength now demonstrably affects predictions/metrics; prior Run #634 equality was caused by absence of repeated same-signature updates in isolated one-shot trials.
- Main pattern: stronger prior strength increases shrinkage toward action-level prior and generally increases MAE. At noise .005/threshold1.0, hierarchical strength1/4/8 all have first recall1/FPR0; post novelty detection 0.111/0.111/0.278, post FPR0; post MAE 0.0308/0.0615/0.0792 respectively. Action fallback post MAE0.0103; online post MAE0.0056.
- At noise .02/threshold1.2, strength1/4/8 first recall0.5/FPR0; post novelty detection 0/0.111/0.111; post FPR0; post MAE0.0332/0.0638/0.0815. Action fallback post MAE0.0225.
- At noise .04/threshold1.2, hierarchical strengths1/4/8 all first recall0.5 and first FPR1.0 (small first-encounter denominator: 2 known trials); post FPR each 0.0556, post detection 0.1667/0.2222/0.2222, post MAE0.0534/0.0739/0.0900. Action fallback post FPR0.2778, MAE0.0496. Online post FPR0.2222, MAE0.0476.
- At noise .04/threshold1.4, hierarchical strength1/4/8 post FPR0 but post novelty detection only 0.111/0.111/0.167; MAE0.0504/0.0716/0.0880. Conservative behavior trades recall for fewer false alarms.
- Interpretation: this is evidence that persistent hierarchical shrinkage is now exercised and that strength matters, but **no strength is a general winner**. Larger strength can improve post-adaptation novelty detection in some cells while worsening MAE and sometimes false positives; first-encounter estimates are statistically weak (2 controls + 2 novel scenarios). No production selection or threshold tuning justified.
- Next: design a larger paired-seed, per-scenario adaptation experiment with more held-out known/novel scenarios and report paired differences / uncertainty; separately inspect whether prior should influence mean, uncertainty, or both. Keep all work evaluator/test-only. Do not rerun Run #636.
- Main/Production, PPO/training, optimizers and checkpoints unchanged.


### Запись OJ-055 — расширение evaluator на 12 held-out scenarios; CI pending

- По итогам Run #636 выбрано увеличить число независимых visible signatures/held-out scenario families, а не только число seeds: first-encounter выборка из четырёх scenarios (2 known/2 novel) слишком мала.
- Добавлен `EXPANDED_COLD_START_EVALUATION_SCENARIOS`: 12 scenarios на трёх новых видимых сигнатурах (violet/crystalline, silver/fibrous, teal/porous), каждая сигнатура имеет 2 known и 2 novel outcomes. Hidden novelty/family labels остаются evaluator-only; state learner reset между scenario.
- `evaluate_hierarchical_shrinkage_sweep()` теперь принимает optional `evaluation_scenarios`, валидирует уникальные IDs, минимум две видимые сигнатуры и наличие known/novel cases; report содержит scenario counts. Default прежний набор сохранён для совместимости.
- Добавлен regression test, ожидающий first-encounter 12 trials (6 known/6 novel) и post-adaptation 24 trials (12/12) при 3 episodes на scenario; проверяется reset между scenarios.
- Commits: scenario/evaluator `0bb0c2597f2e4c4236b3906043a7e1384018d70972fde2be1ec2c4ee20754823`; tests/current commit `90554153da9988f31ee95fef26a1257098eb44855d4c3c669d12fef4aee40c52`.
- CI ещё не проверен. Следующее действие: проверить workflow для current commit, дождаться tests, затем запустить/извлечь расширенный paired experiment только после CI SUCCESS.
- Run #636 остаётся завершённым и не повторяется. Main/Production, PPO/training, optimizers и checkpoints unchanged.


### Запись OJ-056 — Run #638 запущен; CI на Python setup

- Embodied Agent Run #638, Actions ID `51821491039`, current commit `90554153da9988f31ee95fef26a1257098eb44855d4c3c669d12fef4aee40c52`.
- Environment tests job `160209247370`: Set up job SUCCESS, checkout SUCCESS, Set up Python IN_PROGRESS; dependency installation, unit tests, compile, self-repair guard, Gymnasium checker PENDING.
- Unit tests ещё не запускались; no test result yet. ATen CPU Kernel Audit Run #409 ID `51821490909` is unrelated; do not infer status of embodied tests from it.
- Следующее действие: poll same Run #638; no duplicate workflow. No main/Production/PPO/training/optimizer/checkpoint changes.



### Запись OJ-057 — Run #638 выявил три ошибки в новом expanded evaluator contract

- Run #638 (Actions ID `51821491039`), commit `90554153da9988f31ee95fef26a1257098eb44855d4c3c669d12fef4aee40c52`; Environment tests job `160209247370`: **FAILURE** на unit tests.
- Установлены зависимости успешно; запущено **152 tests in 10.781s**, итог `FAILED (errors=3)`. Три ошибки:
  1. `test_expanded_scenarios_increase_first_encounter_sample_without_cross_family_leakage`: `KeyError: 'scenario_count'` — report не возвращал ожидаемую метаинформацию.
  2. `test_hierarchical_shrinkage_sweep_reports_controlled_metrics`: ValueError, потому что default `COLD_START_EVALUATION_SCENARIOS` намеренно содержит одну visible signature, а новый validator требовал минимум две.
  3. `test_hierarchical_sweep_persists_state_across_episodes_but_reports_first_exposure`: та же несовместимость старого single-signature default с новым validator.
- Read-only аудит реализации выявил дополнительную существенную ошибку: evaluator валидировал пользовательский `scenarios = tuple(evaluation_scenarios)`, но цикл запускал trials по константе `COLD_START_EVALUATION_SCENARIOS`, игнорируя переданный `EXPANDED_COLD_START_EVALUATION_SCENARIOS`. Следовательно, новый expanded test не проверял фактически переданные 12 scenarios; даже после добавления report keys нужно обязательно заменить цикл на `for scenario in scenarios`.
- Исправление по плану: сохранить default single-signature cold-start compatibility (validator требует хотя бы одну сигнатуру; expanded test отдельно проверяет три), использовать переданный набор scenarios во всех trials, добавить в top-level report и per-method metrics корректные `scenario_count`/known/novel scenario counts. Затем rerun CI и проверить точные counts.
- Compile/self-repair/Gymnasium steps были SKIPPED вследствие остановки unit-test step; это не отдельные failures. 29 conditional PPO/Reptile/MaskablePPO/training/benchmark jobs SKIPPED; PPO/training не запускались.
- Изменения пока не внесены. Main/Production, PPO/training, optimizers и checkpoints unchanged.


### Запись OJ-058 — исправлен контракт expanded held-out evaluator

- Исправление внесено только в `experiments/embodied-agent/v3_stage_c_comparison.py`, commit `e7bef8f29f2762663c890f3fed92e9c86a502f59238890accc9c2a51d0418dc3` на `feature/core-evolution`.
- Validator теперь сохраняет совместимость старого default single-signature cold-start набора: требует непустую видимую сигнатуру, а multi-signature coverage проверяется отдельным expanded regression test.
- Главный дефект устранён: hierarchical evaluator теперь действительно итерируется по переданному `evaluation_scenarios`, а не по жёстко заданному `COLD_START_EVALUATION_SCENARIOS`. Это принципиально для проверки всех 12 expanded scenarios и локальной адаптации в каждой из них.
- Добавлены top-level `scenario_count`, `first_encounter_known_scenario_count`, `first_encounter_novel_scenario_count`; per-method metrics также содержат `scenario_count`, `known_scenario_count`, `novel_scenario_count`.
- Следующий шаг: проверить workflow, запущенный новым commit; дождаться unit tests, извлечь JSON и убедиться, что expanded test реально обрабатывает 12 scenarios (при 3 seeds: first encounter 12 trials, 6 known/6 novel; post-adaptation 24 trials, 12/12). Run #638 не повторять.
- Никаких изменений production predictor, main/Production, PPO/training, optimizers или checkpoints.


### Запись OJ-059 — CI Run #639 запущен для исправленного evaluator

- Embodied Agent workflow run ID `51821892496`, head commit `e7bef8f29f2762663c890f3fed92e9c86a502f59238890accc9c2a51d0418dc3`; Environment tests job ID `160210547331`.
- На последнем poll: setup и checkout SUCCESS; Set up Python IN_PROGRESS; dependencies/unit tests/compile/self-repair/Gymnasium PENDING. Unit tests ещё не запускались.
- Run #639 относится к исправлению OJ-058; не запускать дубликат и не rerun-ить Run #638.
- Последующий journal-only commit `d93030867502011c90309f6fa6379038d83269a89aede3385d992e3793e2065e` создал только ATen CPU Kernel Audit run `51821909326` со статусом SKIPPED; отдельного Embodied Agent run для него не найдено.
- Следующее действие: продолжить polling именно Run #639 / job `160210547331`; после завершения проверить unit tests и JSON expanded sweep. Main/Production, PPO/training, optimizers и checkpoints unchanged.


### Запись OJ-060 — Run #639 всё ещё на Python setup; logs ещё не опубликованы

- Повторные запросы jobs/steps для Run #639 (`51821892496`), job `160210547331`, показывают неизменное состояние: setup/checkout SUCCESS; Set up Python IN_PROGRESS; dependency install, unit tests, compile, self-repair guard, Gymnasium PENDING.
- Попытка получить job logs вернула GitHub API 404 `BlobNotFound`; logs ещё не доступны. Это не свидетельствует о сбое тестов.
- Unit tests пока не стартовали; код исправления не прошёл CI и не считается проверенным. Продолжать наблюдение того же Run #639, не создавать duplicate.
- Изменений кода в этой записи нет. Main/Production, PPO/training, optimizers и checkpoints unchanged.


### Запись OJ-061 — Run #639 успешно проверил исправленный evaluator

- Embodied Agent Run #639, workflow ID `51821892496`, commit `e7bef8f29f2762663c890f3fed92e9c86a502f59238890accc9c2a51d0418dc3`; Environment tests job `160210547331`: **SUCCESS**.
- Unit tests: **152 tests in 9.530s — OK**. Новая regression проверка `test_expanded_scenarios_increase_first_encounter_sample_without_cross_family_leakage` — OK.
- Compile PPO v2 candidate scripts — SUCCESS; serverless self-repair write guard — SUCCESS; Gymnasium checker — SUCCESS.
- 29 conditional PPO v2/Reptile/MaskablePPO/training/benchmark jobs SKIPPED по условиям workflow; обучение и checkpoint changes не выполнялись.
- Важно: основной напечатанный `STAGE_C_HIERARCHICAL_SHRINKAGE_SWEEP` в этом run использовал default 4-scenario cold-start набор (2 known + 2 novel), 10 seeds = 40 trials per method. Это НЕ широкая 12-сценарная оценка. Расширенный 12-scenario набор проверен отдельным regression test на 3 seeds: 12 first-encounter trials (6 known/6 novel), 24 post-adaptation trials (12/12) для каждого проверяемого hierarchical метода; state reset between scenarios подтверждён.
- Наблюдаемые default-sweep результаты показывают trade-off между prior strength, novelty recall, false positives и prediction error; универсальный победитель не установлен. Не переносить результаты default 4-scenario sweep на 12 сценариев.
- Следующий этап: добавить отдельный широкофакторный expanded sweep с 12 scenarios, 10 seeds и явным JSON marker; evaluator-only, без изменения production predictor.
- Main/Production, PPO/training, optimizers и checkpoints unchanged.


### Запись OJ-062 — добавлен полный expanded Stage C sweep (ожидает CI)

- В test-only файл `experiments/embodied-agent/test_v3_stage_c_family_generalization.py` добавлен отдельный широкофакторный regression/experiment test, commit `368b52e25aa51a6165aa7f7bc08a03f2b56633258f8dac71a6868043797ec3c0` на `feature/core-evolution`.
- Полная сетка: 12 held-out scenarios (3 visible signatures × 2 known + 2 novel each), 10 fixed seeds per scenario, 3 noise levels (0.005/0.02/0.04), 3 thresholds (1.0/1.2/1.4), methods online/action-fallback/hierarchical strengths 1/4/8. Ожидается 120 trials per method/grid cell; first encounter 12 (6/6), post-adaptation 108 (54/54); суммарно **5,400 trials** (3 noise × 3 thresholds × 5 methods × 120 trials); 16,200 — это максимальное число interaction slots при лимите 3 interactions на trial, а не число отдельных trials.
- Test печатает полный machine-readable marker `STAGE_C_EXPANDED_HIERARCHICAL_SHRINKAGE_SWEEP=` и утверждает scenario/trial counts, first/post adaptation split, state persistence/reset, interaction budget, и отсутствие скрытых evaluator labels у learner/изменения production predictor.
- Это evaluator-only тест/эксперимент; production predictor, main/Production, PPO/training, optimizers и checkpoints не меняются.
- Следующий шаг: проверить CI run для commit `368b52e...`, дождаться результата теста, затем разобрать expanded JSON с доверительными интервалами. Не считать эксперимент завершённым до получения marker и успешных проверок.


### Запись OJ-063 — expanded full-grid Run #640 запущен

- Embodied Agent workflow ID `51822224005`, commit `368b52e25aa51a6165aa7f7bc08a03f2b56633258f8dac71a6868043797ec3c0`; Environment tests job `160211607017`.
- На последней проверке job IN_PROGRESS: setup SUCCESS, checkout IN_PROGRESS, остальные steps PENDING. Unit tests и full expanded sweep ещё не запускались.
- Run #640 — первый CI, который должен исполнить полный 12-scenario × 10-seed expanded grid (5,400 trials / до 16,200 interaction slots). Ждать именно его; не создавать duplicate.
- PPO/Reptile/training jobs не запускались; main/Production, optimizers и checkpoints unchanged.


### Запись OJ-064 — Run #640 успешно завершил expanded Stage C sweep; исправлена арифметика trial count

- Embodied Agent Run #640, workflow ID `51822224005`, commit `368b52e25aa51a6165aa7f7bc08a03f2b56633258f8dac71a6868043797ec3c0`; Environment tests job `160211607017`: **SUCCESS**.
- Unit tests: **153 tests in 16.949s — OK**. Новый `test_expanded_hierarchical_sweep_reports_full_noise_threshold_strength_grid` выполнен и напечатал полный JSON marker `STAGE_C_EXPANDED_HIERARCHICAL_SHRINKAGE_SWEEP=`.
- Compile PPO v2 candidate scripts — SUCCESS; serverless self-repair main-write guard — SUCCESS; Gymnasium checker для default/meta/held-out tasks — SUCCESS.
- 29 conditional PPO v2/Reptile/MaskablePPO/training/benchmark jobs SKIPPED по условиям workflow. Это ожидаемые условные jobs, не ошибки; PPO/training/optimizer/checkpoint work не запускался.
- Важная коррекция арифметики OJ-062/OJ-063: фактическая сетка = 3 noise × 3 thresholds × 5 methods × 120 trials = **5,400 trials**. Число **16,200** — максимум interaction slots при 3 взаимодействиях на trial, а не число trials. По mean_interactions из всех 45 method/cell записей суммарно исполнено **15,636 interactions**.
- Полный эксперимент подтвердил: 12 held-out scenarios, 10 seeds; в каждой method/cell записи 120 trials (60 known/60 novel), first encounter 12 (6/6), post-adaptation 108 (54/54). Learner не получал hidden family labels или expected novelty labels; state persisted within scenario и reset between scenarios; production predictor не изменялся.
- Equal-weight средние по 9 noise/threshold cells (это descriptive summary, не pooled confidence interval):
  - `hierarchical_shrinkage_1`: overall novelty recall 0.1111, FPR 0.0500, early-stop rate 0.0333, MAE 0.0453; post-adaptation detection 0.0802, FPR 0.0185, MAE 0.0383.
  - `hierarchical_shrinkage_4`: recall 0.1611, FPR 0.0667, early-stop 0.0444, MAE 0.0705; post detection 0.1358, FPR 0.0370, MAE 0.0658.
  - `hierarchical_shrinkage_8`: recall 0.1889, FPR 0.0833, early-stop 0.0444, MAE 0.0862; post detection 0.1667, FPR 0.0556, MAE 0.0830.
  - `action_fallback_transition`: recall 0.1167, FPR 0.1111, early-stop 0.0667, MAE 0.0348; post detection/FPR 0.0864/0.0864, MAE 0.0266.
  - `online_transition`: recall 0.1611, FPR 0.1389, early-stop 0.0333, MAE 0.0360; post detection/FPR 0.0741/0.0741, MAE 0.0253.
- Interpretation: prior strength increases novelty detection on average, but also increases FPR and prediction error; strength 1 has the lowest hierarchical FPR/MAE, strength 8 the highest recall, with no universal winner. Fallback/online baselines have lower MAE but materially lower post-adaptation novelty detection than stronger hierarchical priors in aggregate. All decisions remain evaluator-only; no production tuning is justified yet.
- Noise/threshold interactions are substantial: at noise 0.04 and threshold 1.2, hierarchical strengths 1/4/8 post-adaptation novelty detection = 0.1667/0.2222/0.2222, FPR = 0.0556 for all three; at threshold 1.4, FPR=0 for all three but detection falls to 0.1111/0.1111/0.1667. At noise 0.005, threshold 1.0, strength 8 post detection reaches 0.2778 with zero FPR, while strengths 1/4 are 0.1111; at threshold 1.2/1.4 all hierarchical detection is zero. This confirms no robust universal threshold from this synthetic grid.
- First-encounter estimates are based on only 6 known + 6 novel trials per method/cell and have wide Wilson intervals; post-adaptation denominators are 54 known + 54 novel. Per-cell Wilson intervals are included in the JSON marker. Results remain synthetic, limited to 3 visible signatures and 12 held-out scenarios; do not generalize to real-world novelty detection.
- Next research step: inspect per-visible-signature results and paired seed-level outcomes to determine whether aggregate differences are driven by one signature or a few seeds; then design a further held-out signature/noise-shift experiment if warranted. Keep evaluator/test-only; do not tune production predictor, run PPO/training/optimizer, or promote checkpoints.
- Main/Production, browser simulation, V2, source/recovery checkpoints unchanged. Current branch remains `feature/core-evolution`.


### Запись OJ-065 — расширена диагностика Stage C по visible signatures и seeds; Run #641 queued

- После анализа Run #640 установлено, что сводка агрегировала 12 held-out scenarios, но не показывала разбивку по трём visible signatures и отдельным fixed seeds. Чтобы проверить, не вызван ли общий trade-off одной сигнатурой/несколькими seeds, evaluator-only report расширен.
- В `experiments/embodied-agent/v3_stage_c_comparison.py` добавлен набор `BROAD_COLD_START_EVALUATION_SCENARIOS`: 24 scenarios на 6 distinct visible signatures (3 прежние + copper/striated, obsidian/layered, ivory/veined), по 2 known и 2 novel outcomes на signature. Добавлены per-visible-signature метрики (overall, first encounter, post adaptation) и per-seed breakdown для paired fixed seeds; learner по-прежнему не получает hidden family/novelty labels.
- В `test_v3_stage_c_family_generalization.py` добавлен `test_broad_hierarchical_sweep_reports_signature_and_seed_breakdowns`: 3 noise × 3 thresholds × 5 methods × 240 trials = **10,800 trials**; each method/cell 120 known + 120 novel; first encounter 24 (12/12), post-adaptation 216 (108/108); per signature 40 trials (20/20), per seed 24 (12/12). Проверяются state persistence/reset, interaction budget и отсутствие изменений production predictor.
- Commits на `feature/core-evolution`: evaluator/per-signature aggregation `b813f073ab1e4107bac7fd02494adf85840344b41df6f784c2f554baee6772b8`; syntax correction `afecdc174e42dc841724b888bc9d8cb0152a8434978ee6b899eb5b7280fe50c7`; broad test `c31215614f58b664104b622f1fa837388bb5ea10cda16c71b1a61e099c025df2`; test import `514295b26ac4d986bb394e2bdfb96c3013b09cff7c0837143d13c091f6988f90`.
- Run #641 Embodied Agent workflow ID `51822813951` для commit `514295b26ac4d986bb394e2bdfb96c3013b09cff7c0837143d13c091f6988f90` обнаружен со статусом **QUEUED**. Не запускать дубликат; следующее действие — poll этого workflow и проверить полный CI.
- Последний подтверждённый baseline остаётся Run #640: 153 tests SUCCESS и 5,400 trials (15,636 actual interactions); арифметика 16,200 max interaction slots, не trial count, исправлена в OJ-064.
- Новая broad signature/seed sweep ещё НЕ запускалась/не подтверждена. Не объявлять тест завершённым до получения CI SUCCESS и marker `STAGE_C_BROAD_SIGNATURE_SEED_SWEEP=`.
- Только evaluator/tests; main/Production, browser simulation, V2, PPO/training, optimizers и source/recovery checkpoints unchanged.


### Дополнение OJ-065 — Run #641 перешёл из QUEUED в IN_PROGRESS

- Poll workflow `51822813951`: Environment tests job `160213466860` IN_PROGRESS; setup SUCCESS, checkout SUCCESS, Set up Python IN_PROGRESS; dependency install, unit tests, compile, self-repair guard, Gymnasium checker ещё PENDING.
- Unit tests ещё не запускались. Продолжать polling того же job; duplicate не создавать.


### Дополнение OJ-065 — polling Run #641, 2026-12-25

- Повторная проверка workflow `51822813951`, job `160213466860`: Set up Python SUCCESS, Install dependencies SUCCESS, Unit tests IN_PROGRESS; compile, self-repair write guard, Gymnasium checker ещё PENDING.
- Попытка получить job logs пока вернула GitHub/Azure Blob 404 `BlobNotFound`; это недоступность архива логов на текущем этапе, не свидетельство провала тестов.
- Повторный fetch job steps подтвердил, что unit tests всё ещё IN_PROGRESS. Не создавать повторный workflow; продолжить polling этого же Run #641 и повторить получение logs после завершения шага.


### Запись OJ-066 — Run #641 SUCCESS; аудит выявил недостаточную вариативность шести signature families

- Embodied Agent Run #641, workflow ID `51822813951`, commit `514295b26ac4d986bb394e2bdfb96c3013b09cff7c0837143d13c091f6988f90`; Environment tests job `160213466860`: **SUCCESS**.
- Unit tests: **154 tests in 24.623s — OK**. PPO v2 candidate scripts compile SUCCESS; serverless self-repair main-write guard SUCCESS; Gymnasium checker SUCCESS. 29 conditional PPO/Reptile/MaskablePPO/training/benchmark jobs SKIPPED; никаких training/optimizer/checkpoint actions не было.
- Full marker `STAGE_C_BROAD_SIGNATURE_SEED_SWEEP=` получен. 24 scenarios × 10 episodes × 3 noise × 3 thresholds × 5 methods = **10,800 trials**; each method/cell 240 trials (120 known/120 novel), first encounter 24 (12/12), post-adaptation 216 (108/108). Six signatures, hidden family and expected novelty labels not used by learner; production predictor unchanged.
- Equal-weight means across 9 noise/threshold cells:
  - hierarchical strength 1: recall 0.1111, FPR 0.0500, early-stop 0.0333, MAE 0.0453; post detection 0.0802, post FPR 0.0185, post MAE 0.0383.
  - strength 4: recall 0.1611, FPR 0.0667, early-stop 0.0444, MAE 0.0705; post detection 0.1358, post FPR 0.0370, post MAE 0.0658.
  - strength 8: recall 0.1889, FPR 0.0833, early-stop 0.0444, MAE 0.0862; post detection 0.1667, post FPR 0.0556, post MAE 0.0830.
  - action fallback: recall 0.1167, FPR 0.1111, early-stop 0.0667, MAE 0.0348; post detection/FPR 0.0864/0.0864, post MAE 0.0266.
  - online: recall 0.1611, FPR 0.1389, early-stop 0.0333, MAE 0.0360; post detection/FPR 0.0741/0.0741, post MAE 0.0253.
- **Critical audit caveat:** the six broad signatures are not six independent mechanic families in terms of hidden dynamics. Inspection of `BROAD_COLD_START_EVALUATION_SCENARIOS` lines 665–695 showed that every signature reuses exactly the same four parameter tuples: known H1 `(-0.10, +0.20, 0.05)`, known H2 `(-0.10, -0.20, 0.05)`, novel H1 `(+0.15, +0.24, 0.06)`, novel H2 `(+0.15, -0.24, 0.06)`; only appearance/surface_hint/family_id differ. Thus identical per-signature metrics are expected from cloned dynamics and fixed seed schedule. Run #641 validates repeated cold-start under six unseen visual tokens, but does **not** establish generalization across heterogeneous hidden mechanic families. Do not claim it does.
- Next: build a corrected evaluator-only six-signature grid with known controls still matching training H1/H2, but novel transition parameters varying by signature (raw effect, processed effect, processing cost); add tests asserting novel parameter tuples are distinct and per-signature breakdown is present. Keep the same 10-seed/3-noise/3-threshold/5-method grid unless runtime becomes excessive. Do not alter production predictor or select prior strength.
- Journal status: this entry records the correction explicitly; the previous OJ-065 wording “six distinct signatures” must be understood as visual signatures, not distinct hidden dynamics.
- Main/Production, browser simulation, V2, PPO/training/optimizer, source/recovery checkpoints unchanged. Current branch `feature/core-evolution`.


### Запись OJ-067 — исправлена вариативность held-out mechanics; Run #642 ожидается

- На основании аудита Run #641 исправлена генерация `BROAD_COLD_START_EVALUATION_SCENARIOS`: шесть визуальных signatures теперь имеют шесть разных novel mechanic parameter tuples (raw effect, processed magnitude, processing cost), а known H1/H2 controls остаются точно равны training transitions. Это устраняет дублирование механик, из-за которого все per-signature метрики Run #641 были одинаковыми.
- Новые family parameters: violet (0.08, 0.12, 0.07), silver (0.12, 0.16, 0.08), teal (0.16, 0.24, 0.06), copper (0.20, 0.28, 0.09), obsidian (0.24, 0.14, 0.10), ivory (0.28, 0.30, 0.04); для каждого novel processed H1/H2 используются противоположные знаки. Hidden family/novelty labels остаются только у evaluator.
- Добавлен unit test `test_broad_cold_start_families_have_distinct_hidden_novel_mechanics`, проверяющий шесть различных novel tuples, четыре сценария на семью и точное соответствие known controls тренировочным H1/H2.
- Основной 10,800-trial grid и per-visible-signature/per-seed reporting сохранены; production predictor не менялся.
- Commits: scenario mechanics `588cfa124f241122a68fde53cd895168f2a95feab52a693db3aeb8cf8617a029`; test/assertions `978832d3e379437447b04e4e8cc67e63eb286ea0a3c3326ad687c9e95712d104`.
- Следующий CI должен проверить изменённую сетку и напечатать marker `STAGE_C_BROAD_SIGNATURE_SEED_SWEEP=`. До его SUCCESS считать broad heterogeneous experiment pending; Run #641 не подменять им.
- Только evaluator/tests на `feature/core-evolution`; Main/Production, PPO/training/optimizer и checkpoints unchanged.


### Дополнение OJ-067 — Run #642 CI стартовал

- Embodied Agent workflow ID `51823314523`, commit `978832d3e379437447b04e4e8cc67e63eb286ea0a3c3326ad687c9e95712d104`; Environment tests job `160215086512`: IN_PROGRESS.
- Job setup и checkout SUCCESS; Set up Python IN_PROGRESS; dependency install, unit tests, compile, self-repair guard, Gymnasium checker PENDING.
- ATen CPU Kernel Audit run `51823314405` SKIPPED (не связан с evaluator tests). Не запускать duplicate; дождаться Run #642.



### Запись OJ-068 — Run #642 выявил ошибку диапазона; исправлены параметры evaluator-only

- Run #642, workflow `51823314523`, commit `978832d3e379437447b04e4e8cc67e63eb286ea0a3c3326ad687c9e95712d104`, Environment tests job `160215086512`: **FAILURE**. Unit suite: 155 tests, 1 error. Единственная ошибка — `test_broad_hierarchical_sweep_reports_signature_and_seed_breakdowns`: один из новых novel scenarios передал `processed_effect` за пределами контракта мира `[-0.25, 0.25]`; `V3StageBFilterWorld.__init__` отклонил значение.
- Новая проверка `test_broad_cold_start_families_have_distinct_hidden_novel_mechanics` прошла; остальные unit tests в логе также завершились успешно. Ошибка вызвана не моделью/метриками, а несоблюдением диапазона входных данных в новой сетке.
- В `BROAD_COLD_START_EVALUATION_FAMILIES` скорректированы только evaluator test data, чтобы сохранить шесть уникальных novel parameter tuples и уложить все processed magnitudes в разрешённый диапазон: teal 0.24→0.20, copper 0.28→0.22, ivory 0.30→0.25. Значения raw effect и processing cost не менялись; known controls остались идентичными training H1/H2. Все novel processed magnitudes теперь ≤0.25.
- Fix commit на `feature/core-evolution`: `55180b7c9cc6fd9b59a2d03a111d997d8bf36e56e05f8f4408210234911860f0` (`Keep heterogeneous Stage C scenarios within world bounds`). Production predictor, Main/Production, PPO/training/optimizer и checkpoints не менялись.
- Run #642 sweep marker был напечатан, но job завершился failure; считать полный heterogeneous sweep невалидированным до успешного CI повторного запуска на fix commit и проверки marker/метрик.
- Проверка workflow runs по fix commit пока не вернула новый run ни для `push`, ни для `pull_request`; требуется повторно проверить Actions и при необходимости инициировать только допустимый CI retry. Не запускать training или optimizer.


### Дополнение OJ-068 — Run #647 запущен на исправленном commit

- После push fix commit `55180b7c9cc6fd9b59a2d03a111d997d8bf36e56e05f8f4408210234911860f0` GitHub Actions создал Embodied Agent workflow **Run #647**, ID `51823708055`; Environment tests job `160216336049` сейчас **IN_PROGRESS**.
- Это новый CI на исправленном наборе сценариев; Run #642 не перезапускался и остаётся историческим failure. ATen CPU Kernel Audit run `51823707954` ожидаемо SKIPPED.
- Продолжить polling только Run #647/job `160216336049`; после завершения проверить unit tests, compile, self-repair guard, Gymnasium checker и полный marker `STAGE_C_BROAD_SIGNATURE_SEED_SWEEP=`. Heterogeneous sweep остаётся pending до CI SUCCESS.


### Запись OJ-069 — Run #647 выявил второй диапазонный дефект; запущен Run #648

- Run #647, workflow `51823708055`, commit `55180b7c9cc6fd9b59a2d03a111d997d8bf36e56e05f8f4408210234911860f0`, Environment tests job `160216336049`: **FAILURE**, 155 tests, 1 error. Исправление processed_effect из OJ-068 сработало, но traceback выявил аналогичное ограничение для `raw_effect`: мир требует `[-0.25, 0.25]`, а ivory family задавала raw_effect 0.28. Тест уникальности шести novel tuples прошёл; sweep test остановился на проверке конструктора мира.
- В evaluator-only сценариях raw_effect ivory изменён с 0.28 на 0.24. Все шесть novel tuples остаются различными по совокупности raw effect / processed magnitude / processing cost; все raw и processed magnitudes теперь в диапазоне [-0.25, 0.25]. Training controls не изменены.
- Fix commit: `d7649edf38d49ee48ab8a9e27cf8f213727132d8c811843143dc111011465a77` (`Keep Stage C raw effects within world bounds`).
- Новый CI **Run #648**, workflow ID `51823991010`, head commit `d7649edf38d49ee48ab8a9e27cf8f213727132d8c811843143dc111011465a77`: QUEUED на момент записи. ATen audit run `51823990855` SKIPPED как ожидается.
- Следующее действие: poll только Run #648; после завершения получить logs, проверить 155+ tests, все post-test checks и marker `STAGE_C_BROAD_SIGNATURE_SEED_SWEEP=`. Heterogeneous broad sweep пока не считать подтверждённым. Main/Production, production predictor, PPO/training/optimizer и checkpoints не менялись.


### Запись OJ-070 — Run #648 SUCCESS; heterogeneous Stage C sweep впервые подтверждён

- Embodied Agent Run #648, workflow ID `51823991010`, head commit `d7649edf38d49ee48ab8a9e27cf8f213727132d8c811843143dc111011465a77`; Environment tests job `160217229485`: **SUCCESS**.
- Unit suite: **155 tests in 18.849s — OK**. Новый тест `test_broad_cold_start_families_have_distinct_hidden_novel_mechanics` прошёл. Компиляция PPO v2 candidate scripts — SUCCESS; serverless self-repair main-write guard — SUCCESS (`SELF_REPAIR_MAIN_WRITE_GUARD_PASSED`); Gymnasium checker default/meta/held-out tasks — SUCCESS.
- Полный marker `STAGE_C_BROAD_SIGNATURE_SEED_SWEEP=` получен и JSON разобран. Сетка: 24 scenarios × 10 episodes × 3 noise levels (0.005/0.02/0.04) × 3 thresholds (1.0/1.2/1.4) × 5 methods = **10,800 trials**. На method/cell — 240 trials (120 known/120 novel); first encounter — 24 (12/12); post-adaptation — 216 (108/108); на visible signature — 40 trials (20/20); на seed — 24 trials (12/12).
- Learner не получал hidden family labels и expected novelty labels; state сохранялся между эпизодами внутри сценария и сбрасывался между сценариями. JSON подтверждает `production_predictor_modified=false`. Корректированные шесть novel mechanics остаются разными по полному tuple raw effect / processed magnitude / processing cost, при этом все raw/processed значения соблюдают world bounds [-0.25, 0.25], а known controls совпадают с training H1/H2.
- Equal-weight means across 9 noise/threshold cells (descriptive averages, не pooled confidence intervals):
  - `hierarchical_shrinkage_1`: recall **0.1231**, FPR **0.0500**, early-stop **0.0333**, MAE **0.0449**; post-adaptation detection **0.0813**, FPR **0.0185**, MAE **0.0390**.
  - `hierarchical_shrinkage_4`: recall **0.1630**, FPR **0.0667**, early-stop **0.0444**, MAE **0.0690**; post detection **0.1255**, FPR **0.0370**, MAE **0.0651**.
  - `hierarchical_shrinkage_8`: recall **0.2241**, FPR **0.0833**, early-stop **0.0444**, MAE **0.0842**; post detection **0.1934**, FPR **0.0556**, MAE **0.0815**.
  - `action_fallback_transition`: recall **0.1296**, FPR **0.1111**, early-stop **0.0667**, MAE **0.0347**; post detection **0.0885**, FPR **0.0864**, MAE **0.0279**.
  - `online_transition`: recall **0.1565**, FPR **0.1389**, early-stop **0.0333**, MAE **0.0359**; post detection **0.1029**, FPR **0.0741**, MAE **0.0271**.
- Per-signature analysis confirms that the new heterogeneous family grid no longer produces cloned metrics. For `hierarchical_shrinkage_8`, mean recall across 9 cells varied sharply: copper/striated **0.3222**, ivory/veined **0.4000**, obsidian/layered **0.3667**, silver/fibrous **0.0722**, teal/porous **0.1556**, violet/crystalline **0.0278**. FPR was 0.0833 for each signature in this equal-cell aggregation. This is evidence of strong signature/family sensitivity in this synthetic evaluator, not proof of general real-world generalization.
- Interpretation: higher hierarchical prior strength improves average novelty recall, but increases FPR and MAE; strength 1 has the lowest hierarchical FPR/MAE, strength 8 the highest recall. The sharp per-signature spread shows that a single prior strength is not uniformly effective across heterogeneous mechanics. Online/fallback baselines have lower MAE but higher false-positive rates and lower aggregate post-adaptation detection. **No universal winner or production-ready threshold is established.** Keep all results evaluator-only; do not change production predictor based on this sweep.
- Conditional PPO/Reptile/MaskablePPO/training/benchmark jobs were SKIPPED by workflow conditions; expected, not test failures. No PPO training, optimizer, or checkpoint promotion was performed. Main/Production, browser simulation, V2, source/recovery checkpoints remain unchanged; current work remains on `feature/core-evolution`.
- Next research step: inspect per-seed and per-noise/per-threshold slices to identify whether the family sensitivity is stable across seeds or driven by particular combinations; then design a further held-out family/noise-shift validation with pre-registered acceptance criteria. Keep changes evaluator/test-only; do not tune production predictor or launch training/optimizer.


### Запись OJ-071 — аудит выявил смешение seed и позиции адаптационного эпизода в Stage C evaluator

- После Run #648 выполнена read-only проверка цикла `evaluate_hierarchical_shrinkage_sweep` (строки 863–877) и агрегации per-seed metrics (955–962).
- Выявлена методологическая проблема: для каждого scenario один и тот же `seed_list` одновременно задаёт RNG seed и порядок последовательных эпизодов адаптации. `adaptation_episode_index` присваивается через `enumerate(seed_list)`; следовательно seed 11 всегда является первым cold-start эпизодом, seed 23 — вторым, и т.д. Модель сохраняет состояние между этими эпизодами.
- Поэтому `first_encounter_metrics` фактически описывает только первый элемент seed list, а `post_adaptation_metrics` — остальные позиции той же цепочки. Поле `per_seed_metrics` не является независимым seed-replication audit: каждый seed одновременно привязан к своей позиции адаптации. Сравнение показателей между seed нельзя интерпретировать как чистую оценку межseed variance; возможное различие смешано с learning/adaptation order.
- Run #648 остаётся валидным для описательной оценки одной последовательности повторных эпизодов с меняющимися RNG seeds на каждом эпизоде, а также для per-visible-signature агрегатов. Однако seed-level variance и независимую воспроизводимость по seed на его основании утверждать нельзя. OJ-070 следует читать с этой оговоркой; его aggregate/per-signature metrics не отменяются.
- Следующее evaluator-only исправление: разделить независимые replication seeds и episode index. Для каждого scenario и replication создавать свежую копию обученного predictor; внутри replication выполнять фиксированное число последовательных эпизодов с детерминированными, отличными RNG seeds; состояние сохранять только внутри этой replication и сбрасывать между replication/scenario. Отдельно агрегировать `per_adaptation_episode_metrics` (по позиции эпизода) и `per_replication_metrics` (по независимой цепочке), чтобы first encounter не совпадал с одним конкретным RNG seed.
- Добавить unit assertions для reset/persistence, числа trials на replication/episode, равномерного распределения known/novel и отсутствия утечки hidden labels. Production predictor не менять.
- Run #648 и OJ-070 не переписывать задним числом; новый эксперимент должен получить отдельный Run ID и собственные acceptance checks. Только evaluator/tests на `feature/core-evolution`; Main/Production, PPO/training/optimizer и checkpoints unchanged.


### Запись OJ-072 — evaluator разделяет независимые replications и последовательные adaptation episodes; Run #650 pending

- По результатам OJ-071 исправлен только evaluator `evaluate_hierarchical_shrinkage_sweep` в `experiments/embodied-agent/v3_stage_c_comparison.py`: параметр `episodes_per_replication` отделяет число независимых цепочек от числа последовательных эпизодов внутри каждой цепочки.
- Для каждой пары scenario/replication теперь создаётся отдельная deepcopy обученной модели; состояние сохраняется только между эпизодами одной replication и сбрасывается между независимыми replications и scenarios. RNG seed эпизода детерминированно строится из replication seed и adaptation episode index (`replication_seed + episode_index * 1000003`; один seed больше не является одновременно независимой репликацией и номером адаптационного шага.
- Отчёт теперь отдельно содержит `per_replication_metrics` и `per_adaptation_episode_metrics`; `first_encounter_metrics` агрегирует первый эпизод каждой независимой replication, `post_adaptation_metrics` — последующие эпизоды. Добавлены поля replication_count, episodes_per_replication и model_state_reset_between_replications.
- Обновлены evaluator tests: controlled sweep оставляет одну episode на replication; state-persistence test использует 3 replications × 3 episodes; expanded-family test — 3 × 3; expanded full grid — 5 × 2; broad heterogeneous grid — **5 independent replications × 8 sequential episodes** на каждую scenario.
- Ожидаемая broad-grid арифметика после изменения: 24 scenarios × 5 replications × 8 episodes × 3 noise × 3 thresholds × 5 methods = **43,200 trials**. На method/cell 960 trials (480 known/480 novel), first encounter 120 (60/60), post-adaptation 840 (420/420); per signature 160 (80/80), first 20, post 140; per replication 192 (96/96); per adaptation episode 120 (60/60). Эти числа пока являются test expectations, не подтверждёнными результатами.
- Commits на `feature/core-evolution`: evaluator implementation `1a043072f3dc726d5b560f3ee81b4bdc72b83b10a1b71187daa88b145a877f6c`; updated tests `7af6eefe37674b6dfa4231e5ae46a820006cfc57bbd5d5efebcdfa0b879ee23b`.
- Новый Embodied Agent CI **Run #650**, workflow ID `51824745308`, head commit `7af6eefe37674b6dfa4231e5ae46a820006cfc57bbd5d5efebcdfa0b879ee23b`: **IN_PROGRESS** на момент записи. ATen CPU Kernel Audit run `51824745239` ожидаемо SKIPPED.
- Следующее действие: poll только Run #650; при успехе проверить полный unit suite, новый marker, trial counts и раздельные replication/episode summaries. При failure исправлять только evaluator/test код, затем повторять CI. Не запускать PPO/training/optimizer и не менять production predictor, Main/Production или checkpoints.


### Дополнение OJ-072 — промежуточные CI и уточнение тестовых ожиданий

- Run #649, workflow `51824652075`, head commit `1a043072f3dc726d5b560f3ee81b4bdc72b83b10a1b71187daa88b145a877f6c`, завершился FAILURE в unit tests, потому что workflow взял evaluator implementation commit до следующего commit с обновлёнными тестами. Четыре assertion mismatches были в старых ожиданиях прежней семантики (trial counts 240 vs 24, 120 vs 12, 36 vs 12); это не runtime failure нового evaluator.
- Run #650, workflow `51824745308`, head commit `7af6eefe37674b6dfa4231e5ae46a820006cfc57bbd5d5efebcdfa0b879ee23b`, запускался на обновлённых тестах, но в persistence test одно локальное ожидание per-adaptation-episode count было ошибочно задано как 4 вместо 12 (4 scenarios × 3 independent replications). Исправлено отдельным test-only commit `ca435cdebd8867b8386b7f86704df8fe4a4cc1819dbd1a5e2d011c1eddac7fc0`; ожидания corrected: 12 trials (6 known/6 novel) per episode.
- Текущий окончательный CI для evaluator + исправленных assertions: **Run #651**, workflow ID `51824828016`, head commit `ca435cdebd8867b8386b7f86704df8fe4a4cc1819dbd1a5e2d011c1eddac7fc0`, Environment tests job `160219876994`: **IN_PROGRESS** на момент записи. Не путать его с промежуточными Run #649/#650; дождаться именно #651 для acceptance.


### Запись OJ-073 — Run #651 SUCCESS; независимые replications и adaptation trajectory подтверждены

- Embodied Agent Run #651, workflow ID `51824828016`, head commit `ca435cdebd8867b8386b7f86704df8fe4a4cc1819dbd1a5e2d011c1eddac7fc0`; Environment tests job `160219876994`: **SUCCESS**.
- Unit suite: **155 tests in 60.747s — OK**. Compile PPO v2 candidate scripts — SUCCESS; serverless self-repair main-write guard — SUCCESS; Gymnasium checker default/meta/held-out tasks — SUCCESS.
- Полный `STAGE_C_BROAD_SIGNATURE_SEED_SWEEP=` marker получен, JSON разобран. Подтверждённая сетка: 24 scenarios × 5 independent replications × 8 sequential episodes × 3 noise × 3 thresholds × 5 methods = **43,200 trials**. На method/cell 960 trials (480 known/480 novel); first encounter 120 (60/60); post-adaptation 840 (420/420); per signature 160 (80/80), first 20, post 140; per replication 192 (96/96); per adaptation episode 120 (60/60). State reset между replications/scenarios и сохранялся внутри каждой replication. Learner не видел hidden family/expected novelty labels; `production_predictor_modified=false`.
- Equal-weight means across 9 noise/threshold cells (descriptive averages, не pooled confidence intervals):
  - `hierarchical_shrinkage_1`: overall recall **0.1243**, FPR **0.0694**, early-stop **0.0417**, MAE **0.0485**; first encounter recall/FPR **0.5926/0.2667**; post-adaptation recall/FPR/MAE **0.0574/0.0413/0.0407**.
  - `hierarchical_shrinkage_4`: overall **0.1738/0.0708/0.0417/0.0746** (recall/FPR/early-stop/MAE); first encounter **0.5926/0.2667**; post **0.1140/0.0429/0.0696**.
  - `hierarchical_shrinkage_8`: overall **0.2616/0.0819/0.0472/0.0892**; first encounter **0.5926/0.2667**; post **0.2143/0.0556/0.0858**.
  - `action_fallback_transition`: overall **0.1271/0.0750/0.0417/0.0353**; first encounter recall/FPR **0.5926/0.2667**; post **0.0606/0.0476/0.0261**.
  - `online_transition`: overall **0.1544/0.1194/0.0278/0.0370**; first encounter **0.6611/0.6667**; post **0.0820/0.0413/0.0258**.
- Отдельные независимые replication summaries теперь действительно сравнимы: для hierarchical strength 8 средние по 9 cells recall по пяти replications = 0.2708, 0.2523, 0.2894, 0.2581, 0.2373; FPR = 0.1042, 0.0417, 0.0417, 0.0833, 0.1389. Это показывает некоторую вариативность, но не прежнюю confounding seed/order.
- Adaptation trajectory проясняет смысл post-adaptation novelty: для hierarchical strength 1 novelty recall по episode index снижается **0.5926 → 0** к episode 5; strength 4 — **0.5926 → 0.0074** к episode 7; strength 8 — **0.5926 → 0.0500** к episode 7. MAE также снижается (strength 8: 0.1189 → 0.0712). Это похоже на постепенное усвоение ранее неизвестного перехода: после повторных наблюдений модель перестаёт маркировать уже выученную механику как novel. Более сильный prior сохраняет novelty response дольше, но платит более высокой ошибкой предсказания. Поэтому post-adaptation novelty detection нельзя трактовать как метрику, которую нужно просто максимизировать; важны совместно detection-at-first-encounter, assimilation speed, false positives и prediction error.
- Heterogeneous signature effect сохраняется. Для strength 8 mean recall across 9 cells: ivory/veined **0.5111**, obsidian/layered **0.4292**, copper/striated **0.3722**, teal/porous **0.1597**, silver/fibrous **0.0736**, violet/crystalline **0.0236**. Это сильная чувствительность к семейству в синтетической сетке; нельзя объявлять универсальное преимущество strength 8.
- Noise/threshold slice: при noise 0.04 и threshold 1.0 strength 8 recall/FPR = **0.523/0.362**; при threshold 1.4 — **0.167/0.037**. Повышение threshold резко снижает ложные срабатывания, но одновременно теряет novel recall. Никакой универсальный threshold из этой сетки не следует.
- Вывод: evaluator теперь статистически чище разделяет независимую воспроизводимость и внутрисценарную адаптацию, но 5 replications и 6 synthetic families всё ещё ограниченная исследовательская база. Не выбирать prior strength/threshold для production; нужен следующий held-out family/noise-shift validation с заранее заданными acceptance criteria и анализом assimilation vs false alarms. Production predictor не изменён.
- Conditional PPO/Reptile/MaskablePPO/training/benchmark jobs SKIPPED по workflow conditions; ожидаемо. PPO/training/optimizer/checkpoint actions не выполнялись. Main/Production, browser simulation, V2, source/recovery checkpoints unchanged; ветка `feature/core-evolution`.


### Запись OJ-074 — добавлен crossed signature × mechanics evaluator; Run #653 ожидается

- Следующий read-only вывод из Run #651: каждая видимая сигнатура в OJ-070/073 была связана только с одним novel mechanic profile. Это позволяло сравнивать шесть семейств, но не отделяло влияние внешнего appearance/surface hint от влияния скрытых параметров механики.
- Добавлена evaluator-only crossed grid в `experiments/embodied-agent/v3_stage_c_comparison.py`: 6 visual signatures × 2 mechanics profiles на signature = **12 signature-mechanic pairs**, 6 distinct hidden novel profiles. Каждая механика встречается с двумя разными визуальными сигнатурами; каждая сигнатура встречается с двумя разными механиками. На pair: 2 known controls, совпадающих с training H1/H2, и 2 novel H1/H2 с противоположными знаками processed effect. Все параметры находятся в пределах world bounds.
- Добавлены отдельные evaluator breakdowns: `per_signature_mechanic_pair` и `per_novel_mechanic_profile` (второй агрегирует один и тот же hidden mechanic profile across its two visible signatures). Существующие per-visible-signature, per-replication и per-adaptation-episode breakdowns сохранены. Learner по-прежнему не получает family/novelty labels.
- Добавлен тест `test_crossed_signature_mechanics_grid_reports_pair_and_profile_metrics`, который проверяет 6×2 crossing, exact pair/profile coverage, known training controls, world bounds, отсутствие label leakage, model-state isolation и trial arithmetic.
- Ожидаемая полная grid: 48 scenarios × 5 independent replications × 8 sequential episodes × 3 noise × 3 thresholds × 5 methods = **86,400 trials**. На method/cell 1,920 trials (960 known/960 novel); first encounter 240 (120/120); post-adaptation 1,680 (840/840); per visible signature 320; per pair 160; per mechanic profile 320; per replication 384; per adaptation episode 240. Это test expectations, не подтверждённые результаты до CI SUCCESS.
- Commits на `feature/core-evolution`: crossed evaluator and grouping `c0f78fd1fac6df47927c7cedf05cdf0deb7a18995821e9d8162c41744463e03b`; crossed-grid tests `7fc61b492b46f3338ad1ec02a09e9d5fb48454d6bb766ff1790959d857d959df`.
- Новый Embodied Agent CI **Run #653**, workflow ID `51825441127`, head commit `7fc61b492b46f3338ad1ec02a09e9d5fb48454d6bb766ff1790959d857d959df`: **QUEUED** на момент записи. Предшествующий Run #652 workflow `51825391348` относится к промежуточному evaluator-only commit `c0f78fd1...`; acceptance проверять по Run #653 на актуальном commit. ATen audit jobs условные и не запускают PPO.
- Следующее действие: poll Run #653, проверить новый marker `STAGE_C_CROSSED_SIGNATURE_MECHANIC_SWEEP=`, полные 155+ tests, все pair/profile counts и post-test checks. При ошибке корректировать только evaluator/tests; production predictor, Main/Production, PPO/training/optimizer и checkpoints не менять.


### Дополнение OJ-074 — промежуточный Run #652 SUCCESS; финальный Run #653 выполняет crossed-grid tests

- Run #652, workflow `51825391348`, head commit `c0f78fd1fac6df47927c7cedf05cdf0deb7a18995821e9d8162c41744463e03b`, Environment tests job `160221676763`: **SUCCESS**. Existing unit suite, compile, self-repair guard и Gymnasium checker прошли. Этот run проверял evaluator implementation до добавления crossed-grid test; его SUCCESS не заменяет acceptance нового теста.
- Текущий Run #653, workflow `51825441127`, head commit `7fc61b492b46f3338ad1ec02a09e9d5fb48454d6bb766ff1790959d857d959df`, Environment tests job `160221835283`: **IN_PROGRESS**, unit tests выполняются. Только Run #653 подтверждает новый `STAGE_C_CROSSED_SIGNATURE_MECHANIC_SWEEP=` и pair/profile assertions.


### Запись OJ-075 — Run #653 SUCCESS; crossed signature/mechanics grid подтверждена

- Embodied Agent Run #653, workflow ID `51825441127`, head commit `7fc61b492b46f3338ad1ec02a09e9d5fb48454d6bb766ff1790959d857d959df`, Environment tests job `160221835283`: **SUCCESS**.
- Unit suite: **156 tests in 89.816s — OK**. Новый `test_crossed_signature_mechanics_grid_reports_pair_and_profile_metrics` прошёл. Compile PPO v2 candidate scripts, self-repair main-write guard и Gymnasium checker — SUCCESS.
- Полный `STAGE_C_CROSSED_SIGNATURE_MECHANIC_SWEEP=` marker получен. Подтверждённая сетка: 48 scenarios × 5 independent replications × 8 sequential episodes × 3 noise × 3 thresholds × 5 methods = **86,400 trials**. На method/cell 1,920 trials (960 known/960 novel); first encounter 240 (120/120); post-adaptation 1,680 (840/840); per visible signature 320; per signature-mechanic pair 160; per novel mechanic profile 320; per replication 384; per adaptation episode 240.
- Проверены 6 visible signatures × 2 mechanics profiles = 12 unique pairs; каждая механика встречается ровно с двумя signatures, каждая signature — с двумя mechanics profiles. Для каждого pair есть два training-aligned known controls и два novel H1/H2; все raw/processed parameters внутри [-0.25, 0.25]. Report содержит 12 pair groups и 6 mechanic-profile groups; каждый profile агрегирует две signatures. Hidden family/expected novelty labels не использовались learner; `production_predictor_modified=false`.
- Equal-weight means across 9 noise/threshold cells совпали с Run #651, поскольку распределение шести mechanic profiles осталось сбалансированным:
  - `action_fallback_transition`: recall/FPR/MAE **0.1271/0.0750/0.0353**; post recall/FPR/MAE **0.0606/0.0476/0.0261**.
  - `hierarchical_shrinkage_1`: **0.1243/0.0694/0.0485**; post **0.0574/0.0413/0.0407**.
  - `hierarchical_shrinkage_4`: **0.1738/0.0708/0.0746**; post **0.1140/0.0429/0.0696**.
  - `hierarchical_shrinkage_8`: **0.2616/0.0819/0.0892**; post **0.2143/0.0556/0.0858**.
  - `online_transition`: **0.1544/0.1194/0.0370**; post **0.0820/0.0413/0.0258**.
- Для hierarchical strength 8 novelty recall по шести mechanic profiles: raw 0.080/processed 0.120/cost 0.070 → **0.0236**; 0.120/0.160/0.080 → **0.0736**; 0.160/0.200/0.060 → **0.1597**; 0.200/0.220/0.090 → **0.3722**; 0.240/0.140/0.100 → **0.4292**; 0.240/0.250/0.040 → **0.5111**. FPR равен 0.0819 для каждого profile в equal-cell aggregation.
- Ключевой результат crossed comparison: для одного и того же hidden mechanic profile метрики двух пар под разными visual signatures совпали. Это согласуется с cold-start механизмом: при reset model state перед каждым scenario локальная signature bucket пуста, и predictor использует pooled action prior. Это **не** доказывает, что appearance cues бесполезны после накопления локального опыта; текущий crossed sweep специально сбрасывает модель между scenarios и не тестирует последовательное переключение mechanics под одной signature.
- Следующий исследовательский шаг: stateful within-signature switch test. Для каждой signature одной replication дать модели известные H1/H2 controls, затем novel mechanic A (H1/H2), затем отличающуюся novel mechanic B (H1/H2), затем повторные known controls; сохранять модельное состояние между этими scenarios внутри signature, но сбрасывать между signatures/replications. Отдельно измерять detection первого и второго механических переключений, assimilation по эпизодам и false positives при возврате к known controls. Это проверит, умеет ли predictor адаптироваться к нескольким скрытым mechanics при одной визуальной signature, а не только к cold-start.
- Уточнение промежуточного CI: Run #650 завершился FAILURE из-за одного тестового assertion (per-episode trial count 4 вместо 12); исправление вошло в Run #651, который завершился SUCCESS. Run #649 также был промежуточным source-only CI до синхронизации тестов. Final acceptance для independent-replication evaluator остаётся Run #651.
- Conditional PPO/Reptile/MaskablePPO/training/benchmark jobs SKIPPED по workflow conditions; ожидаемо. PPO/training/optimizer/checkpoint actions не выполнялись. Main/Production, browser simulation, V2, source/recovery checkpoints unchanged; текущая ветка `feature/core-evolution`.


### Запись OJ-076 — stateful within-signature switch evaluator; Run #656 pending

- По результатам OJ-075 добавлен следующий evaluator-only эксперимент: проверить, может ли predictor адаптироваться к нескольким разным скрытым mechanics при одной и той же видимой signature, не сбрасывая локальную модель между scenarios.
- Добавлены 48 scenarios: 6 visible signatures × 8 ordered scenarios. Для каждой signature sequence: `known_pre` H1/H2 → `novel_a` H1/H2 → `novel_b` H1/H2 (другая mechanic profile) → `known_post` H1/H2. Все восемь scenarios одной signature объединены одним `family_id`; известные controls точно совпадают с training H1/H2.
- `evaluate_hierarchical_shrinkage_sweep` теперь опционально поддерживает `persist_state_within_family=True`: модель копируется один раз на family/replication и сохраняет состояние между scenarios внутри этой family; сбрасывается между signatures и независимыми replications. Добавлены phase-specific metrics по всем эпизодам и по каждому adaptation episode; отчёт явно указывает, что first-episode metrics в stateful mode не являются cold-start, поскольку предыдущие scenarios family могли обновить состояние.
- Добавлены tests для порядка фаз, одинаковой видимой signature внутри family, двух known и двух разных novel transitions в каждой последовательности, state persistence/reset, phase counts, episode counts, отсутствия label leakage и trial arithmetic.
- Ожидаемая stateful grid: 48 scenarios × 5 independent replications × 8 episodes × 2 noise levels (0.005/0.04) × 2 thresholds (1.0/1.4) × 5 methods = **38,400 trials**. На method/cell 1,920 trials (960 known/960 novel); each phase 480 trials; each phase/episode 60; each signature family 320; each replication 384; each adaptation episode 240. Это ожидания теста, не подтверждённые результаты до CI SUCCESS.
- Commits на `feature/core-evolution`: stateful scenario construction `49ab5bcf3d6f4e53c6422df1b0f681de5452ffcf70f078b7ac91fd6f06e59351`; evaluator state persistence/phase aggregation `284dcec0a5acc6004690ab01a93eee2477e92e7e7ce839d3b1ff439faa751c00`; stateful switch tests `57df9c716aaa31dff13ae4d6df67e4a318d3ad93c73085528ae8e6eafdf422b9`.
- Новый Embodied Agent CI **Run #656**, workflow ID `51826403320`, head commit `57df9c716aaa31dff13ae4d6df67e4a318d3ad93c73085528ae8e6eafdf422b9`: **QUEUED** на момент записи. Runs #654/#655 относятся к промежуточным commits; acceptance проверять по #656.
- Следующее действие: poll Run #656, проверить `STAGE_C_STATEFUL_SIGNATURE_SWITCH_SWEEP=`, фазовые метрики novel A/B и known return, все counts и post-test checks. Никаких production predictor changes, PPO/training/optimizer или checkpoint promotion.


### Запись OJ-077 — stateful switch выявил mode interference; Run #657 pending

- Промежуточный Run #655 (workflow `51826348699`, head `284dcec0a5acc6004690ab01a93eee2477e92e7e7ce839d3b1ff439faa751c00`) завершился FAILURE: один report-schema `KeyError: first_encounter_metrics` в crossed pair breakdown. Run #656 (workflow `51826403320`, head `57df9c716aaa31dff13ae4d6df67e4a318d3ad93c73085528ae8e6eafdf422b9`) завершился FAILURE с двумя report/test schema KeyErrors: отсутствовали `first_encounter_metrics` alias в family breakdown и root-level `known_scenario_count`. Stateful sweep marker при этом был сформирован и JSON разобран; failures не были simulation/runtime errors.
- Исправление внесено в evaluator commit `ac86eb631fe867bf4deac5ba4100fa5348e09a2c5f2752cbf7de3a1231bcdf46`: `per_scenario_family` теперь сохраняет first/later episode metrics и совместимые `first_encounter_metrics`/`post_adaptation_metrics` aliases; root report дополнен known/novel scenario counts.
- Финальный CI на исправленном commit: **Run #657**, workflow ID `51826842977`, head commit `ac86eb631fe867bf4deac5ba4100fa5348e09a2c5f2752cbf7de3a1231bcdf46`, Environment tests job `160226309929`: **IN_PROGRESS** на момент записи.
- Предварительные stateful marker metrics из Run #656 (ожидают повторной CI acceptance):
  - Overall mean across 4 noise/threshold cells: fallback recall/FPR/MAE **0.5245/0.4409/0.1110**; hierarchical strength 1 **0.5224/0.4323/0.1125**; strength 4 **0.5214/0.4172/0.1156**; strength 8 **0.5182/0.3945/0.1171**; online **0.5242/0.4534/0.1113**.
  - Phase-level for hierarchical strength 8: `known_pre` FPR **0.3250**, `novel_a` recall **0.6719**, `novel_b` recall **0.3646**, `known_post` FPR **0.4641**. Strength 1: **0.3719 / 0.7047 / 0.3401 / 0.4927**; strength 4: **0.3531 / 0.6917 / 0.3510 / 0.4813**.
  - Episode-level shows that the second known H2 mode after known H1 is frequently flagged as novel: strength 8 `known_pre` FPR starts at **0.60** and falls to **0.05** by episode 7. After two novel mechanics, returning to known controls again causes high FPR: strength 8 `known_post` FPR starts at **0.554** and remains **0.279** by episode 7. First novel switch recall (strength 8, `novel_a`, episode 0) is **0.804**; second novel switch (`novel_b`, episode 0) is **0.471**.
- Preliminary interpretation: the single local transition-statistics bucket appears to suffer from **multi-mode interference** when H1/H2 or different mechanics share one visible signature. Learning one mode shifts the local estimate and makes another previously known mode look novel; subsequent novel modes further contaminate the estimate, so known controls remain false positives. Higher prior strength reduces FPR slightly but does not solve it. This is a more fundamental representation issue than a simple threshold choice. Because Run #656 had report-schema failures, treat these metrics as diagnostic/preliminary until Run #657 passes.
- Next after Run #657: if the phase counts and marker are confirmed, build an evaluator-only comparison between the current single-Gaussian/local-mean bucket and a multi-modal/context-conditioned transition memory (e.g. bounded clusters per signature/action with uncertainty-aware assignment). Acceptance should prioritize known-mode false-positive control after switches, detection of genuinely new modes, assimilation speed, and retention of earlier known modes. Do not modify production predictor yet.
- No PPO/training/optimizer/checkpoint actions; no Main/Production changes. Work remains evaluator-only on `feature/core-evolution`.


### Запись OJ-078 — Run #657 SUCCESS; stateful signature-switch diagnostic подтверждён

- Embodied Agent Run #657, workflow ID `51826842977`, head commit `ac86eb631fe867bf4deac5ba4100fa5348e09a2c5f2752cbf7de3a1231bcdf46`, Environment tests job `160226309929`: **SUCCESS**.
- Unit suite: **157 tests in 174.568s — OK**. Stateful switch test и marker `STAGE_C_STATEFUL_SIGNATURE_SWITCH_SWEEP=` получены; PPO v2 candidate compile, self-repair main-write guard и Gymnasium default/meta/held-out checker — SUCCESS.
- Подтверждённая сетка: 48 scenarios × 5 independent replications × 8 episodes × 2 noise levels × 2 thresholds × 5 methods = **38,400 trials**. 24 known + 24 novel scenarios; на method/cell 1,920 trials (960 known/960 novel); 4 phases по 480 trials каждая; phase/episode по 60 trials; 6 signature families по 320 trials; replication по 384; adaptation episode по 240. Model state сохранялся между scenarios одной signature family и сбрасывался между families/replications. Hidden labels не передавались learner; production predictor unchanged.
- Equal-weight means across 4 noise/threshold cells:
  - `action_fallback_transition`: overall recall/FPR/MAE **0.5245/0.4409/0.1110**; known_pre FPR **0.3781**; novel_A recall **0.7115**; novel_B recall **0.3375**; known_post FPR **0.5036**.
  - `hierarchical_shrinkage_1`: **0.5224/0.4323/0.1125**; known_pre **0.3719**; novel_A **0.7047**; novel_B **0.3401**; known_post **0.4927**.
  - `hierarchical_shrinkage_4`: **0.5214/0.4172/0.1156**; known_pre **0.3531**; novel_A **0.6917**; novel_B **0.3510**; known_post **0.4813**.
  - `hierarchical_shrinkage_8`: **0.5182/0.3945/0.1171**; known_pre **0.3250**; novel_A **0.6719**; novel_B **0.3646**; known_post **0.4641**.
  - `online_transition`: **0.5242/0.4534/0.1113**; known_pre **0.4031**; novel_A **0.7120**; novel_B **0.3365**; known_post **0.5036**.
- Episode trajectory for strength 8 confirms the switch pattern: known_pre FPR at episode 0 **0.60**, falling to **0.05** by episode 7; novel_A recall episode 0 **0.804**; novel_B recall episode 0 **0.471**; known_post FPR episode 0 **0.554**, still **0.279** by episode 7. First known H1/H2 sequence already causes mode confusion before novel mechanics are introduced; the second known mode under the same signature is frequently flagged as novel.
- Interpretation is now CI-confirmed: all current methods show severe false positives when a single visible signature/action key receives several distinct outcome modes. Higher hierarchical prior strength reduces FPR modestly but also lowers novel_A recall; it does not solve the problem. The model learns the first mode, then misclassifies another known mode as novel, and known controls remain partly contaminated after two novel modes. This supports a multi-modal representation hypothesis (single local mean/variance per key is inadequate), not a simple global threshold adjustment.
- Next evaluator-only work: inspect `_train_model`, update semantics, and action/signature context; design a bounded multi-modal memory baseline that keeps multiple transition clusters per visible signature/action and scores an observation against the nearest supported mode, with predictive uncertainty derived from mixture dispersion. Compare against the single-mean hierarchical baseline on the same stateful switch sequences. Acceptance must require lower known_pre/known_post FPR without losing first detection of novel_A/novel_B; do not promote or modify production predictor until independently validated.
- Run #655/#656 failures are superseded by Run #657 SUCCESS: #655 had missing family-metric alias; #656 had the alias and root-count schema KeyErrors. Those were reporting/test-contract failures, not simulation failures.
- Conditional PPO/Reptile/MaskablePPO/training/benchmark jobs SKIPPED by workflow conditions; expected. No PPO/training/optimizer/checkpoint actions. Main/Production, browser simulation, V2, source/recovery checkpoints unchanged; branch `feature/core-evolution`.


### Запись OJ-079 — evaluator-only multi-modal baseline; Run #659 pending

- По результатам OJ-078 добавлен экспериментальный `multimodal_transition` baseline, не затрагивающий production predictor. Он сохраняет несколько bounded transition clusters на action token, строит prior modes из training H1/H2, копирует их в локальный signature context и относит новое наблюдение к ближайшему mode; если оно достаточно далеко от всех поддерживаемых modes, создаёт новый cluster (максимум 4).
- Predictive energy mean/uncertainty рассчитываются как взвешенная mixture по cluster summaries; novelty scoring отдельно использует distance до ближайшего поддерживаемого mode. Это позволяет не путать переход между двумя уже известными режимами с новой механикой, одновременно сохраняя возможность добавить новые modes. Новый метод подключается только при явном `include_multimodal_method=True`; все прежние sweeps и методы по умолчанию не меняются.
- Stateful signature-switch test теперь включает шестой method `multimodal_transition` и сравнивает его с online, action fallback и hierarchical strengths 1/4/8 на тех же sequence scenarios/noise/thresholds. Ожидается 46,080 trials (6 methods × 48 scenarios × 5 replications × 8 episodes × 2 noise × 2 thresholds). Per-method/cell counts остаются 1,920; все phase/family/replication counts прежние.
- Commits на `feature/core-evolution`: multimodal implementation `4f742df3dd4fa4babf8bcdebf0e0c1a3adf4cc8cf11322bbf756d35b504d36b7`; updated stateful test `41da74237672ef869bc7824181794a625f296cf3d04128005f9d902458cf0050`.
- Новый Embodied Agent CI **Run #659**, workflow ID `51828109534`, head commit `41da74237672ef869bc7824181794a625f296cf3d04128005f9d902458cf0050`, Environment tests job ожидается: **IN_PROGRESS** на момент записи. Run #658 относится к промежуточному implementation commit; acceptance проверять по #659.
- Следующее действие: poll #659, проверить multimodal method присутствует в marker, compare known_pre/known_post FPR and novel_A/novel_B recall against single-mean baselines, все tests и post-checks. Даже при улучшении оставить его evaluator-only до дополнительных noise/family replications.
- No PPO/training/optimizer/checkpoint actions; no production predictor/Main/Production changes.


### Запись OJ-080 — Run #659 SUCCESS; multi-modal baseline сохранил известные modes, уточнение novelty labels

- Embodied Agent Run #659, workflow ID `51828109534`, head commit `41da74237672ef869bc7824181794a625f296cf3d04128005f9d902458cf0050`, Environment tests job `160230355518`: **SUCCESS**.
- Unit suite: **157 tests in 93.655s — OK**. Stateful sweep marker содержит шестой method `multimodal_transition`; PPO v2 candidate compile, self-repair main-write guard и Gymnasium default/meta/held-out checker — SUCCESS.
- Подтверждённая сетка: 48 scenarios × 5 replications × 8 episodes × 2 noise × 2 thresholds × 6 methods = **46,080 trials**. Method/cell 1,920 trials; phase/family/replication counts соответствуют OJ-079. `production_predictor_modified=false`.
- Multi-modal baseline (equal-weight means across 4 cells): overall hidden-label recall **0.0318**, FPR **0.0042**, MAE **0.1153**; `known_pre` FPR **0.0125**; `novel_a` recall **0.0406**; `novel_b` recall **0.0219**; `known_post` FPR **0.0031**. Он почти полностью устраняет ложные срабатывания при known-mode switches и возврате к known controls, но hidden-label novelty recall выглядит низким.
- Причина низкого recall установлена при аудите training support: обучение содержит **две** known transition families, не одну:
  - family A: raw `-0.10`, processed `±0.20`, process cost `0.05`;
  - family B: raw `+0.12`, processed `±0.16`, process cost `0.04`.
  Из шести скрыто новых профилей stateful grid первые четыре находятся в пределах абсолютного отклонения 0.10 от хотя бы одного известного action mode по всем наблюдаемым действиям. Только профили M4 `(raw 0.24, processed 0.14, cost 0.10)` и M5 `(raw 0.24, processed 0.25, cost 0.04)` имеют raw effect более чем на 0.10 от ближайшего известного raw mode (+0.12). Значит все шесть профилей новы по hidden family identity, но только M4/M5 являются out-of-support по наблюдаемым переходам.
- Поэтому текущий `expected_novelty=True` для всех 24 novel-profile scenarios смешивает две разные вещи: hidden parameter/family novelty и behaviorally observable novelty. Multi-modal baseline правильно не маркирует M0–M3 как новые, если их наблюдаемые переходы уже покрыты известными modes; считать это false negative некорректно. Его низкий recall под старой разметкой частично является ошибкой evaluator labels, а не обязательно модели.
- Следующий шаг: пересчитать stateful test labels как **observable out-of-support novelty** относительно всех training action modes с тем же absolute tolerance 0.10; сохранить отдельное описание, что все M0–M5 — hidden-new profiles. Тогда novel_A/B phases будут смешанными (in-support known-like и out-of-support novel), и FPR/recall можно сравнивать корректно. Проверить, что multi-modal сохраняет низкий FPR и обнаруживает M4/M5, а single-mean baseline ошибочно маркирует in-support M0–M3. Не менять production predictor.
- Conditional PPO/Reptile/MaskablePPO/training/benchmark jobs SKIPPED по workflow conditions; ожидаемо. PPO/training/optimizer/checkpoint actions не выполнялись; Main/Production и recovery checkpoints unchanged.


### Запись OJ-081 — stateful novelty labels corrected to observable support; Run #661 queued

- Исправлена разметка stateful signature-switch evaluator. Все шесть профилей остаются hidden-new по параметрам/семейству, но `expected_novelty` теперь отражает **observable out-of-support** относительно известных training action modes с tolerance 0.10. Для каждого профиля проверяются raw delta, process energy delta (`-processing_cost`) и обе processed signs.
- Derived training support из `FAMILY_TRAINING_SCENARIOS`: raw modes `-0.10,+0.12`; process modes `-0.05,-0.04`; processed modes `±0.20,±0.16`. M0–M3 лежат в пределах 0.10 от известных наблюдаемых modes и помечаются known-like; только M4/M5 имеют raw delta +0.24, более чем на 0.10 от ближайшего известного raw mode +0.12, и помечаются observable-novel. Hidden family novelty отдельно сохранена в профилях/phase sequence; эти labels не передаются learner.
- Из-за новой разметки stateful grid содержит 48 scenarios, из них **40 observable-known и 8 observable-novel**. В каждой profile phase `novel_a`/`novel_b` по 12 scenarios: 8 known-like и 4 out-of-support. Всего на method/cell 1,920 trials: 1,600 known / 320 novel; first episode 200/40; post-adaptation 1,400/280. Phase totals: known_pre 480 known; novel_a и novel_b по 320 known +160 novel; known_post 480 known. Phase/episode: known phases 60 known; profile phases 40 known +20 novel.
- Test расширен: проверяет шесть hidden profiles, каждый под двумя signatures, derived observable labels, точную phase/family/replication/episode арифметику и шесть методов включая evaluator-only `multimodal_transition`. Ожидается 46,080 trials (6 methods ×48 scenarios ×5 replications ×8 episodes ×2 noise ×2 thresholds). Это test expectation, не подтверждённый результат до CI SUCCESS.
- Commits: observable-support labeling helper and builder `3ead6644df6bf99a82e54c5c9e830763459c935530fa0132825b6ddfdcde9744`; updated tests `1bed40ab2afa91701f1f3c8a9db075adc0f489eaaa1086c45e016cb57a5fbaf5`.
- Новый Embodied Agent CI **Run #661**, workflow ID `51829419493`, head commit `1bed40ab2afa91701f1f3c8a9db075adc0f489eaaa1086c45e016cb57a5fbaf5`: **QUEUED** на момент записи. Run #660 проверяет промежуточный helper commit; acceptance по #661.
- Следующее действие: poll #661, проверить `STAGE_C_STATEFUL_SIGNATURE_SWITCH_SWEEP=`, observable known/novel counts, phase metrics и сравнение single-mean vs multimodal. No production changes.


### Запись OJ-082 — Run #661 SUCCESS; observable-label comparison confirms multimodal FPR benefit, second-mode probe needs stronger separation

- Embodied Agent Run #661, workflow ID `51829419493`, head commit `1bed40ab2afa91701f1f3c8a9db075adc0f489eaaa1086c45e016cb57a5fbaf5`, Environment tests job `160234552396`: **SUCCESS**.
- Unit suite: **157 tests in 117.887s — OK**. Observable novelty labels and all phase/family/replication/episode arithmetic passed; compile, self-repair main-write guard and Gymnasium checker SUCCESS.
- Confirmed grid: **46,080 trials**, 48 scenarios, 40 observable-known / 8 observable-novel, 5 replications, 8 episodes, 2 noise ×2 thresholds ×6 methods. Learner received neither hidden family nor expected novelty labels; production predictor unchanged.
- Single-mean baselines still confuse in-support modes with novelty:
  - hierarchical strength 8 overall recall/FPR/MAE **0.6258/0.4225/0.1171**; known_pre FPR **0.3250**, novel_A recall/FPR **0.7891/0.6133**, novel_B **0.4625/0.3156**, known_post FPR **0.4641**.
  - strengths 1/4 show the same pattern (overall FPR **0.4583/0.4428**).
- Multi-modal baseline: overall recall/FPR/MAE **0.0516/0.0125/0.1174**; known_pre FPR **0.0125**, novel_A recall/FPR **0.0781/0.0219**, novel_B **0.0250/0.0219**, known_post FPR **0.0000**. It preserves known modes far better and largely avoids false alarms on in-support profiles.
- However, novel_B's current M4/M5 pair is not sufficiently separated after the first profile: M4 raw +0.24 and M5 raw +0.24 are identical; M5 processed +0.25 is only 0.05 from known +0.20. Thus M5 may be covered by the already learned M4/raw mode plus the known processed mode. Marking it unconditionally novel in phase B overstates observable novelty. This explains the low multimodal novel_B recall and must be fixed in the scenario design/labels rather than tuning the model against an unobservable distinction.
- Next evaluator-only iteration: use sequence-aware observable support (training modes plus profile A already experienced) and a stronger distinct profile B. Preserve M0–M3 as known-like; define M4 as `(raw +0.24, processed +0.02, cost 0.10)` and M5 as `(raw -0.24, processed +0.25, cost 0.01)`. M4 differs from training and profile M3 on processed outcome; M5 differs strongly from M4 and training on raw/processed outcomes. Then both phase-A and phase-B can contain genuinely out-of-support profiles, while labels for B account for profile A already observed. No production changes.
- Run #660 source-only interim commit failed one stale test assertion because the test still expected hidden-family labels (24 novel) before the synchronized test update; Run #661 on final test commit passed. This was an intermediate test-contract mismatch.
- No PPO/training/optimizer/checkpoint actions; conditional jobs SKIPPED as expected; Main/Production/recovery unchanged.


### Запись OJ-083 — sequence-aware second-mode probe; Run #663 in progress

- Stateful profile generator обновлён после OJ-082. Добавлены отдельные profile values для этой sequence test (общая broad cold-start matrix не меняется):
  - M0–M3 остаются внутри training support: `(0.08,0.12,0.07)`, `(0.12,0.16,0.08)`, `(0.16,0.20,0.06)`, `(0.20,0.22,0.09)`.
  - M4 теперь `(+0.24,+0.02,0.10)`; M5 теперь `(-0.24,+0.25,0.01)`. Все raw/processed effects внутри world bounds. M4 отличается от M3 по processed delta более чем на 0.10; M5 отличается от M4 по raw и processed deltas более чем на 0.10.
- Observable-novelty helper теперь принимает `additional_profiles`: для phase A сравнение идёт с training modes; для phase B — с training modes **и профилем A, который агент уже наблюдал в этой signature family**. Поэтому novelty labels учитывают последовательность, а не только расстояние от исходного training support. M4/M5 остаются out-of-support в фазе B там, где их новый эффект не покрывается профилем A.
- Ожидаемые counts остаются 48 scenarios =40 observable-known +8 observable-novel; profile A и B имеют по 8 known-like +4 out-of-support scenarios. Grid остаётся 46,080 trials. Цель — проверить, способен ли multi-modal memory обнаружить действительно новый второй mode после first-profile adaptation, сохраняя известные modes.
- Commits: profile/helper refinement `319c1563982f30f2e8c1c9a8cefe37f27833ba91fe496a3a467ecf254363475b`; sequence-aware test update `d7210d8053c326f0aff1db80fd9db6db2749f98603e8f80c77cc280cc03e3ad5`.
- **Run #663**, workflow ID `51830207259`, head commit `d7210d8053c326f0aff1db80fd9db6db2749f98603e8f80c77cc280cc03e3ad5`, Environment tests job ожидается: **IN_PROGRESS**. Run #662 относится к промежуточному source commit.
- Следующее действие: poll #663; проверить 157+ tests, stateful marker, known_pre/known_post FPR, observable novel_A/novel_B recall отдельно для single-mean и multimodal. No production changes.



### Запись OJ-084 — Run #663 SUCCESS; sequence-aware multimodal baseline подтверждён, trade-off novelty recall/FPR

- Embodied Agent Run #663, workflow ID `51830207259`, head commit `d7210d8053c326f0aff1db80fd9db6db2749f98603e8f80c77cc280cc03e3ad5`, Environment tests job `160237029942`: **SUCCESS**.
- Unit suite: **157 tests in 90.828s — OK**. PPO v2 candidate compile, self-repair main-write guard и Gymnasium default/meta/held-out checker — SUCCESS. Conditional PPO/Reptile/training jobs SKIPPED по условиям workflow; обучения/optimizer/checkpoint actions не было.
- Подтверждён marker `STAGE_C_STATEFUL_SIGNATURE_SWITCH_SWEEP=`; multimodal method включён. Grid: 48 scenarios (40 observable-known / 8 observable-novel) × 5 independent replications × 8 episodes × 2 noise × 2 thresholds × 6 methods = **46,080 trials**. Per method/cell 1,920 trials. Learner не получает hidden-family или expected-novelty labels; state persists within family; `production_predictor_modified=false`.
- Equal-weight means across 4 noise/threshold cells:
  - `multimodal_transition`: overall FPR **0.0119**, novelty detection **0.2539**, MAE **0.1139**; known_pre FPR **0.0125**, novel_A detection **0.2547**, novel_B detection **0.2531**, known_post FPR **0.0000**.
  - `hierarchical_shrinkage_8`: overall FPR **0.4359**, novelty detection **0.6586**, MAE **0.1150**; known_pre FPR **0.3250**, novel_A detection **0.7297**, novel_B detection **0.5875**, known_post FPR **0.3932**.
  - Other single-mean methods show the same high-FPR / higher-recall trade-off (overall FPR 0.4359–0.4920; detection 0.6164–0.6586).
- Interpretation: multimodal memory strongly suppresses false novelty alarms during known-mode switching and return to known controls, but currently detects only about one quarter of observable-novel trials. This is a material precision/recall trade-off, not a universal win. It is not ready for production; investigate cluster creation/assignment and whether novelty score should distinguish “new cluster admitted” from “novelty confidently detected”. Do not tune against hidden labels.
- Next step: evaluator-only audit of multimodal novelty score/cluster assignment per noise, threshold, phase, profile and replication; verify first encounter and post-adaptation separately, and inspect confidence/coverage. Keep the same scenario labels and test grid unless an independently demonstrated labeling defect is found. No production predictor changes.
- Branch `feature/core-evolution` only. Main/Production, browser simulation, V2, source/recovery checkpoints unchanged. No PPO/training/optimizer/checkpoint actions.



### Запись OJ-085 — read-only code audit of multimodal prior pooling after Run #663

- Re-read `_MultiModalHierarchicalModel` and `_train_multimodal_model` in `experiments/embodied-agent/v3_stage_c_comparison.py` on `feature/core-evolution`; no source changes made in this audit.
- Confirmed implementation detail: training initially groups mode observations by composite key `(action_token, visible_signature)`, but while building `prior_clusters_by_action` it discards the signature and appends every signature's clusters into a single action-token list. Each evaluation-local `(token, signature)` memory is then initialized from that same action-wide cluster list. Thus held-out signatures start with a pooled multimodal prior containing modes from unrelated training signatures; this is intentional transfer/backoff behavior in current evaluator, but it means the tested multimodal baseline is not signature-conditioned memory.
- A second independent behavior: `predict()` forms a weighted mixture mean and total mixture variance across all pooled modes, while `update()` assigns the observation to the nearest cluster mean and judges novelty against only that cluster's standard deviation. Prediction and novelty therefore use different summaries (mixture vs nearest mode). This may be appropriate, but must be measured rather than assumed.
- These two implementation facts are plausible contributors to the Run #663 result (very low FPR but only ~25% novelty detection); they are not yet proven causal. Do not change production or claim a root cause.
- Next evaluator-only controlled audit: compare (A) current pooled-cluster + mixture prediction, (B) same pooled clusters with nearest-mode prediction, and (C) pooled clusters with explicit per-action/per-visible-signature provenance and report novelty distance, selected cluster, prediction error, FPR and recall by phase/profile/replication. Keep the existing observable labels, noise levels, thresholds, replications and episode order fixed. Add tests that prove mode provenance/counts and preserve no-hidden-label invariant. If any variant improves recall, inspect FPR and confidence/coverage before considering further work.
- No PPO/training/optimizer/checkpoint actions; no production predictor changes; Main/Production/recovery remain untouched.


### Запись OJ-086 — controlled multimodal prediction/provenance ablation added; CI pending

- Продолжена работа с последней подтверждённой точки OJ-085. Перед изменениями повторно прочитаны журнал и текущие Stage C evaluator/test files; актуальная ветка — feature/core-evolution. После OJ-085 новых рабочих изменений не обнаружено; последний commit до этой работы — 80c6631b217079199f5fd58fb10a85d2016565220c55c05e38f3be2236e020c0.
- В experiments/embodied-agent/v3_stage_c_comparison.py добавлены evaluator-only controlled variants:
  - контроль multimodal_transition сохраняет mixture prediction;
  - multimodal_nearest_prediction выбирает prior cluster по ближайшему к предварительному base prediction mean. Выбор выполняется в predict() до world step и не использует measured delta или hidden/evaluator labels;
  - multimodal_provenance_transition сохраняет provenance каждого training cluster по visible signature и использует matching-signature prior, если он доступен, иначе явно фиксирует action-pooled fallback. Для held-out signatures это позволяет проверить фактический fallback, не притворяясь, что provenance существует для неизвестной сигнатуры.
- _ModeCluster теперь хранит provenance; новые online-created clusters помечаются текущей наблюдаемой signature. В update сохраняется отдельно novelty-assignment cluster (выбирается после измерения) и cluster, использованный для прогноза (выбран до измерения), чтобы не смешивать эти два решения.
- Trial/evaluator diagnostics теперь агрегируют mean mode distance, prior source counts, selected cluster counts и visible-signature provenance counts. Они попадают в общие метрики, а также автоматически в phase/profile/replication breakdowns. No hidden labels added to learner inputs.
- Добавлен параметр include_multimodal_ablation_methods; существующий default остаётся False, поэтому старые evaluator calls сохраняют прежний состав методов. Stateful signature-switch test включает две дополнительные ablations. При восьми методах ожидается grid: 48 scenarios × 5 replications × 8 episodes × 2 noise × 2 thresholds × 8 methods = 61,440 trials (вместо 46,080 для шести методов).
- Добавлен unit test, проверяющий, что nearest-mode prediction выбирает кластер по base prediction до наблюдения, что кластеры сохраняют signature provenance и что provenance-aware fallback явно маркируется.
- Source commit: 4aee3c3ab79289b092694a0e84d28a190e198701d901bb56ad54fd060f267b35.
- Test commit: 5c2196d2a3ef03f97e4c0d33bdb4ade391c384d3fdc2588cfffa24a38b498e74.
- CI на source commit: Embodied Agent workflow Run ID 51834159652, Environment tests job 160249638976, status IN_PROGRESS при записи.
- CI на final test commit: Embodied Agent workflow Run ID 51834208759, Environment tests job 160249791136, status QUEUED при записи. Это основной acceptance run для совместной версии source + tests.
- ATen CPU Kernel Audit для этих commits был SKIPPED, ожидаемо; он не является acceptance test.
- Пока не объявлять ablation завершённой: код и тесты отправлены, но CI и экспериментальные marker/metrics ещё не подтверждены. Не запускались PPO/training/optimizer/checkpoint actions; production predictor, Main/Production и recovery checkpoints не изменялись.
- Следующий шаг: дождаться Run 51834208759, проверить unit suite и marker STAGE_C_STATEFUL_SIGNATURE_SWITCH_SWEEP=; извлечь метрики для восьми методов, отдельно сравнить mixture vs nearest-base prediction vs provenance-aware fallback по фазам, репликациям и сигнатурам. Если CI падает — исправлять по фактическому traceback, не объявлять sweep завершённым.


### Запись OJ-087 — provenance test assertion corrected; final ablation CI rerun queued

- Во время статического аудита выяснено, что visible signature в OnlineTransitionModel сериализуется как JSON object string с ключами type_token и visible_attributes, а не как строка с гарантированным символом '/'. Тестовая проверка provenance исправлена на разбор JSON и точную проверку этих двух ключей; production/evaluator logic не менялась.
- Test correction commit: 6f13bebfafcd28e69e0bff6b8c5e97be7b702b26b8cc49491cc6b144fe71de67.
- Дополнительно уточнён docstring _ModeCluster: provenance хранит только сериализованную видимую сигнатуру, никогда hidden family identity. Commit: 4cc7b32f51d6575a545f6cbd9696c6837d8e50bbc1f846660562b8fc1580c44c.
- CI на исправленном test commit: Embodied Agent Run ID 51834299374, Environment tests job 160250086265, IN_PROGRESS при записи.
- Финальный текущий head commit CI: Embodied Agent Run ID 51834345963, Environment tests job 160250224578, QUEUED при записи. Он содержит source, tests и исправленную JSON provenance assertion; использовать его как основной acceptance run.
- Более ранние Run 51834159652 (source-only) и 51834208759 (до исправления JSON assertion) ещё выполнялись при последней проверке; их результаты не заменяют acceptance по финальному head. Run 51834208759 использует устаревшую тестовую assertion и не должен приниматься как результат финальной версии.
- Run 51834299239 / 51834345935 для ATen CPU Kernel Audit не являются acceptance checks; первый SKIPPED, второй был IN_PROGRESS. Не запускались PPO/training/optimizer/checkpoint actions; Main/Production, production predictor и recovery checkpoints не изменялись.
- Следующий шаг: дождаться Run 51834345963, извлечь unit-test результат и stateful sweep marker. Проверить ожидаемые 61,440 trials и сравнить восемь методов, уделяя особое внимание nearest-base prediction и provenance source breakdowns. Если появятся ошибки — исправлять по фактическим логам и продолжать журнал.


### Запись OJ-088 — Run 51834345963 audited; sweep parsed; test assertion fixed; rerun pending

- Проверен завершившийся Embodied Agent Run 51834345963 (head 4cc7b32f51d6575a545f6cbd9696c6837d8e50bbc1f846660562b8fc1580c44c), Environment tests job 160250224578: FAILURE. Unit suite выполнил 158 тестов; 157 OK, 1 ERROR. Точный traceback: test_stateful_signature_switch_tracks_second_mechanic_and_known_return, line 745, KeyError: 'mode_diagnostic_count'. Тест безусловно требовал diagnostic field у немультимодальных методов, хотя это поле существует только в multimodal method metrics. Это тестовая ошибка контракта, не exception в evaluator/model.
- Несмотря на nonzero test exit, workflow успел сформировать полный STAGE_C_STATEFUL_SIGNATURE_SWITCH_SWEEP marker. Sweep: 48 scenarios, 5 replications, 8 episodes, 2 noise × 2 thresholds × 8 methods = 61,440 trials; per method/noise/threshold cell 1,920 trials. hidden_family_labels_used_by_learner=false, expected_novelty_labels_used_by_learner=false, production_predictor_modified=false.
- Equal-weight means across four noise/threshold cells (all trials):
  - multimodal_transition: FPR 0.011875, novelty recall 0.253906, MAE 0.113944; post-adaptation FPR 0.008571, detection 0.211607, MAE 0.112751.
  - multimodal_nearest_prediction: FPR 0.011875, recall 0.253906, MAE 0.117631; post FPR 0.008571, detection 0.211607, MAE 0.112607. Thus nearest-base prediction changed prediction error slightly but did not change novelty decision rates; overall MAE is worse than mixture.
  - multimodal_provenance_transition: exactly matches mixture on these aggregate metrics (FPR 0.011875, recall 0.253906, MAE 0.113944). Held-out visible signatures have no matching training provenance, so provenance-aware path falls back to action-pooled prior; no demonstrated gain in this held-out setup.
  - comparison: hierarchical_shrinkage_8 FPR 0.435938 / recall 0.658594 / MAE 0.114987; online_transition FPR 0.492031 / recall 0.616406 / MAE 0.108634; action_fallback_transition FPR 0.485000 / recall 0.617188 / MAE 0.108330.
- Per-phase averages for mixture and provenance variant match: known_pre FPR 0.0125, known_post FPR 0.0; novel_A detection 0.254688, novel_B detection 0.253125. Nearest-base variant has the same phase FPR/detection; prediction MAE varies by phase. This supports a high-precision/low-recall trade-off; no candidate is ready for production.
- Test-only correction committed: 683f060378911759a98194d6b6a346035f6823a072a80e46b287706a99f55adc. Removed the invalid assertion that non-multimodal methods must expose mode_diagnostic_count; multimodal methods still must expose mode distance and provenance/source diagnostics. No evaluator or production predictor logic changed in this correction.
- CI for corrected test commit has not yet been confirmed at the time of this entry. The previous failed run's sweep metrics are valid as generated evaluator output but are not an acceptance pass because the unit suite failed. Wait for fresh Embodied Agent CI on commit 683f060... and verify all unit tests plus rerun marker before closing this investigation.
- No PPO/training/optimizer/checkpoint actions; no Main/Production, recovery checkpoint or production predictor changes.


### Запись OJ-089 — corrected-test acceptance CI launched

- После test-only fix commit 683f060378911759a98194d6b6a346035f6823a072a80e46b287706a99f55adc автоматически создан новый Embodied Agent workflow **Run ID 51835076025**; Environment tests job **160252561706**. При проверке job был IN_PROGRESS (setup Python ещё выполнялся; unit tests ещё не начались).
- ATen CPU Kernel Audit Run ID 51835075805 завершился SKIPPED, ожидаемо и не относится к acceptance.
- Continuity log OJ-088 сохранён и повторно прочитан; его commit d44003a373ca8c3e078733d009d72c39960272bf093bba82e4c67958a4e111cc не запускал дополнительный workflow. Следующий шаг — проверить Run 51835076025, unit tests и свежий sweep marker.


### Запись OJ-090 — Run 51835076025 выявил отсутствующую агрегацию multimodal diagnostics; исправление отправлено, CI pending

- Проверен Embodied Agent Run ID 51835076025, Environment tests job 160252561706 на commit 683f060378911759a98194d6b6a346035f6823a072a80e46b287706a99f55adc: FAILURE. Unit suite выполнил 158 тестов; 157 OK, 1 ERROR. Ошибка в том же тесте stateful signature switch, line 740: KeyError `mode_diagnostic_count`, теперь уже только для multimodal methods.
- Повторный аудит evaluator объяснил причину: `detailed_group_metrics()` формировал mode diagnostics, provenance и source counts в breakdowns (phase/family/signature/replication/episode), но верхний aggregate `by_method[method]` использовал только базовые метрики и не экспортировал эти поля. Тест корректно ожидал diagnostics на aggregate уровне; предыдущее test-only исправление не устранило контрактное несоответствие.
- Evaluator-only fix внесён в `experiments/embodied-agent/v3_stage_c_comparison.py`: aggregate method metrics теперь включают `mean_mode_distance`, `mode_diagnostic_count`, `prediction_prior_source_counts`, `prediction_cluster_provenance_counts` и `prediction_selected_cluster_counts`, рассчитанные по всем trials. Не менялись алгоритм прогноза, novelty decisions, обучение или production predictor.
- Fix commit: `022ae1811f35e4bf8deb29bc5ca719e269e089f4a2737b3aef61651daaa78fd9`.
- Новый acceptance workflow автоматически запущен: Embodied Agent Run ID **51836868777** (Run #669), первоначальный статус QUEUED; ATen CPU Kernel Audit Run ID 51836868775 — SKIPPED, ожидаемо.
- Предыдущий Run 51835076025 всё же выдал полный stateful sweep marker: 48 scenarios × 5 replications × 8 episodes × 2 noise × 2 thresholds × 8 methods = **61,440 trials**; 1,920 trials на method/noise/threshold cell. hidden_family_labels_used_by_learner=false; expected_novelty_labels_used_by_learner=false; production_predictor_modified=false.
- Equal-weight means across four noise/threshold cells из marker (до исправления вывода diagnostics):
  - multimodal_transition: FPR 0.011875, recall 0.253906, MAE 0.113944.
  - multimodal_nearest_prediction: FPR 0.011875, recall 0.253906, MAE 0.117631.
  - multimodal_provenance_transition: FPR 0.011875, recall 0.253906, MAE 0.113944.
  - hierarchical_shrinkage_1: FPR 0.475625, recall 0.620313, MAE 0.109852.
  - hierarchical_shrinkage_4: FPR 0.459063, recall 0.644531, MAE 0.113201.
  - hierarchical_shrinkage_8: FPR 0.435938, recall 0.658594, MAE 0.114987.
  - online_transition: FPR 0.492031, recall 0.616406, MAE 0.108634.
  - action_fallback_transition: FPR 0.485000, recall 0.617188, MAE 0.108330.
- Эти результаты — evaluator output, но Run 51835076025 не является acceptance pass из-за ошибки unit test. Они подтверждают прежний precision/recall trade-off: multimodal baseline снижает FPR примерно до 1.2%, но recall остаётся около 25.4%; nearest/provenance ablations не изменили decision rates.
- Следующий шаг: дождаться Run 51836868777, проверить все unit tests и свежий sweep marker, включая новые aggregate diagnostic counts и provenance/source breakdowns. PPO/training/optimizer/checkpoint jobs не запускать; Main/Production, recovery checkpoints и production predictor не изменялись.


### Запись OJ-091 — Run #669 принят; aggregate diagnostics проверены; установлен следующий изолирующий эксперимент

- Embodied Agent Run ID **51836868777** (Run #669), head commit `022ae1811f35e4bf8deb29bc5ca719e269e089f4a2737b3aef61651daaa78fd9`, Environment tests job **160258312591**: SUCCESS.
- Полный unit suite: **158 tests, 216.641s, OK**. Compile PPO v2 candidate scripts, self-repair main-write guard и Gymnasium environment checker — SUCCESS. Все условные PPO/Reptile/training/benchmark jobs SKIPPED (ожидаемо); обучение и оптимизаторы не выполнялись.
- Sweep marker `STAGE_C_STATEFUL_SIGNATURE_SWITCH_SWEEP=` получен и JSON parsed. Grid: 48 scenarios × 5 independent replications × 8 episodes × 2 noise × 2 thresholds × 8 methods = **61,440 trials**; 1,920 trials на method/noise/threshold cell. 40 known / 8 novel scenarios; 40 episodes per scenario; state persists across scenarios within family. `hidden_family_labels_used_by_learner=false`, `expected_novelty_labels_used_by_learner=false`, `production_predictor_modified=false`.
- Новый aggregate diagnostics контракт подтверждён: multimodal methods экспортируют `mode_diagnostic_count`, `mean_mode_distance`, `prediction_prior_source_counts`, `prediction_cluster_provenance_counts`, `prediction_selected_cluster_counts`. Для multimodal_transition diagnostics counts по четырём cells: 5730, 5730, 5678, 5678; mean mode distance около 0.02331. Источник prior: signature_local 5588–5640 и action_pooled 90 на cell. Provenance-aware variant сообщает signature_local и action_pooled_fallback (90 fallback на cell). Nearest variant выбирает кластеры по base prediction, но decision rates не меняет.
- Equal-weight means across four noise/threshold cells:
  - multimodal_transition: FPR **0.011875**, recall **0.253906**, MAE **0.113944**.
  - multimodal_nearest_prediction: FPR **0.011875**, recall **0.253906**, MAE **0.117631**.
  - multimodal_provenance_transition: FPR **0.011875**, recall **0.253906**, MAE **0.113944**.
  - hierarchical_shrinkage_1: FPR 0.475625, recall 0.620313, MAE 0.109852.
  - hierarchical_shrinkage_4: FPR 0.459063, recall 0.644531, MAE 0.113201.
  - hierarchical_shrinkage_8: FPR 0.435938, recall 0.658594, MAE 0.114987.
  - online_transition: FPR 0.492031, recall 0.616406, MAE 0.108634.
  - action_fallback_transition: FPR 0.485000, recall 0.617188, MAE 0.108330.
- Важное уточнение по prior provenance: в текущем stateful sweep все шесть визуальных signatures (violet/silver/teal/copper/obsidian/ivory) являются held-out по отношению к train signatures (amber/blue). Поэтому provenance-aware ablation почти всегда использует action-pooled fallback для обучающего prior; signature_local count в sweep возникает из evaluation-local online clusters. Отсутствие улучшения provenance variant в этом тесте не опровергает потенциальную пользу transfer по совпадающей training signature — совпадающая signature ещё не была проверена.
- Следующий evaluator-only шаг: создать matched-signature stateful grid с двумя реально присутствующими в training визуальными signatures (amber/rough и blue/smooth). Known pre/post controls должны точно соответствовать своим training transitions (amber: raw -0.10, processed ±0.20, cost 0.05; blue: raw +0.12, processed ±0.16, cost 0.04). Для каждой signature добавить две novel mechanics, сохраняя различие профилей и H1/H2 противоположные знаки. Повторить все 8 методов, те же 5 seeds, 8 episodes, 2 noise × 2 thresholds; измерить prior source, selected cluster provenance, FPR/recall/MAE по phase/signature. Это изолирует пользу signature-conditioned prior там, где он действительно существует в обучении.
- Не менять production predictor, не выполнять PPO/training/optimizer/checkpoint actions, не трогать main/Production или recovery checkpoints.


### Запись OJ-092 — matched-training-signature evaluator добавлен; Run #672 acceptance pending

- После принятого Run #669 спроектирован следующий evaluator-only эксперимент: предыдущий stateful sweep использовал шесть held-out visible signatures (violet/silver/teal/copper/obsidian/ivory), тогда как обучающие signatures — amber/rough и blue/smooth. Поэтому provenance-aware prior почти всегда корректно делал action-pooled fallback, и предыдущий sweep не проверял transfer при совпадении с обучающей signature.
- В `experiments/embodied-agent/v3_stage_c_comparison.py` добавлены два matched-signature family: amber/rough и blue/smooth, обе действительно присутствуют в `FAMILY_TRAINING_SCENARIOS`. Для каждой созданы known_pre/known_post controls, точно соответствующие её собственным обучающим H1/H2 transition, и два отличающихся novel mechanics. Novel profiles специально проверены относительно observable novelty tolerance; raw/processed значения остаются в границах среды.
- Добавлен `MATCHED_SIGNATURE_STATEFUL_EVALUATION_SCENARIOS` и phase mapping; learner получает обычные наблюдения и visible signatures, но не hidden family labels или expected novelty labels.
- Добавлен тест `test_matched_training_signatures_exercise_signature_conditioned_priors`: проверяет matching signatures, точное совпадение known controls с train, 16 scenarios (8 known/8 novel), 5 seeds × 8 episodes, 2 noise × 2 thresholds × 8 methods; ожидается 640 trials на method/cell. Тест отдельно требует, чтобы provenance-aware method реально использовал `signature_local` prior.
- Commits:
  - scenarios: `3e65ffe27188b867acc0d5219e159cce6bfc14d5d482e56c0723419f1324d63b`;
  - test: `2dc9a0df8fab83b05624232a10dcaeffbf39a44a595340f3a2a2bfa88c79a596`;
  - novelty-tolerance correction to scenario profiles: `330fb46247598347ef68b52a548e82a184406f8f3c254f4fe7f99db2181794c7` (current feature branch head at journal time).
- CI workflows triggered for successive commits: Run #670 ID `51882791499` (old scenario commit), Run #671 ID `51882814371` (test commit before profile correction), and latest Run #672 ID `51882837211` on corrected head `330fb46247598347ef68b52a548e82a184406f8f3c254f4fe7f99db2181794c7`. Latest Run #672 is the acceptance target; older runs are superseded by latest head.
- Next: wait for Run #672 Environment tests; if failure, inspect exact traceback and adjust evaluator/test only. If pass, parse `STAGE_C_MATCHED_SIGNATURE_STATEFUL_SWEEP=`, verify all 20,480 trials, `signature_local` prior usage, FPR/recall/MAE by method/phase/signature, and update journal. No PPO/training/optimizer/checkpoint execution; no production predictor or Main/Production changes.


### Запись OJ-093 — matched-signature sweep принят; signature-local prior не решает novelty recall

- Embodied Agent Run #672, workflow ID **51882837211**, acceptance head `330fb46247598347ef68b52a548e82a184406f8f3c254f4fe7f99db2181794c7`, Environment tests job **160406009263**: SUCCESS.
- Полный unit suite: **159 tests, 238.684s, OK**. PPO v2 candidate scripts compile, self-repair main-write guard и Gymnasium environment checker — SUCCESS. Все условные PPO/Reptile/training/benchmark jobs SKIPPED (ожидаемо); training/optimizer не запускались.
- Marker `STAGE_C_MATCHED_SIGNATURE_STATEFUL_SWEEP=` получен и JSON parsed. Grid подтверждён: 16 scenarios (8 known / 8 novel) × 5 replications × 8 episodes × 2 noise × 2 thresholds × 8 methods = **20,480 trials**; 640 trials на method/noise/threshold cell (320 known + 320 novel). Две обучающие сигнатуры реально совпадают: amber/rough и blue/smooth. `hidden_family_labels_used_by_learner=false`, `expected_novelty_labels_used_by_learner=false`, `production_predictor_modified=false`.
- Multimodal diagnostic counts: примерно 1,851–1,880 prior decisions на cell; signature-local prior доминирует (1,821–1,850), с малым fallback (30). Значит matched-signature тест действительно проверил локальный prior, а не только action-pooled fallback.
- Equal-weight means across 4 noise/threshold cells:
  - `multimodal_transition`: FPR **0.00625**, novelty recall **0.096875**, MAE **0.121494**.
  - `multimodal_nearest_prediction`: FPR **0.00625**, recall **0.096875**, MAE **0.118946**.
  - `multimodal_provenance_transition`: FPR **0.009375**, recall **0.1375**, MAE **0.115977**.
  - `hierarchical_shrinkage_1`: FPR **0.288281**, recall **0.750000**, MAE около **0.120372**.
  - `hierarchical_shrinkage_4`: FPR **0.261719**, recall **0.763281**, MAE около **0.123096**.
  - `hierarchical_shrinkage_8`: FPR **0.237500**, recall **0.775781**, MAE **0.125265**.
  - `online_transition`: FPR **0.289844**, recall **0.746094**, MAE **0.119091**.
  - `action_fallback_transition`: FPR **0.289844**, recall **0.746094**, MAE **0.119342**.
- Interpretation: signature-local multimodal prior gives a very conservative detector: near-zero FPR, but only ~9.7% recall (provenance-aware ~13.8%). Hierarchical methods retain substantially higher recall (~75–77.6%) at much higher FPR (~23.8–28.8%). At threshold 1.4 the multimodal recall is only 13.1–18.4%; hierarchical recall is 53.4–59.1% with FPR 4.1–15.0%. The provenance-aware variant improves recall and MAE versus multimodal control but increases FPR slightly; it does not close the gap to hierarchical methods. This confirms a real precision/recall calibration problem, not a missing-signature-only issue.
- Next evaluator-only investigation: isolate *why* signature-local prediction suppresses novelty flags. Inspect the detector's exact residual/uncertainty calculation and compare (a) pre-update predictive residual, (b) predictive interval width/coverage, and (c) novelty decision threshold, with diagnostics stratified by known_pre/known_post/novel_a/novel_b and signature. Prefer a small deterministic diagnostic harness with no changes to production predictor; test whether wide/overconfident intervals or update timing masks novelty. Add unit tests for metric accounting and verify no hidden labels reach learner. Do not select a production threshold from this synthetic sweep.
- No PPO, Reptile, training, optimizer, checkpoint promotion, production predictor, Main/Production, or recovery checkpoint changes.


### Запись OJ-094 — добавлена диагностика novelty gates для matched-signature multimodal detector; CI pending

- После Run #672 выполнен read-only audit логики novelty. В базовом `OnlineTransitionModel.update` решение использует `abs(error) > novelty_absolute_threshold` и `abs(error) / predictive_uncertainty > novelty_sigma_threshold`. Но multimodal subclass переопределяет решение: сравнивает `mode_distance` с `max(novelty_absolute_threshold, novelty_sigma_threshold * nearest_cluster_std)`, затем объединяет результат с affordance prediction error. Поэтому простое объяснение пропусков только широкой mixture uncertainty было неполным; для multimodal detector решающим является nearest-cluster spread.
- Добавлен evaluator-only test `test_matched_signature_residual_gate_diagnostics` в `experiments/embodied-agent/test_v3_stage_c_family_generalization.py`. Он оборачивает именно `_MultiModalHierarchicalModel.update` и собирает по фазам/actions: absolute residual, predictive uncertainty, normalized surprise, nearest-mode distance/threshold, прохождение каждого gate, affordance error и итоговое novelty decision. Диагностический harness использует 2 sensor noise levels, 2 visible families, 4 scenario phases, 5 seeds; метаданные phase остаются только в evaluator closure и не передаются learner.
- Изменения тестового harness прошли последовательные исправления границ instrumentation: исключены model-training updates; учтены early-stop interaction counts; исправлено перехватывание subclass update вместо base-class update, чтобы получать фактические `mode_distance` и `mode_threshold`. Последний commit на feature branch: `4d03305ce078852a2555dd9b8be7d5df1bb3e82d712f8e03178f377444f263aa`.
- Latest acceptance workflow Run #679 ID **51888263260**, Environment tests job **160423394496**, на commit `4d03305...`: QUEUED на момент записи. Более ранние Runs #675–#678 superseded by latest head; их результаты не считать acceptance для текущего harness.
- После CI: если тест пройдёт, извлечь `STAGE_C_MATCHED_SIGNATURE_RESIDUAL_GATES=` и сравнить gate pass rates с итоговым novelty rate по фазе/action. Если упадёт, исправлять только evaluator instrumentation/test. Не менять production predictor и не подбирать production threshold на синтетическом наборе.
- PPO/Reptile/training/optimizer/checkpoint promotion остаются запрещены; Main/Production и recovery checkpoints не затронуты.


### Запись OJ-095 — результаты gate diagnostics; исправления тестов; Run #680 pending

- Run #679 / workflow **51888263260**, job **160423394496**, commit `4d03305...`: FAILED, `Ran 160 tests`, failures=2. PPO compile/self-repair/Gymnasium checks были SKIPPED из-за раннего падения unit tests; все training/PPO/Reptile jobs SKIPPED.
- Диагностический marker `STAGE_C_MATCHED_SIGNATURE_RESIDUAL_GATES=` успешно выведен до assertion. Для process actions по четырём фазам mean mode threshold ~**0.10**, mean mode distance ~**0.013–0.025**, mode gate 0%; для sample_processed mode gate обычно 0–5% несмотря на absolute error gate 89–90% в известных фазах и 0% для новизны processing delta. Примеры: known_pre/sample_processed mean |error| 0.1823, mode distance 0.0230, threshold 0.10, mode gate 5%, final novelty 5%; known_post/sample_processed mean |error| 0.1805, mode distance 0.0206, threshold 0.10, mode gate 0%. Это указывает на несогласованность между raw/processed residual и тем, что multimodal novelty gate реально сравнивает: nearest-mode distance может оставаться маленьким, хотя ошибка полного prediction велика. Диагностический summary охватывает все 4 phases; captured interactions = 460.
- Failure 1: `test_matched_signature_residual_gate_diagnostics` использовал неверную верхнюю оценку числа взаимодействий (460 observed vs 240 bound); upper bound removed, minimum meaningful coverage assertion retained.
- Failure 2: существующий `test_learner_update_boundary_excludes_evaluator_and_hidden_metadata` был случайно переключён на patch multimodal subclass, хотя evaluator этого теста использует базовый OnlineTransitionModel. Восстановлен правильный patch target `OnlineTransitionModel.update`.
- Fix commit: `1e21225709208a5d4f249a56caef9356d39343930c3854cac9ad6fc1a9aa8d79`.
- Acceptance Run #680 workflow **51899281227**, Environment tests job **160458691605**, на исправленном commit: QUEUED на момент записи. Проверить полный suite, marker, а затем все CI guard checks.
- Не делать вывод, что gate полностью подавляет novelty: текущие агрегаты показывают частичное прохождение в отдельных sample-processed сценариях, но сильное несоответствие между full prediction residual и nearest-cluster mode distance. Следующий анализ — проверить, почему novelty gate сравнивает nearest-mode distance, а не соответствующий компонентный residual; проверить единицы измерения/знак/сопоставимость predicted delta и measured delta и кластеризацию по action-token. Только evaluator diagnostics; никаких production изменений до независимой валидации.
- Main/Production, recovery checkpoints, PPO, Reptile, обучение и оптимизаторы не затронуты.


### Запись OJ-096 — выявлена и исправлена утечка состояния между diagnostic replications; повторный CI Run #681

- Дополнительная проверка диагностического marker из Run #679 обнаружила методологическую ошибку в новом test harness: один обученный multimodal learner использовался последовательно для всех пяти seed-повторов. Это позволяло модели переносить уже увиденную новую механику из одного seed в следующий, искусственно уменьшая mode distance и novelty rate. Поэтому численные gate rates из OJ-095 для residual diagnostic marker **не являются валидными независимыми репликациями** и не должны использоваться как вывод о качестве детектора. Основной matched-signature sweep Run #672 не затронут: его replication lifecycle задаётся отдельным evaluator и прошёл acceptance.
- Исправлен порядок циклов в `test_matched_signature_residual_gate_diagnostics`: теперь для каждого noise × seed создаётся свежая обученная модель; внутри одной репликации сохраняется состояние между ordered scenarios одной семьи, но состояние не переносится между seed. Это соответствует protocol основного stateful evaluator.
- Предыдущие два unit-test failures Run #679 также исправлены в commit `1e21225709208a5d4f249a56caef9356d39343930c3854cac9ad6fc1a9aa8d79`: корректный patch target для learner-boundary test и реалистичная проверка объёма диагностических interactions.
- Исправление replication lifecycle commit: `40ccbed9504822402dbb0cbbf3af93464e27d79c5e080838c2bdbd0c4cc182d8`.
- Latest acceptance Run #681 workflow **51899389707**, Environment tests job ещё не получен (run QUEUED на момент записи). ATen audit run #499 в процессе; ожидается SKIPPED.
- После Run #681 заново извлечь gate marker и только его считать валидным для анализа. В случае успешного теста проверить, что пять seed independent, состояние сохраняется только между scenario одной семьи, и все phase/action buckets заполнены. Не менять production predictor и не переносить thresholds в production.
- Важно: формулировка из OJ-095 о том, что mode gate уже доказанно подавляет novelty, отозвана до получения корректной независимой диагностики. Подтверждённым остаётся только кодовый факт: multimodal update определяет novelty по расстоянию измеренного energy delta до ближайшего кластера, а не по residual относительно агрегированного mixture prediction.
- Main/Production, recovery checkpoints, PPO, Reptile, обучение и оптимизаторы не затронуты.


### Запись OJ-097 — независимая residual-gate диагностика завершена; Run #681 SUCCESS

- Embodied Agent Run #681, workflow **51899389707**, Environment tests job **160459041746**, commit **40ccbed9504822402dbb0cbbf3af93464e27d79c5e080838c2bdbd0c4cc182d8**: SUCCESS. Полный unit suite: **160 tests, 151.761s, OK**. PPO candidate compile, self-repair main-write guard и Gymnasium default/meta/held-out environment checks прошли. Все conditional PPO/Reptile/training/benchmark jobs SKIPPED (ожидаемо).
- Marker `STAGE_C_MATCHED_SIGNATURE_RESIDUAL_GATES=` получен повторно после исправления replication lifecycle. Harness теперь запускает свежую обученную модель для каждого noise × seed; состояние сохраняется только внутри ordered scenarios одной семьи. Таким образом, эти значения заменяют отозванные diagnostic numbers из OJ-095.
- Основной сигнал диагностики: multimodal novelty решение не следует за большим full prediction residual, поскольку subclass gate опирается на nearest-mode distance. В четырёх scenario phases средний mode threshold около **0.10**, тогда как mean mode distance обычно **0.010–0.071**.
- Детали по фазам/actions (rate = доля interactions, прошедших gate / итоговое novelty):
  - known_pre / sample_processed: absolute gate **92.5%**, sigma gate **50%**, mode gate **5%**, final novelty **5%**; mean |error| **0.1828**, mean mode distance **0.0236**, threshold **0.10**.
  - known_post / sample_processed: absolute gate **97.5%**, sigma gate **47.5%**, mode gate **2.5%**, final novelty **2.5%**; mean |error| **0.1826**, mode distance **0.0197**, threshold **0.10**.
  - novel_a / sample_processed: absolute gate **79.2%**, sigma gate **4.2%**, mode gate **8.3%**, final novelty **8.3%**; mean |error| **0.1202**, mode distance **0.0461**, threshold **0.10**.
  - novel_b / sample_processed: absolute gate **95.7%**, sigma gate **56.5%**, mode gate **8.7%**, final novelty **8.7%**; mean |error| **0.2009**, mode distance **0.0343**, threshold **0.10**.
  - novel_a / sample_raw: absolute gate **100%**, sigma gate **100%**, mode gate **40%**, final novelty **40%**; mean |error| **0.2456**, mode distance **0.0713**.
  - novel_b / sample_raw: absolute gate **100%**, sigma gate **100%**, mode gate **42.5%**, final novelty **42.5%**; mean |error| **0.2470**, mode distance **0.0701**.
  - process actions: final novelty **0%** in known_pre, known_post, novel_a and novel_b; mean mode distance **0.010–0.037**, threshold **0.10**. For known process controls all gates are 0%; novel process samples also fail the mode gate despite sigma gate 25–34.8%.
- Interpretation: the dominant bottleneck is now localized more precisely: raw sampling transitions produce detectable nearest-mode separation in a portion of novel cases, but processing transitions and many sample_processed novel cases remain inside the learned nearest-mode radius. The absolute residual/sigma gates are diagnostic signals, not the actual multimodal novelty decision. This does **not** justify lowering a production threshold: such a change could increase false positives and requires a separately designed evaluator comparison with matched known controls and independent replications.
- Next evaluator-only step: inspect training-cluster construction and the semantic meaning/scale of each transition component (raw sample vs processed sample vs process action); determine whether clusters pool transitions that should be conditioned on visible action parameters or stage. Add targeted diagnostics/tests before considering any detector redesign. Keep production predictor unchanged.
- No PPO, Reptile, training, optimizer updates, checkpoint promotion, Main/Production, browser simulation or recovery checkpoints were changed.


### Запись OJ-098 — уточнение области применимости OJ-097: residual harness использует action-pooled prior

- Повторный read-only аудит после Run #681 обнаружил важное уточнение: test_matched_signature_residual_gate_diagnostics вызывает _train_multimodal_model(0.005, seed=2991) с defaults provenance_aware=False. Следовательно, диагностический residual harness OJ-097 измеряет multimodal detector с **action-pooled prior**, а не provenance-aware signature-matched prior. Внутренние online clusters локально хранятся по (action_token, visible_signature), но их начальная prior-копия для этого harness выбирается из общего пула по action token.
- Поэтому численные gate rates OJ-097 валидны для независимых replication именно этого pooled-prior detector, но их нельзя напрямую переносить на multimodal_provenance_transition или трактовать как доказательство поведения signature-local prior. Это уточнение не отменяет вывод о механизме абсолютного nearest-mode порога для pooled variant.
- Следующий evaluator-only шаг: повторить тот же threshold/gate diagnostic как минимум для двух конфигураций provenance_aware=False/True, а затем проверить matched-signature provenance prior отдельно. Для каждой конфигурации использовать свежую модель на каждый noise × seed; сохранять состояние только внутри семьи; учитывать known false positives и novel recall по trial, а не только interaction-level gate counts. Сначала проверить effect of novelty_absolute_threshold и nearest-cluster spread, не меняя production predictor.
- CI Run #681 остаётся валидным для текущего кода и 160-test suite; это методологическое уточнение охвата diagnostic harness, а не тестовый дефект. Main/Production, checkpoints, PPO, Reptile, training и optimizers не затронуты.


### Запись OJ-099 — добавлен matched-signature provenance × absolute-gate evaluator; Run #682 pending

- После уточнения OJ-098 добавлен evaluator-only test test_matched_signature_provenance_and_absolute_gate_sweep в experiments/embodied-agent/test_v3_stage_c_family_generalization.py.
- Sweep независимо сравнивает provenance_aware=False/True и novelty_absolute_threshold 0.02/0.05/0.10 при sigma threshold 1.0; два noise levels (0.005/0.04), пять evaluation seeds, две matched-signature семьи и четыре known/novel phases. Для каждой комбинации создаётся свежая модель на noise × seed × family × configuration; состояние сохраняется только между ordered scenarios одной семьи.
- Отчёт разделяет trial-level known false-positive rate / novel recall и interaction-level nearest-mode gate rates, mean distance и actual mode threshold. Evaluator labels используются только для итоговой группировки; learner получает только публичные observations/actions/measured outcomes. Production predictor не меняется.
- Commit: 8a46f08b83937e9baa199552925825e0ff2aa405bf48a5af0dac04730e2aebff.
- Acceptance Run #682, workflow ID **51908064567**, Environment tests job **160486700689**, на текущем feature branch head: IN_PROGRESS на момент записи; checkout завершён, Python setup выполнялся. После завершения извлечь marker STAGE_C_MATCHED_SIGNATURE_PROVENANCE_ABSOLUTE_GATE_SWEEP=, проверить suite и guard checks, затем сравнить pooled vs provenance-aware threshold trade-offs.
- PPO, Reptile, training, optimizer updates, checkpoint promotion, Main/Production, browser simulation и recovery checkpoints не затронуты.


### Запись OJ-100 — первый provenance × threshold sweep; исправлена ошибка счётчика теста

- Acceptance Run #682, workflow **51908064567**, job **160486700689**, commit `8a46f08b...`: unit suite выполнил 161 тест, но завершился с одним assertion failure в новом sweep: фактическое число trials **960**, ошибочно ожидалось **480**. Marker sweep был полностью напечатан до assertion; compile/guard/Gymnasium шаги были пропущены из-за test failure. Все остальные 160 тестов прошли.
- Исправлена только арифметика harness: у каждой семьи 8 сценариев, поэтому ожидаемый размер `6 configurations × 2 noise × 5 seeds × 2 families × 8 scenarios = 960`; ожидаемые per-phase known/novel counts — по 40. Исправление commit **7557bf88fdf582b915442bc05c43f2337f1f0483b9c3d90b1eefcad56d46b69d**. Production code не менялся.
- Предварительные evaluator результаты Run #682 (они валидны как данные выполненного sweep, но acceptance suite требует повторного зелёного CI):
  - Pooled prior, absolute floor 0.05 (0.02 фактически даёт те же effective thresholds): known-pre FPR **27.5%**, known-post **15.0%**; novel-a recall **67.5%**, novel-b **72.5%**.
  - Pooled prior, floor 0.10: known-pre FPR **5.0%**, known-post **2.5%**; novel-a recall **45.0%**, novel-b **47.5%**.
  - Provenance-aware prior, floor 0.05: known-pre FPR **35.0%**, known-post **12.5%**; novel-a recall **77.5%**, novel-b **80.0%**.
  - Provenance-aware prior, floor 0.10: known-pre FPR **10.0%**, known-post **0%**; novel-a recall **52.5%**, novel-b **55.0%**.
  - For both prior variants, configured absolute floors 0.02 and 0.05 produced identical results because effective mode threshold is clamped by nearest-cluster spread (mean threshold ~0.05). The sweep therefore reveals an effective floor, not three distinct operating points.
- Interpretation: provenance matching improves recall in this evaluator at the cost of more known-pre false positives; raising the absolute floor reduces false positives but materially reduces novel recall. No tested point is a validated universal operating point. Do not change production thresholds or enable PPO from these results.
- No PPO, Reptile, training, optimizer updates, checkpoint promotion, Main/Production, browser simulation or recovery checkpoints were changed. Awaiting CI for corrected assertion commit.

### Запись OJ-101 — подтверждён Run #684 после исправления фазовых assertions

- CI workflow **51915425377**, Environment tests job **160510096475**, commit `2a3ab235ecf0bb90103b6d339a05697ef3b6d7fd5cbbbb9ed0564ccfbf76189d`: **SUCCESS**, все **161 тест** прошли. Исправление проверяет phase-specific labels: known phases содержат 40 known / 0 novel, novel phases — 40 novel / 0 known. PPO candidate compile, Main-write guard и Gymnasium checker прошли. Conditional PPO/Reptile/training jobs пропущены; обучения не было.

### Запись OJ-102 — noise-stratified matched-signature sweep; Run #685 успешно завершён

- Evaluator-only commit **e91b1da99155a72487e64307b76be668dccc34a990a253e1cb1ac407be15d9ce** добавил раздельную статистику для observation noise **0.005** и **0.040**. Изменён только `experiments/embodied-agent/test_v3_stage_c_family_generalization.py`; trial rows и interaction gate rows содержат noise key, метрики группируются по configuration × noise × phase (и action для interaction gates). Production predictor и пороги не менялись.
- CI workflow **51918160079**, Environment tests job **160518836924**, commit `e91b1da...`: **SUCCESS**, **161 tests passed** за **153.043s**. PPO candidate scripts compiled; `SELF_REPAIR_MAIN_WRITE_GUARD_PASSED`; `GYMNASIUM_ENVIRONMENT_CHECK_PASSED_FOR_DEFAULT_META_AND_HELD_OUT_TASKS`. Все conditional PPO/Reptile/training/benchmark jobs SKIPPED. Никакого обучения не запускалось.
- Sweep marker `STAGE_C_MATCHED_SIGNATURE_PROVENANCE_ABSOLUTE_GATE_SWEEP` получен. Полный объём — **960 trials**: 6 configurations × 2 noise strata × 4 phases × 20 trials. Для каждой configuration/noise/phase подтверждено 20 trials.
- Trial-level результаты (FPR known_pre / known_post; recall novel_a / novel_b):
  - Pooled prior, absolute 0.02 и 0.05 (результаты идентичны): noise 0.005 — **0% / 0% FPR**, **50% / 60% recall**; noise 0.040 — **55% / 30% FPR**, **85% / 85% recall**.
  - Pooled prior, absolute 0.10: noise 0.005 — **0% / 0% FPR**, **50% / 50% recall**; noise 0.040 — **10% / 5% FPR**, **40% / 45% recall**.
  - Provenance-aware prior, absolute 0.02 и 0.05 (результаты идентичны): noise 0.005 — **0% / 0% FPR**, **75% / 75% recall**; noise 0.040 — **70% / 25% FPR**, **80% / 85% recall**.
  - Provenance-aware prior, absolute 0.10: noise 0.005 — **0% / 0% FPR**, **50% / 60% recall**; noise 0.040 — **20% / 0% FPR**, **55% / 50% recall**.
- Важное наблюдение: в низком noise stratum FPR равен 0% во всех конфигурациях; при noise 0.040 FPR резко растёт для low-floor конфигураций, особенно known_pre. Novel recall при этом также часто растёт. Повышение absolute floor до 0.10 снижает high-noise FPR, но снижает recall. Configured floors 0.02 и 0.05 остаются эквивалентны из-за effective nearest-mode threshold floor около 0.05.
- Interaction-level диагностика подтверждает рост nearest-mode distance при высоком шуме. Например, provenance-aware / absolute 0.05 для sample_processed: known_pre mode-gate rate **0% → 53.8%**, novel_a **50% → 42.9%**, novel_b **50% → 62.5%** (noise 0.005 → 0.040); counts vary by action/phase because interaction availability differs. Эти показатели не следует смешивать с trial-level rates.
- Интерпретация: noise sensitivity — крупный фактор и возможный источник известных ложных срабатываний. При этом выборки малы (20 trials на phase/noise/config), а метрики имеют крупный шаг 5%; результаты диагностические, не доказательство production-ready threshold. Не менять production predictor/thresholds и не возобновлять PPO на основании этого sweep.
- Следующий read-only/evaluator-only шаг: проверить генерацию шумовых наблюдений и разложить high-noise false positives по seed, family, scenario, action и первому/последующим interaction. Убедиться, что заданный noise std одинаково применяется ко всем сравниваемым типам действий и что learner не получает labels. Затем при необходимости расширить число независимых seeds. Main/Production, PPO, Reptile, training, optimizers, checkpoint promotion и recovery checkpoints не затронуты.

### Запись OJ-103 — matched-vs-shifted training-noise sweep; Run #686 SUCCESS

- Evaluator-only commit **8b0f4efadb7ffa908066666b555e7cdf52bbd3ab97fbe7eeb0c5630cf1037008** расширил `test_matched_signature_provenance_and_absolute_gate_sweep`: добавлен фактор training noise **0.005 / 0.040**, независимо от evaluation noise **0.005 / 0.040**. Сравниваются pooled/provenance-aware prior и absolute floors 0.02/0.05/0.10. Изменён только evaluator test file; production predictor, model implementation, thresholds и training pipeline не менялись.
- CI workflow **51918968512**, Environment tests job **160521427681**, Run #686: **SUCCESS**. **161 tests passed** за **151.363s**. PPO candidate compile, Main-write guard и Gymnasium checker прошли. Conditional PPO/Reptile/training/benchmark jobs SKIPPED; обучения не было.
- Sweep marker получен. **1,920 trials**: 12 configurations × 2 evaluation-noise strata × 4 phases × 20 trials. Для каждой configuration/evaluation-noise/phase в trial metrics присутствует 20 наблюдений.
- Равновзвешенное среднее по 6 detector configurations для каждой пары training/evaluation noise (trial-level FPR known_pre / known_post; recall novel_a / novel_b):
  - train **0.005**, eval **0.005**: FPR **0% / 0%**; recall **58.3% / 63.3%**.
  - train **0.005**, eval **0.040**: FPR **46.7% / 19.2%**; recall **70.8% / 72.5%**.
  - train **0.040**, eval **0.005**: FPR **10.0% / 3.3%**; recall **64.2% / 65.8%**.
  - train **0.040**, eval **0.040**: FPR **41.7% / 7.5%**; recall **60.8% / 66.7%**.
- Интерпретация: train/eval noise mismatch влияет на false positives, но простое обучение на большем noise не нормализует detector. При evaluation noise 0.040 FPR остаётся высоким даже после high-noise training; при low-noise evaluation high-noise training также оставляет ненулевые FPR. Более высокий absolute floor 0.10 снижает FPR в некоторых ячейках, но уменьшает novelty recall. Provenance-aware prior повышает recall в части режимов ценой ложных срабатываний. 20 trials на phase/config/noise — небольшая выборка (шаг метрики 5%); усреднение шести конфигураций не является доказательством универсального поведения.
- Interaction-level gate counts различаются между action/phase из-за разной доступности interaction records; эти значения не смешивались с trial-level FPR/recall. Learner использует только observations/actions/measured outcomes; evaluator labels применяются для финальной группировки.
- Следующий шаг: увеличить независимые seed replications, сохраняя изоляцию модели между seed × noise × family, и отдельно оценить known-pre false positives по scenario/seed/action. Нужен также контроль, что шум измерения имеет одинаковую статистическую интерпретацию при train и eval. До этого не менять production predictor/thresholds и не запускать PPO. Main/Production, optimizers, Reptile, checkpoints и recovery state не затронуты.

### Запись OJ-104 — независимые training-seed replications для matched-noise sweep; Run #687 SUCCESS

- Evaluator-only commit **4fec4620dd05ac908285fd46bb2436a60d001174f6492bb475d599ff6d43fc05** изменил только `experiments/embodied-agent/test_v3_stage_c_family_generalization.py`: matched-signature sweep расширен с 5 до **20 независимых evaluation seeds** `(11, 23, 37, 53, 71, 89, 101, 127, 149, 173, 197, 223, 251, 277, 307, 331, 359, 383, 409, 433)`. Для каждой комбинации training-noise × configuration × evaluation-noise × seed × family создаётся свежая модель; training seed детерминированно отделён как `seed + 100_000`. Состояние модели сохраняется только внутри упорядоченных сценариев одной семьи одной репликации. Между seeds/families/configurations модели не переиспользуются. Отдельный residual-gate diagnostic выше в том же файле намеренно не изменялся и по-прежнему использует прежний фиксированный training seed; новые результаты OJ-104 относятся только к matched-signature provenance/absolute-gate sweep.
- Acceptance CI workflow **51923965211** (Run #687), Environment tests job **160537571450**, commit **4fec462...**: **SUCCESS**. **161 tests passed** за **257.378s**. PPO candidate compile, `SELF_REPAIR_MAIN_WRITE_GUARD_PASSED` и `GYMNASIUM_ENVIRONMENT_CHECK_PASSED_FOR_DEFAULT_META_AND_HELD_OUT_TASKS` подтверждены логами. Все conditional PPO/Reptile/training/benchmark jobs SKIPPED; обучение и оптимизаторы не запускались.
- Marker `STAGE_C_MATCHED_SIGNATURE_PROVENANCE_ABSOLUTE_GATE_SWEEP` получен и JSON разобран. **7,680 trials** подтверждены: 12 configurations × 2 evaluation-noise strata × 4 phases × 80 trials. Для каждой configuration/evaluation-noise/phase count равен 80. Это 20 seeds × 2 families × 8 scenarios на phase/config/noise.
- Равновзвешенное объединение шести detector configurations (две provenance настройки × три absolute floors) при каждом training/evaluation-noise pair; в каждой фазе **480 trials**. Trial-level FPR для known_pre / known_post и novelty recall для novel_a / novel_b:
  - train noise **0.005**, eval noise **0.005**: FPR **0% / 0%**; recall **62.1% / 67.1%**.
  - train noise **0.005**, eval noise **0.040**: FPR **26.3% / 8.3%**; recall **70.8% / 67.3%**.
  - train noise **0.040**, eval noise **0.005**: FPR **11.7% / 1.3%**; recall **67.1% / 62.7%**.
  - train noise **0.040**, eval noise **0.040**: FPR **34.0% / 10.6%**; recall **72.5% / 63.1%**.
- Интерпретация: увеличение числа независимых replications не устранило noise sensitivity. При eval noise 0.040 known-pre FPR остаётся высоким (26.3–34.0%) при обоих training-noise уровнях; high-noise training не нормализует детектор. При eval noise 0.005 high-noise training тоже оставляет ненулевой known-pre FPR (11.7%), тогда как low-noise training дал 0% в агрегате. Novel recall остаётся умеренным/высоким и меняется вместе с FPR; универсального operating point не выявлено. Усреднение шести конфигураций скрывает trade-offs между provenance и absolute floors, поэтому эти aggregate rates нужны для сравнения train/eval noise, но не для выбора порогов.
- Выборки увеличены до 480 trials на phase/train-noise/eval-noise aggregate; это всё ещё синтетический evaluator и не production validation. Noise в этом harness добавляется к измеренному `energy_delta`, а не к состоянию мира; результаты описывают measurement/outcome noise, а не state corruption. Learner получает только observations/actions/measured outcomes; expected-novelty labels используются для итоговой evaluator группировки.
- Следующий read-only/evaluator-only шаг: разложить Run #687 false positives по individual seed, family, scenario, action и detector configuration; проверить, не сосредоточен ли known_pre FPR в отдельных сценариях/семьях или конкретных seeds. Сравнить provenance/threshold конфигурации по отдельности, а не только в агрегате. До воспроизводимого улучшения не менять production predictor/thresholds и не запускать PPO. Main/Production, checkpoints, recovery state, PPO, Reptile, training и optimizers не затронуты.

### Запись OJ-105 — стратификация ложных срабатываний по seed/family/scenario/action; Runs #688–#689 SUCCESS

- Инструментирование evaluator-only: commit **f20fedfb29ba1214159b8544e8e2c5e6a628ae64eb60ece1330e205cf17f6551** добавил фактическую последовательность действий в результат _run_trial; commit **ce38d206452c524a62ce0385f780ac2826583e27f590ed478707e76665c9a096** сохранил в matched-signature sweep trial-level поля seed, family_id, scenario_id, first_detection_action и вывел отдельные сводки по seed/family/scenario/action. Изменены только evaluator/helper и его test file; production predictor/thresholds не изменялись.
- Run #688 workflow **51924825563**, Environment job **160540288496**, commit **f20fedf...**: SUCCESS. Run #689 workflow **51924829269**, Environment job **160540300802**, commit **ce38d20...**: SUCCESS. Run #689 включил оба commits. **161 tests passed** за **162.736s**; PPO candidate compile, Main-write guard и Gymnasium checker прошли. Все PPO/Reptile/training/benchmark jobs SKIPPED.
- Run #689 marker JSON содержит 12 configurations и стратифицированные метрики. По каждому config × eval-noise × phase 80 trials; по каждой комбинации training-noise/eval-noise объединение шести detector configurations даёт 480 trials на phase. Перекрёстная сверка trial counts и фаз подтверждена.
- Главный результат: при eval noise **0.005** и train noise **0.005** known-pre и known-post FPR равны **0/480** для всех шести конфигураций в агрегате. При train noise **0.040**, eval noise **0.005**, known-pre FPR становится **46/480 = 9.6%** (из них все 46 false alarms приходятся на H1 known-pre сценарии); known-post **6/480 = 1.25%**.
- При eval noise **0.040**:
  - train noise 0.005: known-pre **126/480 = 26.25%**, known-post **40/480 = 8.33%**.
  - train noise 0.040: known-pre **163/480 = 33.96%**, known-post **51/480 = 10.63%**.
  - Поэтому высокие FPR не вызваны только одним неудачным seed: ошибки распределены по обоим семействам и многим seed, хотя интенсивность заметно варьирует. Наибольший seed-level known-pre FPR при train/eval 0.005/0.040 — 22/24 для seed 71; при 0.040/0.040 — 19/24 для seed 71. Самые низкие seeds могут иметь 0/24, что указывает на существенную вариативность репликаций, а не один единственный универсальный провал.
- Сценарная стратификация выявляет систематическую асимметрию H1/H2: при train/eval 0.005/0.040 known-pre FPR для H1 составляет 42/120 (family-a) и 35/120 (family-b), для H2 — 27/120 и 22/120. При 0.040/0.040 H1 — 63/120 и 47/120, H2 — 23/120 и 30/120. То есть ложные срабатывания особенно сосредоточены в известных H1 controls; это нельзя свести к одному семейству.
- В конфигурациях с absolute floor 0.02 и 0.05 результаты по-прежнему идентичны. Floor 0.10 резко снижает known-pre FPR, но одновременно снижает novel recall; пример при train/eval 0.005/0.040: pooled prior novel-a/novel-b 32/80 и 34/80 при FPR 2/80 и 0/80; provenance prior 48/80 и 41/80 при FPR 4/80 и 0/80. Для более низкого floor recall выше, но false alarms значительно больше. Универсальный operating point не найден.
- По первому действию срабатывания при eval noise 0.040 на всех шести конфигурациях и двух training-noise уровнях больше всего известных false alarms впервые регистрируется на sample_processed (74 при train noise 0.005; 91 при 0.040), далее sample_raw (36; 54), затем process (16; 18). Это абсолютные counts, не action-conditioned rates: число возможностей выполнить каждое действие отличается, поэтому нельзя делать вывод о вероятности ошибки на одно действие без знаменателей.
- Интерпретация: noise sensitivity подтверждена независимыми training seeds и теперь локализована точнее: измерительный шум искажает известные H1 controls, сильнее при provenance-aware низком floor; высокие false alarms распределены по seed/family, но имеют сценарную асимметрию H1/H2 и чаще всего впервые проявляются на sample_processed. Это всё ещё синтетический evaluator; не основание для production threshold tuning или PPO.
- Следующий evaluator-only шаг: проверить причинный механизм H1 known-pre ошибок — сравнить абсолютную величину измеренного residual, predicted uncertainty, nearest-cluster spread/effective threshold и mode distance на уровне каждого action interaction; добавить matched low-noise controls и high-noise controls с фиксированными noise draws для парного сравнения. Проверить action-conditioned denominators. Не менять production predictor/thresholds, не запускать PPO/Reptile/training/optimizers. Main/Production, checkpoints и recovery state не затронуты.

### Запись OJ-106 — paired-noise H1 interaction trace выявил непосредственный novelty gate; Run #691 SUCCESS

- Evaluator-only helper commit **31a71c2064fd53fec11487cb06432d674bed68df203f257d5796609b01c201aa** добавил в _run_trial необязательные controls: interaction trace, заранее заданные standard-normal noise draws и режим продолжения всех действий после novelty decision. Default behavior не меняется: trace выключен, шум генерируется прежним RNG, early stop остаётся включён. Test commit **07de42b858659e9dcbc6ed2fbbe007167b154bf15af0a23f235744f3d648df95** добавил парный H1 known-pre diagnostic.
- Диагностический дизайн: 8 конфигураций (training noise 0.005/0.040 × provenance false/true × absolute floor 0.05/0.10), два eval noise (0.005/0.040), 20 независимых seeds, две H1 known-pre семьи, три action interactions. Итого 640 trials / **1,920 action-level observations**. Для каждого seed/action заранее генерировался один standard-normal draw и переиспользовался при обоих evaluation-noise уровнях; одна и та же свежая обученная модель копировалась для двух paired eval runs. Поэтому мир/истинный outcome и шумовой draw сопоставимы; изменяется только множитель measurement noise. При диагностике early stop выключен исключительно для полного action denominator; это не меняет production/основной evaluator.
- Run #691 workflow **51926177740**, Environment job **160544575472**, head **07de42b...**: SUCCESS. **162 tests passed** за **164.964s**. PPO candidate compile, Main-write guard и Gymnasium checker прошли. Все PPO/Reptile/training/benchmark jobs SKIPPED; обучение не запускалось.
- Sweep вывел 8 config × 2 eval noise × 3 action groups = 48 rows; каждый action bucket содержит ровно 40 попыток. Во всех 48 rows false_alarm_count точно равен mode_gate_count. Следовательно, все зарегистрированные false alarms на этих H1 controls прошли именно nearest-mode gate; отдельные affordance-error false alarms не добавили случаев сверх него.
- При train noise **0.005**, floor **0.05**, eval noise **0.005** false alarms равны 0/40 на каждом действии для pooled и provenance-aware priors. При paired eval noise **0.040**:
  - pooled prior: sample_processed **6/40 (15%)**, sample_raw **8/40 (20%)**, process **0/40**;
  - provenance-aware: sample_processed **12/40 (30%)**, sample_raw **8/40 (20%)**, process **0/40**.
- При train noise **0.040**, floor **0.05**, FPs уже присутствуют при low eval noise: pooled sample_processed **3/40**, sample_raw **8/40**; provenance-aware process **2/40**, sample_processed **4/40**, sample_raw **8/40**. При eval noise 0.040: pooled sample_processed **11/40**, sample_raw **10/40**; provenance-aware process **4/40**, sample_processed **16/40**, sample_raw **10/40**.
- При eval noise 0.040 mean absolute measurement noise на sample_processed/sample_raw около **0.0321/0.0325** против **0.0040/0.0041** при eval noise 0.005. Для train noise 0.005 pooled sample_processed mean mode distance увеличился **0.0057 → 0.0242**, sample_raw **0.0047 → 0.0319** при неизменном effective threshold 0.05. Provenance-aware sample_processed: **0.0057 → 0.0328**. При train noise 0.040 provenance-aware sample_processed: **0.0272 → 0.0455**, близко к порогу 0.05. Эти сдвиги согласуются с ростом ложных срабатываний.
- Ключевой разрыв сигналов: sample_processed mean absolute prediction residual остаётся примерно **0.180–0.183**, а mean prediction uncertainty примерно **0.187–0.193** между paired eval noise levels; при этом nearest-mode distance растёт вместе с injected measurement noise и именно его gate совпадает со всеми false alarms. Значит, этот дефект нельзя объяснить одним только residual/uncertainty test: multimodal novelty decision использует расстояние измеренного outcome до ближайшего mode cluster. High-noise training дополнительно поднимает базовый mode distance даже при low-noise evaluation. Это подтверждает конкретный механизм, но пока только на двух синтетических H1 controls.
- Floor **0.10** устраняет почти все FPs в этом малом diagnostic subset, но это не рекомендация к production настройке: subset узкий, а общий matched sweep уже показывает recall trade-off. Не менять production predictor/thresholds на основании этого теста.
- Следующий evaluator-only шаг: проверить можно ли отделить noise-induced mode-distance inflation от истинного mode shift без скрытых labels: добавить paired known controls и novel H1/H2 controls с одинаковыми заранее сгенерированными noise draws, сравнить mode-distance distributions и их overlap по action; измерять sensitivity/specificity и uncertainty intervals по независимым seeds. Не подбирать production threshold на этом же наборе; нужен отдельный held-out seed/scenario validation. Main/Production, checkpoints и recovery state не затронуты; PPO/Reptile/training/optimizers остаются выключены.



### Запись OJ-107 — paired known-vs-novel mode-distance distributions на независимых seeds; Run #694 SUCCESS

- Диагностический тест `test_paired_noise_known_vs_novel_mode_distance_distributions` сравнивает известные controls (`known_pre`, `known_post`) и novel controls (`novel_a`, `novel_b`) при парных измерительных шумах. Использованы 20 независимых held-out seeds (457, 479, 503, 521, 547, 569, 587, 601, 617, 641, 661, 683, 701, 719, 743, 761, 787, 809, 827, 853), train noise 0.005/0.040, provenance false/true, absolute floor 0.05, eval noise 0.005/0.040, два family и четыре scenario. Для каждого config×seed×family обучалась свежая модель; для paired eval-noise ветвей использовались копии одной модели и совпадающие заранее заданные standard-normal draws. Внутри ветви сохранялась последовательность обновления модели между сценариями; evaluator labels использовались только для итоговой группировки. Диагностический режим продолжал все action interactions после novelty decision только для полного denominator.
- Первые две попытки CI выявили ошибки тестовой обвязки, не модели: Run #692 workflow **51926828754** упал на делении на ноль для отсутствующего класса (исправлено корректным `null` для несуществующей метрики); Run #693 workflow **51935596199** упал на неверном обходе вложенной структуры action-level report. Исправления внесены до успешного запуска; обе неуспешные попытки не считаются результатами эксперимента.
- Финальный corrective commit **b2892cc0a07089a51a15b2d7a9b36494e723f28ee37684100966d03a6a0f1c79**. Run #694 workflow **51952848192**, Environment job **160628405033**, branch `feature/core-evolution`: **SUCCESS**, **163 tests passed** за **168.858s**. PPO candidate compile, Main-write guard и Gymnasium checker прошли. PPO/Reptile/training/benchmark jobs SKIPPED. Run head совпадает с corrective commit.
- Проверка emitted JSON: ровно **2,560 trials** и **7,680 action interactions**. Для каждой config×eval-noise комбинации каждая из четырёх фаз имеет ровно 80 trial observations; known-фазы имеют 80 known/0 novel, novel-фазы 0 known/80 novel. Каждая action×phase bucket содержит 80 наблюдений. Пропущенных классов/нулевых знаменателей в присутствующих классах нет; `null` стоит только для метрики класса, которого в фазе не существует. JSON структурно разобран и counts проверены автоматически.
- При eval noise **0.005** агрегированный known FPR (обе known-фазы, все четыре train/provenance config) — **42/640 = 6.56%**; novel recall — **457/640 = 71.41%**. При eval noise **0.040** known FPR — **279/640 = 43.59%**; novel recall — **536/640 = 83.75%**. Это агрегаты четырёх configs, не единая модель. Novel recall растёт при высоком шуме одновременно с резким ухудшением false-positive rate; это не полезное улучшение operating point.
- При eval noise 0.040 FPR по config/phase: train 0.005 pooled known_pre 46.25%, known_post 28.75%; train 0.005 provenance 52.50%/30.00%; train 0.040 pooled 53.75%/28.75%; train 0.040 provenance 70.00%/38.75%. При eval noise 0.005: train 0.005 configs обе имеют 0% FPR на обеих known-фазах; train 0.040 pooled — 12.50% known_pre и 1.25% known_post; train 0.040 provenance — 37.50% и 1.25%. Это указывает, что влияют и eval noise, и training noise, а provenance не даёт устойчивого общего выигрыша.
- Action-level mode-distance quantiles показывают частичное разделение, но также заметное перекрытие. При eval noise 0.005 known median mode-distance по config/family лежит в диапазонах process 0.0041–0.0196, sample_processed 0.0036–0.0246, sample_raw 0.0039–0.0165; novel medians соответственно 0.0190–0.0372, 0.0204–0.0552, 0.0132–0.0897. Особенно sample_raw novel имеет широкую/асимметричную форму: его p90 достигает 0.138–0.366. При eval noise 0.040 known medians смещаются вверх: process 0.0123–0.0294, sample_processed 0.0154–0.0316, sample_raw 0.0196–0.0294; novel medians: 0.0185–0.0292, 0.0207–0.0537, 0.0622–0.1054. Следовательно, на process и sample_processed диапазоны known/novel медиан перекрываются; на sample_raw separation заметнее, но хвосты и конфигурационная вариативность остаются. Один фиксированный mode-distance cutoff не сможет одновременно надёжно отсечь шум и поймать все novel cases.
- Пример gate rates по диапазону configs/families: при eval noise 0.005 known process 0–7.5%, known sample_processed 0–23.75%, known sample_raw 0–6.25%; novel process 0–11.25%, novel sample_processed 11.25–55%, novel sample_raw 50–60%. При eval noise 0.040 known process 5–26.25%, known sample_processed 8.75–31.25%, known sample_raw 11.25–27.5%; novel process 11.25–31.25%, novel sample_processed 28.75–55%, novel sample_raw 57.5–65%. Значительное overlap в process/sample_processed сохраняется даже на low noise.
- Интерпретация: независимые seeds подтвердили прежнюю гипотезу: nearest-mode distance чувствителен к measurement noise и не является достаточным одиночным novelty discriminator. При высоком noise known distribution сдвигается в область novel distribution; рост recall сопровождается неприемлемым ростом FPR. Provenance-aware prior не устраняет проблему и в некоторых конфигурациях усугубляет known-pre false alarms. Это синтетический evaluator result, не production validation.
- Следующий шаг evaluator-only: разложить overlap на per-seed paired deltas и action-conditioned calibration, проверить uncertainty-normalized mode distance/шумовую поправку как отдельные диагностические признаки, но оценивать их на новых held-out seeds/scenarios; не подбирать production threshold на этом же наборе. Никаких изменений production predictor/thresholds, PPO/Reptile/training/optimizers не делать. Main/Production, checkpoints и recovery state не затронуты.

### Запись OJ-108 — paired-noise mode-distance deltas и uncertainty normalization; Run #696 CI SUCCESS

- Evaluator-only изменения в `experiments/embodied-agent/test_v3_stage_c_family_generalization.py` добавили identity seed/family/scenario в action rows и paired delta report для совпадающих config×seed×family×scenario×action наблюдений при eval noise 0.005 и 0.040. Для каждой пары записываются mode-distance delta (high−low), prediction-uncertainty delta, residual delta и normalized mode distance (mode distance / prediction uncertainty с epsilon floor), затем агрегируются config×phase×action×class. Production predictor, thresholds, training pipeline и модельные веса не менялись.
- Final commit **a5c004a335256498de8fbbc00c6f38aee21dbc3b630608bb8bc3a0209e10222c**. CI workflow **51955934480**, Environment job **160638155560**, branch `feature/core-evolution`: **SUCCESS**, **163 tests passed** за **169.356s**. PPO candidate compile, `SELF_REPAIR_MAIN_WRITE_GUARD_PASSED` и Gymnasium checker прошли. Все PPO/Reptile/training/benchmark jobs SKIPPED; обучение не запускалось. Run head был проверен по workflow jobs.
- Emitted report JSON успешно разобран. Подтверждены 4 configurations × 4 phases × 3 actions × 1 class group = **48 groups**, по **80 paired observations** в каждой: всего **3,840 paired action observations** (1,920 known + 1,920 novel). Все группы имеют одинаковый count=80; обе eval-noise ветви paired на уровне config/seed/family/scenario/action.
- Равновзвешенная описательная сводка 24 known и 24 novel action/phase/config groups: mean raw mode-distance delta high−low — **0.01659 known** против **0.00568 novel**; доля положительных парных deltas — **76.35% known** против **56.25% novel**. Средний uncertainty delta — **0.00117 known** и **0.00160 novel**. Это показывает, что high noise систематически сдвигает mode distance и в known controls, причём средний сдвиг там даже больше, чем в novel controls.
- Проверка простого uncertainty normalization не дала ожидаемого эффекта: равновзвешенный mean normalized mode distance (distance / predicted uncertainty) для known вырос **0.1382 → 0.3225**, а для novel — **0.6845 → 0.7063** (eval noise 0.005 → 0.040). Разрыв средних novel−known сократился приблизительно **0.5463 → 0.3838** (около 30% меньше). Следовательно, эта нормировка на текущем evaluator не компенсирует noise; она сильнее увеличивает нормированный показатель известных состояний. Нельзя трактовать это как calibrated z-score: prediction uncertainty не доказана как оценка дисперсии именно measurement noise, а агрегаты равновзвешивают action/phase/config groups.
- Trial-level cross-check сохранён: при train noise 0.005 / pooled / floor 0.05 known FPR вырос с **0/80 до 37/80 (46.25%)** в known_pre и с **0/80 до 23/80 (28.75%)** в known_post при eval noise 0.005 → 0.040; novel recall одновременно вырос. Это согласуется с Run #694 и подтверждает, что normalization diagnostic не устранил первичную проблему.
- Вывод: простое деление nearest-mode distance на predicted uncertainty не является безопасной noise correction. Не менять production predictor/thresholds и не запускать PPO на основании этого результата. Main/Production, checkpoints, recovery state и исходные training artifacts не затронуты.
- Следующий read-only/evaluator-only шаг: проверить смысл и калибровку prediction uncertainty в коде (что именно она измеряет, как формируется и обновляется, зависит ли от observation noise); отдельно исследовать action-conditioned residual, mode spread и uncertainty без подгонки порогов на текущем наборе. Следующий эксперимент должен использовать новые held-out seeds/scenarios и заранее заданные критерии, чтобы избежать повторной оценки на тех же парных наблюдениях. PPO/Reptile/training/optimizers остаются выключены.

### Запись OJ-109 — нормировка mode distance на фактический cluster threshold; Run #697 CI SUCCESS

- Следующий evaluator-only diagnostic добавил в paired noise report фактический `mode_threshold`, его delta и отношение `mode_distance / mode_threshold` отдельно для low/high eval noise. Это соответствует именно gate мультимодального детектора; прежний `prediction_uncertainty` относится к базовому прогнозу изменения энергии и не является знаменателем cluster-mode gate.
- Final commit **c5b8dad948a6711ae794204d16c2a4f98565ff12f67a55c4f7db468b0763419b**. CI workflow **51956961502** (Run #697), Environment job **160641357281**, branch `feature/core-evolution`: **SUCCESS**, **163 tests passed** за **168.166s**. PPO candidate compile, serverless Main-write guard и Gymnasium checker прошли. Все PPO/BC/Reptile/training/benchmark jobs SKIPPED.
- JSON diagnostic успешно разобран: 48 groups, 80 matched observations/group, 3,840 paired action observations (1,920 known + 1,920 novel). Все группы имеют count=80.
- Равновзвешенные mean ratios `mode_distance / actual mode_threshold` по 24 config×phase×action groups на класс: known **0.24549 → 0.57295**, novel **1.12872 → 1.23912** при eval noise 0.005 → 0.040. Средний novel−known gap сократился **0.88322 → 0.66617** (примерно **24.6%**). Одновременно средний raw mode-distance delta high−low был **0.01659 known** против **0.00568 novel**, тогда как средний threshold delta был только **0.000317 known** и **0.000182 novel**. Следовательно, фактический threshold почти не компенсирует вызванное шумом увеличение расстояния; ratio separation также ухудшается.
- Важно: это описательные равновзвешенные средние групп, не индивидуально калиброванные вероятности и не готовый operating threshold. При high noise сохраняется сильное пересечение known/novel; tuning thresholds на этом же наборе недопустим.
- Интерпретация: проблема не в выборе неправильного знаменателя alone. В текущем evaluator noise увеличивает наблюдаемые mode distances заметно сильнее, чем адаптируется порог кластера. Сам порог отражает дисперсию кластера из обучающих/локальных значений, но не гарантированно включает отдельную оценку measurement-noise variance. Не менять production detector/thresholds.
- Следующий шаг — read-only аудит полного жизненного цикла cluster statistics: от noisy training samples и prior cluster construction до local updates, summary variance, assignment threshold и gate calculation. Затем спроектировать evaluator-only разложение total variance на between-mode и measurement-noise components с независимыми held-out seeds/scenarios; не вносить behavioral fix до подтверждения математической корректности и независимой проверки. Main/Production, checkpoints, recovery state и training artifacts не менялись; PPO/Reptile/training/optimizers остаются выключены.

### Запись OJ-110 — read-only аудит жизненного цикла мультимодальных кластеров; evaluator-only decomposition audit добавлен

- Read-only аудит `v3_stage_c_comparison.py`, `v3_stage_c_transition_model.py`, `v3_stage_c_calibration_probe.py` и `v3_stage_c_eval.py` подтвердил разрыв между существующей variance decomposition и multimodal novelty gate:
  1. `estimate_variance_components` уже умеет раздельно оценивать within-transition measurement variance и between-transition variance по повторным независимым sensor reads; эта калибровка применяется в decomposed online baseline, но не используется мультимодальным кластерным gate.
  2. `_train_multimodal_model` обучает кластеры по noisy scalar `energy_delta`; шум добавляется в synthetic measured outcome. Prior clusters группируются по action + visible signature, а assignment threshold фиксирован как `max(2 * uncertainty_floor, novelty_absolute_threshold)`, без отдельной measurement-noise оценки.
  3. При создании prior cluster с одним значением `cluster_std` устанавливается в `uncertainty_floor`. Для `sample_processed` в текущей парной training-family структуре противоположные H1/H2 outcomes формируют отдельные singleton clusters; их prior std поэтому остаётся равным floor независимо от training noise. При online update cluster summary смешивает prior spread и локальный sample spread, но не имеет отдельного компонента sensor noise.
  4. Gate сравнивает `abs(measured_delta - nearest_mean)` с `max(absolute_threshold, sigma_threshold * nearest_std)`. Таким образом, шумовые колебания могут увеличивать distance, не вызывая сопоставимого роста singleton prior threshold.
- Добавлен отдельный evaluator-only test module `experiments/embodied-agent/test_v3_stage_c_multimodal_noise_decomposition.py` (final test commit **19f5e07a608375fd2ea5d1cf61a67e7c8386ad3924d54dbe485711dba325dbbb**). Он синтезирует повторные sensor reads вокруг одного неизменённого world action, передаёт estimator-у только сгруппированные readings и отдельно читает prior cluster std из evaluator-only multimodal model. Предусмотрены проверки noise recovery, singleton sample_processed cluster floor, deterministic output и отсутствия predictor/threshold/checkpoint/training mutations.
- CI для final test commit: workflow **51957843658** (Run #699), Environment job **160644151507**. На момент этой записи job находится в `in_progress` на шаге Set up Python; тестовый результат **не подтверждён** и не считается пройденным. Более ранний Run #698 относился к промежуточному commit до исправления assertion key; его результат не используется.
- Никаких изменений в production predictor, novelty thresholds, PPO/Reptile, training/optimizer pipeline, Main/Production, checkpoints или recovery state не делалось. До подтверждения Run #699 диагностические результаты остаются pending; обучение запрещено.
- Следующий шаг: получить завершённый CI Run #699, проверить emitted `STAGE_C_MULTIMODAL_NOISE_DECOMPOSITION_AUDIT` JSON и точное число тестов. При успехе зафиксировать измеренные значения; затем отдельным read-only исследованием проверить чувствительность variance decomposition к числу повторов/числу переходов и к смене noise level без подгонки detector thresholds.


### Запись OJ-111 — подключение multimodal noise decomposition test к CI; повторный прогон ожидает runner

- Проверка Run #699 (workflow 51957843658, Environment job 160644151507) подтвердила SUCCESS для существовавшего набора из 163 тестов, PPO candidate compile, serverless Main-write guard и Gymnasium checker. Однако audit test из OJ-110 не присутствовал в команде unittest: workflow проверял старый список, поэтому Run #699 не подтверждает новый диагностический модуль. Его результат не засчитывается.
- Исправлен только .github/workflows/embodied-agent.yml: в команду python -m unittest -v добавлен test_v3_stage_c_multimodal_noise_decomposition.py. Commit bda136393a1edcf9f18bfd2977be391ac48cbc2ef8c26310374e5fe9ab65f546 на feature/core-evolution.
- Новый workflow run 51958509612, Environment job 160646198562, SHA совпадает с commit выше. На момент записи job in_progress, Set up Python ещё выполняется; тесты нового модуля не подтверждены. Не считать pending запуск успешным.
- Run #699 и последующий run не запускали PPO/Reptile/training/optimizers: связанные experiment jobs остаются skipped. Main/Production, predictors, thresholds, checkpoints и recovery state не менялись.
- Следующий шаг: дождаться workflow 51958509612, проверить, что unittest-команда действительно содержит новый модуль, разобрать STAGE_C_MULTIMODAL_NOISE_DECOMPOSITION_AUDIT JSON, число тестов и остальные CI gates. Если тест упадёт — локализовать причину и исправить только диагностический тест/его CI wiring; не менять production gate и не запускать обучение.


### Запись OJ-112 — Run #700: multimodal noise decomposition test включён и успешно пройден

- Workflow **51958509612**, Environment job **160646198562**, commit **bda136393a1edcf9f18bfd2977be391ac48cbc2ef8c26310374e5fe9ab65f546**, branch `feature/core-evolution`: **SUCCESS**. Команда unittest в CI явно включает `test_v3_stage_c_multimodal_noise_decomposition.py`; оба теста модуля отмечены `ok`. Всего **165 tests passed** за **135.454s**.
- JSON marker `STAGE_C_MULTIMODAL_NOISE_DECOMPOSITION_AUDIT` разобран из job log. При noise 0.005 оценка measurement std **0.0050013971**, при noise 0.040 — **0.0399457127**. Средний between-transition std соответственно **0.13011605** и **0.13029944**, практически неизменен при восьмикратном росте sensor noise.
- `sample_processed`: ровно **4 prior clusters** в среднем при обоих noise levels; все **40/40** prior std значений на каждом уровне равны uncertainty floor **0.05** (min=max=mean=0.05). Это прямо подтверждает, что singleton prior spread не включает оценку measurement noise. Для `raw_process` prior std mean вырос с **0.00316380** до **0.02526112**, но остаётся отдельной cluster statistic.
- Инварианты отчёта: sensor replicates не продвигают world actions; hidden labels не передаются variance estimator; production predictor/thresholds/checkpoint не изменены; optimizer steps = 0. PPO candidate compile, `SELF_REPAIR_MAIN_WRITE_GUARD_PASSED`, `GYMNASIUM_ENVIRONMENT_CHECK_PASSED_FOR_DEFAULT_META_AND_HELD_OUT_TASKS` подтверждены в log. Все PPO/Reptile/training/benchmark jobs SKIPPED.
- Следующий шаг: evaluator-only sensitivity matrix для числа independent transitions и repeated reads при noise 0.005/0.040, с независимыми seeds и явным noise-shift check. Никакой threshold tuning или production integration до отдельной математической проверки и независимой валидации. Main/Production, checkpoints и recovery state не затронуты.


### Запись OJ-113 — evaluator-only sensitivity matrix добавлена; CI pending

- После успешного Run #700 добавлен отдельный тест `test_v3_stage_c_variance_estimator_sensitivity.py`. Он проверяет 12 сочетаний размера выборки: transitions per mechanic 8/24/64 × repeated sensor reads 2/4/8/16, по 12 независимым seeds и с noise levels 0.005/0.040. Для каждой комбинации оцениваются measurement-noise error, between-transition error и независимый shift 0.005 → 0.040.
- Тест использует существующий `run_calibration_probe` и estimator, не передаёт hidden labels estimator-у, не повторяет реальные world actions ради sensor replicates, не меняет predictor/threshold/checkpoint и не выполняет training/optimizer steps. Добавлен deterministic reduced-matrix test.
- Test file commit **50caed9cc04b3072b36f0f5acc9153ee07f4784895f09cdf1d142982f7e02bf4**. CI wiring commit **a7dd44d262ee4523846fa15ea7b40dcbc698de9210d3d29bf589df482bb5557c** на `feature/core-evolution`; sensitivity test добавлен в unittest команду workflow. Результаты CI ещё не получены и не считаются подтверждёнными.
- Следующий шаг: проверить новый workflow run и emitted `STAGE_C_VARIANCE_ESTIMATOR_SENSITIVITY` JSON; при ошибке ослаблять не критерии наугад, а разбирать статистическую причину/тестовую реализацию. Production gate и обучение остаются нетронутыми.


### Запись OJ-114 — Run #701: sensitivity matrix variance estimator успешно пройдена

- Workflow **51959548138**, Environment job **160649440004**, commit **a7dd44d262ee4523846fa15ea7b40dcbc698de9210d3d29bf589df482bb5557c**, branch `feature/core-evolution`: **SUCCESS**. CI-команда unittest явно включала оба новых диагностических модуля: `test_v3_stage_c_multimodal_noise_decomposition.py` и `test_v3_stage_c_variance_estimator_sensitivity.py`. Всего **167 tests passed** за **227.393s**; deterministic sensitivity test отмечен `ok`.
- JSON marker `STAGE_C_VARIANCE_ESTIMATOR_SENSITIVITY` разобран. Полная матрица содержит **12 combinations** (8/24/64 transitions per mechanic × 2/4/8/16 independent reads), **12 seeds** на комбинацию и **16/48/128 transition groups** соответственно. Измерительный шум 0.005 и 0.040 восстановлен во всех конфигурациях; средняя абсолютная ошибка measurement std для low-noise не превышала **0.0005933**, для high-noise — **0.0053393** (максимум при 8 transitions × 2 reads). Ошибка оценки between-transition std во всех ячейках не превышала **0.008331**; при 64 transitions была примерно **0.00072–0.00261**.
- Независимый noise-shift check 0.005 → 0.040 корректно распознал рост: estimated delta по 12 ячейкам **0.03233–0.03576** при истинном delta **0.035**. При увеличении числа independent transitions оценка between-transition std становится устойчивее; дополнительные repeated reads особенно полезны для measurement-noise estimate при малом числе transitions. Это evaluator evidence для текущего synthetic calibration probe, не доказательство универсальной калибровки на реальном мире.
- Инварианты marker: hidden labels не передаются estimator-у; world actions не повторяются ради sensor reads; production predictor, thresholds и checkpoints не менялись; training/optimizer steps = **0**. PPO candidate compile, `SELF_REPAIR_MAIN_WRITE_GUARD_PASSED` и `GYMNASIUM_ENVIRONMENT_CHECK_PASSED_FOR_DEFAULT_META_AND_HELD_OUT_TASKS` прошли. Все PPO/Reptile/training/benchmark jobs SKIPPED.
- Вывод: variance decomposition достаточно устойчива на исследованной сетке для раздельной оценки measurement noise и between-transition spread, но это пока не решает известную проблему multimodal novelty gate: singleton `sample_processed` prior std остаётся на floor и не включает noise estimate. Никакого production gate/threshold tuning не выполнять до отдельного evaluator-only эксперимента, который математически корректно объединяет эти компоненты и проверяется на новых held-out seeds/scenarios.
- Следующий шаг: read-only математический аудит возможной формулы total predictive variance для cluster-mode gate (between-cluster uncertainty + measurement-noise variance, с учётом singleton priors и effective sample count), затем заранее зарегистрированный evaluator-only comparison на независимых seeds/scenarios. PPO/Reptile/training/optimizers остаются выключены; Main/Production, browser simulation, checkpoints и recovery state не затронуты.


### Запись OJ-115 — read-only математический аудит cluster uncertainty и noise identifiability

- Повторно проверены _ModeCluster.summary, _MultiModalHierarchicalModel.predict/update и _train_multimodal_model в experiments/embodied-agent/v3_stage_c_comparison.py, а также estimate_variance_components в v3_stage_c_calibration_probe.py. Изменений кода не делалось.
- _ModeCluster.summary объединяет prior spread и локальный sample_std сырых measured outcomes через weighted mixture variance. При этом локальные значения — по одному noisy outcome на world transition; local_std поэтому смешивает реальную вариацию переходов и measurement noise. Для singleton local sample local_std=0, а singleton prior cluster получает искусственный uncertainty_floor; это не оценка sensor noise.
- predict в multimodal режиме вычисляет mixture uncertainty из cluster std и расстояний между cluster means. Но update-gate выбирает ближайший cluster и сравнивает raw residual с max(novelty_absolute_threshold, novelty_sigma_threshold * nearest_std). Отдельного measurement-noise variance term в gate нет. Простое прибавление variance estimator output к текущему nearest_std² математически некорректно без определения, содержит ли nearest_std уже sensor noise: для локальных многоточечных кластеров это приведёт к потенциальному double counting, а для singleton prior — к произвольной floor semantics.
- _train_multimodal_model назначает noisy samples в кластеры по фиксированному max(2 * uncertainty_floor, novelty_absolute_threshold) и строит prior std из sample spread; следовательно, training-noise может менять кластеризацию ещё до novelty gate. Noise calibration после кластеризации не исправляет автоматически ошибочные prior assignments.
- estimate_variance_components идентифицирует within-transition measurement variance и between-transition variance только потому, что evaluator получает несколько независимых readings для одного и того же неизменённого transition. Его контракт явно требует balanced repeats и не принимает labels/truth. В текущем Stage C обычный online update получает одно measured outcome на одно world action; повторные sensor reads не представлены как production observation capability. Значит, без отдельного sensor-replicate интерфейса или заранее известной/внешне калиброванной sensor-noise модели measurement variance нельзя однозначно отделить от реальной внутрикластерной вариации по одному outcome на transition.
- Математическое направление для следующего evaluator-only прототипа: (1) явно разделить latent transition/mode variance и observation noise; (2) считать predictive variance нового измерения как latent predictive variance + measurement variance, а uncertainty среднего кластера — отдельно с effective sample count; (3) не прибавлять noise term повторно к статистике, которая уже содержит observation noise; (4) оценивать sensor variance только по независимым повторным чтениям того же состояния либо использовать заранее заданную калибровку, не выдавая её за learned online estimate; (5) отдельно измерить влияние noise-aware cluster assignment threshold на split/merge prior clusters. Это пока проект математического эксперимента, не готовая формула для production.
- Следующий шаг: добавить изолированный evaluator-only synthetic comparison с тремя явно различимыми вариантами (текущий gate; oracle-known measurement variance как верхняя граница; variance decomposition на replicated readings), плюс диагностику prior cluster assignment/split counts. Использовать новые held-out seeds/scenarios, заранее фиксированные критерии FPR/novelty recall и calibration; не менять production predictor/thresholds. PPO/Reptile/training/optimizers, Main/Production, checkpoints и recovery state остаются нетронутыми.


### Запись OJ-116 — evaluator-only comparison noise-aware novelty gates (CI pending)

- Добавлен `experiments/embodied-agent/test_v3_stage_c_noise_aware_gate_comparison.py`: три сопоставимых варианта gate — текущий (training prior spread без адаптации к evaluation sensor noise), oracle с известной measurement variance и replicated-read estimate для нескольких независимых sensor readings одного неизменённого latent transition.
- Синтетическая матрица использует 16 независимых seed, 64 transition на каждый из двух режимов, 12 sensor replicates на один фиксированный transition и evaluation measurement noise std 0.08. Сравниваются FPR и novelty recall; отдельно записывается число prior clusters при фиксированном assignment threshold.
- Replicate reads не повторяют world actions; hidden novelty labels используются только evaluator для scoring, не gate; production predictor/thresholds/checkpoints не меняются; optimizer/training steps = 0.
- CI workflow дополнен новым unittest. Test commit: `75b1070065aeffcf07370cc831565ae465b87c388bdd1fe8bce2f69d44a0855d`; workflow wiring commit: `622bae3212b66784c52f80f1b869a2f0cd03a1c4cf4f8611c1233dbb7b9db96b`.
- Workflow Run `51961067585` queued на момент записи; результат не подтверждён. Не интерпретировать сравнение до успешного CI и анализа JSON marker `STAGE_C_NOISE_AWARE_GATE_COMPARISON`.
- Следующий шаг: дождаться Run 51961067585, проверить все тесты/guard markers и изучить FPR-recall trade-off и prior cluster fragmentation. При падении — исследовать конкретную причину, не ослаблять критерии механически.


### Запись OJ-117 — Run #704: noise-aware novelty-gate comparison успешно пройден

- Важно различать два последовательных CI запуска: Run **#703** / workflow **51961067585** был запущен на test commit `75b1070065aeffcf07370cc831565ae465b87c388bdd1fe8bce2f69d44a0855d`, до отдельного commit подключения теста к CI. Поэтому он прошёл 167 старых тестов, но **не запускал OJ-116** и не подтверждает сравнение. После wiring commit **622bae3212b66784c52f80f1b869a2f0cd03a1c4cf4f8611c1233dbb7b9db96b** корректный Run **#704** / workflow **51961079686**, Environment job **160654263678**, завершился **SUCCESS** на нужном SHA.
- В Run #704 unittest-команда явно включала `test_v3_stage_c_noise_aware_gate_comparison.py`; оба теста нового модуля отмечены `ok`. Всего **169 tests passed** за **137.843s**. JSON marker `STAGE_C_NOISE_AWARE_GATE_COMPARISON` извлечён и разобран.
- Условия: 16 независимых seeds, 64 transitions на режим, 12 повторных sensor reads одного неизменённого latent transition, evaluation measurement noise std **0.08**, latent transition std **0.025**. Средняя оценка replicated measurement noise **0.0784688**, абсолютная ошибка **0.0015312**.
- Сопоставимые результаты:
  - Current gate: средний radius **0.075**; known false-positive rate **0.38691** (1039 known); novelty recall **0.77502** (1009 novel).
  - Oracle-known-noise gate: radius **0.12572**; false-positive rate **0.14148**; novelty recall **0.55401**.
  - Replicated-read gate: radius **0.12379**; false-positive rate **0.14726**; novelty recall **0.58474**.
  - Среднее число training clusters **2.0** для каждого варианта; в этой конфигурации fragmentation не наблюдалась.
- Интерпретация: при сильном росте evaluation sensor noise текущий узкий gate сохраняет более высокую novelty recall, но ценой большого числа ложных срабатываний. Добавление корректно оценённой measurement-noise uncertainty заметно снижает FPR примерно с **38.7% до 14.7%**, но одновременно снижает recall примерно с **77.5% до 58.5%**. Replicated-read вариант близок к oracle по FPR и немного лучше по recall; он не является безусловно лучшим — это измеренный trade-off, а не готовое production-решение. Cluster-count результат ограничен данной синтетической конфигурацией.
- Защитные проверки в Run #704: PPO candidate compile прошёл; `SELF_REPAIR_MAIN_WRITE_GUARD_PASSED` и `GYMNASIUM_ENVIRONMENT_CHECK_PASSED_FOR_DEFAULT_META_AND_HELD_OUT_TASKS` подтверждены. Все PPO/Reptile/training/benchmark jobs **SKIPPED**; marker фиксирует `training_or_optimizer_steps=0`, `production_predictor_modified=false`, `thresholds_modified=false`, `checkpoint_modified=false`, `hidden_labels_used_by_gate=false`, `replicate_reads_advance_world=false`.
- Никаких production predictor/threshold/checkpoint, Main/Production или recovery-state изменений не делалось. OJ-116 считается подтверждённым только по Run #704, не по Run #703.
- Следующий шаг: read-only аудит математической постановки и устойчивости FPR/recall trade-off на других noise levels, latent spreads и разделённых held-out seeds/scenarios; отдельно проверить, как выбирать operating point без подглядывания в hidden labels. Не менять production gate и не запускать обучение/оптимизаторы.


### Запись OJ-118 — held-out calibration audit для noise-aware novelty gate (CI pending)

- По результатам OJ-117 следующий вопрос — не просто оценка noise std, а выбор рабочего порога без подглядывания в novelty labels. Добавлен отдельный evaluator-only test `experiments/embodied-agent/test_v3_stage_c_noise_gate_calibration.py`.
- Эксперимент сравнивает три стратегии: текущий порог от low-noise training prior; параметрический порог из оценки latent spread + replicated sensor noise; empirical quantile gate, где порог вычисляется по отдельной calibration выборке стабильных known-reference transitions, а качество измеряется на независимой held-out evaluation выборке.
- Матрица: 12 seeds, evaluation noise std 0.005/0.02/0.04/0.08, novelty offsets 0.10/0.14/0.20, по 64 training, 64 calibration и 64 evaluation transitions на mode, 12 repeated reads на calibration transition. Calibration/evaluation splits disjoint; hidden evaluation labels не передаются gate. Проверяются FPR и novelty recall отдельно.
- Test commit **d5be9a265230f08882ccef414048e044519a99f0c7267754aa38930ef71de018**; CI wiring commit **fe77716f9b015c66df900fa115277fa6d3962528ae80e92cf17f102d522c4701** на `feature/core-evolution`.
- Run **#705** / workflow **51962152041** поставлен в очередь. Результаты OJ-118 не подтверждены до появления test marker и успешного завершения job. Не делать вывод о целевом FPR по самому факту запуска.
- Инварианты: production predictor/thresholds/checkpoints не меняются; optimizer/training steps = 0; Main/Production и recovery state не затрагиваются. Все PPO/Reptile/training jobs должны оставаться SKIPPED.
- Следующий шаг: дождаться Run #705, разобрать JSON marker `STAGE_C_NOISE_GATE_HELDOUT_CALIBRATION`; проверить полный test count, compile, write guard и environment checker. При сбое диагностировать конкретную причину, не ослаблять assertions механически.

- Code-review correction before accepting results: обнаружено, что начальная проверка диапазона `target_false_positive_rate` ошибочно принимала только значения выше 0.5, хотя целевой FPR задан 0.10. Исправлено отдельным commit **b7627aeec648daf167140c7b37c6304e06842ca48e7d8ab947dffd5d4486bf6c**; критерии теста не ослаблялись. Runs #705/#706 относятся к SHA до исправления и не могут подтверждать OJ-118. Ожидается новый CI run на исправленном commit; до него OJ-118 остаётся pending.

- Дополнительная математическая правка OJ-118: в parametric gate latent spread теперь оценивается через `max(0, prior_std² - training_noise_std²)` перед объединением с evaluation measurement variance, чтобы не смешивать известный training sensor noise с latent transition variance. Commit **9686003748ce32cb3d4d762561ca6655b1e855f5800b4a32cd60846f7494a208**; ожидается CI на этом SHA. Ранее запущенный Run #707 проверяет промежуточный вариант и не будет финальным подтверждением OJ-118.


### Запись OJ-119 — Run #708: held-out calibration audit успешно пройден

- Корректный финальный CI для OJ-118: workflow **51962328996**, Environment job **160658188367**, Run **#708**, head SHA **9686003748ce32cb3d4d762561ca6655b1e855f5800b4a32cd60846f7494a208**, branch `feature/core-evolution`: **SUCCESS**. В job выполнены все шаги, включая unit tests, PPO candidate compilation, serverless self-repair write guard и Gymnasium environment checker.
- В логе присутствует и разобран JSON marker `STAGE_C_NOISE_GATE_HELDOUT_CALIBRATION`. Полный suite: **171 tests passed** за **137.672s**. Guard markers подтверждены: `SELF_REPAIR_MAIN_WRITE_GUARD_PASSED`, `GYMNASIUM_ENVIRONMENT_CHECK_PASSED_FOR_DEFAULT_META_AND_HELD_OUT_TASKS`. Все 28 conditional training/PPO/Reptile/optimizer/benchmark jobs имеют conclusion **SKIPPED**; marker сообщает `training_or_optimizer_steps=0`.
- Проверенная матрица: **12 seeds**, четыре evaluation noise std (**0.005/0.02/0.04/0.08**), три novelty offsets (**0.10/0.14/0.20**), по 64 training, 64 calibration и 64 evaluation transitions на mode; 12 replicate reads на calibration transition. Calibration/evaluation splits disjoint; hidden evaluation labels не передаются gate. `production_predictor_modified=false`, `thresholds_modified=false`, `checkpoint_modified=false`.
- Replicated sensor-noise estimate восстановил заданные уровни с максимальной абсолютной ошибкой std **0.0004431** по 12 ячейкам.
- Empirical held-out quantile gate удержал evaluation FPR в диапазоне **8.72–12.37%** (цель 10%) на исследованной сетке. Replicated-noise parametric gate дал FPR **5.08–14.58%**. Current prior gate при noise 0.04 достигал **27.28–30.79%**, а при noise 0.08 — **54.23–56.77%**; он явно теряет калибровку при росте measurement noise.
- Цена калибровки: held-out quantile gate novelty recall на всём диапазоне составил примерно **32.0–100%**. При noise 0.08 recall равен **32.0% / 51.7% / 78.1%** для offsets **0.10 / 0.14 / 0.20** соответственно. То есть контроль ложных срабатываний расширением gate-radius закономерно ухудшает обнаружение близких новых режимов в шумной среде. Это существенный operating trade-off, а не бесплатное улучшение.
- Интерпретация ограничена данной synthetic Stage C постановкой и выбранной сеткой. Empirical quantile calibration выглядит наиболее надёжной из проверенных стратегий для управления FPR при шуме, но её нельзя автоматически переносить в production: требуется проверить конечный размер calibration set, доверительные интервалы/вариативность между seeds, устойчивость к drift и доступность повторных sensor reads в реальном observation contract. Не объявлять её универсально оптимальной.
- Main/Production, browser simulation, production predictor/thresholds, checkpoints и recovery state не менялись. PPO/Reptile/training/optimizers не запускались.
- Следующий шаг: read-only аудит конечной выборки calibration (размер 16/32/64/128 и uncertainty/confidence bounds) на новых seeds, чтобы выяснить, насколько стабилен FPR около 10% и какова цена калибровки по recall. Сначала evaluator-only, без production изменений и без обучения.


### Запись OJ-120 — calibration sample-size / seed-variability audit (CI pending)

- После OJ-119 добавлен evaluator-only эксперимент `experiments/embodied-agent/test_v3_stage_c_noise_gate_calibration_sample_size.py`. Цель — проверить, насколько оценка FPR и gate radius зависят от конечного объёма calibration sample и от случайного seed, а не только от агрегированных метрик по всем seed.
- Матрица: 12 seeds × 3 evaluation noise std (**0.02/0.04/0.08**) × 3 novelty offsets (**0.10/0.14/0.20**) × 4 calibration sample sizes (**16/32/64/128 transitions per mode**) = **36 rows**. Для каждого seed отдельно сохраняются FPR, novelty recall и gate radius; в JSON рассчитываются mean, sample std, min, p10, median, p90 и max между seeds. Evaluation split независим от calibration; labels используются только evaluator для scoring и не передаются gate.
- Test commit **44bf31901056d80659677900cd2195ad9f1209b3ce9389ad0330df1262d3259f**; workflow wiring commit **68936710f5e6969d740ae105ed2a38d47f3979b5bbfea78eb93680df484d19b1**. Дополнительно исправлен только текст сообщения validation error в предыдущем OJ-118 test (условие уже было корректным): commit **a6a43ad3bb8021a4f295f7946122dbb9c8910ab600fdd1230167aad15b682e9f**.
- CI должен включить новый тест через workflow command; на момент этой записи результаты OJ-120 ещё не подтверждены. После завершения проверить marker `STAGE_C_NOISE_GATE_CALIBRATION_SAMPLE_SIZE`, число тестов, compile/write guard/Gymnasium и skipped training jobs.
- Инварианты: только `feature/core-evolution`; production predictor/thresholds/checkpoints не меняются; optimizer/training steps = 0; Main/Production, browser simulation и recovery state не затрагиваются. Не интерпретировать новую матрицу до успешного CI и разбора seed-level JSON.


### Запись OJ-121 — Run #711: calibration sample-size / seed-variability audit успешно пройден

- CI workflow **51969528519**, Environment job **160681009674**, Run **#711**, head SHA **a6a43ad3bb8021a4f295f7946122dbb9c8910ab600fdd1230167aad15b682e9f**, branch `feature/core-evolution`: **SUCCESS**. Unit suite: **173 tests passed** за **172.905s**. PPO candidate compile, `SELF_REPAIR_MAIN_WRITE_GUARD_PASSED` и `GYMNASIUM_ENVIRONMENT_CHECK_PASSED_FOR_DEFAULT_META_AND_HELD_OUT_TASKS` прошли. Все 28 conditional PPO/Reptile/training/optimizer/benchmark jobs **SKIPPED**.
- JSON marker `STAGE_C_NOISE_GATE_CALIBRATION_SAMPLE_SIZE` найден и разобран: **36 rows** = 3 noise levels (0.02/0.04/0.08) × 3 novelty offsets (0.10/0.14/0.20) × 4 calibration sizes (16/32/64/128 transitions per mode), по **12 independent seeds** в каждой ячейке и 256 evaluation transitions per mode. Для каждого seed отдельно сохранены FPR, recall и gate radius; между seed рассчитаны mean, sample std, min/p10/median/p90/max. Calibration/evaluation splits disjoint; evaluation labels не передаются gate; production predictor/thresholds/checkpoints не менялись; training/optimizer steps = 0.
- Для близкой novelty (offset 0.10) рост calibration size с **16 до 128** снижает variability FPR во всех трёх noise levels: sample std FPR **0.0512→0.0155** при noise 0.02; **0.0570→0.0255** при 0.04; **0.0749→0.0269** при 0.08. Разброс gate radius также снижается: **0.00574→0.00226**, **0.01082→0.00485**, **0.02265→0.00784** соответственно. Это подтверждает, что малые calibration sets дают нестабильный порог; 128 переходов на режим — наиболее стабильный из проверенных размеров, но не гарантирует идеального FPR на каждом seed.
- Средний FPR для offset 0.10 при calibration size 128: **9.88%** (noise 0.02), **10.69%** (0.04), **10.48%** (0.08). Для размера 16 соответствующие средние: **13.25%**, **13.53%**, **12.27%**. При noise 0.08 и offset 0.10 mean recall остаётся низким (**34.7%** при n=16; **33.9%** при n=128): дополнительная calibration data стабилизирует FPR, но не устраняет intrinsic FPR/recall trade-off.
- Ограничения: синтетическая модель, фиксированное семейство распределений и 12 seeds; эти результаты не устанавливают универсальный minimum calibration size и не доказывают устойчивость при distribution drift, асимметричном/тяжёлохвостом noise или смене latent modes. Перед production применением нужны дополнительные held-out mechanic families и drift/misspecification tests; текущий gate остаётся только evaluator research.
- Main/Production, browser simulation, predictor/thresholds, checkpoints и recovery state не менялись. PPO/Reptile/training/optimizers не запускались.
- Следующий шаг: read-only audit на misspecified sensor noise (heavy-tailed/outlier contamination, asymmetric noise и calibration-to-evaluation drift), чтобы проверить, не рушится ли empirical quantile gate при нарушении предпосылки одинакового распределения calibration и evaluation. Только evaluator-only, новые seeds, без production изменений и обучения.


### Запись OJ-122 — sensor-noise misspecification stress audit (CI pending)

- На основе OJ-121 добавлен следующий evaluator-only стресс-тест `experiments/embodied-agent/test_v3_stage_c_noise_gate_misspecification.py`: calibration остаётся Gaussian с std 0.04, а независимая evaluation выборка меняет noise distribution. Сравниваются matched Gaussian, heavy-tail contamination (редкие крупные outliers при сопоставимом номинальном масштабе), centered asymmetric/exponential noise и scale drift 1.5×.
- Матрица: 12 независимых seeds × 4 noise scenarios × 3 novelty offsets (0.10/0.14/0.20) = 12 rows; по 128 calibration transitions на mode, 512 evaluation transitions на mode, 12 replicate reads на calibration transition. Для каждого сценария отдельно измеряются mean/std/range FPR и novelty recall, mean gate radius и calibration noise estimate. Calibration/evaluation splits disjoint; evaluation labels не передаются gate.
- Test commit **f5b452770018364c4fd62bccde237a68caa2369696722b5d8bce5e494973f7e0**; workflow wiring commit **f27af9f90fc1d30a8ac4de7d36b588dd4fc0df96b4d5c88fcdde87d919182164**. CI ещё не подтверждён; ждать marker `STAGE_C_NOISE_GATE_MISSPECIFICATION` и полный test suite.
- Инварианты: только `feature/core-evolution`; production predictor/thresholds/checkpoints не меняются; optimizer/training steps = 0; Main/Production, browser simulation и recovery state не затрагиваются. Не интерпретировать стресс-метрики до CI.


### Запись OJ-123 — Run #713: sensor-noise misspecification stress audit успешно пройден

- CI workflow **51970381761**, Environment job **160683688997**, Run **#713**, head SHA **f27af9f90fc1d30a8ac4de7d36b588dd4fc0df96b4d5c88fcdde87d919182164**, branch `feature/core-evolution`: **SUCCESS**. Полный unit suite: **175 tests passed** за **284.342s**. PPO candidate compilation, `SELF_REPAIR_MAIN_WRITE_GUARD_PASSED` и `GYMNASIUM_ENVIRONMENT_CHECK_PASSED_FOR_DEFAULT_META_AND_HELD_OUT_TASKS` подтверждены. Все **28** conditional PPO/Reptile/training/optimizer/benchmark jobs завершились **SKIPPED**.
- JSON marker `STAGE_C_NOISE_GATE_MISSPECIFICATION` найден и разобран: **12 seeds × 4 сценария × 3 novelty offsets** (0.10/0.14/0.20), 128 calibration transitions на mode, 512 evaluation transitions на mode, 12 replicate reads на calibration transition. Calibration/evaluation splits disjoint; evaluation labels не передаются gate. Calibration noise std задан 0.04; фактическая средняя оценка calibration noise по ячейкам близка к нему (примерно 0.0397–0.0403). `production_predictor_modified=false`, `thresholds_modified=false`, `checkpoint_modified=false`, `training_or_optimizer_steps=0`.
- Mean FPR / mean novelty recall по offsets 0.10 / 0.14 / 0.20:
  - **matched Gaussian:** FPR **9.23 / 9.16 / 9.25%**; recall **67.41 / 90.07 / 99.45%**.
  - **heavy-tail contamination:** FPR **3.32 / 3.63 / 3.25%**; recall **77.99 / 97.43 / 99.16%**. В данной реализации contamination не ухудшил FPR; gate оказался консервативным относительно matched baseline.
  - **centered asymmetric:** FPR **8.24 / 8.39 / 8.38%**; recall **70.27 / 92.84 / 99.00%**. На проверенной сетке существенного FPR degradation не наблюдалось.
  - **scale drift 1.5×:** FPR **24.32 / 23.86 / 23.48%**; recall **64.75 / 83.49 / 96.74%**. Это явный провал калибровки: при увеличении масштаба evaluation noise FPR возрастает примерно до 23.5–24.3%, хотя calibration noise estimate остаётся около 0.04.
- Вывод ограничен этой synthetic Stage C постановкой и четырьмя сценариями. Empirical quantile gate выдержал проверенные heavy-tail/asymmetric варианты, но не масштабный дрейф. Следующий исследовательский вопрос — read-only detector/monitor для calibration-to-runtime noise-scale drift и правило безопасного воздержания/повторной калибровки; сначала проверить false alarm и detection delay на независимых seeds/scenarios. Не менять production gate, predictor или thresholds без отдельной проверки.
- Main/Production, browser simulation, production predictor/thresholds, checkpoints и recovery state не менялись. PPO/Reptile/training/optimizers не запускались.


### Запись OJ-124 — sequential sensor-noise scale-drift monitor успешно пройден

- CI workflow **51971881413**, Run **#715**, Environment job **160688463495**, head SHA **09049a199e3d79c0f487af94e1a50764b7b88ab277fc343c9eedcdb78b78dc21**, branch `feature/core-evolution`: **SUCCESS**. Полный suite: **178 tests passed** за **287.382s**. PPO v2 candidate scripts compile, `SELF_REPAIR_MAIN_WRITE_GUARD_PASSED` и `GYMNASIUM_ENVIRONMENT_CHECK_PASSED_FOR_DEFAULT_META_AND_HELD_OUT_TASKS` подтверждены. Все **28** условных PPO/Reptile/training/optimizer/benchmark jobs завершились **SKIPPED**.
- JSON marker `STAGE_C_NOISE_DRIFT_MONITOR` найден. 32 независимых seed на сценарий; 64 calibration windows, 40 stable evaluation windows и отдельный drift stream с 8 pre-drift + 24 post-drift windows; 16 transitions × 8 repeated reads/window. Calibration/evaluation streams disjoint; monitor не получает scenario labels или simulator truth; repeated reads не продвигают world. Используется within-transition robust MAD scale, empirical 95th-percentile calibration threshold и alarm после 3 последовательных превышений.
- Результаты (false alarm rate на 40 стабильных окон; detection rate за первые 8 окон после 1.5× drift; detection в пределах полного 24-оконного горизонта; средняя задержка среди обнаруженных):
  - **matched Gaussian:** **0%** ложных тревог; **100%** обнаружение за 8 окон; **100%** за полный горизонт; средняя задержка **3.00** окна (p90=3).
  - **heavy-tail contamination:** **0%** ложных тревог; **65.625%** обнаружение за 8 окон; **100%** за полный горизонт; средняя задержка **7.09** окна (p90=11).
  - **centered asymmetric:** **3.125%** ложных тревог; **100%** обнаружение за 8 окон; **100%** за полный горизонт; средняя задержка **3.19** окна (p90=4).
- Вывод: в пределах этого synthetic evaluator-only теста monitor обнаружил 1.5× drift во всех 32 seed каждого сценария за 24 окна, без пропусков и с низкой частотой ложных тревог. Heavy-tail сценарий выявляется заметно медленнее; быстрый detection within 8 windows достигнут лишь в 65.6% seed. Поэтому нельзя заявлять универсальную устойчивость: задержка зависит от формы шума и выбранной robust statistic. Тест использует повторные измерения одного неизменного transition и не является внедрением runtime-монитора.
- Инварианты: `calibration_and_evaluation_streams_disjoint=true`, `scenario_labels_passed_to_monitor=false`, `simulator_truth_passed_to_monitor=false`, `replicate_reads_advance_world=false`, `production_predictor_modified=false`, `production_thresholds_modified=false`, `checkpoint_modified=false`, `training_or_optimizer_steps=0`. Main/Production, browser simulation, predictor/thresholds, checkpoints и recovery state не менялись; PPO/Reptile/training/optimizers не запускались.


### Запись OJ-125 — Run #716: heavy-tail drift monitor sample-efficiency ablation успешно пройден

- CI workflow **51972778497**, Environment job **160691260466**, Run **#716**, head SHA **8db024f338e7f28044ecdac591c92e175eebe62a12a231fd56b793e271d6066c**, branch `feature/core-evolution`: **SUCCESS**. Полный suite: **179 tests passed** за **184.152s**. PPO v2 candidate scripts compile, `SELF_REPAIR_MAIN_WRITE_GUARD_PASSED` и `GYMNASIUM_ENVIRONMENT_CHECK_PASSED_FOR_DEFAULT_META_AND_HELD_OUT_TASKS` подтверждены. Все **28** условных PPO/Reptile/training/optimizer/benchmark jobs завершились **SKIPPED**.
- JSON marker `STAGE_C_NOISE_DRIFT_SAMPLE_EFFICIENCY` найден. Evaluator-only сравнение heavy-tail contamination на **16 независимых seeds**, 48 calibration windows, 24 stable windows, 4 pre-drift и 20 post-drift windows; 8 repeated reads на transition. Сравниваются 16 и 32 transitions per window; statistic, empirical 95th-percentile calibration threshold и требование 3 последовательных alarm неизменны. Calibration/stable/drift streams независимы; monitor не получает scenario labels или simulator truth; repeated reads не продвигают world.
- Результаты:
  - **16 transitions/window:** stable false-alarm rate **0%**; pre-drift alarm rate **6.25%**; detection за первые 8 post-drift windows **43.75%**; detection за 20-оконный горизонт **75%**; miss rate **18.75%**; средняя задержка среди обнаруженных **8.42** окна (p90=12).
  - **32 transitions/window:** stable false-alarm rate **0%**; pre-drift alarm rate **0%**; detection за первые 8 окон **93.75%**; detection за 20-оконный горизонт **93.75%**; miss rate **6.25%**; средняя задержка **3.27** окна (p90=4).
- Вывод: в данном synthetic evaluator-only эксперименте удвоение числа переходов в окне улучшило раннее обнаружение heavy-tail scale drift: +50 процентных пунктов detection within 8 windows, средняя задержка среди обнаруженных снизилась примерно на 5.15 окна, stable false alarms остались 0%. Одновременно средний calibration threshold изменился с **0.01756** до **0.01591**. Это поддерживает дальнейшее исследование sample efficiency, но не доказывает универсальную устойчивость или оптимальный размер окна: выборка 16 seeds и один noise family; требуется проверка на других распределениях, drift magnitudes и latency/compute cost. Не переносить параметр в runtime/production без отдельной валидации.
- Инварианты: `calibration_and_evaluation_streams_disjoint=true`, `scenario_labels_passed_to_monitor=false`, `simulator_truth_passed_to_monitor=false`, `replicate_reads_advance_world=false`, `production_predictor_modified=false`, `production_thresholds_modified=false`, `checkpoint_modified=false`, `training_or_optimizer_steps=0`. Main/Production, browser simulation, predictor/thresholds, checkpoints и recovery state не менялись; PPO/Reptile/training/optimizers не запускались.
- Следующий шаг: read-only проверка чувствительности к размеру окна на независимых noise families и drift magnitudes, с явным учётом стоимости наблюдения/задержки; runtime monitor пока не внедрять.

### Запись OJ-126 — Run #717: factorial noise-drift sensitivity audit успешно пройден

- CI workflow **51973524314**, Environment job **160693602379**, Run **#717**, head SHA **923f1e4f0071b457dcd3480fa70832932ae1f11b91eade62bcc5b10ea624b630**, branch `feature/core-evolution`: **SUCCESS**. **180 tests passed** за **166.683s**. PPO v2 candidate scripts compile, `SELF_REPAIR_MAIN_WRITE_GUARD_PASSED` и `GYMNASIUM_ENVIRONMENT_CHECK_PASSED_FOR_DEFAULT_META_AND_HELD_OUT_TASKS` подтверждены. Все **28** условных PPO/Reptile/training/optimizer/benchmark jobs завершились **SKIPPED**.
- JSON marker `STAGE_C_NOISE_DRIFT_FACTORIAL_SENSITIVITY` найден. Factorial evaluator-only matrix: 3 noise families (matched Gaussian, heavy-tail contamination, centered asymmetric) × 3 drift multipliers (1.25×/1.5×/2.0×) × 2 window sizes (16/32 transitions) = **18 cells**, **16 independent seeds/cell**. Fixed robust within-transition MAD statistic, empirical 95th-percentile calibration threshold, 3 consecutive-window alarm, 8 replicate reads/transition; 48 calibration, 24 stable, 4 pre-drift, 24 post-drift windows. Calibration/evaluation streams disjoint; no scenario labels or simulator truth passed to monitor; replicate reads do not advance world.
- Результаты (каждая пара — 16 → 32 transitions/window; значения — stable false-alarm rate, detection within 8 post-drift windows, detection within 24-window horizon, mean delay among detected):
  - **Matched Gaussian, 1.25×:** 0% → 0% stable FPR; **81.25% → 100%** early detection; 100% → 100% horizon detection; mean delay **6.06 → 3.75** windows.
  - **Matched Gaussian, 1.5×:** 0% → 0%; 100% → 100%; 100% → 100%; delay **3.06 → 2.94**.
  - **Matched Gaussian, 2.0×:** 0% → 0%; 100% → 100%; 100% → 100%; delay **2.94 → 2.94**.
  - **Heavy-tail, 1.25×:** 0% → **6.25%** stable FPR; **18.75% → 43.75%** early detection; **37.5% → 81.25%** horizon detection; delay **12.50 → 9.54** windows; miss rate 62.5% → 18.75%.
  - **Heavy-tail, 1.5×:** 0% → **6.25%** stable FPR; **81.25% → 100%** early detection; 93.75% → 100% horizon detection; delay **5.53 → 3.19** windows.
  - **Heavy-tail, 2.0×:** 0% → **6.25%** stable FPR; 100% → 100%; 100% → 100%; delay **3.31 → 2.94**.
  - **Centered asymmetric, 1.25×:** 0% → 0%; **37.5% → 87.5%** early detection; 81.25% → 100% horizon detection; delay **8.62 → 4.88** windows.
  - **Centered asymmetric, 1.5×:** 0% → 0%; 100% → 100%; 100% → 100%; delay **3.63 → 3.06**.
  - **Centered asymmetric, 2.0×:** 0% → 0%; 100% → 100%; 100% → 100%; delay **3.00 → 2.94**.
- Вывод: 32 transitions/window в этом synthetic evaluator-only audit в основном повышает чувствительность и сокращает задержку, особенно при слабом 1.25× дрейфе. Однако для heavy-tail при размере 32 появилась стабильная ложная тревога в **1/16 seeds (6.25%)** на всех трёх уровнях дрейфа, тогда как при 16 переходах stable FPR был 0%. Это реальный trade-off, а не безусловное улучшение. Нельзя объявлять 32 оптимальным окном или переносить его в runtime/production; нужны дополнительные seeds, heavy-tail contamination rates, альтернативные robust statistics/threshold calibration и оценка стоимости наблюдений.
- Инварианты: `calibration_and_evaluation_streams_disjoint=true`, `scenario_labels_passed_to_monitor=false`, `simulator_truth_passed_to_monitor=false`, `replicate_reads_advance_world=false`, `production_predictor_modified=false`, `production_thresholds_modified=false`, `checkpoint_modified=false`, `training_or_optimizer_steps=0`. Main/Production, browser simulation, predictor/thresholds, checkpoints и recovery state не менялись; PPO/Reptile/training/optimizers не запускались.
- Следующий шаг: проверить, можно ли компенсировать heavy-tail false alarms без потери выигранной чувствительности — отдельный read-only evaluator-only audit альтернативной calibration/threshold policy на независимых seeds; runtime monitor пока не внедрять.

### Запись OJ-127 — heavy-tail calibration quantile ablation: CI SUCCESS

- Evaluator-only audit `run_heavy_tail_threshold_quantile_ablation` in `experiments/embodied-agent/test_v3_stage_c_noise_drift_monitor.py`. Compares empirical calibration quantiles **0.95/0.975/0.99**, windows **16/32 transitions**, drift multipliers **1.25×/1.5×** under heavy-tail contamination: 12 cells, 16 independent seeds/cell. 48 calibration windows, 24 stable windows, 4 pre-drift and 24 post-drift windows; 8 repeated reads/transition; fixed robust within-transition MAD statistic and 3-consecutive-window alarm rule. Calibration/evaluation streams are independent.
- CI Run **#718**, workflow **51974214474**, Environment job **160695777612**, head SHA **79648ff5f433c4446f558deba8fa869d928a970c13342a4acc2f801fd025dcc5**, branch `feature/core-evolution`: **SUCCESS**, **181 tests passed** in 159.859s. PPO v2 scripts compile; `SELF_REPAIR_MAIN_WRITE_GUARD_PASSED` and `GYMNASIUM_ENVIRONMENT_CHECK_PASSED_FOR_DEFAULT_META_AND_HELD_OUT_TASKS` confirmed; all **28** conditional PPO/Reptile/training/optimizer/benchmark jobs SKIPPED.
- Results: all 12 cells had **0% stable false alarms**. For 1.25× drift, q=0.95 with 32 transitions achieved **50%** detection within 8 windows and **100%** within the 24-window horizon, versus 0% and 31.25% for q=0.95/16 transitions. At 1.5×, q=0.95/32 reached **100%** within 8 windows and horizon, mean delay **3.50** windows; q=0.975/32 also reached 100%/100%, mean delay 3.69; q=0.99/32 reached 93.75%/93.75%. For 16 transitions at 1.5×, q=0.95 reached 87.5%/93.75%; q=0.975 56.25%/75%; q=0.99 43.75%/62.5%.
- Interpretation: the lower tested quantile (0.95) is preferable within this synthetic heavy-tail audit; increasing the window from 16 to 32 substantially improves detection, particularly at 1.25× drift. These findings do not establish production thresholds or runtime behavior; the monitor remains evaluator-only and no production predictor/threshold was changed.
- Invariants: `calibration_and_evaluation_streams_disjoint=true`, `scenario_labels_passed_to_monitor=false`, `simulator_truth_passed_to_monitor=false`, `replicate_reads_advance_world=false`, `production_predictor_modified=false`, `production_thresholds_modified=false`, `checkpoint_modified=false`, `training_or_optimizer_steps=0`. All 28 conditional training/PPO/optimizer jobs skipped; Main/Production, browser simulation, predictor/thresholds, checkpoints and protected recovery state untouched.
### Запись OJ-128 — heavy-tail block-max calibration policy audit: CI SUCCESS, альтернатива отклонена

- Evaluator-only audit `run_heavy_tail_block_max_calibration_audit()` в `experiments/embodied-agent/test_v3_stage_c_noise_drift_monitor.py` сравнил baseline per-window q95 + 3 consecutive exceedances с block-max calibration q90/q95/q975. Матрица: 32 независимых seed × 2 размера окна (16/32 transitions) × 4 политики; 96 calibration windows, 48 независимых stable windows, 6 pre-drift + 24 post-drift windows на seed; block width 3; heavy-tail contamination 5%; drift 1.5×. Streams независимы, monitor не получает scenario labels/simulator truth, repeated reads не продвигают world.
- Test commit **5d3d962d6c8a77c1b31dfa0ff9e248215820432fb5b7ebf22b1f9252af99075a**. CI Run **#723**, workflow **51975398260**, Environment job **160699511710**, head SHA **5d3d962d6c8a77c1b31dfa0ff9e248215820432fb5b7ebf22b1f9252af99075a**, branch `feature/core-evolution`: **SUCCESS**. Полный suite: **182 tests passed** за **352.023s**. PPO v2 candidate scripts compile; `SELF_REPAIR_MAIN_WRITE_GUARD_PASSED` и `GYMNASIUM_ENVIRONMENT_CHECK_PASSED_FOR_DEFAULT_META_AND_HELD_OUT_TASKS` подтверждены. Все **28** conditional PPO/Reptile/training/optimizer/benchmark jobs завершились **SKIPPED**.
- Результаты (stable false-alarm rate; detection within 8 post-drift windows; detection over 24-window horizon; mean delay among detected):
  - **16 transitions/window, baseline per-window q95:** **0% FPR; 65.625%** early detection; **93.75%** horizon detection; mean delay **7.17** windows.
  - **16 transitions/window, block_max_q95:** **56.25% FPR; 81.25%** early detection; **90.625%** horizon detection; mean delay **4.03** windows; pre-drift alarm **9.375%**.
  - **32 transitions/window, baseline per-window q95:** **0% FPR; 96.875%** early detection; **100%** horizon detection; mean delay **3.44** windows.
  - **32 transitions/window, block_max_q95:** **43.75% FPR; 87.5%** early detection; **87.5%** horizon detection; mean delay **3.00** windows; pre-drift alarm **12.5%**.
  - Other block-max quantiles также имели высокую stable FPR: q90 — **71.875%** (16) / **81.25%** (32); q975 — **37.5%** (16) / **40.625%** (32). В частности, повышение quantile до 0.975 не устранило проблему ложных тревог.
- Вывод: block-max calibration в проверенной конфигурации **отклонена**. Она несколько сокращает задержку обнаружения среди сработавших seed, но резко повышает false alarms и не улучшает общую horizon detection относительно baseline; при 32 transitions baseline превосходит block_max_q95 и по early detection, и по horizon detection при нулевой stable FPR. Сохраняем baseline как исследовательскую контрольную политику; это не runtime/production recommendation и не универсальный вывод за пределами данной synthetic постановки.
- Инварианты: `calibration_and_evaluation_streams_disjoint=true`, `scenario_labels_passed_to_monitor=false`, `simulator_truth_passed_to_monitor=false`, `replicate_reads_advance_world=false`, `production_predictor_modified=false`, `production_thresholds_modified=false`, `checkpoint_modified=false`, `training_or_optimizer_steps=0`. Main/Production, browser simulation, predictor/thresholds, checkpoints и recovery state не менялись; runtime monitor не внедрялся; PPO/Reptile/training/optimizers не запускались.

### Запись OJ-129 — finite-sample familywise block-max calibration audit: CI SUCCESS, policy не превосходит baseline

- CI Run **#724**, workflow **51976477187**, Environment job **160702888832**, head SHA **4e3ca13675a8c8458ba78dde36f56fc7812ed10a40164e139df19987d15f650a**, branch `feature/core-evolution`: **SUCCESS**. Полный suite: **183 tests passed** за **278.156s**. PPO v2 candidate scripts compile; `SELF_REPAIR_MAIN_WRITE_GUARD_PASSED` и `GYMNASIUM_ENVIRONMENT_CHECK_PASSED_FOR_DEFAULT_META_AND_HELD_OUT_TASKS` подтверждены. Все **28** conditional PPO/Reptile/training/optimizer/benchmark jobs — **SKIPPED**.
- Evaluator-only сравнение familywise block-max split-conformal calibration (3-window blocks, Bonferroni-adjusted block tail probability 0.00625, целевая run-level FPR 10%) против baseline per-window q95 + 3 consecutive exceedances. 32 independent seeds; heavy-tail contamination 5%; drift 1.5×; 16 stable blocks; независимые calibration/stable/drift streams.
- Результаты (stable-run FPR; pre-drift alarm rate; detection ≤8 post-drift windows; detection over 24-window horizon; mean delay):
  - **16 transitions/window, baseline (96 calibration windows):** 0%; 0%; 84.375%; 100%; 5.19 windows.
  - **16 transitions, familywise block-max, 384 calibration windows / 128 blocks:** finite threshold **unavailable** by finite-sample conformal rank condition; detector correctly did not fabricate threshold; 0% detections.
  - **16 transitions, 768 windows / 256 blocks:** 3.125%; 0%; 50%; 62.5%; 7.65 windows.
  - **16 transitions, 1536 windows / 512 blocks:** 3.125%; 0%; 59.375%; 84.375%; 7.56 windows.
  - **32 transitions/window, baseline:** 0%; 0%; 100%; 100%; 3.16 windows.
  - **32 transitions, familywise block-max, 384 windows / 128 blocks:** finite threshold unavailable; no fabricated threshold.
  - **32 transitions, 768 windows / 256 blocks:** 9.375%; 6.25%; 81.25%; 93.75%; 4.60 windows.
  - **32 transitions, 1536 windows / 512 blocks:** 9.375%; 3.125%; 90.625%; 96.875%; 3.77 windows.
- Interpretation: the familywise construction makes the finite-sample limitation explicit and reaches empirical stable-run FPR ≤10% once calibration has at least 256 blocks in this synthetic setup. However, it **does not preserve baseline sensitivity**: with 16 transitions, horizon detection falls to 62.5–84.375%; with 32 transitions it reaches 93.75–96.875% versus baseline 100%, while adding pre-drift alarms. Therefore it is not selected as a replacement; baseline remains superior in this experiment. Empirical rates over 32 seeds are not a formal guarantee of the nominal 10% bound or a universal result.
- Invariants: calibration/evaluation streams disjoint; no scenario labels or simulator truth passed to monitor; repeated reads do not advance world; production predictor/thresholds/checkpoints unchanged; `training_or_optimizer_steps=0`. Main/Production, browser simulation, recovery state untouched; no runtime monitor implementation; no PPO/Reptile/training/optimizer execution.

### Запись OJ-130 — heavy-tail robust scale statistic comparison: CI SUCCESS, Qn перспективен для heavy-tail при окне 32

- Test commit **8bc5f1961c37859b624483bc4b3a7c8d273b7a9865da1a1a0f1483bf85f8ff5b**. CI Run **#725**, workflow **51977476056**, Environment job **160706048804**, head SHA **8bc5f1961c37859b624483bc4b3a7c8d273b7a9865da1a1a0f1483bf85f8ff5b**, branch `feature/core-evolution`: **SUCCESS**. Полный suite: **184 tests passed** за **308.217s**. PPO v2 candidate scripts compile; `SELF_REPAIR_MAIN_WRITE_GUARD_PASSED` и `GYMNASIUM_ENVIRONMENT_CHECK_PASSED_FOR_DEFAULT_META_AND_HELD_OUT_TASKS` подтверждены. Все **28** условных PPO/Reptile/training/optimizer/benchmark jobs завершились **SKIPPED**.
- Evaluator-only сравнение pooled within-transition MAD против median of per-transition Qn estimates (normal consistency constant 2.2219). Матрица: matched Gaussian и 5% heavy-tail contamination × drift multipliers 1.25/1.5/2.0 × окна 16/32 × 32 независимых seeds = **24 cells**. На seed: 64 calibration windows, 40 независимых stable windows, 8 pre-drift + 24 post-drift windows; calibration q95; alarm after 3 consecutive exceedances; 8 repeated reads per unchanged transition. Calibration/stable/drift streams независимо seeded; monitor не получает scenario labels или simulator truth; repeated reads не продвигают world.
- Ключевые результаты для **heavy-tail contamination** (stable FPR; detection ≤8 post-drift windows; detection over 24-window horizon; mean delay среди обнаруженных):
  - **1.25×, 16 transitions/window:** pooled MAD **9.375%; 21.875%; 43.75%; 9.71**; median Qn **6.25%; 62.5%; 93.75%; 8.40**.
  - **1.25×, 32 transitions/window:** pooled MAD **6.25%; 53.125%; 90.625%; 9.34**; median Qn **0%; 93.75%; 100%; 4.13**.
  - **1.5×, 16 transitions/window:** pooled MAD **0%; 84.375%; 100%; 5.59**; median Qn **0%; 96.875%; 96.875%; 3.52** (Qn pre-drift alarm 3.125%).
  - **1.5×, 32 transitions/window:** pooled MAD **3.125%; 100%; 100%; 2.91**; median Qn **0%; 100%; 100%; 3.03**.
  - **2.0×:** оба статистических метода достигли 100% раннего и horizon detection; stable FPR pooled MAD/Qn составил 0%/0% при окне 16 и 6.25%/3.125% при окне 32.
- Для matched Gaussian результаты в целом близки: существенного общего преимущества Qn не выявлено; на отдельных клетках различаются stable/pre-drift false alarms и задержка. Это важно: Qn не является безусловной заменой MAD.
- Вывод: median group Qn — перспективный кандидат для дополнительной проверки при **слабом heavy-tail drift 1.25× и окне 32**: в этой клетке он одновременно повысил раннее обнаружение с 53.125% до 93.75%, horizon detection с 90.625% до 100% и снизил stable FPR с 6.25% до 0%. При окне 16 преимущество неоднозначно; на 1.5×/2× оба метода в основном уже обнаруживают дрейф, и универсального выигрыша нет. Это synthetic evaluator-only evidence на 32 seeds, не runtime/production recommendation и не гарантия обобщения. Не менять production statistic/thresholds; следующий шаг — независимая replication с большим числом seeds и дополнительными heavy-tail contamination rates для ключевой клетки 1.25×/32, с matched Gaussian control и заранее заданными критериями сравнения.
- Инварианты: `calibration_and_evaluation_streams_disjoint=true`, `scenario_labels_passed_to_monitor=false`, `simulator_truth_passed_to_monitor=false`, `replicate_reads_advance_world=false`, `production_predictor_modified=false`, `production_thresholds_modified=false`, `checkpoint_modified=false`, `training_or_optimizer_steps=0`. Main/Production, browser simulation, predictor/thresholds, checkpoints и recovery state не менялись; PPO/Reptile/training/optimizers не запускались.

### Запись OJ-131 — independent Qn replication across heavy-tail contamination rates (completed)

- Evaluator-only `run_qn_heavy_tail_independent_replication()` в `experiments/embodied-agent/test_v3_stage_c_noise_drift_monitor.py`: weak drift **1.25× / 32 transitions per window**, **96 независимых seeds** на каждое из четырёх условий — matched Gaussian control и heavy-tail contamination **1% / 5% / 10%**. Pooled MAD сравнивается с median group Qn; на seed: 64 calibration windows, 40 независимых stable windows, 8 pre-drift + 24 post-drift windows, q95 threshold, 3 consecutive alarm windows, 8 повторных чтений на неизменный transition.
- Код эксперимента: **6043f0189d7fbdaa1dca466c5c101975f4ce0ca047b7d19ded0ff724767c28ee**. Исправление точного вычисления miss_rate (без вычитания округлённых средних): **4e18dc251da1555251ee87c205bb6ffdbc767dac6aafd4d12b0d8801bb127934**.
- CI **Run #727** успешно завершён: workflow **51979410670**, Environment job **160712153368**, head SHA **4e18dc251da1555251ee87c205bb6ffdbc767dac6aafd4d12b0d8801bb127934**; **185 tests passed** (510.534 s). PPO v2 candidate scripts compile; `SELF_REPAIR_MAIN_WRITE_GUARD_PASSED` и `GYMNASIUM_ENVIRONMENT_CHECK_PASSED_FOR_DEFAULT_META_AND_HELD_OUT_TASKS`. Все **28** условных PPO/Reptile/training/optimizer/benchmark jobs skipped; `training_or_optimizer_steps=0`.
- Результаты (stable false-alarm rate; pre-drift alarm rate; detection ≤8 post-drift windows; horizon detection; mean delay):
  - Matched Gaussian: pooled MAD **2.08%; 0%; 97.92%; 100%; 3.50**. Median group Qn **2.08%; 0%; 90.63%; 100%; 4.56**. Контроль не показывает преимущества Qn.
  - Heavy-tail 1%: pooled MAD **3.13%; 0%; 87.50%; 98.96%; 5.13**. Qn **2.08%; 0%; 91.67%; 100%; 4.63**. Небольшое преимущество Qn.
  - Heavy-tail 5%: pooled MAD **4.17%; 1.04%; 40.63%; 85.42%; 8.83**. Qn **2.08%; 0%; 86.46%; 100%; 4.91**. Существенное преимущество Qn по раннему и полному обнаружению и задержке.
  - Heavy-tail 10%: pooled MAD **0%; 0%; 39.58%; 76.04%; 9.44**. Qn **3.13%; 1.04%; 84.38%; 98.96%; 5.03**. Большой выигрыш чувствительности Qn при небольшом росте ложных тревог.
- Paired early-detection outcomes Qn wins/losses: Gaussian **1/8**, 1% **8/4**, 5% **49/5**, 10% **48/5**. Парные изменения stable false alarms (Qn reductions/increases): Gaussian **2/2**, 1% **3/2**, 5% **4/2**, 10% **0/3**.
- Вывод: median group Qn имеет воспроизводимое преимущество в слабом дрейфе при 5–10% heavy-tail contamination, но не в matched Gaussian control; при 10% цена — небольшое увеличение stable false alarms. Это обосновывает дальнейшую evaluator-only проверку/replication и оценку компромисса, но **не** универсальную замену pooled MAD и **не** изменение runtime/production monitor. Все результаты синтетические, 96 seeds на условие.
- Инварианты подтверждены JSON-маркером: calibration/evaluation streams disjoint; monitor не получает scenario labels или simulator truth; repeated reads не продвигают world; production predictor/thresholds/checkpoints не менялись; `training_or_optimizer_steps=0`. Main/Production, browser simulation и recovery state не менялись; PPO/Reptile/training/optimizers не запускались.


### Запись OJ-132 — Qn sensitivity to heavy-tail shape and drift magnitude (completed)

- Evaluator-only `run_qn_heavy_tail_shape_sensitivity_audit()` в `experiments/embodied-agent/test_v3_stage_c_noise_drift_monitor.py`. 15 клеток: matched Gaussian control и heavy-tail contamination 5%/10% с central component std fraction 0.10/0.50; drift **1.15× / 1.25× / 1.35×**. **48 независимых seeds на клетку**, 32 transitions/window, 64 calibration windows, 40 независимых stable windows, 8 pre-drift + 24 post-drift windows, q95 threshold, alarm после 3 последовательных окон, 8 повторных чтений на неизменный transition. При изменении формы смеси общая дисперсия шума сохранена.
- Код commit **55c45db3a189c50b6591842d20a889f99c56d22d281b2bebdb879b569ee3fb6c**. CI **Run #728** успешно завершён: workflow **51981104519**, Environment job **160717518060**, head SHA **55c45db3a189c50b6591842d20a889f99c56d22d281b2bebdb879b569ee3fb6c**; **186 tests passed** (406.188 s). PPO v2 candidate scripts compile; `SELF_REPAIR_MAIN_WRITE_GUARD_PASSED` и `GYMNASIUM_ENVIRONMENT_CHECK_PASSED_FOR_DEFAULT_META_AND_HELD_OUT_TASKS`. Все **28** условных PPO/Reptile/training/optimizer/benchmark jobs skipped.
- Ключевые результаты: 
  - **Narrow-core heavy-tail** (central std 0.10): Qn заметно лучше при слабом/умеренном дрейфе. При 5% загрязнении и 1.25×: раннее обнаружение **93.75% vs MAD 6.25%**, horizon **100% vs 31.25%**, mean delay **4.50 vs 13.47** окон; stable FPR обоих 0%. При 10% и 1.25×: **72.92% vs 4.17%** раннее, **97.92% vs 16.67%** horizon; mean delay **6.38 vs 14.38**, stable FPR обоих 2.08%. При 1.35× Qn сохраняет сильное преимущество: раннее обнаружение 95.83%/97.92% (5%/10%) против MAD 47.92%/10.42%.
  - **Wide-core heavy-tail** (central std 0.50): универсального преимущества нет. При 1.25× раннее обнаружение Qn/MAD: 89.58%/81.25% (5%) и 91.67%/87.50% (10%); Qn stable FPR 4.17% в обеих клетках против MAD 2.08% и 0%. При 1.35× оба метода почти насыщают detection; в 10% Qn имел 97.92% horizon против MAD 100%.
  - **Matched Gaussian control**: Qn не превосходит MAD; при 1.15× раннее detection 43.75% vs 64.58%, при 1.25× 95.83% vs 100%; при 1.35× оба 100%, но Qn stable FPR 6.25% против MAD 0%.
  - Итого, преимущество Qn зависит от формы heavy-tail распределения: наиболее убедительно оно для узкого центрального ядра с редкими крупными выбросами, а не для широкого ядра или Gaussian. Есть цена ложных тревог в отдельных wide-core/Gaussian клетках. Это synthetic evidence, 48 seeds/cell, не основание для универсальной замены pooled MAD.
- Инварианты подтверждены JSON-маркером: calibration/evaluation streams disjoint; monitor не получает scenario labels или simulator truth; repeated reads не продвигают world; production predictor/thresholds/checkpoints не менялись; `training_or_optimizer_steps=0`. Main/Production, browser simulation и recovery state не менялись; PPO/Reptile/training/optimizers не запускались.

### Запись OJ-133 — evaluator-only adaptive MAD/Qn selection from unlabeled calibration shape (completed)

- Добавлен `run_adaptive_qn_mad_selection_audit()` в `experiments/embodied-agent/test_v3_stage_c_noise_drift_monitor.py`. Это исследовательский тест; runtime implementation и production monitor не менялись.
- Адаптивный выбор между pooled MAD и median group Qn использует только отдельные unlabeled calibration observations. Диагностический признак — медиана по calibration windows отношения p90 абсолютных within-transition residuals к медиане абсолютных residuals; заранее фиксированный порог **4.0**. При превышении выбирается Qn, иначе MAD.
- Для исключения повторного использования данных: независимые 64 окна для выбора статистики, отдельные 64 окна для оценки q95 threshold, затем независимые 40 stable окон и 8 pre-drift + 24 post-drift окон. 32 transitions/window, 8 repeated reads/transition, **64 seeds × 15 cells**: Gaussian control + heavy-tail 5%/10% с narrow/wide core × drift 1.15×/1.25×/1.35×.
- CI **Run #729**, workflow **51982794913**, Environment job **160722948744**, head SHA **cfae3492e2ae9b4cd11eb6972a01e609d3073a17cb7430e2f1d7f006b6835e1c**, branch `feature/core-evolution`: **SUCCESS**. Полный suite: **187 tests passed** за **557.802 s**. PPO candidate compile, `SELF_REPAIR_MAIN_WRITE_GUARD_PASSED` и Gymnasium environment checker прошли. Все **28** условных PPO/Reptile/training/optimizer/benchmark jobs завершились **SKIPPED**.
- Макросредние по 15 cells (не взвешены по seed; synthetic evaluator metrics): раннее обнаружение ≤8 окон — adaptive **77.50%**, fixed MAD **53.13%**, fixed Qn **73.85%**; обнаружение за 24-window horizon — **93.54% / 69.06% / 91.98%**; stable false-alarm rate — **1.56% / 1.35% / 1.88%**; mean detection delay — **5.83 / 8.12 / 6.27** окон соответственно.
- Селектор выбирал Qn во всех seed для narrow-core heavy-tail клеток (5% и 10%) и MAD во всех seed для Gaussian и wide-core клеток: **40%** всех cell/seed выборов Qn. В narrow-core 5% heavy-tail adaptive повторил Qn: среднее раннее обнаружение **71.35%** против MAD **16.15%**, horizon **91.67%** против **41.15%**. В narrow-core 10%: **72.40%** против **5.73%** раннего обнаружения, horizon **91.15%** против **19.27%**. В Gaussian и wide-core adaptive совпал с MAD. Это показывает хорошую разделимость именно проверенных синтетических форм, но не доказывает переносимость порога 4.0 на реальные данные или неизвестные распределения.
- Интерпретация: в заданной матрице adaptive selector объединил преимущество Qn на narrow-core heavy-tail с более консервативным MAD на Gaussian/wide-core. По макросредним он улучшил раннее/горизонтное обнаружение и задержку относительно обоих фиксированных вариантов, но stable FPR немного выше фиксированного MAD. Это перспективный исследовательский кандидат, **не** основание для включения в runtime/production без внешней/реальной телеметрии, расширения распределений и заранее заданного контроля ложных тревог.
- Инварианты из CI JSON: calibration/evaluation streams disjoint = true; evaluation data used for selection = false; scenario labels/simulator truth passed to selector = false; repeated reads advance world = false; production predictor/thresholds/checkpoints modified = false; `training_or_optimizer_steps=0`. Main/Production, browser simulation, recovery state не менялись; PPO/Reptile/training/optimizers не запускались.

### Запись OJ-134 — adaptive MAD/Qn out-of-family generalization (completed)

- Evaluator-only `run_adaptive_mad_qn_out_of_family_audit()` проверил перенос selector threshold **4.0** на noise families, не использованные в OJ-133: symmetric Laplace, standardized Student-t(df=5), centered asymmetric exponential.
- Матрица: 3 noise families × drift 1.25×/1.5×/1.75× × **48 независимых seeds** = 9 cells. На seed: 64 unlabeled selector calibration windows; отдельные 64 threshold calibration windows; 40 stable windows; 8 pre-drift +24 post-drift; 32 transitions/window, 8 repeated reads per unchanged transition; q95 threshold, 3 consecutive alarms. Сравнение adaptive с fixed MAD и fixed Qn.
- CI **Run #731**, workflow **51984442131**, Environment job **160728168429**, head SHA **d66d24e90348b6bb956a2e38123c70573afab222935d57fb65743e319bbdd7b2**, branch `feature/core-evolution`: **SUCCESS**. Полный suite: **188 tests passed** за **821.391 s**. PPO candidate compile, `SELF_REPAIR_MAIN_WRITE_GUARD_PASSED` и Gymnasium environment checker прошли. Все **28** условных PPO/Reptile/training/optimizer/benchmark jobs завершились **SKIPPED**.
- Selector выбрал Qn **0%** времени во всех трёх новых families: median tail/core ratios Laplace **2.979**, Student-t5 **2.678**, asymmetric **2.488** — все ниже порога 4.0. Поэтому adaptive совпал с MAD во всех 9 cells.
- Макросредние по 3 drift multipliers:
  - Laplace: adaptive/MAD early detection **99.31%**, horizon **100%**, stable FPR **0.69%**, delay **3.34**; Qn early **89.58%**, horizon **100%**, FPR **1.39%**, delay **4.32**.
  - Student-t5: adaptive/MAD early **100%**, horizon **100%**, FPR **0.69%**, delay **3.20**; Qn early **90.97%**, horizon **99.31%**, FPR **2.78%**, delay **3.92**.
  - Asymmetric: adaptive/MAD early **97.92%**, horizon **99.31%**, FPR **0.69%**, delay **3.33**; Qn early **90.97%**, horizon **98.61%**, FPR **2.78%**, delay **4.09**.
- Интерпретация: на этих трёх out-of-family распределениях консервативный MAD-ветвь сохранил сильные результаты и превзошёл Qn по раннему обнаружению, ложным тревогам и задержке. Это положительный robustness result для selector как fallback-to-MAD, но **не** доказательство универсальности порога 4.0: проверены лишь три дополнительные синтетические семьи, а selector не продемонстрировал OOD-выбор Qn. OJ-133 advantage на narrow-core contamination остаётся отдельным in-family результатом.
- Инварианты из CI JSON: calibration/evaluation streams disjoint = true; evaluation data used for selection = false; scenario labels/simulator truth passed to selector = false; repeated reads advance world = false; production predictor/thresholds/checkpoints modified = false; `training_or_optimizer_steps=0`. Main/Production, browser simulation, recovery state не менялись; PPO/Reptile/training/optimizers не запускались.
- Текущий вывод для архитектуры: **MAD остаётся безопасным default**. Adaptive MAD/Qn можно продолжать исследовать как calibration-only candidate, но не переносить в runtime до расширения тестов на дополнительные формы шума и получения реальной телеметрии.

### Запись OJ-135 — gradual temporal noise-shape transitions for adaptive MAD/Qn selector (pending CI)

- Добавлен evaluator-only `run_adaptive_mad_qn_temporal_shape_transition_audit()` в `experiments/embodied-agent/test_v3_stage_c_noise_drift_monitor.py`.
- Проверяются четыре направленных профиля с постоянной полной дисперсией шума: Gaussian → narrow-core heavy-tail, обратный переход, Gaussian → wide-core heavy-tail и обратный переход. Форма смеси меняется постепенно на протяжении 16 окон; дополнительно есть 8 исходных и 16 конечных окон.
- Сравниваются pooled MAD, median group Qn, замороженный selector и selector с четырьмя периодическими обновлениями. Порог selector остаётся заранее фиксированным 4.0.
- Первичная калибровка selector (64 окна), отдельная калибровка порогов (64 окна) и каждый refresh (16 окон) используют независимые unlabeled streams. Поток мониторинга/оценки не передаётся selector; повторные чтения не продвигают среду. Для refreshed policy при переключении статистики применяется соответствующий порог, независимо оценённый на исходной калибровочной выборке.
- Матрица: 4 профиля × 32 независимых seeds; 32 transitions/window, 8 repeated reads/transition, q95 thresholds, alarm after 3 consecutive windows. Измеряются initial/refresh Qn selection rate, selector flips/switch delay, baseline false alarms, alarms during shape transition and after transition.
- Это синтетический evaluator-only тест. Никаких runtime/production изменений, Main/Production, browser simulation, predictor/threshold/checkpoint/recovery state; PPO/Reptile/training/optimizers не запускались. CI ещё не проверен; результаты pending.