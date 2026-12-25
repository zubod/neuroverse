# NEURO CORE — staged roadmap from fixed survival twin to open-world learning

## Status and scope

This document is a research roadmap, not a claim that open-world capabilities already exist. The current EmbodiedSurvivalEnvV2 and its trained policies remain the immutable behavioral baseline. All future work starts in a separate experimental environment/version; V2, Main, Production and browser simulation remain unchanged.

## 1. Current verified boundary

The current V2 agent is learning within a fixed 32×32 grid-world family:
- Two resource/entity classes: plants and a fixed water patch.
- Fixed plant attributes: biomass, nutrition, toxicity; fixed water geometry.
- Fixed internal needs: hunger, thirst, energy, age, toxicity tolerance.
- Ten discrete actions: eight grid moves, eat, drink.
- Fixed 25-dimensional observation: nearest edible plant, nearest water, local density, need values and affordance flags.
- Fixed transition/reward rules with parameterized water location, plant count, toxicity, hunger/thirst rates and regrowth.

This supports survival learning, parameter generalization and few-shot adaptation. It does not yet support discovering arbitrary new object types, new interaction classes, unknown physical laws, or an extensible world model. A fixed nearest-plant/nearest-water vector cannot represent an unbounded set of entities or relations.

## 2. Non-negotiable architecture requirements

1. Preserve V2 as an immutable control and compare every new environment/model against it.
2. Keep the simulator's true rules separate from the agent's observations. Unknown properties must not leak into observations, reward shaping, action masks, helper functions or task metadata.
3. Replace fixed entity slots with an object-centric representation: a variable set of entities, stable IDs within a world, type/feature embeddings, attributes, spatial relations, affordances and uncertainty.
4. Use a generic interaction interface. Actions should express movement, inspection, interaction/manipulation and parameterized target selection; do not hardcode a separate action for every future object type.
5. The agent must infer properties from observation/action/outcome sequences. No scripted rule table or hand-coded policy for each newly introduced object.
6. Separate episodic observations, learned world knowledge, individual-lifetime experience and inherited/lineage priors. Do not transfer a deceased individual's personal memory into an already living descendant.
7. Keep safety constraints explicit: experiments should be low-risk, bounded, reversible where possible, and account for hunger, thirst, energy and other survival costs.

## 3. Staged implementation

### Stage A — environment contract and object schema

Create an isolated V3 prototype with:
- Entity records: entity_id, observed type token, visible attributes, location/relations, current affordances and observation confidence.
- Hidden simulator-only attributes and transition rules.
- A generic action/interaction API with explicit preconditions and outcomes.
- Deterministic seeded worlds and replayable event logs.
- Unit tests proving hidden properties are not exposed and that V2 behavior is unchanged.

Do not train a large policy until the interface and leakage tests pass.

**Verified implementation update — 2026-12-25 (Stage A contract/executor prototype):**
- Added `v3_stage_a_contract.py`: simulator-only entities, explicit observed-entity projection, object-centric world observations, versioned generic actions, public replay events and canonical observation hashing. Public serializers recursively reject reserved hidden/private fields.
- Added `v3_stage_a_world.py`: isolated deterministic grid-world executor for move/inspect/interact/wait, affordance-based interaction legality, parameterized generic interactions, state-version preconditions, public snapshots, seeded fixture construction, event-log replay and replay verification.
- Added `test_v3_stage_a_world.py` and expanded contract tests for hidden-state isolation, generic parameterized interactions, invalid/stale actions, deterministic seeded construction and replay.
- Final validation: Embodied Agent Run #547, GitHub Actions ID 51778355463, SUCCESS. 79 unit tests passed; Python compile checks, serverless self-repair write guard and Gymnasium checker passed. All PPO/training/benchmark jobs were SKIPPED.
- An intermediate CI run #539 exposed two test errors because nested inspection attributes were incorrectly restricted to scalar replay fields. The replay validator was corrected to recursively validate JSON-compatible public data and reject private keys at every nesting level; subsequent validation passed.
- Stage A's **contract/executor skeleton is verified**. It is not yet a complete ecological simulator: no resource physics, unknown-mechanic transition rules, learned world model or trained V3 policy have been implemented. V2 and its checkpoints remain unchanged.

### Stage B — first unknown mechanic

Introduce one new object/mechanic not present in V2. Example: a filterable resource whose raw and processed forms have different, initially unknown effects. The agent sees an unfamiliar object and observable outcomes, but not its hidden effect. It must choose bounded experiments, observe consequences, update a hypothesis and decide whether the interaction is useful.

Use multiple hidden variants so memorizing one answer is insufficient. Include control worlds where the same visible object has a different hidden property.

**Verified simulator update — 2026-12-25 (Stage B environment only):**
- Added `v3_stage_b_filter_world.py`, an isolated filterable-resource experiment on top of the V3 generic action contract.
- Each resource has simulator-only raw effect, processed effect and processing cost. Agent-facing observations expose only the same unclassified visible object, current affordances and measured energy changes after interactions.
- The experiment is bounded: at most one raw sample, one processing action and one processed sample. Dynamic affordances remove unavailable actions; stale/repeated experiments are rejected.
- Matched control tests prove that different hidden variants can have identical initial observations but produce different measured consequences. Snapshots and replay logs are checked for hidden-field leakage; deterministic replay is tested.
- Embodied Agent Run #555, GitHub Actions ID 51778842197, SUCCESS: 88 unit tests passed; compile checks, serverless self-repair write guard and Gymnasium checker passed. PPO/training/benchmark jobs were SKIPPED.
- Initial Stage B simulator validation: Embodied Agent Run #555, 88 tests, SUCCESS (simulator/controls only).
- Added `v3_stage_b_hypothesis.py`: a deterministic Bayesian baseline over explicit competing hypotheses. It chooses among currently legal experiments using expected information and expected energy downside, updates posterior probabilities from measured energy changes, and detects outcomes outside its hypothesis set.
- The planner preserves the raw sample when it has greater total information value, then chooses processing to unlock the processed sample, then samples the processed resource. A held-out outcome that does not match any candidate triggers a novelty flag and halts further experiment selection instead of forcing the observation into the nearest known rule.
- Added tests for the experiment sequence, posterior narrowing, matched hidden variants, information/cost scoring, action legality, unsupported measurements and out-of-model novelty detection. Final Embodied Agent Run #561, GitHub Actions ID 51779463379, SUCCESS: 98 tests passed; compile checks, self-repair write guard and Gymnasium checker passed. PPO/training/benchmark jobs were SKIPPED.
- Added `v3_stage_b_eval.py`: a held-out evaluation harness with 4 known hypotheses and 2 unseen variants, 3 independent seeds per scenario (18 trials total) and controlled Gaussian measurement noise (standard deviation 0.005). It reports known-variant accuracy, multiclass Brier score, posterior confidence, held-out novelty recall, safe-stop rate, information gain, prediction error and energy cost without serializing hidden simulator parameters.
- Acceptance gates passed: known-hypothesis accuracy 1.0, mean known Brier score below 0.001, mean known posterior confidence above 0.999, held-out novelty recall 1.0 and safe-stop rate 1.0.
- Final evaluation/CI run: Embodied Agent Run #568, GitHub Actions ID 51780061960, SUCCESS; 105 tests passed, compile checks, self-repair write guard and Gymnasium checker passed. PPO/training/benchmark jobs were SKIPPED.
- Stage B now has a **minimal deterministic hypothesis-and-experiment loop plus a noisy held-out evaluation harness**, but this is not a neural world model or a general open-world learner. The hypothesis set is finite and manually specified; no arbitrary rule induction, learned language model, transfer to new mechanic families or policy training has been added.

### Stage C — world-model prediction and uncertainty

**Verified initial predictor baseline — 2026-12-25:**
- Added `v3_stage_c_transition_model.py`, an online empirical one-step model. Before an action it predicts the energy consequence, next energy, and next public affordance set with explicit uncertainty/confidence; after the action it updates running statistics and transition counts from the observed result.
- Numeric prediction surprise and unexpected public-affordance transitions both register as novelty. Outcome models are keyed by the action and visible entity signature; affordance transitions are additionally conditioned on current affordances. Simulator-only properties are never read.
- Embodied Agent Run #577, GitHub Actions ID 51780918062, SUCCESS: 113 tests passed; compile checks, self-repair write guard and Gymnasium checker passed. PPO/training/benchmark jobs were SKIPPED.
- Intermediate Runs #575/#576 exposed an ordering bug in structural-novelty accounting (the counter was checked before the novelty flag was assigned). The order was corrected; Run #577 passed the full suite including the new structural-transition test.
- Added `v3_stage_c_eval.py`: trains the one-step model on H1/H2, then evaluates 6 known/shifted/held-out scenario families across 3 seeds (18 trials) with controlled measurement noise (standard deviation 0.005). It measures pooled 95% prediction-interval coverage, numeric prediction error, affordance-transition accuracy, novelty recall, false-positive rate, safe stopping and energy cost.
- Held-out evaluation gates passed: novelty recall 1.0 for the two strong shifted variants, false-positive rate 0.0 on known and moderate held-out variants, safe-stop rate 1.0, affordance accuracy 1.0 and pooled prediction-interval coverage 36/42 (0.857).
- Final Embodied Agent Run #583, GitHub Actions ID 51781559960, SUCCESS: 119 tests passed; compile checks, self-repair write guard and Gymnasium checker passed. PPO/training/benchmark jobs were SKIPPED.
- An intermediate Run #582 failed because interval coverage was averaged equally per trial instead of pooled by prediction count; the metric was corrected to weight each one-step prediction equally, and Run #583 passed.
- This remains an empirical online one-step predictor baseline, **not** a neural or multi-step world model. The two strong shifted variants were detected; moderate held-out differences remained inside the model's uncertainty interval.
- Matched comparison completed in Embodied Agent Run #589 (ID 51784276227), SUCCESS: 124 tests. Across 18 trials per method, online transition / Bayesian H1-H2 / prior-only pooled MAE was 0.08234 / 0.08341 / 0.10658; 95% interval coverage was 0.857 / 0.750 / 1.000, with mean interval widths 0.4607 / 0.2256 / 0.5880. Novelty recall was 1.0 / 1.0 / 0.0 and false-positive rate 0.0 / 0.5 / 0.0. Online affordance accuracy was 1.0. The MAE advantage over Bayesian is small and not statistically established; the main observed advantage is the balanced novelty/affordance behavior, at the cost of wider intervals.
- All PPO/training/benchmark jobs were SKIPPED; no optimizer or checkpoint changes occurred.

Add a learned predictive model that estimates:
- Next-state changes conditional on current entities and action.
- Resource/need consequences and delayed effects.
- Confidence/uncertainty for unobserved interactions.
- Prediction error and novelty relative to prior experience.

Evaluate prediction on held-out states and held-out mechanic combinations. Distinguish model uncertainty from irreducible stochasticity.

### Stage D — active exploration and hypothesis testing

The agent should:
- Detect a new or changed entity/mechanic.
- Generate competing hypotheses.
- Select a safe experiment that distinguishes them.
- Predict outcomes before acting.
- Compare prediction with measured outcome.
- Update confidence and retain the evidence.
- Reuse the discovered rule in a different location/task.

Reward only useful information and successful transfer, not movement or novelty-seeking by itself.

### Stage E — transfer, continual learning and lineage

Test whether learned object properties and interaction skills transfer to new combinations without erasing old skills. Keep separate:
- Personal lifetime memory.
- Reusable learned skills/world knowledge.
- Inherited priors or lineage-level information.

Evaluate forgetting, retention across lifetimes, and the rule that control begins only with a newly born eligible descendant.

## 4. Required benchmark criteria

For every new mechanic, use independent seeds, held-out variants and paired controls. Record:
- Novelty detection precision/recall and detection delay.
- Hypothesis calibration and confidence quality.
- Intervention quality: whether experiments distinguish competing hypotheses.
- One-step and multi-step world-model prediction error.
- Information gained per experiment and survival/resource cost.
- Discovery success and number of interactions required.
- Transfer to new locations, object combinations and task goals.
- Skill retention and catastrophic forgetting.
- Robustness when a known mechanic changes.
- Reproducibility across independent training/evaluation seeds and runtime hardware.

A single successful discovery episode is not enough. Report baselines, confidence intervals, failures, negative transfer and resource costs.

## 5. Sequencing constraints

- Finish and interpret the current novel-parameter adaptation benchmark first.
- Do not retroactively relax its acceptance thresholds.
- Then build Stage A as a separate environment prototype and verify interface/leakage tests.
- Introduce one unknown mechanic at a time; only then add world-model prediction and active exploration.
- Keep PPO/DAgger as possible action-learning components, not as the complete agent architecture.
- Do not promote checkpoints or integrate V3 into the live site without a separate explicit decision.

## Success criterion

The first meaningful open-world milestone is reached only when the agent independently detects an unfamiliar mechanic, safely designs a discriminating experiment, predicts and measures its consequences, forms a calibrated reusable rule, and transfers that rule to a held-out context without hand-coded behavior for that mechanic.

### Matched predictor comparison and calibration follow-up

- The matched comparison harness is `v3_stage_c_comparison.py`; controls are a fixed prior-only predictor and a Bayesian H1/H2 candidate model. It uses identical scenarios, seeds, noise and a three-interaction cap, and reports pooled prediction error/coverage plus interval width so calibration is not judged from coverage alone.
- Current evidence supports the online model for novelty discrimination and public affordance prediction, but not a decisive scalar-MAE advantage. Its intervals are wider than the Bayesian baseline.
- The five-level noise sweep is complete in Run #596 (30 trials per method per noise level, five seeds × six scenarios). Online novelty recall was 1.0 at noise 0.0025/0.005/0.01, 0.60 at 0.02 and 0.20 at 0.04; false-positive rate stayed 0.0, affordance accuracy stayed 1.0, and pooled 95% interval coverage ranged 0.814–0.872. Under high measurement noise the model becomes conservative and misses true novelty.
- Next: estimate measurement noise from repeated residuals, separate aleatoric noise from model uncertainty, and calibrate novelty thresholds using training/validation data only. Then validate on independent mechanic families and held-out combinations before considering multi-step/neural modeling.


### Expanded Stage C noise sweep — Run #596

- Embodied Agent Run #596 (GitHub Actions ID 51785321230; head `4104d9a9ebc39f526ede31f644d43962474a10cdaf0fe5ed7e917c5656943e0e`) SUCCESS: 128 tests; compile, self-repair write guard and Gymnasium checker passed. All PPO/training/benchmark jobs SKIPPED.
- Five noise levels × six scenarios × five seeds = 30 trials per method per level; three methods compared under a three-interaction cap. Online novelty recall: 1.00, 1.00, 1.00, 0.60, 0.20 for noise std 0.0025, 0.005, 0.01, 0.02, 0.04; false-positive rate 0.0 at every level; affordance accuracy 1.0 at every level. MAE: 0.08078, 0.08228, 0.08528, 0.09378, 0.11025. Coverage: 0.857, 0.857, 0.857, 0.872, 0.814.
- Bayesian H1/H2 retained novelty recall 1.0 but false-positive rate rose to 1.0 at noise 0.04 because its fixed sigma/threshold were not retuned. Prior-only had zero novelty recall. This is a one-family synthetic robustness result, not generalization evidence.


### Section 342 — repeated-reading calibration and decomposed Stage C evaluator

- Isolated probe: 80 synthetic transition groups (40 per hidden H1/H2 variant), 12 independent sensor readings per single world action. Measurement std recovered 0.00504 at true noise 0.005 and 0.01997 at true noise 0.02; between-transition std stayed near 0.201–0.202. The separate noise-shift probe tracked measurement std from 0.005139 to 0.020121 when true noise changed 0.005 → 0.02.
- Added evaluator-only decomposed_online_transition, which estimates measurement and between-transition variance from repeated sensor readings and uses their sum for predictive uncertainty. It does not modify the production Stage C predictor.
- Matched comparison: six scenarios × five seeds, three-interaction cap, four predictors (prior-only, Bayesian H1/H2, current online, decomposed online), five matched noise levels. At noise 0.02, decomposed recall 1.0 vs current online 0.60; at 0.04, 0.80 vs 0.20. Both online variants retained zero false positives and zero false-stop interaction cost in this benchmark; decomposed intervals were narrower and MAE lower at the high-noise levels.
- The calibration probe's pooled/decomposed 95% intervals both covered 100% of held-out readings but were broad, so the probe establishes component recovery, not better interval sharpness. The decomposed predictor comparison remains synthetic, matched-noise and one-family evidence; no confidence/significance claim.
- Run #608 (ID 51794150395, commit 44fbbb4a8e5ba54804461ce856c9f31f78f4661de9c8bd3bd8f59ac76921bb3f) SUCCESS: 135 tests, compile checks, self-repair write guard and Gymnasium checker passed. All 111 other workflow jobs SKIPPED; no PPO/Reptile/MaskablePPO training, optimizer or checkpoint actions occurred.
- Next acceptance work: independent mechanic families and held-out combinations; train-noise/evaluation-noise shift for the predictor itself (0.005 → 0.02/0.04); paired seeds; per-family calibration, novelty precision/recall, false-stop cost and affordance metrics. Keep production predictor and checkpoints unchanged until these gates pass.
