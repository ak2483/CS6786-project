# Cost-aware multi-fidelity active learning for binary oxide potentials

Working outline for team discussion. This is a research plan, not submission-ready proposal prose. Numerical settings below are starting points to validate in a pilot.

## 1. Project direction

- **Goal:** Demonstrate a probabilistic acquisition method that chooses both an atomic configuration and its labeling fidelity to improve target-fidelity prediction under a fixed budget.
- **Application:** Energy and force prediction for a selected set of binary oxides in MatPES.
- **Fidelities:** PBE as the cheaper source; r²SCAN as the target reference method.
- **Primary contribution:** Evaluate whether accounting for cross-fidelity information improves acquisition efficiency over single-fidelity and simpler multi-fidelity policies.
- **Scope:** Use existing labels in a retrospective, pool-based active-learning experiment. New DFT calculations and molecular dynamics are optional extensions.
- **Reason for changing systems:** The course emphasizes demonstrating ML methodology. A pooled oxide benchmark provides more acquisition opportunities than the small pure-carbon subset without requiring an amorphous-carbon data-generation campaign.

## 2. Research question and hypotheses

**Question:** Can expected reduction in r²SCAN predictive uncertainty per unit labeling cost guide more effective queries than uncertainty sampling alone?

- H1: Adaptive fidelity selection reaches a given held-out r²SCAN error at lower assumed labeling cost than r²SCAN-only acquisition.
- H2: Accounting for cross-fidelity information improves on selecting the most uncertain prediction divided by its fidelity cost.
- H3: The advantage depends on the assumed cost ratio and how informative PBE labels are about the target predictions.
- Negative results remain informative: identify when cheap labels provide insufficient benefit, or when uncertainty estimates fail to guide useful queries.

## 3. Dataset and subset definition

### Sources

- [MatPES project and original distribution](https://github.com/materialyzeai/matpes).
- [ColabFit MatPES-PBE-2025.2](https://huggingface.co/datasets/colabfit/MatPES-PBE-2025.2).
- [ColabFit MatPES-R2SCAN-2025.2](https://huggingface.co/datasets/colabfit/MatPES-R2SCAN-2025.2).

### Exact chemical selection

Retain structures containing oxygen and exactly one other element from:

`Li, Na, K, Mg, Ca, Al, Si, Ti, Zr, Hf, Zn, Ga, In, Sn, Ge`.

- This defines 15 chemical systems, including all available stoichiometries within each system; it does not restrict the data to 15 formulas.
- Preliminary audit of the linked ColabFit 2025.2 copies found **2,496 distinct structures** with matched PBE/r²SCAN records in this selection.
- Audit procedure: remove the dataset-specific prefix from each record's source name; match on the remaining source identifier and `structure_hash`; restrict to the chemical selection; count distinct structure hashes.
- Treat this as a preliminary data audit, not a validated train/test sample count. Freeze dataset revisions and reproduce the count before training.

### Required preprocessing

- Check matching cell, species, atom ordering, and coordinates before combining force labels across fidelities.
- Check label completeness, units, duplicates, and numerical outliers. Apply any exclusion rule consistently and report its effect.
- Recover parent material/trajectory identifiers from original MatPES provenance where needed; the ColabFit source identifier alone may require mapping.
- Report structures, parent groups, formulas, atom counts, and label-difference distributions by chemical system.
- Estimate energy offsets or normalization parameters using training data only, separately by fidelity where appropriate. Preserve physically consistent total energies for force differentiation.

## 4. Experimental setting and splits

- Begin with an approximately **70/15/15 acquisition-pool/validation/test split**, adjusted to respect parent groups.
- Keep all configurations from a parent material or trajectory together. Also keep both fidelities of a structure in the same split.
- Aim for chemical-system coverage in each split where group counts permit. Document systems with insufficient independent groups.
- Use validation labels for model selection and uncertainty calibration only. Keep test labels inaccessible to acquisition and tuning.
- Acquisition reference configurations must come from the acquisition pool, not the validation or test set.
- Whole-chemical-system holdout is an optional generalization experiment, separate from the main acquisition comparison.

## 5. Predictive model

- Use a small E(3)-equivariant architecture with a shared backbone and two fidelity-specific energy readout heads.
- For configuration \(R\), fidelity \(s\), and atomic features \(z_i\):

\[
E_s(R)=\sum_i h_s(z_i(R)),\qquad F_s(R)=-\nabla_R E_s(R).
\]

- Train on the energy and force labels currently revealed at each fidelity. Missing labels contribute no loss.
- Normalize energy and force loss terms so that atom count and units do not accidentally determine their relative importance.
- Use a small ensemble, initially three independently initialized members, to estimate predictive uncertainty and cross-fidelity covariance. Check sensitivity to ensemble size if affordable.
- Train from scratch for the main experiment. Any alternative pretrained checkpoint requires a training-data audit to exclude exposure to hidden labels or held-out structures.
- Keep architecture, training rules, and update schedules consistent across acquisition policies. Record training cost separately from assumed labeling cost.

## 6. Proposed acquisition method

### Desired objective

For an unobserved configuration–fidelity pair \((R,s)\), select according to

\[
a(R,s)=\frac{\mathbb{E}[\text{reduction in target-fidelity predictive uncertainty after observing }y_s(R)]}{c_s}.
\]

- The target is uncertainty in **r²SCAN predictions**, even when the prospective query is PBE.
- A query returns the configuration's energy and all force components at the selected fidelity.
- Score only labels that have not already been revealed. A later r²SCAN query may upgrade a configuration previously labeled at PBE.

### Practical estimator to investigate

- Use ensemble predictions to estimate covariance between prospective observations and target predictions on a fixed reference subset of acquisition-pool configurations.
- Approximate uncertainty reduction with a Gaussian conditioning calculation, with regularization for the small ensemble covariance.
- Start with a scalar energy-based acquisition score to validate the loop; compare it with a compact force-aware score if feasible. Energy-only selection must be evaluated against force error as well as energy error.
- Treat this estimator as a modeling approximation requiring validation. Ensemble disagreement does not automatically measure calibrated uncertainty or expected model improvement after retraining.
- For batches, use sequential covariance updates or a simple diversity constraint to limit redundant selections. Include its effect in the ablation if material.
- Freeze acquisition hyperparameters after the pilot, before the main comparison.

## 7. Retrospective active-learning loop

1. Reveal an initial paired seed set, tentatively 100 structures, sampled across chemical systems and available parent groups.
2. Train the ensemble on the revealed labels.
3. Score eligible configuration–fidelity pairs and select a batch, tentatively 25 queries.
4. Reveal only the selected labels from the stored dataset and add their assumed costs to the budget.
5. Update the models and evaluate at fixed budget checkpoints.
6. Repeat until reaching the budget or exhausting eligible queries.

- Use the same split and initial seed set for all policies in a matched repetition.
- Give all policies the same initial paired labels and charge the same seed cost. “r²SCAN-only” then refers to subsequent acquisition decisions.
- Repeat with at least three seed sets initially; expand to five if training cost permits.
- Use a common budget grid and avoid comparing policies solely at equal numbers of queried configurations.

## 8. Cost model

- Set \(c_{\mathrm{PBE}}=1\) and test \(c_{\mathrm{r^2SCAN}}\in\{2,5,10\}\).
- These are assumed cost scenarios, not measured timing ratios. A fixed cost per fidelity is the initial simplification; it ignores structure-dependent runtime.
- Charge separately for each newly revealed fidelity label, including both labels when obtaining a new pair.
- Report results as accuracy versus **assumed labeling cost**. Do not claim measured DFT runtime savings without timing evidence.
- Report model-training and acquisition overhead separately, since an expensive acquisition procedure could reduce practical benefit.

## 9. Baselines and ablations

| Policy | Purpose |
| --- | --- |
| r²SCAN-only uncertainty sampling | Tests whether additional cheap queries improve budget efficiency |
| Random configuration and fidelity selection | Separates adaptive selection from access to multiple fidelities |
| Per-fidelity uncertainty divided by cost | Tests whether cross-fidelity information adds value beyond a simple heuristic |
| Proposed target-uncertainty-reduction policy | Main method |

- Use the same dual-head model where possible to isolate acquisition policy effects.
- Specify random fidelity allocation before the main experiment; a cost-ratio-dependent fixed allocation is a useful additional baseline.
- Optional: full-label training as a reference for attainable error, with its larger label budget stated explicitly.
- Priority ablations: cross-fidelity covariance versus its omission; labeling cost ratio; energy-only versus force-aware acquisition.

## 10. Evaluation and expected figures

- **Primary:** r²SCAN energy MAE in meV/atom and force-component MAE in eV/Å versus cumulative labeling cost.
- **Budget efficiency:** Cost to reach a prespecified error threshold, if reached; otherwise compare errors at common budgets.
- **Uncertainty quality:** Relationship between disagreement and actual error; predictive interval coverage and width if a calibrated interval model is used.
- **Acquisition behavior:** Fraction of budget spent on each fidelity, upgrades from PBE to r²SCAN, and allocation across chemical systems.
- **Robustness:** Aggregate and per-system errors; both structure-weighted and chemical-system-balanced summaries.
- Plot variability across matched acquisition repetitions. Avoid treating correlated force components as independent experimental repetitions.

## 11. Literature positioning

- Joint multi-fidelity equivariant potentials already exist: [Data-Efficient Multifidelity Training](https://doi.org/10.1021/jacs.4c14455).
- Multi-headed training and fine-tuning are established alternatives: [Understanding multi-fidelity training](https://arxiv.org/abs/2506.14963).
- Fidelity embeddings already support PBE/r²SCAN joint learning: [Trainable data embeddings](https://doi.org/10.1088/2632-2153/ae0d41).
- Cost-aware information acquisition motivates the policy: [MUMBO](https://arxiv.org/abs/2006.12093) and [Multi-Fidelity Active Learning with GFlowNets](https://arxiv.org/abs/2306.11715). Their optimization objectives differ from learning an entire potential-energy surface.
- Multi-fidelity active learning across DFT methods has precedent: [PANIP](https://arxiv.org/abs/2601.11628). Remove the preproposal's broad claim that it has not been applied to DFT levels.
- Proposed contribution: a controlled evaluation of adaptive fidelity routing for energy/force prediction using a target-oriented uncertainty-reduction approximation. Establish the precise novelty claim after checking closely related acquisition methods.

## 12. Work allocation and milestones

| Stage | Deliverable | Suggested owner |
| --- | --- | --- |
| Data audit | Frozen subset, matched labels, provenance groups, split manifest | Data/benchmark lead |
| Model pilot | Dual-head model, ensemble, reproducible training and evaluation | Model lead |
| Acquisition pilot | Cost accounting, baseline policies, proposed estimator | Methods lead |
| Main study | Matched repeated runs, budget curves, ablations | Shared |
| Interpretation | Failure cases, uncertainty analysis, limitations | Shared |

- For a two-person team, combine data and model responsibilities; share the final experiments.
- Before the proposal: agree on the subset, acquisition approximation, baselines, and fallback.
- First implementation milestone: complete one end-to-end run on a smaller subset before launching repeated experiments.
- Minimum viable study: selected oxides, existing labels, one architecture, three acquisition repetitions, and cost-ratio sensitivity.
- Extensions: more repetitions, force-aware selection, whole-system holdout, or the larger binary-oxide pool.

## 13. Decisions for the team

- Confirm that independent parent groups provide enough coverage for the proposed splits.
- Choose architecture and ensemble size based on available GPU time.
- Decide whether the first proposed acquisition estimator targets energy uncertainty alone or includes force information immediately.
- Agree on the main error metric and budget range before examining test performance.
- If the covariance estimator is unstable, retain the benchmark and test a simpler, explicitly heuristic routing policy as the fallback.
- Team members should write submission prose in their own words and follow the course's AI-use disclosure requirements.
