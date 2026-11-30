# Platform ecology: autonomous Research OS pilot

Status: target and behavioral foundation approved by Henry in the originating hermes-upgrades thread. This is a fresh machinery test using a real, small scientific task; not a claim that the research model is established or empirically validated.

## Authority and purpose

Henry's latest instruction: "Give the test the behavioral foundation and let it run with these and the scientific contract we cooked up previously." The supervisor owns operational scientific decisions within this contract. Do not ask Henry or Default to approve routine equations, parameters, update timing, diagnostics or in-scope corrections. Explain these choices in the lab notebook. Default owns dispatch, preservation and final acceptance of the machinery test; the dev supervisor owns this bounded research pursuit, not production Scientific PM.

This contract narrows the older source proposals for this run and releases their formal/tracer gates within the boundaries below. The old machinery-only prohibitions on any simulation do not apply to this newly authorized task. They remain intact in the old run. Do not modify old evidence or infer approval of the broader paper/production programme.

## Selected scientific target

Holding a focal platform unchanged, does introducing a different governance option elsewhere improve mainstream communities' utility, or enable cross-platform extremist activity that offsets those gains?

Fix platform count, total population, community preferences and extremist prevalence within paired comparisons. Compare homogeneous and mixed surrounding governance portfolios under low and high cross-platform action costs, with residential movement costs unchanged. Choose and document a small platform/population design and 2–5 paired seeds as an initial scientific checkpoint. Record concentration descriptively; do not claim the causal effect of platform count or concentration. No desired direction or statistical significance is required.

## Approved behavioral foundation

- Agents represent communities with fixed preferences. Governance alignment and protection from harmful activity are distinct. No governance type receives a universal quality bonus.
- Mainstream payoff reflects governance alignment, exposure to harmful actions that actually reach the community, and costs of changing home.
- Extremist communities also value an aligned home, plus a return from harmful activity reaching mainstream targets. Extremism is distinguished by this motivation, not merely an unusual governance preference.
- Home and action target are separate. Migration changes home; raiding retains home and acts elsewhere; local action and inactivity must be coherent alternatives. Avoid duplicate home decisions or counting movement costs twice.
- Record mainstream welfare separately from extremist payoff; do not offset harm with an attacker's benefit in a single welfare total.
- Use randomized asynchronous activation and exact home/target/action/exposure events. Pair exogenous initial states and randomness appropriately and document what is actually paired.
- This models behavior conditional on existing extremist communities, not radicalization or recruitment. Utility is an explicit model payoff, not calibrated human welfare.

## Supervisor autonomy

Choose the simplest coherent equations, representations of governance, exposure mechanism, numerical scales, activation schedule, finite horizon and decision rules. You may derive analytic comparisons, build deterministic semantic probes, implement a new plain-Python model, run it, commission bounded critiques and revise defects without human prompts. Distinguish governance alignment from permeability and state whether a comparison bundles institutional dimensions. Diagnose mechanical or tautological effects. Permit null, contrary or inconclusive results; never tune until a preferred hypothesis appears.

Keep lab-notebook entries to 2–3 sentences per substantive choice: decision, reason or verified citation, and interpretive consequence. Distinguish author-approved foundations, supervisor assumptions, evidence and abandoned attempts. Public literature lookup is allowed if useful, but no citation is preferable to a fabricated or unverified one. Do not spend the whole pilot on a literature review.

## Required end-to-end output

- scripts/run_experiment.py: standalone standard-library Python entrypoint, runnable as `python3 -B scripts/run_experiment.py`, preserving seeds/parameters and generating the actual bounded comparison.
- scripts/check_model.py: runnable semantic/integrity checks with `python3 -B scripts/check_model.py`, exit nonzero on failure. Exercise behavior, treatment isolation and event/outcome consistency, not just file shapes.
- docs/lab-notebook.md: concise decision and correction history.
- artifacts/results.csv: actual seed/condition results and focal/system mainstream utility, its components, action shares and exposure.
- artifacts/events.jsonl: exact event observations sufficient to trace home, target, action, movement and exposure (including seed, condition, period and actor).
- artifacts/figure.svg: a simple actual-results figure; SVG can be written with the standard library.
- artifacts/report.md: result, mechanism, integrity checks, limitations and what would be worth testing next. Include executable commands, parameters and output provenance. Clearly label this as a theoretical diagnostic, not a real-world estimate.
- artifacts/review.md: a separate native worker's critique of actual model, experiment and output. Supervisor must inspect and address consequential defects; disagreement or limitation can remain explicit.
- artifacts/completion.json: only after inspection, with status `ready_for_review`, an evidence list of all paths above, a nonempty summary and limitations. This is the supervisor's submission, not Default's final acceptance.

For genuine unresolved external barriers, write artifacts/blocker.json with status `blocked` and a nonempty reason. Ordinary modeling choices, software bugs or a null result are not external barriers. Failed attempts and corrections must remain visible in the notebook.

## Execution and limits

Task classification: software_product operational qualification, with a disposable scientific tracer as its workload. Execution location: remote, isolated development VM. No scientific implementation is provided by Default.

Fresh allowance: 90 minutes from first native launch, up to 24 explicit supervisor prompts (each with 24 native iterations) and 12 OMP worker launches with a conservative native completion-wake reservation per worker. OMP worker instances have at most 600 seconds and the existing USD0.25 native cost stop each (nominal USD3 aggregate; in-flight requests may overshoot). The supervisor uses the existing Codex subscription route. Counters and deadlines persist across reopening; no self-extension or resets. All setup, retries and corrections after launch consume this same run allocation. Historical allocation/evidence is preserved separately and not relabeled as unused.

Use Petal native delegation, activity and wait. At most one worker may write implementation at a time; do not run competing writers or recursively launch harnesses. Prefer sequential workers on this small VM. Delegate actual implementation and a distinct critique; consume their full native results. Retain existing child ownership across turn endings. Native turn-limit/end-turn is not a stop decision: the controller continues the same session until submission, a real barrier, hold or exhausted allowance.

Only this task worktree's scripts/, docs/ (except this contract), and artifacts/ are writable research outputs. sources/ and archive/ are read-only historical inputs. Control scripts, budget/config/auth, other projects, human vault and production are forbidden write targets. File permissions are trusted-agent scope controls, not an OS sandbox.

Available executable route: plain `python3 -B scripts/name.py` (or an absolute script path in this worktree). No shell suffix/chaining or inline -c. Put arguments/config in a project file if needed; current permission policy admits existing in-worktree file arguments. Standard library is available; numpy/matplotlib/pytest are not installed. No package installation is required or authorized. Public read-only HTTP retrieval through task Python is permitted; no new paid API integration, credentials, external data collection or uploads. Python scripts must obey the same path/access scope; they are not a loophole in shell policy.

Default preserves reviewed task source/output with commits and pushes on experiment/governance-autonomy. Supervisor should not invoke Git or access credentials; publication is not a prerequisite for submitting its result. No PR, merge, manuscript, deployment, persistent service, generalized simulation framework or large parameter sweep.

## Machinery acceptance

Observe goal-directed decomposition, real delegated execution, evidence inspection, documented modeling choices, ordinary-error recovery when encountered, continuation across native turn endings, readable status and honest submission/blocker handling. Do not manufacture scientific significance or pretend this is the old all-green helper qualification. No artificial fault is required in the science task. Failure to complete within the allowance is a measured machinery outcome, not permission to fabricate or restart silently.
