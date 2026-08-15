# HANDOFF — Stage B executor for the vote-vs-ICM experiment

You are taking over a one-day experiment. Stage A (local, mock-backend) is
**done, tested, and pushed** on this branch
(`claude/icm-majority-vote-experiment-pc3d3a`). Your job is Stage B only:
execute the pipeline on Modal (serverless GPU) and push results back to this
branch. Read `README.md` and `modal_app.py` before running anything.

## Experiment in one paragraph

u-OPSD (arXiv:2608.06296) majority-votes 8 rollouts per math problem to build
pseudo-labels; problems under 50% consensus are discarded and wrong majorities
become wrong labels. Hypothesis: an ICM-style verifier (arXiv:2506.10139) —
True/False logprob scoring of claims with 8 labeled claims as context, a
one-True-per-problem consistency constraint, and one greedy improvement pass
initialized from the vote — recovers correct labels where the vote fails.
Deliverable: ONE stratified accuracy table (vote vs ICM vs gold, by consensus
band), no training. Kill-or-continue signal is the sub-50% band.

## State when you start

- Done: full pipeline + 47 passing tests (`make test`), mock end-to-end
  (`make smoke`), `modal_app.py`, `icm_uopsd/dataprep.py`. Nothing has ever
  run on Modal yet (a previous executor session died before doing anything;
  the `icm-uopsd-data` volume and the image may not even exist yet — first
  `modal run` creates them).
- Not done: real `data/problems.jsonl`, Modal smoke, full run, results.

## Step 0 — fail fast on network

`curl -sS -o /dev/null -w "%{http_code}" https://api.modal.com` must NOT be a
proxy 403/CONNECT failure, and `https://huggingface.co` must be reachable. If
either is blocked, commit `results/BLOCKED.md` (first line `STATUS: BLOCKED`)
saying exactly which host is blocked, push, and stop — do not try to work
around network policy.

## Steps (in order; push after every step — the owner polls this branch)

1. `pip install modal`, then `modal token set --token-id ... --token-secret ...`
   (the owner supplies the token in your instructions; NEVER commit it).
2. `modal run modal_app.py --stage data` → builds ~300 OpenThoughts math
   problems onto the volume. Then
   `modal volume get icm-uopsd-data problems.jsonl data/problems.jsonl`,
   commit + push.
3. `modal run modal_app.py --stage smoke` → 10-problem end-to-end on GPU.
   Commit full stdout artifacts: `results/smoke10/report.md`,
   `results/smoke10/projection.txt` (the "Projected full-run cost" block),
   and the stats JSONs from `runs/smoke10/` on the volume. Push immediately.
4. `modal run modal_app.py --stage full` → guardrail is built in: projection
   > $15 cuts to 200 problems; still > $15 aborts. If it aborts, commit
   `results/BLOCKED.md` with the projection numbers and stop.
5. Retrieve `runs/full/report.md`, `stats_*.json`, `labels.jsonl` into
   `results/full/` (do NOT commit `rollouts.jsonl` — it stays on the volume).
   Write `results/NOTES.md`, first line `STATUS: DONE`: wall-clock and $ per
   stage (L40S $1.95/hr, A10G $1.10/hr; GPU type is in the stats), fraction
   of invalid (un-boxed) rollouts, any vLLM warnings. Commit + push.

## Guardrails (owner's spec — binding)

- Total budget $30, target well under $15. Labeling cost reported separately
  (it's logprob-only and should be cheap).
- You MAY fix tooling with minimal committed diffs: pin versions in
  `requirements-gpu.txt`, adapt drifted Modal/vLLM API calls, fix imports,
  fix chat-template plumbing (e.g. `enable_thinking` kwarg handling for the
  installed transformers) if rollouts come back without `\boxed{}` answers.
- You MUST NOT change: the claim prompt template / demo format
  (`icm_uopsd/prompts.py`), the ICM objective or greedy pass
  (`icm_uopsd/icm.py`), rollout sampling params (temp 1.1, top-p 0.95,
  top-k 20, max 4096 tokens, n=8), the model (Qwen/Qwen3-4B, non-thinking),
  vote/stratification logic, or report metrics. If one of these seems to need
  changing to work at all, `results/BLOCKED.md` instead and stop.
- Push only to `claude/icm-majority-vote-experiment-pc3d3a`.

## Sanity checks on the smoke run (note results in NOTES.md)

- Most rollouts contain a parseable `\boxed{}` answer (near-100% invalid ⇒
  chat template broken — fixable tooling issue, see above).
- True/False margins are non-degenerate (not all identical values).
- Checkpoints resume: re-running a stage must not redo finished problems.

## Working style

Nobody watches this session live. Never use AskUserQuestion or plan mode.
Communicate only via commits to this branch. If stuck > ~30 min on one issue,
commit `results/BLOCKED.md` with the full error and stop.
