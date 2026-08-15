# Vote vs ICM-lite pseudo-labels (one-day experiment)

Does an ICM-style verifier (mutual predictability + one-True-per-problem
constraint, arXiv:2506.10139) beat u-OPSD-style majority voting
(arXiv:2608.06296) as a pseudo-labeler for math self-distillation — especially
on problems where the 8-rollout vote falls under 50% consensus?

Output: one stratified accuracy table (`report.md`) comparing vote vs ICM
labels against gold, by consensus band. No training.

## Layout

- `icm_uopsd/` — library: `backends` (LLMBackend / MockBackend / VLLMBackend),
  `extraction` (boxed + sympy canonicalization), `vote`, `icm` (ICM-lite),
  `report`, `pipeline` (stage functions), `mockdata` (local fixture),
  `dataprep` (OpenThoughts download)
- `run.py` — local CLI: `--stage {rollout,label,report,all} --backend {mock,vllm}`
- `modal_app.py` — serverless GPU execution (Qwen3-4B on L40S, A10G fallback)
- `scripts/prepare_data.py` — build `data/problems.jsonl` (~300 problems)

## Stage A: local, no GPU

```bash
pip install -r requirements.txt
make test    # unit tests (extraction, vote, ICM constraint, stratification)
make smoke   # mock end-to-end -> runs/smoke/report.md
```

The mock fixture (33 synthetic problems) covers every report row: unanimous
right/wrong, 5/8 majorities both ways, sub-0.5 splits, ties, all-invalid —
with verifier beliefs tuned so ICM recovers some but not all vote failures.

## Stage B: Modal

```bash
modal token set --token-id ... --token-secret ...
modal run modal_app.py --stage data    # problems.jsonl -> volume (CPU, ~min)
modal run modal_app.py --stage smoke   # --limit 10 end-to-end + cost projection
modal run modal_app.py --stage full    # guardrailed: aborts if projection > $15 even at 200 problems
```

Checkpoints (`rollouts.jsonl`, `labels.jsonl`, stats) live on the
`icm-uopsd-data` volume; crashed or re-run stages resume per problem. The GPU
container idles out after 60 s (`scaledown_window`), and Qwen3-4B weights are
baked into the image at build time so cold starts don't re-download.

Retrieve artifacts:

```bash
modal volume get icm-uopsd-data runs/full/report.md report.md
modal volume get icm-uopsd-data runs/full/rollouts.jsonl rollouts.jsonl
modal volume get icm-uopsd-data problems.jsonl data/problems.jsonl
```

## Method notes

- Vote: plurality over sympy-canonicalized `\boxed{}` answers, invalid rollouts
  count in the denominator (c(x) = agreeing/8), seeded tie-break, no label
  under c(x) < 0.5.
- ICM-lite: one claim per distinct answer per problem
  (`Problem: ...\nClaimed answer: ...\nIs this correct? (True/False)`), scored
  by True/False logprobs with 8 other labeled claims as few-shot context
  (balanced True/False when possible). Labels initialized from the vote;
  one greedy improvement pass = per-problem argmax over {all-False, exactly
  one True}, which enforces the consistency constraint by construction
  (promotion demotes the incumbent). Per-claim margins are recorded.
- Report: accuracy/coverage stratified by consensus band
  {1.0, [0.75,1), [0.5,0.75), (0,0.5), none}, plus sub-0.5 recoveries,
  wrong majorities flipped correct, correct majorities broken, and
  forward-pass/wall-clock cost per stage.
