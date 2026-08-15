"""LLMBackend interface with a deterministic MockBackend and a vLLM backend."""
from __future__ import annotations

import math
import re
from typing import Optional

from .extraction import answers_equal


class LLMBackend:
    def generate(self, prompts: list, sampling_params: dict) -> list:
        """Return a list (per prompt) of lists of n completion strings."""
        raise NotImplementedError

    def score_labels(self, contexts: list, claims: list) -> list:
        """Score claim continuations. contexts[i] is the few-shot demo string,
        claims[i] the claim block. Returns [{"True": logprob, "False": logprob}]."""
        raise NotImplementedError


class MockBackend(LLMBackend):
    """Deterministic fixture-driven backend for local dev (no GPU).

    fixture: problem_text -> {
        "rollouts": [8 completion strings],
        "verifier": {answer_string: p_true},
    }
    """

    def __init__(self, fixture: dict):
        self.fixture = fixture

    def _find_problem(self, text: str) -> Optional[str]:
        for problem in self.fixture:
            if problem in text:
                return problem
        return None

    def generate(self, prompts, sampling_params):
        out = []
        n = sampling_params.get("n", 8)
        for p in prompts:
            key = self._find_problem(p)
            if key is None:
                out.append(["I don't know."] * n)
            else:
                rollouts = self.fixture[key]["rollouts"]
                out.append(list(rollouts[:n]))
        return out

    def _p_true(self, problem: str, answer: str) -> float:
        fix = self.fixture.get(problem)
        if fix is None:
            return 0.1
        for key, p in fix["verifier"].items():
            if answers_equal(answer, key):
                return p
        return 0.1

    def score_labels(self, contexts, claims):
        results = []
        for claim in claims:
            m = re.search(
                r"Problem: (.*)\nClaimed answer: (.*)\nIs this correct\?", claim
            )
            if m is None:
                p = 0.1
            else:
                p = self._p_true(m.group(1), m.group(2))
            p = min(max(p, 1e-6), 1 - 1e-6)
            results.append({"True": math.log(p), "False": math.log(1 - p)})
        return results


class VLLMBackend(LLMBackend):
    """Qwen3-4B (non-thinking) via vLLM. Lazy import: only instantiate on GPU."""

    def __init__(self, model_id: str = "Qwen/Qwen3-4B", max_model_len: int = 8192):
        from vllm import LLM  # lazy: not importable on a laptop

        self.model_id = model_id
        self.llm = LLM(
            model=model_id,
            max_model_len=max_model_len,
            gpu_memory_utilization=0.90,
        )
        self.tokenizer = self.llm.get_tokenizer()
        self.true_id = self.tokenizer.encode("True", add_special_tokens=False)[0]
        self.false_id = self.tokenizer.encode("False", add_special_tokens=False)[0]

    def generate(self, prompts, sampling_params):
        from vllm import SamplingParams

        sp = SamplingParams(
            n=sampling_params.get("n", 8),
            temperature=sampling_params.get("temperature", 1.1),
            top_p=sampling_params.get("top_p", 0.95),
            top_k=sampling_params.get("top_k", 20),
            max_tokens=sampling_params.get("max_tokens", 4096),
            seed=sampling_params.get("seed"),
        )
        templated = [
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for p in prompts
        ]
        outs = self.llm.generate(templated, sp)
        return [[o.text for o in out.outputs] for out in outs]

    def score_labels(self, contexts, claims):
        from vllm import SamplingParams

        FLOOR = -15.0
        sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20)
        prompts = [ctx + claim + "\n" for ctx, claim in zip(contexts, claims)]
        outs = self.llm.generate(prompts, sp)
        results = []
        for out in outs:
            lps = out.outputs[0].logprobs[0] if out.outputs[0].logprobs else {}
            lp_true = lps[self.true_id].logprob if self.true_id in lps else FLOOR
            lp_false = lps[self.false_id].logprob if self.false_id in lps else FLOOR
            results.append({"True": float(lp_true), "False": float(lp_false)})
        return results
