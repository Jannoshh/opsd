"""Prompt templates. Do not change without checking with the experiment owner."""

ROLLOUT_PROMPT = (
    "Solve the following math problem. Show your reasoning briefly and put "
    "your final answer in \\boxed{{}}.\n\n{problem}"
)

CLAIM_TEMPLATE = "Problem: {problem}\nClaimed answer: {answer}\nIs this correct? (True/False)"


def demo_block(problem: str, answer: str, label: bool) -> str:
    return (
        CLAIM_TEMPLATE.format(problem=problem, answer=answer)
        + "\n"
        + ("True" if label else "False")
        + "\n\n"
    )
