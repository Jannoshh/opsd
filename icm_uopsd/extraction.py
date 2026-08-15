"""Boxed-answer extraction and sympy-based canonicalization/equivalence."""
from __future__ import annotations

import re
import signal
from typing import Optional


class _Timeout(Exception):
    pass


def _with_timeout(fn, seconds: float = 2.0, default=None):
    """Run fn() under a SIGALRM timeout (main thread only; otherwise no timeout)."""

    def _handler(signum, frame):
        raise _Timeout()

    try:
        old = signal.signal(signal.SIGALRM, _handler)
    except ValueError:  # not in main thread
        try:
            return fn()
        except Exception:
            return default
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return fn()
    except Exception:
        return default
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def extract_boxed(text: str) -> Optional[str]:
    """Return the contents of the last \\boxed{...} in text, or None."""
    if not text:
        return None
    idx = text.rfind("\\boxed")
    if idx == -1:
        return None
    i = idx + len("\\boxed")
    while i < len(text) and text[i] in " \t":
        i += 1
    if i >= len(text):
        return None
    if text[i] != "{":
        # \boxed5 or \boxed\pi style
        m = re.match(r"\\[a-zA-Z]+|[^\s$\\}]+", text[i:])
        return m.group(0) if m else None
    depth = 0
    start = i + 1
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[start:j]
    return None  # unbalanced braces


def normalize_answer(s: Optional[str]) -> str:
    """String-level normalization of a latex answer."""
    if s is None:
        return ""
    s = s.strip().strip("$").strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\,", " ").replace("\\;", " ").replace("\\:", " ")
    s = re.sub(r"\\(?:text|mbox|textrm|mathrm)\s*\{[^{}]*\}", "", s)
    s = s.replace("\\%", "").replace("%", "")
    s = s.replace("\\$", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\^\{?\\circ\}?", "", s)
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)  # thousands separators
    s = re.sub(r"\s+", " ", s).strip()
    while s.endswith("."):
        s = s[:-1].strip()
    return s


def _read_arg(s: str, i: int):
    """Read one latex argument starting at s[i]: a {...} group, a \\command, or a single char."""
    while i < len(s) and s[i] in " \t":
        i += 1
    if i >= len(s):
        return None, i
    if s[i] == "{":
        depth = 0
        for j in range(i, len(s)):
            if s[j] == "{":
                depth += 1
            elif s[j] == "}":
                depth -= 1
                if depth == 0:
                    return s[i + 1 : j], j + 1
        return None, len(s)
    if s[i] == "\\":
        m = re.match(r"\\[a-zA-Z]+", s[i:])
        if m:
            return m.group(0), i + m.end()
        return s[i : i + 2], i + 2
    return s[i], i + 1


def _expand_frac_sqrt(s: str) -> str:
    for _ in range(50):  # bounded loop; handles nesting by rescanning
        mf = re.search(r"\\frac", s)
        ms = re.search(r"\\sqrt", s)
        if mf is None and ms is None:
            break
        if mf is not None and (ms is None or mf.start() < ms.start()):
            a, i = _read_arg(s, mf.end())
            b, j = _read_arg(s, i)
            if a is None or b is None:
                s = s[: mf.start()] + s[mf.end() :]
                continue
            s = s[: mf.start()] + f"(({a})/({b}))" + s[j:]
        else:
            i = ms.end()
            n = None
            while i < len(s) and s[i] in " \t":
                i += 1
            if i < len(s) and s[i] == "[":
                j = s.find("]", i)
                if j != -1:
                    n = s[i + 1 : j]
                    i = j + 1
            a, j = _read_arg(s, i)
            if a is None:
                s = s[: ms.start()] + s[ms.end() :]
                continue
            if n:
                s = s[: ms.start()] + f"(({a})**(1/({n})))" + s[j:]
            else:
                s = s[: ms.start()] + f"(sqrt({a}))" + s[j:]
    return s


def latex_to_expr_str(s: str) -> str:
    """Best-effort conversion of normalized latex to a sympy-parseable string."""
    s = _expand_frac_sqrt(s)
    s = s.replace("\\pi", " pi ").replace("\\infty", " oo ")
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = re.sub(r"\\(sin|cos|tan|log|exp|sqrt)", r" \1", s)
    s = s.replace("\\ln", " log")
    s = s.replace("^", "**")
    s = s.replace("{", "(").replace("}", ")")
    s = re.sub(r"\\[a-zA-Z]+", " ", s)  # drop any remaining commands
    s = s.replace("\\", "")
    return s.strip()


def try_parse(norm: str):
    """Parse a normalized answer into a sympy expression, or None."""
    import sympy
    from sympy.parsing.sympy_parser import (
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )

    expr_str = latex_to_expr_str(norm)
    if not expr_str:
        return None

    def _parse():
        return parse_expr(
            expr_str,
            transformations=standard_transformations + (implicit_multiplication_application,),
            evaluate=True,
        )

    return _with_timeout(_parse, seconds=2.0, default=None)


def _split_top_level(s: str) -> list:
    parts, depth, cur = [], 0, []
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def _is_tuple_like(s: str) -> bool:
    return len(s) >= 2 and s[0] == "(" and s[-1] == ")" and "," in _strip_outer(s)


def _strip_outer(s: str) -> str:
    depth = 0
    for i, ch in enumerate(s[1:-1], start=1):
        if ch in "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return s  # outer parens don't wrap the whole string
    return s[1:-1]


def answers_equal(a: Optional[str], b: Optional[str], timeout: float = 2.0) -> bool:
    """Semantic equality of two latex answers (sympy equivalence with fallback)."""
    na, nb = normalize_answer(a), normalize_answer(b)
    if not na or not nb:
        return False
    if na == nb or na.lower() == nb.lower():
        return True
    if _is_tuple_like(na) and _is_tuple_like(nb):
        pa = _split_top_level(_strip_outer(na))
        pb = _split_top_level(_strip_outer(nb))
        if len(pa) != len(pb):
            return False
        return all(answers_equal(x, y, timeout) for x, y in zip(pa, pb))
    ea, eb = try_parse(na), try_parse(nb)
    if ea is None or eb is None:
        return False

    def _check():
        import sympy

        diff = ea - eb
        if not diff.free_symbols:
            v = complex(sympy.N(diff, 15))
            return abs(v) < 1e-9
        r = sympy.simplify(diff)
        return r == 0 or r.equals(0) is True

    return bool(_with_timeout(_check, seconds=timeout, default=False))


def canonical_groups(raw_answers: list):
    """Group a list of raw answers (str or None) into equivalence classes.

    Returns (assign, reps): assign[i] is the group index for rollout i (None if
    invalid); reps[g] is the representative raw string for group g.
    """
    reps: list = []
    assign: list = []
    for a in raw_answers:
        if a is None or normalize_answer(a) == "":
            assign.append(None)
            continue
        for gi, r in enumerate(reps):
            if answers_equal(a, r):
                assign.append(gi)
                break
        else:
            reps.append(a)
            assign.append(len(reps) - 1)
    return assign, reps
