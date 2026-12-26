"""Flag Python in generated notes that cannot run. Reads the code only; never executes it."""
from __future__ import annotations

import ast
import builtins
import math
import operator
import re
import textwrap

FENCE = re.compile(r"^([ \t]*)```([\w+-]*)[ \t]*\n(.*?)^[ \t]*```[ \t]*$", re.M | re.S)

_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_SAFE_UNARY = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_eval_num(expr: str) -> float | None:
    """Safely evaluate a pure numeric expression using AST (no eval, no calls, no network)."""
    s = expr.strip()
    if not s or not re.fullmatch(r"[0-9+\-*/().\s]+", s):
        return None
    try:
        node = ast.parse(s, mode="eval").body
    except SyntaxError:
        return None

    def _walk(n: ast.AST) -> float:
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return float(n.value)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_UNARY:
            return _SAFE_UNARY[type(n.op)](_walk(n.operand))
        if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_BINOPS:
            return _SAFE_BINOPS[type(n.op)](_walk(n.left), _walk(n.right))
        raise ValueError("unsupported")

    try:
        val = _walk(node)
        return val if math.isfinite(val) else None
    except Exception:
        return None


def _tex_to_arith(s: str) -> str:
    """Normalize basic LaTeX multiplication/brackets to plain numeric arithmetic."""
    out = s.replace(r"\cdot", "*").replace(r"\times", "*").replace("×", "*").replace("·", "*")
    out = out.replace(r"\left", "").replace(r"\right", "")
    out = out.replace("{", "(").replace("}", ")").replace(",", "")
    return out.strip()


def _fmt_num(val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.6f}".rstrip("0").rstrip(".")


def verify_arithmetic(markdown: str) -> tuple[str, list[str]]:
    """Recompute chained numeric equations like `... = 141.6 + 12 + 20 - 80 + 80 = 163.6`.

    Returns (fixed_markdown, list_of_correction_notes).
    """
    fixes: list[str] = []

    # Match `<expr with operators> = <final number>` (works for both `= expr = num` chains and standalone `$10 + 5 = 20$`)
    pat = re.compile(
        r"([=$ \t]|^)([0-9+\-*/().\s\\a-zA-Z×·]+?)([ \t]*=[ \t]*)(-?\d+(?:\.\d+)?)(?![.\d]|[ \t]*(?:[+\-*/×·]|\\cdot|\\times))"
    )

    def _repl(m: re.Match[str]) -> str:
        prefix, expr_raw, eq_mid, claimed_raw = m.groups()
        # Only check pure numeric expressions containing at least one arithmetic operator
        expr_clean = _tex_to_arith(expr_raw)
        if not re.search(r"[+\-*/]", expr_clean):
            return m.group(0)
        computed = _safe_eval_num(expr_clean)
        if computed is None:
            return m.group(0)
        claimed = float(claimed_raw)
        if abs(computed - claimed) > max(0.01, abs(computed) * 1e-4):
            fixed = _fmt_num(computed)
            fixes.append(f"{expr_clean.strip()} = {claimed_raw} -> {fixed}")
            return f"{prefix}{expr_raw}{eq_mid}{fixed}"
        return m.group(0)

    # Apply repeatedly (handles chained `a*b + c*d = e + f = g`)
    out = markdown
    for _ in range(3):
        nxt = pat.sub(_repl, out)
        if nxt == out:
            break
        out = nxt
    return out, fixes


def _defined_names(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.alias):
            names.add((node.asname or node.name).split(".")[0])
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
    return names


def annotate_code(markdown: str) -> str:
    """Add a warning under Python blocks with syntax errors or calls to undefined functions."""
    blocks = []
    for match in FENCE.finditer(markdown):
        lang, code = match.group(2).lower(), textwrap.dedent(match.group(3))
        looks_python = not lang and re.search(r"^\s*(def |import |from \w+ import )", code, re.M)
        if lang not in ("python", "py") and not looks_python:
            continue
        # Treat code containing "..." as an abbreviated lecture excerpt, not a syntax error
        is_abbreviated = "..." in code
        try:
            blocks.append((match, ast.parse(code), None))
        except SyntaxError as exc:
            if is_abbreviated:
                blocks.append((match, None, None))
            else:
                blocks.append((match, None, f"syntax error on line {exc.lineno}"))

    trees = [tree for _, tree, _ in blocks if tree is not None]
    # Names defined in any block count, because notes often build on earlier examples.
    known = set(dir(builtins)).union(*(_defined_names(t) for t in trees))
    star_import = any(
        isinstance(n, ast.alias) and n.name == "*" for t in trees for n in ast.walk(t)
    )

    for match, tree, problem in reversed(blocks):
        if tree is not None and not star_import:
            missing = sorted({
                n.func.id for n in ast.walk(tree)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id not in known
            })
            if missing:
                problem = "calls " + ", ".join(f"`{m}`" for m in missing) + ", not defined in these notes"
        if problem:
            warning = f"\n\n{match.group(1)}> **Check this code:** {problem}."
            markdown = markdown[: match.end()] + warning + markdown[match.end():]
    return markdown
