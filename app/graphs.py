"""Turn model-proposed graph specs into plot blocks that the app can actually draw."""
from __future__ import annotations

import ast
import json
import math
import re

FUNCS = {n: getattr(math, n) for n in
         ("sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh",
          "exp", "log", "log10", "sqrt", "floor", "ceil", "pow")}
FUNCS.update(ln=math.log, abs=abs, min=min, max=max)
CONSTS = {"pi": math.pi, "PI": math.pi, "e": math.e}
OPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "**"}


def _to_js(node: ast.AST, variables: set[str]) -> str:
    """Rewrite with explicit brackets (JavaScript rejects `-x**2`). Raises on anything unusual."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return repr(node.value)
    if isinstance(node, ast.Name) and (node.id in variables or node.id in CONSTS):
        return node.id
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return f"({_to_js(node.left, variables)}{OPS[type(node.op)]}{_to_js(node.right, variables)})"
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        sign = "-" if isinstance(node.op, ast.USub) else "+"
        return f"({sign}{_to_js(node.operand, variables)})"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCS and not node.keywords:
        return f"{node.func.id}({','.join(_to_js(a, variables) for a in node.args)})"
    raise ValueError("unsupported expression")


def _check_expr(expr: str, xs: list[float], ys: list[float] | None) -> str:
    variables = {"x", "y"} if ys else {"x"}
    js = _to_js(ast.parse(str(expr).replace("^", "**").strip(), mode="eval").body, variables)
    code = compile(js, "<graph>", "eval")
    values = []
    for x in xs:
        for y in ys or [0.0]:
            try:
                v = eval(code, {"__builtins__": {}}, {**FUNCS, **CONSTS, "x": x, "y": y})
                if isinstance(v, (int, float)) and math.isfinite(v):
                    values.append(v)
            except (ArithmeticError, ValueError):
                pass
    if len(values) < 0.6 * len(xs) * len(ys or [0]) or max(values) - min(values) < 1e-9:
        raise ValueError("graph would be empty or flat")
    return js


def _axis(raw, default=(-5.0, 5.0)) -> list[float]:
    low, high = (float(v) for v in (raw or default))
    if not (math.isfinite(low) and math.isfinite(high) and low < high):
        raise ValueError("bad range")
    return [low, high]


def _samples(axis: list[float], n: int = 21) -> list[float]:
    # Force floats so huge powers overflow quickly instead of building giant integers.
    return [axis[0] + (axis[1] - axis[0]) * i / (n - 1) for i in range(n)]


def build_spec(raw: dict) -> dict:
    """Validate one proposed graph and return the spec the renderer expects."""
    kind = "3d" if raw.get("type") == "3d" else "2d"
    spec = {"type": kind, "title": str(raw.get("title") or "Graph"), "x": _axis(raw.get("x")),
            "xlabel": str(raw.get("xlabel") or "x"), "ylabel": str(raw.get("ylabel") or "y")}
    if kind == "3d":
        spec["y"] = _axis(raw.get("y"))
        spec["zlabel"] = str(raw.get("zlabel") or "z")
        spec["expr"] = _check_expr(raw.get("expr"), _samples(spec["x"]), _samples(spec["y"]))
    else:
        curves = raw.get("curves") or [{"expr": raw.get("expr")}]
        spec["curves"] = [
            {"label": str(c.get("label") or c.get("expr")),
             "expr": _check_expr(c.get("expr"), _samples(spec["x"]), None)}
            for c in curves[:4]
        ]
    return spec


def insert_graphs(notes: str, reply: str, limit: int = 2, log_out: list[str] | None = None) -> str:
    """Put each valid graph at the end of the section it names; skip everything else."""
    try:
        proposals = json.loads(reply).get("graphs", [])
        sections = re.split(r"(?m)^(?=#{2,3} )", notes)
    except (ValueError, AttributeError) as exc:
        if log_out is not None:
            log_out.append(f"invalid graph JSON reply: {exc}")
        return notes
    if not isinstance(proposals, list) or not proposals:
        if log_out is not None:
            log_out.append("model returned 0 graph proposals for this lecture")
        return notes
    added = 0
    for raw in proposals:
        if added >= limit:
            if log_out is not None:
                log_out.append(f"skipped extra proposal '{raw.get('title')}' (limit={limit})")
            break
        try:
            wanted = str(raw["heading"]).lstrip("# ").strip().lower()
            index = next(i for i, s in enumerate(sections)
                         if s.startswith("##") and s.split("\n", 1)[0].lstrip("# ").strip().lower() == wanted)
            block = "```plot\n" + json.dumps(build_spec(raw)) + "\n```"
            caption = str(raw.get("caption") or "").strip()
            if caption:
                block += f"\n\n*{caption}*"
            sections[index] = f"{sections[index].rstrip()}\n\n{block}\n\n"
            added += 1
            if log_out is not None:
                log_out.append(f"inserted graph '{raw.get('title')}' under '{raw.get('heading')}'")
        except StopIteration:
            if log_out is not None:
                log_out.append(f"rejected graph '{raw.get('title')}': heading '{raw.get('heading')}' not found")
        except Exception as exc:
            if log_out is not None:
                log_out.append(f"rejected graph '{raw.get('title')}': {exc}")
            continue  # one bad proposal must not break the notes
    return "".join(sections).rstrip()
