"""
Deterministic, zero-label Python-native static AST/Complexity/Halstead/OO metric extractor.

Used for Track A-Py (Defectors, Mahbub et al. MSR 2023) to create an authentic,
zero-overlap cross-language static metric schema strictly from source code text.
"""
from __future__ import annotations

import ast
import math
import re
import warnings
from typing import Dict, List

PYTHON_METRIC_COLS: List[str] = [
    "SLOC",
    "LLOC",
    "total_lines",
    "blank_lines",
    "comment_lines",
    "comment_ratio",
    "cc_total",
    "cc_max_func",
    "cc_mean_func",
    "max_nesting_depth",
    "n_branches",
    "n_loops",
    "n_try_except",
    "n_classes",
    "n_functions",
    "n_methods",
    "n_imports",
    "n_calls",
    "n_attrs",
    "n_decorators",
    "max_func_args",
    "mean_func_sloc",
    "n_ast_nodes",
    "n_unique_names",
    "n_total_names",
    "n_operators",
    "n_literals",
    "halstead_vol",
    "n_returns",
    "n_lambdas_globals",
]

_CONTROL_TYPES = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.With,
    ast.AsyncWith,
    ast.Try,
    ast.ExceptHandler,
)

_BRANCH_REGEX = re.compile(r"\b(if|elif|else)\b")
_LOOP_REGEX = re.compile(r"\b(for|while)\b")
_TRY_REGEX = re.compile(r"\b(try|except|raise)\b")
_DEF_REGEX = re.compile(r"^\s*(?:async\s+)?def\s+", re.M)
_CLASS_REGEX = re.compile(r"^\s*class\s+", re.M)
_IMPORT_REGEX = re.compile(r"^\s*(?:import|from)\s+", re.M)
_CALL_REGEX = re.compile(r"\b[A-Za-z_]\w*\s*\(")
_IDENT_REGEX = re.compile(r"\b[A-Za-z_]\w*\b")
_OP_REGEX = re.compile(r"(==|!=|<=|>=|//|\*\*|<<|>>|[+\-*/%&|^~<>]=?|=)")


def _cc_of_subtree(node: ast.AST) -> int:
    cc = 1
    for sub in ast.walk(node):
        if isinstance(
            sub,
            (
                ast.If,
                ast.For,
                ast.AsyncFor,
                ast.While,
                ast.ExceptHandler,
                ast.With,
                ast.AsyncWith,
                ast.Assert,
                ast.IfExp,
            ),
        ):
            cc += 1
        elif isinstance(sub, ast.BoolOp):
            cc += max(0, len(sub.values) - 1)
        elif isinstance(sub, ast.comprehension):
            cc += 1 + len(sub.ifs)
    return cc


def _max_nesting(node: ast.AST, depth: int = 0) -> int:
    best = depth
    for child in ast.iter_child_nodes(node):
        next_d = depth + 1 if isinstance(child, _CONTROL_TYPES) else depth
        sub_d = _max_nesting(child, next_d)
        if sub_d > best:
            best = sub_d
    return best


def extract_python_metrics(source: str) -> Dict[str, float]:
    if not isinstance(source, str):
        source = "" if source is None else str(source)
    lines = source.splitlines()
    total_lines = len(lines)
    blank_lines = 0
    comment_lines = 0
    for ln in lines:
        s = ln.strip()
        if not s:
            blank_lines += 1
        elif s.startswith("#"):
            comment_lines += 1
    sloc = max(1, total_lines - blank_lines - comment_lines)
    comment_ratio = float(comment_lines) / float(max(sloc + comment_lines, 1))

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source)
    except Exception:
        # Clean deterministic lexical fallback (e.g. Python 2 syntax snippets)
        idents = _IDENT_REGEX.findall(source)
        uniq_idents = len(set(idents))
        n_ops = len(_OP_REGEX.findall(source))
        n_branches = len(_BRANCH_REGEX.findall(source))
        n_loops = len(_LOOP_REGEX.findall(source))
        n_try = len(_TRY_REGEX.findall(source))
        n_defs = len(_DEF_REGEX.findall(source))
        n_cls = len(_CLASS_REGEX.findall(source))
        n_imp = len(_IMPORT_REGEX.findall(source))
        n_calls = len(_CALL_REGEX.findall(source))
        cc_tot = 1 + n_branches + n_loops + n_try
        hvol = float(n_ops + len(idents)) * math.log2(max(uniq_idents + 10, 2))
        return {
            "SLOC": float(sloc),
            "LLOC": float(sloc),
            "total_lines": float(total_lines),
            "blank_lines": float(blank_lines),
            "comment_lines": float(comment_lines),
            "comment_ratio": comment_ratio,
            "cc_total": float(cc_tot),
            "cc_max_func": float(cc_tot / max(n_defs, 1)),
            "cc_mean_func": float(cc_tot / max(n_defs, 1)),
            "max_nesting_depth": float(min(10, n_branches + n_loops)),
            "n_branches": float(n_branches),
            "n_loops": float(n_loops),
            "n_try_except": float(n_try),
            "n_classes": float(n_cls),
            "n_functions": float(n_defs),
            "n_methods": 0.0,
            "n_imports": float(n_imp),
            "n_calls": float(n_calls),
            "n_attrs": float(source.count(".")),
            "n_decorators": float(source.count("\n@")),
            "max_func_args": 0.0,
            "mean_func_sloc": float(sloc / max(n_defs, 1)),
            "n_ast_nodes": float(len(idents) + n_ops),
            "n_unique_names": float(uniq_idents),
            "n_total_names": float(len(idents)),
            "n_operators": float(n_ops),
            "n_literals": 0.0,
            "halstead_vol": hvol,
            "n_returns": float(source.count("return ")),
            "n_lambdas_globals": float(source.count("lambda ")),
        }

    lloc = 0
    n_branches = 0
    n_loops = 0
    n_try = 0
    n_classes = 0
    n_funcs = 0
    n_methods = 0
    n_imports = 0
    n_calls = 0
    n_attrs = 0
    n_decorators = 0
    n_nodes = 0
    n_total_names = 0
    uniq_names = set()
    n_operators = 0
    uniq_ops = set()
    n_literals = 0
    n_returns = 0
    n_lambdas_globals = 0
    func_ccs: List[int] = []
    func_args: List[int] = []
    func_slocs: List[int] = []

    class_func_ids = set()
    for node in ast.walk(tree):
        n_nodes += 1
        if isinstance(node, ast.stmt):
            lloc += 1
        if isinstance(node, ast.ClassDef):
            n_classes += 1
            n_decorators += len(node.decorator_list)
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    class_func_ids.add(id(item))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            n_funcs += 1
            n_decorators += len(node.decorator_list)
            func_ccs.append(_cc_of_subtree(node))
            a = node.args
            n_a = (
                len(a.posonlyargs)
                + len(a.args)
                + len(a.kwonlyargs)
                + (1 if a.vararg else 0)
                + (1 if a.kwarg else 0)
            )
            func_args.append(n_a)
            st = getattr(node, "lineno", 0) or 0
            en = getattr(node, "end_lineno", st) or st
            func_slocs.append(max(1, en - st + 1))
        elif isinstance(node, (ast.If, ast.IfExp)):
            n_branches += 1
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.While, ast.comprehension)):
            n_loops += 1
        elif isinstance(node, (ast.Try, ast.ExceptHandler, ast.Raise)):
            n_try += 1
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            n_imports += 1
        elif isinstance(node, ast.Call):
            n_calls += 1
        elif isinstance(node, ast.Attribute):
            n_attrs += 1
        elif isinstance(node, ast.Name):
            n_total_names += 1
            uniq_names.add(node.id)
        elif isinstance(node, (ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.AugAssign)):
            n_operators += 1
            uniq_ops.add(type(node.op).__name__)
        elif isinstance(node, ast.Compare):
            n_operators += len(node.ops)
            for op in node.ops:
                uniq_ops.add(type(op).__name__)
        elif isinstance(node, (ast.Assign, ast.Subscript)):
            n_operators += 1
            uniq_ops.add(type(node).__name__)
        elif isinstance(node, (ast.Constant, ast.List, ast.Dict, ast.Set, ast.Tuple)):
            n_literals += 1
        elif isinstance(node, (ast.Return, ast.Yield, ast.YieldFrom)):
            n_returns += 1
        elif isinstance(node, (ast.Lambda, ast.Global, ast.Nonlocal)):
            n_lambdas_globals += 1

    n_methods = len(class_func_ids)
    cc_total = _cc_of_subtree(tree)
    max_nest = _max_nesting(tree, 0)
    cc_max_func = float(max(func_ccs)) if func_ccs else float(cc_total)
    cc_mean_func = float(sum(func_ccs) / len(func_ccs)) if func_ccs else float(cc_total)
    max_args = float(max(func_args)) if func_args else 0.0
    mean_fsloc = float(sum(func_slocs) / len(func_slocs)) if func_slocs else float(sloc)
    vocab = max(len(uniq_ops) + len(uniq_names) + 2, 2)
    hvol = float(n_operators + n_total_names + n_literals) * math.log2(vocab)

    return {
        "SLOC": float(sloc),
        "LLOC": float(lloc),
        "total_lines": float(total_lines),
        "blank_lines": float(blank_lines),
        "comment_lines": float(comment_lines),
        "comment_ratio": comment_ratio,
        "cc_total": float(cc_total),
        "cc_max_func": cc_max_func,
        "cc_mean_func": cc_mean_func,
        "max_nesting_depth": float(max_nest),
        "n_branches": float(n_branches),
        "n_loops": float(n_loops),
        "n_try_except": float(n_try),
        "n_classes": float(n_classes),
        "n_functions": float(n_funcs),
        "n_methods": float(n_methods),
        "n_imports": float(n_imports),
        "n_calls": float(n_calls),
        "n_attrs": float(n_attrs),
        "n_decorators": float(n_decorators),
        "max_func_args": max_args,
        "mean_func_sloc": mean_fsloc,
        "n_ast_nodes": float(n_nodes),
        "n_unique_names": float(len(uniq_names)),
        "n_total_names": float(n_total_names),
        "n_operators": float(n_operators),
        "n_literals": float(n_literals),
        "halstead_vol": hvol,
        "n_returns": float(n_returns),
        "n_lambdas_globals": float(n_lambdas_globals),
    }
