"""Runs the model's Python cells in one namespace that persists across the episode.

This is a guard against mistakes, not a security boundary against an adversary: imports are limited to an
allowlist of computation modules, builtins that reach the file system, the interpreter or the process are
left out, and dunder attributes can't be read (the usual way out of a restricted namespace). `print` writes to
the cell's own output, and a cell ending in an expression shows its value, as a notebook does.
"""

from __future__ import annotations

import ast
import builtins
import traceback
from dataclasses import dataclass
from typing import Any

ALLOWED_MODULES = frozenset({
    "math", "cmath", "statistics", "random", "itertools", "functools", "collections", "heapq", "bisect",
    "json", "re", "string", "dataclasses", "typing", "enum", "copy", "numpy", "time",
})
BLOCKED_BUILTINS = frozenset({
    "open", "exec", "eval", "compile", "__import__", "input", "globals", "locals", "vars", "breakpoint",
    "exit", "quit", "help", "memoryview", "__build_class__", "__loader__", "__spec__",
})
OUTPUT_LIMIT = 8000
CELL_NAME = "<cell>"


@dataclass
class CellResult:
    output: str
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


def audit(code: str) -> list[str]:
    """What `code` uses that the sandbox refuses (empty when it may run); a syntax error is reported as such."""
    try:
        tree = ast.parse(code, CELL_NAME, "exec")
    except SyntaxError as exc:
        return [f"syntax error on line {exc.lineno}: {exc.msg}"]
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""] if node.level == 0 else ["relative import"]
        else:
            names = []
        problems += [f"import {name}" for name in names if name.split(".")[0] not in ALLOWED_MODULES]
        if isinstance(node, ast.Name) and node.id in BLOCKED_BUILTINS:
            problems.append(node.id)
        if isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            problems.append(f".{node.attr}")
    return sorted(set(problems))


def _guarded_import(name: str, globals: Any = None, locals: Any = None, fromlist: Any = (), level: int = 0) -> Any:
    if level or name.split(".")[0] not in ALLOWED_MODULES:
        raise ImportError(f"import {name} is not available here")
    return builtins.__import__(name, globals, locals, fromlist, level)


class Sandbox:
    def __init__(self, names: dict[str, Any] | None = None, passthrough: tuple[type[BaseException], ...] = ()):
        # Exceptions that end the episode (raised from inside a robo call) and must reach the runtime.
        self.passthrough = passthrough
        safe = {k: v for k, v in vars(builtins).items() if k not in BLOCKED_BUILTINS}
        safe["__import__"] = _guarded_import  # the import statement needs it; the name itself is refused by `audit`
        self.namespace: dict[str, Any] = {"__builtins__": safe, "__name__": "__cell__"}
        self.namespace.update(names or {})
        self._out: list[str] = []

    def _print(self, *values: Any, sep: str = " ", end: str = "\n", **_: Any) -> None:
        self._out.append(sep.join(str(v) for v in values) + end)

    def run(self, code: str) -> CellResult:
        self._out = []
        self.namespace["print"] = self._print
        problems = audit(code)
        if problems:
            hint = ""
            if any(problem.startswith("import ") for problem in problems):  # v4.0-ab7: 6 episodes tried PIL / IPython
                hint = (f" (modules here: {', '.join(sorted(ALLOWED_MODULES))}; images are numpy arrays from "
                        "robo.image, and robo.show(camera, crop=(row0, col0, row1, col1)) attaches an enlarged part)")
            return CellResult("", "not allowed here: " + ", ".join(problems) + hint)
        tree = ast.parse(code, CELL_NAME, "exec")
        tail = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
        try:
            exec(compile(tree, CELL_NAME, "exec"), self.namespace)
            if tail is not None:
                value = eval(compile(ast.Expression(tail.value), CELL_NAME, "eval"), self.namespace)
                if value is not None:
                    self._out.append(repr(value) + "\n")
        except self.passthrough:
            raise
        except Exception as exc:  # noqa: BLE001 - every other failure of the model's code is reported back to it
            return CellResult(self._trim(), self._traceback(exc))
        except SystemExit:
            return CellResult(self._trim(), "exit() ends nothing here: the episode goes on")
        return CellResult(self._trim())

    def _trim(self) -> str:
        text = "".join(self._out)
        if len(text) > OUTPUT_LIMIT:
            text = text[: OUTPUT_LIMIT // 2] + f"\n... ({len(text) - OUTPUT_LIMIT} characters cut) ...\n" + text[-OUTPUT_LIMIT // 2 :]
        return text

    @staticmethod
    def _traceback(exc: BaseException) -> str:
        """The traceback from the cell's own frames on (the sandbox's frames say nothing to the model)."""
        frames = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename == CELL_NAME]
        lines = traceback.format_list(frames[-5:]) + traceback.format_exception_only(type(exc), exc)
        return "".join(lines).strip()
