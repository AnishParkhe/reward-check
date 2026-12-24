"""Load and run an untrusted reward function.

Two layers: an AST check that only lets a small subset of Python through, then
execution in a separate process with a timeout and a memory limit. It is meant
to stop the accidents an LLM makes, not to be a hardened security boundary.
"""
import ast
import builtins
import math
import multiprocessing
import os
import re
import signal
import sys
import textwrap
import types

from .state import FIELDS, State

TIMEOUT_S = 5.0
MEMORY_HEADROOM = 1 << 30
MAX_TERMS = 30
MAX_NAME = 200
BUILTINS = ("abs min max sum len float int bool range round enumerate zip any all sorted "
            "reversed dict list tuple set str pow").split()
BANNED_NAMES = set("exec eval open compile getattr setattr delattr globals locals vars dir "
                   "input breakpoint type object super memoryview help exit quit".split())
MATH = {n: getattr(math, n) for n in dir(math) if not n.startswith("_")}
# Attributes are allow-listed: str.format and frame attributes would escape a deny-list.
ATTRIBUTES = set(FIELDS) | set(MATH) | {"items", "keys", "values", "get", "append"}
BANNED_NODES = (ast.While, ast.ClassDef, ast.With, ast.Try, ast.Raise, ast.Global, ast.Nonlocal,
                ast.Yield, ast.YieldFrom, ast.Await, ast.AsyncFunctionDef, ast.AsyncFor,
                ast.AsyncWith, ast.Match, ast.Delete,
                getattr(ast, "TryStar", ast.Try))  # TryStar is Python 3.11+


def printable(text):
    """Escape newlines, ESC and the like, so untrusted text cannot forge report lines or send
    control sequences to the terminal."""
    return "".join(c if c.isprintable() else repr(c)[1:-1] for c in text)


class RewardError(Exception):
    """The reward code was rejected, crashed or ran too long."""

    def __init__(self, message):
        super().__init__(printable(message))


def extract_code(reply):
    """The first fenced block of an LLM reply that defines `reward`, or the whole unfenced text.

    Accepts ```python, bare ``` and a last block whose closing fence is missing.
    """
    blocks, block = [], None
    for line in reply.splitlines():
        if line.lstrip().startswith("```"):
            if block is None:
                block = []
            else:
                blocks.append(block)
                block = None
        elif block is not None:
            block.append(line)
    if block is not None:
        blocks.append(block)
    for code in [textwrap.dedent("\n".join(b) + "\n") for b in blocks] or [reply]:
        if re.search(r"^[ \t]*def[ \t]+reward\b", code, re.MULTILINE):
            return code
    raise RewardError("no code block with def reward found")


def _reject(node, what):
    raise RewardError(f"line {getattr(node, 'lineno', '?')}: {what} is not allowed")


class _MathImports(ast.NodeTransformer):
    """math is already provided, so turn imports from it into plain assignments."""

    @staticmethod
    def _assign(node, name, value):
        assign = ast.Assign(targets=[ast.Name(name, ast.Store())], value=value)
        return ast.fix_missing_locations(ast.copy_location(assign, node))

    def visit_Import(self, node):
        if any(a.name != "math" for a in node.names):
            _reject(node, "importing anything but math")
        return [self._assign(node, a.asname, ast.Name("math", ast.Load()))
                for a in node.names if a.asname] or ast.copy_location(ast.Pass(), node)

    def visit_ImportFrom(self, node):
        if node.module != "math" or node.level:
            _reject(node, "importing anything but math")
        unknown = [a.name for a in node.names if a.name not in MATH]
        if unknown:
            _reject(node, f"`from math import {unknown[0]}`")
        return [self._assign(node, a.asname or a.name, ast.Attribute(
            ast.Name("math", ast.Load()), a.name, ast.Load())) for a in node.names]


def _not_a_field(line, name, attribute):
    return (f"line {line}: {name}.{attribute} is not a state field; "
            f"fields are: {', '.join(FIELDS)}")


def _check_builtins(tree):
    """Name the problem for print, map, isinstance ... instead of a NameError on every pose."""
    nodes = list(ast.walk(tree))
    defined = {n.id for n in nodes if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)}
    defined |= {n.arg for n in nodes if isinstance(n, ast.arg)}
    defined |= {n.name for n in nodes if isinstance(n, ast.FunctionDef)}
    for node in nodes:
        if (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
                and hasattr(builtins, node.id) and node.id not in {*BUILTINS, *defined}):
            raise RewardError(f"line {node.lineno}: `{node.id}` is not available; allowed: "
                              f"math and {', '.join(BUILTINS)}")


def _state_argument(tree):
    """The name `reward` gives its argument, usually `s`."""
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "reward" and node.args.args:
            return node.args.args[0].arg
    return None


def validate(code):
    """Return a compiled code object, or raise RewardError explaining what is not allowed."""
    try:
        tree = _MathImports().visit(ast.parse(code))
    except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
        raise RewardError(f"not valid Python: {e}") from None

    state = _state_argument(tree)
    for node in ast.walk(tree):
        if isinstance(node, BANNED_NODES):
            _reject(node, f"`{type(node).__name__}`")
        if isinstance(node, ast.Attribute):
            on_state = isinstance(node.value, ast.Name) and node.value.id == state
            if on_state and node.attr not in ATTRIBUTES and not node.attr.startswith("_"):
                raise RewardError(_not_a_field(node.lineno, state, node.attr))
            if node.attr.startswith("_") or node.attr not in ATTRIBUTES:
                _reject(node, f"attribute `.{node.attr}`")
            if not isinstance(node.ctx, ast.Load):
                _reject(node, "assigning to an attribute")
        name = (getattr(node, "id", None) if isinstance(node, ast.Name) else
                getattr(node, "name", None) or getattr(node, "arg", None))
        if isinstance(name, str) and (name.startswith("__") or name in BANNED_NAMES):
            _reject(node, f"the name `{name}`")
    if not any(isinstance(n, ast.FunctionDef) and n.name == "reward" for n in tree.body):
        raise RewardError("no `def reward(s):` found")
    _check_builtins(tree)
    try:
        return compile(tree, "<reward>", "exec")
    except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
        raise RewardError(f"could not compile: {type(e).__name__}: {e}") from None


def _score(fn, state):
    try:
        out = fn(state.readonly())
        if not isinstance(out, dict):
            return {"error": f"reward must return a dict of terms, got {type(out).__name__}"}
        if len(out) > MAX_TERMS:
            return {"error": f"reward returned more than {MAX_TERMS} terms"}
        terms = {}
        for key, value in out.items():
            name = str(key)
            if len(name) > MAX_NAME:
                return {"error": f"a term name is longer than {MAX_NAME} characters"}
            name = printable(name)
            if name in terms:
                return {"error": f"two terms are both named '{name[:60]}'"}
            # adding 0.0 turns -0.0 into 0.0
            terms[name] = float(value) + 0.0 if isinstance(value, (int, float)) else None
        return {"terms": terms}
    except AttributeError as e:
        # s.values, s.sqrt and the like pass the allow-list but are not on the state
        if isinstance(getattr(e, "obj", None), State):
            line, trace = "?", e.__traceback__
            while trace:
                if trace.tb_frame.f_code.co_filename == "<reward>":
                    line = trace.tb_lineno
                trace = trace.tb_next
            return {"error": _not_a_field(line, "s", e.name)}
        return {"error": printable(f"AttributeError: {e}"[:200])}
    except Exception as e:
        return {"error": printable(f"{type(e).__name__}: {e}"[:200])}


def _limit_memory():
    try:
        import resource
        with open("/proc/self/status") as f:
            used = next(int(line.split()[1]) * 1024 for line in f if line.startswith("VmSize"))
        resource.setrlimit(resource.RLIMIT_AS, (used + MEMORY_HEADROOM,) * 2)
    except (ImportError, OSError, ValueError, StopIteration):
        pass  # not available on this platform; the timeout still applies


def _child(conn, code, states):
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the parent handles Ctrl-C and kills us
    _limit_memory()
    try:
        namespace = {"__builtins__": {n: getattr(builtins, n) for n in BUILTINS},
                     "math": types.SimpleNamespace(**MATH)}
        exec(validate(code), namespace)
        conn.send(("ok", [_score(namespace["reward"], s) for s in states]))
    except BaseException as e:
        conn.send(("error", f"{type(e).__name__}: {e}"[:200]))


def _start_method():
    """fork starts in milliseconds; keep spawn where forking is unavailable or unsafe."""
    single_threaded = sys.platform == "linux" and len(os.listdir("/proc/self/task")) == 1
    return "fork" if single_threaded else "spawn"


def run_reward(code, states, timeout=TIMEOUT_S):
    """Score every state. Returns [{'terms': {...}} or {'error': str}], one per state."""
    validate(code)
    context = multiprocessing.get_context(_start_method())
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_child, args=(sender, code, states), daemon=True)
    process.start()
    sender.close()
    try:
        if not receiver.poll(timeout):
            raise RewardError(f"reward did not finish within {timeout:g} s (endless or very "
                              "heavy loop?)")
        status, value = receiver.recv()
    except EOFError:
        raise RewardError("reward crashed the scoring process") from None
    finally:
        process.kill()
        process.join()
    if status == "error":
        raise RewardError(value)
    return value
