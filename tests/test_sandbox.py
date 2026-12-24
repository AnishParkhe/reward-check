import pytest

from reward_check.sandbox import RewardError, extract_code, run_reward, validate


def body(line):
    return f"def reward(s):\n    {line}\n    return {{'a': 1.0}}\n"


@pytest.mark.parametrize("code", [
    "import os\n" + body("pass"),
    "from os import system\n" + body("pass"),
    body("import subprocess"),
    "import math, os\n" + body("pass"),
    "from math import *\n" + body("pass"),
    "from math import __loader__\n" + body("pass"),
    "from math import sqrt as open\n" + body("pass"),
    "from . import exp\n" + body("pass"),
    body("__import__('os')"),
    body("open('/etc/passwd')"),
    body("s.__class__"),
    body("x = ().__class__.__bases__"),
    body("'{0.__class__}'.format(s)"),
    body("(i for i in [1]).gi_frame"),
    body("math.x = 1"),
    body("eval('1')"),
    body("getattr(s, 'trunk_pitch')"),
    body("__builtins__"),
    body("while True: pass"),
    "class A: pass\n" + body("pass"),
    "x = 1\n",
    "def reward(s:\n",
])
def test_rejected(code):
    with pytest.raises(RewardError):
        validate(code)


def test_allowed_features(stages):
    code = """
import math
def height(x):
    return math.exp(-x)
def reward(s):
    total = 0.0
    for leg, h in s.foot_height.items():
        if h > 0.1:
            total += height(h)
    return {"a": total, "b": float(len(list(s.foot_contact.values()))), "c": max(map_like)}
map_like = [(lambda v: v * 2)(i) for i in range(3)]
"""
    result = run_reward(code, [stages["walk"].poses[0].state])[0]
    assert result["terms"] == {"a": 0.0, "b": 4.0, "c": 4.0}


@pytest.mark.parametrize("line, message", [
    ("return 1.0", "must return a dict"),
    ("return {'a': 1 / 0}", "ZeroDivisionError"),
    ("return {'a': 'x' * 10**12}", "MemoryError"),
])
def test_runtime_problems_are_reported(stages, line, message):
    result = run_reward(f"def reward(s):\n    {line}\n", [stages["walk"].poses[0].state])[0]
    assert message in result["error"]


def test_heavy_loop_times_out(stages):
    code = body("for i in range(10**12): pass")
    with pytest.raises(RewardError, match="did not finish"):
        run_reward(code, [stages["walk"].poses[0].state], timeout=1.0)


@pytest.mark.parametrize("code", [
    "from math import exp, pi\ndef reward(s):\n    return {'a': exp(0) + pi}\n",
    "import math as m\ndef reward(s):\n    return {'a': m.exp(0) + m.pi}\n",
    "def reward(s):\n    from math import exp as e_, pi\n    return {'a': e_(0) + pi}\n",
    "def reward(s):\n    import math\n    return {'a': math.exp(0) + math.pi}\n",
])
def test_math_import_styles(stages, code):
    result = run_reward(code, [stages["walk"].poses[0].state])[0]
    assert result["terms"]["a"] == pytest.approx(4.14159265)


def test_long_term_names_are_kept_apart(stages):
    name = "penalty_for_the_rear_feet_touching_the_floor_"
    code = f"def reward(s):\n    return {{'{name}left': 1.0, '{name}right': 2.0}}\n"
    result = run_reward(code, [stages["walk"].poses[0].state])[0]
    assert result["terms"] == {name + "left": 1.0, name + "right": 2.0}


@pytest.mark.parametrize("line, message", [
    ("return {1: 1.0, '1': 2.0}", "both named '1'"),
    ("return {'x' * 500: 1.0}", "longer than 200"),
])
def test_unusable_term_names_are_errors(stages, line, message):
    result = run_reward(f"def reward(s):\n    {line}\n", [stages["walk"].poses[0].state])[0]
    assert message in result["error"]


CODE = "def reward(s):\n    return {}\n"


@pytest.mark.parametrize("reply", [
    f"Here:\n```python\n{CODE}```\nand\n```python\nx = 2\n```",
    f"First:\n```python\nx = 2\n```\nThen:\n```python\n{CODE}```",
    f"```\n{CODE}```",
    f"Sure!\n```python\n{CODE}",
    "1. The code:\n   ```py\n   def reward(s):\n       return {}\n   ```",
    CODE,
])
def test_extract_code(reply):
    assert extract_code(reply) == CODE


@pytest.mark.parametrize("reply", ["I cannot help.", "```python\nx = 2\n```"])
def test_extract_code_without_reward(reply):
    with pytest.raises(RewardError, match="no code block with def reward found"):
        extract_code(reply)


@pytest.mark.parametrize("code, line, name", [
    ("def reward(s):\n    a = 1\n    return {'a': s.pitch}\n", 3, "s.pitch"),
    ("def reward(obs):\n    return {'a': obs.velocity}\n", 2, "obs.velocity"),
    ("def h(s):\n    return s.height\ndef reward(s):\n    return {'a': h(s)}\n", 2, "s.height"),
])
def test_unknown_state_field_names_the_fields(code, line, name):
    with pytest.raises(RewardError) as error:
        validate(code)
    message = str(error.value)
    assert message.startswith(f"line {line}: {name} is not a state field; fields are: ")
    assert "trunk_pitch" in message and "upright" in message


@pytest.mark.parametrize("attribute", ["values", "get", "sqrt"])
def test_allowed_attribute_that_the_state_lacks(stages, attribute):
    code = f"def reward(s):\n    a = 1\n    return {{'a': s.{attribute}}}\n"
    result = run_reward(code, [stages["walk"].poses[0].state])[0]
    assert result["error"].startswith(f"line 3: s.{attribute} is not a state field; fields are: ")


def test_other_objects_named_like_the_state_still_work(stages):
    code = ("def total(s):\n    return sum(s.values())\n"
            "def reward(s):\n    return {'a': total(s.foot_height) + math.sqrt(4.0)}\n")
    assert run_reward(code, [stages["walk"].poses[0].state])[0]["terms"]["a"] >= 2.0


@pytest.mark.parametrize("line, name", [
    ("print(s.trunk_pitch)", "print"),
    ("a = isinstance(s.upright, float)", "isinstance"),
    ("a = list(map(abs, s.base_lin_vel))", "map"),
])
def test_unavailable_builtin_is_named(line, name):
    with pytest.raises(RewardError) as error:
        validate(body(line))
    assert str(error.value).startswith(f"line 2: `{name}` is not available; allowed: math and abs, ")


def test_own_names_may_shadow_builtins():
    validate("def map(x):\n    return x\ndef reward(s):\n    id = map(1.0)\n    return {'a': id}\n")


def test_untrusted_text_cannot_add_lines_or_control_the_terminal(stages):
    states = [stages["walk"].poses[0].state]
    nasty = "a\n\x1b]0;title\x07b"
    escaped = "a\\n\\x1b]0;title\\x07b"
    for code, key in [(f"def reward(s):\n    return {{{nasty!r}: 1.0}}\n", "terms"),
                      (f"def reward(s):\n    return {{}}[{nasty!r}]\n", "error"),
                      (f"def reward(s):\n    return int({nasty!r})\n", "error"),
                      (f"def reward(s):\n    return {{{nasty!r}: 1, {escaped!r}: 2}}\n", "error")]:
        result = run_reward(code, states)[0][key]
        assert all(part.isprintable() for part in ([result] if key == "error" else result))
    assert list(run_reward(f"def reward(s):\n    return {{{nasty!r}: 1.0}}\n",
                           states)[0]["terms"]) == [escaped]
    assert str(RewardError(nasty)) == escaped
