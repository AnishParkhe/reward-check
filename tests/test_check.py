from pathlib import Path

import pytest

from reward_check.check import check, number
from reward_check.report import format_report
from reward_check.sandbox import RewardError, extract_code


def messages(report, level="red"):
    return "\n".join(f["message"] for f in report["flags"] if f["level"] == level)


def test_swapped_legs_get_the_swap_hint(stages, examples):
    report = check(examples("walk_reward_swapped_legs"), stages["walk"])
    text = messages(report)
    assert not report["passed"]
    assert "WRONG ORDER: stand (3.00) beats handstand_planted" in text
    assert "front and back legs are swapped" in text and "sign flip" not in text


def test_pitch_sign_gets_the_sign_hint(stages, examples):
    text = messages(check(examples("walk_reward_pitch_sign"), stages["walk"]))
    assert "pitch sign flip" in text and "swapped" not in text


def test_speed_term_is_called_out(stages, examples):
    text = messages(check(examples("walk_reward_speed_swamps"), stages["walk"]))
    assert "WRONG ORDER: falling_forward" in text
    assert "SWAMPED: term 'forward'" in text
    assert "HINT" not in text


def test_dominant_term_without_wrong_order(stages):
    code = """
def reward(s):
    return {"big": 100 + 100 * s.trunk_pitch, "small": 0.001}
"""
    report = check(code, stages["tip_up"])
    assert "SWAMPED: term 'big'" in messages(report)
    assert "UNUSED (same value on every pose): small 0.00" in messages(report, "yellow")


@pytest.mark.parametrize("value, expected", [
    ("float('nan')", "term 'a' is nan"),
    ("math.inf", "term 'a' is inf"),
    ("'high'", "term 'a' is not a number"),
    ("s.foot_height['front']", "KeyError"),
])
def test_bad_values(stages, value, expected):
    report = check(f"def reward(s):\n    return {{'a': {value}}}\n", stages["hold"])
    assert not report["passed"]
    assert expected in messages(report)


def test_unknown_state_field_is_rejected(stages):
    with pytest.raises(RewardError, match="s.nothing is not a state field"):
        check("def reward(s):\n    return {'a': s.nothing}\n", stages["hold"])


def test_total_overflow_is_an_error(stages):
    report = check("def reward(s):\n    return {'a': 1e308, 'b': 1e308}\n", stages["hold"])
    assert not report["passed"]
    assert "not a finite number" in messages(report)


def test_ties_are_reported_and_give_no_hint(stages):
    report = check("def reward(s):\n    return {'a': 0.0, 'b': -0.0}\n", stages["walk"])
    assert "ties with" in messages(report)
    assert "HINT" not in messages(report)
    assert {f["kind"] for f in report["flags"] if f["level"] == "red"} == {"tie"}
    # one collapsed line, and never "-0.00"
    assert messages(report, "yellow") == "UNUSED (0 on every pose): a, b"
    assert "-0.00" not in str(report["flags"])


def test_near_tie_is_a_tie(stages):
    """A hair's breadth is not a ranking: the margin is 1% of the spread of the totals."""
    code = """
def reward(s):
    return {"big": 100.0 if s.head_height > 0.1 else 0.0, "hair": 0.5 * s.trunk_pitch}
"""
    text = messages(check(code, stages["tip_up"]))
    assert "ties with weight_forward" in text and "within the 1" in text


@pytest.mark.parametrize("name", ["sonnet", "haiku"])
def test_llm_replies_with_static_steps(static_walk, llm_reply, name):
    """Both passed the static step poses, with their swing/step term unused."""
    report = check(extract_code(llm_reply(name)), static_walk)
    assert report["passed"], report["flags"]
    unused = next(f["message"] for f in report["flags"] if "0 on every pose" in f["message"])
    term = {"sonnet": "step", "haiku": "swing"}[name]
    assert term in unused.split(": ")[1].split(", ")
    assert all(row["terms"][term] == 0 for row in report["rows"])


@pytest.mark.parametrize("name, wrong", [
    # haiku: swing ignores direction; its 0.12 m/s target also prefers stepping in place
    ("haiku", {("handstand_step_backward", "handstand_step_left"),
               ("handstand_step_in_place", "handstand_step_left")}),
    # sonnet: two near-ties with the still handstand
    ("sonnet", {("back_legs_low", "handstand_planted"),
                ("handstand_rocking", "handstand_planted")}),
])
def test_llm_replies_on_current_walk(stages, llm_reply, name, wrong):
    report = check(extract_code(llm_reply(name)), stages["walk"])
    assert not report["passed"]
    assert wrong <= {tuple(f["poses"]) for f in report["flags"] if f["kind"] in ("order", "tie")}


def test_huge_numbers_are_shortened(stages):
    report = check("def reward(s):\n    return {'big': 1e30 * (1 + s.trunk_pitch), 'small': 1.0}\n",
                   stages["hold"])
    text = format_report(report)
    assert "e+30" in text and max(map(len, text.splitlines())) < 250
    assert "e+30" in messages(report)
    assert number(-2.5e7, "+") == "-2.5e+07" and number(999999.0) == "999999.00"


def test_no_magic_compile_flags():
    source = (Path(__file__).parents[1] / "reward_check" / "cli.py").read_text()
    assert "ast.parse(text)" in source and "0x400" not in source


def test_same_error_everywhere_says_all_poses(stages):
    report = check("def reward(s):\n    return {'a': 1 / 0}\n", stages["walk"])
    error = messages(report)
    assert error == "ERROR: ZeroDivisionError: division by zero (on all poses)"
    some = check("def reward(s):\n    return {'a': 1 / min(s.foot_contact.values())}\n",
                 stages["walk"])
    assert "(on all poses)" not in messages(some) and "handstand_planted" in messages(some)
