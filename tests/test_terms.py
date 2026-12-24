"""Every term of each good example matters: flipping its sign or dropping it must be caught."""
import pytest

from reward_check.check import check

TERMS = {
    "tip_up": "tip back_feet_up front_support past_vertical head_on_floor roll lunge",
    "hold": "tip back_legs_up front_support past_vertical head_on_floor roll spin drift",
    "walk": "tip back_legs_up front_support step swing forward too_fast past_vertical "
            "head_on_floor spin",
}
CASES = [(stage, term) for stage, terms in TERMS.items() for term in terms.split()]
FLIP = 't["{0}"] = -t["{0}"]'
DROP = 't = dict((k, v) for k, v in t.items() if k != "{0}")'


@pytest.mark.parametrize("stage", TERMS)
def test_good_example_passes_and_the_term_list_is_complete(stages, examples, stage):
    report = check(examples(f"{stage}_reward_good"), stages[stage])
    assert report["flags"] == []
    assert set(report["rows"][0]["terms"]) == set(TERMS[stage].split())
    assert report["rows"][0]["pose"] in stages[stage].best


@pytest.mark.parametrize("change", [FLIP, DROP], ids=["flipped", "removed"])
@pytest.mark.parametrize("stage, term", CASES, ids=[f"{s}-{t}" for s, t in CASES])
def test_broken_term_is_caught(stages, examples, stage, term, change):
    code = (examples(f"{stage}_reward_good") + "\noriginal = reward\n"
            "def reward(s):\n    t = original(s)\n    " + change.format(term) + "\n    return t\n")
    report = check(code, stages[stage])
    assert not report["passed"], f"{stage}: {term} can be broken without any pose noticing"
