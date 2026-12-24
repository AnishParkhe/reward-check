"""Score every pose of a stage and look for the usual reward bugs."""
import dataclasses
import math

from .sandbox import run_reward

SWAP = {"FR": "RR", "RR": "FR", "FL": "RL", "RL": "FL"}
DOMINANT_SHARE = 0.8
# A pose must beat another by this share of the spread of all totals; anything closer is a tie.
MARGIN_SHARE = 0.01
MIN_MARGIN = 1e-6


def swap_front_back(state):
    def swap(d):
        return {SWAP[k[:2]] + k[2:]: v for k, v in d.items()}
    return dataclasses.replace(state, **{f: swap(getattr(state, f)) for f in
                                         ("foot_height", "foot_contact", "joint_pos", "joint_vel")})


def flip_pitch(state):
    return dataclasses.replace(state, trunk_pitch=-state.trunk_pitch)


HINTS = [
    (swap_front_back, "looks like front and back legs are swapped: exchanging the front and "
                      "back leg data fixes every ordering"),
    (flip_pitch, "looks like a pitch sign flip: negating trunk_pitch fixes every ordering "
                 "(positive trunk_pitch means nose DOWN)"),
]


def total_of(result):
    """Sum of the terms, or None if the pose could not be scored."""
    values = result.get("terms", {}).values()
    if "error" in result or any(v is None for v in values):
        return None
    total = sum(values)
    return total if math.isfinite(total) else None


def margin_of(totals):
    scored = [t for t in totals.values() if t is not None]
    return max(MIN_MARGIN, MARGIN_SHARE * (max(scored) - min(scored))) if scored else MIN_MARGIN


def violations(stage, totals):
    """(higher, lower, is_tie) for every ordering the totals do not clearly satisfy."""
    margin = margin_of(totals)
    pairs = list(stage.expect)
    scored_best = [b for b in stage.best if totals[b] is not None]
    if scored_best:
        leader = max(scored_best, key=totals.get)
        pairs += [(leader, p) for p in totals if p not in stage.best]
    return [(a, b, totals[a] - totals[b] >= -margin) for a, b in dict.fromkeys(pairs)
            if totals[a] is not None and totals[b] is not None
            and not totals[a] - totals[b] > margin]


def _explains(stage, inverted, totals):
    """Do these (transformed) totals put every really inverted pair clearly the right way?"""
    if None in totals.values():
        return False
    margin = margin_of(totals)
    return (all(totals[a] - totals[b] > margin for a, b in inverted)
            and all(tie for _, _, tie in violations(stage, totals)))


def number(value, sign=""):
    """Two decimals, never -0.00; three significant digits from a million up."""
    if abs(value) >= 1e6:
        return f"{value:{sign}.3g}"
    text = f"{value:{sign}.2f}"
    return format(0.0, sign + ".2f") if text == "-0.00" else text


def _swamping(terms, totals, bad):
    """Names of terms that drown out all the others."""
    names = {k for row in terms.values() for k in row}
    if len(names) < 2 or any(t is None for t in totals.values()):
        return []
    found = []
    for name in sorted(names):
        value = {p: row.get(name, 0.0) for p, row in terms.items()}
        dominant = sum(abs(value[p]) > DOMINANT_SHARE * sum(map(abs, terms[p].values()))
                       for p in terms)
        same_ranking = all((value[a] > value[b]) == (totals[a] > totals[b])
                           for a in terms for b in terms)
        others = sum(max(abs(row.get(o, 0.0)) for row in terms.values()) for o in names - {name})
        causes_errors = (bad and max(map(abs, value.values())) > others
                         and all(tie for _, _, tie in bad({p: totals[p] - value[p] for p in terms})))
        if (dominant > len(terms) / 2 and same_ranking) or causes_errors:
            found.append((name, bool(causes_errors)))
    return found


def check(code, stage, timeout=5.0):
    """Run the reward on every pose and return a plain-data report."""
    states = [p.state for p in stage.poses]
    variants = states + [change(s) for change, _ in HINTS for s in states]
    results = run_reward(code, variants, timeout)
    names = [p.name for p in stage.poses]
    batch = [dict(zip(names, results[i:i + len(names)]))
             for i in range(0, len(results), len(names))]
    scored = batch[0]
    totals = {p: total_of(r) for p, r in scored.items()}
    terms = {p: r.get("terms", {}) for p, r in scored.items()}
    flags = []

    def flag(message, poses=(), level="red", kind="other"):
        flags.append({"level": level, "kind": kind, "message": message, "poses": list(poses)})

    errors = {}
    for pose, result in scored.items():
        if "error" in result:
            errors.setdefault(result["error"], []).append(pose)
        for name, value in result.get("terms", {}).items():
            if value is None or not math.isfinite(value):
                what = "not a number" if value is None else value
                errors.setdefault(f"term '{name}' is {what}", []).append(pose)
        if totals[pose] is None and not any(pose in poses for poses in errors.values()):
            errors.setdefault("the total is not a finite number", []).append(pose)
    for message, poses in errors.items():
        where = "all poses" if len(set(poses)) == len(scored) else ", ".join(poses)
        flag(f"ERROR: {message} (on {where})", poses, kind="error")

    wrong = violations(stage, totals)
    margin = margin_of(totals)
    for high, low, tie in wrong:  # poses are listed as (ranked too high, the pose it rivals)
        verb = "ties with" if tie else "beats"
        note = f", within the {margin:.2g} margin" if tie else ""
        flag(f"WRONG ORDER: {low} ({number(totals[low])}) {verb} {high} "
             f"({number(totals[high])}){note}", (low, high), kind="tie" if tie else "order")

    bad = (lambda t: violations(stage, t)) if any(not tie for _, _, tie in wrong) else None
    for name, causes_errors in _swamping(terms, totals, bad):
        why = ("without it no pose is ranked the wrong way round" if causes_errors
               else "it alone decides the ranking")
        flag(f"SWAMPED: term '{name}' drowns out the others; {why}. Scale it down or clip it.")

    inverted = [(high, low) for high, low, tie in wrong if not tie]
    if inverted:  # ties alone say nothing about which way round something is
        for i, (_, message) in enumerate(HINTS, start=1):
            if _explains(stage, inverted, {p: total_of(r) for p, r in batch[i].items()}):
                flag(f"HINT: {message}", kind="hint")

    unused = {}
    for name in sorted({k for row in terms.values() for k in row}):
        values = [row.get(name, 0.0) for row in terms.values()]
        if None not in values and len(values) > 1 and max(values) - min(values) < 1e-9:
            zero = abs(values[0]) < 1e-9
            unused.setdefault(zero, []).append(name if zero else f"{name} {number(values[0])}")
    for zero, names_ in sorted(unused.items()):
        what = "0" if zero else "same value"
        flag(f"UNUSED ({what} on every pose): {', '.join(names_)}", level="yellow", kind="unused")

    finite = [t for t in totals.values() if t is not None]
    if finite and max(finite) < 0:
        flag("ALL NEGATIVE: every pose scores below 0. In training an episode ends when the robot "
             "falls, so falling early would cut the penalties short; add a positive term for the goal "
             "(or a bonus for staying up).", level="yellow", kind="all_negative")

    rows = [{"pose": p.name, "role": p.role, "description": p.description,
             "total": totals[p.name],
             "terms": {k: v if v is None or math.isfinite(v) else str(v)
                       for k, v in terms[p.name].items()},
             "error": scored[p.name].get("error"), "problems": p.problems}
            for p in stage.poses]
    rows.sort(key=lambda r: -math.inf if r["total"] is None else r["total"], reverse=True)
    return {"stage": stage.name, "rows": rows, "flags": flags,
            "passed": not any(f["level"] == "red" for f in flags)}
