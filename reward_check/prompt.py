"""The prompt that asks an LLM for a reward function."""
from .sandbox import BUILTINS
from .state import FIELDS

EXAMPLE = """```python
def reward(s):
    # Task: "stand still on all four legs"
    speed = math.sqrt(sum(v * v for v in s.base_lin_vel))
    return {
        "level": math.exp(-4.0 * s.trunk_pitch ** 2 - 4.0 * s.trunk_roll ** 2),
        "height": -abs(s.trunk_height - 0.27),
        "feet_down": 0.25 * sum(s.foot_contact.values()),
        "still": -0.5 * speed,
    }
```"""


def build_prompt(stage_description, task):
    fields = "\n".join(f"- s.{name} ({kind}): {meaning}" for name, (kind, meaning) in FIELDS.items())
    return f"""Write a reward function for reinforcement learning on a Unitree Go1 robot dog.

The function receives one snapshot `s` of the simulated robot. The nose points along +x, world z
is up. The front legs are 'FR' and 'FL', the back legs are 'RR' and 'RL'.

{fields}

Task stage: {stage_description}

What is wanted: {task}

Rules:
- Reply with one ```python block containing `def reward(s):` and any small helper functions.
- Return a dict of named terms, {{term_name: float}}. The total reward is their sum, so make
  penalties negative and keep any one term from drowning out the rest.
- Only `math` may be used (already imported) plus: {', '.join(BUILTINS)}.
- No other imports, no while loops, no classes, no attributes starting with an underscore.

Example of the format, for a different task:

{EXAMPLE}
"""


def build_repair_prompt(task, code, flags):
    return f"""{task}
Your previous attempt:

```python
{code.strip()[:8000]}
```

It was scored on hand-posed snapshots of the robot and failed these checks:

{flags}

Fix it and reply with the whole corrected function in one ```python block.
"""
