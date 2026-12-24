"""The prompt that asks an LLM for a reward function."""
from .sandbox import BUILTINS
from .state import FIELDS

EXAMPLE = """```python
def reward(s):
    # Task: "bend every knee to -1.5 rad and keep the joints still"
    knees = [s.joint_pos[leg + "_calf_joint"] for leg in ("FR", "FL", "RR", "RL")]
    return {
        "knee_angle": -sum(abs(k + 1.5) for k in knees),
        "joints_still": -0.01 * sum(v * v for v in s.joint_vel.values()),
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

Example of the format only, for an unrelated task (do not reuse its terms):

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
