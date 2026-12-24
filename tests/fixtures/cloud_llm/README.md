The `*.reply.md` files are real LLM replies, saved verbatim and not edited. They are from Claude
Sonnet and Claude Haiku (Anthropic), via a coding agent's sub-agents on 2026-12-24; exact model
versions not recorded.

Both are answers to the prompt saved in [`walk_prompt.txt`](walk_prompt.txt), which `reward-check
prompt` generated at commit `25e7085`. The wording for `head_height` has changed slightly since, so
today's `prompt` command does not print exactly the same text.

**With the first keyframes** (`tests/fixtures/walk_static.yaml`, whose step poses had no joint
velocities) both passed every ordering, but Sonnet's `step` term and Haiku's `swing` term were 0 on
every pose, so those terms were never checked:

```sh
python3 -m reward_check score --keyframes tests/fixtures/walk_static.yaml tests/fixtures/cloud_llm/walk_reward_haiku.reply.md
```

**With the current walk keyframes both fail.** Not every failure is equally clear-cut:

| reply | ordering that fails | what to make of it |
|---|---|---|
| Haiku | `step_backward` ties both forward steps | a bug: `swing` uses `abs()` of the joint velocities, so direction does not matter |
| Haiku | `step_in_place` beats both forward steps | a disagreement about speed: it targets 0.12 m/s, and the step poses move at 0.3 m/s |
| Haiku | `back_legs_low` and `rocking` tie the still handstand | it has no term for how high the back legs are above 0.08 m, or for pitch rate |
| Sonnet | `back_legs_low` within the margin of the still handstand | borderline: its back-leg term is already full at 0.35 m and the pose has 0.34 m |
| Sonnet | `rocking` within the margin of the still handstand | borderline: it penalises pitch rate, but only weakly at this angle |
