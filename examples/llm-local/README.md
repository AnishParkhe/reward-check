# Rewards written by a local model

Everything here is unedited output of a **local** model, run on CPU with no cloud API:

- Model: Qwen2.5-Coder-7B-Instruct, GGUF `qwen2.5-coder-7b-instruct-q3_k_m.gguf` from
  `Qwen/Qwen2.5-Coder-7B-Instruct-GGUF` on Hugging Face (3-bit; the 4-bit file did not fit in the
  8 GB machine next to the scoring, see OPTIMIZATION.md).
- Server: `llama-cpp-python` 0.3.38 through [`scripts/serve_local_llm.py`](../../scripts/serve_local_llm.py),
  2 CPU threads, about 2 tokens per second (observed, not logged), the server's default sampling
  settings (temperature 0.8 in `llama-cpp-python` 0.3.38; `--temperature` was not set).
- Command, once per stage, on 2026-12-24:

  ```sh
  reward-check run --stage <stage> --openai-url http://127.0.0.1:8080 --model qwen2.5-coder-7b --rounds 3
  ```

In each stage folder, `prompt.txt` is the first prompt, `attempt-<k>.reply.md` the model's whole reply
and `attempt-<k>.flags.txt` what the check said when it ran. From the second attempt on, the model was
shown its failed flags and asked for a fix.

## Two runs

**`original_prompt/`**: the prompt's format example was a reward for standing still, with a
`level` term (keep the trunk level). The model copied that term into `tip_up` and `walk`, where
level is the opposite of the task.

**`neutral_prompt/`**: the same run after the example was replaced with one about knee angles that
says nothing about posture (today's `reward-check prompt`), to see whether the copied example was the
whole problem. It was not.

| stage | original prompt, attempts 1 / 2 / 3 | neutral prompt, attempts 1 / 2 / 3 |
|---|---|---|
| tip_up | 5 / 5 / 5 red flags | 9 / 9 / 9 |
| hold | 10 / 10 / 10 | 5 / 5 / 5 |
| walk | error (`any()` called with two arguments) / error (`'bool' object is not iterable`) / 25 | 24 / 24 / 24 |

The saved prompts predate one change: `base_lin_vel` is now measured in the heading frame (forward
is the way the nose points, seen from above); the model was told it was world-frame with +x forward.
Every keyframe is at yaw 0, where the two are the same, so the scores and flags are unchanged.

No reward passed. In three of the six runs (original-prompt tip_up, neutral-prompt tip_up and
neutral-prompt walk) attempts 2 and 3 are byte-identical, so "the repair did not help" partly means
the model repeated itself. The repair prompts were not saved; `reward-check run` rebuilds them from
the previous attempt's code and flags (`build_repair_prompt`). None of this says anything about
other models or settings. Being shown the flags changed the count only once: in the original-prompt walk
run, the first two replies crashed and the third scored 25 red flags; everywhere else the later
attempts kept the earlier mistakes. The original-prompt counts are as saved at the time; scored against today's
keyframes, its `tip_up` replies get 6 red flags, the extra one from the `level_back_legs_tucked`
pose that was added after a policy trained on attempt 1 found that posture (see the top-level README).

`original_prompt/tip_up-4bit/` is an earlier run with the 4-bit file: its `tip_up` reward penalised
the back feet for leaving the floor (a sign error; 7 red flags in each of 3 attempts). Its hold and
walk runs ran out of memory and are not kept.

`trained/tip_up_local_qwen7b/` was trained on `original_prompt/tip_up/attempt-1.reply.md`.
