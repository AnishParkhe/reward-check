# Rewards written by a local model

Everything in this folder is unedited output of a **local** model, run on CPU with no cloud API:

- Model: Qwen2.5-Coder-7B-Instruct, GGUF `qwen2.5-coder-7b-instruct-q3_k_m.gguf` from
  `Qwen/Qwen2.5-Coder-7B-Instruct-GGUF` on Hugging Face (3-bit; the 4-bit file did not fit in the
  8 GB machine it ran on next to MuJoCo).
- Server: `llama-cpp-python` 0.3.38 (`python -m llama_cpp.server`, OpenAI-compatible), 2 CPU threads,
  about 2 tokens per second.
- Command, once per stage, on 2026-12-24:

  ```sh
  reward-check run --stage <stage> --openai-url http://127.0.0.1:8080 --model qwen2.5-coder-7b --rounds 3
  ```

`prompt.txt` is the first prompt; each `attempt-<k>.reply.md` is the model's whole reply and
`attempt-<k>.flags.txt` is what the check said about it. From the second attempt on, the model was
shown its failed flags and asked for a fix.

| stage | attempt 1 | attempt 2 | attempt 3 |
|---|---|---|---|
| tip_up | 5 red flags | 5 | 5 |
| hold | 10 | 10 | 10 |
| walk | error: `any()` called with two arguments | same error | 25 red flags |

None passed, and being shown the flags did not help: each stage's later attempts kept the earlier
mistake. The clearest one is in `tip_up`: the reward keeps the `level` term from the prompt's
example (a standing task) and adds a penalty for pitching forward, so plain standing outscores
tipping up. The check predicts that a policy trained on it learns to stand still; the top-level
README shows what PPO actually learned from it.

The same model with a 4-bit file wrote an equally wrong `tip_up` reward (a sign error: it
penalised the back feet for leaving the floor), see `tip_up-4bit/` (3 attempts, 7 red flags each). Its hold and walk runs ran out of memory and are not kept.
