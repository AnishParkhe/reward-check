"""Serve a GGUF model on an OpenAI-compatible URL for `reward-check run --openai-url`.

Needs `pip install "llama-cpp-python[server]"`. Weight repacking is turned off: on CPUs with AMX
it keeps a second copy of the weights, which ran an 8 GB machine out of memory with a 7B model.

    python scripts/serve_local_llm.py --model qwen2.5-coder-7b-instruct-q3_k_m.gguf \\
        --model_alias qwen2.5-coder-7b --n_ctx 4096 --n_batch 256 --n_ubatch 256 \\
        --flash_attn true --use_mmap false --port 8080

Then: reward-check run --stage tip_up --openai-url http://127.0.0.1:8080 --model qwen2.5-coder-7b
(Ollama users do not need this: use --ollama MODEL.)
"""
import runpy
import sys

import llama_cpp.llama_cpp as llama

_default = llama.llama_model_default_params


def _params():
    params = _default()
    params.use_extra_bufts = False
    return params


llama.llama_model_default_params = _params
sys.argv = ["llama_cpp.server"] + sys.argv[1:]
runpy.run_module("llama_cpp.server", run_name="__main__")
