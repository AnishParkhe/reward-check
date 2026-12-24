"""Minimal clients for a local Ollama or any OpenAI-compatible server (stdlib only)."""
import json
import os

from .sandbox import printable

OLLAMA_URL = "http://localhost:11434"


class LLMError(Exception):
    def __init__(self, message):
        super().__init__(printable(message))  # may quote the server's reply


def _with_scheme(url):
    return url if "://" in url else "http://" + url


def _post(url, body, headers=None, timeout=600):
    import http.client  # imported here so that scoring a file does not pay for it
    import urllib.error
    import urllib.request

    request = urllib.request.Request(url, json.dumps(body).encode(),
                                     {"Content-Type": "application/json", **(headers or {})})
    try:
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")[:200]
            raise LLMError(f"{url}: HTTP {e.code}: {body}") from None
    # HTTPException: a bad port, a server that does not speak HTTP, a reply cut short
    except (OSError, ValueError, http.client.HTTPException) as e:
        raise LLMError(f"{url}: {e}") from None


def ollama_generate(prompt, model, url=OLLAMA_URL, temperature=None):
    body = {"model": model, "prompt": prompt, "stream": False}
    if temperature is not None:
        body["options"] = {"temperature": temperature}
    reply = _post(_with_scheme(url).rstrip("/") + "/api/generate", body)
    try:
        return str(reply["response"])
    except (KeyError, TypeError):
        raise LLMError(f"unexpected reply from Ollama: {str(reply)[:200]}") from None


def openai_generate(prompt, model, url, temperature=None):
    """`url` is the server root or its /v1 base. Sends $OPENAI_API_KEY if it is set."""
    base = _with_scheme(url).rstrip("/").removesuffix("/v1")
    key = os.environ.get("OPENAI_API_KEY")
    body = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    if temperature is not None:
        body["temperature"] = temperature
    reply = _post(base + "/v1/chat/completions", body, {"Authorization": f"Bearer {key}"} if key else None)
    try:
        return str(reply["choices"][0]["message"]["content"])
    except (KeyError, IndexError, TypeError):
        raise LLMError(f"unexpected reply from the server: {str(reply)[:200]}") from None
