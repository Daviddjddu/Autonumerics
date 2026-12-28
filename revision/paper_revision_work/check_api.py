"""Check that OPENAI_API_KEY works with the revision model and returns the usage fields the runner needs."""

import json
import os
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def main():
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        sys.exit("OPENAI_API_KEY is not set in this shell")
    model = os.environ.get("OPENAI_MODEL", "gpt-4.1-2025-04-14")
    url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    for variable, header in (("OPENAI_PROJECT", "OpenAI-Project"), ("OPENAI_ORG_ID", "OpenAI-Organization")):
        if os.environ.get(variable):
            headers[header] = os.environ[variable]
    payload = {"model": model, "temperature": 0.2, "max_tokens": 20,
               "response_format": {"type": "json_object"},
               "messages": [{"role": "system", "content": "Reply as a JSON object."},
                            {"role": "user", "content": 'Return {"ok": true}.'}]}
    request = Request(f"{url}/chat/completions", json.dumps(payload).encode(), headers)
    try:
        with urlopen(request, timeout=60) as response:
            data = json.load(response)
            limits = {name: response.headers.get(name) for name in (
                "x-ratelimit-limit-requests", "x-ratelimit-limit-tokens",
                "x-ratelimit-remaining-tokens")}
    except HTTPError as error:
        body = error.read().decode(errors="replace")[:500]
        sys.exit(f"FAILED: HTTP {error.code} for model {model}\n{body}")
    except URLError as error:
        sys.exit(f"FAILED: cannot reach {url}: {error.reason}")
    usage = data.get("usage") or {}
    missing = [name for name in ("prompt_tokens", "completion_tokens", "total_tokens") if name not in usage]
    print(f"Requested model : {model}")
    print(f"Returned model  : {data.get('model')}")
    print(f"Reply           : {data['choices'][0]['message']['content']!r}")
    print(f"Usage           : {usage.get('prompt_tokens')} in / {usage.get('completion_tokens')} out")
    print(f"Rate limits     : requests/min={limits['x-ratelimit-limit-requests']}, "
          f"tokens/min={limits['x-ratelimit-limit-tokens']}")
    if missing:
        sys.exit(f"FAILED: usage lacks {missing}; the runner needs these fields")
    print("OK: key, model, JSON mode and usage fields all work for the runner.")


if __name__ == "__main__":
    main()
