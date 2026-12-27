import json
import os
import re
from urllib.request import Request, urlopen


def chat(url, model, messages, max_tokens, key_env):
    payload = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
    headers = {"Content-Type": "application/json"}
    if os.environ.get(key_env):
        headers["Authorization"] = "Bearer " + os.environ[key_env]
    request = Request(url, json.dumps(payload).encode(), headers)
    with urlopen(request, timeout=300) as response:
        choice = json.load(response)["choices"][0]
    if choice.get("finish_reason") not in (None, "stop"):
        raise ValueError(f"Incomplete model response ({choice['finish_reason']}).")
    content = choice["message"]["content"]
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Empty model response.")
    return content.strip()


def parse_answer(response):
    response = response.strip()
    if response.startswith("{"):
        obj = json.loads(response)
        values = [
            v
            for k, v in obj.items()
            if k.rstrip(":").lower() in ("evaluation result", "final answer")
        ]
        if len(values) == 1 and values[0] in ("Yes", "No"):
            return values[0]
        raise ValueError("Expected exactly one binary decision in JSON.")
    markers = re.findall(
        r"(?:Final Answer|Evaluation result)\s*:\s*(Yes|No)\b", response, re.IGNORECASE
    )
    final = re.fullmatch(
        r"(?:Final Answer|Evaluation result)\s*:\s*(Yes|No)[.。]?",
        response.split("\n")[-1].strip(),
        re.IGNORECASE,
    )
    if not final or len({m.lower() for m in markers}) != 1:
        raise ValueError("Missing or contradictory final binary decision.")
    return final[1].capitalize()


def decode(raw):
    if not raw or any(v not in ("Yes", "No") for v in raw):
        raise ValueError("Expected a nonempty vector of Yes/No decisions.")
    corrected = list(raw)
    for i in range(len(corrected) - 2, -1, -1):
        if corrected[i + 1] == "No":
            corrected[i] = "No"
    grade = corrected.index("Yes") + 1 if "Yes" in corrected else len(corrected) + 1
    return corrected, grade
