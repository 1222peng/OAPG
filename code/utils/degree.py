import time

import backoff
import ollama
import requests


class Agent:
    def __init__(
        self, model_name: str, name: str, temperature: float, sleep_time: float = 0
    ) -> None:
        self.model_name = model_name
        self.name = name
        self.temperature = temperature
        self.memory_lst = []
        self.sleep_time = sleep_time

    def query(self, messages: list[dict]) -> str:
        time.sleep(self.sleep_time)
        response = ollama.chat(model=self.model_name, messages=messages)
        return response["message"]["content"]

    def set_meta_prompt(self, meta_prompt: str) -> None:
        self.memory_lst.append({"role": "system", "content": meta_prompt})

    def add_event(self, event: str) -> None:
        self.memory_lst.append({"role": "user", "content": event})

    def add_memory(self, memory: str) -> None:
        self.memory_lst.append({"role": "assistant", "content": memory})
        print(f"----- {self.name} -----\n{memory}\n")

    @backoff.on_exception(backoff.expo, (requests.RequestException, ValueError), max_tries=5)
    def _ask_grade(self, port: int, text: str, temperature: float | None = None) -> str:
        payload = {
            "model": "gpt-3.5-turbo",
            "messages": [
                {"role": "system", "content": ""},
                {"role": "user", "content": text},
            ],
            "max_tokens": 512,
            "temperature": self.temperature if temperature is None else temperature,
        }
        response = requests.post(
            f"http://localhost:{port}/v1/chat/completions",
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=120,
        )
        response.raise_for_status()

        try:
            data = response.json()
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(f"Unexpected response schema from port {port}.") from exc

    def ask_grade1(self, text: str, temperature: float | None = None) -> str:
        return self._ask_grade(8000, text, temperature)

    def ask_grade2(self, text: str, temperature: float | None = None) -> str:
        return self._ask_grade(8001, text, temperature)

    def ask_grade3(self, text: str, temperature: float | None = None) -> str:
        return self._ask_grade(8002, text, temperature)

    def ask_grade4(self, text: str, temperature: float | None = None) -> str:
        return self._ask_grade(8003, text, temperature)
