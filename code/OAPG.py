import argparse
import copy
import json
import re
from datetime import datetime
from pathlib import Path

from json_repair import repair_json
from tqdm import tqdm

from utils.degree import Agent


NAME_LIST = ["Grade1", "Grade2", "Grade3", "Grade4"]


class DebatePlayer(Agent):
    def __init__(
        self,
        model_name: str,
        name: str,
        temperature: float,
        openai_api_key: str,
        sleep_time: float,
    ) -> None:
        super().__init__(model_name, name, temperature, sleep_time)
        self.openai_api_key = openai_api_key


class Debate:
    def __init__(
        self,
        model_name: str = "gpt-3.5-turbo",
        temperature: float = 0,
        num_players: int = 4,
        save_file_dir: Path | None = None,
        openai_api_key: str | None = None,
        prompts_path: Path | None = None,
        max_round: int = 10,
        sleep_time: float = 0,
    ) -> None:
        self.model_name = model_name
        self.temperature = temperature
        self.num_players = num_players
        self.save_file_dir = save_file_dir
        self.openai_api_key = openai_api_key
        self.max_round = max_round
        self.sleep_time = sleep_time

        current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.save_file = {
            "start_time": current_time,
            "end_time": "",
            "model_name": model_name,
            "temperature": temperature,
            "num_players": num_players,
            "success": False,
            "final_degree": "",
            "source": "",
            "debate_topic": "",
            "players": {},
        }

        with prompts_path.open("r", encoding="utf-8") as handle:
            prompts = json.load(handle)

        self.save_file.update(prompts)
        self.init_prompt()
        self.create_agents()
        self.init_agents()

    def init_prompt(self) -> None:
        def prompt_replace(key: str) -> None:
            self.save_file[key] = (
                self.save_file[key]
                .replace("##source##", self.save_file["source"])
                .replace("##debate_topic##", self.save_file["debate_topic"])
                .replace("##round##", str(self.save_file["round"]))
                .replace("##summary##", self.save_file.get("summary", ""))
                .replace("##final_degree##", self.save_file["final_degree"])
            )

        prompt_replace("debate_topic")
        prompt_replace("final_degree")
        prompt_replace("grade1_prompt")
        prompt_replace("grade2_prompt")
        prompt_replace("grade3_prompt")
        prompt_replace("grade4_prompt")

    def create_agents(self) -> None:
        self.players = [
            DebatePlayer(
                model_name=self.model_name,
                name=name,
                temperature=self.temperature,
                openai_api_key=self.openai_api_key,
                sleep_time=self.sleep_time,
            )
            for name in NAME_LIST
        ]
        self.grade1 = self.players[0]
        self.grade2 = self.players[1]
        self.grade3 = self.players[2]
        self.grade4 = self.players[3]

    def init_agents(self) -> None:
        text = self.save_file["source"]

        def query_and_get_result(agent: DebatePlayer, ask_func_name: str) -> str:
            ask_func = getattr(agent, ask_func_name)
            response = ask_func(text)
            agent.add_memory(response)
            try:
                parsed = repair_json(response, return_objects=True)
                result = parsed.get("Evaluation result:", "")
                if result in ["Yes", "No"]:
                    return result
            except Exception as exc:
                print(f"Failed to parse model output: {exc}")
            return ""

        self.grade1_ans = query_and_get_result(self.grade1, "ask_grade1")
        self.grade2_ans = query_and_get_result(self.grade2, "ask_grade2")
        self.grade3_ans = query_and_get_result(self.grade3, "ask_grade3")
        self.grade4_ans = query_and_get_result(self.grade4, "ask_grade4")

        sequence = [
            self.grade1_ans,
            self.grade2_ans,
            self.grade3_ans,
            self.grade4_ans,
        ]
        conflict, conflict_num = check_conflict(sequence)
        self.save_file["final_degree"] = determine_final_degree(
            sequence, conflict, conflict_num
        )
        self.save_file["success"] = self.save_file["final_degree"] != "unknown"

        for player in self.players:
            self.save_file["players"][player.name] = player.memory_lst

    def save_file_to_json(self, sample_id: str) -> None:
        save_file_path = self.save_file_dir / f"{sample_id}.json"
        self.save_file["end_time"] = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        with save_file_path.open("w", encoding="utf-8") as handle:
            json.dump(self.save_file, handle, ensure_ascii=False, indent=4)

    def broadcast(self, msg: str) -> None:
        for player in self.players:
            player.add_event(msg)

    def speak(self, speaker: str, msg: str) -> None:
        if not msg.startswith(f"{speaker}: "):
            msg = f"{speaker}: {msg}"
        for player in self.players:
            if player.name != speaker:
                player.add_event(msg)

    def ask_and_speak(self, player: DebatePlayer) -> None:
        ans = player.ask()
        player.add_memory(ans)
        self.speak(player.name, ans)


def check_conflict(sequence: list[str]) -> tuple[str, str]:
    yes_positions = [i for i, value in enumerate(sequence) if value == "Yes"]
    no_positions = [i for i, value in enumerate(sequence) if value == "No"]
    if not yes_positions or not no_positions:
        return "no", ""
    if sequence == ["No", "No", "No", "Yes"]:
        return "no", ""
    if sequence == ["No", "No", "Yes", "Yes"]:
        return "no", ""
    if sequence == ["No", "Yes", "Yes", "Yes"]:
        return "no", ""
    if sequence == ["Yes", "No", "Yes", "Yes"]:
        return "yes", "3"
    if sequence == ["No", "Yes", "No", "Yes"]:
        return "yes", "4"
    if sequence == ["No", "No", "Yes", "No"]:
        return "yes", "5"
    return "yes", "unknown"


def determine_final_degree(
    sequence: list[str], conflict: str, conflict_num: str
) -> str:
    if conflict == "no":
        if all(value == "Yes" for value in sequence):
            return "1"
        if all(value == "No" for value in sequence):
            return "5"
        if sequence == ["No", "No", "No", "Yes"]:
            return "4"
        if sequence == ["No", "No", "Yes", "Yes"]:
            return "3"
        if sequence == ["No", "Yes", "Yes", "Yes"]:
            return "2"
    if conflict == "yes":
        return conflict_num
    return "unknown"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the OAPG grade-specific readability inference pipeline."
    )
    parser.add_argument(
        "-i",
        "--input-file",
        type=Path,
        default=Path("data/sample/oapg_sample.json"),
        help="JSON file containing a list of samples with text/input and label/output fields.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory used to store per-sample inference outputs.",
    )
    parser.add_argument(
        "-k",
        "--api-key",
        type=str,
        default="",
        help="Reserved API key field kept for compatibility with the original script.",
    )
    parser.add_argument(
        "-m",
        "--model-name",
        type=str,
        default="qwen2.5:72b-instruct",
        help="Logical model name written into the output metadata.",
    )
    parser.add_argument(
        "-t",
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature forwarded to the player metadata.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit for quickly testing the pipeline on the first N samples.",
    )
    return parser.parse_args()


def load_input_items(input_file: Path) -> list[dict]:
    with input_file.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError("Input file must contain a JSON list of samples.")
    return data


def extract_text(item: dict) -> str:
    for key in ("text", "input", "source"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value
    raise ValueError("Each sample must provide text in `text`, `input`, or `source`.")


def extract_label(item: dict) -> str:
    for key in ("label", "grade", "output"):
        value = item.get(key)
        if value is None:
            continue
        if isinstance(value, int):
            return str(value)
        if isinstance(value, str):
            match = re.search(r"\d+", value)
            if match:
                return match.group(0)
            if value.strip():
                return value.strip()
    raise ValueError("Each sample must provide a grade label in `label`, `grade`, or `output`.")


def main() -> None:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    config_path = script_dir / "utils" / "config.json"

    with config_path.open("r", encoding="utf-8") as handle:
        config_template = json.load(handle)

    data = load_input_items(args.input_file)
    if args.limit is not None:
        data = data[: args.limit]

    args.output_dir.mkdir(parents=True, exist_ok=True)

    for idx, item in enumerate(tqdm(data, desc="Running OAPG"), start=1):
        sentence = extract_text(item)
        label = extract_label(item)
        sample_id = f"sample_{idx:03d}"
        prompts_path = args.output_dir / f"{sample_id}-config.json"

        sample_config = copy.deepcopy(config_template)
        sample_config["source"] = sentence
        sample_config["label"] = label

        with prompts_path.open("w", encoding="utf-8") as handle:
            json.dump(sample_config, handle, ensure_ascii=False, indent=4)

        debate = Debate(
            model_name=args.model_name,
            temperature=args.temperature,
            save_file_dir=args.output_dir,
            num_players=4,
            openai_api_key=args.api_key,
            prompts_path=prompts_path,
            sleep_time=0,
        )
        debate.save_file_to_json(sample_id)


if __name__ == "__main__":
    main()
