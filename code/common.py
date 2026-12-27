import json
import re
from pathlib import Path

DATASETS = json.loads((Path(__file__).parent / "utils/config.json").read_text(encoding="utf-8"))
STUDENT = "Qwen/Qwen2.5-7B"
TEACHER = "Qwen/Qwen2.5-72B-Instruct"
CUTOFF = 4096
MAX_NEW_TOKENS = 512
SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
HEADINGS = ("Lexical complexity", "Sentence structure", "Thematic depth")


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def grade_number(value, grades):
    if isinstance(value, str):
        match = re.fullmatch(r"(?:grade|level)?\s*([0-9]+)", value.strip(), re.IGNORECASE)
        if match:
            value = int(match[1])
    if type(value) is not int or not 1 <= value <= grades:
        raise ValueError(f"Expected an ordinal grade from 1 to {grades}, got {value!r}.")
    return value


def onestope_passage(text, label=None):
    levels = ("elementary", "intermediate", "advanced")
    first, _, body = text.partition("\n")
    header = first.strip().casefold()
    if header in levels:
        if label is not None and levels[label - 1] != header:
            raise ValueError("OneStopEnglish level header disagrees with the assigned grade.")
        text = body.strip()
    text = re.sub(
        r"[ \t]*Macmillan Publishers Ltd \d{4} NEWS LESSONS / [^/\r\n]+ / "
        r"(?:Elementary|Intermediate|Advanced)\b[ \t]*",
        " ",
        text,
    ).strip()
    if not text:
        raise ValueError("Empty OneStopEnglish passage after removing the level header.")
    return text


def read_items(path, dataset, require_label=True):
    grades = DATASETS[dataset]["grades"]
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: expected a nonempty JSON array.")
    items = []
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise TypeError(f"{path}, row {i}: expected an object.")
        text = next(
            (
                v.strip()
                for v in (row.get(k) for k in ("text", "input", "source"))
                if isinstance(v, str) and v.strip()
            ),
            None,
        )
        if not text:
            raise ValueError(f"{path}, row {i}: missing text.")
        item = {"text": text}
        for key in ("source_id", "source_split"):
            if key in row:
                item[key] = row[key]
        label = next((row[k] for k in ("label", "grade", "output") if row.get(k) is not None), None)
        if require_label or label is not None:
            try:
                item["label"] = grade_number(label, grades)
            except ValueError as exc:
                raise ValueError(f"{path}, row {i}: {exc}") from exc
        if dataset == "onestope":
            item["text"] = onestope_passage(text, item.get("label"))
        items.append(item)
    return items


def boundary_label(label, g):
    return "Yes" if label <= g else "No"


def student_prompt(text, g):
    return (
        f"You are a Grade {g} student. Assess whether the following passage is understandable "
        "for you, and justify your decision in terms of vocabulary, sentence structure, and topic.\n"
        "Write a short paragraph for each numbered point, using specific examples from the passage. "
        "Use the same Yes or No decision in the conclusion and the evaluation result.\n\n"
        "Analytical process:\n"
        f"[1] {HEADINGS[0]} – Discuss which words are familiar or difficult for your grade.\n"
        f"[2] {HEADINGS[1]} – Explain how the sentences help or hinder understanding.\n"
        f"[3] {HEADINGS[2]} – Assess the topic and the background knowledge it requires.\n"
        "Conclusion: Final Answer: <Yes or No>. <Summarize why the passage is or is not understandable.>\n"
        "Evaluation result: <Yes or No>\n\n"
        f"Passage:\n{text}"
    )
