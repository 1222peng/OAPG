import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from urllib.error import URLError

from common import (
    DATASETS,
    HEADINGS,
    MAX_NEW_TOKENS,
    STUDENT,
    TEACHER,
    boundary_label,
    read_items,
    write_json,
)
from qwen import encode_example, load_tokenizer
from utils.degree import chat, parse_answer

TRACE_FORMAT = "oapg-numbered-v1"
SECTION_BREAK = re.compile(
    rf"\n[ \t]*(?=\[\d+\]|\d+[.)]?[ \t]+(?:{'|'.join(HEADINGS)})|Conclusion:|Evaluation result:)",
    re.IGNORECASE,
)


def teacher_messages(prompt, g, answer):
    return [
        {
            "role": "system",
            "content": (
                f"Write from the perspective of a Grade {g} reader. The known binary answer is "
                f"{answer}. Begin with 'Analytical process:' and use the three numbered headings "
                "exactly as shown. Develop each point in several sentences grounded in the passage. "
                f"Begin the conclusion with 'Conclusion: Final Answer: {answer}.' and explain "
                f"the decision. End with a separate line reading 'Evaluation result: {answer}'."
            ),
        },
        {"role": "user", "content": prompt},
    ]


def validate_trace(trace, answer):
    if not isinstance(trace, str) or "[ERROR]" in trace or parse_answer(trace) != answer:
        raise ValueError(
            "Teacher conclusion disagrees with the boundary label or contains an error."
        )
    parts = SECTION_BREAK.split(trace.strip())
    if len(parts) != 6 or parts[0].strip().casefold() != "analytical process:":
        raise ValueError("Expected three numbered analyses, a conclusion and an evaluation result.")
    for i, heading in enumerate(HEADINGS, 1):
        if not re.match(rf"(?:\[{i}\]|{i}[.)]?)\s+{heading}\s*[-–—]\s*\S", parts[i], re.IGNORECASE):
            raise ValueError(f"Missing or misplaced analysis: {heading}.")
    if not parts[4].lower().startswith("conclusion:") or not re.fullmatch(
        rf"Evaluation result:\s*{answer}[.。]?", parts[5], re.IGNORECASE
    ):
        raise ValueError("Expected a conclusion followed by the matching evaluation result.")
    conclusion = parts[4].split(":", 1)[1].strip()
    if re.match(r"Final Answer:", conclusion, re.IGNORECASE):
        match = re.match(
            rf"Final Answer:\s*{answer}\b[.。]?\s+(.+)", conclusion, re.IGNORECASE | re.DOTALL
        )
        if not match:
            raise ValueError("Expected the decision and its justification in the conclusion.")
        conclusion = match[1]
    if not conclusion.strip():
        raise ValueError("Missing justification in the conclusion.")


def load_traces(path, rows, g, *, partial=False):
    records = []
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for i, line in enumerate(handle):
                record = json.loads(line)
                if i >= len(rows) or record["id"] != i + 1 or record["boundary"] != g:
                    raise ValueError(f"{path}: unexpected example or boundary at line {i + 1}.")
                validate_trace(record["output"], boundary_label(rows[i]["label"], g))
                records.append(record["output"])
    if not partial and len(records) != len(rows):
        raise ValueError(f"{path}: incomplete supervision. Finish data.py first.")
    return records


def audit_sample(rows, grades, seed=42):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for i, row in enumerate(rows, 1):
        groups[row["label"]].append(i)
    strata = [(g, ids) for g in range(1, grades) for ids in groups.values()]
    rng.shuffle(strata)
    strata.sort(key=lambda pair: len(pair[1]) % 5, reverse=True)
    count = round(len(rows) * (grades - 1) / 5)
    extra = count - sum(len(ids) // 5 for _, ids in strata)
    return [
        {"boundary": g, "id": i}
        for index, (g, ids) in enumerate(strata)
        for i in rng.sample(ids, len(ids) // 5 + (index < extra))
    ]


def prepare(rows, dataset, directory, model, url, student_tokenizer=STUDENT, retries=2):
    directory.mkdir(parents=True, exist_ok=True)
    meta_path = directory / "train.json"
    meta = {
        "dataset": dataset,
        "teacher": model,
        "tokenizer": student_tokenizer,
        "trace_format": TRACE_FORMAT,
        "items": rows,
    }
    if meta_path.exists():
        if json.loads(meta_path.read_text(encoding="utf-8")) != meta:
            raise ValueError(
                "Training data, model or trace format changed. Use a new output directory."
            )
    elif any(directory.iterdir()):
        raise ValueError("Choose an empty directory for new teacher outputs.")
    else:
        write_json(meta_path, meta)

    tokenizer = load_tokenizer(student_tokenizer)
    for g in range(1, DATASETS[dataset]["grades"]):
        path = directory / f"boundary_{g}.jsonl"
        done = len(load_traces(path, rows, g, partial=True))
        with path.open("a", encoding="utf-8") as handle:
            for i, row in enumerate(rows[done:], done + 1):
                answer = boundary_label(row["label"], g)
                prompt, _ = encode_example(tokenizer, row["text"], g)
                messages = teacher_messages(prompt, g, answer)
                for attempt in range(retries + 1):
                    try:
                        trace = chat(url, model, messages, MAX_NEW_TOKENS, "OAPG_TEACHER_KEY")
                        validate_trace(trace, answer)
                        encode_example(tokenizer, row["text"], g, trace)
                        break
                    except (
                        ValueError,
                        KeyError,
                        IndexError,
                        TypeError,
                        URLError,
                        TimeoutError,
                    ) as exc:
                        if attempt == retries:
                            raise RuntimeError(
                                f"Teacher failed at boundary {g}, row {i}: {exc}"
                            ) from exc
                        messages = teacher_messages(prompt, g, answer)
                        messages[0]["content"] += (
                            f" Keep the response under {240 // (attempt + 1)} words."
                            " Check the numbered headings, conclusion and final result."
                        )
                record = {"id": i, "boundary": g, "output": trace}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                if i % 50 == 0:
                    print(f"Boundary {g}: {i}/{len(rows)}")
        print(f"Boundary {g}: {len(rows)} verified traces ({done} reused).")

    audit = directory / "audit_sample.json"
    if not audit.exists():
        write_json(audit, audit_sample(rows, DATASETS[dataset]["grades"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument(
        "--train-file", type=Path, required=True, help="Labeled training split only"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--teacher-model", default=TEACHER)
    parser.add_argument("--student-tokenizer", default=STUDENT)
    parser.add_argument("--teacher-url", default="http://127.0.0.1:8000/v1/chat/completions")
    args = parser.parse_args()
    rows = read_items(args.train_file, args.dataset)
    prepare(
        rows,
        args.dataset,
        args.output_dir,
        args.teacher_model,
        args.teacher_url,
        args.student_tokenizer,
    )


if __name__ == "__main__":
    main()
