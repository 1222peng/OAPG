import argparse
import json
import stat
from pathlib import Path

from common import onestope_passage, read_items


def text_files(folder):
    paths = [
        p
        for p in sorted(folder.iterdir(), key=lambda item: (item.name.lower(), item.name))
        if not p.name.startswith(".")
        and p.suffix.lower() == ".txt"
        and p.is_file()
        and not getattr(p.stat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_HIDDEN
    ]
    if not paths:
        raise ValueError(f"No visible text files in {folder}.")
    return paths


def read_passage(path, encoding):
    try:
        text = path.read_text(encoding=encoding).strip()
    except (UnicodeError, LookupError) as exc:
        raise ValueError(f"Cannot decode {path} as {encoding}. Check --encoding.") from exc
    if not text:
        raise ValueError(f"Empty passage in {path}.")
    return text


def onestope(root, encoding):
    corpus = root / "onestopenglish.json"
    if corpus.is_file():
        return read_items(corpus, "onestope")
    nested = root / "Texts-SeparatedByReadingLevel"
    if nested.is_dir():
        root = nested
    levels = ("Ele", "Int", "Adv")
    if (root / "Ele-Txt").is_dir():
        files = {level: text_files(root / f"{level}-Txt") for level in levels}
    else:
        files = {level: [] for level in levels}
        for path in text_files(root):
            level = path.stem.rsplit("-", 1)[-1].title()
            if level not in files:
                raise ValueError(f"Expected -ele.txt, -int.txt or -adv.txt in {path.name}.")
            files[level].append(path)
    rows, sources = [], {}
    for grade, level in enumerate(levels, 1):
        suffix = "-" + level.lower()
        for path in files[level]:
            key = path.stem[: -len(suffix)].strip()
            if not key or not path.stem.lower().endswith(suffix):
                raise ValueError(f"Expected a filename ending in {suffix}.txt in {path.parent}.")
            sources.setdefault(key, []).append(grade)
            passage = onestope_passage(read_passage(path, encoding), grade)
            rows.append({"text": passage, "label": grade, "source_id": key})
    for key, grades in sources.items():
        if grades != [1, 2, 3]:
            raise ValueError(f"OneStopEnglish source {key!r} requires exactly one file per level.")
    return rows


def cmer(root, encoding):
    rows = []
    for origin in ("train", "test"):
        for grade in range(1, 13):
            for path in text_files(root / origin / str(grade)):
                rows.append(
                    {
                        "text": read_passage(path, encoding),
                        "label": grade,
                        "source_id": path.relative_to(root).as_posix(),
                        "source_split": origin,
                    }
                )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=("onestope", "cmer"))
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--output-file", required=True, type=Path)
    parser.add_argument("--encoding", default="utf-8-sig")
    args = parser.parse_args()
    output = args.output_file
    if output.exists():
        parser.error(f"{output} already exists. Choose another --output-file.")
    load = onestope if args.dataset == "onestope" else cmer
    try:
        rows = load(args.source_dir, args.encoding)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as handle:
            json.dump(rows, handle, ensure_ascii=False, indent=2)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Imported {len(rows)} passages into {output}.")


if __name__ == "__main__":
    main()
