# One Adapter Per Grade (OAPG)

## Method

OAPG trains one LoRA adapter per reading-level boundary on a frozen Qwen2.5-7B backbone. Each adapter assesses vocabulary, syntax and thematic depth to decide whether a reader at its level can understand the passage. OAPG evaluates all boundaries, resolves conflicts from higher to lower levels and returns the first level that accepts the passage, or the highest level if none does.

## Installation

Use Bash on Linux with Python 3.12. Run the commands from the repository root. OAPG requires one visible BF16-capable NVIDIA GPU.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Data preparation

OneStopEnglish is included. See [dataset access and licenses](data/README.md) for all four datasets.

Create the split once for OAPG and all baselines. The three versions of each article stay in the same partition.

```bash
python code/split.py --dataset onestope --input-file data/onestopenglish/onestopenglish.json --output-dir outputs/split
```

For OAPG, serve `Qwen/Qwen2.5-72B-Instruct` at `http://127.0.0.1:8000/v1/chat/completions` or pass an OpenAI-compatible endpoint to `data.py` with `--teacher-url`.

```bash
python code/data.py --dataset onestope --train-file outputs/split/train.json --output-dir outputs/traces
```

## Training

Train all three seeds on the same split and teacher responses.

```bash
for seed in 13 42 2024; do
    python code/train.py --traces-dir outputs/traces --output-dir "outputs/adapters${seed}" --seed "$seed"
done
```

## Inference

```bash
for seed in 13 42 2024; do
    python code/OAPG.py --dataset onestope --adapters-dir "outputs/adapters${seed}" --input-file outputs/split/test.json --output-dir "outputs/test${seed}"
done
```

## Evaluation

```bash
python code/evaluate.py --input-dir outputs/test13 outputs/test42 outputs/test2024
```

## Baselines

| Method | Approach |
| --- | --- |
| BERT | Predicts the reading level directly from a document representation. |
| Lee-2021 | Combines BERT class probabilities with handcrafted linguistic features. |
| Zeng-2022 | Adapts BERT to the corpus and learns from ordinal soft labels. |
| BERT-FP-LBL (Li-2022) | Projects linguistic features and balances the loss by document length. |
| InterpretARA (Zeng-2024) | Combines document, segment and linguistic representations. |
| RA2SP (Chen-2025) | Predicts a sequence of binary decisions to determine the reading level. |

See the [baseline README](baselines/README.md) for training and evaluation commands.
