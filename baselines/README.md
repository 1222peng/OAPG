# Baselines

The six baselines use the same environment and data split as OAPG. They run without the Qwen teacher or OAPG adapters.

## Data preparation

Follow the [installation instructions](../README.md#installation) from the repository root. If `outputs/split/` does not exist, run the [data split command](../README.md#data-preparation) first.

From the repository root, convert the existing split once.

```bash
cd baselines
python prepare.py --dataset onestopenglish --input-dir ../outputs/split
```

The converter writes the three partitions to `processed_data/onestopenglish/`. For `weebit`, `cambridge` or `cmer`, pass the corresponding dataset name and split directory.

## Training and evaluation

Run the following commands from `baselines/`. Each script trains and evaluates seeds 13, 42 and 2024 on all prepared datasets, then summarizes the results.

| Method | Command |
| --- | --- |
| BERT | `bash zeng-2024_code/run_baseline.sh` |
| Lee-2021 | `bash lee2021_code/run_all.sh` |
| Zeng-2022 | `bash zeng_soft_code/run_all.sh` |
| BERT-FP-LBL (Li-2022) | `bash li2022_code/run_all.sh` |
| InterpretARA (Zeng-2024) | `bash zeng-2024_code/run_all.sh` |
| RA2SP (Chen-2025) | `bash ra2sp_code/run_all.sh` |

The default encoders are `google-bert/bert-base-uncased` for English and `google-bert/bert-base-chinese` for Chinese. To use a local encoder, set `MODEL_NAME` to its absolute path. To select one dataset, set `DATASETS`.

```bash
DATASETS=onestopenglish bash lee2021_code/run_all.sh
```

For a single run, use the training entry point directly.

```bash
python lee2021_code/train.py --data_dir processed_data/onestopenglish --seed 42 --output_dir outputs/lee2021
python aggregate.py --output_dir outputs/lee2021
```

Each run saves accuracy, support-weighted precision, recall and F1, and quadratic weighted kappa. The summary reports percentages and the sample standard deviation across seeds.
