# Baselines

This directory collects the baseline implementations used for comparison with **OAPG**.

## Included Baselines

| Directory | Method |
| --- | --- |
| `lee2021_code` | Lee et al. (2021) hybrid readability pipeline |
| `li2022_code` | Li et al. (2022) feature-projection + length-balanced loss |
| `ra2sp_code` | RA2SP |
| `zeng_soft_code` | Zeng et al. soft-label ordinal regression |
| `zeng-2024_code` | InterpretARA / plain-BERT comparison utilities |

## Common Pattern

Most baseline folders provide the same entry points:

- `train.py`: run one dataset with one seed
- `run_all.sh`: launch all datasets across the default seed set
- `aggregate.py`: summarize multi-seed results
- `requirements.txt`: method-specific dependencies

Several scripts assume a processed dataset layout under a path like:

```text
baselines/processed_data/<dataset_name>/
```

and write outputs to method-specific folders such as:

- `outputs_li2022`
- `outputs_ra2sp`
- `outputs_zeng_soft`
- `outputs_baseline`

## Notes

- The baseline directories are kept close to their runnable structure so reviewers can inspect implementation details without additional packaging layers.
- Temporary caches and generated logs are excluded from version control.
- Folder names follow the naming already used inside the provided code.
