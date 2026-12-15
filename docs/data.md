# Data

The thesis data is not published yet. Every pipeline step reads and writes under one local data root, `data/`, which is excluded from version control. This page describes the layout of that root and where each part came from in the original research repository.

## Layout

```
data/
├── corpus/
│   └── classifications.csv        persona scores (0–5) for the 17,480 classified articles
├── neighbourhoods/
│   ├── neighbourhood_dataset.csv  one row per (anchor, rejected persona) with the anchor's 5 neighbour articles
│   └── neighbourhood_balanced.csv the rows after stratification (149 per chosen/rejected combination)
├── splits/
│   ├── v1/                        SFT, DPO, CL and validation splits used for training
│   └── v2/                        the second split; only its test split was used
├── method2/
│   ├── generated/                 preliminary hypotheses (chosen_*), questions (prompts_*), final pairs (final_*)
│   ├── curated/                   training and evaluation sets after filtering, CL sets, replay steps, rationales
│   └── validation/                data-validation judge results and the manual annotation sample
├── method1/                       the dense-retrieval comparison data and its judge results
└── experiments/
    ├── e1/ … e4/                  generated hypotheses and judge scores per experiment
    └── e5/                        the continual-learning sequences (perm1–3) and their CL metrics
```

## Provenance

Paths on the left are relative to the original research repository.

| Original path | Path under `data/` |
|---|---|
| `data/classifications.csv` | `corpus/classifications.csv` |
| `data/neighbourhood_dataset.csv` | `neighbourhoods/neighbourhood_dataset.csv` |
| `data/neighbourhood_balanced.csv` | `neighbourhoods/neighbourhood_balanced.csv` |
| `data/splits_neighbourhood/` | `splits/v1/` |
| `data/splits_neighbourhood_2/` | `splits/v2/` |
| `hypotheses/final_3/{chosen,prompts,final}_*.csv` | `method2/generated/` |
| `hypotheses/final_3/clean/` | `method2/curated/` |
| `hypotheses/final_3/data_eval/` | `method2/validation/` |
| `hypotheses/final_2/` | `method1/` |
| `hypotheses/final_3/experiment_1/` | `experiments/e1/` |
| `hypotheses/final_3/experiment_2/` | `experiments/e2/` |
| `hypotheses/final_3/experiment_3/` | `experiments/e3/` |
| `hypotheses/final_3/experiment_5/` | `experiments/e4/` |
| `hypotheses/final_3/experiment_4/` | `experiments/e5/` |

The experiment folders follow the thesis numbering. In the original repository, `experiment_4` held thesis Experiment 5 and `experiment_5` held thesis Experiment 4.

File names inside each folder are unchanged. Notebooks, rendered figures and exploratory runs (`clean/tmp/`) were not copied.

Trained adapters and checkpoints are not part of the data root.
