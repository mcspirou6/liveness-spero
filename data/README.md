# Data

Datasets are not committed to this repo. They are attached as Kaggle inputs to the notebook.

## Primary: LCC-FASD

- Kaggle: https://www.kaggle.com/datasets/faber24/lcc-fasd
- Expected layout (auto-detected by `src/data.py`):

```
LCC_FASD/
  LCC_FASD_training/
    real/*.png
    spoof/*.png
  LCC_FASD_development/
    real/*.png
    spoof/*.png
  LCC_FASD_evaluation/
    real_*.png
    spoof_*.png
```

## Cross-dataset (E2)

Any second labelled dataset with folders whose names contain `real`/`live`/`genuine` and
`spoof`/`fake`/`attack`/`print`/`replay`/`screen`/`mask` works (images or videos).
Tested target: CASIA-FASD (https://www.kaggle.com/datasets/immada/casia-fasd).
