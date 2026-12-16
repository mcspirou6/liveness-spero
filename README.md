# Liveness on a Budget

A small face anti-spoofing project. The model looks at one image of a face and decides if it is a real person or a spoof (printed photo, phone screen, replay). The model is trained on LCC-FASD, tested on a second dataset (CASIA-FASD) and on compressed images, and exported to run on an Android phone.

## Why I built this

I run BOOM, a dating app with more than 4,000 users on Google Play. Profile pictures are the first thing users judge, and fake pictures are a real problem. The same question appears with mobile money and SIM registration: is there a real person in front of the camera, or just a photo?

Most papers train and test on the same dataset. I wanted to see what happens with a small model on another dataset, and after the kind of compression WhatsApp does. Short answer: on the same dataset it works well, under compression it degrades slowly, and on another dataset it does not work at all. The numbers are below.

## What the code does

- trains MobileNetV3-Small or Large on LCC-FASD with PyTorch
- computes APCER, BPCER and ACER (the usual metrics for presentation attack detection, ISO/IEC 30107-3)
- tests the model on a second dataset (cross-dataset)
- tests it on JPEG compression, downscaling, WhatsApp-like re-encoding and blur
- draws Grad-CAM heatmaps and lists the errors
- exports the model to ONNX and TFLite
- runs the TFLite model in a small Flutter app on the phone

## Results

Full technical report (6 pages, PDF): [`report/Liveness_on_a_Budget_Report.pdf`](report/Liveness_on_a_Budget_Report.pdf).

In plain words:

- **LCC-FASD test (same dataset):** ACER **8.51%** (APCER 8.42%, BPCER 8.60%) and AUC 0.9673, on 314 real and 7,266 spoof images. Accuracy is 91.57%, which looks good but is actually lower than always saying "spoof" (95.86%), because 96% of the test set is spoof. That is why I report ACER and AUC.
- **Compression and mobile-style degradation:** the model holds reasonably well. ACER goes from 8.51% (clean) to 12.36% at JPEG quality 30, which is the worst case; WhatsApp-like re-compression gives 11.56%. When the image gets worse, the model rejects more real images (BPCER rises from 8.60% to 19.11% at JPEG 30) while fewer spoofs pass (APCER drops from 8.42% to 5.62%).
- **Unseen dataset (CASIA-FASD test frames, 300 real / 300 spoof): it does not transfer.** ACER **43.67%**, AUC **0.5096**, which is close to random. The model learned cues that separate real and spoof on LCC-FASD, but those cues do not carry over to another dataset. This is the most important negative result of the project: a good same-dataset score is not evidence of a general liveness detector.
- **Error analysis:** the scan covers the first 400 test images (all 314 real images plus the first 86 spoof images). It found 29 errors: 27 real images rejected as spoof (up to p(spoof)=0.79) and 2 spoof images accepted as real. Examples and Grad-CAM maps are in `results/figures/gradcam.png`.
- **Export:** ONNX (5.81 MB) and TFLite (5.90 MB) both work. The Flutter demo app that runs the TFLite file is in `app/`.

<!-- RESULTS:START -->
_Auto-generated on 2026-12-16T20:08:19Z from `results/*.json`. Do not edit by hand._

### Training (LCC-FASD, dev split)

- Backbone: `mobilenet_v3_small` (1,519,906 params, pretrained=True)
- Best epoch: 8 / 12 — best dev ACER **0.0771**
- Training time: 1855.8 s

### E1 — Test set: LCC-FASD evaluation (314 real / 7266 spoof)

| ACER | APCER | BPCER | EER | AUC | Accuracy |
|---|---|---|---|---|---|
| **0.0851** | 0.0842 | 0.0860 | 0.0860 | 0.9673 | 0.9157 |

Confusion matrix at threshold 0.5: TN=287 FP=27 FN=612 TP=6654

### E3 — Robustness to mobile-style corruptions (LCC-FASD test)

| Condition | ACER | APCER | BPCER | AUC |
|---|---|---|---|---|
| clean | 0.0851 | 0.0842 | 0.0860 | 0.9673 |
| jpeg_q90 | 0.0917 | 0.0815 | 0.1019 | 0.9661 |
| jpeg_q70 | 0.0972 | 0.0734 | 0.1210 | 0.9607 |
| jpeg_q50 | 0.1057 | 0.0648 | 0.1465 | 0.9530 |
| jpeg_q30 | 0.1236 | 0.0562 | 0.1911 | 0.9446 |
| down2 | 0.0858 | 0.0760 | 0.0955 | 0.9652 |
| down4 | 0.1061 | 0.0530 | 0.1592 | 0.9585 |
| whatsapp | 0.1156 | 0.0625 | 0.1688 | 0.9494 |
| blur | 0.1064 | 0.0504 | 0.1624 | 0.9573 |

### E2 — Cross-dataset evaluation (unseen domain, 300 real / 300 spoof)

| ACER | APCER | BPCER | EER | AUC |
|---|---|---|---|---|
| **0.4367** | 0.5733 | 0.3000 | 0.4967 | 0.5096 |

Source: `data/casia-fasd` (split=auto, videos=0, sampling=none).

### E4 — Error analysis (first 400 test images)

- Misclassified: 29 / 400 (0.0725)
- Grad-CAM grid: `results/figures/gradcam.png`

### E5 — Model export

- ONNX: ok (5.81 MB)
- TFLite: ok (5.9 MB)

<!-- RESULTS:END -->

Figures are saved in `results/figures/`.

## How to run it

On Kaggle: open `notebooks/kaggle_run_all.ipynb`, attach the two datasets (see `data/README.md`), turn on the GPU and Internet in the settings, then run all the cells. The run takes about 50 minutes on a Tesla T4.

On a local machine, with the datasets in `data/`:

```bash
pip install -r requirements.txt
python -m src.run_all --data-root data/LCC_FASD --cross-root data/casia-fasd
```

Each stage can also be run alone: `python -m src.train`, `src.evaluate`, `src.cross_dataset`, `src.gradcam`, `src.export`, `src.report` (all take `--help`). The TFLite export needs the separate `ai-edge-torch` (LiteRT-Torch) converter, which I installed in a second Kaggle kernel (`notebooks/kaggle_export_tflite.ipynb`) with the training kernel's output attached. `src.export` writes ONNX and TFLite if the converter is available.

Everything is written to `results/`: checkpoint, JSON metrics, figures, and a `SUMMARY.md` with the tables.

### Test one image

With `results/best.pt` present (it is ignored by git and produced by training):

```bash
python -m src.predict --image path/to/photo.jpg
# path/to/photo.jpg: p(spoof)=0.0740 -> REAL
```

`--image` accepts several paths; `--json` prints machine-readable output. This is a smoke test, not a product: frame or crop the face as in the training data (no face detector), and the model is close to chance on CASIA-FASD, so one good-looking result on a photo proves nothing about generalisation.

## Folders

```
configs/     training configs (JSON)
src/         data loading, prediction, metrics, model, training, evaluation, cross-dataset, gradcam, export, report
notebooks/   kaggle_run_all.ipynb, kaggle_export_tflite.ipynb
app/         Flutter app for the on-device demo
report/      technical report (PDF) and its markdown source
data/        datasets are not in the repo (see data/README.md)
results/     outputs of the runs (figures and metrics are kept, model files are ignored)
```

## Limitations

- binary task: real vs spoof, from a single image. No 3D masks, no video.
- one training seed, so no confidence intervals.
- the model is trained on LCC-FASD. On CASIA-FASD it is close to chance, so the in-domain numbers do not show that it would work on a new population or a new type of attack.
- the cross-dataset sample is 300 random test frames per class; frames from the same video can appear more than once.
- the numbers are not directly comparable to published LCC-FASD results, because the train/dev/test protocol, preprocessing and class weighting differ.
- the app only center-crops the frame. There is no face detector and no challenge (blink, turn your head).
- this is a student project, not a security product.

## Data and references

- LCC-FASD: <https://csit.am/2019/proceedings/PRIP/PRIP3.pdf>, Kaggle copy used here: <https://www.kaggle.com/datasets/faber24/lcc-fasd>
- CASIA-FASD (cross-dataset test): <https://www.kaggle.com/datasets/immada/casia-fasd>
- lightweight anti-spoofing baseline used for comparison: <https://github.com/kprokofi/light-weight-face-anti-spoofing>
- ISO/IEC 30107-3:2017, biometric presentation attack detection
- Howard et al., Searching for MobileNetV3, ICCV 2019
- Selvaraju et al., Grad-CAM, ICCV 2017
- Yu et al., Deep Learning for Face Anti-Spoofing: A Survey, IEEE TPAMI, 2022, doi:10.1109/TPAMI.2022.3215850

## License

MIT. See [LICENSE](LICENSE).
