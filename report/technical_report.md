# Liveness on a Budget: In-Domain, Corruption and Cross-Dataset Evaluation of a Lightweight Face Anti-Spoofing Model

**AKPO Toyin Spéro Mériem** · December 2026

Code, data outputs and figures: `github.com/mcspirou6/liveness-spero`

## Abstract

Face anti-spoofing is a trust primitive for mobile verification, yet lightweight models are usually reported on a single benchmark. I train MobileNetV3-Small (1.52 M parameters, 128×128 input) on LCC-FASD and evaluate it with ISO/IEC 30107-3 metrics. On the official test split (314 real, 7,266 spoof) it reaches ACER 0.0851, APCER 0.0842, BPCER 0.0860 and AUC 0.9673. Under simulated mobile degradations ACER rises from 0.0851 (clean) to 0.1236 at JPEG quality 30, with errors shifting toward false rejection of real faces. On CASIA-FASD test frames (300 real / 300 spoof) performance collapses to near chance (ACER 0.4367, AUC 0.5096). Grad-CAM highlights border and background regions. Code, evaluation results, export scripts and the Flutter demo source are released in the repository.

## 1. Introduction

BOOM, a dating app I built for the Beninese market and published on Google Play, has more than 4,000 users. Profile pictures are the first thing users judge, and fake pictures are a real problem. The same question appears in mobile money and SIM registration: is there a real person in front of the camera, or just a photo or a screen? Single-frame face anti-spoofing addresses this question, and in low-bandwidth markets it has to run on cheap phones and on images that have been compressed and recompressed by messaging apps.

Most lightweight anti-spoofing models are trained and tested on the same dataset. That number alone does not tell us how the model behaves on another capture setup, or after WhatsApp-style degradation. This report studies that gap with a deliberately small, reproducible pipeline. The contributions are: (1) a reproducible MobileNetV3-Small baseline on LCC-FASD with ISO/IEC 30107-3 metrics; (2) a mobile-degradation robustness suite; (3) a cross-dataset evaluation on CASIA-FASD, reported honestly as a negative result; (4) a Grad-CAM error analysis; and (5) ONNX and TFLite exports plus a Flutter Android demo.

## 2. Related work

**LCC-FASD.** The Large Crowdcollected Facial Anti-Spoofing Dataset [1] was collected with crowd workers and targets replay attacks recorded and played back on a wide range of devices. It contains 1,942 genuine images and 16,885 fake faces. The Kaggle copy used here [7] provides official training, development and evaluation splits; the counts I used are in Table 1.

**Lightweight anti-spoofing.** The `light-weight-face-anti-spoofing` repository [2] provides MobileNetV2/V3 pipelines on several datasets. Its public table reports MobileNetV3-Small on LCC-FASD at AUC 0.889 and ACER 19.69%, and MobileNetV3-Large at AUC 0.921 and ACER 16.33%. Those numbers come from a different pipeline (face-detector preprocessing, a different model variant and training recipe, OpenVINO), so they are context rather than a controlled baseline; this report does not claim to outperform them.

**Metrics.** ISO/IEC 30107-3 [3] defines APCER (attack presentations accepted as bona fide) and BPCER (bona fide presentations rejected as attacks), with ACER as their average. AUC and EER are threshold-free summaries. Because spoof images dominate LCC-FASD, accuracy is misleading and ACER/AUC are the metrics discussed below.

**Models and explanations.** MobileNetV3 [4] provides small, mobile-oriented convolutional backbones. Grad-CAM [5] highlights input regions that most influence a prediction. For a broader overview of face anti-spoofing, see [6].

## 3. Method and experimental setup

### 3.1 Data

Table 1 lists the LCC-FASD splits used for training, checkpoint selection and testing. For the cross-dataset study I used the test portion of the CASIA-FASD Kaggle copy [7], which stores extracted video frames as PNG files under `test/live` (10,128 frames) and `test/spoof` (55,658 frames).

| Split | Real | Spoof | Total | Role |
|---|---:|---:|---:|---|
| LCC-FASD training | 1,223 | 7,076 | 8,299 | fit |
| LCC-FASD development | 405 | 2,543 | 2,948 | checkpoint selection |
| LCC-FASD evaluation | 314 | 7,266 | 7,580 | in-domain test |
| CASIA-FASD test | 300 (sampled) | 300 (sampled) | 600 | unseen domain |

### 3.2 Preprocessing and model

Images are opened as RGB, resized to 128×128 and normalised with ImageNet mean and standard deviation. Training adds RandomResizedCrop (scale 0.8–1.0, ratio 0.9–1.1), horizontal flip (p = 0.5), colour jitter (brightness, contrast and saturation 0.2; hue 0.02) and random erasing (p = 0.2). Evaluation uses resize and normalisation only.

The model is torchvision MobileNetV3-Small with ImageNet weights (`IMAGENET1K_V1`), 1,519,906 parameters after replacing the classifier with a two-class head (`real`, `spoof`). Training uses class-weighted cross-entropy (weights inversely proportional to class frequency) with label smoothing 0.1, AdamW (learning rate 3×10⁻⁴, weight decay 10⁻⁴), cosine annealing for 12 epochs, batch size 64 and seed 42. The checkpoint with the lowest development ACER is kept; ACER at threshold 0.5 is used for selection.

### 3.3 Metrics

Scores are the softmax probability of the spoof class and the decision threshold is 0.5 unless stated otherwise. APCER is the fraction of spoof images scored below 0.5; BPCER is the fraction of real images scored at or above 0.5; ACER is their mean; EER is computed by sweeping the threshold; AUC is the rank-based area under the ROC curve.

### 3.4 Corruption suite

Corruptions are applied to the native-resolution image before resizing, so they simulate capture and sharing artefacts rather than tensor noise. The nine conditions are: `clean`; JPEG re-encoding at quality 90, 70, 50 and 30; downscaling to half or quarter resolution and upscaling back; a WhatsApp-like condition (half resolution, JPEG quality 60, upscaled back); and Gaussian blur with radius 1.5. All other evaluation settings are unchanged.

### 3.5 Cross-dataset protocol

A generic folder scanner finds class directories by name (`live`/`real`/`genuine` and `spoof`/`fake`/`attack`/`print`/`replay`/`screen`/`mask`) and selects the test split when present. From CASIA-FASD I sampled 300 real and 300 spoof frames at random (seed 42), frame-level, and evaluated the LCC-FASD checkpoint without any retraining or adaptation. Frames from the same video can therefore appear more than once; this is a limitation of the frame-level sample.

### 3.6 Export and demo

The best checkpoint is exported to ONNX (opset 13) and TFLite (via the LiteRT Torch converter in a separate Kaggle kernel with the training kernel's output attached). The Flutter app in `app/` captures a camera frame, center-crops it, applies the same normalisation, runs the TFLite model on-device and displays LIVE/SPOOF with p(spoof).

## 4. Results

### 4.1 Training

Training ran on a Kaggle Tesla T4 (PyTorch 2.11.0+cu130, Python 3.13) and took 1,855.8 s (about 31 minutes). The best checkpoint was epoch 8 of 12. On the development split it reached ACER 0.0771 (APCER 0.0578, BPCER 0.0963), EER 0.0840, AUC 0.9659 and accuracy 0.9369.

### 4.2 In-domain test (E1)

Table 2 reports the official LCC-FASD evaluation split. The model reaches ACER 0.0851, AUC 0.9673, and correctly classifies 6,941 of 7,580 images.

| Metric | Value |
|---|---:|
| ACER | 0.0851 |
| APCER | 0.0842 |
| BPCER | 0.0860 |
| EER | 0.0860 |
| AUC | 0.9673 |
| Accuracy | 0.9157 |
| Confusion (TN / FP / FN / TP) | 287 / 27 / 612 / 6,654 |

<img src="../results/figures/roc_curve.png" alt="ROC curve on LCC-FASD test" style="width:46%;">

*Figure 1. ROC curve on the LCC-FASD evaluation split (AUC 0.9673).*

Accuracy deserves a comment: because 7,266 of 7,580 test images are spoof, always predicting “spoof” already yields 0.9586 accuracy, so the reported accuracy of 0.9157 is below that trivial baseline even though ACER and AUC are good. The model makes more false accepts of spoof images (612) than false rejects of real images (27) at threshold 0.5.

### 4.3 Robustness to mobile-style degradations (E3)

Table 3 and Figure 2 summarise the nine conditions. ACER stays between 0.0851 and 0.1236. The worst condition is JPEG quality 30 (ACER 0.1236, AUC 0.9446); WhatsApp-like re-encoding gives 0.1156 and blur 0.1064.

| Condition | ACER | APCER | BPCER | AUC |
|---|---:|---:|---:|---:|
| clean | 0.0851 | 0.0842 | 0.0860 | 0.9673 |
| jpeg_q90 | 0.0917 | 0.0815 | 0.1019 | 0.9661 |
| jpeg_q70 | 0.0972 | 0.0734 | 0.1210 | 0.9607 |
| jpeg_q50 | 0.1057 | 0.0648 | 0.1465 | 0.9530 |
| jpeg_q30 | 0.1236 | 0.0562 | 0.1911 | 0.9446 |
| down2 | 0.0858 | 0.0760 | 0.0955 | 0.9652 |
| down4 | 0.1061 | 0.0530 | 0.1592 | 0.9585 |
| whatsapp | 0.1156 | 0.0625 | 0.1688 | 0.9494 |
| blur | 0.1064 | 0.0504 | 0.1624 | 0.9573 |

<img src="../results/figures/robustness.png" alt="ACER under corruption conditions" style="width:62%;">

*Figure 2. ACER under each corruption condition on the LCC-FASD test split (lower is better).*

The average hides an asymmetric effect. As compression gets stronger, APCER falls (0.0842 clean → 0.0562 at JPEG quality 30) while BPCER rises (0.0860 → 0.1911). In other words, spoofs remain detected, but real faces are rejected more often. The AUC drops only from 0.9673 to 0.9446, suggesting that the ranking degrades modestly while the fixed 0.5 threshold becomes less well calibrated for degraded real images.

### 4.4 Cross-dataset evaluation (E2)

On 300 real and 300 spoof CASIA-FASD test frames, the same checkpoint performs close to chance: ACER 0.4367, AUC 0.5096, accuracy 0.5633 (Table 4, Figure 3). APCER is 0.5733 and BPCER is 0.3000; the model accepts more than half of the attacks and rejects 30% of real faces.

| Metric | Value |
|---|---:|
| ACER | 0.4367 |
| APCER | 0.5733 |
| BPCER | 0.3000 |
| EER | 0.4967 |
| AUC | 0.5096 |
| Accuracy | 0.5633 |
| Confusion (TN / FP / FN / TP) | 210 / 90 / 172 / 128 |

<img src="../results/figures/cross_roc.png" alt="Cross-dataset ROC curve" style="width:40%;">

*Figure 3. ROC curve on CASIA-FASD test frames (AUC 0.5096). The curve follows the diagonal.*

This is the main finding of the project. The model separates real and spoof images on LCC-FASD (ACER 0.0851) but not on CASIA-FASD (ACER 0.4367): a 35.2-point ACER gap and an AUC indistinguishable from random on this sample. In-domain performance is therefore not evidence of a general liveness detector. The evaluation ran locally on CPU in 4.9 s (`results/cross_dataset.json`).

### 4.5 Error analysis and Grad-CAM (E4)

The error scan covers the first 400 test images in file order: all 314 real images and the first 86 spoof images. It finds 29 errors. Because the whole real class is included, 27 of them are the false rejects reported in Table 2 (BPCER), with p(spoof) up to 0.79; the remaining 2 are spoof images accepted as real.

<img src="../results/figures/gradcam.png" alt="Grad-CAM examples" style="width:52%;">

*Figure 4. Four examples: two rejected real images (top rows, errors) and two correctly detected spoof images (bottom rows). Left: input; right: Grad-CAM overlay for the predicted class.*

Figure 4 is qualitative and covers four images only. In the second and third rows the strongest activations are on the right image edge and top-right corner/background rather than on the face; in the fourth row activation concentrates on the hair and sides. This is consistent with the cross-dataset failure: the network can rely on boundary or background cues that exist in LCC-FASD but do not transfer to another capture setup. A quantitative shortcut analysis is left for future work.

### 4.6 Export and demo (E5)

The ONNX export is 5.81 MB with NCHW input `[1, 3, 128, 128]`; the TFLite export is 5.90 MB. Both were produced from the same checkpoint. The Flutter app source in `app/` reads the input layout from the TFLite tensor, applies the training normalisation and shows `LIVE`/`SPOOF` with p(spoof). On-device latency was not measured as part of the automated run and is not claimed here.

## 5. Discussion

**Same-dataset numbers are not enough.** The in-domain ACER (0.0851) is low, but the cross-dataset ACER (0.4367) and AUC (0.5096) show that the decision rule does not transfer. The Grad-CAM examples suggest that part of the model's evidence lies in image borders and background. A rigorous benchmark for mobile liveness should therefore include an unseen dataset and degraded images, not only a random split of one dataset.

**Asymmetry under corruption.** Stronger compression shifts errors toward rejecting real users (BPCER 0.1911 at JPEG quality 30) while keeping attack acceptance low (APCER 0.0562). For a dating app or a payment flow this is the safer direction (fewer impersonations, more legitimate users asked to retry), but it hurts usability. The drop in AUC is smaller than the rise in ACER, which points to threshold recalibration per capture condition as a simple next step; I did not test that here.

**Comparison with the published reference.** The reference table in [2] reports MobileNetV3-Small on LCC-FASD at ACER 19.69% and AUC 0.889. My in-domain numbers are lower, but the pipelines differ in face-detector preprocessing, model variant, training recipe and evaluation code, so this is not a controlled comparison and should not be read as “state of the art”. It mainly shows that protocol details change numbers by a large margin.

**What could close the gap.** Training on several datasets, stronger domain-generalisation objectives, face-detector alignment and augmentation with realistic capture artefacts are plausible directions; this project does not test them.

## 6. Limitations and ethics

- The task is binary (real vs spoof) on a single image; there is no 3D mask, video or challenge-response and no face detector.
- One training seed was used, so no confidence intervals are reported.
- The cross-dataset sample is 300 random frames per class from CASIA-FASD, sampled at frame level rather than one frame per video; frames from the same video can appear several times.
- Grad-CAM evidence is a qualitative observation on four images.
- Only public datasets were used. The app runs inference on-device and uploads no image, but the project is a student benchmark, not a security product.

## 7. Reproducibility

All code is in the public repository. `src/run_all.py` runs the stages (train, evaluate, robustness, cross, Grad-CAM, export, report) and writes JSON metrics plus `SUMMARY.md`; `src/report.py` regenerates the summary and the README results block from those JSON files.

```bash
python -m src.run_all --data-root data/LCC_FASD --cross-root data/casia-fasd
```

The training, robustness, Grad-CAM and ONNX stages ran on Kaggle (Tesla T4, Python 3.13.16, PyTorch 2.11.0+cu130; kernel `mcspirou/notebookcffa667b97`). The cross-dataset stage was run locally on CPU against the extracted CASIA-FASD test frames (`data/casia-fasd`, 300 images per class, seed 42). TFLite export ran in a separate Kaggle kernel (`mcspirou/liveness-on-a-budget-tflite-export`) with the converter installed there. Every number in this report is read from `results/*.json`.

## 8. References

[1] D. Timoshenko, K. Simonchik, V. Shutov, P. Zhelezneva, V. Grishkin. “Large Crowdcollected Facial Anti-Spoofing Dataset.” 2019. https://csit.am/2019/proceedings/PRIP/PRIP3.pdf

[2] kprokofi. “light-weight-face-anti-spoofing.” https://github.com/kprokofi/light-weight-face-anti-spoofing

[3] ISO/IEC 30107-3:2017. Biometrics — Presentation attack detection — Part 3: Testing and reporting.

[4] A. Howard, M. Sandler, G. Chu, L.-C. Chen, B. Chen, M. Tan, W. Wang, Y. Zhu, R. Pang, V. Vasudevan, Q. V. Le, H. Adam. “Searching for MobileNetV3.” ICCV 2019.

[5] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, D. Batra. “Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.” ICCV 2017.

[6] Z. Yu, Y. Qin, X. Li, C. Zhao, Z. Lei, G. Zhao. “Deep Learning for Face Anti-Spoofing: A Survey.” IEEE TPAMI, 2022. doi:10.1109/TPAMI.2022.3215850

[7] Kaggle dataset copies: `faber24/lcc-fasd` (LCC-FASD) and `immada/casia-fasd` (CASIA-FASD test frames).
