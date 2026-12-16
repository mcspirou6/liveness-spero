# Results summary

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
