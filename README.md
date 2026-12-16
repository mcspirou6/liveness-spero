# Liveness on a Budget

A small face anti-spoofing project. The model looks at one image of a face and decides if it is a real person or a spoof (printed photo, phone screen, replay). The model is trained on LCC-FASD, tested on a second dataset and on compressed images, and exported to run on an Android phone.

## Why I built this

I run BOOM, a dating app with more than 4,000 users on Google Play. Profile pictures are the first thing users judge, and fake pictures are a real problem. The same question appears with mobile money and SIM registration: is there a real person in front of the camera, or just a photo?

Most papers train and test on the same dataset. I wanted to see what happens with a small model on another dataset, and after the kind of compression WhatsApp does. Short answer: it gets worse. The numbers are below.

## What the code does

- trains MobileNetV3-Small or Large on LCC-FASD with PyTorch
- computes APCER, BPCER and ACER (the usual metrics for presentation attack detection, ISO/IEC 30107-3)
- tests the model on a second dataset (cross-dataset)
- tests it on JPEG compression, downscaling, WhatsApp-like re-encoding and blur
- draws Grad-CAM heatmaps and lists the errors
- exports the model to ONNX and TFLite
- runs the TFLite model in a small Flutter app on the phone

## Results

<!-- RESULTS:START -->
_To be filled after the training run (the report script writes this block)._
<!-- RESULTS:END -->

Figures are saved in `results/figures/`.

## How to run it

On Kaggle: open `notebooks/kaggle_run_all.ipynb`, attach the two datasets (see `data/README.md`), turn on the GPU and Internet in the settings, then run all the cells. It takes about one hour.

On a local machine, with the datasets in `data/`:

```bash
pip install -r requirements.txt
python -m src.train --data-root data/LCC_FASD
python -m src.run_all --data-root data/LCC_FASD --cross-root data/casia-fasd
```

Everything is written to `results/`: checkpoint, JSON metrics, figures, and a `SUMMARY.md` with the tables.

## Folders

```
configs/     training configs (JSON)
src/         data loading, metrics, model, training, evaluation, cross-dataset, gradcam, export, report
notebooks/   kaggle_run_all.ipynb
app/         Flutter app for the on-device demo
data/        datasets are not in the repo (see data/README.md)
results/     outputs of the runs (figures and metrics are kept, model files are ignored)
```

## Limitations

- binary task: real vs spoof, from a single image. No 3D masks, no video.
- one training seed, so no confidence intervals.
- the model is trained on LCC-FASD. On another dataset the error rate is much higher, which is the interesting part but also a real limitation.
- the app only center-crops the frame. There is no face detector and no challenge (blink, turn your head).
- this is a student project, not a security product.

## Data and references

- LCC-FASD: <https://csit.am/2019/proceedings/PRIP/PRIP3.pdf>, Kaggle copy used here: <https://www.kaggle.com/datasets/faber24/lcc-fasd>
- lightweight anti-spoofing baseline used for comparison: <https://github.com/kprokofi/light-weight-face-anti-spoofing>
- ISO/IEC 30107-3:2017, biometric presentation attack detection
- Howard et al., Searching for MobileNetV3, ICCV 2019
- Selvaraju et al., Grad-CAM, ICCV 2017
- Yu et al., Deep Learning for Face Anti-Spoofing: A Survey, IEEE TPAMI 2023

## License

MIT. See [LICENSE](LICENSE).
