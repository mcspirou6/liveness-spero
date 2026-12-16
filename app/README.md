# Phone demo (Flutter + TFLite)

Small Android app for the demo: the camera opens, you tap **Check**, and the model says `LIVE` or `SPOOF` with `p(spoof)` and the inference time. Everything runs on the phone, no image is uploaded.

## What you need

- Flutter 3.x and the Android SDK
- an Android phone with USB debugging on (or the emulator)
- `results/model.tflite` from the Kaggle run

## Build

From the repo root, in PowerShell:

```powershell
flutter create --org com.mcspirou --project-name liveness_demo --platforms android app_tmp

copy app\lib\main.dart app_tmp\lib\main.dart
copy app\pubspec.yaml app_tmp\pubspec.yaml
mkdir app_tmp\assets
copy results\model.tflite app_tmp\assets\liveness_mobilenetv3.tflite

cd app_tmp
flutter pub get
flutter build apk --release
flutter install
```

The APK is in `app_tmp\build\app\outputs\flutter-apk\app-release.apk`.

If `flutter pub get` fails on a package version, let Flutter choose the versions itself:

```powershell
flutter pub add camera tflite_flutter image
flutter pub get
```

## Recording the demo

1. Open the app, show the camera preview with your face in the middle.
2. Tap **Check** on your face: green `LIVE`.
3. Point the camera at a printed photo or at a face on a laptop screen: red `SPOOF`.
4. Show the same photo after sending it through WhatsApp: still `SPOOF`.
5. End on the results table in the README.

One minute is enough. Record with the Android screen recorder or `scrcpy`.

## Notes

- The app center-crops the frame. There is no face detector, so keep the face in the middle.
- The input layout is read from the model: NHWC `[1,128,128,3]` and NCHW `[1,3,128,128]` both work.
- This is a demo for a student project, not a security product.
