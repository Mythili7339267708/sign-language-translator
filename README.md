# Sign Language to Speech Translator

A real-time hand-gesture recognition system that converts gestures captured by a webcam into spoken **Tamil** or **English**.

## Overview

The application detects hand landmarks from a live webcam feed, classifies the gesture with a machine learning model trained on a custom gesture vocabulary, and speaks the recognized phrase using translation and text-to-speech APIs.

## Pipeline

```
Webcam -> MediaPipe hand landmarks -> Feature normalization -> Random Forest classifier
       -> Majority vote over 15 frames -> English phrase -> Tamil translation -> Text-to-speech
```

1. **Landmark extraction:** MediaPipe Hands detects up to two hands and returns 21 3D landmarks per hand.
2. **Feature engineering:** Landmarks are translated so the wrist is the origin and scaled by the largest coordinate, giving a 126-value feature vector that does not depend on hand position or distance from the camera.
3. **Classification:** A Random Forest classifier predicts the gesture for each frame.
4. **Temporal smoothing:** A word is accepted only when it wins a majority vote over the last 15 frames with sufficient confidence, which removes flicker.
5. **Translation and speech:** The phrase is translated to Tamil with `deep-translator` and spoken with Google Text-to-Speech (`gTTS`). Translations are cached to speed up repeated phrases.

## Gestures

Vocabulary: `hello`, `yes`, `no`, `thank_you`, `please`, `water`, `help`, plus a `none` class for idle or transitional hand poses.

## Model Performance

A Random Forest classifier achieved **72% frame-level test accuracy** across 8 classes (7 gestures plus a `none` class) on 271 held-out samples.

| Metric | Value |
|---|---|
| Test accuracy | 72% |
| Test samples | 271 |
| Classes | 8 |
| Metrics reported | Precision, recall, F1-score per class, confusion matrix |

**Evaluation method:** The data is split into blocks of 15 consecutive frames, and every fifth block is held out for testing. This prevents near-identical neighbouring frames from appearing in both training and test sets, which would inflate the score.

**Observations:** Gestures with distinct hand shapes (for example `hello` and `no`) are recognized reliably. Most errors occur between visually similar gestures, such as `help` / `please` and `water` / `yes`.

**Real-time behaviour:** The live application applies a majority vote over 15 frames, which filters out most single-frame errors, so practical performance is better than the frame-level score suggests. This has not been formally measured.

**Planned improvements:** Replace confusable gestures with more distinct hand shapes, collect more samples across different lighting conditions and users, and evaluate on signers not present in the training data.

## Getting Started

**Requirements:** Python 3.9-3.11, a webcam, and an internet connection for translation and speech.

```bash
git clone https://github.com/Mythili7339267708/sign-language-translator.git
cd sign-language-translator
pip install mediapipe opencv-python numpy pandas scikit-learn joblib Pillow gTTS deep-translator pygame
python live.py
```

### Controls

| Key | Action |
|---|---|
| Enter | Translate and speak the current sentence |
| t | Switch between Tamil and English speech |
| Backspace | Remove the last word |
| c | Clear the sentence |
| q | Quit |

## Training Your Own Gestures

```bash
python collect.py <label>   # press s to start/stop recording, about 200 frames per gesture
python train.py             # trains the model and saves model.pkl
```

## Project Structure

| File | Purpose |
|---|---|
| `features.py` | MediaPipe landmark extraction and normalization |
| `collect.py` | Records labelled landmark samples from the webcam |
| `train.py` | Trains and evaluates the classifier, saves `model.pkl` |
| `live.py` | Real-time recognition, translation and speech |
| `convert.py` | Converts video datasets into landmark samples (used in early experiments) |

## Limitations

- Recognizes **static** gestures only; signs that depend on movement are not supported.
- Uses a small custom gesture vocabulary and is **not** a full sign language such as Indian Sign Language.
- Trained on data from a single signer, so accuracy may drop for other users without extra data.
- Translation and speech require an internet connection.

## Future Work

- Sequence models (LSTM or Transformer) over landmark sequences to support moving signs.
- Training on a larger, multi-signer dataset for Indian Sign Language.
- Offline translation and text-to-speech.

## Tech Stack

Python, MediaPipe, OpenCV, scikit-learn, NumPy, pandas, gTTS, deep-translator, pygame