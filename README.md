# Sign Language to Speech Translator

Real-time hand-gesture recognizer that speaks the result in Tamil or English.

## How it works
Webcam → MediaPipe hand landmarks → Random Forest classifier → majority vote over 15 frames → English phrase → Tamil translation → text-to-speech

## Gestures
hello, yes, no, thank_you, please, water, help

## Results
Test accuracy: XX% (replace with your real number from train.py)

## Run it
pip install mediapipe opencv-python numpy pandas scikit-learn joblib Pillow gTTS deep-translator pygame
python live.py

## Retrain with your own gestures
python collect.py <label>   # record about 200 frames per gesture
python train.py

## Limitations
Single-frame gestures only, with a small custom vocabulary. Future work: sequence models (LSTM) for moving signs.

## Tech
Python, MediaPipe, OpenCV, scikit-learn, gTTS, deep-translator