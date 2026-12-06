
import cv2
import joblib
import os
import tempfile
import threading
import hashlib
import numpy as np
from collections import deque, Counter
from PIL import Image, ImageDraw, ImageFont
from gtts import gTTS
import pygame
from features import extract, mp_hands, mp_draw

# Load trained model
model = joblib.load("model.pkl")

# English phrases
PHRASES = {
    "hello": "Hello",
    "yes": "Yes",
    "no": "No",
    "thank_you": "Thank you",
    "please": "Please",
    "water": "I need water",
    "help": "Please help me",
}

# Offline Tamil dictionary
TAMIL_PHRASES = {
    "hello": "வணக்கம்",
    "yes": "ஆம்",
    "no": "இல்லை",
    "thank_you": "நன்றி",
    "please": "தயவுசெய்து",
    "water": "எனக்கு தண்ணீர் வேண்டும்",
    "help": "தயவுசெய்து எனக்கு உதவுங்கள்"
}

# Convert detected words into Tamil
def convert_to_tamil(words):
    return " ".join(
        TAMIL_PHRASES.get(word, word)
        for word in words
    )


WINDOW, NEED, CONF = 15, 11, 0.7
MAX_WORDS = 6


# Load Tamil font
def load_font(size):
    paths = [
        "C:/Windows/Fonts/Nirmala.ttc",
        "C:/Windows/Fonts/NirmalaUI.ttf",
        "C:/Windows/Fonts/Nirmala.ttf",
        "C:/Windows/Fonts/latha.ttf"
    ]

    for p in paths:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)

    return ImageFont.load_default()


font_big = load_font(30)
font_small = load_font(22)

# Initialize audio
pygame.mixer.init()

audio_cache = {}

state = {
    "ta": "",
    "status": "Ready"
}

state_lock = threading.Lock()
audio_lock = threading.Lock()

audio_busy = False


# Generate and play audio
def speak_worker(english, tamil, language):

    global audio_busy

    try:
        text = tamil if language == "ta" else english

        if not text:
            with state_lock:
                state["status"] = "No text to speak"
            return

        key = hashlib.md5(
            (language + text).encode("utf-8")
        ).hexdigest()

        path = os.path.join(
            tempfile.gettempdir(),
            "sign_" + key + ".mp3"
        )

        # Use cached audio if available
        if key not in audio_cache:

            if not os.path.exists(path):
                gTTS(
                    text=text,
                    lang=language
                ).save(path)

            audio_cache[key] = path

        pygame.mixer.music.load(audio_cache[key])
        pygame.mixer.music.play()

        with state_lock:
            state["status"] = (
                "Speaking in Tamil"
                if language == "ta"
                else "Speaking in English"
            )

    except Exception as e:

        with state_lock:
            state["status"] = "Audio error: " + str(e)[:45]

    finally:

        with audio_lock:
            audio_busy = False


# Start speaking when Enter is pressed
def start_speaking():

    global audio_busy

    with audio_lock:

        if audio_busy:
            return

        audio_busy = True

    english = ". ".join(
        PHRASES[word] for word in sentence
    )

    tamil = convert_to_tamil(sentence)

    if not english:

        with audio_lock:
            audio_busy = False

        return

    threading.Thread(
        target=speak_worker,
        args=(english, tamil, lang),
        daemon=True
    ).start()


# Camera initialization
cap = cv2.VideoCapture(0)

buf = deque(maxlen=WINDOW)
sentence = []

last_word = None
lang = "ta"

# Initial Tamil text
state["ta"] = ""


while True:

    ok, frame = cap.read()

    if not ok:
        break

    # Detect hand
    x, found, res = extract(
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    )

    if found:

        for hand in res.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

        probs = model.predict_proba([x])[0]

        i = probs.argmax()

        pred = model.classes_[i]
        conf = probs[i]

        buf.append(
            pred if conf >= CONF else "none"
        )

    else:

        pred, conf = "none", 0.0
        buf.append("none")

    # Majority voting
    word, cnt = Counter(buf).most_common(1)[0]

    if cnt >= NEED:

        if word == "none":

            last_word = None

        elif (
            word != last_word
            and word in PHRASES
            and len(sentence) < MAX_WORDS
        ):

            sentence.append(word)
            last_word = word

            # Update Tamil immediately
            tamil = convert_to_tamil(sentence)

            with state_lock:
                state["ta"] = tamil
                state["status"] = "Tamil translation ready"

    # Display
    view = cv2.flip(frame, 1)

    h, w = view.shape[:2]

    cv2.rectangle(
        view,
        (0, h - 150),
        (w, h),
        (0, 0, 0),
        -1
    )

    img = Image.fromarray(
        cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
    )

    d = ImageDraw.Draw(img)

    with state_lock:
        tamil_text = state["ta"]
        status_text = state["status"]

    english_text = " ".join(
        PHRASES[word] for word in sentence
    )

    # Detected sign
    d.text(
        (10, 8),
        f"Detecting: {pred} ({conf:.0%})",
        font=font_small,
        fill=(0, 255, 0)
    )

    # English sentence
    d.text(
        (10, h - 145),
        "English: " + english_text,
        font=font_big,
        fill=(255, 255, 255)
    )

    # Tamil sentence
    d.text(
        (10, h - 105),
        "Tamil: " + tamil_text,
        font=font_big,
        fill=(255, 220, 0)
    )

    # Status
    d.text(
        (10, h - 60),
        f"Language: {lang.upper()} | {status_text}",
        font=font_small,
        fill=(180, 180, 180)
    )

    # Instructions
    d.text(
        (10, h - 32),
        "Enter=Speak  Backspace=Undo  c=Clear  t=Toggle  q=Quit",
        font=font_small,
        fill=(180, 180, 180)
    )

    cv2.imshow(
        "Sign Language Translator",
        cv2.cvtColor(
            np.array(img),
            cv2.COLOR_RGB2BGR
        )
    )

    key = cv2.waitKey(1) & 0xFF

    # Quit
    if key == ord("q"):
        break

    # Clear sentence
    elif key == ord("c"):

        sentence.clear()
        last_word = None

        with state_lock:
            state["ta"] = ""
            state["status"] = "Sentence cleared"

    # Undo last word
    elif key == 8 and sentence:

        sentence.pop()
        last_word = None

        with state_lock:
            state["ta"] = convert_to_tamil(sentence)
            state["status"] = "Tamil translation ready"

    # Toggle language
    elif key == ord("t"):

        lang = "en" if lang == "ta" else "ta"

    # Speak
    elif key == 13 and sentence:

        start_speaking()


# Release resources
cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()
