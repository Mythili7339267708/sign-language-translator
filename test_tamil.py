TAMIL_PHRASES = {
    "hello": "வணக்கம்",
    "yes": "ஆம்",
    "no": "இல்லை",
    "thank_you": "நன்றி",
    "please": "தயவுசெய்து",
    "water": "எனக்கு தண்ணீர் வேண்டும்",
    "help": "தயவுசெய்து எனக்கு உதவுங்கள்"
}

sentence = ["hello", "thank_you", "water"]

tamil_sentence = " ".join(
    TAMIL_PHRASES[word] for word in sentence
)

print("Tamil:", tamil_sentence)