
from deep_translator import GoogleTranslator

print("Testing English to Tamil translation...")

try:
    translator = GoogleTranslator(
        source="en",
        target="ta"
    )

    result = translator.translate("Hello")

    print("Tamil translation:", result)

except Exception as e:
    print("Translation failed:", repr(e))
