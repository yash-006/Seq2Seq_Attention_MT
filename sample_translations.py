"""
Generate sample translations for the trained Seq2Seq model.
Output:
results/sample_translations.txt
"""

from pathlib import Path

from inference import translate_sentence

samples = [
    "How are you?",
    "I love machine learning.",
    "This project uses attention mechanism.",
    "The weather is very nice today.",
    "Open the door.",
    "Please help me.",
    "I am a computer science student.",
    "Where is the railway station?",
    "Good morning.",
    "Thank you very much."
]

results = []

print("=" * 60)
print("Sample Translations")
print("=" * 60)

for i, sentence in enumerate(samples, start=1):

    translation = translate_sentence(sentence)

    print(f"\nExample {i}")
    print(f"English : {sentence}")
    print(f"French  : {translation}")

    results.append(f"Example {i}")
    results.append(f"English : {sentence}")
    results.append(f"French  : {translation}")
    results.append("-" * 60)

Path("results").mkdir(exist_ok=True)

with open(
    "results/sample_translations.txt",
    "w",
    encoding="utf-8",
) as f:

    f.write("\n".join(results))

print("\n")
print("=" * 60)
print("sample_translations.txt saved successfully.")
print("=" * 60)