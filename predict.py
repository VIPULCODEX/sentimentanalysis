"""
predict.py — Run inference using the deployed HuggingFace Hub model.

Usage:
    python predict.py
    python predict.py --model <your-username>/distilbert-imdb-sentiment
"""

import argparse
from transformers import pipeline
from huggingface_hub import whoami


def get_default_repo() -> str:
    try:
        username = whoami()["name"]
        return f"{username}/distilbert-imdb-sentiment"
    except Exception:
        return "distilbert-base-uncased"   # fallback


def run_demo(model_name: str):
    print(f"\n🤗  Loading model: {model_name}")
    classifier = pipeline(
        "text-classification",
        model=model_name,
        device_map="auto",
    )
    print("✅  Model loaded!\n")

    sample_reviews = [
        # Positive
        "This movie was absolutely fantastic! The acting was superb and the storyline kept me on the edge of my seat.",
        "One of the best films I have seen in years. Highly recommend it to everyone!",
        "A masterpiece of modern cinema. The director did an incredible job.",

        # Negative
        "Terrible film, complete waste of two hours. The plot made no sense at all.",
        "Worst movie I have ever seen. The acting was wooden and the script was awful.",
        "I fell asleep halfway through. Boring, predictable, and poorly executed.",

        # Mixed / harder cases
        "It was okay. Not great, not terrible. Some good moments but overall forgettable.",
        "Started off strong but completely fell apart in the third act.",
    ]

    print("=" * 65)
    print(f"{'REVIEW':<45} {'LABEL':<10} {'SCORE'}")
    print("=" * 65)

    for review in sample_reviews:
        result = classifier(review, truncation=True, max_length=512)[0]
        label  = result["label"]
        score  = result["score"]
        short  = review[:44] + "…" if len(review) > 44 else review
        emoji  = "✅" if label == "POSITIVE" else "❌"
        print(f"{short:<45} {emoji} {label:<8} {score:.4f}")

    print("=" * 65)
    print("\n💡  Try your own review:\n")

    while True:
        text = input("   Enter a movie review (or 'q' to quit): ").strip()
        if text.lower() in ("q", "quit", "exit", ""):
            print("\n👋  Goodbye!")
            break
        if not text:
            continue
        result = classifier(text, truncation=True, max_length=512)[0]
        label  = result["label"]
        score  = result["score"]
        emoji  = "✅" if label == "POSITIVE" else "❌"
        print(f"   {emoji}  Sentiment: {label}  (confidence: {score:.2%})\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="IMDB Sentiment Predictor")
    parser.add_argument(
        "--model",
        type=str,
        default=get_default_repo(),
        help="HuggingFace model ID to load (default: auto-detected from HF login)",
    )
    args = parser.parse_args()
    run_demo(args.model)
