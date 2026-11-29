from pathlib import Path

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    pipeline,
)

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "transformer"


def main():
    print("Loading your locally saved transformer...")

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH),
        local_files_only=True,
        use_fast=True,
    )

    model = AutoModelForTokenClassification.from_pretrained(
        str(MODEL_PATH),
        local_files_only=True,
        use_safetensors=True,
    )

    assert model.config.num_labels == 9
    assert tokenizer.is_fast

    expected_labels = {
        "O",
        "B-PER", "I-PER",
        "B-ORG", "I-ORG",
        "B-LOC", "I-LOC",
        "B-MISC", "I-MISC",
    }

    actual_labels = set(model.config.id2label.values())

    if actual_labels != expected_labels:
        raise ValueError(
            f"Unexpected model labels: {actual_labels}"
        )

    model.eval()

    text = "Alice works at Microsoft in London."

    inputs = tokenizer(
        text,
        return_tensors="pt",
    )

    with torch.no_grad():
        output = model(**inputs)

    assert torch.isfinite(output.logits).all()

    print("Model type:", model.config.model_type)
    print("Number of labels:", model.config.num_labels)
    print("Logits shape:", tuple(output.logits.shape))

    ner = pipeline(
        task="token-classification",
        model=model,
        tokenizer=tokenizer,
        aggregation_strategy="first",
        device=-1,
    )

    print("\nSAMPLE PREDICTIONS")
    print("Input:", text)

    predictions = ner(text)

    for entity in predictions:
        span = text[int(entity["start"]):int(entity["end"])]

        print(
            f"{span} -> {entity['entity_group']} "
            f"(score: {float(entity['score']):.4f})"
        )

    if not predictions:
        print("No entities predicted for this sample.")

    print("\nLocal transformer loading check passed.")


if __name__ == "__main__":
    main()