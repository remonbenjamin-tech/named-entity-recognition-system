from collections import Counter
from pathlib import Path

from datasets import load_from_disk

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "conll2003" / "saved_dataset"

DEFAULT_LABELS = [
    "O",
    "B-PER", "I-PER",
    "B-ORG", "I-ORG",
    "B-LOC", "I-LOC",
    "B-MISC", "I-MISC",
]


def main():
    print("Loading the local dataset...")
    dataset = load_from_disk(str(DATA_PATH))

    feature = dataset["train"].features["ner_tags"]
    inner_feature = getattr(feature, "feature", None)
    label_names = getattr(inner_feature, "names", None)

    if label_names is None:
        label_names = DEFAULT_LABELS

    print("\nLABEL MAPPING")
    for label_id, label in enumerate(label_names):
        print(f"{label_id}: {label}")

    print("\nDATASET SUMMARY")

    for split_name, split in dataset.items():
        token_count = 0
        lengths = []
        entity_counts = Counter()
        tag_counts = Counter()

        for row_number, example in enumerate(split):
            tokens = example["tokens"]
            tag_ids = example["ner_tags"]

            if len(tokens) != len(tag_ids):
                raise ValueError(
                    f"Token/label mismatch in {split_name}, "
                    f"row {row_number}"
                )

            token_count += len(tokens)
            lengths.append(len(tokens))

            for tag_id in tag_ids:
                if not 0 <= tag_id < len(label_names):
                    raise ValueError(f"Unknown label ID: {tag_id}")

                tag = label_names[tag_id]
                tag_counts[tag] += 1

                if tag.startswith("B-"):
                    entity_counts[tag[2:]] += 1

        average_length = (
            token_count / len(split) if len(split) else 0
        )

        print(f"\nSplit: {split_name}")
        print(f"Sequences: {len(split):,}")
        print(f"Tokens: {token_count:,}")
        print(f"Average sequence length: {average_length:.2f}")
        print(f"Longest sequence: {max(lengths, default=0)}")

        print("Entity spans:")
        for entity_type in ["PER", "ORG", "LOC", "MISC"]:
            count = entity_counts[entity_type]
            print(f"  {entity_type}: {count:,}")

        print("Token-label distribution:")
        for label in label_names:
            count = tag_counts[label]
            print(f"  {label}: {count:,}")

    print("\nFIRST THREE TRAINING EXAMPLES")

    for index in range(min(3, len(dataset["train"]))):
        example = dataset["train"][index]

        print(f"\nExample {index + 1}")
        print(f"{'TOKEN':25} LABEL")
        print("-" * 40)

        for token, tag_id in zip(
            example["tokens"],
            example["ner_tags"],
        ):
            print(f"{token:25} {label_names[tag_id]}")

    print("\nDataset exploration completed successfully.")


if __name__ == "__main__":
    main()