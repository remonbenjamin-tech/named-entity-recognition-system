import json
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

    word_counts = Counter()
    character_counts = Counter()

    # Preserve capitalization and use training data only.
    for example in dataset["train"]:
        for word in example["tokens"]:
            word_counts[word] += 1
            character_counts.update(word)

    word_to_id = {"<PAD>": 0, "<UNK>": 1}
    character_to_id = {"<PAD>": 0, "<UNK>": 1}

    for word in sorted(word_counts):
        if word not in word_to_id:
            word_to_id[word] = len(word_to_id)

    for character in sorted(character_counts):
        if character not in character_to_id:
            character_to_id[character] = len(character_to_id)

    label_to_id = {
        label: index
        for index, label in enumerate(label_names)
    }

    print("\nVOCABULARY SUMMARY")
    print(f"Word vocabulary size: {len(word_to_id):,}")
    print(f"Character vocabulary size: {len(character_to_id):,}")
    print(f"Number of labels: {len(label_to_id)}")

    print("\nOUT-OF-VOCABULARY WORDS")

    for split_name, split in dataset.items():
        total_words = 0
        unseen_words = 0

        for example in split:
            for word in example["tokens"]:
                total_words += 1
                if word not in word_to_id:
                    unseen_words += 1

        rate = unseen_words / total_words if total_words else 0

        print(
            f"{split_name}: {unseen_words:,} / "
            f"{total_words:,} word occurrences "
            f"({rate:.2%})"
        )

    example = dataset["train"][1]

    word_ids = [
        word_to_id.get(word, word_to_id["<UNK>"])
        for word in example["tokens"]
    ]

    character_ids = [
        [
            character_to_id.get(
                character,
                character_to_id["<UNK>"],
            )
            for character in word
        ]
        for word in example["tokens"]
    ]

    assert (
        len(word_ids)
        == len(character_ids)
        == len(example["ner_tags"])
    ), "Token and label lengths do not match."

    print("\nENCODED EXAMPLE")
    print("Tokens:", example["tokens"])
    print("Word IDs:", word_ids)
    print("Character IDs:", character_ids)
    print(
        "Labels:",
        [label_names[index] for index in example["ner_tags"]],
    )

    output_directory = PROJECT_DIR / "artifacts"
    output_directory.mkdir(exist_ok=True)

    output_path = output_directory / "vocabularies.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "word_to_id": word_to_id,
                "character_to_id": character_to_id,
                "label_to_id": label_to_id,
                "label_names": label_names,
            },
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\nSaved vocabularies to: {output_path}")
    print("Vocabulary preparation completed successfully.")


if __name__ == "__main__":
    main()