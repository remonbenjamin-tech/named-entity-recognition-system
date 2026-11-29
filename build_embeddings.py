import json
from pathlib import Path

import numpy as np
import torch

PROJECT_DIR = Path(__file__).resolve().parent
VOCAB_PATH = PROJECT_DIR / "artifacts" / "vocabularies.json"
GLOVE_PATH = PROJECT_DIR / "embeddings" / "glove.6B.100d.txt"
OUTPUT_PATH = PROJECT_DIR / "artifacts" / "glove_embeddings.pt"

EMBEDDING_DIM = 100
SEED = 42


def main():
    with VOCAB_PATH.open(encoding="utf-8") as file:
        vocab = json.load(file)

    word_to_id = vocab["word_to_id"]
    vocabulary_size = len(word_to_id)

    # Confirm that IDs can index a matrix directly.
    if sorted(word_to_id.values()) != list(range(vocabulary_size)):
        raise ValueError("Word IDs must be consecutive from zero.")

    generator = torch.Generator().manual_seed(SEED)

    embeddings = torch.randn(
        vocabulary_size,
        EMBEDDING_DIM,
        generator=generator,
    ) * 0.05

    padding_id = word_to_id["<PAD>"]
    embeddings[padding_id].zero_()

    # Several case-sensitive vocabulary words may share one
    # lowercase GloVe lookup, for example London and LONDON.
    lookup_to_ids = {}

    for word, word_id in word_to_id.items():
        if word in {"<PAD>", "<UNK>"}:
            continue

        lookup_to_ids.setdefault(word.lower(), []).append(word_id)

    matched_ids = set()
    vectors_read = 0

    print("Reading and validating GloVe vectors...")
    print("This reads the file line by line.")

    with GLOVE_PATH.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            parts = line.split()

            if not parts:
                continue

            if len(parts) != EMBEDDING_DIM + 1:
                raise ValueError(
                    f"Line {line_number}: expected one word and "
                    f"{EMBEDDING_DIM} values, found {len(parts)} fields."
                )

            word = parts[0]

            try:
                vector = np.asarray(parts[1:], dtype=np.float32)
            except ValueError as error:
                raise ValueError(
                    f"Invalid numerical value on line {line_number}."
                ) from error

            if not np.isfinite(vector).all():
                raise ValueError(
                    f"Non-finite vector on line {line_number}."
                )

            vectors_read += 1
            matching_ids = lookup_to_ids.get(word)

            if matching_ids is not None:
                tensor = torch.from_numpy(vector)

                for word_id in matching_ids:
                    embeddings[word_id] = tensor
                    matched_ids.add(word_id)

            if vectors_read % 100000 == 0:
                print(f"Checked {vectors_read:,} vectors...")

    if vectors_read == 0:
        raise ValueError("The GloVe file contains no vectors.")

    if not matched_ids:
        raise ValueError("No vocabulary words matched the GloVe file.")

    ordinary_words = [
        word
        for word in word_to_id
        if word not in {"<PAD>", "<UNK>"}
    ]

    unmatched_words = [
        word
        for word in ordinary_words
        if word_to_id[word] not in matched_ids
    ]

    coverage = len(matched_ids) / len(ordinary_words)

    assert torch.isfinite(embeddings).all()
    assert torch.all(embeddings[padding_id] == 0)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(embeddings, OUTPUT_PATH)

    metadata = {
        "embedding_dimension": EMBEDDING_DIM,
        "vocabulary_size": vocabulary_size,
        "glove_vectors_checked": vectors_read,
        "matched_vocabulary_words": len(matched_ids),
        "unmatched_vocabulary_words": len(unmatched_words),
        "vocabulary_coverage": coverage,
        "lookup": "lowercase",
        "random_seed": SEED,
    }

    metadata_path = OUTPUT_PATH.with_suffix(".json")

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print("\nEMBEDDING SUMMARY")
    print("Matrix shape:", tuple(embeddings.shape))
    print(f"GloVe vectors checked: {vectors_read:,}")
    print(f"Matched vocabulary words: {len(matched_ids):,}")
    print(f"Unmatched vocabulary words: {len(unmatched_words):,}")
    print(f"Vocabulary coverage: {coverage:.2%}")
    print("Example unmatched words:", unmatched_words[:10])

    print("\nSaved matrix:", OUTPUT_PATH)
    print("Saved metadata:", metadata_path)
    print("Embedding preparation completed successfully.")


if __name__ == "__main__":
    main()