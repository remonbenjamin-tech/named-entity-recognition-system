import json
from pathlib import Path

import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "conll2003" / "saved_dataset"
VOCAB_PATH = PROJECT_DIR / "artifacts" / "vocabularies.json"

LABEL_PAD = -100


class BatchCollator:
    def __init__(self, vocab):
        self.word_to_id = vocab["word_to_id"]
        self.character_to_id = vocab["character_to_id"]

    def __call__(self, examples):
        if not examples:
            raise ValueError("Cannot prepare an empty batch.")

        lengths = torch.tensor(
            [len(example["tokens"]) for example in examples],
            dtype=torch.long,
        )

        if torch.any(lengths == 0):
            raise ValueError("A sequence contains no tokens.")

        batch_size = len(examples)
        max_tokens = int(lengths.max().item())

        max_characters = max(
            1,
            max(
                len(word)
                for example in examples
                for word in example["tokens"]
            ),
        )

        word_ids = torch.full(
            (batch_size, max_tokens),
            self.word_to_id["<PAD>"],
            dtype=torch.long,
        )

        character_ids = torch.full(
            (batch_size, max_tokens, max_characters),
            self.character_to_id["<PAD>"],
            dtype=torch.long,
        )

        character_lengths = torch.zeros(
            (batch_size, max_tokens),
            dtype=torch.long,
        )

        labels = torch.full(
            (batch_size, max_tokens),
            LABEL_PAD,
            dtype=torch.long,
        )

        mask = torch.zeros(
            (batch_size, max_tokens),
            dtype=torch.bool,
        )

        for row, example in enumerate(examples):
            tokens = example["tokens"]
            tag_ids = example["ner_tags"]

            if len(tokens) != len(tag_ids):
                raise ValueError("Token and label lengths differ.")

            for column, word in enumerate(tokens):
                word_ids[row, column] = self.word_to_id.get(
                    word,
                    self.word_to_id["<UNK>"],
                )

                encoded_characters = [
                    self.character_to_id.get(
                        character,
                        self.character_to_id["<UNK>"],
                    )
                    for character in word
                ]

                character_lengths[row, column] = len(
                    encoded_characters
                )

                if encoded_characters:
                    character_ids[
                        row, column, :len(encoded_characters)
                    ] = torch.tensor(
                        encoded_characters,
                        dtype=torch.long,
                    )

            labels[row, :len(tokens)] = torch.tensor(
                tag_ids,
                dtype=torch.long,
            )

            mask[row, :len(tokens)] = True

        return {
            "word_ids": word_ids,
            "character_ids": character_ids,
            "character_lengths": character_lengths,
            "labels": labels,
            "mask": mask,
            "lengths": lengths,
        }


def main():
    with VOCAB_PATH.open(encoding="utf-8") as file:
        vocab = json.load(file)

    dataset = load_from_disk(str(DATA_PATH))

    # Small sample for this check, not the full training run.
    sample = dataset["train"].select(range(8))

    loader = DataLoader(
        sample,
        batch_size=4,
        shuffle=False,
        collate_fn=BatchCollator(vocab),
        num_workers=0,
    )

    batch = next(iter(loader))

    print("\nBATCH SHAPES")
    for name, tensor in batch.items():
        print(f"{name}: {tuple(tensor.shape)}")

    print("\nSequence lengths:", batch["lengths"].tolist())
    print("Real tokens:", batch["mask"].sum().item())
    print("Padding positions:", (~batch["mask"]).sum().item())

    assert torch.equal(
        batch["mask"].sum(dim=1),
        batch["lengths"],
    )

    assert torch.all(
        batch["labels"][~batch["mask"]] == LABEL_PAD
    )

    assert torch.all(
        batch["word_ids"][~batch["mask"]]
        == vocab["word_to_id"]["<PAD>"]
    )

    assert torch.all(
        batch["character_lengths"][~batch["mask"]] == 0
    )

    print("\nBatch preparation check completed successfully.")


if __name__ == "__main__":
    main()