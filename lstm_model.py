import json
from pathlib import Path

import torch
from datasets import load_from_disk
from torch import nn
from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence,
)
from torch.utils.data import DataLoader

from prepare_batches import BatchCollator

PROJECT_DIR = Path(__file__).resolve().parent


class CharacterEncoder(nn.Module):
    def __init__(
        self,
        vocabulary_size,
        embedding_dim=30,
        hidden_dim=25,
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocabulary_size,
            embedding_dim,
            padding_idx=0,
        )

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True,
        )

        self.output_dim = hidden_dim * 2

    def forward(self, character_ids, character_lengths):
        batch_size, token_count, character_count = (
            character_ids.shape
        )

        flat_ids = character_ids.reshape(
            -1, character_count
        )

        flat_lengths = character_lengths.reshape(-1)

        # Exclude padded words and any zero-length words.
        valid = flat_lengths > 0

        features = self.embedding.weight.new_zeros(
            batch_size * token_count,
            self.output_dim,
        )

        if valid.any():
            embedded = self.embedding(flat_ids[valid])

            packed = pack_padded_sequence(
                embedded,
                flat_lengths[valid].cpu(),
                batch_first=True,
                enforce_sorted=False,
            )

            _, (hidden, _) = self.lstm(packed)

            # Final forward and backward character states.
            word_features = torch.cat(
                [hidden[-2], hidden[-1]],
                dim=-1,
            )

            features[valid] = word_features

        return features.reshape(
            batch_size,
            token_count,
            self.output_dim,
        )


class LSTMTagger(nn.Module):
    def __init__(
        self,
        word_embeddings,
        character_vocabulary_size,
        number_of_labels,
        hidden_dim=128,
        dropout=0.3,
        bidirectional=False,
    ):
        super().__init__()

        # Fine-tune pretrained vectors during training.
        self.word_embedding = nn.Embedding.from_pretrained(
            word_embeddings,
            freeze=False,
            padding_idx=0,
        )

        self.character_encoder = CharacterEncoder(
            character_vocabulary_size
        )

        input_dim = (
            word_embeddings.shape[1]
            + self.character_encoder.output_dim
        )

        self.dropout = nn.Dropout(dropout)

        self.word_lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=bidirectional,
        )

        output_dim = hidden_dim * (
            2 if bidirectional else 1
        )

        self.classifier = nn.Linear(
            output_dim,
            number_of_labels,
        )

    def forward(self, batch):
        word_features = self.word_embedding(
            batch["word_ids"]
        )

        character_features = self.character_encoder(
            batch["character_ids"],
            batch["character_lengths"],
        )

        combined = torch.cat(
            [word_features, character_features],
            dim=-1,
        )

        combined = self.dropout(combined)

        # Packing prevents the LSTM from processing padding.
        packed = pack_padded_sequence(
            combined,
            batch["lengths"].cpu(),
            batch_first=True,
            enforce_sorted=False,
        )

        packed_output, _ = self.word_lstm(packed)

        output, _ = pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=batch["word_ids"].shape[1],
        )

        return self.classifier(self.dropout(output))


def main():
    torch.manual_seed(42)

    vocab_path = (
        PROJECT_DIR / "artifacts" / "vocabularies.json"
    )

    with vocab_path.open(encoding="utf-8") as file:
        vocab = json.load(file)

    embedding_path = (
        PROJECT_DIR / "artifacts" / "glove_embeddings.pt"
    )

    embeddings = torch.load(
        embedding_path,
        map_location="cpu",
        weights_only=True,
    )

    if embeddings.shape != (
        len(vocab["word_to_id"]),
        100,
    ):
        raise ValueError(
            "Embedding matrix does not match the vocabulary."
        )

    dataset = load_from_disk(
        str(
            PROJECT_DIR
            / "data"
            / "conll2003"
            / "saved_dataset"
        )
    )

    loader = DataLoader(
        dataset["train"].select(range(8)),
        batch_size=4,
        shuffle=False,
        collate_fn=BatchCollator(vocab),
        num_workers=0,
    )

    batch = next(iter(loader))

    model = LSTMTagger(
        word_embeddings=embeddings,
        character_vocabulary_size=len(
            vocab["character_to_id"]
        ),
        number_of_labels=len(vocab["label_names"]),
        bidirectional=False,
    )

    model.train()
    logits = model(batch)

    expected_shape = (
        batch["word_ids"].shape[0],
        batch["word_ids"].shape[1],
        len(vocab["label_names"]),
    )

    assert tuple(logits.shape) == expected_shape
    assert torch.isfinite(logits).all()

    loss_function = nn.CrossEntropyLoss(
        ignore_index=-100
    )

    loss = loss_function(
        logits.reshape(-1, logits.shape[-1]),
        batch["labels"].reshape(-1),
    )

    assert torch.isfinite(loss)

    loss.backward()

    # Confirm gradients reach both sequence encoders.
    for encoder in [
        model.character_encoder.lstm,
        model.word_lstm,
    ]:
        gradient = encoder.weight_ih_l0.grad
        assert gradient is not None
        assert torch.isfinite(gradient).all()

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("\nLSTM MODEL CHECK")
    print("Logits shape:", tuple(logits.shape))
    print("Loss:", round(loss.item(), 4))
    print(f"Trainable parameters: {parameter_count:,}")
    print("Character and word LSTM gradients: OK")
    print("LSTM forward/backward check passed.")


if __name__ == "__main__":
    main()