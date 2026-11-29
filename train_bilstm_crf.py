import argparse
import json
from pathlib import Path

import torch
from datasets import load_from_disk
from seqeval.metrics import classification_report, f1_score
from seqeval.scheme import IOB2
from torch import nn
from torch.utils.data import DataLoader

from crf import LinearChainCRF
from lstm_model import LSTMTagger
from prepare_batches import BatchCollator

PROJECT_DIR = Path(__file__).resolve().parent


class BiLSTMCRF(nn.Module):
    def __init__(self, embeddings, vocab):
        super().__init__()

        self.encoder = LSTMTagger(
            word_embeddings=embeddings,
            character_vocabulary_size=len(
                vocab["character_to_id"]
            ),
            number_of_labels=len(vocab["label_names"]),
            hidden_dim=128,
            dropout=0.3,
            bidirectional=True,
        )

        self.crf = LinearChainCRF(vocab["label_names"])

    def forward(self, batch):
        emissions = self.encoder(batch)

        return self.crf(
            emissions,
            batch["labels"],
            batch["mask"],
        )

    def predict(self, batch):
        emissions = self.encoder(batch)
        return self.crf.decode(emissions, batch["mask"])


def evaluate(model, loader, label_names):
    model.eval()
    true_sequences = []
    predicted_sequences = []

    with torch.no_grad():
        for batch in loader:
            paths = model.predict(batch)

            for row, path in enumerate(paths):
                length = int(batch["lengths"][row].item())

                assert len(path) == length

                gold_ids = batch["labels"][
                    row, :length
                ].tolist()

                true_sequences.append(
                    [label_names[index] for index in gold_ids]
                )

                predicted_sequences.append(
                    [label_names[index] for index in path]
                )

    options = {
        "mode": "strict",
        "scheme": IOB2,
        "zero_division": 0,
    }

    score = f1_score(
        true_sequences,
        predicted_sequences,
        **options,
    )

    report = classification_report(
        true_sequences,
        predicted_sequences,
        digits=4,
        **options,
    )

    return score, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive.")

    torch.manual_seed(42)

    with (
        PROJECT_DIR / "artifacts" / "vocabularies.json"
    ).open(encoding="utf-8") as file:
        vocab = json.load(file)

    embeddings = torch.load(
        PROJECT_DIR / "artifacts" / "glove_embeddings.pt",
        map_location="cpu",
        weights_only=True,
    )

    if embeddings.shape != (
        len(vocab["word_to_id"]), 100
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

    training_data = dataset["train"]
    validation_data = dataset["validation"]

    if args.smoke:
        training_data = training_data.select(
            range(min(128, len(training_data)))
        )
        validation_data = validation_data.select(
            range(min(64, len(validation_data)))
        )
        epochs = 1
        run_name = "bilstm_crf_smoke"
        print("SMOKE TEST: small subsets, one epoch.")
    else:
        epochs = args.epochs
        run_name = "bilstm_crf"
        print("FULL TRAINING: complete training/validation splits.")

    collator = BatchCollator(vocab)

    training_loader = DataLoader(
        training_data,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=0,
        generator=torch.Generator().manual_seed(42),
    )

    validation_loader = DataLoader(
        validation_data,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
    )

    # Start fresh; do not load the earlier BiLSTM checkpoint.
    model = BiLSTMCRF(embeddings, vocab)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001
    )

    output_directory = PROJECT_DIR / "models" / run_name
    output_directory.mkdir(parents=True, exist_ok=True)

    checkpoint_path = output_directory / "best.pt"
    best_f1 = -1.0
    history = []

    print(f"Training sequences: {len(training_data):,}")
    print(f"Validation sequences: {len(validation_data):,}")
    print("Device: CPU")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_sequences = 0

        for step, batch in enumerate(training_loader, start=1):
            optimizer.zero_grad(set_to_none=True)

            loss = model(batch)

            if not torch.isfinite(loss):
                raise RuntimeError("CRF loss is not finite.")

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0,
                error_if_nonfinite=True,
            )

            optimizer.step()

            sequence_count = batch["word_ids"].shape[0]
            total_loss += loss.item() * sequence_count
            total_sequences += sequence_count

            if step == 1 or step % 100 == 0:
                print(
                    f"Epoch {epoch}/{epochs} | "
                    f"Batch {step}/{len(training_loader)} | "
                    f"Sequence loss {loss.item():.4f}",
                    flush=True,
                )

        average_loss = total_loss / total_sequences

        validation_f1, report = evaluate(
            model,
            validation_loader,
            vocab["label_names"],
        )

        print(f"\nEpoch {epoch} completed")
        print(f"Training sequence loss: {average_loss:.4f}")
        print(f"Validation F1: {validation_f1:.4f}")
        print("\nValidation entity report:")
        print(report)

        history.append(
            {
                "epoch": epoch,
                "training_sequence_loss": average_loss,
                "validation_f1": validation_f1,
            }
        )

        if validation_f1 > best_f1:
            best_f1 = validation_f1

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": {
                        "hidden_dim": 128,
                        "dropout": 0.3,
                        "bidirectional": True,
                        "crf": True,
                    },
                    "vocab": vocab,
                    "embedding_dimension": embeddings.shape[1],
                    "epoch": epoch,
                    "validation_f1": validation_f1,
                    "smoke_test": args.smoke,
                },
                checkpoint_path,
            )

            (
                output_directory / "best_validation_report.txt"
            ).write_text(report, encoding="utf-8")

            print("Saved new best checkpoint:", checkpoint_path)

        with (
            output_directory / "history.json"
        ).open("w", encoding="utf-8") as file:
            json.dump(history, file, indent=2)

    print(f"\nBest validation F1: {best_f1:.4f}")
    print("Checkpoint:", checkpoint_path)

    if args.smoke:
        print("BiLSTM + CRF training smoke test completed.")
    else:
        print("BiLSTM + CRF full training completed.")


if __name__ == "__main__":
    main()