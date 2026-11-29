import argparse
import json
import random
from pathlib import Path

import torch
from datasets import load_from_disk
from seqeval.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from seqeval.scheme import IOB2
from torch import nn
from torch.utils.data import DataLoader

from lstm_model import LSTMTagger
from prepare_batches import BatchCollator

PROJECT_DIR = Path(__file__).resolve().parent


def evaluate(model, loader, label_names):
    model.eval()

    true_sequences = []
    predicted_sequences = []

    with torch.no_grad():
        for batch in loader:
            logits = model(batch)
            predictions = logits.argmax(dim=-1)

            for row, length in enumerate(
                batch["lengths"].tolist()
            ):
                true_ids = batch["labels"][row, :length].tolist()
                predicted_ids = predictions[row, :length].tolist()

                true_sequences.append(
                    [label_names[index] for index in true_ids]
                )

                predicted_sequences.append(
                    [label_names[index] for index in predicted_ids]
                )

    options = {
        "mode": "strict",
        "scheme": IOB2,
        "zero_division": 0,
    }

    metrics = {
        "precision": precision_score(
            true_sequences, predicted_sequences, **options
        ),
        "recall": recall_score(
            true_sequences, predicted_sequences, **options
        ),
        "f1": f1_score(
            true_sequences, predicted_sequences, **options
        ),
    }

    report = classification_report(
        true_sequences,
        predicted_sequences,
        digits=4,
        **options,
    )

    return metrics, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive.")

    random.seed(42)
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
        run_name = "bilstm_smoke"
        print("SMOKE TEST: small subsets, one epoch.")
    else:
        epochs = args.epochs
        run_name = "bilstm"
        print("FULL TRAINING: complete training and validation splits.")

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

    model_config = {
        "hidden_dim": 128,
        "dropout": 0.3,
        "bidirectional": True,
    }

    model = LSTMTagger(
        word_embeddings=embeddings,
        character_vocabulary_size=len(
            vocab["character_to_id"]
        ),
        number_of_labels=len(vocab["label_names"]),
        **model_config,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
    )

    loss_function = nn.CrossEntropyLoss(
        ignore_index=-100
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
        total_tokens = 0

        for step, batch in enumerate(training_loader, start=1):
            optimizer.zero_grad(set_to_none=True)

            logits = model(batch)

            loss = loss_function(
                logits.reshape(-1, logits.shape[-1]),
                batch["labels"].reshape(-1),
            )

            if not torch.isfinite(loss):
                raise RuntimeError("Training loss is not finite.")

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0,
                error_if_nonfinite=True,
            )

            optimizer.step()

            real_tokens = int(batch["mask"].sum().item())
            total_loss += loss.item() * real_tokens
            total_tokens += real_tokens

            if step == 1 or step % 100 == 0:
                print(
                    f"Epoch {epoch}/{epochs} | "
                    f"Batch {step}/{len(training_loader)} | "
                    f"Loss {loss.item():.4f}",
                    flush=True,
                )

        average_loss = total_loss / total_tokens

        metrics, report = evaluate(
            model,
            validation_loader,
            vocab["label_names"],
        )

        print(f"\nEpoch {epoch} completed")
        print(f"Training loss: {average_loss:.4f}")
        print(f"Validation precision: {metrics['precision']:.4f}")
        print(f"Validation recall: {metrics['recall']:.4f}")
        print(f"Validation F1: {metrics['f1']:.4f}")
        print("\nValidation entity report:")
        print(report)

        history.append(
            {
                "epoch": epoch,
                "training_loss": average_loss,
                **metrics,
            }
        )

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model_config,
                    "vocab": vocab,
                    "embedding_dimension": embeddings.shape[1],
                    "epoch": epoch,
                    "validation_metrics": metrics,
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
        print("LSTM training smoke test completed.")
    else:
        print("LSTM full training completed.")


if __name__ == "__main__":
    main()