import numpy as np
import csv
import gc
import json
from pathlib import Path

import torch
from datasets import load_from_disk
from seqeval.metrics import (
    classification_report,
    precision_score,
    recall_score,
    f1_score,
)
from seqeval.scheme import IOB2
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
)

from lstm_model import LSTMTagger
from train_bilstm_crf import BiLSTMCRF
from prepare_batches import BatchCollator

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"
BATCH_SIZE = 8

def json_safe(value):
    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, np.ndarray):
        return value.tolist()

    raise TypeError(
        f"Object of type {type(value).__name__} "
        "is not JSON serializable"
    )
def save_results(name, gold, predictions, test_data):
    options = {
        "mode": "strict",
        "scheme": IOB2,
        "zero_division": 0,
    }

    assert len(gold) == len(predictions) == len(test_data)

    for true_labels, predicted_labels in zip(gold, predictions):
        assert len(true_labels) == len(predicted_labels)

    metrics = {
        "model": name,
        "precision": float(
            precision_score(gold, predictions, **options)
        ),
        "recall": float(
            recall_score(gold, predictions, **options)
        ),
        "f1": float(
            f1_score(gold, predictions, **options)
        ),
    }

    report = classification_report(
        gold,
        predictions,
        digits=4,
        **options,
    )

    detailed_report = classification_report(
        gold,
        predictions,
        output_dict=True,
        **options,
    )

    print(f"\n{name.upper()} TEST REPORT")
    print(report)

    (RESULTS_DIR / f"{name}_test_report.txt").write_text(
        report,
        encoding="utf-8",
    )

    with (RESULTS_DIR / f"{name}_metrics.json").open(
        "w", encoding="utf-8"
    ) as file:
           json.dump(
            {
                "overall": metrics,
                "entity_report": detailed_report,
                "split": "test",
                "evaluation": "strict IOB2 seqeval",
            },
            file,
            indent=2,
            default=json_safe,
        )

    records = [
        {
            "sequence_id": index,
            "tokens": test_data[index]["tokens"],
            "gold": true_labels,
            "predicted": predicted_labels,
        }
        for index, (true_labels, predicted_labels)
        in enumerate(zip(gold, predictions))
    ]

    with (RESULTS_DIR / f"{name}_predictions.json").open(
        "w", encoding="utf-8"
    ) as file:
                json.dump(
            records,
            file,
            ensure_ascii=False,
            indent=2,
            default=json_safe,
        )

    return metrics


def evaluate_recurrent(name, test_data):
    checkpoint_path = (
        PROJECT_DIR / "models" / name / "best.pt"
    )

    # Only load checkpoints created by our own training scripts.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    vocab = checkpoint["vocab"]
    label_names = vocab["label_names"]


    # Saved model weights replace this placeholder matrix.
    placeholder_embeddings = torch.zeros(
        len(vocab["word_to_id"]),
        checkpoint["embedding_dimension"],
    )

    if name == "bilstm_crf":
        model = BiLSTMCRF(placeholder_embeddings, vocab)
    else:
        model = LSTMTagger(
            word_embeddings=placeholder_embeddings,
            character_vocabulary_size=len(
                vocab["character_to_id"]
            ),
            number_of_labels=len(label_names),
            **checkpoint["model_config"],
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )
    model.eval()

    del checkpoint, placeholder_embeddings

    loader = DataLoader(
        test_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=BatchCollator(vocab),
        num_workers=0,
    )

    gold = []
    predictions = []

    with torch.no_grad():
        for step, batch in enumerate(loader, start=1):
            if name == "bilstm_crf":
                paths = model.predict(batch)
            else:
                paths = model(batch).argmax(dim=-1).tolist()

            for row, length in enumerate(
                batch["lengths"].tolist()
            ):
                gold_ids = batch["labels"][row, :length].tolist()
                predicted_ids = paths[row][:length]

                gold.append(
                    [label_names[index] for index in gold_ids]
                )
                predictions.append(
                    [label_names[index] for index in predicted_ids]
                )

            if step == 1 or step % 100 == 0:
                print(
                    f"{name}: batch {step}/{len(loader)}",
                    flush=True,
                )

    metrics = save_results(name, gold, predictions, test_data)

    del model, loader
    gc.collect()

    return metrics


def evaluate_transformer(test_data):
    model_path = PROJECT_DIR / "models" / "transformer"

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
        use_fast=True,
    )

    model = AutoModelForTokenClassification.from_pretrained(
        str(model_path),
        local_files_only=True,
        use_safetensors=True,
    )
    model.eval()

    label_names = [
        model.config.id2label[index]
        for index in range(model.config.num_labels)
    ]

    collator = DataCollatorForTokenClassification(
        tokenizer=tokenizer,
        label_pad_token_id=-100,
    )

    gold = []
    predictions = []
    total_batches = (
        len(test_data) + BATCH_SIZE - 1
    ) // BATCH_SIZE

    with torch.no_grad():
        for step, start in enumerate(
            range(0, len(test_data), BATCH_SIZE),
            start=1,
        ):
            examples = [
                test_data[index]
                for index in range(
                    start,
                    min(start + BATCH_SIZE, len(test_data)),
                )
            ]

            encoded = tokenizer(
                [example["tokens"] for example in examples],
                is_split_into_words=True,
                truncation=False,
            )

            word_maps = [
                encoded.word_ids(batch_index=row)
                for row in range(len(examples))
            ]

            for ids in encoded["input_ids"]:
                if len(ids) > model.config.max_position_embeddings:
                    raise ValueError(
                        "A test sequence exceeds the token limit. "
                        "Chunking is required; do not silently truncate."
                    )

            features = [
                {
                    key: values[row]
                    for key, values in encoded.items()
                }
                for row in range(len(examples))
            ]

            batch = collator(features)
            predicted_ids = model(**batch).logits.argmax(dim=-1)

            for row, example in enumerate(examples):
                word_predictions = []
                previous_word_id = None

                for position, word_id in enumerate(word_maps[row]):
                    if (
                        word_id is not None
                        and word_id != previous_word_id
                    ):
                        tag_id = int(
                            predicted_ids[row, position].item()
                        )
                        word_predictions.append(label_names[tag_id])

                    previous_word_id = word_id

                assert len(word_predictions) == len(example["tokens"])

                # Dataset IDs use the mapping already checked locally.
                dataset_labels = [
                    "O",
                    "B-PER", "I-PER",
                    "B-ORG", "I-ORG",
                    "B-LOC", "I-LOC",
                    "B-MISC", "I-MISC",
                ]

                gold.append(
                    [
                        dataset_labels[index]
                        for index in example["ner_tags"]
                    ]
                )
                predictions.append(word_predictions)

            if step == 1 or step % 100 == 0:
                print(
                    f"transformer: batch {step}/{total_batches}",
                    flush=True,
                )

    metrics = save_results(
        "transformer", gold, predictions, test_data
    )

    del model
    gc.collect()

    return metrics


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dataset = load_from_disk(
        str(
            PROJECT_DIR
            / "data"
            / "conll2003"
            / "saved_dataset"
        )
    )

    test_data = dataset["test"]

    print("Held-out test sequences:", len(test_data))
    print("Device: CPU")
    print("No training updates will be performed.")

    comparison = []

    for name in ["lstm", "bilstm", "bilstm_crf"]:
        comparison.append(evaluate_recurrent(name, test_data))

    comparison.append(evaluate_transformer(test_data))

    comparison_path = RESULTS_DIR / "test_comparison.csv"

    with comparison_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["model", "precision", "recall", "f1"],
        )
        writer.writeheader()
        writer.writerows(comparison)

    print("\nFINAL TEST COMPARISON")

    for result in comparison:
        print(
            f"{result['model']:15} "
            f"Precision={result['precision']:.4f} "
            f"Recall={result['recall']:.4f} "
            f"F1={result['f1']:.4f}"
        )

    print("\nSaved results:", RESULTS_DIR)
    print("All four model evaluations completed.")


if __name__ == "__main__":
    main()