from pathlib import Path
from datasets import load_dataset, load_from_disk

PROJECT_DIR = Path(__file__).resolve().parent
SAVE_PATH = PROJECT_DIR / "data" / "conll2003" / "saved_dataset"


def main():
    if SAVE_PATH.exists():
        print("Loading the existing local dataset...")
        dataset = load_from_disk(str(SAVE_PATH))
    else:
        print("Downloading CoNLL-2003...")
        print("Internet access is required for this first download.")

        dataset = load_dataset("aksdmi/conll2003")

        SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
        dataset.save_to_disk(str(SAVE_PATH))

    print("\nDATASET SPLITS")
    for split_name, split in dataset.items():
        print(f"{split_name}: {len(split):,} sequences")

    example = dataset["train"][0]

    assert len(example["tokens"]) == len(example["ner_tags"])

    print("\nFIRST EXAMPLE")
    print("Tokens:", example["tokens"])
    print("NER label IDs:", example["ner_tags"])

    print("\nLocal dataset folder:", SAVE_PATH)
    print("Dataset download and loading check passed.")


if __name__ == "__main__":
    main()