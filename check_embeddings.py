import json
from pathlib import Path

import torch

PROJECT_DIR = Path(__file__).resolve().parent
ARTIFACTS = PROJECT_DIR / "artifacts"

with (ARTIFACTS / "vocabularies.json").open(
    encoding="utf-8"
) as file:
    vocab = json.load(file)

matrix = torch.load(
    ARTIFACTS / "glove_embeddings.pt",
    map_location="cpu",
    weights_only=True,
)

# This check expects the saved file to contain a tensor.
if not isinstance(matrix, torch.Tensor):
    print("Saved object type:", type(matrix).__name__)

    if isinstance(matrix, dict):
        print("Available keys:", list(matrix.keys()))

    raise TypeError(
        "The saved file contains a container rather than a tensor. "
        "Share the output so we can select the correct matrix."
    )

word_to_id = vocab["word_to_id"]
pad_id = word_to_id["<PAD>"]

print("Matrix shape:", tuple(matrix.shape))
print("Vocabulary size:", len(word_to_id))
print("Data type:", matrix.dtype)

assert matrix.ndim == 2, "Expected a two-dimensional matrix."
assert matrix.shape[0] == len(word_to_id), (
    "Matrix rows do not match the vocabulary size."
)
assert matrix.shape[1] == 100, (
    "Expected 100-dimensional GloVe vectors."
)
assert matrix.is_floating_point(), (
    "Embedding values must use a floating-point data type."
)
assert torch.isfinite(matrix).all().item(), (
    "The matrix contains invalid numerical values."
)

padding_is_zero = torch.all(matrix[pad_id] == 0).item()
print("Padding vector is zero:", padding_is_zero)

assert padding_is_zero, (
    "The padding vector should be zero before training."
)

print("Embedding matrix check completed successfully.")