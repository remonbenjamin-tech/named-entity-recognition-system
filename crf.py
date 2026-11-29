import itertools

import torch
from torch import nn


class LinearChainCRF(nn.Module):
    def __init__(self, label_names):
        super().__init__()

        self.label_names = list(label_names)
        self.num_tags = len(self.label_names)

        self.start_transitions = nn.Parameter(
            torch.zeros(self.num_tags)
        )
        self.end_transitions = nn.Parameter(
            torch.zeros(self.num_tags)
        )

        # transitions[previous_tag, next_tag]
        self.transitions = nn.Parameter(
            torch.zeros(self.num_tags, self.num_tags)
        )

        allowed_start = torch.ones(
            self.num_tags, dtype=torch.bool
        )
        allowed_transitions = torch.ones(
            self.num_tags,
            self.num_tags,
            dtype=torch.bool,
        )

        for next_id, next_label in enumerate(self.label_names):
            if next_label.startswith("I-"):
                allowed_start[next_id] = False
                entity_type = next_label[2:]

                for previous_id, previous_label in enumerate(
                    self.label_names
                ):
                    allowed_transitions[
                        previous_id, next_id
                    ] = previous_label in {
                        f"B-{entity_type}",
                        f"I-{entity_type}",
                    }

        self.register_buffer("allowed_start", allowed_start)
        self.register_buffer(
            "allowed_transitions", allowed_transitions
        )

    def _scores(self):
        start = self.start_transitions.masked_fill(
            ~self.allowed_start,
            float("-inf"),
        )

        transitions = self.transitions.masked_fill(
            ~self.allowed_transitions,
            float("-inf"),
        )

        return start, transitions, self.end_transitions

    def _validate(self, emissions, mask, tags=None):
        if emissions.ndim != 3:
            raise ValueError(
                "Emissions must have shape [batch, tokens, tags]."
            )

        if emissions.shape[-1] != self.num_tags:
            raise ValueError("Incorrect number of tag scores.")

        if mask.shape != emissions.shape[:2]:
            raise ValueError("Mask shape does not match emissions.")

        if mask.dtype != torch.bool:
            raise ValueError("Mask must contain Boolean values.")

        if emissions.shape[0] == 0 or emissions.shape[1] == 0:
            raise ValueError("Empty batches/sequences are unsupported.")

        if not mask[:, 0].all():
            raise ValueError(
                "Every sequence must have at least one real token."
            )

        if (mask[:, 1:] & ~mask[:, :-1]).any():
            raise ValueError("Padding must be at the sequence end.")

        if not torch.isfinite(emissions).all():
            raise ValueError("Emission scores must be finite.")

        if tags is not None:
            if tags.shape != mask.shape:
                raise ValueError("Tag shape does not match mask.")

            if tags.dtype != torch.long:
                raise ValueError("Tags must use torch.long.")

            real_tags = tags[mask]

            if ((real_tags < 0) | (real_tags >= self.num_tags)).any():
                raise ValueError("A real token has an invalid tag ID.")

    def _log_partition(self, emissions, mask):
        start, transitions, end = self._scores()

        scores = start.unsqueeze(0) + emissions[:, 0]

        for position in range(1, emissions.shape[1]):
            candidates = (
                scores.unsqueeze(2)
                + transitions.unsqueeze(0)
                + emissions[:, position].unsqueeze(1)
            )

            next_scores = torch.logsumexp(
                candidates, dim=1
            )

            scores = torch.where(
                mask[:, position].unsqueeze(1),
                next_scores,
                scores,
            )

        return torch.logsumexp(
            scores + end.unsqueeze(0),
            dim=1,
        )

    def _gold_score(self, emissions, tags, mask):
        start, transitions, end = self._scores()

        # Replace padded -100 labels before indexing.
        safe_tags = tags.masked_fill(~mask, 0)
        rows = torch.arange(
            emissions.shape[0],
            device=emissions.device,
        )

        first_tags = safe_tags[:, 0]

        if not self.allowed_start[first_tags].all():
            raise ValueError(
                "Invalid IOB2 gold sequence: starts with I-."
            )

        scores = (
            start[first_tags]
            + emissions[rows, 0, first_tags]
        )

        for position in range(1, emissions.shape[1]):
            previous_tags = safe_tags[:, position - 1]
            current_tags = safe_tags[:, position]
            active = mask[:, position]

            valid_transition = self.allowed_transitions[
                previous_tags, current_tags
            ]

            if (active & ~valid_transition).any():
                raise ValueError(
                    "Invalid IOB2 transition in gold labels."
                )

            increment = (
                transitions[previous_tags, current_tags]
                + emissions[rows, position, current_tags]
            )

            # Do not multiply -inf by zero at padded positions.
            scores = scores + torch.where(
                active,
                increment,
                torch.zeros_like(increment),
            )

        last_positions = mask.long().sum(dim=1) - 1
        last_tags = safe_tags[rows, last_positions]

        return scores + end[last_tags]

    def forward(self, emissions, tags, mask):
        self._validate(emissions, mask, tags)

        loss = (
            self._log_partition(emissions, mask)
            - self._gold_score(emissions, tags, mask)
        )

        return loss.mean()

    @torch.no_grad()
    def decode(self, emissions, mask):
        self._validate(emissions, mask)

        start, transitions, end = self._scores()
        paths = []

        # Decode each unpadded sequence.
        for row in range(emissions.shape[0]):
            length = int(mask[row].sum().item())
            scores = start + emissions[row, 0]
            backpointers = []

            for position in range(1, length):
                candidates = (
                    scores.unsqueeze(1) + transitions
                )

                best_scores, previous_tags = candidates.max(
                    dim=0
                )

                scores = (
                    best_scores + emissions[row, position]
                )

                backpointers.append(previous_tags)

            last_tag = int((scores + end).argmax().item())
            path = [last_tag]

            for previous_tags in reversed(backpointers):
                last_tag = int(previous_tags[last_tag].item())
                path.append(last_tag)

            paths.append(list(reversed(path)))

        return paths


def main():
    torch.manual_seed(42)

    # Small tag set allows exhaustive enumeration.
    labels = ["O", "B-PER", "I-PER"]
    crf = LinearChainCRF(labels)

    with torch.no_grad():
        for parameter in crf.parameters():
            parameter.uniform_(-0.2, 0.2)

    emissions = torch.randn(
        2, 3, len(labels), requires_grad=True
    )

    mask = torch.tensor(
        [
            [True, True, True],
            [True, False, False],
        ],
        dtype=torch.bool,
    )

    tags = torch.tensor(
        [
            [1, 2, 0],
            [0, -100, -100],
        ],
        dtype=torch.long,
    )

    loss = crf(emissions, tags, mask)
    assert torch.isfinite(loss)

    paths = crf.decode(emissions, mask)
    assert [len(path) for path in paths] == [3, 1]

    # Check partition and decoding against every valid path.
    start, transitions, end = crf._scores()
    partitions = crf._log_partition(emissions, mask)

    with torch.no_grad():
        for row, length in enumerate([3, 1]):
            valid_paths = []
            path_scores = []

            for path in itertools.product(
                range(len(labels)), repeat=length
            ):
                if not crf.allowed_start[path[0]]:
                    continue

                if any(
                    not crf.allowed_transitions[
                        path[position - 1], path[position]
                    ]
                    for position in range(1, length)
                ):
                    continue

                score = (
                    start[path[0]]
                    + emissions[row, 0, path[0]]
                    + end[path[-1]]
                )

                for position in range(1, length):
                    score = (
                        score
                        + transitions[
                            path[position - 1], path[position]
                        ]
                        + emissions[row, position, path[position]]
                    )

                valid_paths.append(list(path))
                path_scores.append(score)

            stacked_scores = torch.stack(path_scores)

            expected_partition = torch.logsumexp(
                stacked_scores, dim=0
            )

            assert torch.allclose(
                partitions[row],
                expected_partition,
                atol=1e-5,
            )

            best_index = int(stacked_scores.argmax().item())
            assert paths[row] == valid_paths[best_index]

    # Padded emissions must not affect loss or predictions.
    changed_emissions = emissions.detach().clone()
    changed_emissions[1, 1:] = 1000.0

    changed_loss = crf(changed_emissions, tags, mask)

    assert torch.allclose(
        loss.detach(), changed_loss.detach(), atol=1e-5
    )
    assert crf.decode(changed_emissions, mask) == paths

    loss.backward()

    assert emissions.grad is not None
    assert torch.isfinite(emissions.grad).all()
    assert torch.all(emissions.grad[1, 1:] == 0)

    for parameter in crf.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()

    print("\nCRF CHECK")
    print("Loss:", round(loss.item(), 4))
    print("Decoded tag IDs:", paths)
    print(
        "Decoded labels:",
        [[labels[index] for index in path] for path in paths],
    )
    print("Exhaustive partition check: passed")
    print("Exhaustive Viterbi check: passed")
    print("Padding invariance check: passed")
    print("Gradient check: passed")
    print("Custom CRF checks completed successfully.")


if __name__ == "__main__":
    main()