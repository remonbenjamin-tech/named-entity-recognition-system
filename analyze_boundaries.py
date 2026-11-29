import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"


def extract_spans(labels):
    """Extract strict IOB2 spans as (type, start, exclusive_end)."""
    spans = set()
    active_type = None
    start = None

    for position, label in enumerate(labels):
        if label == "O":
            prefix, entity_type = "O", None
        else:
            prefix, entity_type = label.split("-", 1)

        continues = (
            prefix == "I"
            and active_type == entity_type
        )

        if active_type is not None and not continues:
            spans.add((active_type, start, position))
            active_type = None
            start = None

        if prefix == "B":
            active_type = entity_type
            start = position

        # An I- tag without a matching active entity is ignored
        # under this strict IOB2 span extraction.

    if active_type is not None:
        spans.add((active_type, start, len(labels)))

    return spans


def boundary_alternatives(gold_span, predicted_spans):
    entity_type, start, end = gold_span

    return [
        span
        for span in sorted(predicted_spans)
        if (
            span[0] == entity_type
            and span != gold_span
            and max(start, span[1]) < min(end, span[2])
        )
    ]


def describe_span(span, tokens):
    entity_type, start, end = span

    return {
        "type": entity_type,
        "start": start,
        "end_exclusive": end,
        "text": " ".join(tokens[start:end]),
    }


def make_record(base, gold_span, alternatives):
    return {
        "sequence_id": base["sequence_id"],
        "tokens": base["tokens"],
        "gold_entity": describe_span(
            gold_span, base["tokens"]
        ),
        "incorrect_overlapping_entities": [
            describe_span(span, base["tokens"])
            for span in alternatives
        ],
    }


def main():
    with (
        RESULTS_DIR / "bilstm_predictions.json"
    ).open(encoding="utf-8") as file:
        bilstm_records = json.load(file)

    with (
        RESULTS_DIR / "bilstm_crf_predictions.json"
    ).open(encoding="utf-8") as file:
        crf_records = json.load(file)

    if len(bilstm_records) != len(crf_records):
        raise ValueError("Prediction file lengths differ.")

    corrections = []
    regressions = []
    exact_gold_recovered = 0
    exact_gold_lost = 0

    for base, crf in zip(bilstm_records, crf_records):
        for key in ["sequence_id", "tokens", "gold"]:
            if base[key] != crf[key]:
                raise ValueError(
                    f"Records do not align: {key}"
                )

        if not (
            len(base["tokens"])
            == len(base["gold"])
            == len(base["predicted"])
            == len(crf["predicted"])
        ):
            raise ValueError("Token and label lengths differ.")

        gold_spans = extract_spans(base["gold"])
        bilstm_spans = extract_spans(base["predicted"])
        crf_spans = extract_spans(crf["predicted"])

        for gold_span in sorted(gold_spans):
            if (
                gold_span in crf_spans
                and gold_span not in bilstm_spans
            ):
                exact_gold_recovered += 1

                alternatives = boundary_alternatives(
                    gold_span, bilstm_spans
                )

                if alternatives:
                    corrections.append(
                        make_record(
                            base, gold_span, alternatives
                        )
                    )

            if (
                gold_span in bilstm_spans
                and gold_span not in crf_spans
            ):
                exact_gold_lost += 1

                alternatives = boundary_alternatives(
                    gold_span, crf_spans
                )

                if alternatives:
                    regressions.append(
                        make_record(
                            base, gold_span, alternatives
                        )
                    )

    summary = {
        "definition": (
            "Same-type overlapping incorrect span becomes "
            "an exact gold span, or the reverse."
        ),
        "sequences_compared": len(bilstm_records),
        "gold_entities_recovered_by_crf": exact_gold_recovered,
        "gold_entities_lost_with_crf": exact_gold_lost,
        "boundary_corrections": len(corrections),
        "boundary_regressions": len(regressions),
    }

    output_path = RESULTS_DIR / "boundary_analysis.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "summary": summary,
                "corrections": corrections,
                "regressions": regressions,
            },
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("\nBOUNDARY ANALYSIS SUMMARY")
    for key, value in summary.items():
        print(f"{key}: {value}")

    for title, records in [
        ("BOUNDARY CORRECTIONS", corrections),
        ("BOUNDARY REGRESSIONS", regressions),
    ]:
        print(f"\n{title}: FIRST THREE EXAMPLES")

        if not records:
            print("No examples matched this definition.")

        for record in records[:3]:
            print("\nSequence:", record["sequence_id"])
            print("Text:", " ".join(record["tokens"]))
            print("Gold entity:", record["gold_entity"])
            print(
                "Incorrect overlapping entities:",
                record["incorrect_overlapping_entities"],
            )

    print("\nSaved analysis:", output_path)
    print("Boundary analysis completed successfully.")


if __name__ == "__main__":
    main()