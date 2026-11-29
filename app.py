from pathlib import Path

import gradio as gr
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    pipeline,
)

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "transformer"

print("Loading your trained transformer...")

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_PATH),
    local_files_only=True,
    use_fast=True,
)

model = AutoModelForTokenClassification.from_pretrained(
    str(MODEL_PATH),
    local_files_only=True,
    use_safetensors=True,
)

model.eval()

ner = pipeline(
    task="token-classification",
    model=model,
    tokenizer=tokenizer,
    aggregation_strategy="first",
    device=-1,
)

COLORS = {
    "PER": "#93C5FD",
    "ORG": "#86EFAC",
    "LOC": "#FDE68A",
    "MISC": "#D8B4FE",
}


def predict_entities(text):
    text = text or ""

    if not text.strip():
        return {"text": "", "entities": []}

    if len(text) > 5000:
        raise gr.Error("Please enter a shorter passage.")

    token_ids = tokenizer(
        text,
        add_special_tokens=True,
        truncation=False,
    )["input_ids"]

    if len(token_ids) > model.config.max_position_embeddings:
        raise gr.Error(
            "This passage exceeds the model's token limit. "
            "Please enter a shorter passage."
        )

    predictions = ner(text)

    entities = [
        {
            "entity_group": item["entity_group"],
            "start": int(item["start"]),
            "end": int(item["end"]),
        }
        for item in predictions
    ]

    return {
        "text": text,
        "entities": entities,
    }


demo = gr.Interface(
    fn=predict_entities,
    inputs=gr.Textbox(
        label="English text",
        lines=5,
        placeholder="Enter a short English passage...",
    ),
    outputs=gr.HighlightedText(
        label="Detected named entities",
        color_map=COLORS,
        show_legend=True,
    ),
    title="Named Entity Recognition System",
    description=(
        "Your fine-tuned DistilBERT model. "
        "PER = Person | ORG = Organization | "
        "LOC = Location | MISC = Miscellaneous. "
        "Predictions update when the input changes."
    ),
    examples=[
        ["Alice works at Microsoft in London."],
        ["The German team visited Paris."],
    ],
    live=True,
)


if __name__ == "__main__":
    print("Starting the local Gradio application...")

    demo.queue(default_concurrency_limit=1).launch(
        theme=gr.themes.Soft(),
        server_name="127.0.0.1",
        share=False,
        inbrowser=True,
    )