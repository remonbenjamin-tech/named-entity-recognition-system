# Named Entity Recognition System

**End-to-end Named Entity Recognition with LSTM, BiLSTM, BiLSTM + CRF, and fine-tuned DistilBERT.**

🏆 **Best Model:** Fine-tuned DistilBERT  
📊 **Test Entity-Level F1:** 89.71%  
🌐 **Live Demo:** https://huggingface.co/spaces/Remokhalil/named-entity-recognition-system

## Live Application Demo

![NER Gradio Demo](ner_demo.png)

---

## Project Overview

This project implements an end-to-end Named Entity Recognition (NER) pipeline and compares four deep-learning architectures on the CoNLL-2003 dataset.

The system identifies four entity categories:

- **PER** - Person
- **ORG** - Organization
- **LOC** - Location
- **MISC** - Miscellaneous

The complete workflow covers dataset exploration, preprocessing, model training, evaluation, boundary-error analysis, and deployment through an interactive Gradio application.

---

## Architectures

Four architectures were implemented and compared:

1. **LSTM**
2. **BiLSTM**
3. **BiLSTM + CRF**
4. **Fine-tuned DistilBERT**

---

## Final Test Results

All four models were evaluated on the same held-out CoNLL-2003 test split using strict entity-level IOB2 evaluation with `seqeval`.

| Model | Precision | Recall | F1 |
|---|---:|---:|---:|
| LSTM | 77.12% | 78.08% | 77.60% |
| BiLSTM | 84.38% | 84.74% | 84.56% |
| BiLSTM + CRF | 86.12% | 84.28% | 85.19% |
| **DistilBERT** | **89.53%** | **89.89%** | **89.71%** |

### Best Model

The fine-tuned **DistilBERT** model achieved the strongest test performance:

**89.71% entity-level F1**

---

## LSTM Architecture

The baseline recurrent sequence-labeling model combines:

- 100-dimensional pretrained GloVe word embeddings
- Character embeddings
- Character-level BiLSTM features
- Word-level unidirectional LSTM
- Linear token classifier

The character-level representation provides information for words missing from the pretrained word-embedding vocabulary.

---

## BiLSTM Architecture

The second model replaces the unidirectional word-level LSTM with a **bidirectional LSTM**.

The bidirectional encoder allows the model to use both previous and following context when predicting an entity label.

Test F1 improved from **77.60% to 84.56%**.

---

## BiLSTM + CRF

The third architecture adds a custom linear-chain **Conditional Random Field (CRF)** on top of the BiLSTM emission scores.

The CRF implementation includes:

- Trainable transition scores
- Sequence negative log-likelihood
- Viterbi decoding
- IOB2 transition constraints
- Padding-aware sequence processing

Test F1 improved from **84.56% to 85.19%**.

---

## CRF Boundary Analysis

The project compares BiLSTM and BiLSTM + CRF predictions to investigate entity-boundary behavior.

Across **3,453 test sequences**, the analysis identified:

- **45 same-type boundary corrections**
- **31 same-type boundary regressions**

### Example: CRF Boundary Correction

| Output | Entity span |
|---|---|
| Gold entity | `Kenichi Shimokawa` - PER |
| BiLSTM | `Kenichi` |
| BiLSTM + CRF | `Kenichi Shimokawa` |

The CRF version recovered the complete multi-token entity.

### Example: CRF Boundary Regression

| Output | Entity span |
|---|---|
| Gold entity | `Hassan Abbas` - PER |
| BiLSTM | `Hassan Abbas` |
| BiLSTM + CRF | `Defender Hassan Abbas` |

The CRF improved the overall model F1, but it did not improve every entity boundary.

---

## Word Embeddings and OOV Handling

The recurrent models use pretrained **100-dimensional GloVe embeddings**.

GloVe vocabulary coverage in this project was approximately **88.93%**.

Words without matching GloVe vectors receive initialized word representations together with additional character-level features.

The transformer model handles unfamiliar words using **subword tokenization**.

---

## Transformer Fine-Tuning

A base cased **DistilBERT** checkpoint was fine-tuned for token classification.

The Hugging Face pipeline uses:

- `AutoTokenizer`
- `AutoModelForTokenClassification`
- `Trainer`
- `DataCollatorForTokenClassification`
- First-subtoken label alignment
- `-100` labels for ignored subtokens and special tokens
- Strict IOB2 entity-level evaluation using `seqeval`

The transformer achieved the strongest overall test result: **89.71% F1**.

---

## Interactive Gradio Application

The best-performing DistilBERT model is deployed as an interactive Gradio application on Hugging Face Spaces.

### Try the live application

https://huggingface.co/spaces/Remokhalil/named-entity-recognition-system

Example input:

```text
Alice works at Microsoft in London.
```

Predicted entities:

- **Alice** - PER
- **Microsoft** - ORG
- **London** - LOC

The application displays predictions using color-coded entity spans.

---

## Dataset

The project uses the **CoNLL-2003 Named Entity Recognition dataset**.

| Split | Sequences | Tokens |
|---|---:|---:|
| Train | 14,041 | 203,621 |
| Validation | 3,250 | 51,362 |
| Test | 3,453 | 46,435 |

Entity categories:

- PER
- ORG
- LOC
- MISC

> **Note:** The CoNLL-2003 label set used in this project does not contain a separate DATE entity category.

---

## Evaluation

Evaluation uses `seqeval` with strict IOB2 entity matching.

The project reports:

- Precision
- Recall
- F1
- Per-entity performance for PER, ORG, LOC, and MISC

The test split was kept separate from training and validation-based model selection.

---

## Project Structure

```text
named-entity-recognition-system/
|
|-- app.py
|-- download_data.py
|-- explore_data.py
|-- preprocess.py
|-- prepare_batches.py
|-- build_embeddings.py
|
|-- lstm_model.py
|-- crf.py
|
|-- train_lstm.py
|-- train_bilstm.py
|-- train_bilstm_crf.py
|
|-- evaluate_models.py
|-- analyze_boundaries.py
|
|-- results/
|-- ner_demo.png
|-- requirements.txt
|-- .gitignore
|-- README.md
```

Large datasets, pretrained embeddings, model checkpoints, virtual environments, and local application data are excluded from the GitHub repository.

---

## Technologies

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- DistilBERT
- GloVe
- seqeval
- Gradio
- NumPy
- pandas
- scikit-learn

---

## Deployment

The final DistilBERT model is hosted separately on Hugging Face and used by a public Gradio Space.

🌐 **Live Demo:**  
https://huggingface.co/spaces/Remokhalil/named-entity-recognition-system

The deployment runs independently of the local development laptop.

---

## Key Learning Outcomes

This project demonstrates:

- Building an NLP sequence-labeling pipeline end to end
- Training recurrent neural networks for NER
- Using pretrained GloVe embeddings
- Character-level OOV handling
- Implementing a CRF and Viterbi decoding
- Comparing LSTM and BiLSTM architectures
- Fine-tuning DistilBERT using Hugging Face Transformers
- Aligning labels with transformer subtokens
- Performing strict entity-level evaluation
- Conducting boundary-error analysis
- Deploying an NLP model using Gradio and Hugging Face Spaces

---

## Author

**Remon Khalil**

Personal machine learning and NLP learning project.
