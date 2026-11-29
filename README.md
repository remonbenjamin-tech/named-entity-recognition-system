Named Entity Recognition System
An end-to-end Named Entity Recognition (NER) project that implements, trains, evaluates, and compares four deep-learning architectures on the CoNLL-2003 dataset.

The system identifies four entity categories:

PER — Person
ORG — Organization
LOC — Location
MISC — Miscellaneous
The final model is deployed through a Gradio interface that highlights detected entities with color-coded labels.

Project Overview
This project explores the progression from recurrent neural networks to transformer-based architectures for sequence labeling.

Four architectures were implemented and compared:

LSTM
BiLSTM
BiLSTM + CRF
Fine-tuned DistilBERT
The project includes:

CoNLL-2003 dataset exploration
IOB2 sequence labeling
Pretrained GloVe word embeddings
Character-level features for out-of-vocabulary words
Custom CRF implementation with Viterbi decoding
Transformer subword/token-label alignment
Entity-level evaluation using seqeval
Boundary error analysis
Interactive Gradio NER application
Model Performance
All models were evaluated on the same held-out CoNLL-2003 test split using strict entity-level IOB2 evaluation.

Model	Precision	Recall	F1
LSTM	77.12%	78.08%	77.60%
BiLSTM	84.38%	84.74%	84.56%
BiLSTM + CRF	86.12%	84.28%	85.19%
DistilBERT	89.53%	89.89%	89.71%
Best model
Fine-tuned DistilBERT achieved the highest test entity-level F1:

89.71%

Architecture
LSTM
The baseline sequence-labeling model combines:

100-dimensional pretrained GloVe word embeddings
Character-level embeddings
Character BiLSTM features
Word-level unidirectional LSTM
Linear token classifier
BiLSTM
The word-level encoder is changed to a bidirectional LSTM, allowing the model to use both previous and following context.

BiLSTM + CRF
A custom linear-chain CRF is added on top of the BiLSTM emissions.

The CRF implementation includes:

Trainable transition scores
Sequence negative log-likelihood
Viterbi decoding
IOB2 transition constraints
Padding-aware sequence processing
DistilBERT
A base cased DistilBERT checkpoint was fine-tuned for token classification using Hugging Face Transformers.

The transformer pipeline uses:

AutoTokenizer
AutoModelForTokenClassification
Trainer
First-subtoken label alignment
-100 labels for ignored subtokens and special tokens
Word Embeddings and OOV Handling
The recurrent models use pretrained 100-dimensional GloVe embeddings.

GloVe vocabulary coverage in this project was approximately:

88.93%

Words without a matching GloVe vector receive an initialized word representation and additional character-level features.

The transformer handles unfamiliar words using subword tokenization.

CRF Boundary Analysis
Adding the CRF increased test F1 from:

84.56% → 85.19%

The analysis identified:

45 same-type boundary corrections
31 same-type boundary regressions
Example correction
Gold entity:

Kenichi Shimokawa — PER

BiLSTM:

Kenichi

BiLSTM + CRF:

Kenichi Shimokawa

The CRF version recovered the complete multi-token entity boundary.

Example regression
Gold entity:

Hassan Abbas — PER

BiLSTM:

Hassan Abbas

BiLSTM + CRF:

Defender Hassan Abbas

This demonstrates that CRF decoding improved the overall result but did not improve every entity boundary.

Interactive Application
The final fine-tuned DistilBERT model is used in a Gradio application.

Example:

Input:

Alice works at Microsoft in London.

Predicted entities:

Alice → PER
Microsoft → ORG
London → LOC
The application displays predictions using color-coded entity spans.

Project Structure
named-entity-recognition-system/
│
├── app.py
├── download_data.py
├── explore_data.py
├── preprocess.py
├── prepare_batches.py
├── build_embeddings.py
│
├── lstm_model.py
├── crf.py
│
├── train_lstm.py
├── train_bilstm.py
├── train_bilstm_crf.py
│
├── evaluate_models.py
├── analyze_boundaries.py
│
├── results/
│
├── requirements.txt
├── .gitignore
└── README.md