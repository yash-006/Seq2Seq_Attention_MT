# Seq2Seq Neural Machine Translation with Bahdanau Attention

## Project Overview

This project implements an English-to-French Neural Machine Translation (NMT) system using a Sequence-to-Sequence (Seq2Seq) architecture with Bahdanau Attention in PyTorch.

The complete training and evaluation workflow is provided in the Jupyter notebook (`notebooks/training_demo.ipynb`), while standalone Python scripts are available for inference, evaluation, visualization, and sample translation generation.

---

# Features

- Seq2Seq Encoder–Decoder Architecture
- Bahdanau Additive Attention
- Beam Search Decoding
- SentencePiece Tokenization
- BLEU Score Evaluation
- ROUGE Score Evaluation
- Perplexity Calculation
- Attention Heatmap Visualization
- GPU (CUDA) Support

---

# Project Structure

```
Seq2Seq_Attention_MT/
│
├── checkpoints/        # Generated after training (ignored in Git)
│
├── configs/
│   └── config.py
│
├── data/
│   ├── processed/
│   │   ├── train.csv
│   │   ├── valid.csv
│   │   └── test.csv
│   ├── raw/
│   └── tokenizer/
│       ├── source.model
│       ├── source.vocab
│       ├── source.txt
│       ├── target.model
│       ├── target.vocab
│       └── target.txt
│
├── logs/
│   └── history.json
│
├── models/
│   ├── attention.py
│   ├── encoder.py
│   ├── decoder.py
│   └── seq2seq.py
│
├── notebooks/
│   └── training_demo.ipynb
│
├── results/
│   ├── attention_heatmap.png
│   ├── evaluation_metrics.json
│   └── sample_translations.txt
│
├── saved_models/       # Generated after training (ignored in Git)
│
├── utils/
│   ├── beam_search.py
│   ├── dataloader.py
│   ├── dataset.py
│   ├── download_dataset.py
│   ├── metrics.py
│   ├── preprocessing.py
│   ├── visualization.py
│   └── vocabulary.py
│
├── evaluate.py
├── inference.py
├── sample_translations.py
├── train.py
├── visualize_attention.py
├── requirements.txt
└── README.md
```

---

# Model Architecture

```
English Sentence
        │
        ▼
BiLSTM Encoder
        │
Hidden States
        │
        ▼
Bahdanau Attention
        │
Context Vector
        │
        ▼
LSTM Decoder
        │
        ▼
French Translation
```

---

# Technologies Used

- Python
- PyTorch
- SentencePiece
- NumPy
- Pandas
- Matplotlib
- NLTK
- rouge-score
- tqdm

---

# Requirements

- Python 3.10+
- PyTorch
- CUDA (optional, for GPU training)

---

# Installation

```bash
git clone git clone https://github.com/yash-006/Seq2Seq_Attention_MT.git

cd Seq2Seq_Attention_MT

pip install -r requirements.txt
```

---

# Training Workflow

The complete training pipeline is implemented in:

```
notebooks/training_demo.ipynb
```

The notebook provides an end-to-end workflow by executing the project scripts in sequence:

- Install project dependencies
- Train the Seq2Seq model
- Validate and save checkpoints
- Save the best trained model
- Run inference on new sentences
- Evaluate the trained model
- Generate sample translations
- Visualize attention weights

The trained model is normally saved as:

```text
saved_models/best_model.pt
```

> **Note:** The trained model checkpoint is not included in this repository because it exceeds GitHub's 100 MB file size limit. Running `train.py` will generate the checkpoint automatically.

---

# Evaluation

Run:

```bash
python evaluate.py
```

Evaluation metrics are saved to:

```
results/evaluation_metrics.json
```

---

# Sample Translation

Generate sample translations using:

```bash
python sample_translations.py
```

Output:

```
results/sample_translations.txt
```

---

# Attention Visualization

Run:

```bash
python visualize_attention.py
```

Output:

```
results/attention_heatmap.png
```

---

# Project Outputs

```
results/
├── evaluation_metrics.json
├── sample_translations.txt
├── attention_heatmap.png
├── loss_curve.png
└── perplexity_curve.png

logs/
└── history.json

saved_models/
└── Generated after training
```

---

# Sample Evaluation Results

| Metric | Value |
|---------|------:|
| BLEU | 0.3861 |
| ROUGE-1 | 0.6667 |
| ROUGE-2 | 0.4740 |
| ROUGE-L | 0.6576 |
| Test Loss | 9.0286 |
| Perplexity | 8338.49 |

---

# Future Improvements

- Larger training dataset
- Transformer-based architecture
- Better hyperparameter tuning
- Improved beam search
- Mixed precision training
- Model quantization for faster inference

---

# Author

**Yash Srivastava**

B.Tech Computer Science Engineering

---

# License

This project is developed for educational and learning purposes.