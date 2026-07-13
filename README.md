# colab link 
https://colab.research.google.com/drive/1c-0polJ7HSLhECvu7fm_CAcUHgaOCqhg#scrollTo=quNF2zHr9tLb

# Question Pair Similarity Detection

A Siamese BERT network trained with triplet loss to detect duplicate/semantically similar question pairs, using the Quora Question Pairs dataset.

## Overview

Given two questions, this project produces a **cosine similarity score** between their embeddings — useful for deciding whether two questions are duplicates. Instead of fine-tuning BERT as a binary classifier, it learns an **embedding space** where semantically similar questions land close together and dissimilar ones land far apart, using a triplet-loss Siamese architecture:

- **Anchor** — `question1`
- **Positive** — `question2` (a known duplicate of the anchor)
- **Negative** — a random unrelated question

The model minimizes the distance between anchor/positive embeddings while maximizing the distance between anchor/negative embeddings.

## Tech Stack

- TensorFlow / Keras
- HuggingFace Transformers (`bert-base-uncased`)
- NLTK, spaCy — text cleaning
- pandas, numpy — data handling
- matplotlib, seaborn, plotly, wordcloud — EDA/visualization

## Setup

```bash
pip install tensorflow tf-keras transformers nltk spacy wordcloud plotly seaborn pandas numpy tqdm
python -m spacy download en_core_web_sm
```

**GPU strongly recommended.** BERT forward/backward passes on CPU can take hours per epoch. Use Colab or Kaggle notebooks for free GPU access.

## Pipeline

1. **Load & clean data** — drop nulls, lowercase, strip non-alphanumeric characters.
2. **EDA** — class balance, question length distributions, word clouds.
3. **Tokenize** — `bert-base-uncased` tokenizer, max length 50, padded/truncated.
4. **Build triplets** — for each duplicate pair (`is_duplicate == 1`), attach a random non-duplicate question as the negative.
5. **Model architecture:**
   - `TFBertModel` → `GlobalAveragePooling1D` → `Dense(512, relu)` (shared embedding sub-model)
   - BERT layers frozen; only the final `Dense` layer is trainable
   - `DistanceLayer` computes squared L2 distance between anchor/positive and anchor/negative embeddings
   - `SiameseModel` wraps the network with a custom triplet-margin training step
6. **Train** — Adam optimizer, low learning rate (1e-5), triplet margin loss.
7. **Inference** — `get_cosine_similarity(sentence1, sentence2)` embeds both sentences and returns their cosine similarity.

## Running

Open the notebook and run cells top to bottom. For a first smoke test:
- Reduce the sampled dataset size before building triplets.
- Set `epochs=2` in the `.fit()` call (found in the cell that defines `transformer_model`, `siamese_network`, and `siamese_model`) instead of `10`.

Once verified end-to-end, scale dataset size and epochs back up for the full training run.

## Results

Achieved 88%+ accuracy on the Quora Question Pairs duplicate-detection task.

## Notes / Known Limitations

- Negative samples are randomly assigned, not mined — there's no guarantee a "negative" question is actually dissimilar, though this is rare in practice given the dataset size.
- BERT layers are frozen during training; only the final projection layer is fine-tuned. This significantly speeds up training but caps how much the embedding space can adapt to this specific task.
