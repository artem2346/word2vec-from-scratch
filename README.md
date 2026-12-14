# word2vec from scratch (NumPy)

A minimal implementation of **word2vec (skip-gram with full softmax)** written from scratch in NumPy, with no deep learning frameworks and no automatic differentiation. All gradients are derived and implemented by hand.

The goal of this project is learning: to understand how word embeddings are trained, step by step, from raw text to similar-word search.

## What it does

Given a small text corpus, the model learns a vector (embedding) for every word, so that words appearing in similar contexts end up with similar vectors.

On the toy corpus below the model discovers, without any supervision, that `machine` ≈ `deep` and `powerful` ≈ `interesting`:

```text
I love machine learning.
I love deep learning.
Machine learning is powerful.
Deep learning is interesting.
```

```text
most_similar("machine")  → deep 1.00, i 0.58, is 0.34
most_similar("powerful") → interesting 1.00, learning 0.59, is -0.07
```

These words are never neighbours of each other. They are similar because they share the **same neighbours** (`love`, `learning` and `is` respectively). This is the distributional hypothesis that word2vec is built on.

## Pipeline

```text
text
 → tokenize                    sentences → lists of lowercase tokens
 → build_vocabulary            word_to_idx, idx_to_word
 → generate_training_pairs     (center, context) pairs with a sliding window
 → prepare_training_data       one-hot matrices X (centers) and Y (contexts)
 → initialize_weights          W1 (V × D), W2 (D × V), small random values
 → train
     forward                   H = X·W1,  Z = H·W2,  P = softmax(Z)
     cross_entropy_loss        L = −(1/M) Σ Y·log(P)
     backward                  manual gradients for W1 and W2
     update_weights            gradient descent
 → get_embedding               a word's vector = its row in W1
 → most_similar                cosine similarity against all words
```

## The math

For a batch of `M` training pairs:

| Step | Formula | Shape |
|---|---|---|
| Hidden layer (embedding lookup) | `H = X · W1` | `(M, D)` |
| Logits | `Z = H · W2` | `(M, V)` |
| Probabilities | `P = softmax(Z)` (row-wise, max-subtracted for stability) | `(M, V)` |
| Loss | `L = −(1/M) Σ Y ⊙ log P` | scalar |
| Gradient w.r.t. logits | `dZ = (P − Y) / M` | `(M, V)` |
| Gradient w.r.t. `W2` | `dW2 = Hᵀ · dZ` | `(D, V)` |
| Gradient w.r.t. hidden layer | `dH = dZ · W2ᵀ` | `(M, D)` |
| Gradient w.r.t. `W1` | `dW1 = Xᵀ · dH` | `(V, D)` |
| Update | `W ← W − lr · dW` | |

After training, the rows of `W1` are the word embeddings. `W2` is only needed during training.

A step-by-step derivation of all gradients, written out element by element, is in [docs/derivation.md](docs/derivation.md), together with the original handwritten notes.

## Training results

With `embedding_dim = 3`, `learning_rate = 0.1` and `1000` epochs:

| | Loss | `exp(−loss)` |
|---|---|---|
| Start | 2.079 (= ln 8, random guessing over 8 words) | 12.5% |
| End | ~0.80 | ~45% |

The loss cannot reach 0 on this corpus: most words have several different neighbours (for example, `learning` appears next to `machine`, `deep` and `is` equally often), so the best possible prediction is a distribution over them. The theoretical minimum for this corpus is about 0.78 (~46%).

## Usage

```bash
python3 -m venv venv
source venv/bin/activate
pip install numpy
python3 main.py
```

## Limitations

- **Full softmax** over the whole vocabulary: fine for a toy corpus, too slow for real vocabularies of 100k+ words.
- **One-hot input matrices**: memory grows as `pairs × vocabulary`; real implementations use index lookups instead.
- **Full-batch gradient descent** on a tiny corpus; real training uses mini-batches or SGD over millions of pairs.

## Possible next steps

- Replace one-hot matrices with index-based embedding lookup
- Negative sampling (the trick that makes word2vec scale)
- Train on a real text corpus
- Re-implement the same model in PyTorch and compare with autograd
