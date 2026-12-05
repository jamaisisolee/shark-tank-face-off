"""How Tip-Adapter's memory turns similarities into votes.

Tip-Adapter's score for a query face q is

    score = zero-shot logits + alpha * (weights over the stored faces) @ (class-balanced labels)

Two ways to compute the weights:

  "exp"       the original (GATE) weighting: exp(-beta * (1 - cos)).
              Problem found at the GATE: the weights only depend on the ABSOLUTE cosine. When all
              cosines are about the same (raw CLIP faces: all ~0.68; founder-normalised: all ~0;
              identity directions removed: all ~0.85) every stored face gets nearly the same weight,
              so the votes are either tiny or just the class mix, and the memory changes almost
              no predictions.

  "zsoftmax"  scale-free weighting (ours): for each query, standardise its cosines to the stored
              faces (subtract their mean, divide by their SD), keep only the top-m, and take a
              softmax with temperature tau. The weights always sum to 1 and depend only on how much
              MORE similar a stored face is than the others, so one alpha means the same thing for
              every feature version, and the memory can actually vote.
"""

import numpy as np


def exp_weights(cos: np.ndarray, beta: float) -> np.ndarray:
    """Original Tip-Adapter affinity, one row per query: exp(-beta * (1 - cos))."""
    return np.exp(-beta * (1.0 - cos))


def zsoftmax_weights(cos: np.ndarray, tau: float, m: int | None) -> np.ndarray:
    """Standardised, top-m, temperature softmax over the stored faces (each row sums to 1).

    cos : (queries x stored faces) cosine similarities
    tau : temperature on the standardised scale (higher = only the closest faces count)
    m   : keep the m most similar stored faces per query; None = all
    """
    # Standardise each query's cosines, so the weights depend on RELATIVE similarity only.
    z = (cos - cos.mean(axis=1, keepdims=True)) / (cos.std(axis=1, keepdims=True) + 1e-8)
    logits = tau * z
    if m is not None and m < cos.shape[1]:
        # Everything below each row's m-th largest value is dropped (weight 0).
        kth = np.partition(logits, -m, axis=1)[:, -m][:, None]
        logits = np.where(logits >= kth, logits, -np.inf)
    logits -= logits.max(axis=1, keepdims=True)   # numerically stable softmax
    w = np.exp(logits)
    return w / w.sum(axis=1, keepdims=True)


def memory_votes(weights: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Per-class votes: weights (queries x stored) @ class-balanced one-hot labels (stored x classes)."""
    return weights @ values
