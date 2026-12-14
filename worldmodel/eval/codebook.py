"""Step 4: is the codebook actually used? (One of the three step 4 checks.)

A VQ-VAE can reconstruct well while using only a fraction of its codes: the rest are "dead"
(never the nearest match, so the codebook loss never moves them). Two numbers describe usage:

- codes_used / usage_fraction: how many distinct codes appear at all.
- perplexity: exp(entropy) of the code frequencies, i.e. the number of codes a UNIFORM
  distribution would need to have the same entropy. 1 if every cell uses one code, K if all K
  codes are used equally. With ~89% background cells, expect perplexity far below codes_used
  here; that is the data, not a bug. Compare runs with each other, not with K.
"""

from __future__ import annotations

import torch

def code_usage(indices: torch.Tensor, num_codes: int) -> dict[str, float]:
    """Usage statistics of token indices of any shape (e.g. (N, 8, 8)), with codes 0..num_codes-1.

    returns plain Python numbers:
        codes_used:     int, number of distinct codes that appear
        usage_fraction: float, codes_used / num_codes
        perplexity:     float, exp(-sum_k p_k log p_k) over the codes' empirical frequencies p_k
    """

    counts = torch.bincount(indices.flatten(), minlength=num_codes)

    codes_used = (counts > 0).sum()
    usage_fraction = (counts > 0).float().mean()

    probabilities = counts.float() / counts.sum()
    entropy = torch.special.entr(probabilities).sum()

    perplexity = entropy.exp()

    return {
        "codes_used": codes_used.item(),
        "usage_fraction": usage_fraction.item(),
        "perplexity": perplexity.item()
    }
