---
title: "Understanding the Transformer from Scratch"
date: 2026-11-27
description: "An introduction to the Transformer architecture."
draft: true
translationKey: "transformer"
tags: ["LLM", "Transformer", "Attention"]
categories: ["Model Architecture"]
math: true
---

## Introduction

The Transformer is a fundamental architecture
behind modern large language models.

## Self-Attention

Self-attention allows tokens to interact
with other tokens in a sequence.

## Mathematical Formulation

The scaled dot-product attention is defined as:

$$
\operatorname{Attention}(Q,K,V)
=\operatorname{softmax}
\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

## PyTorch Implementation

```python
import torch

def attention(q, k, v):
    scores = q @ k.transpose(-2, -1)
    scores = scores / (q.size(-1) ** 0.5)
    weights = torch.softmax(scores, dim=-1)
    return weights @ v
```

## References

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
