---
title: "从零理解 Transformer 架构"
date: 2026-11-27
description: "理解 Transformer 架构及其核心机制。"
draft: true
translationKey: "transformer"
tags: ["LLM", "Transformer", "Attention"]
categories: ["模型架构"]
math: true
---

## 引言

Transformer 是现代大语言模型的核心架构之一。

## 自注意力机制

自注意力机制允许序列中的 Token
与其他 Token 进行信息交互。

## 数学公式

缩放点积注意力的计算公式为：

$$
\operatorname{Attention}(Q,K,V)
=\operatorname{softmax}
\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

## PyTorch 实现

```python
import torch

def attention(q, k, v):
    scores = q @ k.transpose(-2, -1)
    scores = scores / (q.size(-1) ** 0.5)
    weights = torch.softmax(scores, dim=-1)
    return weights @ v
```

## 参考文献

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
