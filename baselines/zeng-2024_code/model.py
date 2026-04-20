"""InterpretARA model (Zeng 等, AAAI-2024).

Components:
- Document-level representation via shared BERT + mix pooling + linear.
- Segment-level representation via shared BERT over each segment, then
  mix pooling across segment representations + linear.
- Enriched linguistic representation via shared BERT over the template-based
  natural language description + mix pooling + linear.
- Projection filtering: remove components of segment / linguistic reps that
  are parallel to the document rep (orthogonal projection).
- Supervised contrastive loss on the document representation used alongside
  cross-entropy (Eq. 1 of the paper).
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


def mix_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Average of masked mean-pool and masked max-pool across the seq axis."""
    mask = attention_mask.unsqueeze(-1).float()
    summed = (last_hidden * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1.0)
    mean_pool = summed / counts
    very_neg = torch.finfo(last_hidden.dtype).min
    max_pool = last_hidden.masked_fill(mask == 0, very_neg).max(dim=1).values
    return 0.5 * (mean_pool + max_pool)


def orthogonal_project_remove(target: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    """Remove the component of ``target`` parallel to ``base``.

    Returns ``target - (target . base / |base|^2) * base``.
    """
    base_sq = (base * base).sum(dim=-1, keepdim=True).clamp(min=1e-12)
    coeff = (target * base).sum(dim=-1, keepdim=True) / base_sq
    return target - coeff * base


class InterpretARA(nn.Module):
    def __init__(self, model_name_or_path: str, num_labels: int) -> None:
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name_or_path)
        hidden = self.bert.config.hidden_size
        self.hidden = hidden
        self.doc_linear = nn.Linear(hidden, hidden)
        self.seg_linear = nn.Linear(hidden, hidden)
        self.ling_linear = nn.Linear(hidden, hidden)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(3 * hidden, num_labels)

    def _encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return mix_pool(out.last_hidden_state, attention_mask)

    def forward(
        self,
        doc_input_ids: torch.Tensor,
        doc_attention_mask: torch.Tensor,
        seg_input_ids: torch.Tensor,
        seg_attention_mask: torch.Tensor,
        ling_input_ids: torch.Tensor,
        ling_attention_mask: torch.Tensor,
        **_: Dict,
    ) -> Dict[str, torch.Tensor]:
        B, K, L = seg_input_ids.shape

        # Document view
        f_d = self.doc_linear(self._encode(doc_input_ids, doc_attention_mask))

        # Linguistic view
        f_l = self.ling_linear(self._encode(ling_input_ids, ling_attention_mask))

        # Segment view: encode each of K segments then pool across segments.
        seg_flat_ids = seg_input_ids.view(B * K, L)
        seg_flat_mask = seg_attention_mask.view(B * K, L)
        seg_reps = self._encode(seg_flat_ids, seg_flat_mask).view(B, K, -1)
        # mix-pool over the segment axis (treat each segment as a "token")
        seg_mask_valid = (seg_attention_mask.sum(dim=-1) > 0).float().unsqueeze(-1)  # (B, K, 1)
        mean_seg = (seg_reps * seg_mask_valid).sum(dim=1) / seg_mask_valid.sum(dim=1).clamp(min=1)
        very_neg = torch.finfo(seg_reps.dtype).min
        max_seg = seg_reps.masked_fill(seg_mask_valid == 0, very_neg).max(dim=1).values
        f_s = self.seg_linear(0.5 * (mean_seg + max_seg))

        # Projection filtering: strip the component of f_l / f_s parallel to f_d
        f_l_perp = orthogonal_project_remove(f_l, f_d)
        f_s_perp = orthogonal_project_remove(f_s, f_d)

        fused = torch.cat([f_d, f_s_perp, f_l_perp], dim=-1)
        logits = self.classifier(self.dropout(fused))
        return {"logits": logits, "doc_rep": f_d}


def supervised_contrastive_loss(features: torch.Tensor, labels: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    """Supervised contrastive loss (Khosla et al., 2020).

    features: (B, D), labels: (B,).
    """
    device = features.device
    B = features.shape[0]
    if B < 2:
        return features.sum() * 0.0

    feats = F.normalize(features, dim=-1)
    sim = torch.matmul(feats, feats.T) / temperature
    # numerical stability
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()

    logits_mask = torch.ones_like(sim) - torch.eye(B, device=device)
    exp_sim = torch.exp(sim) * logits_mask
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True).clamp(min=1e-12))

    label_eq = labels.unsqueeze(0).eq(labels.unsqueeze(1)).float()
    pos_mask = label_eq * logits_mask
    pos_count = pos_mask.sum(dim=1)
    valid = pos_count > 0
    if not valid.any():
        return features.sum() * 0.0

    mean_log_prob_pos = (pos_mask * log_prob).sum(dim=1)[valid] / pos_count[valid]
    return -mean_log_prob_pos.mean()
