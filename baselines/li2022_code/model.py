"""Li et al. (2022) unified model.

Architecture (paper \u00a73):

         text ----BERT encoder----> h_bert  (D)
                                        \\
         handcrafted features --MLP-->  h_feat (D)
                                        /
                  Feature Projection: project h_feat onto the orthogonal
                  complement of h_bert (removes the part already captured
                  by BERT, keeping only the *new* linguistic information).

                            h_feat_orth  =  h_feat  -  (<h_feat, h_bert>
                                                       / ||h_bert||^2) * h_bert

                  [h_bert ; h_feat_orth]  ---Linear--->  logits (C)
"""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel


class FeatureProjection(nn.Module):
    """Project vec ``a`` onto the orthogonal complement of vec ``b``."""

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # a, b: (B, D)
        dot = (a * b).sum(dim=-1, keepdim=True)
        denom = (b * b).sum(dim=-1, keepdim=True).clamp(min=1e-8)
        return a - (dot / denom) * b


class Li2022Model(nn.Module):
    def __init__(self, model_name: str, num_labels: int, n_features: int,
                 feat_hidden: int = 256, dropout: float = 0.2,
                 use_projection: bool = True):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        hidden = self.bert.config.hidden_size
        self.feat_mlp = nn.Sequential(
            nn.Linear(n_features, feat_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feat_hidden, hidden),
        )
        self.use_projection = use_projection
        self.proj = FeatureProjection() if use_projection else None
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden * 2, num_labels)

    def _pool(self, bert_out) -> torch.Tensor:
        if getattr(bert_out, "pooler_output", None) is not None:
            return bert_out.pooler_output
        return bert_out.last_hidden_state[:, 0]

    def forward(self, input_ids, attention_mask, features):
        bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        h_bert = self._pool(bert_out)
        h_feat = self.feat_mlp(features)
        if self.use_projection:
            h_feat = self.proj(h_feat, h_bert)
        h = torch.cat([h_bert, h_feat], dim=-1)
        h = self.dropout(h)
        return self.classifier(h)
