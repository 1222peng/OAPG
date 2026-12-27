from __future__ import annotations

import math

import torch
from torch import nn
from transformers import AutoModel
from tree import all_category_bits, compute_tree_depth


def _sin_cos_position(length: int, dim: int) -> torch.Tensor:
    pe = torch.zeros(length, dim)
    position = torch.arange(0, length, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


class RA2SP(nn.Module):
    def __init__(
        self,
        model_name_or_path: str,
        num_labels: int,
        encoder_layers: int = 2,
        decoder_layers: int = 2,
        num_heads: int = 8,
        dim_feedforward: int | None = None,
        dropout: float = 0.1,
        temperature: float = 2.5,
        beta: float = 0.9,
    ) -> None:
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name_or_path)
        d = self.bert.config.hidden_size
        self.d = d
        self.num_labels = num_labels
        self.depth = compute_tree_depth(num_labels)
        self.temperature = temperature
        self.beta = beta
        ff = dim_feedforward or (4 * d)

        self.label_emb = nn.Embedding(2 * self.depth, d)
        self.query_token = nn.Parameter(torch.randn(d) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=num_heads,
            dim_feedforward=ff,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=encoder_layers)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d,
            nhead=num_heads,
            dim_feedforward=ff,
            dropout=dropout,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=decoder_layers)
        self.head = nn.Linear(d, num_labels)

        self.register_buffer("dec_pos", _sin_cos_position(self.depth, d), persistent=False)

        self.register_buffer(
            "cat_bits", all_category_bits(num_labels, self.depth), persistent=False
        )

    def _encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        hidden = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        pad_mask = attention_mask == 0
        mem = self.encoder(hidden, src_key_padding_mask=pad_mask)
        return mem, pad_mask

    def _teacher_forced_input(self, gt_bits: torch.Tensor) -> torch.Tensor:

        B, T = gt_bits.shape
        device = gt_bits.device

        if T > 1:
            pos_idx = torch.arange(T - 1, device=device).unsqueeze(0)
            emb_ids = 2 * pos_idx + gt_bits[:, : T - 1]
            emb_vecs = self.label_emb(emb_ids)
            query = self.query_token.expand(B, 1, -1)
            dec_in = torch.cat([query, emb_vecs], dim=1)
        else:
            dec_in = self.query_token.expand(B, 1, -1)
        return dec_in + self.dec_pos[:T].unsqueeze(0)

    def forward_teacher(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        gt_bits: torch.Tensor,
    ) -> torch.Tensor:
        mem, pad_mask = self._encode(input_ids, attention_mask)
        dec_in = self._teacher_forced_input(gt_bits)
        T = dec_in.size(1)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(T).to(dec_in.device)
        out = self.decoder(
            tgt=dec_in,
            memory=mem,
            tgt_mask=tgt_mask,
            memory_key_padding_mask=pad_mask,
        )
        return self.head(out)

    @torch.no_grad()
    def predict(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        mem, pad_mask = self._encode(input_ids, attention_mask)
        B = input_ids.size(0)
        device = input_ids.device
        T = self.depth
        N = self.num_labels
        cat_bits = self.cat_bits.to(device)

        dec_in = self.query_token.expand(B, 1, -1) + self.dec_pos[:1].unsqueeze(0)
        active = torch.ones(B, N, dtype=torch.bool, device=device)
        pred_bits = torch.zeros(B, T, dtype=torch.long, device=device)
        all_logits = []

        for t in range(T):
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(dec_in.size(1)).to(device)
            out = self.decoder(
                tgt=dec_in,
                memory=mem,
                tgt_mask=tgt_mask,
                memory_key_padding_mask=pad_mask,
            )
            logit_t = self.head(out[:, -1, :])
            all_logits.append(logit_t.unsqueeze(1))

            probs = torch.sigmoid(logit_t / self.temperature)
            weighted = torch.where(active, probs, self.beta * probs)

            bit_t_per_cat = cat_bits[:, t].unsqueeze(0).expand(B, -1)
            in_left = active & (bit_t_per_cat == 0)
            in_right = active & (bit_t_per_cat == 1)
            left_cnt = in_left.sum(dim=-1).clamp(min=1).float()
            right_cnt = in_right.sum(dim=-1).clamp(min=1).float()
            avg_left = (weighted * in_left.float()).sum(dim=-1) / left_cnt
            avg_right = (weighted * in_right.float()).sum(dim=-1) / right_cnt

            left_empty = in_left.sum(dim=-1) == 0
            right_empty = in_right.sum(dim=-1) == 0
            b_t = (avg_right > avg_left).long()
            b_t = torch.where(left_empty, torch.ones_like(b_t), b_t)
            b_t = torch.where(right_empty, torch.zeros_like(b_t), b_t)
            pred_bits[:, t] = b_t

            match = cat_bits[:, t].unsqueeze(0).expand(B, -1) == b_t.unsqueeze(-1)
            active = active & match

            if t < T - 1:
                next_id = 2 * t + b_t
                next_emb = self.label_emb(next_id).unsqueeze(1)
                next_emb = next_emb + self.dec_pos[t + 1].view(1, 1, -1)
                dec_in = torch.cat([dec_in, next_emb], dim=1)

        cat_idx = torch.zeros(B, dtype=torch.long, device=device)
        for t in range(T):
            cat_idx = cat_idx * 2 + pred_bits[:, t]
        cat_idx = cat_idx.clamp(max=N - 1)
        return {
            "logits": torch.cat(all_logits, dim=1),
            "pred_bits": pred_bits,
            "pred_label": cat_idx,
        }
