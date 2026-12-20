"""Isolated PyTorch blocks from the Grocery experiments, before price scoring.

The containers let the two fusion computations run without the full encoder.
"""

import torch
from torch import nn


class FusionWeights(nn.Module):
    """Trainable logits for the feature and score fusion paths."""

    def __init__(self):
        super().__init__()
        self.modal_weight = nn.Parameter(torch.ones(3))
        self.late_fusion_logits = nn.Parameter(torch.zeros(2))

    def early(self, text_proj, img_proj, price_proj):
        """Combine projected features of equal shape before session encoding."""
        alpha = torch.softmax(self.modal_weight, dim=0)
        item_emb_final = (
            alpha[0] * text_proj +
            alpha[1] * img_proj +
            alpha[2] * price_proj
        )
        return item_emb_final


def late_fusion(model, sess_emb_mm, item_emb_mm, sess_emb_id, item_emb_id):
    """Score each candidate separately for the ID and multimodal branches."""
    scores_mm = torch.mm(sess_emb_mm, torch.transpose(item_emb_mm, 1, 0))
    scores_id = torch.mm(sess_emb_id, torch.transpose(item_emb_id, 1, 0))

    w = torch.softmax(model.late_fusion_logits, dim=0)
    scores_interest = w[0] * scores_id + w[1] * scores_mm
    return scores_interest
