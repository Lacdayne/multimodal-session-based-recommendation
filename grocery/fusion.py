"""Shared feature and score fusion for training, evaluation and inference."""

import torch
from torch.nn import functional as F


def early_fusion(logits, text, image, price):
    if text.shape != image.shape or text.shape != price.shape:
        raise ValueError("Early fusion requires one aligned row per product")
    weights = logits.softmax(0)
    return weights[0] * text + weights[1] * image + weights[2] * price


def late_fusion(logits, session_id, items_id, session_content, items_content):
    scores_id = session_id @ items_id.T
    scores_content = session_content @ items_content.T
    if scores_id.shape != scores_content.shape:
        raise ValueError("ID and content scores must cover the same catalog")
    weights = logits.softmax(0)
    return weights[0] * scores_id + weights[1] * scores_content


def wasserstein_distance_matmul(mean1, cov1, mean2, cov2):
    """Pairwise squared Wasserstein distance for diagonal Gaussians."""
    mean1_sq = torch.sum(mean1**2, -1, keepdim=True)
    mean2_sq = torch.sum(mean2**2, -1, keepdim=True)
    mean_term = -2 * torch.matmul(mean1, mean2.transpose(-1, -2)) + mean1_sq + mean2_sq.transpose(-1, -2)
    root1 = torch.sqrt(torch.clamp(cov1, min=1e-24))
    root2 = torch.sqrt(torch.clamp(cov2, min=1e-24))
    cov_term = -2 * torch.matmul(root1, root2.transpose(-1, -2))
    cov_term = cov_term + cov1.sum(-1, keepdim=True) + cov2.sum(-1, keepdim=True).transpose(-1, -2)
    return mean_term + cov_term


def price_adjustment(interest, session_mean, session_cov, item_mean, item_cov):
    """The price lookup includes a padding row. Score columns exclude it."""
    distance = wasserstein_distance_matmul(
        session_mean, F.elu(session_cov) + 1, item_mean, F.elu(item_cov) + 1
    )
    if distance.shape != (interest.size(0), interest.size(1) + 1):
        raise ValueError("Expected one padding column followed by all candidate prices")
    return interest + interest * distance[:, 1:]
