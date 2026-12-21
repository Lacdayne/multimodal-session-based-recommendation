"""Grocery session encoder adapted from Zhang et al. See docs/methodology.md."""

from pathlib import Path
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data.batches import Catalog
from .fusion import early_fusion, late_fusion, price_adjustment, wasserstein_distance_matmul

FEATURES = {
    "imgMatrixpca": "image_embedding",
    "textMatrixpca": "text_embedding",
    "imgTextMatrixpca": "text_img_embedding",
    "textImgMatrixpca": "img_text_embedding",
}
FUSION_MODES = ("baseline", "early", "late")


class MultiHeadSelfAttention(torch.nn.Module):
    def __init__(self, hidden_size, activate="relu", head_num=2, dropout=0, initializer_range=0.02):
        super(MultiHeadSelfAttention, self).__init__()

        self.hidden_size = hidden_size
        self.head_num = head_num
        if (self.hidden_size) % head_num != 0:
            raise ValueError("Feature width must be divisible by the head count")
        self.head_dim = self.hidden_size // self.head_num

        self.query = torch.nn.Linear(self.hidden_size, self.hidden_size)
        self.key = torch.nn.Linear(self.hidden_size, self.hidden_size)
        self.value = torch.nn.Linear(self.hidden_size, self.hidden_size)
        self.concat_weight = torch.nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        torch.nn.init.normal_(self.query.weight, 0, initializer_range)
        torch.nn.init.normal_(self.key.weight, 0, initializer_range)
        torch.nn.init.normal_(self.value.weight, 0, initializer_range)
        torch.nn.init.normal_(self.concat_weight.weight, 0, initializer_range)
        self.dropout = torch.nn.Dropout(dropout)

    def dot_score(self, encoder_output):
        query = self.dropout(self.query(encoder_output))
        key = self.dropout(self.key(encoder_output))
        queries = torch.stack(query.chunk(self.head_num, -1), 0)
        keys = torch.stack(key.chunk(self.head_num, -1), 0)
        dots = queries.matmul(keys.permute(0, 1, 3, 2)) / math.sqrt(self.head_dim)
        return dots

    def forward(self, encoder_outputs, mask=None):
        attention_energies = self.dot_score(encoder_outputs)
        value = self.dropout(self.value(encoder_outputs))

        values = torch.stack(value.chunk(self.head_num, -1))

        if mask is not None:
            eye = torch.eye(mask.shape[-1], device=mask.device)
            new_mask = torch.clamp_max((1 - (1 - mask.float()).unsqueeze(1).permute(0, 2, 1).bmm(
                (1 - mask.float()).unsqueeze(1))) + eye, 1)
            attention_energies = attention_energies - new_mask * 1e12
            weights = F.softmax(attention_energies, dim=-1)
            weights = weights * (1 - new_mask)
        else:
            weights = F.softmax(attention_energies, dim=2)

        outputs = weights.matmul(values)
        outputs = torch.cat([outputs[i] for i in range(outputs.shape[0])], dim=-1)
        outputs = self.dropout(self.concat_weight(outputs))

        return outputs


class PositionWiseFeedForward(torch.nn.Module):
    def __init__(self, hidden_size, initializer_range=0.02):
        super(PositionWiseFeedForward, self).__init__()
        self.final1 = torch.nn.Linear(hidden_size, hidden_size * 4, bias=True)
        self.final2 = torch.nn.Linear(hidden_size * 4, hidden_size, bias=True)
        torch.nn.init.normal_(self.final1.weight, 0, initializer_range)
        torch.nn.init.normal_(self.final2.weight, 0, initializer_range)

    def forward(self, x):
        x = F.relu(self.final1(x))
        x = self.final2(x)
        return x


class TransformerLayer(torch.nn.Module):
    def __init__(self, hidden_size, activate="relu", head_num=4, dropout=0, attention_dropout=0,
                 initializer_range=0.02):
        super(TransformerLayer, self).__init__()
        self.dropout = torch.nn.Dropout(dropout)
        self.mh = MultiHeadSelfAttention(hidden_size=hidden_size, activate=activate, head_num=head_num,
                                         dropout=attention_dropout, initializer_range=initializer_range)
        self.pffn = PositionWiseFeedForward(hidden_size, initializer_range=initializer_range)
        self.layer_norm = torch.nn.LayerNorm(hidden_size)

    def forward(self, encoder_outputs, mask=None):
        encoder_outputs = self.layer_norm(encoder_outputs + self.dropout(self.mh(encoder_outputs, mask)))
        encoder_outputs = self.layer_norm(encoder_outputs + self.dropout(self.pffn(encoder_outputs)))
        return encoder_outputs


class FeatureProjection(torch.nn.Module):
    def __init__(self, input_size, out_size, dropout=0.2):
        super(FeatureProjection, self).__init__()
        self.dropout = torch.nn.Dropout(dropout)
        self.activate = torch.nn.Tanh()
        self.mlp_1 = nn.Linear(input_size, out_size)
        self.mlp_2 = nn.Linear(out_size, out_size)

    def forward(self, emb_trans):
        emb_trans = self.dropout(self.activate(self.mlp_1(emb_trans)))
        emb_trans = self.dropout(self.activate(self.mlp_2(emb_trans)))
        return emb_trans


class TokenProjection(torch.nn.Module):
    def __init__(self, input_size, out_size, dropout=0.2):
        super(TokenProjection, self).__init__()
        self.dropout = torch.nn.Dropout(dropout)
        self.activate = torch.nn.Tanh()
        self.mlp_s = nn.Linear(input_size, int(input_size / 2))

    def forward(self, emb_trans):
        results = self.dropout(self.activate(self.mlp_s(emb_trans)))
        return results


class LayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-12):
        """Construct a layernorm module in the TF style (epsilon inside the square root).
        """
        super(LayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x):
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.weight * x + self.bias


class GroceryRanker(nn.Module):
    """Return full-catalog scores and the training-only auxiliary loss.

    The layer names and dimensions match the saved Grocery state dictionary.
    Every scoring path accepts right-padded, one-based product IDs.
    """

    def __init__(
        self, catalog: Catalog, feature_dir: Path, fusion="baseline", *,
        emb_size=64, feature_emb_size=128, layers=2, num_heads=2,
        feature_num=4, lam=0.005, num_negatives=1, modality_dropout=0.0,
        use_entity=False, miss_image=False, miss_text=False,
    ):
        super().__init__()
        if fusion not in FUSION_MODES:
            raise ValueError(f"Unknown fusion mode {fusion!r}")
        if layers < 2 or layers % 2:
            raise ValueError("Text and image attention layers must come in pairs")
        self.fusion_mode = fusion
        self.use_entity = use_entity
        self.miss_image = miss_image
        self.miss_text = miss_text
        self.modality_dropout = modality_dropout
        self.emb_size = emb_size
        self.img_emb_size = self.text_emb_size = self.feature_emb_size = feature_emb_size
        self.n_node = self.n_price = catalog.size
        self.n_category = max(catalog.categories) + 1
        self.layers = layers
        self.lam = lam
        self.num_negatives = num_negatives
        self.num_heads = num_heads
        self.feature_num = feature_num
        self.register_buffer("price_list", torch.tensor(catalog.prices), persistent=False)
        self.register_buffer("category_list", torch.tensor(catalog.categories), persistent=False)

        # Retain the archived parameter names for strict checkpoint loading.
        self.early_mlp = nn.Sequential(
            nn.Linear(self.emb_size * 3, self.emb_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(self.emb_size, self.emb_size),
        )

        self.modal_weight = nn.Parameter(torch.ones(3))

        self.late_fusion_logits = nn.Parameter(torch.zeros(2))

        self.transformers = nn.ModuleList(
            TransformerLayer(feature_emb_size, head_num=num_heads, dropout=0.6)
            for _ in range(layers)
        )

        def projections():
            return nn.ModuleList(
                FeatureProjection(feature_emb_size, feature_emb_size, dropout=0.6)
                for _ in range(feature_num)
            )

        self.mlp_img = projections()
        self.mlp_text = projections()
        for i in range(1, 5):
            layers_for_token = nn.ModuleList(
                TokenProjection(emb_size * 2, emb_size, dropout=0.5) for _ in range(layers // 4)
            )
            setattr(self, f"mlp_merge_star{i}", layers_for_token)

        self.mlp_star_f1 = nn.Linear(self.feature_emb_size * 4, self.emb_size)
        self.mlp_star_f2 = nn.Linear(self.emb_size, self.emb_size)

        self.embedding = nn.Embedding(self.n_node, self.emb_size)
        self.cate_embedding = nn.Embedding(self.n_category, self.emb_size)

        self.LayerNorm = LayerNorm(self.emb_size, eps=1e-12)

        self.price_mean_embedding = nn.Embedding(self.n_price, self.emb_size)
        self.price_cov_embedding = nn.Embedding(self.n_price, self.emb_size)

        self.star_emb1 = nn.Embedding(self.n_node, self.feature_emb_size)
        self.star_emb2 = nn.Embedding(self.n_node, self.feature_emb_size)
        self.star_emb3 = nn.Embedding(self.n_node, self.feature_emb_size)
        self.star_emb4 = nn.Embedding(self.n_node, self.feature_emb_size)
        torch.nn.init.normal_(self.star_emb1.weight, 0, 0.02)
        torch.nn.init.normal_(self.star_emb2.weight, 0, 0.02)
        torch.nn.init.normal_(self.star_emb3.weight, 0, 0.02)
        torch.nn.init.normal_(self.star_emb4.weight, 0, 0.02)

        self.mean_dense = nn.Linear(self.emb_size, self.emb_size)
        self.cov_dense = nn.Linear(self.emb_size, self.emb_size)

        for name in FEATURES.values():
            setattr(self, name, nn.Embedding(catalog.size, feature_emb_size))

        self.entity_price_embedding = nn.Embedding(max(catalog.prices) + 1, self.emb_size)
        self.entity_cate_embedding = nn.Embedding(max(catalog.categories) + 1, self.emb_size)

        self.entity_proj = nn.Linear(self.emb_size, self.emb_size)

        self.pos_embedding = nn.Embedding(2000, self.emb_size)
        self.pos_pri_embedding = nn.Embedding(2000, self.emb_size)

        self.img_mlp = nn.Linear(self.img_emb_size, self.emb_size)
        self.text_mlp = nn.Linear(self.text_emb_size, self.emb_size)
        self.pri_mlp = nn.Linear(self.emb_size, self.emb_size)
        self.id_mlp = nn.Linear(self.emb_size, self.emb_size)

        self.active = nn.ReLU()
        self.w_1 = nn.Linear(self.emb_size * 2, self.emb_size)
        self.w_2 = nn.Linear(self.emb_size, 1)
        self.glu1 = nn.Linear(self.emb_size, self.emb_size)
        self.glu2 = nn.Linear(self.emb_size, self.emb_size, bias=False)

        if self.emb_size % num_heads != 0:
            raise ValueError(
                "The hidden size (%d) is not a multiple of the number of attention "
                "heads (%d)" % (emb_size, num_heads))

        self.attention_head_size = int(emb_size / num_heads)
        self.all_head_size = int(self.num_heads * self.attention_head_size)
        self.mean_query = nn.Linear(self.emb_size, self.emb_size)
        self.mean_key = nn.Linear(self.emb_size, self.emb_size)
        self.mean_value = nn.Linear(self.emb_size, self.emb_size)
        self.cov_query = nn.Linear(self.emb_size, self.emb_size)
        self.cov_key = nn.Linear(self.emb_size, self.emb_size)
        self.cov_value = nn.Linear(self.emb_size, self.emb_size)
        self.elu_activation = nn.ELU()

        self.dropout = nn.Dropout(0.2)
        self.emb_dropout = nn.Dropout(0.25)
        self.dropout1 = nn.Dropout(0.1)
        self.dropout2 = nn.Dropout(0.2)
        self.dropout3 = nn.Dropout(0.3)
        self.dropout5 = nn.Dropout(0.5)
        self.dropout7 = nn.Dropout(0.7)

        self.initialize_parameters(Path(feature_dir))

    @torch.no_grad()
    def initialize_parameters(self, feature_dir):
        # The research snapshot reset the copied tables. Load them last.
        bound = 1.0 / math.sqrt(self.emb_size)
        for weight in self.parameters():
            weight.uniform_(-bound, bound)
        for stem, attr in FEATURES.items():
            values = np.load(feature_dir / f"{stem}.npy", allow_pickle=False)
            dest = getattr(self, attr).weight
            if values.shape != tuple(dest.shape) or not np.isfinite(values).all():
                raise ValueError(f"Invalid {stem}, expected finite {tuple(dest.shape)}")
            dest.copy_(torch.from_numpy(values))

    def generate_sess_emb(self, item_embedding, session_item, mask):
        """Pool interaction history and encode the final valid price position."""
        price_mean_emb = self.price_mean_embedding.weight
        price_cov_emb = self.price_cov_embedding.weight
        category_emb = self.cate_embedding.weight
        sess_price = self.price_list[session_item]
        sess_category = self.category_list[session_item]
        session_len = mask.sum(1, keepdim=True)
        device = session_item.device
        seq_len = session_item.size(1)

        zeros = torch.zeros(1, self.emb_size, device=device)
        mask = mask.float().unsqueeze(-1)

        item_embedding = torch.cat([zeros, item_embedding], 0)
        price_mean_embedding = torch.cat([zeros, price_mean_emb], 0)
        price_cov_embedding = torch.cat([zeros, price_cov_emb], 0)
        category_embedding = torch.cat([zeros, category_emb], 0)

        seq_h = item_embedding[session_item]
        seq_pri_mean = price_mean_embedding[sess_price]
        seq_pri_cov = price_cov_embedding[sess_price]
        seq_cate = category_embedding[sess_category]

        session_len_float = session_len.float().to(device)
        hs = torch.sum(seq_h, dim=1) / session_len_float

        hs = hs.unsqueeze(1).repeat(1, seq_len, 1)

        nh = torch.sigmoid(self.glu1(seq_h) + self.glu2(hs))
        beta = self.w_2(nh)
        beta = beta * mask
        interest_pre = torch.sum(beta * seq_h, dim=1)

        seq_pri_mean_emb = self.LayerNorm(seq_pri_mean) + self.LayerNorm(seq_cate)
        seq_pri_mean_emb = self.dropout2(seq_pri_mean_emb)

        seq_pri_cov_emb = self.LayerNorm(seq_pri_cov) + self.LayerNorm(seq_cate)
        seq_pri_cov_emb = self.dropout2(seq_pri_cov_emb)
        seq_pri_cov_emb = self.elu_activation(seq_pri_cov_emb) + 1

        attention_mask = mask.permute(0, 2, 1).unsqueeze(1)
        attention_mask = (1.0 - attention_mask) * -10000.0

        mixed_mean_query_layer = self.mean_query(seq_pri_mean_emb)
        mixed_mean_key_layer = self.mean_key(seq_pri_mean_emb)
        mixed_mean_value_layer = self.mean_value(seq_pri_mean_emb)

        mixed_cov_query_layer = self.elu_activation(self.cov_query(seq_pri_cov_emb)) + 1
        mixed_cov_key_layer = self.elu_activation(self.cov_key(seq_pri_cov_emb)) + 1
        mixed_cov_value_layer = self.elu_activation(self.cov_value(seq_pri_cov_emb)) + 1

        attention_head_size = int(self.emb_size / self.num_heads)

        mean_query_layer = self.transpose_for_scores(mixed_mean_query_layer, attention_head_size)
        mean_key_layer = self.transpose_for_scores(mixed_mean_key_layer, attention_head_size)
        mean_value_layer = self.transpose_for_scores(mixed_mean_value_layer, attention_head_size)

        cov_query_layer = self.transpose_for_scores(mixed_cov_query_layer, attention_head_size)
        cov_key_layer = self.transpose_for_scores(mixed_cov_key_layer, attention_head_size)
        cov_value_layer = self.transpose_for_scores(mixed_cov_value_layer, attention_head_size)

        attention_scores = -wasserstein_distance_matmul(
            mean_query_layer, cov_query_layer, mean_key_layer, cov_key_layer
        )
        attention_scores = attention_scores / math.sqrt(attention_head_size)
        attention_scores = attention_scores + attention_mask
        attention_probs = nn.Softmax(dim=-1)(attention_scores)
        attention_probs = self.dropout(attention_probs)

        mean_context_layer = torch.matmul(attention_probs, mean_value_layer)
        cov_context_layer = torch.matmul(attention_probs ** 2, cov_value_layer)

        mean_context_layer = mean_context_layer.permute(0, 2, 1, 3).contiguous()
        cov_context_layer = cov_context_layer.permute(0, 2, 1, 3).contiguous()

        new_context_layer_shape = mean_context_layer.size()[:-2] + (self.emb_size,)
        mean_context_layer = mean_context_layer.view(*new_context_layer_shape)
        cov_context_layer = cov_context_layer.view(*new_context_layer_shape)

        mean_hidden_states = self.mean_dense(mean_context_layer)
        mean_hidden_states = self.dropout2(mean_hidden_states)
        mean_hidden_states = self.LayerNorm(mean_hidden_states + seq_pri_mean)

        cov_hidden_states = self.cov_dense(cov_context_layer)
        cov_hidden_states = self.dropout2(cov_hidden_states)
        cov_hidden_states = self.LayerNorm(cov_hidden_states + seq_pri_cov)

        item_pos = torch.arange(1, seq_len + 1, device=device).unsqueeze(0).expand_as(session_item)
        item_pos = item_pos.float() * mask.squeeze(2)
        item_last_num = torch.max(item_pos, dim=1)[0].unsqueeze(1).expand_as(item_pos)

        last_pos_t = torch.where(
            item_pos - item_last_num >= 0,
            torch.ones(1, device=device),
            torch.zeros(1, device=device)
        )

        mean_hidden_states = last_pos_t.unsqueeze(2).expand_as(mean_hidden_states) * mean_hidden_states
        sess_price_mean = torch.sum(mean_hidden_states, dim=1)

        cov_hidden_states = last_pos_t.unsqueeze(2).expand_as(cov_hidden_states) * cov_hidden_states
        sess_price_cov = torch.sum(cov_hidden_states, dim=1)

        price_item_mean = price_mean_embedding[self.price_list] + category_embedding[self.category_list]
        price_item_cov = price_cov_embedding[self.price_list] + category_embedding[self.category_list]
        return interest_pre, sess_price_mean, sess_price_cov, price_item_mean, price_item_cov

    def fusion_img_text(self, image, text):
        """Pass four shared tokens through paired text and image encoders."""
        image_tokens = torch.stack([layer(image) for layer in self.mlp_img], dim=1)
        text_tokens = torch.stack([layer(text) for layer in self.mlp_text], dim=1)
        shared = torch.stack([
            self.star_emb1.weight, self.star_emb2.weight,
            self.star_emb3.weight, self.star_emb4.weight,
        ], dim=1)
        for i in range(0, self.layers, 2):
            encoded = self.transformers[i + 1](torch.cat([shared, text_tokens], 1))
            shared = (encoded[:, :4] + shared) / 2
            text_tokens = encoded[:, 4:] + text_tokens
            encoded = self.transformers[i](torch.cat([shared, image_tokens], 1))
            shared = (encoded[:, :4] + shared) / 2
            image_tokens = encoded[:, 4:] + image_tokens
        merged = self.dropout2(shared.flatten(1))
        merged = self.dropout2(self.active(self.mlp_star_f1(merged)))
        return self.dropout2(self.active(self.mlp_star_f2(merged)))

    def contrastive(self, image, text):
        def term(embeddings, generated):
            similarities = torch.exp(embeddings @ generated.T)
            top = similarities.topk(self.num_negatives, dim=1).values
            return torch.log10(top.sum(1)).sum() - torch.log10(similarities.diag()).sum()

        return term(image, self.img_text_embedding.weight) + term(text, self.text_img_embedding.weight)

    def transpose_for_scores(self, x, attention_head_size):
        shape = x.size()[:-1] + (self.num_heads, attention_head_size)
        return x.view(*shape).permute(0, 2, 1, 3)

    def forward(self, items):
        if items.ndim != 2 or not items.size(0) or not items.size(1):
            raise ValueError("Expected a nonempty batch of session prefixes")
        mask = items.ne(0)
        if (items < 0).any() or (items > self.n_node).any() or not mask[:, 0].all():
            raise ValueError("Each prefix needs at least one valid product")
        if (mask[:, 1:] & ~mask[:, :-1]).any():
            raise ValueError("Only right padding is supported")

        image = self.image_embedding.weight
        text = self.text_embedding.weight
        # Neither evaluation nor the UI needs the two catalog-by-catalog loss matrices.
        loss = self.lam * self.contrastive(image, text) if self.training else image.new_zeros(())
        image_proj, text_proj = self.img_mlp(image), self.text_mlp(text)
        if self.training and self.modality_dropout > 0:
            hide_image = torch.rand((), device=items.device) < self.modality_dropout
            hide_text = torch.rand((), device=items.device) < self.modality_dropout
        else:
            hide_image = not self.training and self.miss_image
            hide_text = not self.training and self.miss_text
        if hide_image:
            image, image_proj = torch.zeros_like(image), torch.zeros_like(image_proj)
        if hide_text:
            text, text_proj = torch.zeros_like(text), torch.zeros_like(text_proj)

        if self.fusion_mode == "early":
            price_proj = self.pri_mlp(self.price_mean_embedding.weight)
            content = early_fusion(self.modal_weight, text_proj, image_proj, price_proj)
        else:
            content = self.fusion_img_text(image, text)
        if self.use_entity:
            entity = self.entity_price_embedding(self.price_list) + self.entity_cate_embedding(self.category_list)
            content = content + self.entity_proj(entity)[1:]

        session, mean, cov, item_mean, item_cov = self.generate_sess_emb(content, items, mask)
        if self.fusion_mode == "late":
            ids = self.id_mlp(self.embedding.weight)
            session_id, *_ = self.generate_sess_emb(ids, items, mask)
            interest = late_fusion(self.late_fusion_logits, session_id, ids, session, content)
        else:
            interest = session @ content.T
        return price_adjustment(interest, mean, cov, item_mean, item_cov), loss
