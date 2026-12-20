"""Embedding blocks from the Grocery notebook. Encoders are passed in by the caller."""

import numpy as np
import torch
from PIL import Image
from sklearn.decomposition import PCA


def encode_text(meta_final, text_model):
    """Encode catalog descriptions in ascending item ID order."""
    #chuẩn bị text theo item_id
    meta_final = meta_final.sort_values("item_id").reset_index(drop=True)

    texts = meta_final["text"].fillna("").astype(str).tolist()

    #encode text
    text_embeddings = text_model.encode(
        texts,
        batch_size=256,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False
    )
    return text_embeddings


def encode_images_clip(image_paths, model, processor, device="cuda", batch_size=64):
    all_features = []

    for start in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[start:start + batch_size]
        images = []

        for p in batch_paths:
            try:
                img = Image.open(p).convert("RGB")
            except:
                img = Image.new("RGB", (224, 224), color=(255, 255, 255))
            images.append(img)

        inputs = processor(images=images, return_tensors="pt", padding=True)
        pixel_values = inputs["pixel_values"].to(device)

        with torch.no_grad():
            feats = model.get_image_features(pixel_values=pixel_values)

            # đề phòng vài version trả object thay vì tensor
            if hasattr(feats, "image_embeds"):
                feats = feats.image_embeds
            elif hasattr(feats, "pooler_output"):
                feats = feats.pooler_output
            elif hasattr(feats, "last_hidden_state"):
                feats = feats.last_hidden_state.mean(dim=1)

            feats = feats.cpu().numpy()

        all_features.append(feats)

    return np.concatenate(all_features, axis=0)


def reduce_features(text_embeddings, image_embeddings):
    """Fit separate 128-dimensional PCA projections in the original row order."""
    TEXT_PCA_DIM = 128
    IMG_PCA_DIM = 128

    text_pca = PCA(n_components=TEXT_PCA_DIM, random_state=42)
    img_pca = PCA(n_components=IMG_PCA_DIM, random_state=42)

    text_embeddings_pca = text_pca.fit_transform(text_embeddings)
    image_embeddings_pca = img_pca.fit_transform(image_embeddings)
    return text_embeddings_pca, image_embeddings_pca
