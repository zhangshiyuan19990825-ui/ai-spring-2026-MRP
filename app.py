"""
Multimodal Image Search System Using CLIP
Artificial Intelligence Final Project

This app builds a simple text-to-image search system:
1. Load a small image library from the STL-10 dataset.
2. Encode images with a pretrained CLIP image encoder.
3. Encode the user's text query with a CLIP text encoder.
4. Compute cosine similarity between text and image embeddings.
5. Display the top matching images in a Gradio web interface.
"""

import os
import random
from typing import List, Tuple

import pandas as pd
import torch
import gradio as gr
from PIL import Image
from torchvision.datasets import STL10
from transformers import CLIPModel, CLIPProcessor


# -----------------------------
# 1. Project Settings
# -----------------------------

MODEL_NAME = "openai/clip-vit-base-patch32"
DATA_ROOT = "./data"
CACHE_DIR = "./cache"
CACHE_FILE = os.path.join(CACHE_DIR, "stl10_clip_features.pt")

# Keep the demo small so it runs well on a normal laptop.
MAX_PER_CLASS = 40
BATCH_SIZE = 32

CLASS_NAMES = [
    "airplane", "bird", "car", "cat", "deer",
    "dog", "horse", "monkey", "ship", "truck"
]


def get_device() -> str:
    """Use GPU if available; otherwise run on CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        # Apple Silicon acceleration. If this creates issues, change this to "cpu".
        return "mps"
    return "cpu"


DEVICE = get_device()
print(f"Using device: {DEVICE}")


# -----------------------------
# 2. Dataset Loading
# -----------------------------


def load_image_library(max_per_class: int = 40) -> Tuple[List[Image.Image], List[str]]:
    """
    Load a balanced subset of STL-10 images.

    STL-10 contains 10 visual object classes. For this demo, we only keep a
    limited number of images from each class so the project is fast to run.
    """
    dataset = STL10(root=DATA_ROOT, split="test", download=True)

    images: List[Image.Image] = []
    labels: List[str] = []
    counts = {i: 0 for i in range(len(CLASS_NAMES))}

    for img, label in dataset:
        if counts[label] < max_per_class:
            images.append(img.convert("RGB"))
            labels.append(CLASS_NAMES[label])
            counts[label] += 1

        if all(counts[i] >= max_per_class for i in counts):
            break

    return images, labels


print("Loading STL-10 image dataset...")
IMAGES, LABELS = load_image_library(max_per_class=MAX_PER_CLASS)
print(f"Loaded {len(IMAGES)} images.")


# -----------------------------
# 3. Model Loading
# -----------------------------

print("Loading CLIP model and processor...")
PROCESSOR = CLIPProcessor.from_pretrained(MODEL_NAME)
MODEL = CLIPModel.from_pretrained(MODEL_NAME).to(DEVICE)
MODEL.eval()
print(f"Loaded model: {MODEL_NAME}")


# -----------------------------
# 4. Image Embedding Creation
# -----------------------------


def normalize_features(features: torch.Tensor) -> torch.Tensor:
    """Normalize feature vectors for cosine similarity."""
    return features / features.norm(dim=-1, keepdim=True)


def get_clip_image_features(inputs) -> torch.Tensor:
    """
    Create projected CLIP image embeddings.

    Some Transformers versions return a structured model output from the vision
    backbone, so this helper explicitly takes the pooled vision output and then
    applies CLIP's visual projection layer. The result is a normal tensor that
    can be normalized and compared with text embeddings.
    """
    vision_outputs = MODEL.vision_model(pixel_values=inputs["pixel_values"])
    pooled_output = vision_outputs.pooler_output
    image_features = MODEL.visual_projection(pooled_output)
    return image_features


def get_clip_text_features(inputs) -> torch.Tensor:
    """Create projected CLIP text embeddings as a normal tensor."""
    text_outputs = MODEL.text_model(
        input_ids=inputs["input_ids"],
        attention_mask=inputs.get("attention_mask"),
    )
    pooled_output = text_outputs.pooler_output
    text_features = MODEL.text_projection(pooled_output)
    return text_features


@torch.no_grad()
def encode_images(image_list: List[Image.Image], batch_size: int = 32) -> torch.Tensor:
    """Encode all images into CLIP image embeddings."""
    all_features = []

    for i in range(0, len(image_list), batch_size):
        batch_images = image_list[i:i + batch_size]

        inputs = PROCESSOR(
            images=batch_images,
            return_tensors="pt",
            padding=True
        ).to(DEVICE)

        image_features = get_clip_image_features(inputs)
        image_features = normalize_features(image_features)
        all_features.append(image_features.cpu())

        print(f"Encoded images {i + len(batch_images)} / {len(image_list)}")

    return torch.cat(all_features, dim=0)


def load_or_create_image_features() -> torch.Tensor:
    """
    Load image embeddings from cache if available.
    If not available, create them and save them.
    """
    os.makedirs(CACHE_DIR, exist_ok=True)

    if os.path.exists(CACHE_FILE):
        print("Loading cached image features...")
        cached = torch.load(CACHE_FILE, map_location="cpu")

        # Basic cache safety check.
        if (
            cached.get("model_name") == MODEL_NAME
            and cached.get("max_per_class") == MAX_PER_CLASS
            and len(cached.get("labels", [])) == len(LABELS)
        ):
            return cached["image_features"]

        print("Cache exists but settings changed. Rebuilding cache...")

    print("Creating image features. This may take a moment during the first run...")
    image_features = encode_images(IMAGES, batch_size=BATCH_SIZE)

    torch.save(
        {
            "model_name": MODEL_NAME,
            "max_per_class": MAX_PER_CLASS,
            "image_features": image_features,
            "labels": LABELS,
        },
        CACHE_FILE,
    )

    print("Image features saved to cache.")
    return image_features


IMAGE_FEATURES = load_or_create_image_features().to(DEVICE)
print("Image feature shape:", IMAGE_FEATURES.shape)


# -----------------------------
# 5. Search Logic
# -----------------------------

@torch.no_grad()
def search_images(query: str, top_k: int = 5):
    """
    Search images using a natural-language text query.

    CLIP maps the text query and all images into a shared embedding space.
    We rank images by cosine similarity to the query.
    """
    if query is None or query.strip() == "":
        query = "a dog"

    top_k = int(top_k)
    top_k = max(1, min(top_k, len(IMAGES)))

    text_inputs = PROCESSOR(
        text=[query],
        return_tensors="pt",
        padding=True
    ).to(DEVICE)

    text_features = get_clip_text_features(text_inputs)
    text_features = normalize_features(text_features)

    # Because both vectors are normalized, dot product = cosine similarity.
    scores = IMAGE_FEATURES @ text_features.T
    scores = scores.squeeze(1)

    top_scores, top_indices = torch.topk(scores, k=top_k)

    gallery_results = []
    table_rows = []

    for rank, (idx, score) in enumerate(
        zip(top_indices.cpu().tolist(), top_scores.cpu().tolist()),
        start=1,
    ):
        img = IMAGES[idx].resize((224, 224))
        label = LABELS[idx]

        caption = f"#{rank} | label: {label} | similarity: {score:.3f}"
        gallery_results.append((img, caption))

        table_rows.append(
            {
                "Rank": rank,
                "Dataset Label": label,
                "Similarity Score": round(score, 4),
            }
        )

    result_table = pd.DataFrame(table_rows)
    return gallery_results, result_table


# -----------------------------
# 6. Gradio Interface
# -----------------------------


def gradio_search(query: str, top_k: int):
    return search_images(query, top_k)


def random_example():
    examples = [
        "a dog on grass",
        "a red truck",
        "an airplane",
        "a ship on water",
        "a cat",
        "a horse",
        "a monkey",
        "a bird",
        "a car on the road",
    ]
    return random.choice(examples)


with gr.Blocks(title="Multimodal Image Search with CLIP") as demo:
    gr.Markdown(
        """
        # Multimodal Image Search System Using CLIP

        This final project demonstrates a simple **text-to-image search system**.
        The user enters a natural-language query, and the system returns the most similar images from the STL-10 dataset.

        **Example queries:**
        - a dog on grass
        - a red truck
        - an airplane
        - a ship on water
        - a cat
        - a horse
        """
    )

    with gr.Row():
        query_box = gr.Textbox(
            label="Text Query",
            placeholder="Example: a dog on grass",
            value="a dog on grass",
        )
        top_k_slider = gr.Slider(
            minimum=1,
            maximum=10,
            value=5,
            step=1,
            label="Number of Results",
        )

    with gr.Row():
        search_button = gr.Button("Search")
        random_button = gr.Button("Random Example")

    gallery = gr.Gallery(
        label="Top Matching Images",
        columns=5,
        height=350,
    )

    result_table = gr.Dataframe(
        label="Similarity Scores",
        interactive=False,
    )

    gr.Examples(
        examples=[
            ["a dog on grass", 5],
            ["a red truck", 5],
            ["an airplane", 5],
            ["a ship on water", 5],
            ["a cat", 5],
            ["a horse", 5],
            ["a monkey", 5],
            ["a bird", 5],
        ],
        inputs=[query_box, top_k_slider],
    )

    search_button.click(
        fn=gradio_search,
        inputs=[query_box, top_k_slider],
        outputs=[gallery, result_table],
    )

    query_box.submit(
        fn=gradio_search,
        inputs=[query_box, top_k_slider],
        outputs=[gallery, result_table],
    )

    random_button.click(
        fn=random_example,
        inputs=None,
        outputs=query_box,
    )


if __name__ == "__main__":
    demo.launch()
