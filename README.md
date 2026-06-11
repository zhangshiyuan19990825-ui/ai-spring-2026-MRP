# Multimodal Image Search System Using CLIP

## Multimodal Image Search System Using CLIP

This is my Artificial Intelligence final project. The project builds a simple multimodal image search system using CLIP. The system allows users to enter a natural-language text query and returns the Top-K most similar images from an image dataset.

# Project Overview

The goal of this project is to build a text-to-image retrieval system. Instead of predicting one fixed label from an image, the system compares a user’s text query with a collection of images and returns the most semantically similar results.

Example queries used in this project include:

* a dog on grass
* a horse on the road
* a red truck

This project uses CLIP because CLIP can connect text and images in the same embedding space. After both text and images are converted into embeddings, the system uses cosine similarity to rank the images.

# Motivation

Traditional image search often depends on fixed labels, filenames, tags, or metadata. This can be limiting because users usually search using natural language. For example, an image may only be labeled as “dog,” but a user may search for “a dog on grass.”

This project explores how a multimodal model can make image search more flexible by comparing natural-language text with image content.

# Main Idea

The main idea is to use CLIP to encode both images and text queries into vector embeddings.

* The image encoder converts each image into an image embedding.
* The text encoder converts the user’s query into a text embedding.
* The system compares the text embedding with all image embeddings using cosine similarity.
* The images with the highest similarity scores are returned as the Top-K results.

# Dataset

The project uses the STL-10 image dataset.

The demo uses a subset of 400 images:

* 40 images per class
* 10 object categories

The classes include:

* airplane
* bird
* car
* cat
* deer
* dog
* horse
* monkey
* ship
* truck

I used STL-10 because it contains common object categories and is easy to load using Torchvision. It is also small enough for a local class demo.

# Model

The project uses the pretrained CLIP model:

`openai/clip-vit-base-patch32`

The model is loaded from Hugging Face Transformers.

I did not train CLIP from scratch. I used the pretrained model as a feature extractor to create image embeddings and text embeddings.

# Tools Used

* Python
* PyTorch
* Torchvision
* Hugging Face Transformers
* Gradio
* Pandas
* Pillow
* NumPy

# How the System Works

1. The program loads images from the STL-10 dataset.
2. The images are passed into the CLIP image encoder and converted into image embeddings.
3. The image embeddings are saved in a cache folder so the system does not need to recompute them every time.
4. The user enters a natural-language query in the Gradio web interface.
5. The query is passed into the CLIP text encoder and converted into a text embedding.
6. The system calculates cosine similarity between the text embedding and all image embeddings.
7. The system returns the Top-K most similar images with their labels and similarity scores.

# Main Code Sections

## `load_image_library()`

Loads STL-10 images and labels.

## `encode_images()`

Converts images into CLIP image embeddings.

## `load_or_create_image_features()`

Caches image embeddings for faster future runs.

## `search_images()`

Encodes the text query, computes similarity scores, and selects the Top-K images.

## `gradio_search()`

Connects the search function to the Gradio interface.

## `demo.launch()`

Starts the local web application.

# How to Run the Project

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required packages:

```bash
python -m pip install -r requirements.txt
```

Run the application:

```bash
python app.py
```

Open the local Gradio page in a browser:

```text
http://127.0.0.1:7860
```

# Demo

The Gradio interface allows the user to:

* enter a text query
* select the number of results
* click the Search button
* view the Top-K matching images
* view similarity scores

Example queries:

* a dog on grass
* a horse on the road
* a red truck

# Results

The system can return relevant images for natural-language queries. It works better when the query describes objects that are clearly represented in the STL-10 dataset.

The system also shows the similarity score for each returned image, which helps explain how the results are ranked.

# Limitations

The image library is small and only contains 10 STL-10 classes.

Detailed queries may not always return perfect results. For example, the query “a dog on grass” may retrieve some deer images because both dog and deer images can contain green outdoor backgrounds.

The system depends on the pretrained CLIP model and is not fine-tuned for this specific dataset.

# Future Work

In the future, this project could be improved by:

* using a larger and more diverse image dataset
* adding image upload search
* using a vector database such as FAISS for larger-scale retrieval
* testing more complex natural-language queries
* adding evaluation metrics such as Recall@K

# Code and Demo Links

GitHub Repository:

Add GitHub link here

YouTube Demo:

Add YouTube link here

# References

Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., Krueger, G., & Sutskever, I. (2021). Learning Transferable Visual Models From Natural Language Supervision. arXiv:2103.00020.

https://arxiv.org/abs/2103.00020

OpenAI. CLIP: Connecting Text and Images.

https://openai.com/index/clip/

OpenAI CLIP GitHub Repository.

https://github.com/openai/CLIP

Hugging Face CLIP Documentation.

https://huggingface.co/docs/transformers/en/model_doc/clip

Hugging Face openai/clip-vit-base-patch32 Model Card.

https://huggingface.co/openai/clip-vit-base-patch32

PyTorch / Torchvision STL-10 Dataset Documentation.

https://docs.pytorch.org/vision/main/generated/torchvision.datasets.STL10.html

Gradio Documentation.

https://www.gradio.app/docs

Gradio Gallery Documentation.

https://www.gradio.app/docs/gradio/gallery
