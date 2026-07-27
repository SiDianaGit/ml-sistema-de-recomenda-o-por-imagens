# CBIR Pipeline with CLIP

A complete python pipeline for downloading a small fashion dataset, extracting visual embeddings using the Hugging Face CLIP model, and performing similarity-based image search (Cosine Similarity).

## Features

- Automated dataset download via Kaggle API
- Loading and configuring a local CLIP model (openai/clip-vit-base-patch32) on CPU or GPU
- Generating normalized image embeddings without gradient calculation for memory efficiency
- Finding and displaying the top K most similar images to a given query image

## Prerequisites

Make sure you have the following libraries installed:

```bash
pip install kaggle transformers torch torchvision pillow scikit-learn matplotlib
```

## Setup & Kaggle API

The code uses the `kaggle` library to download the dataset. You must have your Kaggle API credentials (`kaggle.json`) configured on your system (typically in `~/.kaggle/kaggle.json`).

## Code Overview

1.  **Dataset Download (`download_dataset`)**:
    Downloads the `paramaggarwal/fashion-product-images-small` dataset from Kaggle and extracts it to a local folder `./fashion_dataset`.

2.  **CLIP Model Setup (`load_clip_model`)**:
    Loads the `openai/clip-vit-base-patch32` processor and model using the `transformers` library. It automatically detects and uses a GPU if available.

3.  **Embedding Extraction (`get_image_embedding`)**:
    Reads an image, converts it to RGB, processes it through the CLIP model, and returns a normalized embedding vector. Gradient calculation is disabled (`torch.no_grad()`) to save memory.

4.  **Similarity Search & Display (`recommend_similar_images`)**:
    Takes a query image path and a list of catalog image paths. It calculates the cosine similarity between the query embedding and each catalog image embedding. The top results are then plotted using `matplotlib`.

## Usage

When you run the script directly, it will execute a proof of concept:
1. Download the dataset.
2. Load the CLIP model.
3. Select a sample catalog of 50 images.
4. Use the first image in the sample as the query product.
5. Display the query image alongside the top 4 most similar recommendations.

```python
if __name__ == "__main__":
    # 1. Setup
    images_dir = download_dataset()
    processor, model, device = load_clip_model()

    # 2. Load a batch of images for the PoC
    all_images = glob.glob(os.path.join(images_dir, "*.jpg"))
    sample_catalog = all_images[:50]

    # 3. Define a target product
    target_product = sample_catalog[0]

    # 4. Run recommendation
    recommend_similar_images(target_product, sample_catalog, processor, model, device)
```
