from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from PIL import Image
import numpy as np
import base64
import io

# Import necessary libraries from Hugging Face
from datasets import load_dataset
from transformers import AutoFeatureExtractor, AutoModel

# --- 1. Application Setup ---
# Initialize FastAPI app
app = FastAPI(title="Visual Product Recommendation API")

# --- 2. Model and Dataset Loading (Global) ---
# This section runs only once when the application starts.
# Loading models and data is time-consuming, so we do it here to avoid
# reloading on every API request, which would be very slow.

print("Loading model and feature extractor...")
# Load the pre-trained Vision Transformer (ViT) model and its feature extractor
# This model is excellent for creating general-purpose image embeddings.
MODEL_CKPT = 'google/vit-base-patch16-224'
extractor = AutoFeatureExtractor.from_pretrained(MODEL_CKPT)
model = AutoModel.from_pretrained(MODEL_CKPT)
print("Model and feature extractor loaded successfully.")

print("Loading embeddings dataset from Hugging Face Hub...")
# IMPORTANT: Replace this with your own dataset repository from Step 2
# DATASET_REPO = "Gauravannad/fashion-dataset-embeddings"
DATASET_REPO = "Gauravannad/fashion-products-embeddings"
# Load the dataset containing pre-computed embeddings
try:
    dataset = load_dataset(DATASET_REPO, split="train")
    print("Dataset loaded successfully.")

    # Add a FAISS index to the 'embeddings' column for fast similarity search
    # This creates a highly optimized index for finding nearest neighbors.
    print("Adding FAISS index to the dataset...")
    dataset.add_faiss_index(column="embeddings")
    print("FAISS index added successfully.")
    DATASET_LOADED = True
except Exception as e:
    print(f"ERROR: Failed to load dataset or add FAISS index: {e}")
    DATASET_LOADED = False

# --- 3. Helper Functions ---

def extract_embeddings(image: Image.Image) -> np.ndarray:
    """Converts an image into a numerical vector (embedding)."""
    # Use the feature extractor to preprocess the image
    image_pp = extractor(image.convert("RGB"), return_tensors="pt")
    # Pass the preprocessed image to the model to get the features
    features = model(**image_pp).last_hidden_state[:, 0].detach().numpy()
    return features.squeeze()

def pil_to_base64(image: Image.Image) -> str:
    """Converts a PIL Image object to a Base64 encoded string."""
    buffered = io.BytesIO()
    image.save(buffered, format="JPEG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


# --- 4. API Endpoint ---

@app.post("/recommend/")
async def recommend_products(file: UploadFile = File(...)):
    """
    Receives an uploaded image, finds similar products, and returns them.
    """
    if not DATASET_LOADED:
        return JSONResponse(status_code=500, content={"error": "Server is not ready. Dataset not loaded."})

    # Read the uploaded image file
    contents = await file.read()
    uploaded_image = Image.open(io.BytesIO(contents))

    # Generate an embedding for the uploaded image
    query_embedding = extract_embeddings(uploaded_image)

    # Use the FAISS index to find the 6 most similar images
    # We ask for 6 because the most similar image is often the query image itself or a near-duplicate.
    try:
        scores, retrieved_examples = dataset.get_nearest_examples(
            "embeddings", query_embedding, k=6
        )
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": f"Failed to retrieve recommendations: {e}"})


    # Prepare the results to be sent back as JSON
    recommendations = []
    for i in range(len(retrieved_examples["image"])):
        # Convert each recommended PIL image to a Base64 string
        img_base64 = pil_to_base64(retrieved_examples["image"][i])
        recommendations.append(img_base64)

    # Return the list of Base64 encoded images
    return JSONResponse(content={"recommendations": recommendations})

@app.get("/")
def read_root():
    return {"status": "API is running. POST to /recommend/ to get recommendations."}


if __name__ == "__main__":
    # Allow running the API with `python main.py`
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
