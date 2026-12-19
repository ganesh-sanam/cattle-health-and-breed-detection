import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np

# --------------------------------------------------
# Model configuration & auto-download (Hugging Face Hub)
# --------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Set HF_REPO_ID as an environment variable to override the default Hugging Face repo.
HF_REPO_ID = os.getenv("HF_REPO_ID", "GANESH1905/OPEN_CV_CB")
HF_TOKEN = os.getenv("HF_TOKEN") or None

DISEASE_MODEL_FILE = "model1.keras"
BREED_MODEL_FILE = "breed_model_clean.keras"


def ensure_model(filename, repo_id=None, token=None):
    """Return local path to model file, downloading from Hugging Face Hub if missing."""
    local_path = os.path.join(BASE_DIR, filename)
    if os.path.exists(local_path):
        return local_path

    repo_id = repo_id if repo_id is not None else HF_REPO_ID
    token = token if token is not None else HF_TOKEN

    if not repo_id:
        raise FileNotFoundError(
            f"Missing model file '{filename}' in {BASE_DIR}. "
            "Place it there manually or set the HF_REPO_ID environment variable "
            "(e.g. 'your-username/cattle-health-models') to download it from Hugging Face Hub."
        )

    from huggingface_hub import hf_hub_download

    print(f"Downloading {filename} from Hugging Face Hub ({repo_id})...")
    return hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=BASE_DIR,
        token=token,
    )


def ensure_models():
    """Ensure both required .keras models exist locally."""
    disease_path = ensure_model(DISEASE_MODEL_FILE)
    breed_path = ensure_model(BREED_MODEL_FILE)
    return disease_path, breed_path


# --------------------------------------------------
# Load models (safe for Keras 3.x)
# --------------------------------------------------
disease_model_path, breed_model_path = ensure_models()
disease_model = load_model(disease_model_path, compile=False)
breed_model = load_model(breed_model_path, compile=False)

print("Disease model loaded")
print("Breed model loaded")

# --------------------------------------------------
# Class labels
# --------------------------------------------------
disease_classes = ["healthy", "lumpy", "mastitis"]

breed_classes = [
    "Banni buffalo",
    "Bhadawari buffalo",
    "Gir",
    "Godavari buffalo",
    "Jafarabadi buffalo",
    "Murrah buffalo",
    "Ongole",
    "Poda Thurpu",
    "Red Sindhi",
    "Sahiwal",
    "jersy",
    "punganur"
]

# --------------------------------------------------
# Image preprocessing
# --------------------------------------------------
def preprocess(image_path):
    img = load_img(image_path, target_size=(224, 224))
    img = img_to_array(img) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

# --------------------------------------------------
# Disease prediction with healthy fallback
# --------------------------------------------------
def predict_disease(image_path):
    preds = disease_model.predict(preprocess(image_path), verbose=0)[0]

    DISEASE_THRESHOLD = 0.60  # 60%

    # index of healthy class
    healthy_index = disease_classes.index("healthy")

    # find best disease excluding healthy
    best_disease_idx = np.argmax([
        p if i != healthy_index else 0
        for i, p in enumerate(preds)
    ])

    best_disease_conf = preds[best_disease_idx]

    if best_disease_conf >= DISEASE_THRESHOLD:
        disease = disease_classes[best_disease_idx]
        confidence = best_disease_conf
    else:
        disease = "Healthy (No disease detected)"
        confidence = 1 - best_disease_conf

    return disease, float(confidence)

# --------------------------------------------------
# Breed prediction (unchanged)
# --------------------------------------------------
def predict_breed(image_path):
    preds = breed_model.predict(preprocess(image_path), verbose=0)[0]
    idx = np.argmax(preds)
    return breed_classes[idx], float(preds[idx])


if __name__ == "__main__":
    print("Models ready:", disease_model_path, breed_model_path)
