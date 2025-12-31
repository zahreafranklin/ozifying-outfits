import gradio as gr
import torch
import torch.nn.functional as F
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import os

# --- Load CLIP model ---
model = CLIPModel.from_pretrained(
    "openai/clip-vit-base-patch32",
    torch_dtype=torch.float32,
    use_safetensors=True
)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# --- Image embedding function ---
def get_image_embedding(img):
    inputs = processor(images=img, return_tensors="pt")
    with torch.no_grad():
        features = model.get_image_features(**inputs)
    features = features / features.norm(p=2, dim=-1, keepdim=True)
    return features

# --- Build baseline embeddings ---
glinda_embeddings = []
elphaba_embeddings = []

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")

# --- Glinda baseline ---
glinda_embeddings = []
for img_file in os.listdir("data_sets/glinda_dataset"):
    if img_file.lower().endswith(VALID_EXTENSIONS):
        img = Image.open(
            os.path.join("data_sets/glinda_dataset", img_file)
        ).convert("RGB")
        glinda_embeddings.append(get_image_embedding(img))

# --- Elphaba baseline ---
elphaba_embeddings = []
for img_file in os.listdir("data_sets/elphaba_dataset"):
    if img_file.lower().endswith(VALID_EXTENSIONS):
        img = Image.open(
            os.path.join("data_sets/elphaba_dataset", img_file)
        ).convert("RGB")
        elphaba_embeddings.append(get_image_embedding(img))

# --- Convert to tensors ---
glinda_tensor = torch.stack(glinda_embeddings)
elphaba_tensor = torch.stack(elphaba_embeddings)

# --- Classification function ---
def classify(img):
    emb = get_image_embedding(img)

    glinda_sim = F.cosine_similarity(emb, glinda_tensor).mean()
    elphaba_sim = F.cosine_similarity(emb, elphaba_tensor).mean()

    if glinda_sim > elphaba_sim:
        return (
    f"✨ Your outfit is giving 💗🫧 Glinda🫧🎀 \n"
    f"Similarity score: {glinda_sim:.2f}"
)
    else:
        return (
        f"Your outfit is giving 💚🧹 Elphaba 💚🪄\n "
        f"Similarity score: ({elphaba_sim:.2f})"
    )
# --- Gradio UI ---
interface = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="pil"),
    outputs="text",
    title="✨ Oz Outfit Aesthetic Classifier ✨",
    description="Upload an outfit image and see which aesthetic it leans toward. Whether Glinda or Elphaba"
)

interface.launch()
