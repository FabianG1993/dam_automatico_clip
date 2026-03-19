import os
import torch

# Modelo CLIP a usar (balance entre velocidad y precisión)
# Opciones populares: "openai/clip-vit-base-patch32", "openai/clip-vit-large-patch14"
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"

# Dispositivo de cómputo
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Configuración de ChromaDB
CHROMA_PERSIST_DIR = "./chroma_db_data" # Carpeta donde se guardará la DB localmente
COLLECTION_NAME = "dam_assets_collection"

# Configuración de Activos (Donde subiremos las fotos para el demo)
UPLOADS_DIR = "./uploaded_assets"
os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)