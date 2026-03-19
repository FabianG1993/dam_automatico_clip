import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import numpy as np
import config as cfg
from typing import List, Union

class CLIPEmbedder:
    """Clase encargada de interactuar con el modelo CLIP para generar embeddings."""
    def __init__(self):
        print(f"Cargando modelo CLIP ({cfg.CLIP_MODEL_ID}) en {cfg.DEVICE}...")
        self.model = CLIPModel.from_pretrained(cfg.CLIP_MODEL_ID).to(cfg.DEVICE)
        self.processor = CLIPProcessor.from_pretrained(cfg.CLIP_MODEL_ID)
        self.model.eval() # Modo evaluación (apaga dropout, etc.)

    def embed_images(self, pil_images: Union[Image.Image, List[Image.Image]]) -> np.ndarray:
        """Convierte una o más imágenes PIL en embeddings normalizados."""
        if isinstance(pil_images, Image.Image):
            pil_images = [pil_images]
            
        inputs = self.processor(images=pil_images, return_tensors="pt", padding=True).to(cfg.DEVICE)
        
        with torch.no_grad():
            outputs = self.model.get_image_features(**inputs)
            
            # Si la salida es un objeto (BaseModelOutputWithPooling), extraemos el tensor
            if hasattr(outputs, "pooler_output"):
                features = outputs.pooler_output
            elif isinstance(outputs, torch.Tensor):
                features = outputs
            else:
                # Caso genérico para otros tipos de ModelOutput
                features = outputs[0] if isinstance(outputs, (list, tuple)) else outputs

            # Normalización L2 (Crucial para similitud coseno)
            features = features / (features.norm(p=2, dim=-1, keepdim=True) + 1e-12)
            
        return features.cpu().numpy()

    def embed_text(self, text_query: str) -> np.ndarray:
        """Convierte un texto de búsqueda en un embedding normalizado."""
        # Se recomienda inglés para máxima precisión con el modelo base de OpenAI
        inputs = self.processor(text=[text_query], return_tensors="pt", padding=True).to(cfg.DEVICE)
        
        with torch.no_grad():
            outputs = self.model.get_text_features(**inputs)
            
            # Manejo similar para texto
            if hasattr(outputs, "pooler_output"):
                features = outputs.pooler_output
            elif isinstance(outputs, torch.Tensor):
                features = outputs
            else:
                features = outputs[0] if isinstance(outputs, (list, tuple)) else outputs

            # Normalización L2
            features = features / (features.norm(p=2, dim=-1, keepdim=True) + 1e-12)
            
        return features.cpu().numpy().squeeze(0) # Retornar un vector plano