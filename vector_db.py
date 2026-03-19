import chromadb
from chromadb.config import Settings
import config as cfg
import numpy as np
from typing import List, Dict, Any
import uuid

class DAMVectorDB:
    """Conector y gestor de operaciones sobre la Vector DB ChromaDB."""
    def __init__(self):
        # Inicializar cliente persistente (guarda en disco)
        self.client = chromadb.PersistentClient(path=cfg.CHROMA_PERSIST_DIR)
        
        # Crear o cargar la colección (especificando similitud coseno)
        self.collection = self.client.get_or_create_collection(
            name=cfg.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"} # Especificar similitud coseno
        )

    def add_asset(self, embedding: np.ndarray, file_path: str, metadata: Dict[str, Any] = None):
        """Añade un activo (embedding + metadatos) a la base de datos."""
        # Generar ID único basado en el path para evitar duplicados
        asset_id = str(uuid.uuid5(uuid.NAMESPACE_URL, file_path))
        
        # Si no hay metadatos, creamos uno básico
        if metadata is None:
            metadata = {}
        metadata["file_path"] = file_path # Guardar ruta para recuperación
        
        self.collection.add(
            embeddings=[embedding.tolist()], # Chroma espera listas, no numpy arrays
            metadatas=[metadata],
            ids=[asset_id]
        )

    def search_similarity(self, query_embedding: np.ndarray, top_k: int = 5) -> Dict[str, Any]:
        """Busca los activos más similares a un embedding de consulta."""
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            include=["metadatas", "distances"]
        )
        return results