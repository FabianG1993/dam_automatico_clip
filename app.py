import streamlit as st
from PIL import Image
import os
import shutil
from core_logic import CLIPEmbedder
from vector_db import DAMVectorDB
import config as cfg
from deep_translator import GoogleTranslator

# --- Configuración de Streamlit ---
st.set_page_config(page_title="DAM Automático Inteligente", layout="wide")
st.title("📂 Gestión de Activos Digitales (DAM) con IA Multimodal")
st.markdown("""
Esta aplicación demuestra un motor de búsqueda semántica Zero-Shot para empresas. 
Alimentado por **CLIP** y **ChromaDB**. Permite buscar imágenes usando lenguaje natural 
o buscando imágenes similares.
""")

# --- Inicialización de Singletons (Cache para eficiencia) ---
@st.cache_resource
def get_clip_embedder():
    return CLIPEmbedder()

@st.cache_resource
def get_vector_db():
    return DAMVectorDB()

embedder = get_clip_embedder()
vdb = get_vector_db()

# --- BARRA LATERAL (Uploader / Indexación) ---
with st.sidebar:
    st.header("1. Cargar y Clasificar Activos")
    uploaded_files = st.file_uploader(
        "Sube nuevas imágenes al DAM", type=['png', 'jpg', 'jpeg'], accept_multiple_files=True
    )
    
    btn_index = st.button("Indexar Imágenes Subidas")
    
    if btn_index and uploaded_files:
        with st.spinner("Procesando e Indexando Activos..."):
            count = 0
            for uploaded_file in uploaded_files:
                # 1. Guardar archivo localmente (Simulando DAM físico)
                file_path = os.path.join(cfg.UPLOADS_DIR, uploaded_file.name)
                # Si el archivo ya existe, no lo sobreescribimos por seguridad
                if not os.path.exists(file_path):
                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                
                # 2. Cargar imagen PIL y generar embedding
                try:
                    img = Image.open(file_path).convert("RGB")
                    img_embedding = embedder.embed_images(img)[0] # Tomar primer vector batch
                    
                    # 3. Guardar en Vector DB con metadatos
                    metadata = {
                        "original_filename": uploaded_file.name,
                        "file_size_kb": os.path.getsize(file_path) / 1024
                    }
                    vdb.add_asset(img_embedding, file_path, metadata)
                    count += 1
                except Exception as e:
                    st.error(f"Error procesando {uploaded_file.name}: {e}")
            
            st.success(f"¡{count} nuevos activos indexados semánticamente!")

# --- ÁREA PRINCIPAL (Búsqueda) ---
st.header("2. Motor de Búsqueda Semántica (Zero-Shot)")

search_col1, search_col2, search_col3 = st.columns([2, 1, 1])

with search_col1:
    query_text = st.text_input("Ingresa tu búsqueda en español (ej. 'memoria ram', 'edificio')")

with search_col2:
    top_k = st.slider("Resultados máximos", 2, 20, 8)

with search_col3:
    umbral_dinamico = st.slider("Umbral de Similitud", min_value=0.50, max_value=0.80, value=0.60, step=0.01)

btn_search = st.button("Buscar Activos", type="primary")

if btn_search and query_text:
    with st.spinner(f"Procesando búsqueda..."):
        
        # --- NUEVA CAPA DE TRADUCCIÓN INVISIBLE ---
        try:
            # Traducimos de español (es) a inglés (en)
            query_en = GoogleTranslator(source='es', target='en').translate(query_text)
            st.info(f"🧠 **Traducción semántica activa:** El motor matemático está buscando *'{query_en}'*")
        except Exception as e:
            # Fallback de seguridad: si falla el internet o el traductor, usa el original
            st.warning("El servicio de traducción no respondió. Buscando en idioma original.")
            query_en = query_text
        # ------------------------------------------

        # 1. Pasamos el texto TRADUCIDO al embedder
        query_embedding = embedder.embed_text(query_en)
        
        # 2. Buscar en ChromaDB (Similitud Coseno)
        raw_results = vdb.search_similarity(query_embedding, top_k=top_k)
        
        # 3. Procesar y Visualizar Resultados
        if not raw_results['ids'][0]:
            st.warning("No se encontraron activos que coincidan con la búsqueda.")
        else:
            results_data = zip(raw_results['metadatas'][0], raw_results['distances'][0])
            count_mostrados = 0
            
            num_cols = 4
            cols = st.columns(num_cols)
            
            for idx, (metadata, distance) in enumerate(results_data):
                file_path = metadata['file_path']
                similarity_score = (2.0 - distance) / 2.0
                
                if similarity_score < umbral_dinamico:
                    continue 
                
                col_idx = count_mostrados % num_cols
                with cols[col_idx]:
                    try:
                        img = Image.open(file_path)
                        st.image(img, use_container_width=True)
                        st.caption(f"**Score: {similarity_score:.3f}**")
                        st.markdown(f"*{metadata['original_filename']}*")
                        count_mostrados += 1
                    except Exception as e:
                        st.error(f"Error mostrando {file_path}")

            if count_mostrados == 0:
                st.warning(f"Se encontraron imágenes cerca, pero ninguna superó el umbral de {umbral_dinamico:.2f}.")