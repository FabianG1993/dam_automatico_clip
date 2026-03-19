# 📂 DAM Automático: Motor de búsqueda semántica (Zero-Shot) con IA Multimodal

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B)
![ChromaDB](https://img.shields.io/badge/Chroma-Vector%20DB-15b565)

## 🎯 Problema de negocio

Las organizaciones acumulan terabytes de datos no estructurados (imágenes, documentos escaneados, activos de marketing). La clasificación manual es insostenible y los motores de búsqueda tradicionales fallan al depender de metadatos o nombres de archivo ingresados por humanos.

**La Solución:** Este proyecto implementa un **Digital Asset Management (DAM) inteligente** impulsado por Inteligencia Artificial. Permite buscar imágenes utilizando lenguaje natural (búsqueda semántica), operando de manera local para garantizar la **privacidad absoluta de los datos**.

## 🧠 Arquitectura técnica

Este sistema no utiliza etiquetas predefinidas. Se basa en una arquitectura de **espacio latente conjunto (Joint Embedding)** utilizando el modelo fundacional CLIP.

1. **Inferencia Zero-Shot (CLIP):** Utiliza `openai/clip-vit-base-patch32` vía Hugging Face para transformar tanto imágenes como consultas de texto en vectores matemáticos de alta dimensionalidad.
2. **Base de datos vectorial (ChromaDB):** Almacenamiento local persistente optimizado para calcular la **similitud coseno** en milisegundos, devolviendo los activos más relevantes.
3. **Interfaz dinámica (Streamlit):** Frontend interactivo para la carga concurrente de activos y visualización de resultados en tiempo real.

## 🚀 Instalación y uso local

### Prerrequisitos
Asegúrate de tener Python 3.8 o superior instalado en tu sistema.

### Pasos
1. Clona este repositorio:
   ```bash
   git clone [https://github.com/TU_USUARIO/dam_automatico_clip.git](https://github.com/TU_USUARIO/dam_automatico_clip.git)
   cd dam_automatico_clip