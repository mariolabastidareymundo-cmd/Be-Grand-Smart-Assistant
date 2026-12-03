# Be Grand Smart Assistant

## Asistente inteligente para Be Grand Del Valle

Proyecto desarrollado como solución de inteligencia artificial para facilitar la consulta de información del condominio Be Grand Del Valle mediante lenguaje natural y clasificación de imágenes.

## Objetivo

Desarrollar un asistente multimodal que permita:

- Responder preguntas sobre reglamentos y manuales del condominio.

- Identificar la intención de las consultas de los usuarios.

- Clasificar imágenes de residuos en seis categorías.

- Consultar información mediante una interfaz web.

## Arquitectura del proyecto

El sistema integra los siguientes componentes:

- **Procesamiento de lenguaje natural:** clasificación de intenciones y recuperación de información documental.

- **Visión por computadora:** clasificación de imágenes mediante un modelo entrenado con transferencia de aprendizaje.

- **Agente inteligente:** coordinación de los módulos de texto, visión y recuperación documental.

- **API REST:** desarrollada con Flask.

- **Interfaz web:** desarrollada con Streamlit.

## Estructura del repositorio

- `app/`: backend, API e interfaz web.

- `modelos_fase2_limpia/`: modelos entrenados y archivo de clases visuales.

- `tests/`: pruebas básicas de la API.

- `requirements.txt`: dependencias del proyecto.

- `README_FASE3.md`: documentación técnica de la tercera fase.

## Tecnologías

- Python

- TensorFlow / Keras

- Scikit-learn

- NLTK

- Flask

- Streamlit

## Ejecución

El proyecto se preparó para ejecutarse en Google Colab utilizando Google Drive como almacenamiento de archivos.

Consultar `README_FASE3.md` para conocer la estructura y los pasos de ejecución.

## Limitaciones

- La recuperación documental utiliza búsqueda léxica y priorización temática; no utiliza un modelo LLM ni búsqueda semántica avanzada.

- La clasificación visual depende de las categorías aprendidas durante el entrenamiento y puede presentar errores.

- Las respuestas deben contrastarse con los documentos oficiales vigentes del condominio.

- El asistente no sustituye a la administración ni determina sanciones.

## Consideraciones de privacidad

Los documentos internos y datos personales del condominio no se incluyen en este repositorio público.

## Autor

Mario Labastida Reymundo

Proyecto académico — Programación para la Inteligencia Artificial.

Tecmilenio — 2026.
