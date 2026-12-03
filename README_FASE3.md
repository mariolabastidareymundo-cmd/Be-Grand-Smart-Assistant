# Be Grand Smart Assistant — Fase 3

## Contenido
- `app/backend.py`: carga los modelos existentes de Fase 2 y los PDF; coordina intención, visión y recuperación documental.
- `app/api.py`: API REST Flask (`/health`, `/chatbot`, `/predict-image`).
- `app/streamlit_app.py`: interfaz Streamlit.
- `tests/test_api.py`: pruebas básicas de endpoints.
- `requirements.txt`: dependencias.

## Estructura esperada en Google Drive
`Be_Grand_Smart_Assistant/`
- `modelos_fase2_limpia/` (tres artefactos ya entrenados)
- `documentos/` (PDF de reglamento y manuales)
- `app/`
- `tests/`

El backend calcula la ruta raíz como el directorio padre de `app/`. Mantén esa estructura.

## Ejecución en Google Colab
1. Montar Drive y copiar/guardar los archivos de `app/` y `tests/` dentro de `MyDrive/Be_Grand_Smart_Assistant/`.
2. Instalar dependencias con `pip install -r requirements.txt` (en Colab puede requerir reiniciar el entorno si TensorFlow cambia).
3. Iniciar Flask: `!python app/api.py` (en una celda que permanezca ejecutándose).
4. En otra celda, iniciar Streamlit con `streamlit run app/streamlit_app.py --server.port 8501`.
5. Para una demostración externa temporal, exponer los puertos con un túnel autorizado. Las URL temporales dejan de funcionar al cerrar la sesión.

## Endpoints
- `GET /health`: estado de modelos y documentos.
- `POST /chatbot`: JSON `{"pregunta": "..."}`.
- `POST /predict-image`: multipart form con campo `imagen` y opcional `pregunta`.

## Límites y ética
- La recuperación es lexical con priorización temática simple, no un LLM ni una búsqueda semántica.
- El asistente muestra extractos y referencias de archivo/página; no debe inventar sanciones ni interpretar la validez de multas.
- El clasificador visual identifica clases del conjunto de Fase 2; no decide por sí solo la separación orgánica/inorgánica.
- Las reglas de residuos deben cotejarse con el PDF vigente. No asumir que un material va a un ducto.
- Las pruebas automatizadas comprueban el contrato básico de la API; se requieren pruebas manuales de extremo a extremo en Colab con los PDF y modelos reales.

## Modelos incluidos
Los tres artefactos entrenados de Fase 2 se distribuyen en `modelos_fase2_limpia/`:
- `modelo_visual_fase2.keras`
- `modelo_texto_fase2.joblib`
- `clases_visual.json`

## Documentos del condominio
Los PDF del reglamento y manuales **no se incluyen** en este repositorio público. Para ejecutar la recuperación documental completa, coloca los PDF autorizados localmente en `documentos/`, respetando la estructura esperada por el backend. No publiques documentos internos ni datos personales sin autorización.
