"""API REST Flask para Be Grand Smart Assistant."""
import logging, os, tempfile
from pathlib import Path
from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
import backend

logging.basicConfig(level=logging.INFO)
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

@app.get("/health")
def health():
    return jsonify(backend.estado_backend()), 200

@app.post("/chatbot")
def chatbot():
    data = request.get_json(silent=True) or {}
    pregunta = str(data.get("pregunta", "")).strip()
    if not pregunta:
        return jsonify({"error": "El campo 'pregunta' es obligatorio."}), 400
    try:
        return jsonify(backend.agente_be_grand(pregunta)), 200
    except Exception:
        app.logger.exception("Error en /chatbot")
        return jsonify({"error": "No fue posible procesar la consulta."}), 500

@app.post("/predict-image")
def predict_image():
    if "imagen" not in request.files:
        return jsonify({"error": "Adjunta un archivo en el campo 'imagen'."}), 400
    archivo = request.files["imagen"]
    if not archivo.filename:
        return jsonify({"error": "El archivo no tiene nombre."}), 400
    extension = Path(secure_filename(archivo.filename)).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        return jsonify({"error": "Formato no permitido. Usa PNG, JPG o WEBP."}), 400
    pregunta = request.form.get("pregunta", "¿Qué material aparece en la imagen?")
    ruta_temporal = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=extension) as tmp:
            ruta_temporal = tmp.name
            archivo.save(ruta_temporal)
        resultado = backend.agente_be_grand(pregunta, ruta_imagen=ruta_temporal)
        return jsonify(resultado), 200
    except Exception:
        app.logger.exception("Error en /predict-image")
        return jsonify({"error": "No fue posible analizar la imagen."}), 500
    finally:
        if ruta_temporal and os.path.exists(ruta_temporal):
            os.remove(ruta_temporal)

@app.errorhandler(413)
def demasiado_grande(_):
    return jsonify({"error": "La imagen supera el límite de 8 MB."}), 413

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
