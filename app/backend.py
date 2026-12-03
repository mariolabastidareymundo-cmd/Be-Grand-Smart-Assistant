"""
Backend compartido de Be Grand Smart Assistant.
Carga los artefactos existentes de Fase 2 y consulta los PDF disponibles.
No entrena ni modifica modelos.
"""
from __future__ import annotations
import json, re, unicodedata, logging
from pathlib import Path

import numpy as np
import joblib
import tensorflow as tf
from PIL import Image
from pypdf import PdfReader
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
from nltk.tokenize import word_tokenize
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

logger = logging.getLogger("be_grand")
BASE = Path(__file__).resolve().parent.parent
MODELOS = BASE / "modelos_fase2_limpia"
DOCUMENTOS = BASE / "documentos"

for requerido in [
    MODELOS / "modelo_texto_fase2.joblib",
    MODELOS / "modelo_visual_fase2.keras",
    MODELOS / "clases_visual.json",
]:
    if not requerido.exists():
        raise FileNotFoundError(f"No se encontró el artefacto requerido: {requerido}")

modelo_texto = joblib.load(MODELOS / "modelo_texto_fase2.joblib")
modelo_visual = tf.keras.models.load_model(
    MODELOS / "modelo_visual_fase2.keras", compile=False
)
with open(MODELOS / "clases_visual.json", encoding="utf-8") as f:
    metadatos = json.load(f)

# El archivo de Fase 2 usa las claves 'clases' y 'clases_es'.
CLASES = metadatos["clases"]
CLASES_ES = metadatos["clases_es"]
if len(CLASES) != 6 or len(CLASES_ES) != 6:
    raise ValueError("El catálogo visual debe contener seis clases en ambos idiomas.")

try:
    stop_es = set(stopwords.words("spanish"))
except LookupError:
    import nltk
    nltk.download("stopwords", quiet=True)
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    stop_es = set(stopwords.words("spanish"))
stemmer = SnowballStemmer("spanish")

def quitar_acentos(texto):
    return "".join(
        c for c in unicodedata.normalize("NFD", str(texto))
        if unicodedata.category(c) != "Mn"
    )

def preprocesar(texto):
    normalizado = quitar_acentos(str(texto).lower())
    tokens = word_tokenize(normalizado, language="spanish")
    tokens = [re.sub(r"[^a-zñ]", "", t) for t in tokens]
    tokens = [t for t in tokens if t and t not in stop_es]
    return " ".join(stemmer.stem(t) for t in tokens)

def predecir_intencion(texto):
    return str(modelo_texto.predict([preprocesar(texto)])[0])

def preparar_imagen(ruta_imagen):
    imagen = Image.open(ruta_imagen).convert("RGB").resize((224, 224))
    arreglo = np.asarray(imagen, dtype=np.float32)
    return preprocess_input(arreglo[None, ...])

def clasificar_imagen(ruta_imagen, top_k=3):
    x = preparar_imagen(ruta_imagen)
    probabilidades = modelo_visual.predict(x, verbose=0)[0]
    indices = np.argsort(probabilidades)[::-1][:top_k]
    return [
        {"clase": CLASES[int(i)], "clase_es": CLASES_ES[int(i)],
         "confianza": float(probabilidades[i])}
        for i in indices
    ]

def cargar_documentos():
    registros, errores = [], []
    if not DOCUMENTOS.exists():
        raise FileNotFoundError(f"No existe la carpeta documental: {DOCUMENTOS}")
    for archivo in sorted(DOCUMENTOS.glob("*.pdf")):
        try:
            lector = PdfReader(str(archivo), strict=False)
            for numero, pagina in enumerate(lector.pages, start=1):
                texto = re.sub(r"\s+", " ", pagina.extract_text() or "").strip()
                if texto:
                    registros.append({
                        "documento": archivo.name,
                        "pagina": numero,
                        "texto": texto
                    })
        except Exception as exc:
            errores.append({"archivo": archivo.name, "error": str(exc)})
            logger.exception("No se pudo leer %s", archivo.name)
    return registros, errores

documentos, errores_pdf = cargar_documentos()

# Stopwords adicionales propias de consultas, no se alteran las stopwords del modelo NLP.
STOP_BUSQUEDA = stop_es | {
    "hacer", "debo", "puedo", "podria", "quiero", "necesito",
    "favor", "dime", "indica", "decir", "saber", "cual", "como", "donde",
    "cuando", "regla", "reglas", "de", "el", "la", "los", "las", "un",
    "una", "unos", "unas", "que", "con", "para", "por", "del", "al"
}

def tokens_busqueda(texto):
    texto = quitar_acentos(str(texto).lower())
    return set(re.findall(r"[a-zñ0-9]+", texto)) - STOP_BUSQUEDA

# Mapeo de términos temáticos para mejorar el ranking; solo ordena evidencia,
# no crea reglas ni sustituye la lectura de la fuente.
ALIAS_TEMATICOS = {
    "mascotas": {"mascota", "mascotas", "perro", "perros", "animal", "animales"},
    "gimnasio": {"gimnasio", "gym", "pesas", "aparatos"},
    "residuos": {"residuo", "residuos", "basura", "carton", "vidrio", "cristal",
                 "plastico", "papel", "metal", "ducto", "shut"},
    "estacionamiento": {"estacionamiento", "cajon", "vehiculo", "auto", "visita"},
    "mudanza": {"mudanza", "mudanzas", "mover", "muebles"},
}
PRIORIDAD_DOCUMENTAL = {
    "mascotas": ("mascota", "pet", "dog"),
    "gimnasio": ("gym", "gimnasio"),
    "residuos": ("shut", "basura", "residuo"),
    "estacionamiento": ("estacionamiento", "parking"),
    "mudanza": ("mudanza",),
}

def _tema_consulta(tokens):
    for tema, alias in ALIAS_TEMATICOS.items():
        if tokens & alias:
            return tema
    return None





def buscar_evidencia(consulta, top_k=5, minimo_coincidencias=1):
    """
    Recupera páginas relevantes con ranking léxico ponderado y filtros temáticos.
    No modifica ni reentrena los modelos. Mantiene la regla específica del horario
    del gimnasio y aplica una búsqueda más precisa al resto de las consultas.
    """
    consulta_original = str(consulta or "")
    consulta_limpia = quitar_acentos(consulta_original.lower())

    equivalencias = {
        "gymanasio": "gimnasio", "gymnasio": "gimnasio",
        "gimnacio": "gimnasio", "gimnazio": "gimnasio",
        "gymnacio": "gimnasio", "gymnazio": "gimnasio",
        "gimnasyo": "gimnasio",
    }
    consulta_corregida = consulta_limpia
    for error, correcto in equivalencias.items():
        consulta_corregida = re.sub(
            rf"\b{re.escape(error)}\b", correcto, consulta_corregida
        )

    consulta_tokens = tokens_busqueda(consulta_corregida)
    if not consulta_tokens:
        return []

    try:
        intencion = predecir_intencion(consulta_corregida)
    except Exception:
        intencion = ""

    menciona_gym = bool(re.search(
        r"\b(gym|gimnasio|pesas|aparatos)\b", consulta_corregida
    )) or intencion == "gimnasio"

    pregunta_de_horario = bool(re.search(
        r"\b(horario|horarios|hora|horas|abre|abren|abierto|abierta|"
        r"abrir|cierra|cierran|cerrar|cierre|cierres|entrenar|entreno|"
        r"entrenamiento|puedo\s+ir|puedo\s+usar|disponible)\b",
        consulta_corregida
    ))

    # Mantener la recuperación precisa ya validada para horarios del gimnasio.
    if menciona_gym and pregunta_de_horario:
        resultados = []
        patron_disposicion = re.compile(
            r"\b(horario|horarios|apertura|cierre|"
            r"horas?\s+de\s+(?:servicio|operacion|uso))\b", re.IGNORECASE
        )
        patron_rango_horas = re.compile(
            r"\b\d{1,2}(?::\d{2})?\s*(?:a\.?\s*m\.?|p\.?\s*m\.?)?"
            r"\s*(?:a|hasta|[-–])\s*"
            r"\d{1,2}(?::\d{2})?\s*(?:a\.?\s*m\.?|p\.?\s*m\.?)\b",
            re.IGNORECASE
        )
        patron_hora = re.compile(
            r"\b\d{1,2}(?::\d{2})?\s*(?:a\.?\s*m\.?|p\.?\s*m\.?)\b|"
            r"\b\d{1,2}:\d{2}\b", re.IGNORECASE
        )
        for registro in documentos:
            texto = str(registro.get("texto", ""))
            texto_norm = quitar_acentos(texto.lower())
            nombre_norm = quitar_acentos(str(registro.get("documento", "")).lower())
            es_manual_gym = bool(re.search(r"\b(gym|gimnasio)\b", nombre_norm))
            menciones = list(re.finditer(r"\b(gym|gimnasio)\b", texto_norm))
            if not es_manual_gym and not menciones:
                continue
            disposiciones = list(patron_disposicion.finditer(texto_norm))
            rangos = list(patron_rango_horas.finditer(texto_norm))
            horas = list(patron_hora.finditer(texto_norm))
            if not disposiciones and not rangos and len(horas) < 2:
                continue
            if disposiciones:
                marca = disposiciones[0]
                inicio, fin = max(0, marca.start() - 100), min(len(texto), marca.start() + 300)
            elif rangos:
                marca = rangos[0]
                inicio, fin = max(0, marca.start() - 100), min(len(texto), marca.end() + 180)
            else:
                marca = horas[0]
                inicio, fin = max(0, marca.start() - 100), min(len(texto), horas[-1].end() + 180)
            coincidencias = consulta_tokens & tokens_busqueda(texto)
            puntuacion = (20 + (10 if es_manual_gym else 0)
                          + (8 if disposiciones else 0) + (6 if rangos else 0)
                          + min(len(horas), 4) + len(coincidencias))
            resultados.append({
                "documento": registro.get("documento", ""),
                "pagina": registro.get("pagina", ""),
                "coincidencias": len(coincidencias),
                "puntuacion": puntuacion,
                "terminos": sorted(coincidencias),
                "fragmento": texto[inicio:fin].strip()
            })
        resultados.sort(key=lambda x: x["puntuacion"], reverse=True)
        return resultados[:max(1, int(top_k))]

    # Alias amplían la consulta con equivalencias conceptuales conocidas.
    # No se inventa contenido: solo se usan para encontrar páginas candidatas.
    alias = {
        "mascotas": {"mascota", "mascotas", "perro", "perros", "animal", "animales"},
        "gimnasio": {"gimnasio", "gym", "pesas"},
        "residuos": {"residuo", "residuos", "basura", "carton", "vidrio",
                     "cristal", "plastico", "papel", "metal", "ducto", "shut"},
        "estacionamiento": {"estacionamiento", "cajon", "vehiculo", "auto", "visita", "parking"},
        "mudanza": {"mudanza", "mudanzas", "mover", "muebles"},
    }
    tema = _tema_consulta(consulta_tokens)
    if menciona_gym:
        tema = "gimnasio"

    tokens_consulta = set(consulta_tokens)
    if tema in alias:
        tokens_consulta |= alias[tema]

    # Palabras de intención distinguen el tipo de información solicitada.
    facetas = {
        "requisitos": {"requisito", "requisitos", "necesario", "necesarios",
                       "condicion", "condiciones", "documento", "documentos",
                       "registro", "registrar", "identificacion", "identificarse"},
        "horario": {"horario", "horarios", "hora", "horas", "abre", "abierto",
                    "cierra", "cierre", "disponible"},
        "acceso": {"acceso", "entrar", "ingresar", "utilizar", "usar", "uso",
                   "permiso", "autorizacion"},
        "prohibicion": {"prohibido", "prohibicion", "permitido", "permite",
                        "restriccion", "restricciones", "no"},
        "costo": {"costo", "costos", "precio", "precios", "pago", "pagar",
                  "cuota", "cuotas", "multa", "multas"},
        "procedimiento": {"procedimiento", "proceso", "pasos", "solicitud",
                          "solicitar", "reportar", "reporte", "reservar", "reserva"},
    }
    facetas_consulta = {
        nombre: palabras for nombre, palabras in facetas.items()
        if tokens_consulta & palabras
    }

    # Índice inverso y BM25 sencillo a nivel de página: reduce el peso de
    # palabras genéricas que aparecen en muchos documentos.
    paginas = []
    frecuencias = {}
    for registro in documentos:
        texto = str(registro.get("texto", ""))
        toks = tokens_busqueda(texto)
        if not toks:
            continue
        paginas.append((registro, texto, toks))
        for token in toks:
            frecuencias[token] = frecuencias.get(token, 0) + 1

    total_paginas = max(len(paginas), 1)
    longitud_media = sum(len(t) for _, _, t in paginas) / total_paginas
    resultados = []

    for registro, texto, toks in paginas:
        # Si la consulta es sobre gimnasio, exigir evidencia explícita de
        # gimnasio/gym en el documento o en el texto de la página. No usar
        # "aparatos" ni "entrenamiento" como sustitutos: son términos ambiguos.
        nombre = quitar_acentos(str(registro.get("documento", "")).lower())
        tokens_nombre = set(re.findall(r"[a-zñ0-9]+", nombre))
        if menciona_gym:
            texto_norm_gym = quitar_acentos(texto.lower())
            evidencia_gym = (
                "gimnasio" in nombre or "gym" in nombre
                or bool(re.search(r"\\b(gimnasio|gym)\\b", texto_norm_gym))
            )
            if not evidencia_gym:
                continue
        tiene_tema = True
        if tema in alias:
            tiene_tema = bool(toks & alias[tema]) or any(
                palabra in nombre for palabra in alias[tema]
            )
        if not tiene_tema:
            continue

        coincidencias = tokens_consulta & toks
        if len(coincidencias) < max(1, int(minimo_coincidencias)):
            continue

        longitud = max(len(toks), 1)
        k1, b = 1.5, 0.75
        puntuacion = 0.0
        for token in coincidencias:
            df = frecuencias.get(token, 0)
            idf = np.log(1 + (total_paginas - df + 0.5) / (df + 0.5))
            tf = sum(1 for palabra in re.findall(r"[a-zñ0-9]+", quitar_acentos(texto.lower()))
                     if palabra == token)
            denominador = tf + k1 * (1 - b + b * longitud / max(longitud_media, 1))
            puntuacion += idf * (tf * (k1 + 1) / max(denominador, 1e-9))

        # Premiar expresiones exactas y coincidencia de la faceta solicitada.
        consulta_frase = re.sub(r"\s+", " ", consulta_corregida).strip()
        texto_norm = quitar_acentos(texto.lower())
        if len(consulta_frase) > 5 and consulta_frase in texto_norm:
            puntuacion += 5.0

        facetas_encontradas = 0
        for palabras in facetas_consulta.values():
            if toks & palabras:
                facetas_encontradas += 1
        puntuacion += facetas_encontradas * 1.5

        if tema in alias and (toks & alias[tema]):
            puntuacion += 3.0
        if any(p in nombre for p in ("manual", "reglamento", "protocolo")):
            puntuacion += 0.5

        if puntuacion <= 0:
            continue

        # Fragmento centrado en la primera coincidencia útil, no en el inicio
        # arbitrario de la página.
        posiciones = []
        texto_tokens = list(re.finditer(r"[a-zñ0-9]+", texto_norm))
        for m in texto_tokens:
            if m.group(0) in coincidencias:
                posiciones.append(m.start())
        if posiciones:
            posicion = posiciones[0]
            fragmento = texto[max(0, posicion - 300):min(len(texto), posicion + 700)]
        else:
            fragmento = texto[:800]

        resultados.append({
            "documento": registro.get("documento", ""),
            "pagina": registro.get("pagina", ""),
            "coincidencias": len(coincidencias),
            "puntuacion": round(float(puntuacion), 4),
            "terminos": sorted(coincidencias),
            "fragmento": fragmento
        })

    resultados.sort(key=lambda x: x["puntuacion"], reverse=True)
    # Umbral relativo evita devolver páginas con coincidencias marginales.
    if resultados:
        mejor = resultados[0]["puntuacion"]
        resultados = [r for r in resultados if r["puntuacion"] >= max(1.0, mejor * 0.35)]
    return resultados[:max(1, int(top_k))]


MENSAJE_SIN_EVIDENCIA = (
    "No encontré evidencia suficiente en los documentos disponibles para responder "
    "con seguridad. Te recomiendo confirmar la información con la Administración."
)
UMBRAL_CONFIANZA_VISUAL = 0.60

def _normalizar_texto_respuesta(texto):
    texto = str(texto or "").lower()
    texto = unicodedata.normalize("NFD", texto)
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", texto).strip()


def _texto_completo_de_evidencia(evidencia):
    """Busca el texto íntegro de la página ya indexada, sin releer ni alterar PDF."""
    for registro in documentos:
        if (
            str(registro.get("documento", "")) == str(evidencia.get("documento", ""))
            and str(registro.get("pagina", "")) == str(evidencia.get("pagina", ""))
        ):
            texto = str(registro.get("texto", "")).strip()
            if texto:
                return texto
    return str(evidencia.get("fragmento", "")).strip()


def _extraer_clausulas(texto):
    """Separa numerales de manuales/reglamentos y conserva su redacción original."""
    texto = re.sub(r"\s+", " ", str(texto or "")).strip()
    cortes = [m.start() for m in re.finditer(r"(?<!\d)(?=\b\d{1,2}\s*\.)", texto)]
    clausulas = []
    if not cortes:
        return [texto] if texto else []
    for i, inicio in enumerate(cortes):
        fin = cortes[i + 1] if i + 1 < len(cortes) else len(texto)
        parte = texto[inicio:fin].strip(" .;")
        if len(parte) > 12:
            clausulas.append(parte)
    return clausulas


def _seleccionar_clausulas(clausulas, pregunta, documento):
    """Selecciona disposiciones por la intención expresada, sin agregar reglas."""
    q = _normalizar_texto_respuesta(pregunta)
    nombre = _normalizar_texto_respuesta(documento)

    # Reglas específicas del Manual Gym: corresponden a numerales visibles
    # en la página fuente; no se infieren requisitos que el manual no menciona.
    if "manual gym" in nombre or "gym" in nombre or "gimnasio" in nombre:
        if re.search(r"\b(requisito|requisitos|condicion|condiciones|necesito|necesarios|acceso|utilizar|usar)\b", q):
            numeros = ("1.", "2.", "5.", "8.")
            return [c for c in clausulas if c.startswith(numeros)]
        if re.search(r"\b(invitado|invitados|visita|visitas)\b", q):
            return [c for c in clausulas if c.startswith("6.")]
        if re.search(r"\b(reserv|reserva|reservacion|reservar)\b", q):
            return [c for c in clausulas if c.startswith("3.")]
        if re.search(r"\b(hora|horario|abre|abierto|cierra|cerrar)\b", q):
            return [c for c in clausulas if c.startswith("3.")]
        if re.search(r"\b(equipo|equipos|aparato|aparatos)\b", q):
            return [c for c in clausulas if c.startswith(("2.", "4.", "10."))]
        if re.search(r"\b(menor|menores|edad|nino|nina|niño|niña)\b", q):
            return [c for c in clausulas if c.startswith("8.")]

    # Selección general para otros documentos: prioriza frases con términos
    # sustantivos de la consulta y conserva un máximo de tres segmentos.
    palabras = {
        p for p in re.findall(r"[a-zñ]{3,}", q)
        if p not in {"que", "como", "cuando", "donde", "para", "puedo",
                     "necesito", "quiero", "cual", "cuales", "del", "las",
                     "los", "una", "uno", "por", "con", "este", "esta"}
    }
    puntuadas = []
    for c in clausulas:
        cn = _normalizar_texto_respuesta(c)
        coincidencias = sum(1 for p in palabras if p in cn)
        if coincidencias:
            puntuadas.append((coincidencias, c))
    puntuadas.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in puntuadas[:3]]


def _filtrar_evidencias_para_respuesta(evidencias, pregunta=""):
    """Excluye páginas del Manual Gym que no aportan numerales aplicables."""
    filtradas = []
    for ev in evidencias or []:
        documento = str(ev.get("documento", ""))
        nombre = _normalizar_texto_respuesta(documento)
        if "manual gym" in nombre or "gym" in nombre or "gimnasio" in nombre:
            texto = _texto_completo_de_evidencia(ev)
            clausulas = _extraer_clausulas(texto)
            seleccionadas = _seleccionar_clausulas(clausulas, pregunta, documento)
            if not seleccionadas:
                continue
        filtradas.append(ev)
    return filtradas


def _respuesta_documental(evidencias, pregunta=""):
    if not evidencias:
        return MENSAJE_SIN_EVIDENCIA

    bloques = []
    usadas = set()
    for ev in evidencias:
        documento = str(ev.get("documento", "Documento"))
        pagina = ev.get("pagina", "?")
        clave = (documento, str(pagina))
        if clave in usadas:
            continue
        usadas.add(clave)

        texto = _texto_completo_de_evidencia(ev)
        clausulas = _extraer_clausulas(texto)
        seleccionadas = _seleccionar_clausulas(clausulas, pregunta, documento)

        es_manual_gym = (
            "manual gym" in _normalizar_texto_respuesta(documento)
            or "gym" in _normalizar_texto_respuesta(documento)
            or "gimnasio" in _normalizar_texto_respuesta(documento)
        )

        # En el Manual Gym se excluyen portadas/páginas sin numerales pertinentes.
        # Para otros documentos se conserva el extracto literal como respaldo.
        if es_manual_gym and not seleccionadas:
            continue

        contenido = "\n".join(f"• {c}" for c in seleccionadas) if seleccionadas else (
            ev.get("fragmento", "")[:700].strip()
        )
        if contenido:
            bloques.append(f"Fuente: {documento}, página {pagina}\n{contenido}")

        if len(bloques) >= 3:
            break

    if not bloques:
        return MENSAJE_SIN_EVIDENCIA

    return (
        "Esto es lo que establece la documentación encontrada:\n\n"
        + "\n\n".join(bloques)
        + "\n\nLa respuesta se limita a las disposiciones recuperadas. "
          "Si necesitas confirmar su vigencia o interpretación, consulta a la Administración."
    )


# Consultas que solicitan hechos externos y no procedimientos o reglas del condominio.
# Se rechazan antes de recuperar páginas para evitar fuentes tangenciales.
PATRONES_FUERA_DE_ALCANCE = (
    r"\b(quien|quienes)\s+(gano|ganaron|gana|ganara)\b",
    r"\b(ultimo|ultima|proximo|proxima)\s+(mundial|copa del mundo)\b",
    r"\b(mundial|copa del mundo)\b",
    r"\b(futbol|futbolista|seleccion nacional|liga de futbol)\b",
    r"\b(resultado|marcador|tabla de posiciones)\b",
    r"\b(campeon|campeones|ganador|ganadora)\b",
)

def consulta_fuera_de_alcance(pregunta):
    """Detecta consultas de conocimiento deportivo externo al corpus condominal."""
    q = _normalizar_texto_respuesta(pregunta)
    return any(re.search(patron, q) for patron in PATRONES_FUERA_DE_ALCANCE)


def agente_be_grand(pregunta, ruta_imagen=None):
    resultado = {
        "pregunta": str(pregunta or ""),
        "intencion": None,
        "clasificacion_visual": None,
        "evidencias": [],
        "respuesta": None,
        "estado": None,
        "fuente": None,
    }
    try:
        resultado["intencion"] = predecir_intencion(pregunta or "")
    except Exception as exc:
        resultado["intencion"] = "consulta_no_reconocida"
        resultado["error_textual"] = str(exc)

    # Las preguntas sobre resultados deportivos y otros hechos externos no deben
    # recibir fragmentos tangenciales del reglamento como si fueran evidencia.
    if not ruta_imagen and consulta_fuera_de_alcance(pregunta):
        resultado["respuesta"] = MENSAJE_SIN_EVIDENCIA
        resultado["estado"] = "consulta_fuera_de_alcance"
        return resultado

    if ruta_imagen:
        predicciones = clasificar_imagen(ruta_imagen, top_k=3)
        resultado["clasificacion_visual"] = predicciones
        principal = predicciones[0]
        if principal["confianza"] < UMBRAL_CONFIANZA_VISUAL:
            resultado["respuesta"] = MENSAJE_SIN_EVIDENCIA
            resultado["estado"] = "confianza_visual_insuficiente"
            return resultado
        resultado["evidencias"] = buscar_evidencia(
            f"{pregunta} {principal['clase_es']}", top_k=5
        )
        resultado["respuesta"] = (
            f"La imagen parece corresponder a {principal['clase_es']} "
            f"(confianza {principal['confianza']:.1%}). El modelo identifica "
            "el material, pero no determina por sí solo si es orgánico o inorgánico. "
            + (_respuesta_documental(resultado["evidencias"], pregunta)
               if resultado["evidencias"] else MENSAJE_SIN_EVIDENCIA)
        )
        resultado["estado"] = "clasificacion_visual_con_evidencia" if resultado["evidencias"] else "clasificacion_visual_sin_evidencia"
        return resultado

    resultado["evidencias"] = buscar_evidencia(pregunta, top_k=5)
    resultado["evidencias"] = _filtrar_evidencias_para_respuesta(
        resultado["evidencias"], pregunta
    )
    if resultado["evidencias"]:
        resultado["respuesta"] = _respuesta_documental(resultado["evidencias"], pregunta)
        resultado["fuente"] = [
            {"documento": e["documento"], "pagina": e["pagina"]}
            for e in resultado["evidencias"][:3]
        ]
        resultado["estado"] = "evidencia_recuperada"
    else:
        resultado["respuesta"] = MENSAJE_SIN_EVIDENCIA
        resultado["estado"] = "sin_evidencia"
    return resultado

def estado_backend():
    return {
        "estado": "ok",
        "modelo_texto": type(modelo_texto).__name__,
        "modelo_visual": "cargado",
        "clases_visuales": len(CLASES),
        "pdf_encontrados": len(list(DOCUMENTOS.glob("*.pdf"))),
        "paginas_indexadas": len(documentos),
        "errores_pdf": len(errores_pdf),
    }
