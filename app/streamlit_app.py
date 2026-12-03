"""Interfaz Streamlit para Be Grand Smart Assistant."""
import os
import requests
import streamlit as st

API_URL = os.environ.get("BE_GRAND_API_URL", "http://127.0.0.1:5000")
st.set_page_config(page_title="Be Grand Smart Assistant", page_icon="🏢", layout="centered")
st.title("🏢 Be Grand Smart Assistant")
st.caption("Asistente informativo para consultar el Reglamento y los manuales de Be Grand Del Valle.")
st.info("Las respuestas se basan en fragmentos de los documentos disponibles. Confirma siempre la fuente y página; el asistente no determina sanciones.")

with st.sidebar:
    st.subheader("Estado del servicio")
    if st.button("Comprobar conexión"):
        try:
            r = requests.get(f"{API_URL}/health", timeout=20)
            st.json(r.json())
        except requests.RequestException as exc:
            st.error(f"No se pudo conectar con la API: {exc}")
    st.caption(f"API: {API_URL}")

modo = st.radio("¿Cómo deseas consultar?", ["Escribir una pregunta", "Analizar una fotografía"])
if modo == "Escribir una pregunta":
    pregunta = st.text_area("Escribe tu pregunta", placeholder="Ej. ¿Cuál es el horario del gimnasio?")
    if st.button("Consultar", type="primary", disabled=not pregunta.strip()):
        try:
            with st.spinner("Consultando los documentos..."):
                r = requests.post(f"{API_URL}/chatbot", json={"pregunta": pregunta}, timeout=90)
            if r.ok:
                data = r.json()
                st.subheader("Respuesta")
                st.write(data.get("respuesta", "No se recibió respuesta."))
                st.caption(f"Intención detectada: {data.get('intencion')} · Estado: {data.get('estado')}")
                if data.get("evidencias"):
                    st.subheader("Fuentes consultadas")
                    for ev in data["evidencias"]:
                        with st.expander(f"{ev['documento']} · página {ev['pagina']}"):
                            st.write(ev.get("fragmento", ""))
                            st.caption(f"Términos coincidentes: {', '.join(ev.get('terminos', []))}")
            else:
                st.error(r.json().get("error", "Error de consulta"))
        except requests.RequestException as exc:
            st.error(f"No fue posible conectar con el servicio: {exc}")
else:
    pregunta = st.text_input("¿Qué deseas saber sobre el material?", value="¿Cómo debo desechar este material?")
    imagen = st.file_uploader("Selecciona una fotografía", type=["png", "jpg", "jpeg", "webp"])
    if st.button("Analizar fotografía", type="primary", disabled=imagen is None):
        try:
            with st.spinner("Analizando la imagen y consultando los documentos..."):
                r = requests.post(
                    f"{API_URL}/predict-image",
                    data={"pregunta": pregunta},
                    files={"imagen": (imagen.name, imagen.getvalue(), imagen.type or "application/octet-stream")},
                    timeout=120,
                )
            if r.ok:
                data = r.json()
                st.subheader("Resultado")
                st.write(data.get("respuesta", ""))
                st.caption(f"Estado: {data.get('estado')}")
                if data.get("clasificacion_visual"):
                    st.subheader("Clasificación visual")
                    st.dataframe(data["clasificacion_visual"], use_container_width=True)
                if data.get("evidencias"):
                    st.subheader("Fuentes documentales")
                    for ev in data["evidencias"]:
                        st.write(f"**{ev['documento']} — página {ev['pagina']}**")
                        st.write(ev.get("fragmento", ""))
            else:
                st.error(r.json().get("error", "Error al analizar la imagen"))
        except requests.RequestException as exc:
            st.error(f"No fue posible conectar con el servicio: {exc}")

st.divider()
st.caption("Proyecto académico. No sustituye la comunicación oficial de la Administración ni crea, modifica o determina multas.")
