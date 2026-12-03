"""Pruebas básicas de API. Ejecutar con el backend y sus artefactos disponibles."""
import unittest
from api import app

class APITests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["estado"], "ok")

    def test_chatbot_sin_pregunta(self):
        response = self.client.post("/chatbot", json={"pregunta": ""})
        self.assertEqual(response.status_code, 400)

    def test_chatbot_con_pregunta(self):
        response = self.client.post(
            "/chatbot", json={"pregunta": "¿Cuál es el horario del gimnasio?"}
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn("respuesta", response.get_json())

    def test_imagen_sin_archivo(self):
        response = self.client.post("/predict-image")
        self.assertEqual(response.status_code, 400)

if __name__ == "__main__":
    unittest.main()
