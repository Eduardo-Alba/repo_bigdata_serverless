"""
app.py
------------------------------------------------------------------
Expone los endpoints HTTP del flujo completo. Simula la capa de
API Gateway + funciones Lambda de un despliegue serverless real en
AWS, ejecutandolas localmente para poder verificar el flujo de
principio a fin dentro de este entorno de desarrollo.

Endpoints:
  POST /procesar          -> inicia el procesamiento completo
                              (GPU -> Spark -> Actores -> Respuesta)
  GET  /resultados/<job_id> -> consulta el resultado de un job ya
                                procesado (persistencia en memoria)
  GET  /salud              -> healthcheck

Ejecucion local:
    python3 app.py
    (sirve en http://127.0.0.1:5000)
------------------------------------------------------------------
"""

import sys
import os
import uuid
import json

from flask import Flask, request, jsonify

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "actors"))
from actor_system import orchestrate  # noqa: E402

app = Flask(__name__)

# "Persistencia" simple en memoria para efectos de la demo local.
# En un despliegue real en AWS esto seria DynamoDB o S3.
JOBS_DB = {}

SPARK_SCRIPT = os.path.join(os.path.dirname(__file__), "..", "spark", "spark_pipeline.py")


@app.route("/salud", methods=["GET"])
def salud():
    return jsonify({"status": "ok", "service": "big-data-serverless-demo"})


@app.route("/procesar", methods=["POST"])
def procesar():
    data = request.get_json(silent=True) or {}
    csv_path = data.get("csv_path", os.path.join(
        os.path.dirname(__file__), "..", "dataset", "transacciones.csv"
    ))

    job_id = str(uuid.uuid4())[:8]
    JOBS_DB[job_id] = {"status": "processing"}

    try:
        resultado = orchestrate(csv_path, SPARK_SCRIPT)
        JOBS_DB[job_id] = resultado
        return jsonify({"job_id": job_id, **resultado}), 200
    except Exception as exc:
        error_response = {"status": "error", "detail": str(exc)}
        JOBS_DB[job_id] = error_response
        return jsonify({"job_id": job_id, **error_response}), 500


@app.route("/resultados/<job_id>", methods=["GET"])
def resultados(job_id):
    if job_id not in JOBS_DB:
        return jsonify({"error": "job_id no encontrado"}), 404
    return jsonify(JOBS_DB[job_id]), 200


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
