"""
spark_trigger_function.py
------------------------------------------------------------------
Microservicio serverless (estilo AWS Lambda) que lanza el job de
Spark sobre el dataset preprocesado (dataset/transacciones.csv,
que simula el storage en la nube / HDFS).

En un despliegue real en AWS, esta funcion normalmente enviaria un
step a un cluster EMR (Elastic MapReduce) via boto3, o invocaria un
Glue Job. Aqui, dentro del entorno de este proyecto, ejecuta
directamente el script spark_pipeline.py en modo local[*] para
mantener el flujo end-to-end verificable.

Firma estandar de handler Lambda: lambda_handler(event, context)
------------------------------------------------------------------
"""

import json
import subprocess
import os

SPARK_SCRIPT = os.path.join(
    os.path.dirname(__file__), "..", "spark", "spark_pipeline.py"
)


def lambda_handler(event, context=None):
    """
    Event esperado (JSON):
        { "csv_path": "../dataset/transacciones.csv" }

    Respuesta:
        { "statusCode": 200, "body": { "stdout": "...", "stage": "spark_processing" } }
    """
    try:
        body = event.get("body", event)
        if isinstance(body, str):
            body = json.loads(body)

        csv_path = body.get("csv_path")
        if not csv_path or not os.path.exists(csv_path):
            return {
                "statusCode": 400,
                "body": {"error": f"csv_path invalido o inexistente: {csv_path}"},
            }

        result = subprocess.run(
            ["python3", SPARK_SCRIPT, csv_path],
            capture_output=True, text=True, timeout=180,
        )

        if result.returncode != 0:
            return {
                "statusCode": 500,
                "body": {"error": "El job de Spark fallo", "detail": result.stderr[-800:]},
            }

        return {
            "statusCode": 200,
            "body": {"stdout": result.stdout, "stage": "spark_processing"},
        }
    except Exception as exc:
        return {"statusCode": 500, "body": {"error": str(exc)}}


if __name__ == "__main__":
    test_event = {"body": json.dumps({"csv_path": "../dataset/transacciones.csv"})}
    response = lambda_handler(test_event)
    print("Status code:", response["statusCode"])
    print(response["body"].get("stdout", response["body"]))
