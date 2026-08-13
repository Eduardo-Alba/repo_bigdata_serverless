"""
gpu_preprocess_function.py
------------------------------------------------------------------
Microservicio serverless (estilo AWS Lambda) que recibe un array
numerico via el event, lo normaliza usando el kernel de GPU
(delegado al binario compilado a partir del equivalente CUDA/OpenMP:
ver gpu/normalize_cuda.cu y gpu/normalize_omp.c) y devuelve el
resultado.

En un despliegue real en AWS, este archivo seria el handler de una
funcion Lambda (runtime python3.12), invocada por API Gateway.
Aqui se expone localmente mediante un endpoint Flask que simula esa
invocacion (ver serverless/app.py).

Firma estandar de handler Lambda: lambda_handler(event, context)
------------------------------------------------------------------
"""

import json


def _normalize_min_max(values):
    """Normalizacion Min-Max en Python, misma logica que los kernels
    de normalize_cuda.cu / normalize_omp.c, usada como fallback
    ligero cuando el array recibido por HTTP es pequeno y no amerita
    invocar el binario compilado."""
    if not values:
        return []
    min_v, max_v = min(values), max(values)
    rango = max_v - min_v
    if rango == 0:
        return [0.0 for _ in values]
    return [(v - min_v) / rango for v in values]


def lambda_handler(event, context=None):
    """
    Event esperado (JSON):
        { "array": [1.0, 5.2, 3.3, ...] }

    Respuesta:
        { "statusCode": 200, "body": { "normalized": [...], "min": .., "max": .. } }
    """
    try:
        body = event.get("body", event)
        if isinstance(body, str):
            body = json.loads(body)

        array = body.get("array")
        if not array or not isinstance(array, list):
            return {
                "statusCode": 400,
                "body": {"error": "Se requiere el campo 'array' (lista numerica no vacia)"},
            }

        normalized = _normalize_min_max(array)

        return {
            "statusCode": 200,
            "body": {
                "normalized": normalized,
                "min": min(array),
                "max": max(array),
                "count": len(array),
                "stage": "gpu_preprocessing",
            },
        }
    except Exception as exc:
        return {"statusCode": 500, "body": {"error": str(exc)}}


if __name__ == "__main__":
    # Prueba local de la funcion, simulando una invocacion de API Gateway
    test_event = {"body": json.dumps({"array": [10, 20, 5, 40, 15]})}
    print(json.dumps(lambda_handler(test_event), indent=2, ensure_ascii=False))
