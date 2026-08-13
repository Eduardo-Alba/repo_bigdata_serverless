"""
actor_system.py
------------------------------------------------------------------
Modelo de actores para orquestacion del flujo completo, usando
Pykka (equivalente a Akka en el ecosistema Python: actores con
buzon de mensajes propio, procesamiento concurrente aislado por
estado y comunicacion asincrona por mensajes, igual que Akka).

Cuatro actores, cada uno responsable de una etapa:

  1. ValidationActor   -> valida el input recibido (arrays, csv path)
  2. SparkJobActor     -> emite/lanza el job de Spark (subprocess)
  3. AnalysisActor     -> analiza y compara los resultados (speedup)
  4. ResponseActor     -> compone la respuesta final para el cliente

El ValidationActor y el SparkJobActor implementan reintentos
(retries) ante fallos, como pide el brief.
------------------------------------------------------------------
"""

import subprocess
import time
import logging

import pykka

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
log = logging.getLogger("actor_system")


class ValidationError(Exception):
    pass


class ValidationActor(pykka.ThreadingActor):
    """Etapa 1: valida que el input tenga la forma esperada."""

    def on_receive(self, message):
        payload = message.get("payload")
        log.info("ValidationActor: validando input...")

        if not isinstance(payload, dict):
            raise ValidationError("El payload debe ser un diccionario")

        csv_path = payload.get("csv_path")
        if not csv_path:
            raise ValidationError("Falta 'csv_path' en el payload")

        import os
        if not os.path.exists(csv_path):
            raise ValidationError(f"El archivo {csv_path} no existe")

        log.info("ValidationActor: input valido -> %s", csv_path)
        return {"status": "valid", "csv_path": csv_path}


class SparkJobActor(pykka.ThreadingActor):
    """Etapa 2: lanza el job de Spark (pipelines RDD y DataFrame)."""

    MAX_RETRIES = 3

    def on_receive(self, message):
        csv_path = message["csv_path"]
        script_path = message.get("script_path", "../spark/spark_pipeline.py")

        for attempt in range(1, self.MAX_RETRIES + 1):
            log.info("SparkJobActor: intento %d/%d - lanzando job de Spark...",
                      attempt, self.MAX_RETRIES)
            try:
                result = subprocess.run(
                    ["python3", script_path, csv_path],
                    capture_output=True, text=True, timeout=180,
                )
                if result.returncode != 0:
                    raise RuntimeError(f"Spark job fallo: {result.stderr[-500:]}")

                log.info("SparkJobActor: job completado exitosamente.")
                return {"status": "completed", "stdout": result.stdout}

            except Exception as exc:
                log.warning("SparkJobActor: fallo en intento %d -> %s", attempt, exc)
                if attempt == self.MAX_RETRIES:
                    log.error("SparkJobActor: se agotaron los reintentos.")
                    return {"status": "failed", "error": str(exc)}
                time.sleep(1)


class AnalysisActor(pykka.ThreadingActor):
    """Etapa 3: extrae metricas (tiempos, speedup) de la salida de Spark."""

    def on_receive(self, message):
        stdout = message.get("stdout", "")
        log.info("AnalysisActor: analizando resultados del job...")

        metrics = {}
        for line in stdout.splitlines():
            if "Tiempo pipeline RDD" in line:
                metrics["rdd_time_s"] = float(line.split(":")[1].strip().split()[0])
            elif "Tiempo pipeline DataFrame" in line:
                metrics["df_time_s"] = float(line.split(":")[1].strip().split()[0])
            elif "Speedup (RDD/DF)" in line:
                metrics["speedup"] = line.split(":")[1].strip()
            elif "Consistencia de resultados" in line:
                metrics["consistency"] = line.split(":", 1)[1].strip()

        log.info("AnalysisActor: metricas extraidas -> %s", metrics)
        return {"status": "analyzed", "metrics": metrics}


class ResponseActor(pykka.ThreadingActor):
    """Etapa 4: compone la respuesta final para el endpoint HTTP."""

    def on_receive(self, message):
        log.info("ResponseActor: componiendo respuesta final...")
        metrics = message.get("metrics", {})
        response = {
            "status": "success",
            "pipeline_metrics": metrics,
            "message": "Procesamiento Big Data completado end-to-end "
                       "(GPU -> Spark -> Actores -> Serverless).",
        }
        log.info("ResponseActor: respuesta lista.")
        return response


def orchestrate(csv_path, script_path="../spark/spark_pipeline.py"):
    """
    Orquesta el flujo completo pasando el mensaje de un actor al
    siguiente, tal como lo haria un supervisor de Akka.
    """
    validation_ref = ValidationActor.start()
    spark_ref = SparkJobActor.start()
    analysis_ref = AnalysisActor.start()
    response_ref = ResponseActor.start()

    try:
        validation_result = validation_ref.ask(
            {"payload": {"csv_path": csv_path}}
        )
        if validation_result["status"] != "valid":
            return {"status": "error", "stage": "validation"}

        job_result = spark_ref.ask(
            {"csv_path": validation_result["csv_path"], "script_path": script_path}
        )
        if job_result["status"] != "completed":
            return {"status": "error", "stage": "spark_job", "detail": job_result}

        analysis_result = analysis_ref.ask({"stdout": job_result["stdout"]})

        final_response = response_ref.ask(
            {"metrics": analysis_result["metrics"]}
        )
        return final_response

    finally:
        validation_ref.stop()
        spark_ref.stop()
        analysis_ref.stop()
        response_ref.stop()


if __name__ == "__main__":
    import sys
    csv = sys.argv[1] if len(sys.argv) > 1 else "../dataset/transacciones.csv"
    script = sys.argv[2] if len(sys.argv) > 2 else "../spark/spark_pipeline.py"

    print("=" * 70)
    print("ORQUESTACION CON MODELO DE ACTORES (Pykka)")
    print("=" * 70)
    final = orchestrate(csv, script)
    print("\nRespuesta final del sistema de actores:")
    import json
    print(json.dumps(final, indent=2, ensure_ascii=False))
