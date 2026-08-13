"""
spark_pipeline.py
------------------------------------------------------------------
Procesamiento con Spark sobre el dataset preprocesado
(dataset/transacciones.csv, generado a partir de la etapa de
normalizacion en GPU).

Implementa dos pipelines que calculan el monto total y el monto
promedio de transacciones por region:

  1. Pipeline RDD   (API de bajo nivel, map/reduceByKey)
  2. Pipeline DataFrame (API de alto nivel, con Catalyst/Tungsten)

Mide el tiempo de ejecucion de cada uno y calcula el speedup del
DataFrame respecto al RDD.

Ejecucion (modo local, simulando el storage en la nube con el
sistema de archivos local en vez de HDFS/S3):

    python3 spark_pipeline.py <ruta_csv>
------------------------------------------------------------------
"""

import sys
import time
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def run_rdd_pipeline(sc, csv_path):
    """Pipeline usando la API de bajo nivel RDD."""
    t0 = time.time()

    raw = sc.textFile(csv_path)
    header = raw.first()
    rows = raw.filter(lambda line: line != header)

    def parse(line):
        parts = line.split(",")
        region = parts[1]
        monto = float(parts[2])
        return (region, monto)

    parsed = rows.map(parse)

    # Suma y conteo por region para poder calcular el promedio
    sums_counts = parsed.map(lambda kv: (kv[0], (kv[1], 1))) \
        .reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1]))

    result = sums_counts.map(
        lambda kv: (kv[0], kv[1][0], kv[1][0] / kv[1][1])
    ).collect()

    elapsed = time.time() - t0
    return sorted(result), elapsed


def run_dataframe_pipeline(spark, csv_path):
    """Pipeline usando la API de alto nivel DataFrame."""
    t0 = time.time()

    df = spark.read.csv(csv_path, header=True, inferSchema=True)

    result_df = df.groupBy("region").agg(
        F.sum("monto").alias("monto_total"),
        F.avg("monto").alias("monto_promedio"),
    ).orderBy("region")

    result = [(r["region"], r["monto_total"], r["monto_promedio"])
              for r in result_df.collect()]

    elapsed = time.time() - t0
    return result, elapsed


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "../dataset/transacciones.csv"

    spark = SparkSession.builder \
        .appName("BigDataServerlessProject") \
        .master("local[*]") \
        .config("spark.driver.memory", "2g") \
        .config("spark.ui.showConsoleProgress", "false") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    print("=" * 70)
    print("PIPELINE RDD")
    print("=" * 70)
    rdd_result, rdd_time = run_rdd_pipeline(spark.sparkContext, csv_path)
    for region, total, avg in rdd_result:
        print(f"  {region:10s} | total={total:>15,.2f} | promedio={avg:>10,.2f}")
    print(f"\nTiempo pipeline RDD: {rdd_time:.4f} s")

    print("\n" + "=" * 70)
    print("PIPELINE DATAFRAME")
    print("=" * 70)
    df_result, df_time = run_dataframe_pipeline(spark, csv_path)
    for region, total, avg in df_result:
        print(f"  {region:10s} | total={total:>15,.2f} | promedio={avg:>10,.2f}")
    print(f"\nTiempo pipeline DataFrame: {df_time:.4f} s")

    speedup = rdd_time / df_time if df_time > 0 else float("inf")
    print("\n" + "=" * 70)
    print("COMPARACION DE RENDIMIENTO")
    print("=" * 70)
    print(f"  Tiempo RDD        : {rdd_time:.4f} s")
    print(f"  Tiempo DataFrame  : {df_time:.4f} s")
    print(f"  Speedup (RDD/DF)  : {speedup:.2f}x")

    # Verificacion de consistencia entre ambos pipelines
    rdd_totals = {r[0]: round(r[1], 2) for r in rdd_result}
    df_totals = {r[0]: round(r[1], 2) for r in df_result}
    consistent = rdd_totals == df_totals
    print(f"  Consistencia de resultados RDD vs DataFrame: "
          f"{'OK - resultados identicos' if consistent else 'DIFERENCIA DETECTADA'}")

    spark.stop()


if __name__ == "__main__":
    main()
