# Aplicacion Hibrida de Procesamiento Big-Data en Entorno Serverless

Proyecto de la asignatura **Programacion Paralela y Distribuida** (UNIBE, Seccion 02,
docente Joerlyn Morfe) — Eduardo Alba, matricula 24-0050.

Integra cuatro paradigmas en un unico flujo end-to-end: preprocesamiento en **GPU**
(CUDA / OpenMP), procesamiento masivo con **Apache Spark** (RDD vs DataFrame),
orquestacion con el **modelo de actores** (Pykka, equivalente a Akka), y una capa
**serverless** con endpoints HTTP y persistencia de resultados.

## Nota sobre el entorno de ejecucion

Este proyecto fue desarrollado y probado en un entorno **sin GPU fisica, sin cluster
Spark y sin cuenta de nube (AWS/Azure)**. Por esta razon:

- El kernel **CUDA** (`gpu/normalize_cuda.cu`) se entrega como codigo fuente, listo
  para compilar con `nvcc` en una maquina con GPU NVIDIA. Su logica fue verificada
  mediante el equivalente funcional en CPU con **OpenMP** (`gpu/normalize_omp.c`),
  que si se compilo y ejecuto, obteniendo 0 discrepancias numericas frente a la
  version secuencial sobre 5,000,000 de elementos.
- **Spark** se ejecuta en modo local (`local[*]`) en vez de sobre un cluster o HDFS.
- Las funciones **serverless** (estilo AWS Lambda) se ejecutan localmente y se
  exponen mediante una API Flask que simula API Gateway.

Todas las salidas documentadas en el informe y las capturas de este repositorio
son reales, obtenidas ejecutando el codigo tal como esta aqui.

## Estructura del repositorio

```
.
├── gpu/
│   ├── normalize_cuda.cu       # Kernel CUDA (normalizacion Min-Max)
│   └── normalize_omp.c         # Equivalente OpenMP (compilable y ejecutable aqui)
├── spark/
│   └── spark_pipeline.py       # Pipelines RDD y DataFrame + comparacion de speedup
├── actors/
│   └── actor_system.py         # Sistema de actores (Pykka): Validation/SparkJob/Analysis/Response
├── serverless/
│   ├── app.py                  # API Flask: endpoints HTTP (/procesar, /resultados, /salud)
│   ├── gpu_preprocess_function.py  # Funcion serverless de preprocesamiento (estilo Lambda)
│   └── spark_trigger_function.py   # Funcion serverless que lanza el job de Spark (estilo Lambda)
├── dataset/
│   └── transacciones.csv       # Dataset sintetico (500,000 filas) usado por Spark
├── capturas/                   # Capturas de terminal de las ejecuciones reales
└── Makefile
```

## Requisitos

- Python 3.10+
- `pip install pyspark pykka flask`
- Java 17+ (requerido por PySpark)
- Para el kernel CUDA (opcional, requiere GPU NVIDIA): CUDA Toolkit (`nvcc`)
- Para el equivalente OpenMP: `gcc` con soporte OpenMP (`gcc -fopenmp`)

## Ejecucion paso a paso

### 1. GPU — normalizacion

Equivalente OpenMP (ejecutable en cualquier maquina):

```bash
cd gpu
gcc -fopenmp -O2 -o normalize_omp normalize_omp.c -lm
./normalize_omp 5000000 4        # <num_elementos> <num_hilos>
```

Kernel CUDA (requiere GPU NVIDIA y `nvcc`):

```bash
cd gpu
nvcc -O2 -o normalize_cuda normalize_cuda.cu
./normalize_cuda 1000000
```

### 2. Spark — pipelines RDD y DataFrame

```bash
cd spark
python3 spark_pipeline.py ../dataset/transacciones.csv
```

Imprime los resultados de ambos pipelines, sus tiempos de ejecucion y el speedup
relativo, ademas de verificar que ambos produzcan resultados identicos.

### 3. Actores — orquestacion completa

```bash
cd actors
python3 actor_system.py ../dataset/transacciones.csv ../spark/spark_pipeline.py
```

Ejecuta el flujo completo (Validation → SparkJob con reintentos → Analysis →
Response) y muestra la respuesta final en JSON.

### 4. Serverless — endpoints HTTP

Levantar el servidor:

```bash
cd serverless
python3 app.py
# Sirve en http://127.0.0.1:5000
```

Probar los endpoints (en otra terminal):

```bash
curl http://127.0.0.1:5000/salud

curl -X POST http://127.0.0.1:5000/procesar \
     -H "Content-Type: application/json" \
     -d '{"csv_path": "../dataset/transacciones.csv"}'

curl http://127.0.0.1:5000/resultados/<job_id>
```

### Usando el Makefile

```bash
make gpu        # compila y ejecuta el equivalente OpenMP
make spark      # ejecuta los pipelines de Spark
make actors     # ejecuta la orquestacion completa por actores
make serve      # levanta el servidor Flask
```

## Enlaces

- **Video demostrativo**: [PENDIENTE — reemplazar con la URL real una vez grabado y publicado]
- **Informe completo**: ver `Informe_BigData_Serverless.docx` en la entrega de Blackboard.

## Resumen de resultados (ejecuciones reales)

| Etapa | Metrica | Resultado |
|---|---|---|
| GPU / OpenMP (5M elementos) | Secuencial vs paralelo | 12.96 ms vs 12.98 ms |
| GPU / OpenMP (5M elementos) | Verificacion numerica | 0 discrepancias / 5,000,000 |
| Spark RDD (500k filas) | Tiempo de ejecucion | 6.45 s |
| Spark DataFrame (500k filas) | Tiempo de ejecucion | 9.33 s |
| Spark | Consistencia RDD vs DataFrame | Resultados identicos |
| Flujo serverless end-to-end | Tiempo total (HTTP) | ~27-30 s |

Los speedups de paralelismo (GPU/OpenMP y DataFrame/RDD) no se manifiestan
numericamente en este entorno de un solo nucleo de CPU sin GPU fisica; ver el
informe completo para el analisis detallado.
