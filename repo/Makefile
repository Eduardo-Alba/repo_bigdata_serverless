.PHONY: gpu spark actors serve clean

gpu:
	cd gpu && gcc -fopenmp -O2 -o normalize_omp normalize_omp.c -lm && ./normalize_omp 5000000 4

spark:
	cd spark && python3 spark_pipeline.py ../dataset/transacciones.csv

actors:
	cd actors && python3 actor_system.py ../dataset/transacciones.csv ../spark/spark_pipeline.py

serve:
	cd serverless && python3 app.py

clean:
	rm -f gpu/normalize_omp gpu/normalize_cuda
