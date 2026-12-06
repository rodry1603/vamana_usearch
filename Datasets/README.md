# Datasets

Los datasets no se suben al repositorio porque pesan cientos de MB (GitHub no acepta archivos de más de 100 MB). Se descargan de [ANN-Benchmarks](https://github.com/erikbern/ann-benchmarks):

| Dataset | Archivo | Tamaño |
|---|---|---|
| SIFT 1M (128 dim., euclidiana) | `http://ann-benchmarks.com/sift-128-euclidean.hdf5` | 501 MB |
| NYTimes (256 dim., coseno) | `http://ann-benchmarks.com/nytimes-256-angular.hdf5` | 301 MB |

Guarda los `.hdf5` en esta carpeta y conviértelos al formato que leen los programas en C++, desde la raíz del repositorio:

```
python Vamana\convertir_hdf5.py Datasets\sift-128-euclidean.hdf5 Datasets\sift
python Vamana\convertir_hdf5.py Datasets\nytimes-256-angular.hdf5 Datasets\nytimes
```

Cada carpeta queda con `train.bin`, `test.bin`, `neighbors.bin` y `metric.txt`.
