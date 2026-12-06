# USearch con Vamana: búsqueda adaptativa, α adaptativo y poda diferida

Proyecto del curso de Estructuras de Datos Avanzadas — Rodrigo Gomez San Roman.

Versión de [USearch](https://github.com/unum-cloud/usearch) (Unum Cloud) en la que el índice HNSW se reemplazó por **Vamana**, el grafo de una sola capa de DiskANN. Se mantiene la misma API de USearch (`index_dense_t`: `make`, `reserve`, `add`, `search`, `remove`, `contains`, `count`, `get`, `save`, `load`...) y se agregan tres mejoras que no usan preprocesamiento:

| Mejora | Qué hace | Ayuda a |
|---|---|---|
| **A** | Búsqueda con parada adaptativa por distancia | búsqueda (recall por unidad de trabajo) |
| **B** | α de poda elegido para cada nodo | calidad del grafo |
| **C** | Poda diferida de las aristas inversas | construcción |

## Estructura

```
├── USearch_Vamana/
│   ├── include/usearch/
│   │   ├── index_dense.hpp    index_dense_t implementado con Vamana (misma API que USearch)
│   │   └── index_vamana.hpp   motor de Vamana con las mejoras A, B y C
│   └── cpp/
│       ├── bench_eda.cpp      benchmark: recall, tiempo de consulta, distancias, construcción
│       └── test_eda.cpp       prueba de las funciones de USearch (19 pruebas)
├── Vamana/
│   ├── compilar.bat           compila USearch_Vamana
│   ├── probar_funciones.bat   corre test_eda
│   ├── prueba_dataset.cpp     prueba las funciones de USearch con un dataset real
│   ├── buscar_punto.cpp       busca puntos elegidos y los compara con la respuesta exacta
│   ├── convertir_hdf5.py      convierte un dataset .hdf5 de ann-benchmarks a .bin
│   └── graficar.py            gráficos y tabla a partir de los CSV de bench_eda
└── Datasets/                  aquí van los datasets (no se suben al repositorio)
```

## Requisitos

- CMake 3.11 o superior y un compilador de C++17: Visual Studio 2019+ o MinGW (g++).
- Python 3 con `numpy`, `h5py` y `matplotlib` (`pip install numpy h5py matplotlib`).

## 1. Datasets

Los datasets no se incluyen por su tamaño. Ver [`Datasets/README.md`](Datasets/README.md). En resumen:

```
python Vamana\convertir_hdf5.py Datasets\sift-128-euclidean.hdf5 Datasets\sift
python Vamana\convertir_hdf5.py Datasets\nytimes-256-angular.hdf5 Datasets\nytimes
```

## 2. Compilar

Desde la carpeta raíz del repositorio (con MinGW, agrega `-G "MinGW Makefiles"` al primer comando):

```
cmake -S USearch_Vamana -B USearch_Vamana\build -DCMAKE_BUILD_TYPE=Release -DUSEARCH_BUILD_BENCH_EDA=ON
cmake --build USearch_Vamana\build --config Release
```

O bien, desde `Vamana\`: `compilar.bat` (Visual Studio) o `compilar.bat mingw`.

## 3. Probar las funciones de USearch

```
.\USearch_Vamana\build\test_eda.exe
```

Corre 19 pruebas: `make`, `reserve`, `add` desde varios hilos, claves repetidas, `contains`, `count`, `get`, búsqueda exacta y aproximada, `change_expansion_search`, `dump_to`, búsqueda desde varios hilos, `add` después de buscar, `remove`, `memory_usage`, `save` y `make(ruta)`.

## 4. Benchmark

```
.\USearch_Vamana\build\bench_eda.exe Datasets\sift k=50 q=50 csv=vamana_mejoras.csv
.\USearch_Vamana\build\bench_eda.exe Datasets\sift k=50 q=50 mejoras=0 tag=vamana_sin_mejoras csv=vamana_sin_mejoras.csv
python Vamana\graficar.py vamana_mejoras.csv vamana_sin_mejoras.csv graficos
```

El programa construye el índice y muestra el tiempo de construcción, el recall@k, las consultas por segundo y las distancias calculadas por consulta.

| Opción | Significado | Por defecto |
|---|---|---|
| `k` | vecinos por consulta (recall@k) | 10 |
| `n`, `q` | usar solo `n` vectores / `q` consultas | todos |
| `threads` | hilos para construir (las consultas se miden en 1 hilo) | todos |
| `c` | connectivity: grado máximo R = 2c | 32 |
| `efc` | L de construcción | 128 |
| `ef` | valores de L de búsqueda a probar | 10,16,...,256 |
| `mejoras` | 0 = Vamana sin mejoras, 1 = con A, B y C | 1 |
| `alpha` | α de la segunda pasada | 1.1 |
| `aalpha`, `amin`, `amax`, `astep`, `afill` | mejora B | 1, 1.0, 1.6, 0.05, 0.75 |
| `lazy`, `cache`, `slack` | mejora C | 1, 1, 1.3 |
| `adaptive`, `gamma` | mejora A y valores de γ a probar | 1, 0...0.12 |
| `csv`, `tag` | archivo de salida y etiqueta | |

Antes de volver a correr un experimento con el mismo `csv`, borra el archivo: los resultados se agregan al final.

## 5. Programas de prueba

Se compilan contra `USearch_Vamana\include`:

```
g++ -std=c++17 -O3 -march=native -pthread -D__USE_MINGW_ANSI_STDIO=1 -I USearch_Vamana\include Vamana\prueba_dataset.cpp -o prueba_dataset.exe
g++ -std=c++17 -O3 -march=native -pthread -D__USE_MINGW_ANSI_STDIO=1 -I USearch_Vamana\include Vamana\buscar_punto.cpp -o buscar_punto.exe
```

Con Visual Studio: `cl /std:c++17 /O2 /EHsc /utf-8 /bigobj /I USearch_Vamana\include Vamana\buscar_punto.cpp`.

| Programa | Uso |
|---|---|
| `prueba_dataset.exe Datasets\nytimes 100000 100` | prueba todas las funciones de USearch con 100 000 vectores reales y 100 consultas |
| `buscar_punto.exe Datasets\sift k=10 ef=64 indice=sift_vamana.bin` | arma el índice (o lo carga si el archivo existe) y luego permite escribir `test 5`, `train 123`, `k 20`, `ef 256` o `salir` |

## Uso desde código propio

```cpp
#include <usearch/index_dense.hpp>
using namespace unum::usearch;

int main() {
    metric_punned_t metrica(128, metric_kind_t::l2sq_k, scalar_kind_t::f32_k);
    index_dense_t index = index_dense_t::make(metrica);
    index.reserve(1000);
    float vector[128] = {0};
    index.add(42, vector);
    auto resultado = index.search(vector, 10);
    return resultado[0].member.key == 42 ? 0 : 1;
}
```

En esta versión, `add` solo guarda los vectores y el grafo se construye en la primera búsqueda (o con `index.build()`); las inserciones posteriores se agregan de forma incremental.
