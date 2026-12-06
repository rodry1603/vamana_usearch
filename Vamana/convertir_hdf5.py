import os
import sys

import h5py
import numpy as np

USO = 'Uso: python convertir_hdf5.py archivo.hdf5 carpeta_salida'

def escribir(ruta, matriz):
    matriz = np.ascontiguousarray(matriz)
    with open(ruta, "wb") as fh:
        np.array(matriz.shape, dtype=np.int32).tofile(fh)
        matriz.tofile(fh)

def main():
    if len(sys.argv) != 3:
        print(USO)
        sys.exit(1)
    origen, salida = sys.argv[1], sys.argv[2]
    os.makedirs(salida, exist_ok=True)

    with h5py.File(origen, "r") as f:
        distancia = f.attrs.get("distance", "euclidean")
        if isinstance(distancia, bytes):
            distancia = distancia.decode()
        train = np.asarray(f["train"], dtype=np.float32)
        test = np.asarray(f["test"], dtype=np.float32)
        vecinos = np.asarray(f["neighbors"], dtype=np.int32)

    escribir(os.path.join(salida, "train.bin"), train)
    escribir(os.path.join(salida, "test.bin"), test)
    escribir(os.path.join(salida, "neighbors.bin"), vecinos)
    with open(os.path.join(salida, "metric.txt"), "w") as fh:
        fh.write(distancia)

    print(f"distancia : {distancia}")
    print(f"train     : {train.shape}")
    print(f"test      : {test.shape}")
    print(f"neighbors : {vecinos.shape}")
    print(f"escrito en: {salida}")

if __name__ == "__main__":
    main()
