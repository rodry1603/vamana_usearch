#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include <usearch/index_dense.hpp>

using namespace std;
using namespace unum::usearch;

struct matriz_t {
    int32_t filas = 0, cols = 0;
    vector<float> datos;
    float const* fila(size_t i) const { return &datos[i * cols]; }
};

bool leer(string const& ruta, matriz_t& m) {
    ifstream in(ruta, ios::binary);
    if (!in)
        return false;
    in.read((char*)&m.filas, 4);
    in.read((char*)&m.cols, 4);
    m.datos.resize(size_t(m.filas) * m.cols);
    in.read((char*)m.datos.data(), m.datos.size() * sizeof(float));
    return bool(in);
}

double segundos_desde(chrono::steady_clock::time_point inicio) {
    return chrono::duration<double>(chrono::steady_clock::now() - inicio).count();
}

double recall(index_dense_t const& index, matriz_t const& test, size_t q, size_t k,
              vector<vector<default_key_t>> const& exactos, double& tiempo) {
    size_t aciertos = 0;
    auto inicio = chrono::steady_clock::now();
    for (size_t i = 0; i < q; i++) {
        auto res = index.search(test.fila(i), k);
        for (size_t j = 0; j < res.size(); j++)
            for (size_t e = 0; e < k; e++)
                if (res[j].member.key == exactos[i][e])
                    aciertos++;
    }
    tiempo = segundos_desde(inicio);
    return double(aciertos) / double(q * k);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("Uso: %s carpeta_dataset [n] [q]\n", argv[0]);
        return 1;
    }
    string carpeta = argv[1];
    size_t n = argc > 2 ? stoul(argv[2]) : 100000;
    size_t q = argc > 3 ? stoul(argv[3]) : 100;
    size_t k = 10;

    matriz_t train, test;
    if (!leer(carpeta + "/train.bin", train) || !leer(carpeta + "/test.bin", test)) {
        printf("No pude leer train.bin / test.bin en %s\n", carpeta.c_str());
        return 1;
    }
    string distancia = "euclidean";
    ifstream(carpeta + "/metric.txt") >> distancia;
    if (n > size_t(train.filas))
        n = train.filas;
    if (q > size_t(test.filas))
        q = test.filas;
    size_t d = train.cols;
    size_t hilos = thread::hardware_concurrency();
    if (hilos == 0)
        hilos = 1;
    printf("Dataset %s: usando %zu vectores de %zu dimensiones, %zu consultas, distancia %s, %zu hilos\n\n",
                carpeta.c_str(), n, d, q, distancia.c_str(), hilos);

    metric_kind_t tipo = distancia == "angular" ? metric_kind_t::cos_k : metric_kind_t::l2sq_k;
    metric_punned_t metrica(d, tipo, scalar_kind_t::f32_k);
    index_dense_config_t config(32, 128, 64);
    index_dense_t index = index_dense_t::make(metrica, config);
    printf("make():        indice creado | dimensions() = %zu, connectivity() = %zu, expansion_search() = %zu\n",
                index.dimensions(), index.connectivity(), index.expansion_search());

    index.reserve(index_limits_t(n + 1, hilos));
    printf("reserve():     capacity() = %zu, size() = %zu\n", index.capacity(), index.size());

    atomic<size_t> fallos(0);
    auto inicio = chrono::steady_clock::now();
    vector<thread> trabajadores;
    for (size_t t = 0; t < hilos; t++) {
        trabajadores.emplace_back([&, t]() {
            for (size_t i = t; i < n; i += hilos) {
                auto r = index.add(i, train.fila(i), t);
                if (!r) {
                    fallos++;
                    r.error.release();
                }
            }
        });
    }
    for (auto& h : trabajadores)
        h.join();
    double tiempo_add = segundos_desde(inicio);
    printf("add():         %zu vectores en %.2f s, fallos = %zu | size() = %zu\n", n, tiempo_add,
                fallos.load(), index.size());

    inicio = chrono::steady_clock::now();
    { auto r = index.search(test.fila(0), k); }
    double tiempo_primera = segundos_desde(inicio);
    printf("1a search():   %.2f s  -> construccion total (add + 1a busqueda) = %.2f s\n", tiempo_primera,
                tiempo_add + tiempo_primera);

    printf("contains():    contains(0) = %d, contains(%zu) = %d, contains(%zu) = %d (no existe)\n",
                (int)index.contains(0), n - 1, (int)index.contains(n - 1), n + 500, (int)index.contains(n + 500));
    printf("count():       count(0) = %zu, count(%zu) = %zu\n", index.count(0), n + 500, index.count(n + 500));

    vector<float> copia(d);
    size_t encontrado = index.get(123, copia.data());
    float diferencia = 0;
    for (size_t j = 0; j < d; j++)
        diferencia = max(diferencia, fabs(copia[j] - train.fila(123)[j]));
    printf("get():         get(123) devolvio %zu | diferencia maxima con el vector original = %g\n", encontrado,
                diferencia);

    vector<vector<default_key_t>> exactos(q, vector<default_key_t>(k));
    inicio = chrono::steady_clock::now();
    for (size_t i = 0; i < q; i++) {
        auto res = index.search(test.fila(i), k, index_dense_t::any_thread(), true);
        for (size_t j = 0; j < k; j++)
            exactos[i][j] = res[j].member.key;
    }
    double tiempo_exacta = segundos_desde(inicio);
    printf("search exacta: %zu consultas en %.3f s (fuerza bruta, sirve de referencia)\n", q, tiempo_exacta);

    {
        auto res = index.search(test.fila(0), 3);
        printf("search():      consulta 0, k=3 ->");
        for (size_t j = 0; j < res.size(); j++)
            printf("  clave %llu (dist %.4f)", (unsigned long long)res[j].member.key, res[j].distance);
        printf("\n");
    }
    size_t valores_ef[] = {32, 64, 128, 256, 512};
    for (size_t ef : valores_ef) {
        index.change_expansion_search(ef);
        double tiempo = 0;
        double r = recall(index, test, q, k, exactos, tiempo);
        printf("search():      change_expansion_search(%3zu) -> recall@%zu = %.4f, %.0f consultas/s\n",
                    index.expansion_search(), k, r, q / tiempo);
    }

    {
        auto r = index.add(5, train.fila(5));
        printf("add() repetido: add(5) otra vez -> %s\n", r ? "se agrego (MAL)" : r.error.what());
        if (!r)
            r.error.release();
    }

    size_t antes = index.size();
    size_t borrados = 0;
    for (size_t clave = 0; clave < 100; clave++)
        borrados += index.remove(clave).completed;
    size_t aparece = 0;
    for (size_t clave = 0; clave < 100; clave++) {
        auto res = index.search(train.fila(clave), k);
        for (size_t j = 0; j < res.size(); j++)
            if (res[j].member.key < 100)
                aparece++;
    }
    printf("remove():      claves 0..99 -> borrados = %zu, size() %zu -> %zu, contains(0) = %d, "
                "claves borradas en resultados = %zu\n",
                borrados, antes, index.size(), (int)index.contains(0), aparece);

    size_t clave_nueva = 10000000;
    index.add(clave_nueva, test.fila(0));
    {
        auto res = index.search(test.fila(0), 1);
        printf("add() nuevo:   add(%zu, consulta 0) -> el mas cercano a la consulta 0 ahora es %llu "
                    "(dist %.4f)\n",
                    clave_nueva, (unsigned long long)res[0].member.key, res[0].distance);
    }

    printf("memory_usage(): %.1f MB\n", index.memory_usage() / 1e6);

    index.change_expansion_search(64);
    double t1 = 0;
    double r1 = recall(index, test, q, k, exactos, t1);
    inicio = chrono::steady_clock::now();
    index.save("indice_prueba.bin");
    double tiempo_save = segundos_desde(inicio);
    inicio = chrono::steady_clock::now();
    index_dense_t cargado = index_dense_t::make("indice_prueba.bin");
    double tiempo_load = segundos_desde(inicio);
    cargado.change_expansion_search(64);
    double t2 = 0;
    double r2 = recall(cargado, test, q, k, exactos, t2);
    printf("save()/make(): guardado en %.2f s, cargado en %.2f s | size() = %zu, contains(%zu) = %d\n",
                tiempo_save, tiempo_load, cargado.size(), clave_nueva, (int)cargado.contains(clave_nueva));
    printf("               recall@%zu con ef=64: original = %.4f, cargado = %.4f\n", k, r1, r2);
    remove("indice_prueba.bin");

    return 0;
}
