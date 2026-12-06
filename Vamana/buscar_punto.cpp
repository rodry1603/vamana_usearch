#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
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

bool existe(string const& ruta) { return bool(ifstream(ruta)); }

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("Uso: %s carpeta_dataset [n=...] [k=...] [ef=...] [indice=archivo.bin]\n", argv[0]);
        return 1;
    }
    string carpeta = argv[1];
    size_t n = 0, k = 10, ef = 64;
    string archivo_indice;
    for (int i = 2; i < argc; i++) {
        string a = argv[i];
        if (a.rfind("n=", 0) == 0)
            n = stoul(a.substr(2));
        else if (a.rfind("k=", 0) == 0)
            k = stoul(a.substr(2));
        else if (a.rfind("ef=", 0) == 0)
            ef = stoul(a.substr(3));
        else if (a.rfind("indice=", 0) == 0)
            archivo_indice = a.substr(7);
    }

    matriz_t train, test;
    if (!leer(carpeta + "/train.bin", train) || !leer(carpeta + "/test.bin", test)) {
        printf("No pude leer train.bin / test.bin en %s\n", carpeta.c_str());
        return 1;
    }
    string distancia = "euclidean";
    ifstream(carpeta + "/metric.txt") >> distancia;
    if (n == 0 || n > size_t(train.filas))
        n = train.filas;
    size_t d = train.cols;

    index_dense_t index;
    auto inicio = chrono::steady_clock::now();
    if (!archivo_indice.empty() && existe(archivo_indice)) {
        try {
            index = index_dense_t::make(archivo_indice.c_str());
        } catch (exception const& e) {
            printf("No pude cargar %s: %s\n", archivo_indice.c_str(), e.what());
        }
        if (!index || index.dimensions() != d) {
            printf("El archivo %s no sirve: es de la otra version de USearch o de otro dataset.\n"
                        "Borralo o usa otro nombre en indice=...\n",
                        archivo_indice.c_str());
            return 1;
        }
        n = index.size();
        printf("Indice cargado de %s: %zu vectores\n", archivo_indice.c_str(), index.size());
    } else {
        metric_kind_t tipo = distancia == "angular" ? metric_kind_t::cos_k : metric_kind_t::l2sq_k;
        metric_punned_t metrica(d, tipo, scalar_kind_t::f32_k);
        index = index_dense_t::make(metrica, index_dense_config_t(32, 128, ef));
        size_t hilos = thread::hardware_concurrency();
        if (hilos == 0)
            hilos = 1;
        index.reserve(index_limits_t(n, hilos));
        printf("Armando el indice con %zu vectores de %zu dimensiones (distancia %s)...\n", n, d,
                    distancia.c_str());

        vector<thread> trabajadores;
        for (size_t t = 0; t < hilos; t++)
            trabajadores.emplace_back([&, t]() {
                for (size_t i = t; i < n; i += hilos)
                    index.add(i, train.fila(i), t);
            });
        for (auto& h : trabajadores)
            h.join();
        { auto r = index.search(test.fila(0), 1); }

        if (!archivo_indice.empty()) {
            index.save(archivo_indice.c_str());
            printf("Indice guardado en %s\n", archivo_indice.c_str());
        }
    }
    double segundos = chrono::duration<double>(chrono::steady_clock::now() - inicio).count();
    index.change_expansion_search(ef);
    printf("Listo en %.1f s | size() = %zu, memory_usage() = %.1f MB\n\n", segundos, index.size(),
                index.memory_usage() / 1e6);
    printf("Escribe: test <i> | train <i> | k <numero> | ef <numero> | salir\n");
    printf("(test tiene %d consultas; train tiene %zu vectores en el indice)\n", test.filas, n);

    string linea;
    while (true) {
        printf("\n> ");
        fflush(stdout);
        if (!getline(cin, linea))
            break;
        istringstream partes(linea);
        string orden;
        size_t valor = 0;
        partes >> orden;
        if (orden.empty())
            continue;
        if (orden == "salir")
            break;
        if (!(partes >> valor)) {
            printf("Escribe una orden y un numero. Ejemplo: test 5\n");
            continue;
        }

        if (orden == "k") {
            k = valor;
            printf("k = %zu\n", k);
            continue;
        }
        if (orden == "ef") {
            index.change_expansion_search(valor);
            printf("expansion_search() = %zu\n", index.expansion_search());
            continue;
        }

        float const* punto = nullptr;
        if (orden == "test" && valor < size_t(test.filas))
            punto = test.fila(valor);
        else if (orden == "train" && valor < n)
            punto = train.fila(valor);
        if (!punto) {
            printf("No existe ese punto. Usa test 0..%d o train 0..%zu\n", test.filas - 1, n - 1);
            continue;
        }

        auto t0 = chrono::steady_clock::now();
        auto aprox = index.search(punto, k);
        double ms_aprox = chrono::duration<double, milli>(chrono::steady_clock::now() - t0).count();
        t0 = chrono::steady_clock::now();
        auto exacta = index.search(punto, k, index_dense_t::any_thread(), true);
        auto mostrar = [](float x) { return x < 0 && x > -1e-4f ? 0.0f : x; };
        double ms_exacta = chrono::duration<double, milli>(chrono::steady_clock::now() - t0).count();

        printf("\n  #   USearch (ef=%zu)             exacto                 \n", index.expansion_search());
        printf("      clave     distancia         clave     distancia\n");
        size_t aciertos = 0;
        for (size_t i = 0; i < k; i++) {
            bool correcto = false;
            if (i < aprox.size())
                for (size_t j = 0; j < exacta.size(); j++)
                    if (aprox[i].member.key == exacta[j].member.key)
                        correcto = true;
            if (correcto)
                aciertos++;
            printf("  %-3zu ", i + 1);
            if (i < aprox.size())
                printf("%-9llu %-10.4f %s   ", (unsigned long long)aprox[i].member.key, mostrar(aprox[i].distance),
                            correcto ? "OK " : "-- ");
            else
                printf("%-27s", "");
            if (i < exacta.size())
                printf("%-9llu %-10.4f", (unsigned long long)exacta[i].member.key,
                            mostrar(exacta[i].distance));
            printf("\n");
        }
        printf("\n  recall@%zu = %zu/%zu | tiempo USearch %.3f ms, exacta %.3f ms\n", k, aciertos, k, ms_aprox,
                    ms_exacta);
        printf("  (OK = ese vecino esta entre los %zu exactos; -- = no lo esta)\n", k);
    }
    return 0;
}
