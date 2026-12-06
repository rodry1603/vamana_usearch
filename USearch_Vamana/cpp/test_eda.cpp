#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <usearch/index_dense.hpp>

using namespace std;
using namespace unum::usearch;

static int pruebas = 0;
static int fallos = 0;

static void revisar(bool ok, char const* nombre) {
    pruebas++;
    if (ok) {
        printf("  [OK]    %s\n", nombre);
    } else {
        printf("  [FALLO] %s\n", nombre);
        fallos++;
    }
}

int main() {
    printf("Probando USearch compilado con VAMANA + mejoras\n\n");

    size_t n = 5000;
    size_t d = 32;
    size_t k = 10;
    size_t hilos = 4;
    mt19937 aleatorio(7);
    normal_distribution<float> normal(0.0f, 1.0f);
    vector<float> datos((n + 100) * d);
    for (size_t i = 0; i < datos.size(); i++)
        datos[i] = normal(aleatorio);

    metric_punned_t metrica(d, metric_kind_t::l2sq_k, scalar_kind_t::f32_k);
    index_dense_config_t config(16, 128, 64);
    auto creado = index_dense_t::make(metrica, config);
    revisar((bool)creado, "make(): crear el indice");
    if (!creado) {
        printf("No se pudo crear el indice: %s\n", creado.error.release());
        return 1;
    }
    index_dense_t index = move(creado.index);
    revisar(index.dimensions() == d, "dimensions()");

    index.reserve(index_limits_t(n + 100, hilos));
    revisar(index.capacity() >= n + 100, "reserve() / capacity()");

    vector<thread> trabajadores;
    vector<int> errores_add(hilos, 0);
    for (size_t h = 0; h < hilos; h++) {
        trabajadores.push_back(thread([&, h]() {
            for (size_t i = h; i < n; i += hilos) {
                auto r = index.add(i, &datos[i * d], h);
                if (!r) {
                    errores_add[h]++;
                    r.error.release();
                }
            }
        }));
    }
    for (size_t h = 0; h < trabajadores.size(); h++)
        trabajadores[h].join();
    trabajadores.clear();
    int total_errores = 0;
    for (size_t h = 0; h < hilos; h++)
        total_errores += errores_add[h];
    revisar(total_errores == 0 && index.size() == n, "add() desde 4 hilos y size()");

    {
        auto r = index.add(10, &datos[0]);
        bool fallo = !r;
        r.error.release();
        revisar(fallo, "add() rechaza una clave repetida");
    }

    revisar(index.contains(123) && !index.contains(999999), "contains()");
    revisar(index.count(123) == 1 && index.count(999999) == 0, "count()");

    {
        vector<float> copia(d);
        size_t encontrados = index.get(77, copia.data());
        bool igual = encontrados == 1;
        for (size_t j = 0; j < d; j++)
            if (copia[j] != datos[77 * d + j])
                igual = false;
        revisar(igual, "get(): recupera el vector guardado");
    }

    {
        auto r = index.search(&datos[42 * d], 1, index_dense_t::any_thread(), true);
        revisar(r.size() == 1 && r[0].member.key == 42, "search() exacta");
    }

    size_t consultas = 200;
    vector<vector<default_key_t>> exactos(consultas);
    for (size_t q = 0; q < consultas; q++) {
        auto r = index.search(&datos[(n + q % 100) * d], k, index_dense_t::any_thread(), true);
        for (size_t i = 0; i < r.size(); i++)
            exactos[q].push_back(r[i].member.key);
    }
    auto medir_recall = [&]() {
        size_t aciertos = 0;
        for (size_t q = 0; q < consultas; q++) {
            auto r = index.search(&datos[(n + q % 100) * d], k);
            for (size_t i = 0; i < r.size(); i++)
                for (size_t j = 0; j < exactos[q].size(); j++)
                    if (r[i].member.key == exactos[q][j])
                        aciertos++;
        }
        return (double)aciertos / (consultas * k);
    };
    index.change_expansion_search(16);
    double recall_bajo = medir_recall();
    index.change_expansion_search(128);
    double recall_alto = medir_recall();
    printf("          (recall@10 con expansion_search=16: %.3f, con 128: %.3f)\n", recall_bajo, recall_alto);
    revisar(recall_alto >= 0.9, "search() aproximada: recall@10 >= 0.9");
    revisar(recall_alto >= recall_bajo, "change_expansion_search(): mas expansion, igual o mas recall");

    {
        auto r = index.search(&datos[5 * d], k);
        bool ok = r.size() == k;
        for (size_t i = 1; i < r.size(); i++) {
            if (r[i - 1].distance > r[i].distance)
                ok = false;
            if (r[i - 1].member.key == r[i].member.key)
                ok = false;
        }
        revisar(ok, "search(): k resultados ordenados por distancia");
    }

    {
        auto r = index.search(&datos[5 * d], k);
        vector<default_key_t> claves(k);
        vector<float> distancias(k);
        size_t copiados = r.dump_to(claves.data(), distancias.data(), k);
        revisar(copiados == k && claves[0] == 5, "dump_to(): copia claves y distancias");
    }

    {
        vector<default_key_t> uno(consultas);
        for (size_t q = 0; q < consultas; q++)
            uno[q] = index.search(&datos[q * d], 1)[0].member.key;
        vector<default_key_t> varios(consultas);
        for (size_t h = 0; h < hilos; h++) {
            trabajadores.push_back(thread([&, h]() {
                for (size_t q = h; q < consultas; q += hilos)
                    varios[q] = index.search(&datos[q * d], 1, h)[0].member.key;
            }));
        }
        for (size_t h = 0; h < trabajadores.size(); h++)
            trabajadores[h].join();
        trabajadores.clear();
        revisar(uno == varios, "search() desde 4 hilos");
    }

    {
        auto r = index.add(n, &datos[n * d]);
        bool ok = (bool)r;
        r.error.release();
        auto b = index.search(&datos[n * d], 1);
        revisar(ok && b.size() == 1 && b[0].member.key == n && index.size() == n + 1,
                "add() despues de buscar (insercion incremental)");
    }

    {
        size_t antes = index.size();
        auto r = index.remove(42);
        bool ok = r.completed == 1 && !index.contains(42) && index.size() == antes - 1;
        auto b = index.search(&datos[42 * d], 5);
        for (size_t i = 0; i < b.size(); i++)
            if (b[i].member.key == 42)
                ok = false;
        revisar(ok, "remove(): no aparece en busquedas y size() baja");
    }

    revisar(index.memory_usage() > n * d * sizeof(float), "memory_usage()");

    {
        char const* ruta = "test_eda_indice.bin";
        auto guardado = index.save(ruta);
        bool ok = (bool)guardado;
        guardado.error.release();
        revisar(ok, "save()");

        auto cargado = index_dense_t::make(ruta);
        ok = (bool)cargado;
        if (ok) {
            index_dense_t otro = move(cargado.index);
            otro.change_expansion_search(128);
            ok = otro.size() == index.size() && otro.contains(7) && !otro.contains(42);
            for (size_t q = 0; q < 50 && ok; q++) {
                auto a = index.search(&datos[q * d], 5);
                auto b = otro.search(&datos[q * d], 5);
                if (a.size() != b.size())
                    ok = false;
                for (size_t i = 0; i < a.size() && ok; i++)
                    if (a[i].member.key != b[i].member.key)
                        ok = false;
            }
        } else {
            cargado.error.release();
        }
        revisar(ok, "make(ruta) / load(): mismo indice despues de cargar");
        remove(ruta);
    }

    printf("\n%d de %d pruebas pasaron", pruebas - fallos, pruebas);
    printf(fallos == 0 ? "\n" : "  (%d fallaron)\n", fallos);
    return fallos == 0 ? 0 : 1;
}
