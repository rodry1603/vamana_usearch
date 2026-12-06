#pragma once

#include <usearch/index_plugins.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <queue>
#include <random>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace unum {
namespace usearch {

using namespace std;

struct vamana_config_t {
    size_t degree = 64;
    size_t build_list = 100;
    float alpha = 1.1f;
    size_t threads = 0;
    uint64_t seed = 42;
    size_t init_degree = 0;

    bool adaptive_alpha = false;
    float alpha_min = 1.0f;
    float alpha_max = 1.6f;
    float alpha_step = 0.05f;
    float alpha_fill = 0.75f;

    bool lazy_pruning = false;
    float slack = 1.3f;
    bool cached_pruning = false;
};

struct vamana_search_params_t {
    size_t list_size = 64;
    bool adaptive = false;
    float gamma = 0.1f;
    size_t max_expansions = 0;
};

struct vamana_search_result_t {
    vector<uint64_t> keys;
    vector<float> distances;
    size_t computed_distances = 0;
    size_t expansions = 0;

    size_t size() const { return keys.size(); }
};

struct vamana_build_stats_t {
    double seconds = 0;
    uint64_t computed_distances = 0;
    uint64_t search_distances = 0;
    uint64_t prune_distances = 0;
    uint64_t prune_calls = 0;
    double mean_degree = 0;
    size_t max_degree = 0;
    double mean_alpha = 0;
    float min_alpha = 0;
    float max_alpha = 0;
};

class index_vamana_t {
  public:
    typedef uint64_t key_t;
    typedef uint32_t slot_t;

  private:

    struct candidato_t {
        float distancia;
        slot_t nodo;
        bool expandido;
    };

    struct par_t {
        float distancia;
        slot_t nodo;
    };

    static bool menor_distancia(par_t const& a, par_t const& b) {
        if (a.distancia != b.distancia)
            return a.distancia < b.distancia;
        return a.nodo < b.nodo;
    }

    struct contador_t {
        uint64_t distancias_busqueda = 0;
        uint64_t distancias_poda = 0;
        uint64_t llamadas_poda = 0;
    };

    metric_punned_t metrica_;
    vamana_config_t config_;
    size_t bytes_vector_ = 0;
    size_t tam_ = 0;
    size_t cantidad_borrados_ = 0;
    bool construido_ = false;
    slot_t entrada_ = 0;

    vector<float> vectores_;
    vector<key_t> claves_;
    unordered_map<key_t, slot_t> posicion_;
    vector<vector<slot_t>> vecinos_;
    vector<bool> borrado_;
    vector<float> alfa_nodo_;
    mutable vector<mutex> candados_;

    atomic<uint64_t> total_distancias_busqueda_{0};
    atomic<uint64_t> total_distancias_poda_{0};
    atomic<uint64_t> total_llamadas_poda_{0};
    vamana_build_stats_t stats_;

  public:
    index_vamana_t() {}
    index_vamana_t(metric_punned_t metrica, vamana_config_t config = vamana_config_t()) { iniciar(metrica, config); }

    index_vamana_t(index_vamana_t const&) = delete;
    index_vamana_t& operator=(index_vamana_t const&) = delete;

    size_t size() const { return tam_ - cantidad_borrados_; }
    size_t used_slots() const { return tam_; }
    size_t capacity() const { return candados_.size(); }
    size_t dimensions() const { return metrica_.dimensions(); }
    size_t degree() const { return config_.degree; }
    bool built() const { return construido_; }
    vamana_config_t const& config() const { return config_; }
    vamana_build_stats_t const& build_stats() const { return stats_; }
    metric_punned_t const& metric() const { return metrica_; }
    key_t entry_key() const { return tam_ > 0 ? claves_[entrada_] : 0; }

    bool contains(key_t clave) const {
        auto it = posicion_.find(clave);
        if (it == posicion_.end())
            return false;
        return !borrado_[it->second];
    }

    bool get(key_t clave, float* salida) const {
        auto it = posicion_.find(clave);
        if (it == posicion_.end() || borrado_[it->second])
            return false;
        float const* v = vector_de(it->second);
        for (size_t j = 0; j < dimensions(); j++)
            salida[j] = v[j];
        return true;
    }

    size_t memory_usage() const {
        size_t bytes = vectores_.size() * sizeof(float) + claves_.size() * sizeof(key_t);
        for (size_t i = 0; i < vecinos_.size(); i++)
            bytes += vecinos_[i].capacity() * sizeof(slot_t) + sizeof(vector<slot_t>);
        bytes += alfa_nodo_.size() * sizeof(float) + borrado_.size() / 8;
        return bytes;
    }

    vector<key_t> neighbors(key_t clave) const {
        vector<key_t> resultado;
        auto it = posicion_.find(clave);
        if (it == posicion_.end())
            return resultado;
        vector<slot_t> const& lista = vecinos_[it->second];
        for (size_t i = 0; i < lista.size(); i++)
            resultado.push_back(claves_[lista[i]]);
        return resultado;
    }

    void change_config(vamana_config_t config) {
        if (construido_)
            throw logic_error("la configuracion solo se puede cambiar antes de build()");
        iniciar(metrica_, config);
    }

    void reserve(size_t n) {
        if (n <= capacity())
            return;
        vectores_.resize(n * dimensions());
        claves_.resize(n);
        vecinos_.resize(n);
        borrado_.resize(n, false);
        alfa_nodo_.resize(n, 0.0f);
        candados_ = vector<mutex>(n);
    }

    bool add(key_t clave, float const* vector) {
        if (contains(clave))
            return false;
        if (tam_ == capacity()) {
            size_t nueva = capacity() * 2;
            if (nueva < 16)
                nueva = 16;
            reserve(nueva);
        }

        slot_t nodo = (slot_t)tam_;
        float* destino = vector_de(nodo);
        for (size_t j = 0; j < dimensions(); j++)
            destino[j] = vector[j];
        claves_[nodo] = clave;
        posicion_[clave] = nodo;
        vecinos_[nodo].clear();
        borrado_[nodo] = false;
        tam_++;

        if (construido_)
            insertar(nodo, 1);
        return true;
    }

    bool remove(key_t clave) {
        auto it = posicion_.find(clave);
        if (it == posicion_.end() || borrado_[it->second])
            return false;
        borrado_[it->second] = true;
        cantidad_borrados_++;
        return true;
    }

    vamana_build_stats_t const& build() {
        auto inicio = chrono::steady_clock::now();
        size_t n = tam_;
        total_distancias_busqueda_ = 0;
        total_distancias_poda_ = 0;
        total_llamadas_poda_ = 0;
        stats_ = vamana_build_stats_t();
        construido_ = false;
        if (n == 0)
            return stats_;

        entrada_ = calcular_entrada();
        grafo_aleatorio();

        vector<slot_t> orden(n);
        for (size_t i = 0; i < n; i++)
            orden[i] = (slot_t)i;

        for (int pasada = 0; pasada < 2; pasada++) {
            mt19937_64 aleatorio(config_.seed + 1000003ull * (pasada + 1));
            shuffle(orden.begin(), orden.end(), aleatorio);

            en_paralelo(n, [&](size_t i) { insertar(orden[i], pasada); });

            if (config_.lazy_pruning) {
                en_paralelo(n, [&](size_t i) {
                    if (vecinos_[i].size() > config_.degree) {
                        contador_t contador;
                        repodar((slot_t)i, pasada, false, 0, contador);
                        sumar_al_total(contador);
                    }
                });
            }
        }
        construido_ = true;

        auto fin = chrono::steady_clock::now();
        stats_.seconds = chrono::duration<double>(fin - inicio).count();
        stats_.search_distances = total_distancias_busqueda_;
        stats_.prune_distances = total_distancias_poda_;
        stats_.prune_calls = total_llamadas_poda_;
        stats_.computed_distances = stats_.search_distances + stats_.prune_distances;

        size_t aristas = 0;
        double suma_alfa = 0;
        stats_.min_alpha = alfa_nodo_[0];
        stats_.max_alpha = alfa_nodo_[0];
        for (size_t i = 0; i < n; i++) {
            aristas += vecinos_[i].size();
            if (vecinos_[i].size() > stats_.max_degree)
                stats_.max_degree = vecinos_[i].size();
            suma_alfa += alfa_nodo_[i];
            stats_.min_alpha = min(stats_.min_alpha, alfa_nodo_[i]);
            stats_.max_alpha = max(stats_.max_alpha, alfa_nodo_[i]);
        }
        stats_.mean_degree = (double)aristas / n;
        stats_.mean_alpha = suma_alfa / n;
        return stats_;
    }

    vamana_search_result_t search(float const* consulta, size_t k,
                                  vamana_search_params_t params = vamana_search_params_t()) const {
        vamana_search_result_t resultado;
        if (!construido_ || tam_ == 0 || k == 0)
            return resultado;

        contador_t contador;
        if (params.adaptive)
            busqueda_adaptativa(consulta, k, params, contador, resultado);
        else
            busqueda_normal(consulta, k, params.list_size, contador, resultado);
        resultado.computed_distances = (size_t)contador.distancias_busqueda;
        return resultado;
    }

    vamana_search_result_t search_exact(float const* consulta, size_t k) const {
        vamana_search_result_t resultado;
        vector<par_t> todos;
        for (size_t i = 0; i < tam_; i++) {
            if (!borrado_[i])
                todos.push_back({distancia(consulta, (slot_t)i), (slot_t)i});
        }
        if (k > todos.size())
            k = todos.size();
        partial_sort(todos.begin(), todos.begin() + k, todos.end(), menor_distancia);
        for (size_t i = 0; i < k; i++) {
            resultado.keys.push_back(claves_[todos[i].nodo]);
            resultado.distances.push_back(todos[i].distancia);
        }
        resultado.computed_distances = todos.size();
        return resultado;
    }

    bool save(char const* ruta) const {
        FILE* f = fopen(ruta, "wb");
        if (f == nullptr)
            return false;

        uint64_t datos[7];
        datos[0] = tam_;
        datos[1] = metrica_.dimensions();
        datos[2] = (uint64_t)metrica_.metric_kind();
        datos[3] = (uint64_t)metrica_.scalar_kind();
        datos[4] = config_.degree;
        datos[5] = entrada_;
        datos[6] = construido_ ? 1 : 0;
        fwrite("VAMANA03", 1, 8, f);
        fwrite(datos, sizeof(datos), 1, f);
        fwrite(&config_, sizeof(config_), 1, f);

        for (size_t i = 0; i < tam_; i++) {
            uint8_t b = borrado_[i] ? 1 : 0;
            uint32_t cantidad = (uint32_t)vecinos_[i].size();
            fwrite(&claves_[i], sizeof(key_t), 1, f);
            fwrite(&b, 1, 1, f);
            fwrite(&alfa_nodo_[i], sizeof(float), 1, f);
            fwrite(vector_de((slot_t)i), sizeof(float), dimensions(), f);
            fwrite(&cantidad, sizeof(cantidad), 1, f);
            if (cantidad > 0)
                fwrite(vecinos_[i].data(), sizeof(slot_t), cantidad, f);
        }
        bool ok = ferror(f) == 0;
        fclose(f);
        return ok;
    }

    bool load(char const* ruta) {
        FILE* f = fopen(ruta, "rb");
        if (f == nullptr)
            return false;

        char marca[8];
        uint64_t datos[7];
        vamana_config_t config;
        bool ok = fread(marca, 1, 8, f) == 8 && memcmp(marca, "VAMANA03", 8) == 0;
        ok = ok && fread(datos, sizeof(datos), 1, f) == 1;
        ok = ok && fread(&config, sizeof(config), 1, f) == 1;
        if (!ok) {
            fclose(f);
            return false;
        }

        size_t n = datos[0];
        metric_punned_t metrica(datos[1], (metric_kind_t)datos[2], (scalar_kind_t)datos[3]);
        vaciar();
        iniciar(metrica, config);
        reserve(n);
        tam_ = n;
        entrada_ = (slot_t)datos[5];

        for (size_t i = 0; ok && i < n; i++) {
            uint8_t b = 0;
            uint32_t cantidad = 0;
            ok = ok && fread(&claves_[i], sizeof(key_t), 1, f) == 1;
            ok = ok && fread(&b, 1, 1, f) == 1;
            ok = ok && fread(&alfa_nodo_[i], sizeof(float), 1, f) == 1;
            ok = ok && fread(vector_de((slot_t)i), sizeof(float), dimensions(), f) == dimensions();
            ok = ok && fread(&cantidad, sizeof(cantidad), 1, f) == 1;
            if (!ok)
                break;
            borrado_[i] = b == 1;
            if (borrado_[i])
                cantidad_borrados_++;
            vecinos_[i].resize(cantidad);
            if (cantidad > 0)
                ok = fread(vecinos_[i].data(), sizeof(slot_t), cantidad, f) == cantidad;
            posicion_[claves_[i]] = (slot_t)i;
        }
        fclose(f);
        construido_ = ok && datos[6] == 1;
        return ok;
    }

  private:

    void iniciar(metric_punned_t metrica, vamana_config_t config) {
        if (metrica.scalar_kind() != scalar_kind_t::f32_k)
            throw invalid_argument("Vamana: solo vectores f32");
        if (config.degree < 2 || config.build_list < 1)
            throw invalid_argument("Vamana: degree debe ser >= 2 y build_list >= 1");
        metrica_ = metrica;
        config_ = config;
        bytes_vector_ = metrica.bytes_per_vector();
    }

    void vaciar() {
        tam_ = 0;
        cantidad_borrados_ = 0;
        construido_ = false;
        entrada_ = 0;
        vectores_.clear();
        claves_.clear();
        posicion_.clear();
        vecinos_.clear();
        borrado_.clear();
        alfa_nodo_.clear();
        candados_.clear();
        stats_ = vamana_build_stats_t();
    }

    float* vector_de(slot_t nodo) { return &vectores_[(size_t)nodo * dimensions()]; }
    float const* vector_de(slot_t nodo) const { return &vectores_[(size_t)nodo * dimensions()]; }

    float distancia(float const* a, slot_t b) const { return metrica_((byte_t const*)a, (byte_t const*)vector_de(b)); }
    float distancia(slot_t a, slot_t b) const { return distancia(vector_de(a), b); }

    vector<slot_t> copiar_vecinos(slot_t nodo) const {
        lock_guard<mutex> candado(candados_[nodo]);
        return vecinos_[nodo];
    }

    void guardar_vecinos(slot_t nodo, vector<slot_t> const& lista, float alfa, bool guardar_alfa) {
        lock_guard<mutex> candado(candados_[nodo]);
        vecinos_[nodo] = lista;
        if (guardar_alfa)
            alfa_nodo_[nodo] = alfa;
    }

    float factor_alfa(float alfa) const {
        if (metrica_.metric_kind() == metric_kind_t::l2sq_k)
            return alfa * alfa;
        return alfa;
    }

    template <typename funcion_t> void en_paralelo(size_t n, funcion_t fn) {
        size_t hilos = config_.threads;
        if (hilos == 0)
            hilos = thread::hardware_concurrency();
        if (hilos == 0)
            hilos = 1;
        if (hilos > n)
            hilos = n;

        vector<thread> trabajadores;
        for (size_t h = 0; h < hilos; h++) {
            trabajadores.push_back(thread([&fn, h, hilos, n]() {
                for (size_t i = h; i < n; i += hilos)
                    fn(i);
            }));
        }
        for (size_t h = 0; h < trabajadores.size(); h++)
            trabajadores[h].join();
    }

    slot_t calcular_entrada() const {
        size_t d = dimensions();
        vector<double> suma(d, 0.0);
        for (size_t i = 0; i < tam_; i++) {
            float const* v = vector_de((slot_t)i);
            for (size_t j = 0; j < d; j++)
                suma[j] += v[j];
        }
        vector<float> centroide(d);
        for (size_t j = 0; j < d; j++)
            centroide[j] = (float)(suma[j] / tam_);

        slot_t mejor = 0;
        float mejor_distancia = numeric_limits<float>::max();
        for (size_t i = 0; i < tam_; i++) {
            float dist = distancia(centroide.data(), (slot_t)i);
            if (dist < mejor_distancia) {
                mejor_distancia = dist;
                mejor = (slot_t)i;
            }
        }
        return mejor;
    }

    void grafo_aleatorio() {
        size_t grado = config_.init_degree;
        if (grado == 0)
            grado = config_.degree / 2;
        if (grado > tam_ - 1)
            grado = tam_ - 1;

        mt19937_64 aleatorio(config_.seed);
        uniform_int_distribution<size_t> elegir(0, tam_ - 1);
        for (size_t i = 0; i < tam_; i++) {
            vector<slot_t>& lista = vecinos_[i];
            lista.clear();
            while (lista.size() < grado) {
                slot_t otro = (slot_t)elegir(aleatorio);
                if (otro != i && find(lista.begin(), lista.end(), otro) == lista.end())
                    lista.push_back(otro);
            }
            alfa_nodo_[i] = 1.0f;
        }
    }

    vector<candidato_t> busqueda_voraz(float const* q, size_t L, contador_t& contador,
                                            vector<par_t>& expandidos, size_t& saltos) const {
        if (L < 1)
            L = 1;
        vector<bool> visitado(tam_, false);
        vector<candidato_t> lista;
        expandidos.clear();
        saltos = 0;

        visitado[entrada_] = true;
        lista.push_back({distancia(q, entrada_), entrada_, false});
        contador.distancias_busqueda++;

        while (true) {

            size_t i = 0;
            while (i < lista.size() && lista[i].expandido)
                i++;
            if (i == lista.size())
                break;

            lista[i].expandido = true;
            slot_t actual = lista[i].nodo;
            expandidos.push_back({lista[i].distancia, actual});
            saltos++;

            vector<slot_t> vecinos = copiar_vecinos(actual);
            for (size_t j = 0; j < vecinos.size(); j++) {
                slot_t vecino = vecinos[j];
                if (vecino >= tam_ || visitado[vecino])
                    continue;
                visitado[vecino] = true;
                float dist = distancia(q, vecino);
                contador.distancias_busqueda++;

                if (lista.size() == L && dist >= lista.back().distancia)
                    continue;

                size_t pos = lista.size();
                while (pos > 0 && lista[pos - 1].distancia > dist)
                    pos--;
                candidato_t nuevo = {dist, vecino, false};
                lista.insert(lista.begin() + pos, nuevo);
                if (lista.size() > L)
                    lista.pop_back();
            }
        }
        return lista;
    }

    void busqueda_normal(float const* q, size_t k, size_t L, contador_t& contador,
                         vamana_search_result_t& resultado) const {
        if (L < k)
            L = k;
        vector<par_t> expandidos;
        size_t saltos = 0;
        vector<candidato_t> lista = busqueda_voraz(q, L, contador, expandidos, saltos);
        resultado.expansions = saltos;
        for (size_t i = 0; i < lista.size() && resultado.keys.size() < k; i++) {
            if (borrado_[lista[i].nodo])
                continue;
            resultado.keys.push_back(claves_[lista[i].nodo]);
            resultado.distances.push_back(lista[i].distancia);
        }
    }

    void busqueda_adaptativa(float const* q, size_t k, vamana_search_params_t const& params,
                             contador_t& contador, vamana_search_result_t& resultado) const {
        typedef pair<float, slot_t> elemento_t;
        priority_queue<elemento_t, vector<elemento_t>, greater<elemento_t>> por_visitar;
        priority_queue<elemento_t> mejores;
        vector<bool> visitado(tam_, false);

        float limite = factor_alfa(1.0f + params.gamma);
        size_t max_saltos = params.max_expansions;
        if (max_saltos == 0)
            max_saltos = tam_;

        visitado[entrada_] = true;
        float d0 = distancia(q, entrada_);
        contador.distancias_busqueda++;
        por_visitar.push(elemento_t(d0, entrada_));
        if (!borrado_[entrada_])
            mejores.push(elemento_t(d0, entrada_));

        size_t saltos = 0;
        while (!por_visitar.empty() && saltos < max_saltos) {
            elemento_t actual = por_visitar.top();

            if (mejores.size() == k && actual.first > limite * mejores.top().first)
                break;

            por_visitar.pop();
            saltos++;
            vector<slot_t> vecinos = copiar_vecinos(actual.second);
            for (size_t j = 0; j < vecinos.size(); j++) {
                slot_t vecino = vecinos[j];
                if (vecino >= tam_ || visitado[vecino])
                    continue;
                visitado[vecino] = true;
                float dist = distancia(q, vecino);
                contador.distancias_busqueda++;
                por_visitar.push(elemento_t(dist, vecino));

                if (borrado_[vecino])
                    continue;
                if (mejores.size() < k) {
                    mejores.push(elemento_t(dist, vecino));
                } else if (dist < mejores.top().first) {
                    mejores.pop();
                    mejores.push(elemento_t(dist, vecino));
                }
            }
        }
        resultado.expansions = saltos;

        vector<elemento_t> ordenados;
        while (!mejores.empty()) {
            ordenados.push_back(mejores.top());
            mejores.pop();
        }
        for (size_t i = ordenados.size(); i > 0; i--) {
            resultado.keys.push_back(claves_[ordenados[i - 1].second]);
            resultado.distances.push_back(ordenados[i - 1].first);
        }
    }

    float robust_prune(slot_t p, vector<par_t> candidatos, int pasada, contador_t& contador,
                       vector<slot_t>& elegidos) const {
        contador.llamadas_poda++;
        elegidos.clear();

        sort(candidatos.begin(), candidatos.end(), menor_distancia);
        vector<par_t> limpios;
        for (size_t i = 0; i < candidatos.size(); i++) {
            slot_t c = candidatos[i].nodo;
            if (c == p || borrado_[c])
                continue;
            if (!limpios.empty() && limpios.back().nodo == c)
                continue;
            limpios.push_back(candidatos[i]);
        }

        size_t R = config_.degree;

        if (pasada == 0 || !config_.adaptive_alpha) {
            float alfa = 1.0f;
            if (pasada == 1)
                alfa = config_.alpha;
            poda_simple(limpios, alfa, R, contador, elegidos);
            return alfa;
        }

        size_t meta = (size_t)ceil(config_.alpha_fill * R);
        if (meta > R)
            meta = R;

        if (config_.cached_pruning)
            return poda_incremental(limpios, R, meta, contador, elegidos);

        float alfa = config_.alpha_min;
        while (true) {
            poda_simple(limpios, alfa, R, contador, elegidos);
            if (elegidos.size() >= meta || alfa >= config_.alpha_max)
                break;
            alfa = min(config_.alpha_max, alfa + config_.alpha_step);
        }
        return alfa;
    }

    void poda_simple(vector<par_t> const& candidatos, float alfa, size_t R, contador_t& contador,
                     vector<slot_t>& elegidos) const {
        elegidos.clear();
        float f = factor_alfa(alfa);
        vector<bool> descartado(candidatos.size(), false);

        for (size_t i = 0; i < candidatos.size() && elegidos.size() < R; i++) {
            if (descartado[i])
                continue;
            elegidos.push_back(candidatos[i].nodo);

            for (size_t j = i + 1; j < candidatos.size(); j++) {
                if (descartado[j])
                    continue;
                float d_ij = distancia(candidatos[i].nodo, candidatos[j].nodo);
                contador.distancias_poda++;
                if (f * d_ij <= candidatos[j].distancia)
                    descartado[j] = true;
            }
        }
    }

    float poda_incremental(vector<par_t> const& candidatos, size_t R, size_t meta,
                           contador_t& contador, vector<slot_t>& elegidos) const {
        size_t m = candidatos.size();
        vector<float> factor(m, 0.0f);
        vector<bool> elegido(m, false);
        size_t cuantos = 0;

        float alfa = config_.alpha_min;
        while (true) {
            float f = factor_alfa(alfa);
            for (size_t i = 0; i < m && cuantos < R; i++) {
                if (elegido[i] || factor[i] >= f)
                    continue;
                elegido[i] = true;
                cuantos++;

                for (size_t j = i + 1; j < m; j++) {
                    if (elegido[j])
                        continue;
                    float d_ij = distancia(candidatos[i].nodo, candidatos[j].nodo);
                    contador.distancias_poda++;
                    float cociente = numeric_limits<float>::max();
                    if (d_ij > 0)
                        cociente = candidatos[j].distancia / d_ij;
                    if (cociente > factor[j])
                        factor[j] = cociente;
                }
            }
            if (cuantos >= meta || cuantos >= R || alfa >= config_.alpha_max)
                break;
            alfa = min(config_.alpha_max, alfa + config_.alpha_step);
        }

        elegidos.clear();
        for (size_t i = 0; i < m; i++)
            if (elegido[i])
                elegidos.push_back(candidatos[i].nodo);
        return alfa;
    }

    void insertar(slot_t p, int pasada) {
        contador_t contador;
        vector<par_t> candidatos;
        size_t saltos = 0;
        busqueda_voraz(vector_de(p), config_.build_list, contador, candidatos, saltos);

        vector<slot_t> actuales = copiar_vecinos(p);
        for (size_t i = 0; i < actuales.size(); i++) {
            candidatos.push_back({distancia(p, actuales[i]), actuales[i]});
            contador.distancias_poda++;
        }

        vector<slot_t> elegidos;
        float alfa = robust_prune(p, candidatos, pasada, contador, elegidos);
        guardar_vecinos(p, elegidos, alfa, true);

        for (size_t i = 0; i < elegidos.size(); i++)
            agregar_arista_inversa(elegidos[i], p, pasada, contador);

        sumar_al_total(contador);
    }

    void agregar_arista_inversa(slot_t j, slot_t p, int pasada, contador_t& contador) {
        size_t limite = config_.degree;
        if (config_.lazy_pruning && !construido_)
            limite = (size_t)ceil(config_.degree * max(1.0f, config_.slack));

        {
            lock_guard<mutex> candado(candados_[j]);
            vector<slot_t>& lista = vecinos_[j];
            if (find(lista.begin(), lista.end(), p) != lista.end())
                return;
            if (lista.size() < limite) {
                lista.push_back(p);
                return;
            }
        }

        repodar(j, pasada, true, p, contador);
    }

    void repodar(slot_t j, int pasada, bool agregar_extra, slot_t extra, contador_t& contador) {
        vector<slot_t> actuales = copiar_vecinos(j);
        if (agregar_extra)
            actuales.push_back(extra);

        vector<par_t> candidatos;
        for (size_t i = 0; i < actuales.size(); i++) {
            candidatos.push_back({distancia(j, actuales[i]), actuales[i]});
            contador.distancias_poda++;
        }

        vector<slot_t> elegidos;
        float alfa = robust_prune(j, candidatos, pasada, contador, elegidos);
        guardar_vecinos(j, elegidos, alfa, pasada == 1);
    }

    void sumar_al_total(contador_t const& contador) {
        total_distancias_busqueda_ += contador.distancias_busqueda;
        total_distancias_poda_ += contador.distancias_poda;
        total_llamadas_poda_ += contador.llamadas_poda;
    }
};

}
}
