#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <usearch/index_dense.hpp>

using namespace std;
using namespace unum::usearch;
using reloj_t = chrono::steady_clock;

static char const* const kEstructura = "vamana";

template <typename T> struct matriz_t {
    int32_t filas = 0, cols = 0;
    vector<T> datos;
    T const* fila(size_t i) const { return datos.data() + i * size_t(cols); }
};

template <typename T> static bool cargar(string const& ruta, matriz_t<T>& m) {
    ifstream in(ruta, ios::binary);
    if (!in)
        return false;
    in.read(reinterpret_cast<char*>(&m.filas), 4);
    in.read(reinterpret_cast<char*>(&m.cols), 4);
    if (!in || m.filas <= 0 || m.cols <= 0)
        return false;
    m.datos.resize(size_t(m.filas) * size_t(m.cols));
    in.read(reinterpret_cast<char*>(m.datos.data()), streamsize(m.datos.size() * sizeof(T)));
    return bool(in);
}

static double segundos(reloj_t::time_point a, reloj_t::time_point b) {
    return chrono::duration<double>(b - a).count();
}

struct opciones_t {
    map<string, string> kv;
    string get(string const& k, string const& def) const {
        auto it = kv.find(k);
        return it == kv.end() ? def : it->second;
    }
    double num(string const& k, double def) const {
        auto it = kv.find(k);
        return it == kv.end() ? def : atof(it->second.c_str());
    }
    vector<double> lista(string const& k, string const& def) const {
        vector<double> out;
        stringstream ss(get(k, def));
        string item;
        while (getline(ss, item, ','))
            if (!item.empty())
                out.push_back(atof(item.c_str()));
        return out;
    }
};

template <typename fn_at> static void en_paralelo(size_t n, size_t hilos, fn_at&& fn) {
    atomic<size_t> siguiente(0);
    auto trabajador = [&](size_t t) {
        for (;;) {
            size_t i = siguiente.fetch_add(1);
            if (i >= n)
                break;
            fn(t, i);
        }
    };
    vector<thread> pool;
    for (size_t t = 1; t < hilos; ++t)
        pool.emplace_back(trabajador, t);
    trabajador(0);
    for (auto& th : pool)
        th.join();
}

struct fila_csv_t {
    string tag, busqueda, parametro;
    double valor = 0, recall = 0, qps = 0, dist_q = 0, saltos_q = 0, build_s = 0, build_dist = 0, mem_mb = 0;
    size_t k = 10;
};

static void escribir_csv(string const& ruta, fila_csv_t const& f) {
    bool nuevo = !ifstream(ruta).good();
    ofstream out(ruta, ios::app);
    if (nuevo)
        out << "estructura,tag,busqueda,parametro,valor,recall,qps,dist_por_consulta,saltos_por_consulta,"
               "construccion_s,construccion_distancias,memoria_mb,k\n";
    out << kEstructura << ',' << f.tag << ',' << f.busqueda << ',' << f.parametro << ',' << f.valor << ','
        << f.recall << ',' << f.qps << ',' << f.dist_q << ',' << f.saltos_q << ',' << f.build_s << ','
        << f.build_dist << ',' << f.mem_mb << ',' << f.k << '\n';
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Uso: %s <carpeta_dataset> [clave=valor ...]\n", argv[0]);
        return 1;
    }
    string const dir = argv[1];
    opciones_t op;
    for (int i = 2; i < argc; ++i) {
        string a = argv[i];
        auto eq = a.find('=');
        if (eq != string::npos)
            op.kv[a.substr(0, eq)] = a.substr(eq + 1);
    }
    size_t const k = size_t(op.num("k", 10));
    size_t hilos = size_t(op.num("threads", 0));
    if (!hilos)
        hilos = (max)(1u, thread::hardware_concurrency());
    string const csv = op.get("csv", string("resultados_") + kEstructura + ".csv");

    matriz_t<float> train, test;
    matriz_t<int32_t> gt;
    if (!cargar(dir + "/train.bin", train) || !cargar(dir + "/test.bin", test) || !cargar(dir + "/neighbors.bin", gt)) {
        fprintf(stderr, "No pude leer train.bin / test.bin / neighbors.bin en '%s'\n", dir.c_str());
        return 1;
    }
    string distancia = "euclidean";
    {
        ifstream in(dir + "/metric.txt");
        if (in)
            in >> distancia;
    }
    metric_kind_t const tipo = distancia == "angular" ? metric_kind_t::cos_k : metric_kind_t::l2sq_k;
    size_t const dims = size_t(train.cols);
    size_t n = size_t(op.num("n", 0));
    if (!n || n > size_t(train.filas))
        n = size_t(train.filas);
    size_t nq = size_t(op.num("q", 0));
    if (!nq || nq > size_t(test.filas))
        nq = size_t(test.filas);
    metric_punned_t metrica(dims, tipo, scalar_kind_t::f32_k);

    vector<int32_t> verdad(nq * k);
    if (n == size_t(train.filas)) {
        if (k > size_t(gt.cols)) {
            fprintf(stderr, "k=%zu mayor que el ground truth disponible (%d)\n", k, gt.cols);
            return 1;
        }
        for (size_t q = 0; q != nq; ++q)
            copy(gt.fila(q), gt.fila(q) + k, verdad.begin() + q * k);
    } else {
        printf("Recalculando ground truth exacto para %zu vectores...\n", n);
        en_paralelo(nq, hilos, [&](size_t, size_t q) {
            vector<pair<float, int32_t>> d(n);
            byte_t const* vq = reinterpret_cast<byte_t const*>(test.fila(q));
            for (size_t i = 0; i != n; ++i)
                d[i] = {metrica(vq, reinterpret_cast<byte_t const*>(train.fila(i))), int32_t(i)};
            partial_sort(d.begin(), d.begin() + k, d.end());
            for (size_t j = 0; j != k; ++j)
                verdad[q * k + j] = d[j].second;
        });
    }

    size_t const c = size_t(op.num("c", 32));
    size_t const efc = size_t(op.num("efc", 128));
    index_dense_config_t config(c, efc, 64);
    index_limits_t limites(n, hilos);

    bool const mejoras = op.num("mejoras", 1) != 0;
    vamana_config_t vcfg = default_vamana_dense_config();
    vcfg.alpha = float(op.num("alpha", 1.1));
    vcfg.adaptive_alpha = mejoras && op.num("aalpha", 1) != 0;
    vcfg.alpha_min = float(op.num("amin", 1.0));
    vcfg.alpha_max = float(op.num("amax", 1.6));
    vcfg.alpha_step = float(op.num("astep", 0.05));
    vcfg.alpha_fill = float(op.num("afill", 0.75));
    vcfg.lazy_pruning = mejoras && op.num("lazy", 1) != 0;
    vcfg.cached_pruning = mejoras && op.num("cache", 1) != 0;
    vcfg.slack = float(op.num("slack", 1.3));
    bool const mejora_a = mejoras && op.num("adaptive", 1) != 0;
    auto creado = index_dense_t::make(metrica, config, default_free_value<index_dense_t::vector_key_t>(), limites, vcfg);
    if (!creado) {
        fprintf(stderr, "No se pudo crear el índice: %s\n", creado.error.release());
        return 1;
    }
    index_dense_t index = move(creado.index);

    printf("USearch con %s | %zu vectores x %zu dims, %zu consultas, distancia=%s, k=%zu, hilos=%zu\n",
                "VAMANA",
                n, dims, nq, distancia.c_str(), k, hilos);
    printf("Vamana: R=%zu L_construccion=%zu alpha=%.2f | A=%d B=%d C(lazy=%d,cache=%d)\n",
                index.config().connectivity_base, efc, vcfg.alpha, int(mejora_a), int(vcfg.adaptive_alpha),
                int(vcfg.lazy_pruning), int(vcfg.cached_pruning));

    atomic<uint64_t> dist_construccion(0);
    auto t0 = reloj_t::now();
    en_paralelo(n, hilos, [&](size_t t, size_t i) {
        auto r = index.add(static_cast<index_dense_t::vector_key_t>(i), train.fila(i), t);
        if (!r) {
            fprintf(stderr, "Error al insertar %zu: %s\n", i, r.error.release());
            exit(1);
        }
        dist_construccion += r.computed_distances + r.computed_distances_in_refines +
                             r.computed_distances_in_reverse_refines;
    });
    auto const& stats = index.build();
    dist_construccion += stats.computed_distances;
    auto t1 = reloj_t::now();

    fila_csv_t base;
    base.tag = op.get("tag", kEstructura);
    base.k = k;
    base.build_s = segundos(t0, t1);
    base.build_dist = double(dist_construccion.load());
    base.mem_mb = double(index.memory_usage()) / (1 << 20);
    printf("Construccion: %.2f s, %.3g distancias, memoria %.0f MB\n", base.build_s, base.build_dist,
                base.mem_mb);
    printf("  RobustPrune: %.3g llamadas | grado medio %.1f (max %zu) | alfa medio %.3f [%.2f, %.2f]\n",
                double(stats.prune_calls), stats.mean_degree, stats.max_degree, stats.mean_alpha, stats.min_alpha,
                stats.max_alpha);

    vector<index_dense_t::vector_key_t> claves(k);
    auto medir = [&](char const* busqueda, char const* parametro, double valor) {
        size_t aciertos = 0, dist = 0, saltos = 0;
        auto a = reloj_t::now();
        for (size_t q = 0; q != nq; ++q) {
            auto r = index.search(test.fila(q), k, 0);
            size_t m = r.dump_to(claves.data(), k);
            for (size_t i = 0; i != m; ++i)
                for (size_t j = 0; j != k; ++j)
                    if (int64_t(claves[i]) == int64_t(verdad[q * k + j])) {
                        ++aciertos;
                        break;
                    }
            dist += r.computed_distances;
            saltos += r.visited_members;
        }
        auto b = reloj_t::now();
        fila_csv_t f = base;
        f.busqueda = busqueda;
        f.parametro = parametro;
        f.valor = valor;
        f.recall = double(aciertos) / double(nq * k);
        f.qps = double(nq) / segundos(a, b);
        f.dist_q = double(dist) / double(nq);
        f.saltos_q = double(saltos) / double(nq);
        printf("%-7s %-10s %-5s %6g  recall@%zu=%.4f  QPS=%9.0f  dist/q=%8.0f  saltos/q=%7.1f\n", kEstructura,
                    busqueda, parametro, valor, k, f.recall, f.qps, f.dist_q, f.saltos_q);
        fflush(stdout);
        escribir_csv(csv, f);
    };

    for (double ef : op.lista("ef", "10,16,24,32,48,64,96,128,192,256")) {
        if (size_t(ef) < k)
            continue;
        index.change_expansion_search(size_t(ef));
        medir("estandar", "ef", ef);
    }
    if (mejora_a)
        for (double g : op.lista("gamma", "0,0.02,0.04,0.06,0.08,0.1,0.12")) {
            index.change_adaptive_search(true, float(g));
            medir("adaptativa", "gamma", g);
        }
    index.change_adaptive_search(false);
    printf("Resultados agregados a %s\n", csv.c_str());
    return 0;
}
