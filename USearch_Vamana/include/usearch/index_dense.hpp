/**
 *  @file       index_dense.hpp
 *  @author     Ash Vardanian
 *  @brief      Single-header Vector Search engine for equi-dimensional dense vectors.
 *  @date       July 26, 2023
 */
#pragma once
#include "index.hpp"
#include <stdlib.h> // `aligned_alloc`

#include <usearch/index.hpp>
#include <usearch/index_plugins.hpp>

#include <usearch/index_vamana.hpp>

#include <memory>
#include <mutex>
#include <vector>

#if defined(USEARCH_DEFINED_CPP17)
#include <shared_mutex> // `std::shared_mutex`
#endif

namespace unum {
namespace usearch {

template <typename, typename> class index_dense_gt;

/**
 *  @brief  The "magic" sequence helps infer the type of the file.
 *          USearch indexes start with the "usearch" string.
 */
constexpr char const* default_magic() { return "usearch"; }

using index_dense_head_buffer_t = byte_t[64];

static_assert(sizeof(index_dense_head_buffer_t) == 64, "File header should be exactly 64 bytes");

/**
 *  @brief  Serialized binary representations of the USearch index start with metadata.
 *          Metadata is parsed into a `index_dense_head_t`, containing the USearch package version,
 *          and the properties of the index.
 *
 *  It uses: 13 bytes for file versioning, 22 bytes for structural information = 35 bytes.
 *  The following 24 bytes contain binary size of the graph, of the vectors, and the checksum,
 *  leaving 5 bytes at the end vacant.
 */
struct index_dense_head_t {

    // Versioning:
    using magic_t = char[7];
    using version_t = std::uint16_t;

    // Versioning: 7 + 2 * 3 = 13 bytes
    char const* magic;
    misaligned_ref_gt<version_t> version_major;
    misaligned_ref_gt<version_t> version_minor;
    misaligned_ref_gt<version_t> version_patch;

    // Structural: 4 * 3 = 12 bytes
    misaligned_ref_gt<metric_kind_t> kind_metric;
    misaligned_ref_gt<scalar_kind_t> kind_scalar;
    misaligned_ref_gt<scalar_kind_t> kind_key;
    misaligned_ref_gt<scalar_kind_t> kind_compressed_slot;

    // Population: 8 * 3 = 24 bytes
    misaligned_ref_gt<std::uint64_t> count_present;
    misaligned_ref_gt<std::uint64_t> count_deleted;
    misaligned_ref_gt<std::uint64_t> dimensions;
    misaligned_ref_gt<bool> multi;

    index_dense_head_t(byte_t* ptr) noexcept
        : magic((char const*)exchange(ptr, ptr + sizeof(magic_t))),         //
          version_major(exchange(ptr, ptr + sizeof(version_t))),            //
          version_minor(exchange(ptr, ptr + sizeof(version_t))),            //
          version_patch(exchange(ptr, ptr + sizeof(version_t))),            //
          kind_metric(exchange(ptr, ptr + sizeof(metric_kind_t))),          //
          kind_scalar(exchange(ptr, ptr + sizeof(scalar_kind_t))),          //
          kind_key(exchange(ptr, ptr + sizeof(scalar_kind_t))),             //
          kind_compressed_slot(exchange(ptr, ptr + sizeof(scalar_kind_t))), //
          count_present(exchange(ptr, ptr + sizeof(std::uint64_t))),        //
          count_deleted(exchange(ptr, ptr + sizeof(std::uint64_t))),        //
          dimensions(exchange(ptr, ptr + sizeof(std::uint64_t))),           //
          multi(exchange(ptr, ptr + sizeof(bool))) {}
};

struct index_dense_head_result_t {

    index_dense_head_buffer_t buffer;
    index_dense_head_t head;
    error_t error;

    explicit operator bool() const noexcept { return !error; }
    index_dense_head_result_t failed(error_t message) noexcept {
        error = std::move(message);
        return std::move(*this);
    }
};

/**
 *  @brief  Configuration settings for the construction of dense
 *          equidimensional vector indexes.
 *
 *  Unlike the underlying `index_gt` class, incorporates the
 *  `::expansion_add` and `::expansion_search` parameters passed
 *  separately for the lower-level engine.
 */
struct index_dense_config_t : public index_config_t {
    std::size_t expansion_add = default_expansion_add();
    std::size_t expansion_search = default_expansion_search();

    /**
     *  @brief  Excludes vectors from the serialized file.
     *          This is handy when you want to store the vectors in a separate file.
     *
     *  ! For advanced users only.
     */
    bool exclude_vectors = false;

    /**
     *  @brief  Allows you to store multiple vectors per key.
     *          This is handy when a large document is chunked into many parts.
     *
     *  ! May degrade the performance of iterators.
     */
    bool multi = false;

    /**
     *  @brief  Allows you to reduce RAM consumption by avoiding
     *          reverse-indexing keys-to-vectors, and only keeping
     *          the vectors-to-keys mappings.
     *
     *  ! This configuration parameter doesn't affect the serialized file,
     *  ! and is not preserved between runs. Makes sense for smaller vectors
     *  ! that fit in a couple of cache lines.
     *
     *  The trade-off is that some methods won't be available, like `get`, `rename`,
     *  and `remove`. The basic functionality, like `add` and `search` will work as
     *  expected even with `enable_key_lookups = false`.
     *
     *  If both `!multi && !enable_key_lookups`, the "duplicate entry" checks won't
     *  be performed and no errors will be raised.
     */
    bool enable_key_lookups = true;

    inline index_dense_config_t(index_config_t base) noexcept : index_config_t(base) {}

    inline index_dense_config_t(std::size_t c = 0, std::size_t ea = 0, std::size_t es = 0) noexcept
        : index_config_t(c), expansion_add(ea), expansion_search(es) {}

    /**
     *  @brief  Validates the configuration settings, updating them in-place.
     *  @return Error message, if any.
     */
    inline error_t validate() noexcept {
        error_t error = index_config_t::validate();
        if (error)
            return error;
        if (expansion_add == 0)
            expansion_add = default_expansion_add();
        if (expansion_search == 0)
            expansion_search = default_expansion_search();
        return {};
    }
};

struct index_dense_clustering_config_t {
    std::size_t min_clusters = 0;
    std::size_t max_clusters = 0;
    enum mode_t {
        merge_smallest_k,
        merge_closest_k,
    } mode = merge_smallest_k;
};

struct index_dense_serialization_config_t {
    bool exclude_vectors = false;
    bool use_64_bit_dimensions = false;
};

struct index_dense_copy_config_t : public index_copy_config_t {
    bool force_vector_copy = true;

    index_dense_copy_config_t() = default;
    index_dense_copy_config_t(index_copy_config_t base) noexcept : index_copy_config_t(base) {}
};

struct index_dense_metadata_result_t {
    index_dense_serialization_config_t config;
    index_dense_head_buffer_t head_buffer;
    index_dense_head_t head;
    error_t error;

    explicit operator bool() const noexcept { return !error; }
    index_dense_metadata_result_t failed(error_t message) noexcept {
        error = std::move(message);
        return std::move(*this);
    }

    index_dense_metadata_result_t() noexcept : config(), head_buffer(), head(head_buffer), error() {}

    index_dense_metadata_result_t(index_dense_metadata_result_t&& other) noexcept
        : config(), head_buffer(), head(head_buffer), error(std::move(other.error)) {
        std::memcpy(&config, &other.config, sizeof(other.config));
        std::memcpy(&head_buffer, &other.head_buffer, sizeof(other.head_buffer));
    }

    index_dense_metadata_result_t& operator=(index_dense_metadata_result_t&& other) noexcept {
        std::memcpy(&config, &other.config, sizeof(other.config));
        std::memcpy(&head_buffer, &other.head_buffer, sizeof(other.head_buffer));
        error = std::move(other.error);
        return *this;
    }
};

/**
 *  @brief  Fixes serialized scalar-kind codes for pre-v2.10 versions, until we can upgrade to v3.
 *          The old enum `scalar_kind_t` is defined without explicit constants from 0.
 */
inline scalar_kind_t convert_pre_2_10_scalar_kind(scalar_kind_t scalar_kind) noexcept {
    switch (static_cast<std::underlying_type<scalar_kind_t>::type>(scalar_kind)) {
    case 0: return scalar_kind_t::unknown_k;
    case 1: return scalar_kind_t::b1x8_k;
    case 2: return scalar_kind_t::u40_k;
    case 3: return scalar_kind_t::uuid_k;
    case 4: return scalar_kind_t::f64_k;
    case 5: return scalar_kind_t::f32_k;
    case 6: return scalar_kind_t::f16_k;
    case 7: return scalar_kind_t::e5m2_k;
    case 8: return scalar_kind_t::u64_k;
    case 9: return scalar_kind_t::u32_k;
    case 10: return scalar_kind_t::u8_k;
    case 11: return scalar_kind_t::i64_k;
    case 12: return scalar_kind_t::i32_k;
    case 13: return scalar_kind_t::i16_k;
    case 14: return scalar_kind_t::i8_k;
    default: return scalar_kind;
    }
}

/**
 *  @brief  Fixes the metadata for pre-v2.10 versions, until we can upgrade to v3.
 *          Originates from: https://github.com/unum-cloud/USearch/issues/423
 */
inline void fix_pre_2_10_metadata(index_dense_head_t& head) {
    if (head.version_major == 2 && head.version_minor < 10) {
        head.kind_scalar = convert_pre_2_10_scalar_kind(head.kind_scalar);
        head.kind_key = convert_pre_2_10_scalar_kind(head.kind_key);
        head.kind_compressed_slot = convert_pre_2_10_scalar_kind(head.kind_compressed_slot);
        head.version_minor = 10;
        head.version_patch = 0;
    }
}

/**
 *  @brief  Extracts metadata from a pre-constructed index on disk,
 *          without loading it or mapping the whole binary file.
 */
inline index_dense_metadata_result_t index_dense_metadata_from_path(char const* file_path) noexcept {
    index_dense_metadata_result_t result;
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> file(std::fopen(file_path, "rb"), &std::fclose);
    if (!file)
        return result.failed(std::strerror(errno));

    // Read the header
    std::size_t read = std::fread(result.head_buffer, sizeof(index_dense_head_buffer_t), 1, file.get());
    if (!read)
        return result.failed(std::feof(file.get()) ? "End of file reached!" : std::strerror(errno));

    // Check if the file immediately starts with the index, instead of vectors
    result.config.exclude_vectors = true;
    if (std::memcmp(result.head_buffer, default_magic(), std::strlen(default_magic())) == 0) {
        fix_pre_2_10_metadata(result.head);
        return result;
    }

    if (std::fseek(file.get(), 0L, SEEK_END) != 0)
        return result.failed("Can't infer file size");

    // Check if it starts with 32-bit
    std::size_t const file_size = std::ftell(file.get());

    std::uint32_t dimensions_u32[2]{0};
    std::memcpy(dimensions_u32, result.head_buffer, sizeof(dimensions_u32));
    checked_size_result_t offset_if_u32 =
        checked_mul_add(std::size_t(dimensions_u32[0]), std::size_t(dimensions_u32[1]), sizeof(dimensions_u32));

    std::uint64_t dimensions_u64[2]{0};
    std::memcpy(dimensions_u64, result.head_buffer, sizeof(dimensions_u64));
    checked_size_result_t rows_if_u64 = checked_size_from_u64(dimensions_u64[0]);
    checked_size_result_t columns_if_u64 = checked_size_from_u64(dimensions_u64[1]);
    checked_size_result_t offset_if_u64 =
        rows_if_u64 && columns_if_u64 ? checked_mul_add(rows_if_u64.value, columns_if_u64.value, sizeof(dimensions_u64))
                                      : checked_size_overflow();

    // Check if it starts with 32-bit
    checked_size_result_t head_offset_if_u32 =
        offset_if_u32 ? checked_add(offset_if_u32.value, sizeof(index_dense_head_buffer_t)) : offset_if_u32;
    if (head_offset_if_u32 && head_offset_if_u32.value < file_size) {
        if (std::fseek(file.get(), static_cast<long>(offset_if_u32.value), SEEK_SET) != 0)
            return result.failed(std::strerror(errno));
        read = std::fread(result.head_buffer, sizeof(index_dense_head_buffer_t), 1, file.get());
        if (!read)
            return result.failed(std::feof(file.get()) ? "End of file reached!" : std::strerror(errno));

        result.config.exclude_vectors = false;
        result.config.use_64_bit_dimensions = false;
        if (std::memcmp(result.head_buffer, default_magic(), std::strlen(default_magic())) == 0) {
            fix_pre_2_10_metadata(result.head);
            return result;
        }
    }

    // Check if it starts with 64-bit
    checked_size_result_t head_offset_if_u64 =
        offset_if_u64 ? checked_add(offset_if_u64.value, sizeof(index_dense_head_buffer_t)) : offset_if_u64;
    if (head_offset_if_u64 && head_offset_if_u64.value < file_size) {
        if (std::fseek(file.get(), static_cast<long>(offset_if_u64.value), SEEK_SET) != 0)
            return result.failed(std::strerror(errno));
        read = std::fread(result.head_buffer, sizeof(index_dense_head_buffer_t), 1, file.get());
        if (!read)
            return result.failed(std::feof(file.get()) ? "End of file reached!" : std::strerror(errno));

        // Check if it starts with 64-bit
        result.config.exclude_vectors = false;
        result.config.use_64_bit_dimensions = true;
        if (std::memcmp(result.head_buffer, default_magic(), std::strlen(default_magic())) == 0) {
            fix_pre_2_10_metadata(result.head);
            return result;
        }
    }

    return result.failed("Not a dense USearch index!");
}

/**
 *  @brief  Extracts metadata from a pre-constructed index serialized into an in-memory buffer.
 */
inline index_dense_metadata_result_t index_dense_metadata_from_buffer(memory_mapped_file_t const& file,
                                                                      std::size_t offset = 0) noexcept {
    index_dense_metadata_result_t result;

    // Read the header
    if (offset + sizeof(index_dense_head_buffer_t) >= file.size())
        return result.failed("End of file reached!");

    byte_t const* file_data = file.data() + offset;
    std::size_t const file_size = file.size() - offset;
    std::memcpy(&result.head_buffer, file_data, sizeof(index_dense_head_buffer_t));

    // Check if the file immediately starts with the index, instead of vectors
    result.config.exclude_vectors = true;
    if (std::memcmp(result.head_buffer, default_magic(), std::strlen(default_magic())) == 0)
        return result;

    // Check if it starts with 32-bit
    std::uint32_t dimensions_u32[2]{0};
    std::memcpy(dimensions_u32, result.head_buffer, sizeof(dimensions_u32));
    checked_size_result_t offset_if_u32 =
        checked_mul_add(std::size_t(dimensions_u32[0]), std::size_t(dimensions_u32[1]), sizeof(dimensions_u32));

    std::uint64_t dimensions_u64[2]{0};
    std::memcpy(dimensions_u64, result.head_buffer, sizeof(dimensions_u64));
    checked_size_result_t rows_if_u64 = checked_size_from_u64(dimensions_u64[0]);
    checked_size_result_t columns_if_u64 = checked_size_from_u64(dimensions_u64[1]);
    checked_size_result_t offset_if_u64 =
        rows_if_u64 && columns_if_u64 ? checked_mul_add(rows_if_u64.value, columns_if_u64.value, sizeof(dimensions_u64))
                                      : checked_size_overflow();

    // Check if it starts with 32-bit
    checked_size_result_t head_offset_if_u32 =
        offset_if_u32 ? checked_add(offset_if_u32.value, sizeof(index_dense_head_buffer_t)) : offset_if_u32;
    if (head_offset_if_u32 && head_offset_if_u32.value < file_size) {
        std::memcpy(&result.head_buffer, file_data + offset_if_u32.value, sizeof(index_dense_head_buffer_t));
        result.config.exclude_vectors = false;
        result.config.use_64_bit_dimensions = false;
        if (std::memcmp(result.head_buffer, default_magic(), std::strlen(default_magic())) == 0)
            return result;
    }

    // Check if it starts with 64-bit
    checked_size_result_t head_offset_if_u64 =
        offset_if_u64 ? checked_add(offset_if_u64.value, sizeof(index_dense_head_buffer_t)) : offset_if_u64;
    if (head_offset_if_u64 && head_offset_if_u64.value < file_size) {
        std::memcpy(&result.head_buffer, file_data + offset_if_u64.value, sizeof(index_dense_head_buffer_t));
        result.config.exclude_vectors = false;
        result.config.use_64_bit_dimensions = true;
        if (std::memcmp(result.head_buffer, default_magic(), std::strlen(default_magic())) == 0)
            return result;
    }

    return result.failed("Not a dense USearch index!");
}

/**
 *  @brief  Oversimplified type-punned index for equidimensional vectors
 *          with automatic @b down-casting, hardware-specific @b SIMD metrics,
 *          and ability to @b remove existing vectors, common in Semantic Caching
 *          applications.
 *
 *  @section Serialization
 *
 *  The serialized binary form of `index_dense_gt` is made up of three parts:
 *      1. Binary matrix, aka the `.bbin` part,
 *      2. Metadata about used metrics, number of used vs free slots,
 *      3. The HNSW index in a binary form.
 *  The first (1.) generally starts with 2 integers - number of rows (vectors) and @b single-byte columns.
 *  The second (2.) starts with @b "usearch"-magic-string, used to infer the file type on open.
 *  The third (3.) is implemented by the underlying `index_gt` class.
 */
inline vamana_config_t default_vamana_dense_config() {
    vamana_config_t config;
    config.alpha = 1.1f;
    config.adaptive_alpha = true;
    config.lazy_pruning = true;
    config.cached_pruning = true;
    return config;
}

template <typename key_at = default_key_t, typename compressed_slot_at = default_slot_t>
class index_dense_gt {
  public:
    typedef key_at vector_key_t;
    typedef key_at key_t;
    typedef compressed_slot_at compressed_slot_t;
    typedef distance_punned_t distance_t;
    typedef metric_punned_t metric_t;

    struct add_result_t {
        error_t error;
        size_t new_size = 0;
        size_t visited_members = 0;
        size_t computed_distances = 0;
        size_t computed_distances_in_refines = 0;
        size_t computed_distances_in_reverse_refines = 0;
        compressed_slot_t slot = 0;

        explicit operator bool() const { return !error; }
        add_result_t failed(error_t mensaje) {
            error = move(mensaje);
            return move(*this);
        }
    };

    struct search_result_t {
        error_t error;
        size_t count = 0;
        size_t visited_members = 0;
        size_t computed_distances = 0;
        vector<vector_key_t> keys;
        vector<distance_t> distances;

        explicit operator bool() const { return !error; }
        size_t size() const { return count; }
        bool empty() const { return count == 0; }
        vector_key_t key(size_t i) const { return keys[i]; }
        distance_t distance(size_t i) const { return distances[i]; }

        struct miembro_t {
            vector_key_t key;
        };
        struct coincidencia_t {
            miembro_t member;
            distance_t distance;
        };
        coincidencia_t operator[](size_t i) const {
            coincidencia_t c;
            c.member.key = keys[i];
            c.distance = distances[i];
            return c;
        }

        size_t dump_to(vector_key_t* claves, distance_t* dists, size_t n) const {
            if (n > count)
                n = count;
            for (size_t i = 0; i < n; i++) {
                claves[i] = keys[i];
                if (dists != nullptr)
                    dists[i] = distances[i];
            }
            return n;
        }
        size_t dump_to(vector_key_t* claves, distance_t* dists) const { return dump_to(claves, dists, count); }
        size_t dump_to(vector_key_t* claves, size_t n) const { return dump_to(claves, nullptr, n); }
        size_t dump_to(vector_key_t* claves) const { return dump_to(claves, nullptr, count); }
    };

    struct labeling_result_t {
        error_t error;
        size_t completed = 0;

        explicit operator bool() const { return !error; }
        labeling_result_t failed(error_t mensaje) {
            error = move(mensaje);
            return move(*this);
        }
    };

    struct state_result_t {
        index_dense_gt index;
        error_t error;

        explicit operator bool() const { return !error; }
        state_result_t failed(error_t mensaje) {
            error = move(mensaje);
            return move(*this);
        }

        operator index_dense_gt&&() && {
            if (error)
                usearch_raise_runtime_error(error.what());
            return move(index);
        }
    };

  private:
    index_dense_config_t config_;
    index_limits_t limits_;
    metric_t metric_;
    vector_key_t free_key_ = default_free_value<vector_key_t>();
    vamana_config_t vamana_config_ = default_vamana_dense_config();
    vamana_search_params_t parametros_busqueda_;
    unique_ptr<index_vamana_t> vamana_;

    unique_ptr<mutex> candado_ = unique_ptr<mutex>(new mutex());

    vamana_config_t configuracion_vamana() const {
        vamana_config_t config = vamana_config_;
        config.degree = config_.connectivity_base;
        config.build_list = config_.expansion_add;
        config.threads = limits_.threads();
        return config;
    }

    void construir_si_falta() const {
        lock_guard<mutex> guard(*candado_);
        if (!vamana_->built() && vamana_->used_slots() > 0)
            vamana_->build();
    }

  public:
    index_dense_gt() {}
    index_dense_gt(index_dense_gt&&) = default;
    index_dense_gt& operator=(index_dense_gt&&) = default;

    static constexpr size_t any_thread() { return numeric_limits<size_t>::max(); }

    static state_result_t make(metric_t metric = {}, index_dense_config_t config = {},
                               vector_key_t free_key = default_free_value<vector_key_t>(),
                               index_limits_t limits = {},
                               vamana_config_t vamana = default_vamana_dense_config()) {
        state_result_t resultado;
        if (metric.missing())
            return resultado.failed("Metric won't be initialized!");
        if (metric.scalar_kind() != scalar_kind_t::f32_k)
            return resultado.failed("Vamana: solo se soportan vectores f32");
        error_t error = config.validate();
        if (error)
            return resultado.failed(move(error));
        if (config.multi)
            return resultado.failed("Vamana: no se soportan varios vectores por clave");

        index_dense_gt& index = resultado.index;
        index.config_ = config;
        index.metric_ = metric;
        index.free_key_ = free_key;
        index.vamana_config_ = vamana;
        index.limits_ = limits.with_thread_defaults();
        try {
            index.vamana_.reset(new index_vamana_t(metric, index.configuracion_vamana()));
        } catch (exception const&) {
            return resultado.failed("Vamana: configuracion invalida");
        }
        if (!index.try_reserve(index.limits_))
            return resultado.failed("Failed to reserve memory for the index!");
        return resultado;
    }

    static state_result_t make(char const* ruta, bool view = false) {
        state_result_t resultado;
        if (view)
            return resultado.failed("Vamana: view() no esta soportado, usa load()");
        labeling_result_t cargado = resultado.index.load(ruta);
        if (!cargado)
            return resultado.failed(move(cargado.error));
        return resultado;
    }

    explicit operator bool() const { return vamana_ != nullptr; }

    size_t size() const { return vamana_->size(); }
    size_t capacity() const { return vamana_->capacity(); }
    size_t connectivity() const { return config_.connectivity; }
    size_t max_level() const { return 0; }
    index_dense_config_t const& config() const { return config_; }
    index_limits_t const& limits() const { return limits_; }
    bool multi() const { return false; }
    metric_t const& metric() const { return metric_; }
    scalar_kind_t scalar_kind() const { return metric_.scalar_kind(); }
    metric_kind_t metric_kind() const { return metric_.metric_kind(); }
    size_t bytes_per_vector() const { return metric_.bytes_per_vector(); }
    size_t dimensions() const { return metric_.dimensions(); }
    vector_key_t const& free_key() const { return free_key_; }
    size_t memory_usage() const { return vamana_->memory_usage(); }

    size_t expansion_add() const { return config_.expansion_add; }
    size_t expansion_search() const { return config_.expansion_search; }
    void change_expansion_add(size_t n) {
        config_.expansion_add = n;
        if (!vamana_->built())
            vamana_->change_config(configuracion_vamana());
    }
    void change_expansion_search(size_t n) { config_.expansion_search = n; }

    vamana_config_t const& vamana_config() const { return vamana_config_; }

    void change_vamana_config(vamana_config_t vamana) {
        vamana_config_ = vamana;
        vamana_->change_config(configuracion_vamana());
    }

    void change_adaptive_search(bool activar, float gamma = 0.1f) {
        parametros_busqueda_.adaptive = activar;
        parametros_busqueda_.gamma = gamma;
    }

    vamana_build_stats_t const& build() {
        construir_si_falta();
        return vamana_->build_stats();
    }
    bool built() const { return vamana_->built(); }
    vamana_build_stats_t const& build_stats() const { return vamana_->build_stats(); }

    bool try_reserve(index_limits_t limits) {
        limits = limits.with_thread_defaults();
        try {
            lock_guard<mutex> guard(*candado_);
            vamana_->reserve(limits.members);
        } catch (exception const&) {
            return false;
        }
        limits_ = limits;
        return true;
    }

    void reserve(index_limits_t limits) {
        if (!try_reserve(limits))
            usearch_raise_runtime_error("Failed to reserve memory for the index!");
    }

    add_result_t add(vector_key_t clave, f32_t const* vector, size_t = any_thread(), bool = true) {
        add_result_t resultado;
        lock_guard<mutex> guard(*candado_);
        if (vamana_->contains((index_vamana_t::key_t)clave))
            return resultado.failed("Duplicate keys not allowed in high-level wrappers");
        if (vamana_->used_slots() >= vamana_->capacity())
            return resultado.failed("Reserve capacity ahead of insertions!");
        vamana_->add((index_vamana_t::key_t)clave, vector);
        resultado.new_size = vamana_->size();
        return resultado;
    }

    search_result_t search(f32_t const* consulta, size_t k, size_t = any_thread(),
                           bool exacta = false) const {
        search_result_t resultado;
        construir_si_falta();

        vamana_search_result_t encontrado;
        if (exacta) {
            encontrado = vamana_->search_exact(consulta, k);
        } else {
            vamana_search_params_t params = parametros_busqueda_;
            params.list_size = config_.expansion_search;
            if (params.list_size < k)
                params.list_size = k;
            encontrado = vamana_->search(consulta, k, params);
        }

        resultado.count = encontrado.size();
        resultado.visited_members = encontrado.expansions;
        resultado.computed_distances = encontrado.computed_distances;
        for (size_t i = 0; i < encontrado.size(); i++) {
            resultado.keys.push_back((vector_key_t)encontrado.keys[i]);
            resultado.distances.push_back(encontrado.distances[i]);
        }
        return resultado;
    }

    bool contains(vector_key_t clave) const { return vamana_->contains((index_vamana_t::key_t)clave); }
    size_t count(vector_key_t clave) const { return contains(clave) ? 1 : 0; }

    size_t get(vector_key_t clave, f32_t* vector, size_t = 1) const {
        return vamana_->get((index_vamana_t::key_t)clave, vector) ? 1 : 0;
    }

    labeling_result_t remove(vector_key_t clave) {
        labeling_result_t resultado;
        lock_guard<mutex> guard(*candado_);
        if (vamana_->remove((index_vamana_t::key_t)clave))
            resultado.completed = 1;
        return resultado;
    }

    labeling_result_t save(char const* ruta) const {
        labeling_result_t resultado;
        construir_si_falta();
        if (!vamana_->save(ruta))
            return resultado.failed("Vamana: no se pudo guardar el indice");
        resultado.completed = 1;
        return resultado;
    }

    labeling_result_t load(char const* ruta) {
        labeling_result_t resultado;
        if (!vamana_)
            vamana_.reset(new index_vamana_t());
        if (!vamana_->load(ruta))
            return resultado.failed("Vamana: no se pudo cargar el indice");

        metric_ = vamana_->metric();
        vamana_config_ = vamana_->config();
        config_.connectivity_base = vamana_->degree();
        config_.connectivity = vamana_->degree() / 2;
        config_.expansion_add = vamana_->config().build_list;
        limits_ = index_limits_t(vamana_->used_slots(), limits_.threads());
        resultado.completed = 1;
        return resultado;
    }
};

using index_dense_t = index_dense_gt<>;
using index_dense_big_t = index_dense_gt<uuid_t, uint40_t>;

/**
 *  @brief  Adapts the Male-Optimal Stable Marriage algorithm for unequal sets
 *          to perform fast one-to-one matching between two large collections
 *          of vectors, using approximate nearest neighbors search.
 *
 *  @param[inout] man_to_woman Container to map ::first keys to ::second.
 *  @param[inout] woman_to_man Container to map ::second keys to ::first.
 *  @param[in] executor Thread-pool to execute the job in parallel.
 *  @param[in] progress Callback to report the execution progress.
 */
template < //

    typename men_key_at,    //
    typename women_key_at,  //
    typename men_slot_at,   //
    typename women_slot_at, //

    typename man_to_woman_at = dummy_key_to_key_mapping_t, //
    typename woman_to_man_at = dummy_key_to_key_mapping_t, //
    typename executor_at = dummy_executor_t,               //
    typename progress_at = dummy_progress_t                //
    >
static join_result_t join(                                    //
    index_dense_gt<men_key_at, men_slot_at> const& men,       //
    index_dense_gt<women_key_at, women_slot_at> const& women, //

    index_join_config_t config = {},                    //
    man_to_woman_at&& man_to_woman = man_to_woman_at{}, //
    woman_to_man_at&& woman_to_man = woman_to_man_at{}, //
    executor_at&& executor = executor_at{},             //
    progress_at&& progress = progress_at{}) {

    return men.join(                                 //
        women, config,                               //
        std::forward<woman_to_man_at>(woman_to_man), //
        std::forward<man_to_woman_at>(man_to_woman), //
        std::forward<executor_at>(executor),         //
        std::forward<progress_at>(progress));
}

} // namespace usearch
} // namespace unum
