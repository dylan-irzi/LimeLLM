// Lector propio de GGUF v2/v3. Solo lectura, sin dependencias fuera de la biblioteca estándar y POSIX.
// El archivo se mapea con mmap; los tensores son punteros dentro del mapa, sin copias.
#pragma once

#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace edge::gguf {

enum class Type : uint32_t {
    F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8,
    Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, Q8_K = 15, BF16 = 30,
};

// Bytes por bloque y elementos por bloque de cada tipo cuantizado.
struct TypeInfo { const char *name; uint64_t block_bytes; uint64_t block_elems; };

inline TypeInfo type_info(uint32_t t) {
    switch (static_cast<Type>(t)) {
        case Type::F32:  return {"F32", 4, 1};
        case Type::F16:  return {"F16", 2, 1};
        case Type::BF16: return {"BF16", 2, 1};
        case Type::Q4_0: return {"Q4_0", 18, 32};
        case Type::Q4_1: return {"Q4_1", 20, 32};
        case Type::Q5_0: return {"Q5_0", 22, 32};
        case Type::Q5_1: return {"Q5_1", 24, 32};
        case Type::Q8_0: return {"Q8_0", 34, 32};
        case Type::Q2_K: return {"Q2_K", 84, 256};
        case Type::Q3_K: return {"Q3_K", 110, 256};
        case Type::Q4_K: return {"Q4_K", 144, 256};
        case Type::Q5_K: return {"Q5_K", 176, 256};
        case Type::Q6_K: return {"Q6_K", 210, 256};
        case Type::Q8_K: return {"Q8_K", 292, 256};
    }
    throw std::runtime_error("tipo GGUF desconocido " + std::to_string(t));
}

// Valor de metadatos. Los arrays se guardan completos (vocabulario incluido).
struct Value {
    uint32_t type = 0;                 // tipo GGUF del valor
    int64_t i = 0;                     // enteros, booleanos (0/1)
    double f = 0.0;                    // flotantes
    std::string s;                     // cadenas
    std::vector<Value> items;          // arrays; type es el tipo de los elementos en arrays
};

struct Tensor {
    std::string name;
    std::vector<uint64_t> dims;        // dims[0] es el más interno (como en ggml)
    uint32_t type = 0;
    uint64_t offset = 0;               // relativo al inicio de datos
    uint64_t bytes = 0;
    const uint8_t *data = nullptr;     // dentro del mapa
};

class File {
public:
    explicit File(const std::string &path) {
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("No se pudo abrir " + path);
        struct stat st {};
        if (::fstat(fd_, &st) != 0) throw std::runtime_error("fstat falló");
        size_ = static_cast<size_t>(st.st_size);
        map_ = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (map_ == MAP_FAILED) { ::close(fd_); throw std::runtime_error("mmap falló"); }
        parse();
    }
    ~File() {
        if (map_ && map_ != MAP_FAILED) ::munmap(map_, size_);
        if (fd_ >= 0) ::close(fd_);
    }
    File(const File &) = delete;
    File &operator=(const File &) = delete;

    uint32_t version() const { return version_; }
    uint64_t alignment() const { return alignment_; }
    const std::map<std::string, Value> &kv() const { return kv_; }
    const std::vector<Tensor> &tensors() const { return tensors_; }

    const Value *find(const std::string &key) const {
        auto it = kv_.find(key);
        return it == kv_.end() ? nullptr : &it->second;
    }
    const Tensor *tensor(const std::string &name) const {
        for (const auto &t : tensors_) if (t.name == name) return &t;
        return nullptr;
    }

private:
    int fd_ = -1;
    size_t size_ = 0;
    void *map_ = nullptr;
    const uint8_t *cur_ = nullptr;
    const uint8_t *end_ = nullptr;
    uint32_t version_ = 0;
    uint64_t alignment_ = 32;
    std::map<std::string, Value> kv_;
    std::vector<Tensor> tensors_;

    template <typename T> T take() {
        if (static_cast<size_t>(end_ - cur_) < sizeof(T)) throw std::runtime_error("GGUF truncado");
        T v;
        std::memcpy(&v, cur_, sizeof(T));
        cur_ += sizeof(T);
        return v;
    }
    std::string take_str() {
        const auto n = take<uint64_t>();
        if (static_cast<uint64_t>(end_ - cur_) < n) throw std::runtime_error("GGUF truncado");
        std::string s(reinterpret_cast<const char *>(cur_), n);
        cur_ += n;
        return s;
    }
    Value take_value(uint32_t type) {
        Value v;
        v.type = type;
        switch (type) {
            case 0: v.i = take<uint8_t>(); break;
            case 1: v.i = take<int8_t>(); break;
            case 2: v.i = take<uint16_t>(); break;
            case 3: v.i = take<int16_t>(); break;
            case 4: v.i = take<uint32_t>(); break;
            case 5: v.i = take<int32_t>(); break;
            case 6: v.f = take<float>(); break;
            case 7: v.i = take<uint8_t>() != 0; break;
            case 8: v.s = take_str(); break;
            case 9: {
                const auto et = take<uint32_t>();
                const auto n = take<uint64_t>();
                v.items.reserve(n);
                for (uint64_t k = 0; k < n; ++k) v.items.push_back(take_value(et));
                break;
            }
            case 10: v.i = static_cast<int64_t>(take<uint64_t>()); break;
            case 11: v.i = take<int64_t>(); break;
            case 12: v.f = take<double>(); break;
            default: throw std::runtime_error("tipo de metadatos " + std::to_string(type));
        }
        return v;
    }

    void parse() {
        cur_ = static_cast<const uint8_t *>(map_);
        end_ = cur_ + size_;
        if (size_ < 24 || std::memcmp(cur_, "GGUF", 4) != 0) throw std::runtime_error("No es un GGUF");
        cur_ += 4;
        version_ = take<uint32_t>();
        if (version_ < 2 || version_ > 3) throw std::runtime_error("Versión GGUF no soportada");
        const auto n_tensors = take<uint64_t>();
        const auto n_kv = take<uint64_t>();
        for (uint64_t k = 0; k < n_kv; ++k) {
            auto key = take_str();
            const auto type = take<uint32_t>();
            auto value = take_value(type);
            if (key == "general.alignment") alignment_ = static_cast<uint64_t>(value.i);
            kv_.emplace(std::move(key), std::move(value));
        }
        tensors_.reserve(n_tensors);
        for (uint64_t k = 0; k < n_tensors; ++k) {
            Tensor t;
            t.name = take_str();
            const auto ndims = take<uint32_t>();
            if (ndims > 4) throw std::runtime_error("Tensor con más de 4 dimensiones: " + t.name);
            for (uint32_t d = 0; d < ndims; ++d) t.dims.push_back(take<uint64_t>());
            t.type = take<uint32_t>();
            t.offset = take<uint64_t>();
            uint64_t elems = 1;
            for (auto d : t.dims) elems *= d;
            const auto info = type_info(t.type);
            if (elems % info.block_elems) throw std::runtime_error("Elementos no múltiplo de bloque: " + t.name);
            t.bytes = elems / info.block_elems * info.block_bytes;
            tensors_.push_back(std::move(t));
        }
        const uint64_t pos = static_cast<uint64_t>(cur_ - static_cast<const uint8_t *>(map_));
        const uint64_t data_start = (pos + alignment_ - 1) / alignment_ * alignment_;
        for (auto &t : tensors_) {
            const uint64_t at = data_start + t.offset;
            if (at + t.bytes > size_) throw std::runtime_error("Tensor fuera del archivo: " + t.name);
            t.data = static_cast<const uint8_t *>(map_) + at;
        }
    }
};

} // namespace edge::gguf
