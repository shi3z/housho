// GGUF reader of HOUSHO's native engine. Reads the container format directly: no
// dependency on llama.cpp or ggml. Split files (name-00001-of-0000N.gguf) are opened
// together when the first part is given.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <variant>
#include <vector>

namespace housho::native {

// tensor element encodings, numbered as in the GGUF specification
enum class GType : uint32_t {
    F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q8_1 = 9,
    Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, Q8_K = 15,
    IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19, IQ4_NL = 20, IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23,
    I8 = 24, I16 = 25, I32 = 26, I64 = 27, F64 = 28, IQ1_M = 29, BF16 = 30,
    MXFP4 = 39, // OCP microscaling FP4: blocks of 32 E2M1 values with one E8M0 power-of-two scale
};

const char * gtype_name(GType t);

struct GTensor {
    std::string name;
    GType type = GType::F32;
    std::vector<uint64_t> dims; // first dimension is the row length
    const uint8_t * data = nullptr;
    size_t nbytes = 0;

    uint64_t elements() const {
        uint64_t n = 1;
        for (auto d : dims) n *= d;
        return n;
    }
    uint64_t dim(size_t i) const { return i < dims.size() ? dims[i] : 1; }
};

using GValue = std::variant<int64_t, uint64_t, double, bool, std::string, std::vector<int64_t>, std::vector<uint64_t>,
                            std::vector<double>, std::vector<std::string>>;

class Gguf {
  public:
    // Opens the file (and its other parts) read-only with mmap. Throws std::runtime_error.
    explicit Gguf(const std::string & path);
    ~Gguf();
    Gguf(const Gguf &) = delete;
    Gguf & operator=(const Gguf &) = delete;

    bool has(const std::string & key) const { return kv_.count(key) > 0; }
    uint64_t u64(const std::string & key) const;
    uint64_t u64(const std::string & key, uint64_t fallback) const;
    double f64(const std::string & key) const;
    double f64(const std::string & key, double fallback) const;
    std::string str(const std::string & key, const std::string & fallback = "") const;
    std::vector<uint64_t> u64s(const std::string & key) const;
    const std::map<std::string, GValue> & metadata() const { return kv_; }

    const GTensor * find(const std::string & name) const;
    const GTensor & get(const std::string & name) const; // throws when absent
    const std::vector<GTensor> & tensors() const { return tensors_; }

    // bytes of all tensor data, by encoding
    std::map<GType, size_t> bytes_by_type() const;

  private:
    struct Mapping {
        void * addr = nullptr;
        size_t size = 0;
        int fd = -1;
    };
    void open_part(const std::string & path, bool first);

    std::vector<Mapping> maps_;
    std::map<std::string, GValue> kv_;
    std::vector<GTensor> tensors_;
    std::map<std::string, size_t> index_;
};

// Whether dequantize() handles the encoding.
bool can_dequantize(GType t);

// Decodes `count` elements starting at element `first` into float32. `first` and `count`
// must be multiples of the block length of the encoding (1 for plain types). Throws for
// encodings that are not implemented.
void dequantize(const GTensor & t, uint64_t first, uint64_t count, float * out);

// Whole tensor as float32.
std::vector<float> to_f32(const GTensor & t);

} // namespace housho::native
