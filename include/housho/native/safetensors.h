// Reader for safetensors checkpoints (one file or a sharded directory), memory-mapped, no dependencies.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace housho::native {

enum class StDtype { F32, F16, BF16, I64, I32, I8, U8, Other };

struct StTensor {
    std::string name;
    StDtype dtype = StDtype::Other;
    std::vector<int64_t> shape;
    const uint8_t * data = nullptr;   // points into the mapping; valid while the SafeTensors object lives
    size_t bytes = 0;
    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
};

size_t st_dtype_size(StDtype t);
const char * st_dtype_name(StDtype t);

class SafeTensors {
public:
    // `path` is a .safetensors file, or a directory holding model.safetensors or model-XXXXX-of-YYYYY.safetensors
    // shards (every *.safetensors file in it is opened).
    explicit SafeTensors(const std::string & path);
    ~SafeTensors();
    SafeTensors(const SafeTensors &) = delete;
    SafeTensors & operator=(const SafeTensors &) = delete;

    bool has(const std::string & name) const { return tensors_.count(name) != 0; }
    const StTensor & get(const std::string & name) const;      // throws when missing
    const std::map<std::string, StTensor> & all() const { return tensors_; }
    size_t total_bytes() const { return total_bytes_; }

private:
    struct Map {
        void * base = nullptr;
        size_t size = 0;
    };
    std::vector<Map> maps_;
    std::map<std::string, StTensor> tensors_;
    size_t total_bytes_ = 0;
    void open_file(const std::string & file);
};

// bfloat16 / float16 to float32
inline float bf16_to_f32(uint16_t v) {
    uint32_t u = (uint32_t) v << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

}  // namespace housho::native
