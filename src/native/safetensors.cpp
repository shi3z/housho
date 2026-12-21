#include "housho/native/safetensors.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace housho::native {

size_t st_dtype_size(StDtype t) {
    switch (t) {
        case StDtype::F32: case StDtype::I32: return 4;
        case StDtype::F16: case StDtype::BF16: return 2;
        case StDtype::I64: return 8;
        case StDtype::I8: case StDtype::U8: return 1;
        default: return 0;
    }
}

const char * st_dtype_name(StDtype t) {
    switch (t) {
        case StDtype::F32: return "F32";
        case StDtype::F16: return "F16";
        case StDtype::BF16: return "BF16";
        case StDtype::I64: return "I64";
        case StDtype::I32: return "I32";
        case StDtype::I8: return "I8";
        case StDtype::U8: return "U8";
        default: return "?";
    }
}

namespace {

StDtype parse_dtype(const std::string & s) {
    if (s == "F32") return StDtype::F32;
    if (s == "F16") return StDtype::F16;
    if (s == "BF16") return StDtype::BF16;
    if (s == "I64") return StDtype::I64;
    if (s == "I32") return StDtype::I32;
    if (s == "I8") return StDtype::I8;
    if (s == "U8") return StDtype::U8;
    return StDtype::Other;
}

// Just enough JSON for a safetensors header: objects, arrays, strings, integers; other values are skipped.
struct Json {
    const char * p;
    const char * end;

    [[noreturn]] void fail(const char * what) const { throw std::runtime_error(std::string("safetensors header: ") + what); }
    void ws() {
        while (p < end && isspace((unsigned char) *p)) ++p;
    }
    bool eat(char c) {
        ws();
        if (p < end && *p == c) {
            ++p;
            return true;
        }
        return false;
    }
    void expect(char c) {
        if (!eat(c)) fail("unexpected character");
    }
    std::string str() {
        expect('"');
        std::string s;
        while (p < end && *p != '"') {
            if (*p == '\\' && p + 1 < end) {
                ++p;
                switch (*p) {
                    case 'n': s += '\n'; break;
                    case 't': s += '\t'; break;
                    case 'u': s += '?'; p += 4; break;   // names and dtypes are ASCII
                    default: s += *p;
                }
                ++p;
            } else {
                s += *p++;
            }
        }
        if (p >= end) fail("unterminated string");
        ++p;
        return s;
    }
    int64_t integer() {
        ws();
        const char * q = p;
        if (q < end && *q == '-') ++q;
        if (q >= end || !isdigit((unsigned char) *q)) fail("expected integer");
        int64_t v = 0;
        while (q < end && isdigit((unsigned char) *q)) v = v * 10 + (*q++ - '0');
        const bool neg = *p == '-';
        p = q;
        return neg ? -v : v;
    }
    void skip() {
        ws();
        if (p >= end) fail("truncated");
        if (*p == '"') {
            str();
        } else if (*p == '{' || *p == '[') {
            const char open = *p, close = open == '{' ? '}' : ']';
            ++p;
            if (eat(close)) return;
            do {
                if (open == '{') {
                    str();
                    expect(':');
                }
                skip();
            } while (eat(','));
            expect(close);
        } else {
            while (p < end && *p != ',' && *p != '}' && *p != ']') ++p;
        }
    }
};

}  // namespace

void SafeTensors::open_file(const std::string & file) {
    const int fd = open(file.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("safetensors: cannot open " + file);
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 8) {
        close(fd);
        throw std::runtime_error("safetensors: bad file " + file);
    }
    void * base = mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (base == MAP_FAILED) throw std::runtime_error("safetensors: mmap failed for " + file);
    maps_.push_back({base, (size_t) st.st_size});

    const uint8_t * b = (const uint8_t *) base;
    uint64_t hlen;
    memcpy(&hlen, b, 8);
    if (hlen == 0 || 8 + hlen > (uint64_t) st.st_size) throw std::runtime_error("safetensors: bad header length in " + file);
    const uint8_t * data0 = b + 8 + hlen;
    const size_t data_size = (size_t) st.st_size - 8 - hlen;

    Json j{(const char *) b + 8, (const char *) b + 8 + hlen};
    j.expect('{');
    if (!j.eat('}')) {
        do {
            const std::string name = j.str();
            j.expect(':');
            if (name == "__metadata__") {
                j.skip();
                continue;
            }
            StTensor t;
            t.name = name;
            int64_t o0 = -1, o1 = -1;
            j.expect('{');
            do {
                const std::string key = j.str();
                j.expect(':');
                if (key == "dtype") {
                    t.dtype = parse_dtype(j.str());
                } else if (key == "shape") {
                    j.expect('[');
                    if (!j.eat(']')) {
                        do t.shape.push_back(j.integer());
                        while (j.eat(','));
                        j.expect(']');
                    }
                } else if (key == "data_offsets") {
                    j.expect('[');
                    o0 = j.integer();
                    j.expect(',');
                    o1 = j.integer();
                    j.expect(']');
                } else {
                    j.skip();
                }
            } while (j.eat(','));
            j.expect('}');
            if (o0 < 0 || o1 < o0 || (size_t) o1 > data_size) throw std::runtime_error("safetensors: bad offsets for " + name);
            t.data = data0 + o0;
            t.bytes = (size_t) (o1 - o0);
            const size_t es = st_dtype_size(t.dtype);
            if (es && (size_t) t.numel() * es != t.bytes) throw std::runtime_error("safetensors: size does not match shape for " + name);
            if (tensors_.count(name)) throw std::runtime_error("safetensors: duplicate tensor " + name);
            total_bytes_ += t.bytes;
            tensors_.emplace(name, std::move(t));
        } while (j.eat(','));
        j.expect('}');
    }
}

SafeTensors::SafeTensors(const std::string & path) {
    struct stat st;
    if (stat(path.c_str(), &st) != 0) throw std::runtime_error("safetensors: no such path " + path);
    if (!S_ISDIR(st.st_mode)) {
        open_file(path);
        return;
    }
    std::vector<std::string> files;
    if (DIR * d = opendir(path.c_str())) {
        while (const dirent * e = readdir(d)) {
            const std::string n = e->d_name;
            if (n.size() > 12 && n.compare(n.size() - 12, 12, ".safetensors") == 0) files.push_back(path + "/" + n);
        }
        closedir(d);
    }
    if (files.empty()) throw std::runtime_error("safetensors: no .safetensors files in " + path);
    std::sort(files.begin(), files.end());
    for (const auto & f : files) open_file(f);
}

SafeTensors::~SafeTensors() {
    for (auto & m : maps_) munmap(m.base, m.size);
}

const StTensor & SafeTensors::get(const std::string & name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("safetensors: missing tensor " + name);
    return it->second;
}

}  // namespace housho::native
