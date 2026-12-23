#include "housho/native/gguf.h"

#include <cstring>
#include <stdexcept>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace housho::native {

namespace {

#include "quant_tables.inc"

struct Cursor {
    const uint8_t * p;
    const uint8_t * end;
    template <typename T> T get() {
        if (p + sizeof(T) > end) throw std::runtime_error("gguf: truncated file");
        T v;
        memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (p + n > end) throw std::runtime_error("gguf: truncated string");
        std::string s((const char *) p, n);
        p += n;
        return s;
    }
};

enum : uint32_t { T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 };

bool is_unsigned(uint32_t t) { return t == T_U8 || t == T_U16 || t == T_U32 || t == T_U64; }
bool is_signed(uint32_t t) { return t == T_I8 || t == T_I16 || t == T_I32 || t == T_I64; }

uint64_t read_uint(Cursor & c, uint32_t t) {
    switch (t) {
        case T_U8: return c.get<uint8_t>();
        case T_U16: return c.get<uint16_t>();
        case T_U32: return c.get<uint32_t>();
        default: return c.get<uint64_t>();
    }
}
int64_t read_int(Cursor & c, uint32_t t) {
    switch (t) {
        case T_I8: return c.get<int8_t>();
        case T_I16: return c.get<int16_t>();
        case T_I32: return c.get<int32_t>();
        default: return c.get<int64_t>();
    }
}

GValue read_value(Cursor & c, uint32_t t) {
    if (is_unsigned(t)) return read_uint(c, t);
    if (is_signed(t)) return read_int(c, t);
    if (t == T_F32) return (double) c.get<float>();
    if (t == T_F64) return c.get<double>();
    if (t == T_BOOL) return c.get<uint8_t>() != 0;
    if (t == T_STR) return c.str();
    if (t == T_ARR) {
        const uint32_t et = c.get<uint32_t>();
        const uint64_t n = c.get<uint64_t>();
        if (et == T_STR) {
            std::vector<std::string> v(n);
            for (auto & s : v) s = c.str();
            return v;
        }
        if (is_unsigned(et) || et == T_BOOL) {
            std::vector<uint64_t> v(n);
            for (auto & x : v) x = et == T_BOOL ? c.get<uint8_t>() : read_uint(c, et);
            return v;
        }
        if (is_signed(et)) {
            std::vector<int64_t> v(n);
            for (auto & x : v) x = read_int(c, et);
            return v;
        }
        if (et == T_F32 || et == T_F64) {
            std::vector<double> v(n);
            for (auto & x : v) x = et == T_F32 ? (double) c.get<float>() : c.get<double>();
            return v;
        }
        throw std::runtime_error("gguf: nested arrays are not supported");
    }
    throw std::runtime_error("gguf: unknown value type " + std::to_string(t));
}

// elements per block and bytes per block
struct Layout {
    uint32_t block;
    uint32_t bytes;
};

Layout layout(GType t) {
    switch (t) {
        case GType::F32: return {1, 4};
        case GType::F16: return {1, 2};
        case GType::BF16: return {1, 2};
        case GType::F64: return {1, 8};
        case GType::I8: return {1, 1};
        case GType::I16: return {1, 2};
        case GType::I32: return {1, 4};
        case GType::I64: return {1, 8};
        case GType::Q4_0: return {32, 18};
        case GType::Q4_1: return {32, 20};
        case GType::Q5_0: return {32, 22};
        case GType::Q5_1: return {32, 24};
        case GType::Q8_0: return {32, 34};
        case GType::Q8_1: return {32, 40};
        case GType::Q2_K: return {256, 84};
        case GType::Q3_K: return {256, 110};
        case GType::Q4_K: return {256, 144};
        case GType::Q5_K: return {256, 176};
        case GType::Q6_K: return {256, 210};
        case GType::Q8_K: return {256, 292};
        case GType::IQ2_XXS: return {256, 66};
        case GType::IQ2_XS: return {256, 74};
        case GType::IQ3_XXS: return {256, 98};
        case GType::IQ1_S: return {256, 50};
        case GType::IQ4_NL: return {32, 18};
        case GType::IQ3_S: return {256, 110};
        case GType::IQ2_S: return {256, 82};
        case GType::IQ4_XS: return {256, 136};
        case GType::IQ1_M: return {256, 56};
        case GType::MXFP4: return {32, 17};
    }
    throw std::runtime_error("gguf: unknown tensor type");
}

// E2M1 values of MXFP4, doubled; index = 4-bit code (sign in bit 3)
const int8_t kMxfp4Values[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t man = h & 0x3ff;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            exp = 1;
            while (!(man & 0x400)) {
                man <<= 1;
                exp--;
            }
            man &= 0x3ff;
            bits = sign | ((exp + 112) << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

std::string part_name(const std::string & first, int part, int count) {
    // ...-00001-of-00003.gguf
    const size_t at = first.rfind("-00001-of-");
    if (at == std::string::npos) return first;
    char buf[32];
    snprintf(buf, sizeof(buf), "-%05d-of-%05d.gguf", part, count);
    return first.substr(0, at) + buf;
}

} // namespace

const char * gtype_name(GType t) {
    switch (t) {
        case GType::F32: return "F32";
        case GType::F16: return "F16";
        case GType::BF16: return "BF16";
        case GType::Q8_0: return "Q8_0";
        case GType::Q6_K: return "Q6_K";
        case GType::IQ4_NL: return "IQ4_NL";
        case GType::IQ3_S: return "IQ3_S";
        case GType::IQ4_XS: return "IQ4_XS";
        case GType::Q4_K: return "Q4_K";
        case GType::Q5_K: return "Q5_K";
        case GType::Q4_0: return "Q4_0";
        case GType::MXFP4: return "MXFP4";
        default: return "other";
    }
}

Gguf::Gguf(const std::string & path) {
    open_part(path, true);
    const uint64_t parts = has("split.count") ? u64("split.count") : 1;
    for (uint64_t i = 2; i <= parts; ++i) open_part(part_name(path, (int) i, (int) parts), false);
    for (size_t i = 0; i < tensors_.size(); ++i) index_[tensors_[i].name] = i;
}

Gguf::~Gguf() {
    for (auto & m : maps_) {
        if (m.addr) munmap(m.addr, m.size);
        if (m.fd >= 0) close(m.fd);
    }
}

void Gguf::open_part(const std::string & path, bool first) {
    Mapping m;
    m.fd = open(path.c_str(), O_RDONLY);
    if (m.fd < 0) throw std::runtime_error("gguf: cannot open " + path);
    struct stat st;
    fstat(m.fd, &st);
    m.size = (size_t) st.st_size;
    m.addr = mmap(nullptr, m.size, PROT_READ, MAP_PRIVATE, m.fd, 0);
    if (m.addr == MAP_FAILED) {
        close(m.fd);
        throw std::runtime_error("gguf: cannot map " + path);
    }
    maps_.push_back(m);

    const uint8_t * base = (const uint8_t *) m.addr;
    Cursor c{base, base + m.size};
    if (c.get<uint32_t>() != 0x46554747u) throw std::runtime_error("gguf: bad magic in " + path);
    const uint32_t version = c.get<uint32_t>();
    if (version < 2 || version > 3) throw std::runtime_error("gguf: unsupported version");
    const uint64_t n_tensors = c.get<uint64_t>();
    const uint64_t n_kv = c.get<uint64_t>();

    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = c.str();
        const uint32_t t = c.get<uint32_t>();
        GValue v = read_value(c, t);
        if (key == "general.alignment") alignment = std::get<uint64_t>(v);
        if (first) kv_[key] = std::move(v); // metadata of the other parts repeats the first
    }

    struct Info {
        GTensor t;
        uint64_t offset;
    };
    std::vector<Info> infos(n_tensors);
    for (auto & in : infos) {
        in.t.name = c.str();
        const uint32_t nd = c.get<uint32_t>();
        in.t.dims.resize(nd);
        for (auto & d : in.t.dims) d = c.get<uint64_t>();
        in.t.type = (GType) c.get<uint32_t>();
        in.offset = c.get<uint64_t>();
    }
    const uint64_t header = (uint64_t) (c.p - base);
    const uint64_t data0 = (header + alignment - 1) / alignment * alignment;
    for (auto & in : infos) {
        const Layout l = layout(in.t.type);
        const uint64_t n = in.t.elements();
        if (n % l.block) throw std::runtime_error("gguf: tensor " + in.t.name + " is not a whole number of blocks");
        in.t.nbytes = n / l.block * l.bytes;
        if (data0 + in.offset + in.t.nbytes > m.size) throw std::runtime_error("gguf: tensor " + in.t.name + " runs past the file");
        in.t.data = base + data0 + in.offset;
        tensors_.push_back(std::move(in.t));
    }
}

uint64_t Gguf::u64(const std::string & key) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) throw std::runtime_error("gguf: missing key " + key);
    if (auto p = std::get_if<uint64_t>(&it->second)) return *p;
    if (auto p = std::get_if<int64_t>(&it->second)) return (uint64_t) *p;
    if (auto p = std::get_if<bool>(&it->second)) return *p;
    throw std::runtime_error("gguf: key " + key + " is not an integer");
}
uint64_t Gguf::u64(const std::string & key, uint64_t fallback) const { return has(key) ? u64(key) : fallback; }

double Gguf::f64(const std::string & key) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) throw std::runtime_error("gguf: missing key " + key);
    if (auto p = std::get_if<double>(&it->second)) return *p;
    return (double) u64(key);
}
double Gguf::f64(const std::string & key, double fallback) const { return has(key) ? f64(key) : fallback; }

std::string Gguf::str(const std::string & key, const std::string & fallback) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return fallback;
    if (auto p = std::get_if<std::string>(&it->second)) return *p;
    return fallback;
}

std::vector<uint64_t> Gguf::u64s(const std::string & key) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return {};
    if (auto p = std::get_if<std::vector<uint64_t>>(&it->second)) return *p;
    if (auto p = std::get_if<std::vector<int64_t>>(&it->second)) return std::vector<uint64_t>(p->begin(), p->end());
    return {};
}

const GTensor * Gguf::find(const std::string & name) const {
    auto it = index_.find(name);
    return it == index_.end() ? nullptr : &tensors_[it->second];
}

const GTensor & Gguf::get(const std::string & name) const {
    const GTensor * t = find(name);
    if (!t) throw std::runtime_error("gguf: missing tensor " + name);
    return *t;
}

std::map<GType, size_t> Gguf::bytes_by_type() const {
    std::map<GType, size_t> r;
    for (auto & t : tensors_) r[t.type] += t.nbytes;
    return r;
}

bool can_dequantize(GType t) {
    switch (t) {
        case GType::F32: case GType::F16: case GType::BF16: case GType::Q8_0:
        case GType::Q6_K: case GType::IQ4_NL: case GType::IQ4_XS: case GType::IQ3_S:
        case GType::MXFP4:
            return true;
        default:
            return false;
    }
}

void dequantize(const GTensor & t, uint64_t first, uint64_t count, float * out) {
    switch (t.type) {
        case GType::F32:
            memcpy(out, t.data + first * 4, count * 4);
            return;
        case GType::F16: {
            const uint8_t * p = t.data + first * 2;
            for (uint64_t i = 0; i < count; ++i) {
                uint16_t h;
                memcpy(&h, p + i * 2, 2);
                out[i] = f16_to_f32(h);
            }
            return;
        }
        case GType::BF16: {
            const uint8_t * p = t.data + first * 2;
            for (uint64_t i = 0; i < count; ++i) {
                uint16_t h;
                memcpy(&h, p + i * 2, 2);
                const uint32_t bits = (uint32_t) h << 16;
                memcpy(&out[i], &bits, 4);
            }
            return;
        }
        case GType::Q8_0: {
            // block: float16 scale, 32 signed bytes
            if (first % 32 || count % 32) throw std::runtime_error("gguf: Q8_0 range must be whole blocks");
            const uint8_t * p = t.data + first / 32 * 34;
            for (uint64_t b = 0; b < count / 32; ++b, p += 34) {
                uint16_t h;
                memcpy(&h, p, 2);
                const float d = f16_to_f32(h);
                const int8_t * q = (const int8_t *) (p + 2);
                for (int i = 0; i < 32; ++i) out[b * 32 + i] = d * q[i];
            }
            return;
        }
        case GType::MXFP4: {
            // block of 32: one E8M0 scale byte e, then 16 bytes of two 4-bit E2M1 codes. Byte j
            // holds element j in its low nibble and element j + 16 in its high nibble.
            // value = kMxfp4Values[code] * 2^(e - 128): the table holds the E2M1 values doubled
            // (0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives), so the scale 2^(e - 127) of the
            // format is halved. e = 255 (NaN in the format) is not special, as in the reference
            // decoder (ggml-quants.c, dequantize_row_mxfp4 with GGML_E8M0_TO_FP32_HALF).
            if (first % 32 || count % 32) throw std::runtime_error("gguf: MXFP4 range must be whole blocks");
            const uint8_t * p = t.data + first / 32 * 17;
            for (uint64_t b = 0; b < count / 32; ++b, p += 17, out += 32) {
                const uint32_t e = p[0];
                // 2^(e - 128) as float32 bits: subnormal for e < 2, else exponent field e - 1
                const uint32_t bits = e < 2 ? 0x00200000u << e : (e - 1) << 23;
                float d;
                memcpy(&d, &bits, 4);
                const uint8_t * qs = p + 1;
                for (int j = 0; j < 16; ++j) {
                    out[j] = (float) kMxfp4Values[qs[j] & 0xf] * d;
                    out[j + 16] = (float) kMxfp4Values[qs[j] >> 4] * d;
                }
            }
            return;
        }
        case GType::IQ4_NL: {
            // block of 32: float16 scale, 16 bytes of two 4-bit codebook indices
            if (first % 32 || count % 32) throw std::runtime_error("gguf: IQ4_NL range must be whole blocks");
            const uint8_t * p = t.data + first / 32 * 18;
            for (uint64_t b = 0; b < count / 32; ++b, p += 18, out += 32) {
                uint16_t h;
                memcpy(&h, p, 2);
                const float d = f16_to_f32(h);
                const uint8_t * qs = p + 2;
                for (int j = 0; j < 16; ++j) {
                    out[j] = d * kIq4nlValues[qs[j] & 0xf];
                    out[j + 16] = d * kIq4nlValues[qs[j] >> 4];
                }
            }
            return;
        }
        case GType::IQ4_XS: {
            // block of 256: float16 scale, 16 bits of high scale bits, 4 bytes of low scale
            // nibbles (one 6-bit scale per 32 values), 128 bytes of 4-bit codebook indices
            if (first % 256 || count % 256) throw std::runtime_error("gguf: IQ4_XS range must be whole blocks");
            const uint8_t * p = t.data + first / 256 * 136;
            for (uint64_t b = 0; b < count / 256; ++b, p += 136) {
                uint16_t h, sh;
                memcpy(&h, p, 2);
                memcpy(&sh, p + 2, 2);
                const float d = f16_to_f32(h);
                const uint8_t * sl = p + 4;
                const uint8_t * qs = p + 8;
                for (int ib = 0; ib < 8; ++ib, qs += 16, out += 32) {
                    const int ls = ((sl[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((sh >> 2 * ib) & 3) << 4);
                    const float dl = d * (float) (ls - 32);
                    for (int j = 0; j < 16; ++j) {
                        out[j] = dl * kIq4nlValues[qs[j] & 0xf];
                        out[j + 16] = dl * kIq4nlValues[qs[j] >> 4];
                    }
                }
            }
            return;
        }
        case GType::IQ3_S: {
            // block of 256: float16 scale, 64 bytes of grid indices (low 8 bits), 8 bytes
            // with their 9th bits, 32 bytes of signs, 4 bytes of 4-bit scales (one per 32)
            if (first % 256 || count % 256) throw std::runtime_error("gguf: IQ3_S range must be whole blocks");
            const uint8_t * p = t.data + first / 256 * 110;
            for (uint64_t b = 0; b < count / 256; ++b, p += 110) {
                uint16_t h;
                memcpy(&h, p, 2);
                const float d = f16_to_f32(h);
                const uint8_t * qs = p + 2;
                const uint8_t * qh = p + 66;
                const uint8_t * signs = p + 74;
                const uint8_t * scales = p + 106;
                for (int ib = 0; ib < 8; ++ib, qs += 8, signs += 4) {
                    const int nib = ib % 2 ? scales[ib / 2] >> 4 : scales[ib / 2] & 0xf;
                    const float db = d * (float) (1 + 2 * nib);
                    for (int l = 0; l < 4; ++l, out += 8) {
                        uint8_t g1[4], g2[4];
                        memcpy(g1, &kIq3sGrid[qs[2 * l + 0] | ((qh[ib] << (8 - 2 * l)) & 256)], 4);
                        memcpy(g2, &kIq3sGrid[qs[2 * l + 1] | ((qh[ib] << (7 - 2 * l)) & 256)], 4);
                        for (int j = 0; j < 4; ++j) {
                            out[j] = db * g1[j] * (signs[l] & kSignMask[j] ? -1.0f : 1.0f);
                            out[j + 4] = db * g2[j] * (signs[l] & kSignMask[j + 4] ? -1.0f : 1.0f);
                        }
                    }
                }
            }
            return;
        }
        case GType::Q6_K: {
            // block of 256: 128 bytes of low nibbles, 64 bytes of high 2-bit pairs, 16 signed
            // 8-bit scales (one per 16 values), float16 scale
            if (first % 256 || count % 256) throw std::runtime_error("gguf: Q6_K range must be whole blocks");
            const uint8_t * p = t.data + first / 256 * 210;
            for (uint64_t b = 0; b < count / 256; ++b, p += 210) {
                const uint8_t * ql = p;
                const uint8_t * qh = p + 128;
                const int8_t * sc = (const int8_t *) (p + 192);
                uint16_t h;
                memcpy(&h, p + 208, 2);
                const float d = f16_to_f32(h);
                for (int n = 0; n < 256; n += 128, out += 128, ql += 64, qh += 32, sc += 8) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 = (int) ((ql[l] & 0xf) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int q2 = (int) ((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int q3 = (int) ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int q4 = (int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        out[l] = d * sc[is + 0] * q1;
                        out[l + 32] = d * sc[is + 2] * q2;
                        out[l + 64] = d * sc[is + 4] * q3;
                        out[l + 96] = d * sc[is + 6] * q4;
                    }
                }
            }
            return;
        }
        default:
            throw std::runtime_error(std::string("gguf: dequantization of ") + gtype_name(t.type) + " is not implemented yet");
    }
}

std::vector<float> to_f32(const GTensor & t) {
    std::vector<float> v(t.elements());
    dequantize(t, 0, v.size(), v.data());
    return v;
}

} // namespace housho::native
