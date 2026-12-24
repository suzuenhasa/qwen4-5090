#include "gguf.h"
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace {

class BufReader {
public:
    BufReader(int fd) : fd_(fd) {
        buf_.resize(1 << 20); // 1 MB buffered reader for fast header parsing even over 9P
    }

    uint64_t pos() const { return file_pos_ - (end_ - cur_); }

    void read_bytes(void* dst, size_t n) {
        uint8_t* out = (uint8_t*)dst;
        while (n > 0) {
            if (cur_ == end_) {
                ssize_t r = pread(fd_, buf_.data(), buf_.size(), (off_t)file_pos_);
                if (r <= 0) throw std::runtime_error("Unexpected EOF reading GGUF header");
                file_pos_ += (uint64_t)r;
                cur_ = 0;
                end_ = (size_t)r;
            }
            size_t avail = end_ - cur_;
            size_t take = n < avail ? n : avail;
            std::memcpy(out, buf_.data() + cur_, take);
            cur_ += take;
            out += take;
            n -= take;
        }
    }

    void skip(size_t n) {
        size_t avail = end_ - cur_;
        if (n <= avail) {
            cur_ += n;
        } else {
            n -= avail;
            cur_ = end_ = 0;
            file_pos_ += n;
        }
    }

    template <typename T>
    T read_pod() {
        T v;
        read_bytes(&v, sizeof(T));
        return v;
    }

    std::string read_str() {
        uint64_t len = read_pod<uint64_t>();
        std::string s(len, '\0');
        if (len > 0) read_bytes(&s[0], len);
        return s;
    }

private:
    int fd_;
    std::vector<uint8_t> buf_;
    size_t cur_ = 0;
    size_t end_ = 0;
    uint64_t file_pos_ = 0;
};

enum GGUFValType : uint32_t {
    GGUF_T_UINT8   = 0,
    GGUF_T_INT8    = 1,
    GGUF_T_UINT16  = 2,
    GGUF_T_INT16   = 3,
    GGUF_T_UINT32  = 4,
    GGUF_T_INT32   = 5,
    GGUF_T_FLOAT32 = 6,
    GGUF_T_BOOL    = 7,
    GGUF_T_STRING  = 8,
    GGUF_T_ARRAY   = 9,
    GGUF_T_UINT64  = 10,
    GGUF_T_INT64   = 11,
    GGUF_T_FLOAT64 = 12,
};

void skip_val(BufReader& rd, uint32_t t) {
    switch (t) {
        case GGUF_T_UINT8: case GGUF_T_INT8: case GGUF_T_BOOL: rd.skip(1); break;
        case GGUF_T_UINT16: case GGUF_T_INT16: rd.skip(2); break;
        case GGUF_T_UINT32: case GGUF_T_INT32: case GGUF_T_FLOAT32: rd.skip(4); break;
        case GGUF_T_UINT64: case GGUF_T_INT64: case GGUF_T_FLOAT64: rd.skip(8); break;
        case GGUF_T_STRING: { uint64_t l = rd.read_pod<uint64_t>(); rd.skip(l); break; }
        case GGUF_T_ARRAY: {
            uint32_t et = rd.read_pod<uint32_t>();
            uint64_t cnt = rd.read_pod<uint64_t>();
            if (et == GGUF_T_UINT8 || et == GGUF_T_INT8 || et == GGUF_T_BOOL) rd.skip(cnt);
            else if (et == GGUF_T_UINT16 || et == GGUF_T_INT16) rd.skip(cnt * 2);
            else if (et == GGUF_T_UINT32 || et == GGUF_T_INT32 || et == GGUF_T_FLOAT32) rd.skip(cnt * 4);
            else if (et == GGUF_T_UINT64 || et == GGUF_T_INT64 || et == GGUF_T_FLOAT64) rd.skip(cnt * 8);
            else { for (uint64_t i = 0; i < cnt; ++i) skip_val(rd, et); }
            break;
        }
        default: throw std::runtime_error("Unknown GGUF value type");
    }
}

} // namespace

GGUFFile::~GGUFFile() {
    for (auto& s : shards) {
        if (s.mapped && s.mapped != MAP_FAILED) munmap(s.mapped, s.file_size);
        if (s.fd >= 0) close(s.fd);
    }
}

bool GGUFFile::open_shard(const std::string& path, bool use_mmap, bool madvise_random) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        std::fprintf(stderr, "[gguf] Failed to open %s\n", path.c_str());
        return false;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        close(fd);
        return false;
    }

    BufReader rd(fd);
    char magic[4];
    rd.read_bytes(magic, 4);
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        std::fprintf(stderr, "[gguf] Invalid magic in %s\n", path.c_str());
        close(fd);
        return false;
    }
    uint32_t version = rd.read_pod<uint32_t>();
    uint64_t n_tensors = rd.read_pod<uint64_t>();
    uint64_t n_kv = rd.read_pod<uint64_t>();
    if (version < 2 || version > 3) {
        std::fprintf(stderr, "[gguf] Unsupported version %u in %s\n", version, path.c_str());
        close(fd);
        return false;
    }

    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = rd.read_str();
        uint32_t vtype = rd.read_pod<uint32_t>();
        if (vtype == GGUF_T_UINT32) {
            uint32_t v = rd.read_pod<uint32_t>();
            kv_u32[key] = v;
            if (key == "general.alignment") alignment = v;
        } else if (vtype == GGUF_T_INT32) {
            kv_i32[key] = rd.read_pod<int32_t>();
        } else if (vtype == GGUF_T_UINT64) {
            kv_u64[key] = rd.read_pod<uint64_t>();
        } else if (vtype == GGUF_T_FLOAT32) {
            kv_f32[key] = rd.read_pod<float>();
        } else if (vtype == GGUF_T_BOOL) {
            kv_bool[key] = rd.read_pod<uint8_t>() != 0;
        } else if (vtype == GGUF_T_STRING) {
            kv_str[key] = rd.read_str();
        } else if (vtype == GGUF_T_ARRAY) {
            uint32_t et = rd.read_pod<uint32_t>();
            uint64_t cnt = rd.read_pod<uint64_t>();
            bool keep = (key == "tokenizer.ggml.tokens" ||
                         key == "tokenizer.ggml.merges" ||
                         key == "tokenizer.ggml.token_type" ||
                         key.rfind("qwen4exp.", 0) == 0);
            if (keep && et == GGUF_T_STRING) {
                auto& vec = kv_arr_str[key];
                vec.reserve(cnt);
                for (uint64_t j = 0; j < cnt; ++j) vec.push_back(rd.read_str());
            } else if (keep && et == GGUF_T_UINT32) {
                auto& vec = kv_arr_u32[key];
                vec.resize(cnt);
                rd.read_bytes(vec.data(), cnt * 4);
            } else if (keep && et == GGUF_T_INT32) {
                auto& vec = kv_arr_i32[key];
                vec.resize(cnt);
                rd.read_bytes(vec.data(), cnt * 4);
            } else if (keep && et == GGUF_T_UINT64) {
                auto& vec = kv_arr_u64[key];
                vec.resize(cnt);
                rd.read_bytes(vec.data(), cnt * 8);
            } else if (keep && et == GGUF_T_BOOL) {
                auto& vec = kv_arr_bool[key];
                vec.resize(cnt);
                std::vector<uint8_t> tmp(cnt);
                rd.read_bytes(tmp.data(), cnt);
                for (uint64_t j = 0; j < cnt; ++j) vec[j] = tmp[j] != 0;
            } else {
                if (et == GGUF_T_UINT8 || et == GGUF_T_INT8 || et == GGUF_T_BOOL) rd.skip(cnt);
                else if (et == GGUF_T_UINT16 || et == GGUF_T_INT16) rd.skip(cnt * 2);
                else if (et == GGUF_T_UINT32 || et == GGUF_T_INT32 || et == GGUF_T_FLOAT32) rd.skip(cnt * 4);
                else if (et == GGUF_T_UINT64 || et == GGUF_T_INT64 || et == GGUF_T_FLOAT64) rd.skip(cnt * 8);
                else { for (uint64_t j = 0; j < cnt; ++j) skip_val(rd, et); }
            }
        } else {
            skip_val(rd, vtype);
        }
    }

    int shard_idx = (int)shards.size();
    std::vector<GGUFTensorInfo> shard_tensors;
    shard_tensors.reserve(n_tensors);

    for (uint64_t i = 0; i < n_tensors; ++i) {
        GGUFTensorInfo ti;
        ti.name = rd.read_str();
        ti.n_dims = (int32_t)rd.read_pod<uint32_t>();
        for (int d = 0; d < ti.n_dims && d < 4; ++d) {
            ti.ne[d] = (int64_t)rd.read_pod<uint64_t>();
        }
        for (int d = 4; d < ti.n_dims; ++d) (void)rd.read_pod<uint64_t>();
        ti.type = (GGMLType)rd.read_pod<uint32_t>();
        ti.offset = rd.read_pod<uint64_t>();
        ti.shard_idx = shard_idx;
        int64_t n_rows = ti.ne[1] * ti.ne[2] * ti.ne[3];
        ti.nbytes = ggml_row_nbytes(ti.type, ti.ne[0]) * (size_t)n_rows;
        shard_tensors.push_back(std::move(ti));
    }

    uint64_t hdr_end = rd.pos();
    uint64_t data_offset = ((hdr_end + alignment - 1) / alignment) * alignment;

    GGUFShard sh;
    sh.path = path;
    sh.fd = fd;
    sh.file_size = (size_t)st.st_size;
    sh.data_offset = data_offset;
    sh.use_mmap = use_mmap;

    if (use_mmap) {
        void* p = mmap(nullptr, sh.file_size, PROT_READ, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) {
            std::fprintf(stderr, "[gguf] mmap failed for %s, falling back to pread\n", path.c_str());
            sh.use_mmap = false;
            sh.mapped = nullptr;
        } else {
            sh.mapped = (uint8_t*)p;
            if (madvise_random) {
                madvise(sh.mapped, sh.file_size, MADV_RANDOM);
            }
        }
    }
    shards.push_back(sh);

    for (auto& ti : shard_tensors) {
        tensors[ti.name] = std::move(ti);
    }
    return true;
}

const GGUFTensorInfo* GGUFFile::find_tensor(const std::string& name) const {
    auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : &it->second;
}

const uint8_t* GGUFFile::tensor_ptr(const GGUFTensorInfo& ti) const {
    const auto& sh = shards[ti.shard_idx];
    if (!sh.mapped) return nullptr;
    return sh.mapped + sh.data_offset + ti.offset;
}

bool GGUFFile::read_tensor_slice(const GGUFTensorInfo& ti, size_t byte_offset, void* dst, size_t nbytes) const {
    const auto& sh = shards[ti.shard_idx];
    uint64_t off = sh.data_offset + ti.offset + byte_offset;
    if (off + nbytes > sh.file_size) return false;
    if (sh.mapped) {
        std::memcpy(dst, sh.mapped + off, nbytes);
        return true;
    }
    uint8_t* out = (uint8_t*)dst;
    size_t rem = nbytes;
    while (rem > 0) {
        ssize_t r = pread(sh.fd, out, rem, (off_t)off);
        if (r <= 0) return false;
        out += r;
        off += (uint64_t)r;
        rem -= (size_t)r;
    }
    return true;
}

void GGUFFile::drop_page_cache(const GGUFTensorInfo& ti) const {
    const auto& sh = shards[ti.shard_idx];
    uint64_t off = sh.data_offset + ti.offset;
    posix_fadvise(sh.fd, (off_t)off, (off_t)ti.nbytes, POSIX_FADV_DONTNEED);
    if (sh.mapped) {
        uintptr_t p0 = (uintptr_t)(sh.mapped + off);
        uintptr_t aligned = p0 & ~uintptr_t(4095);
        size_t len = (size_t)((p0 + ti.nbytes) - aligned);
        madvise((void*)aligned, len, MADV_DONTNEED);
    }
}

void GGUFFile::drop_slice_page_cache(const GGUFTensorInfo& ti, size_t byte_offset, size_t nbytes) const {
    const auto& sh = shards[ti.shard_idx];
    if (sh.mapped || sh.fd < 0) return;
    uint64_t off = sh.data_offset + ti.offset + byte_offset;
    posix_fadvise(sh.fd, (off_t)off, (off_t)nbytes, POSIX_FADV_DONTNEED);
}

uint32_t GGUFFile::get_u32(const std::string& k, uint32_t def) const {
    auto it = kv_u32.find(k);
    return it == kv_u32.end() ? def : it->second;
}
int32_t GGUFFile::get_i32(const std::string& k, int32_t def) const {
    auto it = kv_i32.find(k);
    return it == kv_i32.end() ? def : it->second;
}
float GGUFFile::get_f32(const std::string& k, float def) const {
    auto it = kv_f32.find(k);
    return it == kv_f32.end() ? def : it->second;
}
std::string GGUFFile::get_str(const std::string& k, const std::string& def) const {
    auto it = kv_str.find(k);
    return it == kv_str.end() ? def : it->second;
}
