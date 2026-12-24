#pragma once
#include "ggml_quants.h"
#include <string>
#include <vector>
#include <unordered_map>
#include <cstdint>

struct GGUFTensorInfo {
    std::string name;
    int32_t     n_dims = 0;
    int64_t     ne[4] = {1, 1, 1, 1};
    GGMLType    type = GGML_TYPE_F32;
    uint64_t    offset = 0;      // relative to data_offset in its shard
    int         shard_idx = 0;   // index into GGUFFile::shards
    size_t      nbytes = 0;
};

struct GGUFShard {
    std::string path;
    int         fd = -1;
    uint8_t*    mapped = nullptr;
    size_t      file_size = 0;
    uint64_t    data_offset = 0;
    bool        use_mmap = true;
};

struct GGUFFile {
    std::vector<GGUFShard> shards;
    std::unordered_map<std::string, GGUFTensorInfo> tensors;

    // Typed KV maps for metadata + tokenizer
    std::unordered_map<std::string, uint32_t>    kv_u32;
    std::unordered_map<std::string, int32_t>     kv_i32;
    std::unordered_map<std::string, uint64_t>    kv_u64;
    std::unordered_map<std::string, float>       kv_f32;
    std::unordered_map<std::string, bool>        kv_bool;
    std::unordered_map<std::string, std::string> kv_str;

    std::unordered_map<std::string, std::vector<uint32_t>>    kv_arr_u32;
    std::unordered_map<std::string, std::vector<int32_t>>     kv_arr_i32;
    std::unordered_map<std::string, std::vector<uint64_t>>    kv_arr_u64;
    std::unordered_map<std::string, std::vector<bool>>        kv_arr_bool;
    std::unordered_map<std::string, std::vector<std::string>> kv_arr_str;

    ~GGUFFile();

    // Open one or more split GGUF shards (e.g., shard 1 main model + shard 2 engram table)
    bool open_shard(const std::string& path, bool use_mmap = true, bool madvise_random = false);

    const GGUFTensorInfo* find_tensor(const std::string& name) const;
    // Direct pointer if mmap'd, else nullptr
    const uint8_t* tensor_ptr(const GGUFTensorInfo& ti) const;
    // Read slice of tensor bytes via pread (or memcpy from mmap), thread-safe!
    bool read_tensor_slice(const GGUFTensorInfo& ti, size_t byte_offset, void* dst, size_t nbytes) const;
    // Advise OS to drop page cache for a tensor range after uploading to GPU
    void drop_page_cache(const GGUFTensorInfo& ti) const;
    // Advise OS to drop page cache for a single expert slice (prevents RAM pool + OS page cache doubling & swap thrash!)
    void drop_slice_page_cache(const GGUFTensorInfo& ti, size_t byte_offset, size_t nbytes) const;

    uint32_t get_u32(const std::string& k, uint32_t def = 0) const;
    int32_t  get_i32(const std::string& k, int32_t def = 0) const;
    float    get_f32(const std::string& k, float def = 0.0f) const;
    std::string get_str(const std::string& k, const std::string& def = "") const;
};
