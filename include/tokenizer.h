#pragma once
#include "gguf.h"
#include <string>
#include <vector>
#include <unordered_map>
#include <cstdint>

class Qwen4Tokenizer {
public:
    bool load(const GGUFFile& gguf);

    std::vector<int32_t> encode(const std::string& text, bool parse_special = true) const;
    std::string decode_token(int32_t id) const;
    std::string decode(const std::vector<int32_t>& ids) const;

    // Format a single user turn using Qwen4 ChatML template
    std::string format_chat(const std::string& user_msg,
                            const std::string& system_msg = "",
                            bool enable_thinking = false) const;

    int32_t eos_id() const { return eos_id_; }
    int32_t pad_id() const { return pad_id_; }
    int32_t im_end_id() const { return im_end_id_; }
    int32_t vocab_size() const { return (int32_t)vocab_.size(); }

private:
    std::vector<std::string> vocab_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> merge_ranks_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_; // sorted longest-first

    std::string byte_to_unicode_[256];
    std::unordered_map<std::string, uint8_t> unicode_to_byte_;

    int32_t eos_id_ = 248046;
    int32_t pad_id_ = 248044;
    int32_t im_end_id_ = 248046;

    void init_byte_tables();
    std::vector<int32_t> bpe_encode_chunk(const std::string& chunk) const;
};
