#include "tokenizer.h"
#include <algorithm>
#include <cstdio>
#include <climits>

static std::string codepoint_to_utf8(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back((char)cp);
    } else if (cp < 0x800) {
        s.push_back((char)(0xC0 | (cp >> 6)));
        s.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back((char)(0xE0 | (cp >> 12)));
        s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back((char)(0x80 | (cp & 0x3F)));
    }
    return s;
}

void Qwen4Tokenizer::init_byte_tables() {
    bool is_direct[256] = {};
    for (int b = 33; b <= 126; ++b) is_direct[b] = true;
    for (int b = 161; b <= 172; ++b) is_direct[b] = true;
    for (int b = 174; b <= 255; ++b) is_direct[b] = true;

    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = is_direct[b] ? (uint32_t)b : (uint32_t)(256 + extra++);
        std::string u = codepoint_to_utf8(cp);
        byte_to_unicode_[b] = u;
        unicode_to_byte_[u] = (uint8_t)b;
    }
}

bool Qwen4Tokenizer::load(const GGUFFile& gguf) {
    init_byte_tables();

    auto it_tok = gguf.kv_arr_str.find("tokenizer.ggml.tokens");
    if (it_tok == gguf.kv_arr_str.end() || it_tok->second.empty()) {
        std::fprintf(stderr, "[tok] Missing tokenizer.ggml.tokens in GGUF\n");
        return false;
    }
    vocab_ = it_tok->second;
    token_to_id_.reserve(vocab_.size() * 2);

    const std::vector<int32_t>* ttypes = nullptr;
    auto it_tt = gguf.kv_arr_i32.find("tokenizer.ggml.token_type");
    if (it_tt != gguf.kv_arr_i32.end() && it_tt->second.size() == vocab_.size()) {
        ttypes = &it_tt->second;
    }

    for (size_t i = 0; i < vocab_.size(); ++i) {
        token_to_id_[vocab_[i]] = (int32_t)i;
        bool is_special = false;
        if (ttypes && ((*ttypes)[i] == 3 || (*ttypes)[i] == 4)) is_special = true;
        if (vocab_[i].size() >= 4 && vocab_[i].rfind("<|", 0) == 0 &&
            vocab_[i].substr(vocab_[i].size() - 2) == "|>") {
            is_special = true;
        }
        if (is_special && !vocab_[i].empty()) {
            special_tokens_.push_back({vocab_[i], (int32_t)i});
        }
    }
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    auto it_m = gguf.kv_arr_str.find("tokenizer.ggml.merges");
    if (it_m != gguf.kv_arr_str.end()) {
        merge_ranks_.reserve(it_m->second.size() * 2);
        for (size_t i = 0; i < it_m->second.size(); ++i) {
            merge_ranks_[it_m->second[i]] = (int32_t)i;
        }
    }

    eos_id_ = (int32_t)gguf.get_u32("tokenizer.ggml.eos_token_id", 248046);
    pad_id_ = (int32_t)gguf.get_u32("tokenizer.ggml.padding_token_id", 248044);
    auto it_end = token_to_id_.find("<|im_end|>");
    if (it_end != token_to_id_.end()) im_end_id_ = it_end->second;

    return true;
}

// Lightweight GPT-2/Qwen4 pre-tokenizer splitter (handles spaces+words, digits, punctuation, newlines)
static std::vector<std::string> pretokenize_qwen(const std::string& s) {
    std::vector<std::string> out;
    size_t i = 0, n = s.size();
    auto is_ascii_alpha = [](unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); };
    auto is_ascii_digit = [](unsigned char c) { return c >= '0' && c <= '9'; };
    auto is_ws_nonl = [](unsigned char c) { return c == ' ' || c == '\t'; };
    auto is_nl = [](unsigned char c) { return c == '\r' || c == '\n'; };

    while (i < n) {
        unsigned char c = (unsigned char)s[i];
        // Newlines
        if (is_nl(c)) {
            size_t j = i + 1;
            while (j < n && is_nl((unsigned char)s[j])) j++;
            out.push_back(s.substr(i, j - i));
            i = j;
            continue;
        }
        // Single digit (Qwen splits digits individually!)
        if (is_ascii_digit(c)) {
            out.push_back(s.substr(i, 1));
            i++;
            continue;
        }
        // Optional single leading space + word or punctuation
        size_t start = i;
        if (c == ' ' && i + 1 < n) {
            unsigned char nx = (unsigned char)s[i + 1];
            if (is_ascii_alpha(nx) || nx >= 0x80) {
                size_t j = i + 1;
                while (j < n) {
                    unsigned char cj = (unsigned char)s[j];
                    if (is_ascii_alpha(cj) || cj >= 0x80) j++;
                    else break;
                }
                out.push_back(s.substr(start, j - start));
                i = j;
                continue;
            }
            if (!is_ws_nonl(nx) && !is_nl(nx) && !is_ascii_digit(nx)) {
                size_t j = i + 1;
                while (j < n) {
                    unsigned char cj = (unsigned char)s[j];
                    if (!is_ascii_alpha(cj) && !is_ascii_digit(cj) && !is_ws_nonl(cj) && !is_nl(cj) && cj < 0x80) j++;
                    else break;
                }
                out.push_back(s.substr(start, j - start));
                i = j;
                continue;
            }
        }
        // Word (letters or UTF-8 multibyte)
        if (is_ascii_alpha(c) || c >= 0x80) {
            size_t j = i + 1;
            while (j < n) {
                unsigned char cj = (unsigned char)s[j];
                if (is_ascii_alpha(cj) || cj >= 0x80) j++;
                else break;
            }
            out.push_back(s.substr(start, j - start));
            i = j;
            continue;
        }
        // Whitespace run (keep trailing space for next word if applicable)
        if (is_ws_nonl(c)) {
            size_t j = i + 1;
            while (j < n && is_ws_nonl((unsigned char)s[j])) j++;
            if (j < n && !is_nl((unsigned char)s[j]) && (j - i) > 1) j--;
            out.push_back(s.substr(start, j - start));
            i = j;
            continue;
        }
        // Punctuation run
        size_t j = i + 1;
        while (j < n) {
            unsigned char cj = (unsigned char)s[j];
            if (!is_ascii_alpha(cj) && !is_ascii_digit(cj) && !is_ws_nonl(cj) && !is_nl(cj) && cj < 0x80) j++;
            else break;
        }
        out.push_back(s.substr(start, j - start));
        i = j;
    }
    return out;
}

std::vector<int32_t> Qwen4Tokenizer::bpe_encode_chunk(const std::string& chunk) const {
    if (chunk.empty()) return {};
    std::vector<std::string> syms;
    syms.reserve(chunk.size());
    for (unsigned char b : chunk) {
        syms.push_back(byte_to_unicode_[b]);
    }

    while (syms.size() >= 2) {
        int best_rank = INT_MAX;
        size_t best_idx = 0;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            std::string pair = syms[i] + " " + syms[i + 1];
            auto it = merge_ranks_.find(pair);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_rank == INT_MAX) break;
        syms[best_idx] += syms[best_idx + 1];
        syms.erase(syms.begin() + (ptrdiff_t)(best_idx + 1));
    }

    std::vector<int32_t> ids;
    ids.reserve(syms.size());
    for (const auto& s : syms) {
        auto it = token_to_id_.find(s);
        if (it != token_to_id_.end()) {
            ids.push_back(it->second);
        } else {
            // Byte fallback
            for (unsigned char b : s) {
                auto it2 = token_to_id_.find(byte_to_unicode_[b]);
                if (it2 != token_to_id_.end()) ids.push_back(it2->second);
            }
        }
    }
    return ids;
}

std::vector<int32_t> Qwen4Tokenizer::encode(const std::string& text, bool parse_special) const {
    std::vector<int32_t> ids;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t next_sp = std::string::npos;
        int32_t sp_id = -1;
        size_t sp_len = 0;
        if (parse_special) {
            for (const auto& kv : special_tokens_) {
                size_t f = text.find(kv.first, pos);
                if (f != std::string::npos && (f < next_sp || (f == next_sp && kv.first.size() > sp_len))) {
                    next_sp = f;
                    sp_id = kv.second;
                    sp_len = kv.first.size();
                    if (next_sp == pos) break;
                }
            }
        }
        std::string seg = (next_sp == std::string::npos) ? text.substr(pos) : text.substr(pos, next_sp - pos);
        if (!seg.empty()) {
            auto chunks = pretokenize_qwen(seg);
            for (const auto& ch : chunks) {
                auto sub = bpe_encode_chunk(ch);
                ids.insert(ids.end(), sub.begin(), sub.end());
            }
        }
        if (next_sp == std::string::npos) break;
        ids.push_back(sp_id);
        pos = next_sp + sp_len;
    }
    return ids;
}

std::string Qwen4Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || id >= (int32_t)vocab_.size()) return "";
    const std::string& tok = vocab_[id];
    // Special tokens like <|im_end|> return verbatim
    if (tok.size() >= 4 && tok.rfind("<|", 0) == 0 && tok.substr(tok.size() - 2) == "|>") {
        return tok;
    }
    std::string out;
    out.reserve(tok.size());
    size_t i = 0;
    while (i < tok.size()) {
        unsigned char c = (unsigned char)tok[i];
        size_t len = 1;
        if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        if (i + len > tok.size()) len = tok.size() - i;
        std::string ch = tok.substr(i, len);
        auto it = unicode_to_byte_.find(ch);
        if (it != unicode_to_byte_.end()) {
            out.push_back((char)it->second);
        } else {
            out += ch;
        }
        i += len;
    }
    return out;
}

std::string Qwen4Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) out += decode_token(id);
    return out;
}

std::string Qwen4Tokenizer::format_chat(const std::string& user_msg,
                                        const std::string& system_msg,
                                        bool enable_thinking) const {
    std::string s;
    if (!system_msg.empty()) {
        s += "<|im_start|>system\n" + system_msg + "<|im_end|>\n";
    }
    s += "<|im_start|>user\n" + user_msg + "<|im_end|>\n";
    s += "<|im_start|>assistant\n";
    if (!enable_thinking) {
        s += "<think>\n\n</think>\n\n";
    }
    return s;
}
