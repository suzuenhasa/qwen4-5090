#include "qwen4_model.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>
#include <iostream>
#include <sstream>
#include <sys/socket.h>
#include <netinet/in.h>
#include <unistd.h>

static void print_usage(const char* prog) {
    std::printf(
        "qwen4-5090 — Pure-VRAM Blackwell (sm_120) CUDA C++17 Engine for Qwen4-35B-A3B\n"
        "Usage: %s --model <shard1.gguf> [options]\n"
        "Options:\n"
        "  --model <path>         Path to Qwen4-35B-A3B shard 1 GGUF (required)\n"
        "  --engram <path>        Path to shard 2 Engram table GGUF (auto-detected if omitted)\n"
        "  --dflash <path>        Path to Qwen4-35B-A3B-DFlash2 GGUF (100%% GPU speculative drafter)\n"
        "  --dflash-conf <0..1>   Cumulative confidence cutoff (default: 0.25, 0=fixed K)\n"
        "  --draft-k <1..7>       Max draft tokens per step (default: 7)\n"
        "  --no-dflash            Disable DFlash2 speculative decoding (M=1 reference)\n"
        "  --no-engram            Disable Engram n-gram lookup\n"
        "  --no-vram-engram       Keep 10.7 GiB Engram table on host mmap instead of VRAM\n"
        "  --prompt <text>        Run single prompt completion\n"
        "  --raw                  Do not wrap prompt in ChatML template\n"
        "  --think                Enable <think> reasoning mode\n"
        "  --chat                 Interactive multi-turn CLI chat\n"
        "  --serve <port>         Run OpenAI-compatible HTTP server (/v1/chat/completions)\n"
        "  --bench                Run RTX 5090 warm benchmark suite (M=1 vs DFlash2 conf sweep + parity)\n"
        "  --bench-unseen         Run 4-domain unseen-prompt benchmark + 384/384 exact greedy check\n"
        "  --max-tokens <N>       Max generated tokens (default: 128)\n"
        "  --max-ctx <N>          Max context length (default: 8192)\n"
        "  --temp <T>             Sampling temperature (default: 0.0 greedy)\n"
        "  --profile              Print per-stage millisecond breakdown\n",
        prog);
}

static std::string auto_find_engram(const std::string& shard1) {
    std::string needle = "-00001-of-00002.gguf";
    size_t pos = shard1.rfind(needle);
    if (pos != std::string::npos) {
        std::string cand = shard1.substr(0, pos) + "-00002-of-00002.gguf";
        if (access(cand.c_str(), R_OK) == 0) return cand;
    }
    return "";
}

static void print_stats(const GenerateStats& st, const char* label) {
    double pf_tps  = st.prefill_ms > 0 ? (1000.0 * st.prompt_tokens / st.prefill_ms) : 0.0;
    double dec_tps = st.decode_ms  > 0 ? (1000.0 * st.gen_tokens    / st.decode_ms)  : 0.0;
    std::printf("\n[%s] Prefill: %d tok in %.2f ms (%.1f tok/s) | Decode: %d tok in %.2f ms (%.2f tok/s)\n",
                label, st.prompt_tokens, st.prefill_ms, pf_tps, st.gen_tokens, st.decode_ms, dec_tps);
    if (st.spec_steps > 0) {
        double mean_acc = 1.0 + (double)st.spec_accepted / (double)st.spec_steps;
        double acc_pct  = st.spec_drafted > 0 ? (100.0 * st.spec_accepted / st.spec_drafted) : 0.0;
        std::printf("[%s] DFlash2: %d steps | %d/%d drafts accepted (%.1f%%) | mean %.2f tok/step\n",
                    label, st.spec_steps, st.spec_accepted, st.spec_drafted, acc_pct, mean_acc);
    }
    if (st.profile.n_calls > 0) {
        double n = (double)st.profile.n_calls;
        std::printf("[%s] Per-step (%d steps): Embd/PLE=%.2f | HC=%.2f | Attn/GDN=%.2f | MoE=%.2f | LMHead=%.2f | DFlash2=%.2f | Replay=%.2f ms\n",
                    label, st.profile.n_calls,
                    st.profile.embd_ple_ms / n, st.profile.hc_ms / n,
                    st.profile.attn_gdn_ms / n, st.profile.moe_ms / n,
                    st.profile.lm_head_ms / n,  st.profile.dflash_ms / n,
                    st.profile.replay_ms / n);
    }
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if ((unsigned char)c >= 0x20) out.push_back(c);
    }
    return out;
}

static std::string extract_json_field(const std::string& body, const std::string& key) {
    std::string needle = "\"" + key + "\"";
    size_t p = body.rfind(needle);
    if (p == std::string::npos) return "";
    p = body.find(':', p + needle.size());
    if (p == std::string::npos) return "";
    p = body.find('"', p + 1);
    if (p == std::string::npos) return "";
    p++;
    std::string res;
    while (p < body.size()) {
        if (body[p] == '\\' && p + 1 < body.size()) {
            char nx = body[p + 1];
            if (nx == 'n') res.push_back('\n');
            else if (nx == 't') res.push_back('\t');
            else res.push_back(nx);
            p += 2;
        } else if (body[p] == '"') {
            break;
        } else {
            res.push_back(body[p++]);
        }
    }
    return res;
}

static void run_http_server(Qwen4Model& model, int port, const GenerateOptions& base_opts, bool enable_thinking) {
    int srv = socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons((uint16_t)port);
    if (bind(srv, (sockaddr*)&addr, sizeof(addr)) < 0 || listen(srv, 8) < 0) {
        std::fprintf(stderr, "[serve] Failed to bind port %d\n", port);
        close(srv);
        return;
    }
    std::printf("[serve] Listening on http://127.0.0.1:%d/v1/chat/completions\n", port);
    std::fflush(stdout);

    while (true) {
        int cli = accept(srv, nullptr, nullptr);
        if (cli < 0) continue;
        std::string req;
        char buf[4096];
        ssize_t n = recv(cli, buf, sizeof(buf) - 1, 0);
        if (n > 0) { buf[n] = '\0'; req.assign(buf, (size_t)n); }
        size_t hdr_end = req.find("\r\n\r\n");
        std::string body = (hdr_end != std::string::npos) ? req.substr(hdr_end + 4) : "";
        std::string user_msg = extract_json_field(body, "content");
        if (user_msg.empty()) user_msg = extract_json_field(body, "prompt");

        std::string reply;
        GenerateStats st;
        if (!user_msg.empty()) {
            std::string chat = model.tokenizer().format_chat(user_msg, "", enable_thinking);
            auto ids = model.tokenizer().encode(chat, true);
            GenerateOptions gopts = base_opts;
            gopts.stream_stdout = false;
            auto out_ids = model.generate(ids, gopts, st);
            reply = model.tokenizer().decode(out_ids);
            print_stats(st, "serve");
        }

        std::ostringstream oss;
        oss << "{\"id\":\"qwen4-5090\",\"object\":\"chat.completion\",\"model\":\"Qwen4-35B-A3B\","
            << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
            << json_escape(reply) << "\"},\"finish_reason\":\"stop\"}],"
            << "\"usage\":{\"prompt_tokens\":" << st.prompt_tokens
            << ",\"completion_tokens\":" << st.gen_tokens
            << ",\"decode_tok_s\":" << (st.decode_ms > 0 ? 1000.0 * st.gen_tokens / st.decode_ms : 0.0) << "}}";
        std::string json = oss.str();

        std::ostringstream resp;
        resp << "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
             << json.size() << "\r\nConnection: close\r\n\r\n" << json;
        std::string rstr = resp.str();
        (void)send(cli, rstr.data(), rstr.size(), 0);
        close(cli);
    }
}

int main(int argc, char** argv) {
    std::string model_path;
    std::string engram_path;
    std::string dflash_path;
    std::string prompt;
    bool raw_prompt      = false;
    bool enable_thinking = false;
    bool chat_mode       = false;
    bool bench_mode      = false;
    bool bench_unseen    = false;
    bool allow_vram_engram = true;
    int  serve_port      = 0;
    int  max_ctx         = 8192;

    GenerateOptions opts;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need_arg = [&](const char* name) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", name); std::exit(1); }
            return argv[++i];
        };
        if (a == "--model") model_path = need_arg("--model");
        else if (a == "--engram") engram_path = need_arg("--engram");
        else if (a == "--dflash") { dflash_path = need_arg("--dflash"); opts.use_dflash = true; }
        else if (a == "--dflash-conf") opts.dflash_min_conf = (float)std::atof(need_arg("--dflash-conf").c_str());
        else if (a == "--draft-k") opts.draft_k = std::atoi(need_arg("--draft-k").c_str());
        else if (a == "--no-dflash") opts.use_dflash = false;
        else if (a == "--no-engram") opts.use_engram = false;
        else if (a == "--no-vram-engram") allow_vram_engram = false;
        else if (a == "--prompt") prompt = need_arg("--prompt");
        else if (a == "--raw") raw_prompt = true;
        else if (a == "--think") enable_thinking = true;
        else if (a == "--chat") chat_mode = true;
        else if (a == "--bench") bench_mode = true;
        else if (a == "--bench-unseen") bench_unseen = true;
        else if (a == "--serve") serve_port = std::atoi(need_arg("--serve").c_str());
        else if (a == "--max-tokens") opts.max_tokens = std::atoi(need_arg("--max-tokens").c_str());
        else if (a == "--max-ctx") max_ctx = std::atoi(need_arg("--max-ctx").c_str());
        else if (a == "--temp") opts.temperature = (float)std::atof(need_arg("--temp").c_str());
        else if (a == "--profile") opts.profile = true;
        else if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
    }

    if (model_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }
    if (engram_path.empty() && opts.use_engram) {
        engram_path = auto_find_engram(model_path);
    }

    Qwen4Model model;
    if (!model.load(model_path, engram_path, max_ctx, dflash_path, allow_vram_engram)) {
        std::fprintf(stderr, "Failed to load Qwen4 model.\n");
        return 1;
    }

    if (serve_port > 0) {
        run_http_server(model, serve_port, opts, enable_thinking);
        return 0;
    }

    if (bench_mode) {
        const std::string bench_prompt =
            "Write a concise C++17 implementation of a lock-free ring buffer with atomic head and tail indices, and explain memory ordering.";
        std::string chat = model.tokenizer().format_chat(
            bench_prompt, "You are a helpful systems programmer.", false);
        auto ids = model.tokenizer().encode(chat, true);

        // Warmup CUDA Graph captures (1 pass M=1 + 1 pass DFlash2)
        {
            GenerateOptions wu = opts;
            wu.max_tokens = 16;
            wu.stream_stdout = false;
            wu.temperature = 0.0f;
            wu.use_dflash = false;
            GenerateStats ws;
            model.generate(ids, wu, ws);
            if (model.has_dflash()) {
                wu.use_dflash = true;
                wu.dflash_min_conf = 0.0f;
                model.generate(ids, wu, ws);
            }
        }

        std::printf("\n=== PURE-VRAM RTX 5090 BENCHMARK (%d prompt tok, %d output tok) ===\n",
                    (int)ids.size(), opts.max_tokens);
        GenerateOptions o1 = opts;
        o1.temperature = 0.0f;
        o1.stream_stdout = false;
        o1.use_dflash = false;
        GenerateStats st_ref;
        auto ref_toks = model.generate(ids, o1, st_ref);
        print_stats(st_ref, "M=1 Reference (1-Graph)");

        if (model.has_dflash()) {
            const float confs[] = {0.0f, 0.10f, 0.20f, 0.25f, 0.35f, 0.50f};
            for (float c : confs) {
                GenerateOptions od = opts;
                od.temperature = 0.0f;
                od.stream_stdout = false;
                od.use_dflash = true;
                od.dflash_min_conf = c;
                // Warm graph for this conf
                GenerateStats st_w;
                od.max_tokens = 16;
                model.generate(ids, od, st_w);
                od.max_tokens = opts.max_tokens;
                GenerateStats st_d;
                auto d_toks = model.generate(ids, od, st_d);
                int match = 0;
                int lim = (int)std::min(ref_toks.size(), d_toks.size());
                for (int i = 0; i < lim; ++i) if (ref_toks[i] == d_toks[i]) match++;
                char lbl[64];
                if (c <= 0.0f) std::snprintf(lbl, sizeof(lbl), "DFlash2 Fixed K=%d", od.draft_k);
                else           std::snprintf(lbl, sizeof(lbl), "DFlash2 C=%.2f", c);
                print_stats(st_d, lbl);
                std::printf("[%s] Greedy parity vs M=1: %d/%d %s\n",
                            lbl, match, lim, (match == lim) ? "EXACT" : "DIFF");
            }
        }
        return 0;
    }

    if (bench_unseen) {
        const std::vector<std::pair<const char*, const char*>> domains = {
            {"Unseen-OCP",  "Derive the dimensionless coupling parameter Gamma for a two-dimensional one-component plasma (2D OCP) and explain the KTHNY melting transition via the hexatic phase."},
            {"Unseen-Py",   "Write a clean Python asyncio TCP proxy with bounded queue backpressure, graceful task cancellation, and connection timeouts."},
            {"Unseen-GWAS", "Explain how linkage disequilibrium, haplotype phasing, and imputation work in genome-wide association studies (GWAS), and why MHC/HLA regions are harder to impute."},
            {"Unseen-Hist", "Analyze the interacting causes of the Late Bronze Age collapse around 1200 BCE across the Eastern Mediterranean, comparing Mycenaean Greece, the Hittite Empire, and New Kingdom Egypt."}
        };

        std::vector<std::vector<int32_t>> enc(domains.size());
        for (size_t i = 0; i < domains.size(); ++i) {
            std::string c = model.tokenizer().format_chat(domains[i].second, "", false);
            enc[i] = model.tokenizer().encode(c, true);
        }

        // Warm static CUDA Graphs once on a separate C++ warmup prompt
        {
            std::string wc = model.tokenizer().format_chat(
                "Write a concise C++17 SPSC ring buffer.", "", false);
            auto wids = model.tokenizer().encode(wc, true);
            GenerateOptions wu = opts;
            wu.max_tokens = 24;
            wu.stream_stdout = false;
            wu.temperature = 0.0f;
            wu.use_dflash = false;
            GenerateStats ws;
            model.generate(wids, wu, ws);
            if (model.has_dflash()) {
                wu.use_dflash = true;
                wu.dflash_min_conf = 0.0f;
                model.generate(wids, wu, ws);
            }
        }

        struct PolicySpec { const char* name; bool use_dflash; float conf; };
        std::vector<PolicySpec> policies = {
            {"No-Spec (M=1 Ref)", false, 0.0f},
        };
        if (model.has_dflash()) {
            policies.push_back({"DFlash2 Fixed K=7", true, 0.0f});
            policies.push_back({"DFlash2 C=0.15",    true, 0.15f});
            policies.push_back({"DFlash2 C=0.25",    true, 0.25f});
            policies.push_back({"DFlash2 C=0.35",    true, 0.35f});
            policies.push_back({"DFlash2 C=0.50",    true, 0.50f});
        }

        std::vector<std::vector<int32_t>> ref_outputs(domains.size());
        std::printf("\n=== PURE-VRAM 4-DOMAIN UNSEEN-PROMPT BENCHMARK (%d tok/prompt = %d tok) ===\n",
                    opts.max_tokens, opts.max_tokens * 4);

        for (size_t pi = 0; pi < policies.size(); ++pi) {
            const auto& pol = policies[pi];
            double tot_ms = 0.0;
            int tot_tok = 0, tot_match = 0, tot_steps = 0, tot_drafted = 0, tot_acc = 0;
            std::printf("\n--- Policy: %s ---\n", pol.name);
            for (size_t di = 0; di < domains.size(); ++di) {
                GenerateOptions go = opts;
                go.temperature     = 0.0f;
                go.stream_stdout   = false;
                go.use_dflash      = pol.use_dflash;
                go.dflash_min_conf = pol.conf;
                GenerateStats st;
                auto out = model.generate(enc[di], go, st);
                if (pi == 0) ref_outputs[di] = out;

                int match = 0;
                int lim = (int)std::min(ref_outputs[di].size(), out.size());
                for (int k = 0; k < lim; ++k) if (ref_outputs[di][k] == out[k]) match++;
                double tps = st.decode_ms > 0 ? (1000.0 * st.gen_tokens / st.decode_ms) : 0.0;
                std::printf("  %-12s: %6.2f tok/s (%d tok in %.1f ms) | match %d/%d\n",
                            domains[di].first, tps, st.gen_tokens, st.decode_ms, match, lim);
                tot_ms      += st.decode_ms;
                tot_tok     += st.gen_tokens;
                tot_match   += match;
                tot_steps   += st.spec_steps;
                tot_drafted += st.spec_drafted;
                tot_acc     += st.spec_accepted;
            }
            double agg_tps = tot_ms > 0 ? (1000.0 * tot_tok / tot_ms) : 0.0;
            double acc_pct = tot_drafted > 0 ? (100.0 * tot_acc / tot_drafted) : 0.0;
            double mean_tp = tot_steps > 0 ? (1.0 + (double)tot_acc / tot_steps) : 1.0;
            std::printf("  AGGREGATE   : %6.2f tok/s (%d tok in %.1f ms) | accept %.1f%% (%.2f tok/step) | match %d/%d\n",
                        agg_tps, tot_tok, tot_ms, acc_pct, mean_tp, tot_match, tot_tok);
        }
        return 0;
    }

    if (chat_mode) {
        std::printf("\nInteractive Qwen4-35B-A3B Chat (Pure-VRAM RTX 5090). Type 'exit' to quit.\n");
        std::string line;
        while (true) {
            std::printf("\nYou> ");
            std::fflush(stdout);
            if (!std::getline(std::cin, line) || line == "exit" || line == "quit") break;
            if (line.empty()) continue;
            std::string chat = model.tokenizer().format_chat(line, "", enable_thinking);
            auto ids = model.tokenizer().encode(chat, true);
            std::printf("Qwen4> ");
            std::fflush(stdout);
            GenerateStats st;
            model.generate(ids, opts, st);
            print_stats(st, "chat");
        }
        return 0;
    }

    if (prompt.empty()) {
        prompt = "Explain in three crisp sentences how Gated DeltaNet differs from standard Softmax Attention.";
    }
    std::string text = raw_prompt ? prompt : model.tokenizer().format_chat(prompt, "", enable_thinking);
    auto ids = model.tokenizer().encode(text, true);
    GenerateStats st;
    model.generate(ids, opts, st);
    print_stats(st, "prompt");
    return 0;
}
