// Standalone local VLM HTTP engine built on MNN LLM + LLM_SUPPORT_VISION.
// Designed to be invoked as a child process by LocalDream's BackendService:
//   ./libvlm_core.so --model_dir /data/.../models/<id> --port 8081 [--listen_all]
//
// Contract with the Kotlin gateway:
//   GET  /health -> 200 {"status":"ok"}  (bound ONLY after model load succeeds)
//   POST /chat   -> body: {"messages":[{"role":...,"content":"..."}],
//                         "images":[{"id":"img0","b64":"..."}],
//                         "max_tokens":512, "temperature":0.7, "top_p":0.8}
//                 resp: 200 {"content":"...","prompt_tokens":N,"completion_tokens":M}
//                         400/500 {"error":"..."}
//
// The engine is intentionally stateless per HTTP request: OpenAI `messages`
// carries the full conversation history, so KV cache is reset per request.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include <llm/llm.hpp>
#include <MNN/expr/Expr.hpp>
#include <MNN/expr/NeuralNetWorkOp.hpp>
#include "httplib.h"
#include "json.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

namespace {

using MNN::Transformer::Llm;
using MNN::Transformer::LlmStatus;
using MNN::Transformer::MultimodalPrompt;
using MNN::Transformer::PromptImagePart;
using json = nlohmann::json;

constexpr size_t MAX_IMAGE_BYTES = 20u * 1024u * 1024u; // 20 MB decoded per image
constexpr int MAX_REQUEST_IMAGES = 8;

bool g_ready = false;

struct Args {
    std::string model_dir;
    int port = 8081;
    bool listen_all = false;
};

std::string trim(const std::string &s) {
    size_t start = 0;
    while (start < s.size() && (s[start] == ' ' || s[start] == '\t' || s[start] == '\r' || s[start] == '\n')) {
        ++start;
    }
    size_t end = s.size();
    while (end > start &&
           (s[end - 1] == ' ' || s[end - 1] == '\t' || s[end - 1] == '\r' || s[end - 1] == '\n')) {
        --end;
    }
    return s.substr(start, end - start);
}

bool parseArgs(int argc, char **argv, Args &out) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model_dir" && i + 1 < argc) {
            out.model_dir = argv[++i];
        } else if (a == "--port" && i + 1 < argc) {
            out.port = std::atoi(argv[++i]);
        } else if (a == "--listen_all") {
            out.listen_all = true;
        } else if (a == "--type" && i + 1 < argc) {
            std::string t = argv[++i]; // tolerate "--type vlm" from callers
            (void)t;
        } else {
            std::cerr << "Unknown or incomplete argument: " << a << std::endl;
            return false;
        }
    }
    if (out.model_dir.empty()) {
        std::cerr << "--model_dir is required" << std::endl;
        return false;
    }
    if (out.port < 1024 || out.port > 65535) {
        std::cerr << "Invalid --port: " << out.port << std::endl;
        return false;
    }
    return true;
}

bool base64Decode(const std::string &in, std::vector<uint8_t> &out) {
    static const int8_t table[256] = {
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -2, -2, -1, -1, -2, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 62, -1, -1, -1, 63,
        52, 53, 54, 55, 56, 57, 58, 59, 60, 61, -1, -1, -1, -1, -1, -1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
        15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, -1, -1, -1, -1, -1,
        -1, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40,
        41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    };
    out.clear();
    out.reserve(in.size() * 3 / 4);
    int val = 0;
    int valb = -8;
    size_t useful = 0;
    for (unsigned char c : in) {
        int8_t t = table[c];
        if (t == -2) continue; // whitespace
        if (c == '=') {
            ++useful;
            break;
        }
        if (t < 0) return false;
        ++useful;
        val = (val << 6) | t;
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return !out.empty() && out.size() <= MAX_IMAGE_BYTES;
}

MNN::Express::VARP bgrToVarp(const uint8_t *bgr, int width, int height) {
    MNN::Express::VARP var = MNN::Express::_Input(
        {height, width, 3}, MNN::Express::NHWC, halide_type_of<uint8_t>());
    uint8_t *dst = var->writeMap<uint8_t>();
    std::memcpy(dst, bgr, static_cast<size_t>(width) * height * 3u);
    return var;
}

bool decodeImageToBgr(const std::string &b64, MNN::Express::VARP &outVar, std::string &err) {
    std::vector<uint8_t> bytes;
    if (!base64Decode(b64, bytes)) {
        err = "invalid or oversized base64 image data";
        return false;
    }
    int w = 0, h = 0, channels = 0;
    stbi_uc *pixels = stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &channels, 3);
    if (!pixels || w <= 0 || h <= 0) {
        err = std::string("stb_image failed to decode image: ") + (stbi_failure_reason() ? stbi_failure_reason() : "unknown");
        if (pixels) stbi_image_free(pixels);
        return false;
    }
    std::vector<uint8_t> bgr(static_cast<size_t>(w) * h * 3u);
    for (size_t i = 0; i < bgr.size(); i += 3) {
        bgr[i] = pixels[i + 2];     // B (qwen2VisionProcess converts BGR->RGB)
        bgr[i + 1] = pixels[i + 1]; // G
        bgr[i + 2] = pixels[i];     // R
    }
    stbi_image_free(pixels);
    outVar = bgrToVarp(bgr.data(), w, h);
    return true;
}

// Explicit ChatML assembly works for BOTH legacy tokenizer.txt packages
// (no jinja block in config.json) and newer jinja-based exports.
std::string buildChatMlPrompt(const json &messages, const std::string &defaultSystem) {
    std::string prompt;
    bool hasSystem = false;
    for (const auto &m : messages) {
        if (m.value("role", "") == "system") {
            hasSystem = true;
            break;
        }
    }
    if (!hasSystem && !defaultSystem.empty()) {
        prompt += "<|im_start|>system\n" + defaultSystem + "<|im_end|>\n";
    }
    for (const auto &m : messages) {
        std::string role = m.value("role", "user");
        std::string content = m.value("content", "");
        prompt += "<|im_start|>" + role + "\n" + content + "<|im_end|>\n";
    }
    prompt += "<|im_start|>assistant\n";
    return prompt;
}

std::string stripTrailingStops(std::string s) {
    const std::vector<std::string> tails = {"<|im_end|>", "<|endoftext|>"};
    bool changed = true;
    while (changed) {
        changed = false;
        std::string t = trim(s);
        for (const auto &tail : tails) {
            if (t.size() >= tail.size() && t.compare(t.size() - tail.size(), tail.size(), tail) == 0) {
                s = t.substr(0, t.size() - tail.size());
                changed = true;
            }
        }
    }
    return trim(s);
}

void respondJson(httplib::Response &res, int status, const json &body) {
    res.status = status;
    res.set_content(body.dump(), "application/json");
}

void registerChatEndpoint(httplib::Server &svr, Llm *llm) {
    auto llmMutex = std::make_shared<std::mutex>();
    // Capture base config once so per-request sampler overrides never leak
    // into subsequent requests that omit those fields.
    const std::string baseConfig = llm->dump_config();
    std::string defaultSystem;
    try {
        auto cfgJson = json::parse(baseConfig);
        defaultSystem = cfgJson.value("system_prompt", "You are a helpful assistant.");
    } catch (...) {
        defaultSystem = "You are a helpful assistant.";
    }

    svr.Post("/chat", [llmMutex, llm, baseConfig, defaultSystem](const httplib::Request &req, httplib::Response &res) {
        std::lock_guard<std::mutex> lock(*llmMutex);

        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception &e) {
            respondJson(res, 400, json{{"error", std::string("invalid JSON: ") + e.what()}});
            return;
        }

        if (!body.contains("messages") || !body["messages"].is_array() || body["messages"].empty()) {
            respondJson(res, 400, json{{"error", "'messages' must be a non-empty array"}});
            return;
        }

        MultimodalPrompt mp;
        std::vector<MNN::Express::VARP> keepAlive; // own image buffers during inference
        mp.images.clear();
        int imageCount = 0;
        try {
            if (body.contains("images") && body["images"].is_array()) {
                for (const auto &entry : body["images"]) {
                    if (imageCount >= MAX_REQUEST_IMAGES) {
                        respondJson(res, 400, json{{"error", "too many images in one request"}});
                        return;
                    }
                    std::string id = entry.value("id", "img" + std::to_string(imageCount));
                    std::string b64 = entry.value("b64", "");
                    MNN::Express::VARP var;
                    std::string err;
                    if (!decodeImageToBgr(b64, var, err)) {
                        respondJson(res, 400, json{{"error", "image '" + id + "': " + err}});
                        return;
                    }
                    keepAlive.push_back(var);
                    PromptImagePart part;
                    part.image_data = var;
                    part.width = 0; // let MNN read dims from VARP (height,width)
                    part.height = 0;
                    mp.images[id] = part;
                    ++imageCount;
                }
            }

            mp.prompt_template = buildChatMlPrompt(body["messages"], defaultSystem);
        } catch (const std::exception &e) {
            respondJson(res, 400, json{{"error", std::string("malformed messages: ") + e.what()}});
            return;
        }

        int maxTokens = 512;
        if (body.contains("max_tokens") && body["max_tokens"].is_number_integer()) {
            maxTokens = body["max_tokens"].get<int>();
        }
        maxTokens = std::max(1, std::min(maxTokens, 2048));

        // Encode while holding mutex: fills Omni's vision embeddings & mRoPE positions.
        std::vector<int> inputIds = llm->tokenizer_encode(mp);
        if (inputIds.empty()) {
            llm->reset();
            respondJson(res, 500, json{{"error", "MNN tokenizer_encode returned 0 tokens"}});
            return;
        }

        // Reset KV cache and sampler overrides for a clean stateless call.
        llm->reset();
        llm->set_config(baseConfig);
        json samplerOverride = json::object();
        if (body.contains("temperature") && body["temperature"].is_number()) {
            samplerOverride["temperature"] = std::max(0.0, std::min(2.0, body["temperature"].get<double>()));
        }
        if (body.contains("top_p") && body["top_p"].is_number()) {
            samplerOverride["top_p"] = std::max(0.01, std::min(1.0, body["top_p"].get<double>()));
        }
        if (!samplerOverride.empty()) {
            llm->set_config(samplerOverride.dump());
        }

        std::ostringstream oss;
        auto started = std::chrono::steady_clock::now();
        llm->response(inputIds, &oss, "", maxTokens);
        auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - started).count();

        const auto *ctx = llm->getContext();
        std::string text = stripTrailingStops(oss.str());
        LlmStatus status = ctx ? ctx->status : LlmStatus::INTERNAL_ERROR;
        int promptTokens = ctx ? ctx->prompt_len : static_cast<int>(inputIds.size());
        int completionTokens = ctx ? static_cast<int>(ctx->output_tokens.size()) : 0;
        llm->reset();

        std::cout << "VLM chat done: prompt_tokens=" << promptTokens
                  << " completion_tokens=" << completionTokens
                  << " elapsed_ms=" << elapsedMs
                  << " status=" << static_cast<int>(status) << std::endl;

        if (status == LlmStatus::INTERNAL_ERROR || status == LlmStatus::NOT_LOADED) {
            respondJson(res, 500, json{{"error", "MNN generation failed with internal error"}});
            return;
        }
        if (text.empty()) {
            respondJson(res, 500, json{{"error", "MNN generation produced empty text"}});
            return;
        }

        respondJson(res, 200, json{
            {"content", text},
            {"prompt_tokens", promptTokens},
            {"completion_tokens", completionTokens},
        });
    });
}

} // namespace

int main(int argc, char **argv) {
    Args args;
    if (!parseArgs(argc, argv, args)) {
        return 2;
    }

    std::string configPath = args.model_dir + "/config.json";
    std::cout << "VLM loading config: " << configPath << std::endl;
    std::unique_ptr<Llm, decltype(&Llm::destroy)> llm(Llm::createLLM(configPath), &Llm::destroy);
    if (!llm) {
        std::cerr << "Llm::createLLM returned null" << std::endl;
        return 3;
    }
    if (!llm->load()) {
        std::cerr << "Llm::load() failed for " << configPath << std::endl;
        return 4;
    }

    std::string listenAddr = args.listen_all ? "0.0.0.0" : "127.0.0.1";
    httplib::Server svr;
    svr.set_default_headers({
        {"Access-Control-Allow-Origin", "*"},
        {"Access-Control-Allow-Methods", "GET, POST, OPTIONS"},
        {"Access-Control-Allow-Headers", "Content-Type"},
    });
    svr.Options(R"(.*)", [](const httplib::Request &, httplib::Response &res) {
        res.status = 204;
    });
    svr.Get("/health", [](const httplib::Request &, httplib::Response &res) {
        respondJson(res, 200, json{{"status", "ok"}});
    });

    registerChatEndpoint(svr, llm.get());

    std::cout << "VLM engine ready, listening on " << listenAddr << ":" << args.port << std::endl;
    g_ready = true;
    bool ok = svr.listen(listenAddr.c_str(), args.port);
    g_ready = false;
    return ok ? 0 : 1;
}
