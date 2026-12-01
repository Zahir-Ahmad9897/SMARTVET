// SmartVet phase 2: minimal JNI bridge to llama.cpp (tag v1.1.0) for the on-phone model benchmark.
// One model at a time. Greedy decoding (temperature 0). Text is returned as UTF-8 bytes.
#include <jni.h>
#include <android/log.h>
#include <algorithm>
#include <chrono>
#include <exception>
#include <string>
#include <vector>

#include "llama.h"
#include "common.h"
#include "chat.h"
#include "ggml-backend.h"

#define TAG "smartvet_llm"

static llama_model   * g_model = nullptr;
static llama_context * g_ctx   = nullptr;
static llama_sampler * g_smpl  = nullptr;
static common_chat_templates_ptr g_tmpl;
static double g_stats[5] = {0, 0, 0, 0, 0};   // prompt tokens, prompt ms, generated tokens, generation ms, first-token ms

static void log_cb(enum ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_WARN) __android_log_print(ANDROID_LOG_WARN, TAG, "%s", text);
}
static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static std::string jstr(JNIEnv * env, jstring s) {
    const char * c = env->GetStringUTFChars(s, nullptr);
    std::string r(c);
    env->ReleaseStringUTFChars(s, c);
    return r;
}
static jbyteArray jbytes(JNIEnv * env, const std::string & s) {
    jbyteArray a = env->NewByteArray((jsize) s.size());
    env->SetByteArrayRegion(a, 0, (jsize) s.size(), (const jbyte *) s.data());
    return a;
}
static void free_all() {
    if (g_smpl)  { llama_sampler_free(g_smpl); g_smpl = nullptr; }
    g_tmpl.reset();
    if (g_ctx)   { llama_free(g_ctx); g_ctx = nullptr; }
    if (g_model) { llama_model_free(g_model); g_model = nullptr; }
}

extern "C" JNIEXPORT jstring JNICALL
Java_org_smartvet_app_Llm_nInit(JNIEnv * env, jobject, jstring libDir) {
    llama_log_set(log_cb, nullptr);
    std::string d = jstr(env, libDir);
    ggml_backend_load_all_from_path(d.c_str());
    llama_backend_init();
    return env->NewStringUTF(llama_print_system_info());
}

extern "C" JNIEXPORT jstring JNICALL
Java_org_smartvet_app_Llm_nLoad(JNIEnv * env, jobject, jstring path, jint nCtx, jint nThreads) {
    free_all();
    std::string p = jstr(env, path);
    g_model = llama_model_load_from_file(p.c_str(), llama_model_default_params());
    if (!g_model) return env->NewStringUTF("model load failed (not a GGUF file, or not supported by this llama.cpp)");
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) nCtx; cp.n_batch = 512; cp.n_ubatch = 512;
    cp.n_threads = nThreads; cp.n_threads_batch = nThreads;
    g_ctx = llama_init_from_model(g_model, cp);
    if (!g_ctx) { free_all(); return env->NewStringUTF("context init failed (out of memory?)"); }
    g_smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(g_smpl, llama_sampler_init_greedy());
    try {
        g_tmpl = common_chat_templates_init(g_model, "");
    } catch (const std::exception & e) {
        free_all();
        return env->NewStringUTF((std::string("chat template error: ") + e.what()).c_str());
    }
    return env->NewStringUTF("");
}

extern "C" JNIEXPORT jstring JNICALL
Java_org_smartvet_app_Llm_nDesc(JNIEnv * env, jobject) {
    if (!g_model) return env->NewStringUTF("");
    char d[128];
    llama_model_desc(g_model, d, sizeof(d));
    std::string s = std::string(d) + ", " + std::to_string(llama_model_n_params(g_model) / 1000000) + "M params, "
                  + std::to_string(llama_model_size(g_model) / (1024 * 1024)) + " MiB";
    return env->NewStringUTF(s.c_str());
}

// Synthetic speed test (like llama-bench): prompt processing of pp tokens, then tg single-token steps.
// Returns {prompt tokens/s, generation tokens/s}.
extern "C" JNIEXPORT jdoubleArray JNICALL
Java_org_smartvet_app_Llm_nBench(JNIEnv * env, jobject, jint pp, jint tg, jint threads) {
    double out[2] = {-1, -1};
    if (g_ctx) {
        llama_set_n_threads(g_ctx, threads, threads);
        common_batch batch(g_ctx);
        llama_memory_clear(llama_get_memory(g_ctx), false);
        for (int i = 0; i < pp; i++) batch.add(0, i, 0, false);
        batch.set_output(batch.size() - 1, true);
        double t0 = now_ms();
        int rc = llama_process(g_ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        double t1 = now_ms();
        llama_memory_clear(llama_get_memory(g_ctx), false);
        double t2 = now_ms();
        int ok = 0;
        for (int i = 0; i < tg; i++) {
            batch.clear();
            batch.add(0, i, 0, true);
            if (llama_process(g_ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) break;
            ok++;
        }
        double t3 = now_ms();
        llama_memory_clear(llama_get_memory(g_ctx), false);
        if (rc == 0) out[0] = pp / ((t1 - t0) / 1000.0);
        if (ok == tg) out[1] = tg / ((t3 - t2) / 1000.0);
    }
    jdoubleArray a = env->NewDoubleArray(2);
    env->SetDoubleArrayRegion(a, 0, 2, out);
    return a;
}

// true if s does not end in the middle of a UTF-8 character
static bool utf8_complete(const std::string & s) {
    for (int k = 1; k <= 4 && k <= (int) s.size(); k++) {
        unsigned char c = (unsigned char) s[s.size() - k];
        if ((c & 0xC0) == 0x80) continue;                        // continuation byte
        int need = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : 4;
        return k >= need;
    }
    return true;
}

// One question, fresh context: chat template (thinking off) -> prompt -> greedy answer (max maxTok tokens).
// sink (may be null): Llm.Sink; onText(all text so far as UTF-8) is called after each token; false = stop.
extern "C" JNIEXPORT jbyteArray JNICALL
Java_org_smartvet_app_Llm_nGenerate(JNIEnv * env, jobject, jstring jsys, jstring juser, jint maxTok, jint threads, jobject sink) {
    for (double & s : g_stats) s = 0;
    if (!g_ctx) return jbytes(env, "ERROR: no model loaded");
    const llama_vocab * vocab = llama_model_get_vocab(g_model);
    llama_set_n_threads(g_ctx, threads, threads);

    common_chat_templates_inputs in;
    common_chat_msg ms; ms.role = "system"; ms.content = jstr(env, jsys);
    common_chat_msg mu; mu.role = "user";   mu.content = jstr(env, juser);
    in.messages = {ms, mu};
    in.add_generation_prompt = true;
    in.use_jinja = true;
    in.enable_thinking = false;
    in.add_bos = llama_vocab_get_add_bos(vocab);   // template BOS is dropped; the tokenizer adds it
    std::string prompt;
    try {
        prompt = common_chat_templates_apply(g_tmpl.get(), in).prompt.str();
    } catch (const std::exception &) {
        try {
            in.use_jinja = false;
            prompt = common_chat_templates_apply(g_tmpl.get(), in).prompt.str();
        } catch (const std::exception & e2) {
            return jbytes(env, std::string("ERROR: chat template: ") + e2.what());
        }
    }
    std::vector<llama_token> toks = common_tokenize(vocab, prompt, true, true);
    const int n = (int) toks.size();
    if (n + maxTok > (int) llama_n_ctx(g_ctx)) return jbytes(env, "ERROR: prompt too long for the context");

    llama_memory_clear(llama_get_memory(g_ctx), true);
    llama_sampler_reset(g_smpl);
    common_batch batch(g_ctx);
    const int B = 512;
    double t0 = now_ms();
    for (int i = 0; i < n; i += B) {
        batch.clear();
        const int m = std::min(B, n - i);
        for (int j = 0; j < m; j++) batch.add(toks[i + j], i + j, 0, i + j == n - 1);
        if (llama_process(g_ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) return jbytes(env, "ERROR: prompt decode failed");
    }
    jmethodID onText = nullptr;
    if (sink) onText = env->GetMethodID(env->GetObjectClass(sink), "onText", "([B)Z");
    double t1 = now_ms(), tFirst = t1;
    std::string out;
    int pos = n, gen = 0;
    while (gen < maxTok) {
        llama_token t = llama_sampler_sample(g_smpl, g_ctx, -1);
        if (gen == 0) tFirst = now_ms();
        if (llama_vocab_is_eog(vocab, t)) break;
        out += common_token_to_piece(vocab, t, false);
        gen++;
        if (onText && utf8_complete(out)) {
            jbyteArray a = jbytes(env, out);
            jboolean go = env->CallBooleanMethod(sink, onText, a);
            env->DeleteLocalRef(a);
            if (env->ExceptionCheck()) { env->ExceptionClear(); break; }
            if (!go) break;
        }
        batch.clear();
        batch.add(t, pos++, 0, true);
        if (llama_process(g_ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) break;
    }
    double t2 = now_ms();
    g_stats[0] = n; g_stats[1] = t1 - t0; g_stats[2] = gen; g_stats[3] = t2 - t1; g_stats[4] = tFirst - t0;
    return jbytes(env, out);
}

extern "C" JNIEXPORT jdoubleArray JNICALL
Java_org_smartvet_app_Llm_nStats(JNIEnv * env, jobject) {
    jdoubleArray a = env->NewDoubleArray(5);
    env->SetDoubleArrayRegion(a, 0, 5, g_stats);
    return a;
}

extern "C" JNIEXPORT void JNICALL
Java_org_smartvet_app_Llm_nUnload(JNIEnv *, jobject) { free_all(); }
