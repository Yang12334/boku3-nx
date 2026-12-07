#include "rsx_shader_dksh.h"

#define u128 nx_u128
#define s128 nx_s128
#include <switch.h>
#undef u128
#undef s128

#include <glslang/Public/ShaderLang.h>
#include <glslang/Public/ResourceLimits.h>
#include <SPIRV/GlslangToSpv.h>

#include <spirv_glsl.hpp>
#include "uam_api.h"

extern "C" int ps3_nx_has_core3(void);

#include <sys/stat.h>

#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <exception>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

/*
 * RSX HLSL -> SPIR-V (glslang) -> GLSL 460 (SPIRV-Cross) -> DKSH (uam).
 *
 * All three stages run on ONE dedicated 8 MiB worker thread:
 *   - glslang's recursive HLSL parser and Mesa's GLSL front end in uam both
 *     need several MiB of stack, far beyond the 128 KiB libnx default;
 *   - neither library is documented as thread-safe, so a single thread owns
 *     all their process state (InitializeProcess / FinalizeProcess too).
 *
 * The RSX fragment decompiler declares `Texture2D rsx_tex[16]` and
 * `SamplerState rsx_samp[16]`. SPIRV-Cross cannot turn ARRAYS of separate
 * samplers into plain-GLSL combined samplers (it throws "Attempting to use
 * arrays or structs of separate samplers"), and uam only speaks plain GLSL.
 * Every index the decompiler emits is a literal, so the arrays are rewritten
 * into 16 scalar resources before glslang ever sees the text.
 */

namespace {

constexpr size_t kUamStackSize = 8u << 20;
constexpr int    kUamPrio      = 0x25;
constexpr const char* kCacheDir      = "sdmc:/switch/boku3-nx/shader_cache";
constexpr const char* kRomfsCacheDir = "romfs:/shader_cache";
constexpr const char* kFailDir       = "sdmc:/switch/boku3-nx/shader_fail";
/* Bump whenever the translation changes so stale SD-card DKSH files miss. */
constexpr const char* kCacheSalt = "boku3-dksh-v4";

bool try_load_dksh_file(const char* path, std::vector<uint8_t>& out_dksh)
{
    FILE* cf = fopen(path, "rb");
    if (!cf) return false;
    bool ok = false;
    if (fseek(cf, 0, SEEK_END) == 0) {
        long sz = ftell(cf);
        fseek(cf, 0, SEEK_SET);
        if (sz > 24 && sz < (4 << 20)) {
            out_dksh.resize(static_cast<size_t>(sz));
            if (fread(out_dksh.data(), 1, out_dksh.size(), cf) == out_dksh.size() &&
                memcmp(out_dksh.data(), "DKSH", 4) == 0) {
                ok = true;
            }
        }
    }
    fclose(cf);
    if (!ok) out_dksh.clear();
    return ok;
}

struct UamJob {
    int stage = 0;
    bool from_hlsl = false;
    std::string src;
    bool done = false;
    bool ok   = false;
    std::vector<uint8_t> dksh;
    std::string glsl;     /* the intermediate GLSL, for failure dumps */
    std::string log;
    std::condition_variable cv;
};

struct UamWorker {
    Thread thread{};
    bool started = false;
    bool stop    = false;
    std::mutex mutex;
    std::condition_variable cv;
    std::deque<UamJob*> queue;
};

UamWorker g_uam;
bool g_glslang_inited = false;   /* worker thread only */

/* ---- HLSL rewrite ------------------------------------------------------- */

void replace_array_decl(std::string& s, const char* needle, const char* type,
                        const char* base, char reg)
{
    const size_t at = s.find(needle);
    if (at == std::string::npos) return;
    size_t ls = s.rfind('\n', at);
    ls = (ls == std::string::npos) ? 0 : ls + 1;
    size_t le = s.find(';', at);
    if (le == std::string::npos) return;
    ++le;
    std::string decl;
    char line[96];
    for (int u = 0; u < 16; u++) {
        snprintf(line, sizeof line, "%s %s_%d : register(%c%d);%s",
                 type, base, u, reg, u, u == 15 ? "" : "\n");
        decl += line;
    }
    s.replace(ls, le - ls, decl);
}

void replace_array_uses(std::string& s, const char* name /* e.g. "rsx_tex" */)
{
    const std::string open = std::string(name) + "[";
    size_t pos = 0;
    while ((pos = s.find(open, pos)) != std::string::npos) {
        /* Only a whole identifier: not e.g. "_rsx_tex[" or "xrsx_tex[". */
        if (pos > 0) {
            const char p = s[pos - 1];
            if (p == '_' || (p >= 'a' && p <= 'z') || (p >= 'A' && p <= 'Z') || (p >= '0' && p <= '9')) {
                pos += open.size();
                continue;
            }
        }
        size_t i = pos + open.size();
        size_t j = i;
        while (j < s.size() && s[j] >= '0' && s[j] <= '9') ++j;
        if (j == i || j >= s.size() || s[j] != ']') {   /* dynamic index: leave it */
            pos = i;
            continue;
        }
        const std::string repl = std::string(name) + "_" + s.substr(i, j - i);
        s.replace(pos, j + 1 - pos, repl);
        pos += repl.size();
    }
}

std::string scalarize_rsx_resources(const char* hlsl)
{
    std::string s(hlsl);
    replace_array_decl(s, "rsx_tex[16] : register(t0);", "Texture2D", "rsx_tex", 't');
    replace_array_decl(s, "rsx_samp[16] : register(s0);", "SamplerState", "rsx_samp", 's');
    replace_array_uses(s, "rsx_tex");
    replace_array_uses(s, "rsx_samp");
    return s;
}

/* ---- the three translation stages (worker thread) ----------------------- */

bool hlsl_to_spirv(int stage, const char* hlsl, std::vector<uint32_t>& out_spv, std::string& out_log)
{
    if (!g_glslang_inited) {
        if (!glslang::InitializeProcess()) {
            out_log = "glslang::InitializeProcess failed";
            return false;
        }
        g_glslang_inited = true;
    }

    const EShLanguage lang = (stage == RSX_DKSH_STAGE_VERTEX) ? EShLangVertex : EShLangFragment;
    const EShMessages msgs = static_cast<EShMessages>(EShMsgSpvRules | EShMsgVulkanRules | EShMsgReadHlsl);

    glslang::TShader shader(lang);
    const char* strings[1] = { hlsl };
    shader.setStrings(strings, 1);
    shader.setEnvInput(glslang::EShSourceHlsl, lang, glslang::EShClientVulkan, 100);
    shader.setEnvClient(glslang::EShClientVulkan, glslang::EShTargetVulkan_1_0);
    shader.setEnvTarget(glslang::EShTargetSpv, glslang::EShTargetSpv_1_0);
    shader.setPreamble("#define RSX_FRAGCOORD_W_IS_RCP 1\n");
    shader.setEntryPoint("main");
    shader.setAutoMapBindings(true);
    shader.setAutoMapLocations(true);
    shader.setShiftBinding(glslang::EResTexture, 16);
    shader.setShiftBinding(glslang::EResSampler, 48);
    /* deko3d clip-space +y already points up (even with OriginUpperLeft),
     * matching the D3D clip coordinates emitted by rsx_vp_decompiler. */

    if (!shader.parse(GetDefaultResources(), 100, false, msgs)) {
        out_log = std::string("HLSL parse: ") + (shader.getInfoLog() ? shader.getInfoLog() : "");
        return false;
    }

    glslang::TProgram program;
    program.addShader(&shader);
    if (!program.link(msgs)) {
        out_log = std::string("HLSL link: ") + (program.getInfoLog() ? program.getInfoLog() : "");
        return false;
    }
    if (!program.mapIO()) {
        out_log = std::string("HLSL mapIO: ") + (program.getInfoLog() ? program.getInfoLog() : "");
        return false;
    }

    spv::SpvBuildLogger logger;
    glslang::SpvOptions opts;
    opts.disableOptimizer = false;
    glslang::GlslangToSpv(*program.getIntermediate(lang), out_spv, &logger, &opts);
    if (out_spv.empty()) {
        out_log = std::string("GlslangToSpv failed: ") + logger.getAllMessages();
        return false;
    }
    return true;
}

bool spirv_to_glsl(const std::vector<uint32_t>& spv, std::string& out_glsl, std::string& out_log)
{
    try {
        spirv_cross::CompilerGLSL comp(spv.data(), spv.size());
        spirv_cross::CompilerGLSL::Options opts;
        opts.version = 460;
        opts.es = false;
        opts.vulkan_semantics = false;   /* uam's front end is GL's */
        comp.set_common_options(opts);

        comp.build_dummy_sampler_for_combined_images();
        comp.build_combined_image_samplers();

        /* The combined sampler takes its TEXTURE's register number, which is
         * the deko3d texture slot dk_be_draw binds unit N to. */
        for (const auto& cis : comp.get_combined_image_samplers()) {
            uint32_t b = 0;
            if (comp.has_decoration(cis.image_id, spv::DecorationBinding)) {
                b = comp.get_decoration(cis.image_id, spv::DecorationBinding);
                if (b >= 16u) b -= 16u;
            }
            if (b >= 32u) {
                out_log = "texture binding out of deko3d range: " + std::to_string(b);
                return false;
            }
            comp.unset_decoration(cis.combined_id, spv::DecorationDescriptorSet);
            comp.set_decoration(cis.combined_id, spv::DecorationBinding, b);
        }

        /* UBO register(bN) stays binding N == dkCmdBufBindUniformBuffer slot N
         * (VPConst b0 on the vertex stage, PSConstants b1 on the fragment). */
        const auto res = comp.get_shader_resources();
        for (const auto& ubo : res.uniform_buffers) {
            comp.unset_decoration(ubo.id, spv::DecorationDescriptorSet);
            if (comp.has_decoration(ubo.id, spv::DecorationBinding) &&
                comp.get_decoration(ubo.id, spv::DecorationBinding) >= 16u) {
                out_log = "UBO binding out of deko3d range";
                return false;
            }
        }

        out_glsl = comp.compile();
        if (out_glsl.empty()) {
            out_log = "SPIRV-Cross produced no GLSL";
            return false;
        }
        return true;
    } catch (const std::exception& e) {
        out_log = std::string("SPIRV-Cross: ") + e.what();
        return false;
    } catch (...) {
        out_log = "SPIRV-Cross: unknown exception";
        return false;
    }
}

void run_job(UamJob* job)
{
    try {
        std::string glsl_src;
        const char* glsl = job->src.c_str();
        if (job->from_hlsl) {
            const std::string hlsl = scalarize_rsx_resources(job->src.c_str());
            std::vector<uint32_t> spv;
            if (!hlsl_to_spirv(job->stage, hlsl.c_str(), spv, job->log)) return;
            if (!spirv_to_glsl(spv, glsl_src, job->log)) return;
            job->glsl = glsl_src;
            glsl = glsl_src.c_str();
        }
        uam::Stage st = (job->stage == RSX_DKSH_STAGE_VERTEX) ? uam::Stage::Vertex : uam::Stage::Fragment;
        uam::Result r = uam::compile(st, glsl);
        job->ok   = r.ok && !r.dksh.empty();
        job->dksh = std::move(r.dksh);
        if (!r.log.empty()) {
            if (!job->log.empty()) job->log += "\n";
            job->log += "uam: " + r.log;
        }
    } catch (const std::bad_alloc&) {
        job->ok = false;
        job->log += " [out of memory while compiling shader]";
    } catch (const std::exception& e) {
        job->ok = false;
        job->log += std::string(" [exception: ") + e.what() + "]";
    } catch (...) {
        job->ok = false;
        job->log += " [unknown exception]";
    }
}

void uam_thread_entry(void*)
{
    uam::init(true);
    for (;;) {
        UamJob* job = nullptr;
        {
            std::unique_lock<std::mutex> lk(g_uam.mutex);
            g_uam.cv.wait(lk, [] { return g_uam.stop || !g_uam.queue.empty(); });
            if (g_uam.stop && g_uam.queue.empty()) break;
            job = g_uam.queue.front();
            g_uam.queue.pop_front();
        }
        if (job) {
            run_job(job);
            {
                std::lock_guard<std::mutex> lk(g_uam.mutex);
                job->done = true;
            }
            job->cv.notify_one();
        }
    }
    uam::shutdown();
    if (g_glslang_inited) {
        glslang::FinalizeProcess();
        g_glslang_inited = false;
    }
}

uint64_t fnv1a_64(int stage, const char* src)
{
    uint64_t h = 0xcbf29ce484222325ULL;
    for (const char* p = kCacheSalt; *p; ++p) {
        h ^= static_cast<uint8_t>(*p);
        h *= 0x100000001b3ULL;
    }
    h ^= static_cast<uint8_t>('0' + stage);
    h *= 0x100000001b3ULL;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(src); *p; ++p) {
        h ^= *p;
        h *= 0x100000001b3ULL;
    }
    return h;
}

std::mutex g_cache_mu;
std::unordered_map<std::string, std::vector<uint8_t>> g_dksh_cache;
std::unordered_set<uint64_t> g_failed;   /* hashes that failed: never retried */
unsigned g_compiles = 0, g_failures = 0;

bool submit(int stage, bool from_hlsl, const char* src, UamJob& job)
{
    if (!g_uam.started && rsx_dksh_compiler_init() != 0) {
        job.log = "uam worker not running";
        return false;
    }
    job.stage = stage;
    job.from_hlsl = from_hlsl;
    job.src = src;
    {
        std::lock_guard<std::mutex> lk(g_uam.mutex);
        g_uam.queue.push_back(&job);
    }
    g_uam.cv.notify_one();
    std::unique_lock<std::mutex> lk(g_uam.mutex);
    job.cv.wait(lk, [&] { return job.done; });
    return job.ok;
}

void write_text(const char* path, const std::string& text)
{
    if (FILE* f = fopen(path, "wb")) {
        fwrite(text.data(), 1, text.size(), f);
        fclose(f);
    }
}

void dump_failure(int stage, uint64_t h, const char* hlsl, const UamJob& job)
{
    const char* sn = stage == RSX_DKSH_STAGE_VERTEX ? "vs" : "ps";
    char path[160];
    snprintf(path, sizeof path, "%s/%016llx_%s.hlsl", kFailDir, (unsigned long long)h, sn);
    write_text(path, hlsl);
    if (!job.glsl.empty()) {
        snprintf(path, sizeof path, "%s/%016llx_%s.glsl", kFailDir, (unsigned long long)h, sn);
        write_text(path, job.glsl);
    }
    snprintf(path, sizeof path, "%s/%016llx_%s.log", kFailDir, (unsigned long long)h, sn);
    write_text(path, job.log);
}

} // namespace

extern "C" int rsx_dksh_compiler_init(void)
{
    std::lock_guard<std::mutex> lk(g_uam.mutex);
    if (g_uam.started) return 0;
    mkdir("sdmc:/switch", 0755);
    mkdir("sdmc:/switch/boku3-nx", 0755);
    mkdir(kCacheDir, 0755);
    mkdir(kFailDir, 0755);
    g_uam.stop = false;
    const int uam_core = ps3_nx_has_core3() ? 3 : 1;
    Result rc = threadCreate(&g_uam.thread, uam_thread_entry, nullptr, nullptr, kUamStackSize, kUamPrio, uam_core);
    if (R_FAILED(rc)) {
        fprintf(stderr, "[rsx-dksh] threadCreate(uam, 8 MiB) failed: 0x%x\n", rc);
        return -1;
    }
    rc = threadStart(&g_uam.thread);
    if (R_FAILED(rc)) {
        fprintf(stderr, "[rsx-dksh] threadStart(uam) failed: 0x%x\n", rc);
        threadClose(&g_uam.thread);
        return -1;
    }
    g_uam.started = true;
    fprintf(stderr, "[rsx-dksh] shader compiler worker started (8 MiB stack, core=%d)\n", uam_core);
    return 0;
}

extern "C" void rsx_dksh_compiler_shutdown(void)
{
    {
        std::lock_guard<std::mutex> lk(g_uam.mutex);
        if (!g_uam.started) return;
        g_uam.stop = true;
    }
    g_uam.cv.notify_all();
    threadWaitForExit(&g_uam.thread);
    threadClose(&g_uam.thread);
    g_uam.started = false;
}

bool rsx_dksh_compile_glsl(int stage, const char* glsl, std::vector<uint8_t>& out_dksh, std::string& out_log)
{
    if (!glsl || !*glsl) {
        out_log = "empty glsl";
        return false;
    }
    UamJob job;
    const bool ok = submit(stage, false, glsl, job);
    out_dksh = std::move(job.dksh);
    out_log  = std::move(job.log);
    return ok && !out_dksh.empty();
}

bool rsx_dksh_compile_hlsl(int stage, const char* hlsl, std::vector<uint8_t>& out_dksh, std::string& out_log)
{
    if (!hlsl || !*hlsl) {
        out_log = "empty hlsl";
        return false;
    }

    std::string key;
    key.reserve(strlen(hlsl) + 2);
    key.push_back(static_cast<char>('0' + stage));
    key.append(hlsl);
    const uint64_t h = fnv1a_64(stage, hlsl);

    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        auto it = g_dksh_cache.find(key);
        if (it != g_dksh_cache.end()) {
            out_dksh = it->second;
            return true;
        }
        if (g_failed.count(h)) {
            out_log = "shader failed before (see shader_fail/)";
            return false;
        }
    }

    char cache_path[160];
    snprintf(cache_path, sizeof(cache_path), "%s/%016llx.dksh", kCacheDir, static_cast<unsigned long long>(h));
    char romfs_path[160];
    snprintf(romfs_path, sizeof(romfs_path), "%s/%016llx.dksh", kRomfsCacheDir, static_cast<unsigned long long>(h));
    if (try_load_dksh_file(cache_path, out_dksh) || try_load_dksh_file(romfs_path, out_dksh)) {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        g_dksh_cache[key] = out_dksh;
        return true;
    }

    const u64 t0 = armGetSystemTick();
    const unsigned n = ++g_compiles;
    fprintf(stderr, "[rsx-dksh] #%u compiling %s %016llx (%zu bytes HLSL)...\n",
            n, stage == RSX_DKSH_STAGE_VERTEX ? "VS" : "PS",
            (unsigned long long)h, strlen(hlsl));

    UamJob job;
    const bool ok = submit(stage, true, hlsl, job);
    const u64 ms = armTicksToNs(armGetSystemTick() - t0) / 1000000ull;

    if (!ok) {
        const unsigned f = ++g_failures;
        {
            std::lock_guard<std::mutex> lk(g_cache_mu);
            g_failed.insert(h);
        }
        if (f <= 16) {
            fprintf(stderr, "[rsx-dksh] #%u %s %016llx FAILED after %llu ms:\n%.1500s\n",
                    n, stage == RSX_DKSH_STAGE_VERTEX ? "VS" : "PS",
                    (unsigned long long)h, (unsigned long long)ms, job.log.c_str());
            dump_failure(stage, h, hlsl, job);
        }
        out_log = std::move(job.log);
        return false;
    }

    out_dksh = std::move(job.dksh);
    fprintf(stderr, "[rsx-dksh] #%u %s %016llx OK: %zu bytes DKSH in %llu ms\n",
            n, stage == RSX_DKSH_STAGE_VERTEX ? "VS" : "PS",
            (unsigned long long)h, out_dksh.size(), (unsigned long long)ms);

    if (FILE* cf = fopen(cache_path, "wb")) {
        fwrite(out_dksh.data(), 1, out_dksh.size(), cf);
        fclose(cf);
    } else {
        static bool s_write_err_logged = false;
        if (!s_write_err_logged) {
            s_write_err_logged = true;
            fprintf(stderr, "[rsx-dksh] WARNING: failed to write cache file '%s'\n", cache_path);
        }
    }

    std::lock_guard<std::mutex> lk(g_cache_mu);
    g_dksh_cache.emplace(std::move(key), out_dksh);
    return true;
}
