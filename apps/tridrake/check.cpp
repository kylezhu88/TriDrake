#include "check.h"
#include "accel/graph_reader.h"
#include "accel/room.h"
#include "base/clock.h"
#include "base/cores.h"
#include "base/options.h"
#include "base/wide.h"
#include "base/windows.h"
#include "run/generate.h"
#include "run/verdict.h"
#include "serve/page.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <format>
#include <cwchar>
#include <limits>
#include <map>
#include <thread>

namespace tridrake {
namespace {

std::string registry(const std::wstring& key, const wchar_t* name) {
    wchar_t text[256];
    DWORD bytes = sizeof text;
    if (RegGetValueW(HKEY_LOCAL_MACHINE, key.c_str(), name, RRF_RT_REG_SZ, nullptr, text, &bytes)) return "";
    return utf8(text);
}

// name and driver of the first device of a class whose name has this word
std::string device(const wchar_t* device_class, const wchar_t* word) {
    for (int k = 0; k < 40; ++k) {
        wchar_t key[160];
        swprintf(key, std::size(key), L"SYSTEM\\CurrentControlSet\\Control\\Class\\%ls\\%04d", device_class, k);
        const std::string name = registry(key, L"DriverDesc");
        if (name.find(utf8(word)) != std::string::npos) return name + ", driver " + registry(key, L"DriverVersion");
    }
    return "not found";
}

void computer() {
    const Cores& c = cores();
    MEMORYSTATUSEX m = {};
    m.dwLength = sizeof m;
    GlobalMemoryStatusEx(&m);
    const Room room = graphics_room();
    constexpr double GIB = 1073741824.;
    const std::wstring windows = L"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion";
    printf("TriDrake %s\n", TRIDRAKE_VERSION);
    printf("Processor: %s, %d fast cores, %u in all; TriDrake computes on %d\n",
           registry(L"HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0", L"ProcessorNameString").c_str(),
           std::popcount(c.fast), std::thread::hardware_concurrency(), (int) c.engine.size());
    printf("NPU: %s\n", device(L"{f01a9d53-3ff6-48d2-9f97-c8a7004be10c}", L"NPU").c_str());
    printf("GPU: %s\n", device(L"{4d36e968-e325-11ce-bfc1-08002be10318}", L"Adreno").c_str());
    printf("Memory: %.1f GiB, %.1f free; NPU and GPU may use %.1f, of which %s are in use\n", m.ullTotalPhys / GIB,
           m.ullAvailPhys / GIB, room.limit,
           room.known ? std::format("{:.1f}", room.used).c_str() : "(Windows does not say)");
    printf("Windows: build %s\n", registry(windows, L"CurrentBuildNumber").c_str());
}

void read_on_cpu(Engine& e, const std::vector<int>& t) {
    for (int i = 0, n = (int) t.size(); i < n;) {
        const int k = std::min(Engine::MAX_ROWS, n - i);
        i += k;
        e.capture = false;
        e.forward(&t[i - k], k, i == n ? 1 : 0, false);
    }
}

double surprise(const float* p, int token) {
    const auto [least, highest] = std::minmax_element(p, p + N_VOCAB);
    if (!std::isfinite(*least) || !std::isfinite(*highest)) return std::numeric_limits<double>::quiet_NaN();
    const double most = *highest;
    double sum = 0;
    for (int j = 0; j < N_VOCAB; ++j) sum += std::exp(p[j] - most);
    return std::log(sum) - (p[token] - most);
}

// how much the tokens from `from` on surprise the model, one by one
std::vector<double> surprises(Engine& e, const std::vector<int>& t, int from, int count) {
    std::vector<double> x(count);
    for (int i = 0; i < count; i += Engine::MAX_ROWS) {
        const int k = std::min(Engine::MAX_ROWS, count - i);
        e.capture = false;
        e.forward(&t[from + i], k, k, false);
        for (int r = 0; r < k; ++r) x[i + r] = surprise(e.logits + size_t(r) * N_VOCAB, t[from + i + r + 1]);
    }
    return x;
}

// The same from the GPU's writer, in passes of every width that it has. Empty: it failed.
std::vector<double> surprises(Engine& e, Writer& w, const std::vector<int>& t, int from, int count) {
    e.capture = false;
    e.team.idle();
    if (!w.begin(e)) return {};
    std::vector<double> x(count);
    for (int i = 0, width = 1; i < count; width = width % w.most() + 1) {
        const int k = std::min(width, count - i);
        if (!w.pass(e, &t[from + i], k)) return {};
        for (int r = 0; r < k; ++r) x[i + r] = surprise(w.scores(r), t[from + i + r + 1]);
        w.commit(e, k);
        i += k;
    }
    return w.end(e) ? x : std::vector<double>();
}

int devices(HostOptions::Read read) {
    switch (read) {
    case HostOptions::ON_NPU:
    case HostOptions::ON_NPU_AND_CPU:
        return Findings::NPU;
    case HostOptions::ON_GPU:
        return Findings::GPU;
    case HostOptions::ON_BOTH:
        return Findings::NPU | Findings::GPU;
    default:
        return 0;
    }
}

int device(const Part& p) {
    return strcmp(p.name, "NPU") ? Findings::GPU : Findings::NPU;
}

} // namespace

int check(Host& host, const Tokenizer& tok, const HostOptions& o, const std::atomic<bool>& stop,
          HostOptions::Read asked, HostOptions::Read planned) {
    constexpr int READ = 4096, THEN = 256, WRITE = 160;
    computer();
    std::map<std::string, int> formats;
    for (const Layer& y : host.M.L)
        for (const Mat* m : {&y.gate, &y.up, &y.down}) ++formats[ggml_type_name(m->type)];
    printf("Model: %.1f GB for NPU and GPU, experts in", host.M.shared_gb());
    for (const auto& [name, count] : formats) printf(" %s (%d)", name.c_str(), count);
    printf("; %s draft model\n", host.drafter ? "with a" : "no");
    fflush(stdout);

    // the text is a part of this program: the code of its chat page
    std::string text;
    for (const char* f : {"/page.js", "/markdown.js", "/page.css"})
        if (const PageFile* p = page_file(f)) text += p->text;
    const std::vector<int> all = tok.encode(text, false);
    if ((int) all.size() < READ + THEN + 1 || o.context < READ + THEN + WRITE) {
        puts("the text or the context (--ctx) is too short");
        return 1;
    }
    const std::vector<int> t(all.begin(), all.begin() + READ);
    Engine& e = *host.engine;
    Findings f;
    f.reads = devices(asked);
    f.writes = o.gpu_writes ? f.reads & Findings::GPU : 0;
    f.left_out = devices(o.read) & ~devices(planned);
    f.gpu_attention = o.gpu_attention && planned == HostOptions::ON_NPU_AND_CPU;
    if (planned != HostOptions::CPU_ONLY) {
        Reader* const r = host.with_reader ? host.reader.get() : nullptr;
        if (!r || !r->wait()) {
            printf("Reading: %s cannot be used%s%s\n", r ? r->name : "the chosen processor", r ? ": " : "",
                   r ? r->err.c_str() : "");
        } else {
            auto* const g = dynamic_cast<GraphReader*>(r);
            if (g)
                for (auto& p : g->all_parts()) f.read_started |= device(*p);
            else
                f.read_started = Findings::NPU;
            const bool warm = r->read({t.begin(), t.begin() + 600}, 0); // the first text is slower
            r->clear();
            if (g)
                for (auto& p : g->all_parts()) p->spent_ms = 0;
            e.reset();
            const double t0 = now_ms();
            const bool good = warm && r->read(t, 0);
            const double ms = now_ms() - t0;
            if (!good || !r->give(e, nullptr)) {
                printf("Reading: %s failed (%s)\n", r->name, r->err.c_str());
            } else {
                if (g)
                    for (auto& p : g->all_parts()) f.read_finished |= p->spent_ms > 0 ? device(*p) : 0;
                else
                    f.read_finished = Findings::NPU;
                printf("Reading: %s, %d tokens in %.1f s, %.0f per second\n", r->name, READ, ms / 1e3, READ * 1e3 / ms);
                if (g && f.read_finished == (Findings::NPU | Findings::GPU)) {
                    double each[2];
                    for (int k = 0; k < 2; ++k) {
                        const Part& p = *g->all_parts()[k];
                        each[k] = p.spent_ms / (p.to - p.from);
                        printf("  %s: %d layers, %.0f ms for each\n", p.name, p.to - p.from, each[k]);
                    }
                    printf("  best shared out, by these times: %d layers for the NPU\n",
                           std::clamp((int) std::lround(N_LAYER * each[1] / (each[0] + each[1])), 1, N_LAYER - 1));
                }
                f.after_reader = surprises(e, all, READ, THEN);
            }
        }
        fflush(stdout);
    }
    if (stop) return 1;
    e.reset();
    double t0 = now_ms();
    read_on_cpu(e, t);
    printf("Reading: CPU, %d tokens in %.1f s, %.0f per second\n", READ, (now_ms() - t0) / 1e3,
           READ * 1e3 / (now_ms() - t0));
    fflush(stdout);
    Writer* const writer = f.read_started & Findings::GPU ? e.writer : nullptr;
    if (writer) {
        f.write_started = Findings::GPU;
        writer->fail_after = env_int("TRIDRAKE_TEST_GPU_FAILS", -1); // tests: after so many passes
    }
    {
        const Engine::Snap here = e.save();
        f.cpu = surprises(e, all, READ, THEN);
        if (stop) return 1;
        if (writer) {
            e.load(here);
            f.on_gpu = surprises(e, *writer, all, READ, THEN);
        }
    }
    if (stop) return 1;

    const std::vector<int> ask =
        tok.encode("<|im_start|>user\nWrite a Python function that reads a CSV file and prints the sum of every "
                   "column.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                   true);
    for (int gpu = 0; gpu < (writer ? 2 : 1); ++gpu) {
        Drafter* const d = host.drafter.get();
        e.reset();
        if (host.reader) host.reader->clear();
        if (d) d->reset(), d->choose(32768);
        for (int i = 0, n = (int) ask.size(); i < n;) {
            const int k = std::min(Engine::MAX_ROWS, n - i);
            i += k;
            e.capture = d;
            e.forward(&ask[i - k], k, i == n ? 1 : 0, false);
            if (d) d->inject();
        }
        e.writer = gpu ? writer : nullptr;
        const Generated g = generate(e, d, e.next[0], WRITE);
        e.writer = writer;
        printf("Writing: %s, %d tokens, %.1f per second",
               !gpu                      ? "CPU"
               : g.by_writer == g.passes ? "GPU"
               : g.by_writer             ? "GPU and then the CPU"
                                         : "the CPU in the GPU's place",
               (int) g.ids.size(), g.ids.size() * 1e3 / g.ms);
        if (d) printf(", %.1f per pass", double(g.ids.size()) / std::max(g.passes, 1));
        puts("");
        fflush(stdout);
        f.no_rows |= g.failed;
        if (gpu) f.passes = g.passes, f.gpu_passes = g.by_writer;
    }
    if (writer) f.gpu_failures = writer->failures, f.draft_failures = writer->draft_failures;
    const Verdict v = judge(f);
    fputs(v.lines.c_str(), stdout);
    return v.wrong;
}

} // namespace tridrake
