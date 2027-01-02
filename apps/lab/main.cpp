// tridrake-lab: measurements and accuracy checks. Reference files come from llama.cpp (see docs/TESTING.md).
#include "base/leave.h"
#include "npu/graph.h"
#include "npu_jobs.h"
#include "run/host.h"
#include <algorithm>
#include <atomic>
#include <exception>

using namespace tridrake;
using namespace tridrake::lab;

static const char* USAGE = R"(tridrake-lab <job> [arguments]

CPU engine
  check                         inner tensors, next tokens and perplexity against llama.cpp
  widths                        every pass width must give bit-identical logits
  nll <texts>                   perplexity token by token against llama.cpp; TRIDRAKE_GUESS=1 adds wrong guesses that must leave no trace
  speed <ids files> <n> [rows]  one token at a time; rows > 1 also times passes of that many right guesses
  longref <text:split,...;...>  scores after long texts read by the CPU, the reference for "npu long"
  saved <ids file> [folder]     a conversation saved and loaded again must go on bit for bit the same
  pictures <names>              texts with pictures against llama.cpp, with reference values from ref-image
  encode <cpu, gpu or npu> <folder> <files>  the picture encoder alone against llama.cpp: pixels, vectors, times
  tiles                         the experts' NPU layout against the layout in the file
  formats                       which formats a model file has, and what TriDrake makes of them

drafting
  drafts                        guesses against llama.cpp's DFlash2
  draft <ids files> <n> [most/sure/list;...]  writing with drafts, each policy against one token at a time
  versus <gguf> <text[:split,...];...> [file]  a second draft model against the first, from the same states;
                                with a file: records both models' guesses at every position instead, for scripts/replay.py

our own graph (docs/NPU.md, docs/GPU.md)
  layerref <text> <layers>      keeps what the CPU engine computes in the first layers
  layers <text> <layers> [batch] [from]  the same layers on the NPU against it, without the rest of the model
  gpulayers <the same>          on the GPU
  npuread                       how fast the NPU reads weights with the operators of the signed library. No model
  recurrence                    the GPU's programs for the DeltaNet layers alone, on random numbers: the same results however tokens are grouped? No model

npu <job=arguments> ...         these share one load of the model
gpu <job=arguments> ...         the same with the GPU as reader, except room
both <job=arguments> ...        the same with NPU and GPU sharing the layers, except room
split <job=arguments> ...       the same with the experts on the CPU and everything else on the NPU, except room
  repeat=<text>/<times>         reads a text again and again: is the result the same, bit for bit?
  state=<texts>                 the state the reader hands over, against the CPU's own
  nll=<text:split;...>          perplexity after a prompt read by the NPU against one read by the CPU; first+second = read in two goes, first~second = the first by the CPU
  run=<texts>/<n>/<both>        the NPU reads, the CPU writes; both=1 reads on the CPU too and compares the text
  long=<text:split,...;...>     long prompts: speed, hand-over, writing, scores (needs TRIDRAKE_CTX)
  follow=<text:cut>/<n,n,...>   next messages of these lengths after a long conversation, read by both
  plain=<texts>/<n>             like ask, with cross-pass lookahead suppressed
  write=<text[:split];...>/<n>  (gpu, with TRIDRAKE_WRITE=gpu) CPU and GPU write from the same state, with and without drafts; then the GPU scores the tokens that follow in passes of every width
  given=<texts>/<width>         (the same) perplexity over whole texts in passes of so many tokens, against the CPU and llama.cpp
  turns=<text>                  second turn: going on from the CPU's state against reading everything again
  talk=<text>                   four messages: who reads each one, and is going on exact?
  early=<texts>/<n>             (first job) answers while the NPU is still starting; "+16" among the texts = rest 16 s
  ask=<texts>/<n>               prints an answer
  pictures=<names>              as above, read by the reader
  time=<texts>                  where reading time goes
  grow=<text>, alone=<text>, growfails=<text>, roomfails=<text>  a cache that begins small, with TRIDRAKE_WRITE=gpu TRIDRAKE_ROWS=512
  spread=<text>                 (TRIDRAKE_WRITE=gpu) the NPU gets layers for itself while a long text is read
  waiting=<text>                (first job, TRIDRAKE_WRITE=gpu TRIDRAKE_ROWS=4096) a conversation that waits while the engine moves into the GPU's cache
  beginning=<text>              two texts with the same beginning, and then that alone
  rowsmissing=<text>            the SSD fails for a moment, or while a text is read, or in the middle of the answer
  memory=<text>                 RAM or graphics memory run short for a while: the CPU goes on, and the reader comes back
  draftfails=<text[:split];...>/<n>  (TRIDRAKE_WRITE=gpu) the draft model fails on the GPU in the middle of an answer
  room=<GiB>[:<buffers>]        a large cache in NPU memory next to the weights
  versus=<gguf>@<text[:split,...];...>[@<file>]  a second draft model, as above, with states read by the NPU

Paths: TRIDRAKE_MODEL, TRIDRAKE_DRAFT, TRIDRAKE_REF (reference folder). Several texts or files are separated by ";".
Options: TRIDRAKE_CTX, TRIDRAKE_CORES, TRIDRAKE_QOS, TRIDRAKE_SPIN, TRIDRAKE_NPU=llama (llama.cpp's graph), TRIDRAKE_WRITE=gpu (the GPU writes), TRIDRAKE_GATHER (tokens from which only picked blocks are read), TRIDRAKE_OUTSIDE=1 (keys and values outside the NPU's address window), TRIDRAKE_POWER=1 (energy and stage times), TRIDRAKE_POLICY (most/sure/list)
)";

static int one_npu_job(NpuBench b, const std::string& k, const std::string& v) {
    const auto last = v.rfind('/');
    const std::string names = v.substr(0, last);
    const int n = last == std::string::npos ? 0 : atoi(v.c_str() + last + 1);
    if (k == "state") return npu_state(b, v);
    if (k == "nll") return npu_nll(b, v);
    if (k == "long") return npu_long(b, v);
    if (k == "follow") return npu_follow(b, v);
    if (k == "write") return npu_write(b, names, n);
    if (k == "given") return npu_given(b, names, n);
    if (k == "turns") return npu_turns(b, v);
    if (k == "talk") return npu_talk(b, v);
    if (k == "early") return npu_early(b, names, n);
    if (k == "pictures") return npu_pictures(b, v);
    if (k == "ask" || k == "plain") return npu_ask(b, names, n, k == "ask");
    if (k == "time") return npu_time(b, v);
    if (k == "room") return npu_room(b, v);
    if (k == "alone") return npu_grow_alone(b, v);
    if (k == "growfails") return npu_grow_fails(b, v);
    if (k == "roomfails") return npu_room_fails(b, v);
    if (k == "spread") return npu_spread(b, v);
    if (k == "waiting") return npu_waiting(b, v);
    if (k == "beginning") return npu_beginning(b, v);
    if (k == "draftfails") return npu_draft_fails(b, names, n);
    if (k == "rowsmissing") return npu_rows_missing(b, v);
    if (k == "memory") return npu_memory(b, v);
    if (k == "grow") return npu_grow(b, v);
    if (k == "versus") return npu_versus(b, v);
    if (k == "repeat") return npu_repeat(b, v);
    if (k == "run") {
        const auto p = split(v, '/');
        return p.size() < 2 ? 1 : npu_run(b, p[0], atoi(p[1].c_str()), p.size() > 2 && p[2] == "1");
    }
    printf("unknown job %s\n", k.c_str());
    return 1;
}

static int npu_jobs(NpuBench b, const std::vector<std::string>& jobs) {
    bool told = false;
    std::string failed; // the other jobs still run: starting takes a minute
    for (const std::string& j : jobs) {
        const auto q = j.find('=');
        const std::string k = j.substr(0, q), v = q == std::string::npos ? "" : j.substr(q + 1);
        const double t = now_ms();
        printf("--- %s\n", j.c_str());
        if (k != "early") {
            const bool up = b.r.wait();
            if (!told)
                printf("%s: %zu MiB of cache and working memory, batches of %d\n", b.r.name, b.r.buffers >> 20,
                       b.r.batch);
            if (!up) return 1;
            if (!told)
                printf("%s ready %.1f s after the program started: weights %.1f s, tiles %.1f s, mapping and first "
                       "batch %.1f s\n",
                       b.r.name, (b.r.ready_at - b.born) / 1e3, b.r.load_ms / 1e3, b.r.tiles_ms / 1e3,
                       b.r.map_ms / 1e3);
            told = true;
        }
        if (one_npu_job(b, k, v)) failed += " " + j;
        printf("--- %.1f s\n", (now_ms() - t) / 1e3);
    }
    if (!failed.empty()) printf("these jobs failed:%s\n", failed.c_str());
    return !failed.empty();
}

// Jobs that use the NPU without a Host, which would take care of that: nothing can interrupt them, so whoever wants to end the program waits for the end.
class Uninterrupted {
public:
    ~Uninterrupted() { over = true; }

private:
    std::atomic<bool> over{false};
    const BeforeLeaving until{[this] {
        while (!over) Sleep(50);
    }};
};

static int run(const std::vector<std::string>& a) {
    const double born = now_ms();
    const std::string job = a[0], ref = env("TRIDRAKE_REF", "data/ref");
    auto arg = [&](size_t i) {
        return i < a.size() ? a[i] : std::string();
    };
    HostOptions o = HostOptions::from_env();
    if (job == "npu") o.read = HostOptions::ON_NPU;
    if (job == "split") o.read = HostOptions::ON_NPU_AND_CPU;
    std::vector<std::string> jobs(a.begin() + 1, a.end());
    if (const auto flag = std::find(jobs.begin(), jobs.end(), "--gpu-attn"); flag != jobs.end()) {
        o.gpu_attention = true;
        jobs.erase(flag);
    }
    if (job == "gpu") o.read = HostOptions::ON_GPU;
    if (job == "both") o.read = HostOptions::ON_BOTH;
    if (job == "recurrence") return recurrence();
    if (job == "npuread") {
        const Uninterrupted whole;
        return npu_read();
    }
    Host host;
    if (job == "tiles") {
        host.M.load(o.model);
        return tiles(host.M);
    }
    if (job == "formats") {
        const double t = now_ms();
        host.M.load(o.model);
        return formats(host.M, now_ms() - t);
    }
    if (job == "encode") {
        const Uninterrupted whole;
        return encode(arg(1), o.encoder, ref, arg(2), arg(3));
    }
    if (job == "layers" || job == "gpulayers") {
        host.M.load(o.model);
        const Uninterrupted whole;
        return layers_on(job == "gpulayers", host.M, ref, arg(1), atoi(arg(2).c_str()), atoi(arg(3).c_str()),
                         atoi(arg(4).c_str()));
    }
    if (!host.open(o)) return 1;
    printf("weights in RAM: %.2f GB in %.1f s\n", host.M.gb, host.warm_ms / 1e3);
    if (const HMODULE library = GetModuleHandleW(L"ggml-opencl.dll")) {
        char path[1024] = {};
        GetModuleFileNameA(library, path, sizeof path);
        printf("GPU library %s\n", path);
    }
    if (host.reader) printf("experts shared with the %s: all sample tiles equal the file\n", host.reader->name);
    if (host.reader) host.reader->min_free = 2.8; // above the memory guard's floor of 2.5
    Bench b{host.M, *host.engine, ref};
    if (job == "check") return check(b);
    if (job == "widths") return widths(b);
    if (job == "nll") return nll(b, arg(1));
    if (job == "speed") return speed(b, arg(1), atoi(arg(2).c_str()), std::max(1, atoi(arg(3).c_str())));
    if (job == "pictures") return pictures(b, arg(1));
    if (job == "layerref") return layer_reference(b, arg(1), atoi(arg(2).c_str()));
    if (job == "longref") return longref(b, arg(1));
    if (!host.drafter) {
        puts("this job needs a draft model (TRIDRAKE_DRAFT)");
        return 1;
    }
    DraftBench db{b, *host.drafter};
    if (job == "drafts") return drafts(db);
    if (job == "saved") return saved(db, arg(1), arg(2).empty() ? "out" : arg(2));
    if (job == "draft") return draft(db, arg(1), atoi(arg(2).c_str()), a.size() > 3 ? a[3] : "4/0.4/32768");
    if (job == "versus") return versus(db, arg(1), arg(2), arg(3));
    if (host.reader) return npu_jobs({db, *host.reader, born}, jobs);
    printf("unknown job %s\n%s", job.c_str(), USAGE);
    return 1;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::set_terminate([] { leave(3); });
    listen_for_stop([] { leave(97); }); // scripts/guard.ps1
    if (argc < 2) {
        fputs(USAGE, stdout);
        return 1;
    }
    const int r = run({argv + 1, argv + argc});
    puts(r ? "FAILED" : "complete");
    return r;
}
