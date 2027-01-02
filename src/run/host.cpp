#include "run/host.h"
#include "accel/graph_reader.h"
#include "accel/room.h"
#include "base/cores.h"
#include "base/options.h"
#include "gpu/writer.h"
#include "npu/llama_reader.h"
#include "npu/part.h"
#include "npu/split_part.h"
#include <cstdio>

namespace tridrake {

HostOptions HostOptions::from_env() {
    HostOptions o;
    o.model = env("TRIDRAKE_MODEL", "");
    o.draft = env("TRIDRAKE_DRAFT", "");
    o.copies = env_int("TRIDRAKE_COPY", 1);
    o.encoder = env("TRIDRAKE_MMPROJ", "");
    o.context = env_int("TRIDRAKE_CTX", o.context);
    const std::string which = env("TRIDRAKE_CORES", "");
    o.cores = which.empty() ? tridrake::cores().engine : Cores::list(which);
    o.qos = env_int("TRIDRAKE_QOS", o.qos);
    o.spin = pipeline_requested() ? 0 : env_int("TRIDRAKE_SPIN", o.spin);
    o.own_graph = env("TRIDRAKE_NPU", "own") != "llama";
    o.gpu_writes = env("TRIDRAKE_WRITE", "cpu") == "gpu";
    o.hybrid = env_int("TRIDRAKE_HYBRID", 0) == 1;
    o.npu_layers = env_int("TRIDRAKE_SPLIT", 0);
    o.first_rows = env_int("TRIDRAKE_ROWS", o.first_rows);
    return o;
}

// keys, values and index of a token in all layers; with --gpu-attn Q4_0 keys and values when Q8_0 would not fit
static double cache_gb(int context, bool gpu_attn = false) {
    return round_context(context) * (gpu_attn ? 6.4e3 : 11.5e3) / 1e9;
}

// What stays free when the cache grows. A little less than at the start (room.cpp), so that a small step does not cost the NPU a layer at once.
constexpr double GROWN_RESERVE = 0.75;

// The weights are there once: either the files stay in Windows' file cache or the reader's copy is in use. Without room for them everything
// would be read from the SSD again and again, or Windows would run out of memory.
static bool enough_memory(const HostOptions& o, const Model& M) {
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof m;
    GlobalMemoryStatusEx(&m);
    const double need = (M.shared_gb() + 1.6 + cache_gb(o.context, o.gpu_attention)) * 1e9 / 1073741824.,
                 have = m.ullAvailPhys / 1073741824.;
    if (have >= need) return true;
    fprintf(stderr, "%.1f GiB of memory are free, %.1f are needed. Close other programs or choose a smaller context.\n",
            have, need);
    return false;
}

// On long texts a layer takes the GPU twice as long as the NPU, so that with 27 of them both are done at the same time (docs/DESIGN.md).
constexpr int BEST_SPLIT = 27, CPU_PREFIX = 14;

// Costs: see Reader::cost(). They fit messages of 40 to 1,537 tokens within 10 to 20%.
// npu_layers: with NPU and GPU, those that the NPU reads. writing: set to the GPU's part if that is to write too. reserve: see GraphReader
static std::unique_ptr<Reader> make_reader(HostOptions::Read read, const HostOptions& o, int npu_layers,
                                           GpuPart*& writing, std::function<double()> reserve) {
    std::vector<std::unique_ptr<Part>> parts;
    switch (read) {
    case HostOptions::ON_NPU:
        if (!o.own_graph) return std::make_unique<LlamaReader>();
        parts.push_back(std::make_unique<NpuPart>());
        return std::make_unique<GraphReader>("NPU", Reader::Cost{380, 1.4}, std::move(parts));
    case HostOptions::ON_NPU_AND_CPU:
        parts.push_back(std::make_unique<SplitPart>(o.gpu_attention, o.gpu_attn_q4));
        return std::make_unique<GraphReader>("NPU and CPU", Reader::Cost{400, 1.2}, std::move(parts));
    case HostOptions::ON_GPU:
        parts.push_back(std::make_unique<GpuPart>(0, GpuPart::MAX_TOKENS, o.gpu_writes));
        if (o.gpu_writes) writing = static_cast<GpuPart*>(parts[0].get());
        return std::make_unique<GraphReader>("GPU", Reader::Cost{300, 2.7}, std::move(parts));
    case HostOptions::ON_BOTH: {
        auto gpu = std::make_unique<GpuPart>(npu_layers, 768, o.gpu_writes);
        if (o.gpu_writes) {
            writing = gpu.get();
            if (o.hybrid) writing->cpu_prefix = CPU_PREFIX;
        }
        parts.push_back(std::make_unique<NpuPart>(npu_layers, writing));
        parts.push_back(std::move(gpu));
        return std::make_unique<GraphReader>("NPU and GPU", GraphReader::cost_of_both(npu_layers), std::move(parts),
                                             o.gpu_writes ? o.first_rows : 0, std::move(reserve));
    }
    default:
        return nullptr;
    }
}

// false if there is no reader and there must be one
bool Host::open_reader(const HostOptions& o) {
    // NPU and GPU memory must stay below Windows' limit (docs/GPU.md). Beyond it the GPU reads garbage without any error.
    constexpr int BOTH_MOST = 262144; // the longest context that was tested
    constexpr double ENCODER_GB = 1;
    Room room = graphics_room();
    if (!room.known) {
        fprintf(stderr,
                "note: Windows does not say how much graphics memory is in use. TriDrake assumes %.0f GiB for other "
                "programs\n",
                OTHERS_USE);
        room.used = OTHERS_USE;
    }
    const double both_gb = room_for_model(room.limit, true), alone_gb = room_for_model(room.limit, false);
    HostOptions::Read read = o.read;
    double gb = M.shared_gb() + cache_gb(o.context, o.gpu_attention);
    if ((read == HostOptions::ON_NPU || read == HostOptions::ON_BOTH) && gb > alone_gb && o.own_graph) {
        fprintf(
            stderr,
            "weights and cache would take %.1f GB, more than NPU and GPU can use here (%.1f): the NPU reads, but the "
            "CPU computes the experts for it\n",
            gb, alone_gb);
        read = HostOptions::ON_NPU_AND_CPU;
    }
    constexpr double GIB = 1.073741824; // in GB
    std::vector<double> weights;
    for (int l = 0; l < N_LAYER; ++l) weights.push_back(M.shared_gb(l, l + 1) / GIB);
    // Beside a GPU that writes. The index of the whole context is there from the start: 128 numbers of 16 bits for four tokens and layer
    const int first = o.first_rows ? std::min(o.context, o.first_rows) : o.context;
    const double cache = cache_gb(first), index = (o.context - first) * 0.64e3 / 1e9;
    auto layers_if_used = [&](double used, int prefix) {
        return layers_for_npu(room.limit - used - (index + DeviceWeights::widened_gb(M)) / GIB, weights, cache / GIB,
                              o.encoder.empty() ? 0 : ENCODER_GB, BEST_SPLIT, prefix);
    };
    const bool too_long = !o.gpu_writes && o.context > BOTH_MOST; // the NPU alone then, see below, if there is enough RAM
    if (read == HostOptions::ON_BOTH && (o.gpu_writes || too_long) && o.free_choice && !o.npu_layers && o.own_graph) {
        // with what other programs usually use, so that the same computer always gets the same mode, apart from its free RAM
        const int layers = too_long ? 0 : layers_if_used(OTHERS_USE, 0);
        switch (choice_for_small(ram(), layers, ram_for_npu_alone(gb))) {
        case SmallChoice::NPU_ALONE:
            if (too_long) break;
            fputs("with this much memory the NPU alone reads faster than together with the GPU, and the CPU writes. "
                  "--mode quiet changes that\n",
                  stderr);
            read = HostOptions::ON_NPU;
            break;
        case SmallChoice::NPU_AND_CPU:
            fprintf(stderr,
                    "%.1f GiB of memory are free, too little for the NPU alone: the CPU computes the experts for it\n",
                    ram().free);
            read = HostOptions::ON_NPU_AND_CPU;
            break;
        default:
            break;
        }
    }
    if (read == HostOptions::ON_NPU_AND_CPU) gb = M.shared_gb(0, N_LAYER, false) + cache_gb(o.context, o.gpu_attention);
    encoder_fits = gb + ENCODER_GB <= alone_gb; // both_gb leaves enough room in any case
    if (read != HostOptions::CPU_ONLY && gb > alone_gb) {
        fprintf(stderr,
                "weights and cache would take %.1f GB, more than NPU and GPU can use here (%.1f): the CPU reads\n", gb,
                alone_gb);
        read = HostOptions::CPU_ONLY;
        if (!o.reader_optional) return false;
        if (o.gpu_attention) fputs("--gpu-attn needs the NPU and CPU reader: the GPU does not compute the attention\n", stderr);
    }
    npu_layers = o.npu_layers ? std::min(o.npu_layers, N_LAYER - 1) : BEST_SPLIT;
    if (read == HostOptions::ON_BOTH && o.gpu_writes) {
        if (o.hybrid) {
            // Require the full 27/13 reader. Layers 0..13 have only one mapping.
            const int fit = layers_if_used(room.used, CPU_PREFIX);
            if (fit < BEST_SPLIT || npu_layers != BEST_SPLIT) {
                fprintf(stderr, "hybrid needs 27 NPU layers, budget allows %d\n", fit);
                return false;
            }
            fprintf(stderr, "hybrid reader 27/13, writer 14 CPU / 26 GPU\n");
        } else if (!o.npu_layers)
            npu_layers = layers_if_used(room.used, 0);
        if (!npu_layers) {
            fputs("there is no room for the NPU next to a GPU that writes: the GPU reads alone. Closing other programs "
                  "or a smaller model makes room\n",
                  stderr);
            read = HostOptions::ON_GPU;
        }
    } else if (read == HostOptions::ON_BOTH && (o.context > BOTH_MOST || gb > both_gb)) {
        fputs("this context is too long for NPU and GPU together: the NPU reads alone\n", stderr);
        read = HostOptions::ON_NPU;
    }
    if (const std::string s = M.rounded(); !s.empty() && (read != HostOptions::CPU_ONLY || !M.rows_will_do()))
        fprintf(stderr, "note: experts in %s are rounded a little, there is no exact form for them yet\n", s.c_str());
    planned = read; // from here on only failures change it
    for (;;) {
        GpuPart* writing = nullptr;
        reader = make_reader(read, o, npu_layers, writing,
                             [this] { return GROWN_RESERVE + (eyes ? eyes->will_take() : 0); });
        if (!reader) {
            npu_layers = 0;
            return true;
        }
        {
            std::lock_guard<std::mutex> l(opening);
            opener = GetCurrentThreadId();
            leaving = std::make_unique<BeforeLeaving>([this] {
                // open() must be over, unless it is the one that has given up. Nothing is unlocked again: the program ends.
                if (opener != leaving_thread()) opening.lock();
                reader->halt();
                reader->close();
            });
            with_reader = reader->open(o.model.c_str(), o.context, M);
            opener = 0;
        }
        if (!with_reader || read != HostOptions::ON_BOTH || !writing) npu_layers = 0;
        if (with_reader && writing)
            writer = std::make_unique<GpuWriter>(static_cast<GraphReader&>(*reader), *writing, M);
        if (with_reader || !o.reader_optional) return with_reader;
        // Both, then the GPU if it is to write, then the NPU
        const bool gpu_next = read == HostOptions::ON_BOTH && o.gpu_writes;
        if (o.read != HostOptions::ON_BOTH || read == HostOptions::ON_NPU || read == HostOptions::ON_NPU_AND_CPU)
            return true;
        read = gpu_next ? HostOptions::ON_GPU : HostOptions::ON_NPU;
        fprintf(stderr, "trying the %s alone\n", gpu_next ? "GPU" : "NPU");
        leaving.reset();
        reader.reset(); // gives back what the GPU has already loaded
    }
}

bool Host::open(const HostOptions& o) {
    if (o.model.empty()) {
        fputs("no model file given\n", stderr);
        return false;
    }
    if (!o.encoder.empty()) {
        // The encoder itself is loaded with the first picture. It takes 0.6 GB, and up to 0.3 GB while it works.
        eyes = std::make_unique<Eyes>(M.pictures, o.encoder, [this]() -> Seat {
            if (!reader || !encoder_fits) return {};
            const Reader::Spare s = reader->spare();
            return {s.device, s.lock, s.name};
        });
        if (const std::string s = eyes->check(); !s.empty()) {
            fprintf(stderr, "%s\n", s.c_str());
            return false;
        }
    }
    // Now, because after this the reader's processor begins to take over memory, and then nothing should fail any more.
    if (!o.draft.empty())
        if (const std::string s = Drafter::problem(o.draft); !s.empty()) {
            fprintf(stderr, "%s: %s\n", o.draft.c_str(), s.c_str());
            return false;
        }
    stay_awake();
    copies = o.copies;
    M.load(o.model);
    if (!enough_memory(o, M)) return false;
    if (!open_reader(o)) return false;
    const double t = now_ms();
    if (!with_reader && !M.rows_will_do() && !M.L[0].gate_tiles) M.tile_here();
    M.warm();
    warm_ms = now_ms() - t;
    const bool lent = with_reader && reader->lends_cache();
    engine = std::make_unique<Engine>(M, o.context, o.cores, o.qos, !lent, o.spin);
    if (lent) reader->lend_cache(*engine);
    if (with_reader) reader->compute_on(*engine);
    engine->writer = writer.get();
    if (!o.draft.empty()) drafter = std::make_unique<Drafter>(o.draft, *engine, 0);
    if (writer && drafter) writer->prepare(*drafter);
    return true;
}

Host::~Host() {
    leaving.reset(); // first: if another thread is leaving the program, it is at work with all of this
    if (engine) engine->team.idle();
    eyes.reset(); // its weights may lie in the memory of the reader's processor
    if (reader) reader->close();
}

void stay_awake() {
    REASON_CONTEXT c = {};
    c.Version = POWER_REQUEST_CONTEXT_VERSION;
    c.Flags = POWER_REQUEST_CONTEXT_SIMPLE_STRING;
    static wchar_t why[] = L"TriDrake is running a language model";
    c.Reason.SimpleReasonString = why;
    const HANDLE h = PowerCreateRequest(&c);
    if (h != INVALID_HANDLE_VALUE) {
        PowerSetRequest(h, PowerRequestSystemRequired);
        PowerSetRequest(h, PowerRequestExecutionRequired);
    }
}

} // namespace tridrake
