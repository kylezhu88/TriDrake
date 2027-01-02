// tridrake: talk to Qwen4-35B-A3B in a terminal
#include "check.h"
#include "front.h"
#include "offer.h"
#include "accel/room.h"
#include "base/cores.h"
#include "base/leave.h"
#include "base/options.h"
#include "base/utf8.h"
#include "base/wide.h"
#include "base/windows.h"
#include "run/generate.h"
#include "run/host.h"
#include "run/prompt_reader.h"
#include "run/sampler.h"
#include "run/saved.h"
#include "run/settings.h"
#include "run/tokenizer.h"
#include "serve/serve.h"
#include <algorithm>
#include <bit>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <io.h>
#include <random>
#include <sstream>
#include <delayimp.h>

using namespace tridrake;

static const char* USAGE = R"(tridrake [options] [question]

Without a question it starts a conversation. In it:
  /file <path>   adds a text file to the next message
  /image <path>  adds a picture (PNG, JPEG, GIF, BMP, WebP)
  /save <path>   writes the conversation to the SSD (11.5 KB per token), /load <path> goes on with it, without reading it again
  /new           forgets everything
  /quit          ends. Ctrl+C stops an answer

  --serve              answer programs instead: a local server for the OpenAI and Anthropic APIs, see docs/SERVER.md
  --port <n>           where it listens (default 8484)
  --host <address>     lets other machines use the server too: 0.0.0.0, or one IPv4 address of this computer. Needs --api-key, and Windows'
                       firewall has to let them in. The connection is not encrypted: only for networks that you trust
  --api-key <key>      requests must bring this key, at least 8 characters
  --keep <GiB>         memory for conversations that wait while another one is answered (default 4; 0 = remember only one)

  --ctx <tokens>       length of the conversation the engine has room for (default 32768, with --serve 131072)
  --file <path>        put a text file before the question (may be repeated)
  --image <path>       show a picture with the question (may be repeated); needs --mmproj
  --image-pieces <n>   how finely pictures are seen, in squares of 32 x 32 pixels: up to 4096 (default 2116)
  --load <path>        go on with a saved conversation
  --effort <how much>  how much the model thinks first: off, low, high (default), xhigh
  --system <text>      a system message
  --max <tokens>       longest answer (default: until the model ends it)
  --temp <t> --top-k <k> --top-p <p> --seed <n>   random choice of words (defaults 1.0, 20, 0.95); --greedy always takes the likeliest.
                       --temperature is the same as --temp
  --both               read prompts on NPU and GPU together (default); if the GPU cannot be used, on the NPU alone
  --npu                on the NPU alone: faster below about 3,000 tokens, slower above, and the GPU stays free
  --gpu                on the GPU alone; the NPU is not used
  --npu-cpu            on NPU and CPU: the CPU computes the experts, the NPU everything else, and the CPU writes. TriDrake does this by itself
                       where NPU and GPU cannot use enough memory for the whole model, on computers with 32 GB
  --gpu-attn           the attention of the sparse layers runs on the GPU, which then holds their cache; reads on NPU and
                       CPU (--npu-cpu is implied); for contexts too long for the NPU's address window
  --gpu-attn-q4        the same, with Q4_0 keys and values in that cache (half the memory, a little less accurate); --gpu-attn
                       takes Q4_0 by itself when Q8_0 would not fit

  --mode quiet         the GPU writes: usually faster than the CPU and much cooler. With --gpu: without the NPU. --write-gpu is the same.
                       This is the default for contexts of up to 262144 tokens,
                       and for longer ones if there is enough memory
  --mode long-context  the CPU writes, for about twice the power. Long texts are read 1.2 to 1.5 times as fast as in the quiet mode, or as fast as
                       there if Windows allows NPU and GPU more memory (graphics-memory.ps1). --write-cpu is the same.
                       This is the default for longer contexts, except on processors with 6 fast cores or with enough memory for the quiet mode
  --npu-layers <n>     how many of the 40 layers the NPU reads, the GPU reads the others (default: 27, or what there is room for)
  --cpu                use only the CPU
  --no-drafts          write one token at a time
  --check              tests on this computer whether NPU and GPU compute correctly, and how fast, and prints a report without personal data.
                       Takes two to four minutes
  --quiet              no thinking, no times
  --model <file> --draft <file>   the model and the draft model, GGUF files; without the draft model it writes more slowly
  --mmproj <file>      the picture encoder, a file of its own
  --update             looks for a newer version on GitHub and, after a yes, puts it in the place of this one. Models and settings stay
  --no-update-check    does not look for a newer version at the start. Otherwise TriDrake asks GitHub, and then you, if you sit at the window
  --settings <file>    options from this file, not from tridrake.json next to tridrake.exe. An example:
                       { "model": "C:/models/model.gguf", "draft": "C:/models/draft.gguf", "port": 8484, "mode": "quiet", "temperature": 0.7 }

Answers go to standard output, everything else to standard error.
)";

static std::atomic<bool> stop{false};

static bool serving = false;

// llama.dll and ggml.dll are loaded when they are first used. Without this a missing file ends the program with a number, which looks like a stuck NPU.
static FARPROC WINAPI cannot_load(unsigned what, DelayLoadInfo* info) {
    if (what != dliFailLoadLib && what != dliFailGetProc) return nullptr;
    fprintf(
        stderr,
        "%s, or a file that it needs, is missing or damaged (error %lu). It belongs to TriDrake: please unpack the ZIP "
        "file again\n",
        info->szDll, info->dwLastError);
    leave(1);
    return nullptr;
}

extern "C" const PfnDliHook __pfnDliFailureHook2 = cannot_load;

static BOOL WINAPI on_ctrl(DWORD event) {
    const bool key = event == CTRL_C_EVENT || event == CTRL_BREAK_EVENT, alone = !behind::here();
    if (!key && !serving && alone) return FALSE;
    stop = true;
    stop.notify_all();
    if (!key && alone)
        Sleep(INFINITE); // the window was closed: Windows ends the program five seconds from now, or when this returns
    return TRUE;         // the program ends by itself: the NPU or GPU must not be left in the middle of its start
}

// one line from the console (any language) or from a pipe; false at the end
static bool read_line(std::string& line) {
    line.clear();
    const HANDLE in = GetStdHandle(STD_INPUT_HANDLE);
    DWORD mode;
    if (GetConsoleMode(in, &mode)) {
        std::wstring all;
        wchar_t w[1024];
        DWORD n = 0;
        do {
            if (!ReadConsoleW(in, w, 1024, &n, nullptr) || !n) return false;
            all.append(w, n);
        } while (all.back() != L'\n');
        line = utf8(all);
        if (line[0] == 26) return false; // Ctrl+Z
    } else {
        char buf[4096];
        bool any = false;
        behind::ask_for_line();
        while (fgets(buf, sizeof buf, stdin)) {
            any = true;
            line += buf;
            if (line.back() == '\n') break;
        }
        if (!any || (behind::window(0) && line[0] == 26)) return false;
    }
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
    return true;
}

static bool add_file(std::string& text, const std::string& path) {
    std::ifstream f(wide(path).c_str(), std::ios::binary);
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path.c_str());
        return false;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    text += ss.str() + "\n\n";
    return true;
}

// prints text as it comes; a character is held back until all of its bytes are there
class Printer {
public:
    explicit Printer(bool show_thinking) : show(show_thinking), color(_isatty(_fileno(stderr)) || behind::window(2)) {}

    void thinking(bool on) {
        flush();
        think = on;
        if (show && color) fputs(on ? "\x1b[2m" : "\x1b[0m", stderr);
        if (!on && show) fputs("\n\n", stderr);
        start = !on;
    }

    void add(const std::string& s) {
        held += s;
        write(whole_characters(held));
    }

    void flush() { write(held.size()); }

private:
    void write(size_t n) {
        size_t from = 0;
        while (start && from < n && (held[from] == '\n' || held[from] == ' '))
            ++from; // the answer starts with its first word
        if (from < n) start = false;
        FILE* f = think ? stderr : stdout;
        if (!think || show) {
            fwrite(held.data() + from, 1, n - from, f);
            fflush(f);
        }
        held.erase(0, n);
    }

    std::string held;
    bool show, color, think = false, start = false;
};

struct Options {
    HostOptions host = HostOptions::from_env();
    HostOptions::Read asked = HostOptions::CPU_ONLY; // who was to read, before an NPU that does not work was left out
    Chat::Effort effort = Chat::Effort::high;
    Sampling sampling{1.0f, 20, 0.95f, 0};
    std::string system, question, files, saved;
    std::vector<std::string> images; // paths
    int pieces = Eyes::USUAL_PIECES;
    int most = INT_MAX;
    bool cpu = false, npu = false, gpu = false, both = false, npu_cpu = false, drafts = true, quiet = false,
         serve = false, check = false, update = false, update_check = true;
    int port = 8484;
    std::string address = ServeOptions().host, key;
    std::string notes; // for the user, before the work begins
    double keep = ServeOptions().keep;
};

// The options of the settings file and then those of the command line. file: empty = the one next to this program, if there is one
static bool settings_first(const std::vector<std::string>& line, const std::string& file,
                           std::vector<std::string>& all) {
    wchar_t self[MAX_PATH * 4];
    GetModuleFileNameW(nullptr, self, MAX_PATH * 4);
    const auto path = file.empty() ? std::filesystem::path(self).parent_path() / L"tridrake.json"
                                   : std::filesystem::absolute(wide(file));
    all = with_command_line({}, line);
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (file.empty()) return true;
        fprintf(stderr, "cannot read %s\n", file.c_str());
        return false;
    }
    std::stringstream text;
    text << f.rdbuf();
    const Settings s = read_settings(text.str(), utf8(path.parent_path().c_str()));
    if (!s.problem.empty()) {
        fprintf(stderr, "%s: %s\n", utf8(path.c_str()).c_str(), s.problem.c_str());
        return false;
    }
    all = with_command_line(s.options, line);
    return true;
}

static std::string random_key() {
    std::random_device random; // Windows' generator for secrets
    char s[33];
    for (int i = 0; i < 4; ++i) snprintf(s + 8 * i, 9, "%08x", random());
    return s;
}

// where the server listens, and with which key
static bool may_listen(Options& o) {
    const std::string local = ServeOptions().host;
    if (o.address == "localhost") o.address = local;
    int part[4], end = 0;
    if (sscanf_s(o.address.c_str(), "%3d.%3d.%3d.%3d%n", part, part + 1, part + 2, part + 3, &end) != 4 ||
        end != (int) o.address.size() || std::any_of(part, part + 4, [](int p) { return p < 0 || p > 255; })) {
        fputs("--host is an IPv4 address of this computer, or 0.0.0.0 for all of them\n", stderr);
        return false;
    }
    if (o.key.empty() && o.address != local) {
        fprintf(stderr,
                "--host lets other machines use the model, so it needs a key that they have to send: --api-key <key>\n"
                "A random one that you can take: %s\n",
                random_key().c_str());
        return false;
    }
    if (!o.key.empty() &&
        (o.key.size() < 8 || std::any_of(o.key.begin(), o.key.end(), [](char c) { return c < 33 || c > 126; }))) {
        fputs("--api-key needs at least 8 characters: English letters, digits and signs, no spaces\n", stderr);
        return false;
    }
    return true;
}

static bool uses_npu(const HostOptions& o) {
    return o.read == HostOptions::ON_NPU || o.read == HostOptions::ON_BOTH || o.read == HostOptions::ON_NPU_AND_CPU;
}

// The NPU must not be used: the GPU reads, or the CPU if only the NPU was wanted. why: for the user
static void without_npu(Options& o, const char* why) {
    if (!uses_npu(o.host)) return;
    o.notes += why;
    o.host.read = o.host.read == HostOptions::ON_BOTH ? HostOptions::ON_GPU : HostOptions::CPU_ONLY;
    if (o.host.gpu_attention) {
        o.notes += "and the GPU's attention of the sparse layers needs the NPU and CPU reader: it is not used\n";
        o.host.gpu_attention = o.host.gpu_attn_q4 = false;
    }
}

static bool parse(int argc, wchar_t** argv, Options& o) {
    bool write = false, write_cpu = false; // asked for here, not in the environment
    std::vector<std::string> line;
    for (int i = 1; i < argc; ++i) line.push_back(utf8(argv[i]));
    std::string file;
    if (const auto at = std::find(line.begin(), line.end(), "--settings"); at != line.end()) {
        if (at + 1 == line.end()) {
            fputs("--settings needs a value\n", stderr);
            return false;
        }
        file = at[1];
        line.erase(at, at + 2);
    }
    std::vector<std::string> a;
    if (!settings_first(line, file, a)) return false;
    o.serve = std::find(a.begin(), a.end(), "--serve") != a.end();
    o.host.context = env_int("TRIDRAKE_CTX", o.serve ? 131072 : 32768); // coding tools send long texts
    for (size_t i = 0; i < a.size(); ++i) {
        const std::string& k = a[i];
        auto value = [&]() -> std::string {
            if (i + 1 < a.size()) return a[++i];
            fprintf(stderr, "%s needs a value\n", k.c_str());
            exit(1);
        };
        if (k == "--ctx")
            o.host.context = atoi(value().c_str());
        else if (k == "--file") {
            if (!add_file(o.files, value())) return false;
        } else if (k == "--image") {
            o.images.push_back(value());
        } else if (k == "--image-pieces") {
            o.pieces = std::clamp(atoi(value().c_str()), 64, MOST_PIECES);
        } else if (k == "--effort") {
            const std::string v = value();
            const char* const names[] = {"off", "low", "high", "xhigh"};
            const auto at = std::find(std::begin(names), std::end(names), v);
            if (at == std::end(names)) {
                fputs("--effort is off, low, high or xhigh\n", stderr);
                return false;
            }
            o.effort = Chat::Effort(at - names);
        } else if (k == "--load")
            o.saved = value();
        else if (k == "--system")
            o.system = value();
        else if (k == "--max")
            o.most = std::max(1, atoi(value().c_str()));
        else if (k == "--temp" || k == "--temperature")
            o.sampling.temperature = (float) atof(value().c_str());
        else if (k == "--top-k")
            o.sampling.top_k = atoi(value().c_str());
        else if (k == "--top-p")
            o.sampling.top_p = (float) atof(value().c_str());
        else if (k == "--seed")
            o.sampling.seed = strtoull(value().c_str(), nullptr, 10);
        else if (k == "--greedy")
            o.sampling.temperature = 0;
        else if (k == "--cpu")
            o.cpu = true;
        else if (k == "--npu")
            o.npu = true;
        else if (k == "--npu-cpu")
            o.npu_cpu = true;
        else if (k == "--gpu-attn")
            o.host.gpu_attention = o.npu_cpu = true; // the split reader is where the GPU's attention lives
        else if (k == "--gpu-attn-q4")
            o.host.gpu_attention = o.host.gpu_attn_q4 = o.npu_cpu = true;
        else if (k == "--gpu")
            o.gpu = true;
        else if (k == "--write-gpu") // also what became of "--mode quiet" (settings.cpp)
            write = o.host.gpu_writes = true;
        else if (k == "--mode") {
            fprintf(stderr, "unknown mode %s: there are --mode quiet and --mode long-context\n", value().c_str());
            return false;
        } else if (k == "--write-cpu")
            write_cpu = true, o.host.gpu_writes = false;
        else if (k == "--npu-layers")
            o.host.npu_layers = atoi(value().c_str());
        else if (k == "--both")
            o.both = true;
        else if (k == "--no-drafts")
            o.drafts = o.host.copies = false;
        else if (k == "--quiet")
            o.quiet = true;
        else if (k == "--serve")
            ;
        else if (k == "--check")
            o.check = true;
        else if (k == "--update")
            o.update = true;
        else if (k == "--no-update-check")
            o.update_check = false;
        else if (k == "--port")
            o.port = atoi(value().c_str());
        else if (k == "--host")
            o.address = value();
        else if (k == "--api-key")
            o.key = value();
        else if (k == "--keep")
            o.keep = std::max(0., atof(value().c_str()));
        else if (k == "--model")
            o.host.model = value();
        else if (k == "--draft")
            o.host.draft = value();
        else if (k == "--mmproj")
            o.host.encoder = value();
        else if (k == "--help") {
            fputs(USAGE, stdout);
            exit(0);
        } else if (k.rfind("--", 0) == 0) {
            fprintf(stderr, "unknown option %s. tridrake --help lists them all\n", k.c_str());
            return false;
        } else
            o.question += (o.question.empty() ? "" : " ") + k;
    }
    if (o.port < 1 || o.port > 65535) {
        fputs("--port must be between 1 and 65535\n", stderr);
        return false;
    }
    if (o.serve && !may_listen(o)) return false;
    if (o.serve && (!(o.question + o.files + o.system + o.saved).empty() || !o.images.empty())) {
        fputs("--serve takes no question, --file, --image, --system or --load: programs send their own\n", stderr);
        return false;
    }
    if (o.host.context < 1024 || o.host.context > 1048576) {
        fputs("--ctx must be between 1024 and 1048576\n", stderr);
        return false;
    }
    if (o.cpu + o.npu + o.gpu + o.both + o.npu_cpu > 1) {
        fputs(o.host.gpu_attention
                  ? "--gpu-attn reads on --npu-cpu: it cannot be combined with --both, --npu, --gpu or --cpu\n"
                  : "--both, --npu, --gpu, --npu-cpu and --cpu exclude each other\n",
              stderr);
        return false;
    }
    if (write && write_cpu) {
        fputs("--mode quiet (--write-gpu) and --mode long-context (--write-cpu) exclude each other\n", stderr);
        return false;
    }
    if (write && (o.cpu || o.npu || o.npu_cpu)) {
        fputs("--mode quiet (--write-gpu) needs the GPU: it goes with --both or --gpu\n", stderr);
        return false;
    }
    if (o.host.npu_layers < 0 || o.host.npu_layers >= N_LAYER) {
        fputs("--npu-layers must be between 1 and 39\n", stderr);
        return false;
    }
    const bool alone = o.npu || (!o.both && !o.host.own_graph); // llama.cpp's reader has no part for the GPU
    o.host.read = o.cpu       ? HostOptions::CPU_ONLY
                  : o.gpu     ? HostOptions::ON_GPU
                  : o.npu_cpu ? HostOptions::ON_NPU_AND_CPU
                  : alone     ? HostOptions::ON_NPU
                              : HostOptions::ON_BOTH;
    o.asked = o.host.read;
    if (!env("TRIDRAKE_NO_NPU", "").empty())
        without_npu(o, "the NPU does not work, so TriDrake goes on without it. Restarting Windows usually helps\n");
    const bool gpu_reads = o.host.read == HostOptions::ON_GPU || o.host.read == HostOptions::ON_BOTH;
    // six fast cores write too slowly, so there the GPU writes even if the NPU reads little
    o.host.free_choice = gpu_reads && !write && !o.both && !o.gpu && env("TRIDRAKE_WRITE", "").empty() &&
                         std::popcount(cores().fast) >= 10;
    if (gpu_reads && !write && !write_cpu && env("TRIDRAKE_WRITE", "").empty()) {
        const bool is_long = o.host.context > QUIET_UP_TO; // only then the limit matters, and asking for it takes 100 ms
        const double limit = is_long ? graphics_room().limit : 0;
        o.host.gpu_writes = quiet_suits(o.host.context, std::popcount(cores().fast), limit, ram().free);
        if (!o.host.gpu_writes)
            o.notes +=
                "note: for a context of more than 262,144 tokens TriDrake takes the long-context mode: the CPU "
                "writes, and more memory stays free, but it takes about twice the power. --mode quiet changes that\n";
        if (!o.host.gpu_writes && limit < QUIET_LIMIT && ram().total * 0.8 >= QUIET_LIMIT)
            o.notes += "note: Windows can allow NPU and GPU more memory (graphics-memory.ps1). Then the quiet mode reads "
                       "such texts faster than this one\n";
    }
    if (o.host.read == HostOptions::ON_NPU && !o.host.own_graph && o.host.context > 131072)
        o.notes +=
            "note: with llama.cpp's reader, contexts over 131,072 tokens are untested; a crash of the NPU needs a "
            "restart of Windows\n";
    else if (o.host.context > 262144 && o.host.gpu_attention)
        o.notes += "note: with --gpu-attn the sparse layers' cache takes Q4_0 keys and values when Q8_0 would not fit "
                   "(6.4 KB a token against 11.5); the writer reads that cache in place\n";
    else if (o.host.context > 262144)
        o.notes += "note: a context of 524,288 tokens needs about 33 GiB of free memory\n";
    o.host.reader_optional = true;
    if (!o.drafts) o.host.draft.clear();
    return true;
}

// false: there was one question, and it got no answer
static bool talk(Host& host, const Tokenizer& tok, const Options& o) {
    Engine& e = *host.engine;
    Drafter* d = host.drafter.get();
    PromptReader reader{e, d, host.with_reader ? host.reader.get() : nullptr};
    if (host.eyes)
        reader.see = [&](const std::vector<int>& text, int from) {
            return host.eyes->see(text, from);
        };
    Chat chat(tok, o.effort, o.system);
    Sampler sampler(o.sampling);
    std::string files = o.files, line = o.question;
    std::vector<Eyes::Seen> shown; // all pictures of the conversation; the last `fresh` go with the next message
    size_t fresh = 0;
    auto show = [&](const std::string& path) {
        std::ifstream f(wide(path).c_str(), std::ios::binary);
        std::stringstream ss;
        ss << f.rdbuf();
        Eyes::Seen s;
        const std::string error = !host.eyes ? "there is no picture encoder; name its file with --mmproj"
                                  : !f       ? "cannot open it"
                                             : host.eyes->look(ss.str(), o.pieces, s);
        if (!error.empty()) {
            fprintf(stderr, "%s: %s\n", path.c_str(), error.c_str());
            return false;
        }
        shown.push_back(s);
        ++fresh;
        return true;
    };
    for (auto& path : o.images)
        if (!show(path) && !o.question.empty()) return false;
    const bool once = !o.question.empty();
    bool answered = true;
    auto load = [&](const std::string& path) {
        const std::string error = load_conversation(path, e, d);
        if (error.empty()) {
            chat.resume();
            answered = tok.ends_text(e.history.back());
            fprintf(stderr, "%d tokens loaded\n", e.n);
        } else {
            fprintf(stderr, "%s\n", error.c_str());
            if (e.history.empty()) {
                chat.restart();
                answered = true;
            } else
                fputs("the conversation goes on as it was\n", stderr);
        }
        return error.empty();
    };
    if (!o.saved.empty() && !load(o.saved) && once) return false;
    for (;;) {
        if (!once) {
            fputs("\n> ", stderr);
            stop = false;
            if (!read_line(line) || line == "/quit") return true;
            if (line.empty()) continue;
            if (line == "/new") {
                chat.restart();
                e.reset();
                answered = true;
                files.clear();
                shown.clear();
                fresh = 0;
                continue;
            }
            if (line.rfind("/file ", 0) == 0) {
                if (add_file(files, line.substr(6))) fputs("added to your next message\n", stderr);
                continue;
            }
            if (line.rfind("/image ", 0) == 0) {
                if (show(line.substr(7))) fputs("added to your next message\n", stderr);
                continue;
            }
            if (line.rfind("/load ", 0) == 0) {
                load(line.substr(6));
                continue;
            }
            if (line.rfind("/save ", 0) == 0) {
                const std::string error = save_conversation(line.substr(6), e, d);
                fprintf(stderr, "%s\n", error.empty() ? "saved" : error.c_str());
                continue;
            }
            if (line[0] == '/') {
                fputs("/file <path>, /image <path>, /save <path>, /load <path>, /new, /quit\n", stderr);
                continue;
            }
        }
        std::vector<int> all = e.history;
        std::vector<Picture> pictures;
        for (size_t i = shown.size() - fresh; i < shown.size(); ++i) pictures.push_back(shown[i].picture);
        const std::vector<int> message = chat.user(files + line, answered, pictures);
        all.insert(all.end(), message.begin(), message.end());
        if ((int) all.size() + 64 > e.ctx) {
            fprintf(stderr,
                    "The conversation would have %d tokens; there is room for %d. Use /new or a larger --ctx.\n",
                    (int) all.size(), e.ctx);
            if (once) return false;
            if (e.history.empty()) chat.restart();
            continue;
        }
        files.clear();
        fresh = 0;
        if (host.eyes) host.eyes->encoded = 0, host.eyes->ms = 0;
        if (!o.quiet && message.size() > 3000) fprintf(stderr, "[reading %d tokens]\n", (int) message.size());
        if (!reader.read(all)) {
            fprintf(stderr, "%s\n", reader.problem.empty() ? "reading failed" : reader.problem.c_str());
            if (once) return false;
            chat.restart();
            e.reset();
            shown.clear();
            answered = true;
            continue;
        }
        if (host.eyes) host.eyes->rest();

        Printer out(!o.quiet);
        if (o.effort != Chat::Effort::off) out.thinking(true);
        const int think_end = tok.encode("</think>", true).at(0);
        GenerateOptions g;
        g.copy = host.copies ? GenerateOptions::ALWAYS : GenerateOptions::NEVER;
        if (o.sampling.temperature > 0)
            g.choose = [&](const float* x) {
                return sampler(x, N_VOCAB);
            };
        answered = false;
        g.on_token = [&](int id) {
            if (tok.ends_text(id)) {
                answered = true;
                return false;
            }
            if (id == think_end)
                out.thinking(false);
            else
                out.add(host.M.text(id));
            return !stop;
        };
        const int first = g.choose ? g.choose(e.logits.p) : e.next[0];
        const Generated r = generate(e, d, first, o.most, g);
        reader.rest();
        out.flush();
        puts("");
        if (r.failed) {
            fprintf(stderr, "%s%s\n", o.quiet ? "" : "\x1b[0m", Model::NO_ROWS);
            if (once) return false;
            if (e.history.empty()) { // it had to forget the conversation
                chat.restart();
                shown.clear();
                answered = true;
            }
            continue;
        }
        if (!o.quiet) {
            fprintf(stderr, "\x1b[0m\n[");
            if (reader.kept) fprintf(stderr, "%d tokens known, ", reader.kept);
            if (host.eyes && host.eyes->encoded)
                fprintf(stderr, "encoded %d picture%s on the %s in %.1f s, ", host.eyes->encoded,
                        host.eyes->encoded > 1 ? "s" : "", host.eyes->where, host.eyes->ms / 1e3);
            fprintf(stderr, "read %d on the %s in %.1f s; wrote %d in %.1f s, %.1f per second",
                    (int) all.size() - reader.kept, reader.fast ? reader.fast_on : "CPU", reader.ms / 1e3,
                    (int) r.ids.size(), r.ms / 1e3, r.ids.size() * 1e3 / r.ms);
            if (r.on_writer) fprintf(stderr, " on the %s", r.on_writer->name);
            if (d) fprintf(stderr, ", %.1f per pass", double(r.ids.size()) / r.passes);
            fprintf(stderr, "; %d of %d tokens used]\n", e.n, e.ctx);
        }
        if (once) return true;
    }
}

// says what is missing
static bool files_are_there(const HostOptions& o) {
    if (o.model.empty()) {
        fputs("TriDrake needs a model file: Qwen4-35B-A3B as GGUF. Name it on the command line\n\n"
              "  tridrake --model C:\\models\\model.gguf --draft C:\\models\\draft.gguf\n\n"
              "or in the file tridrake.json next to tridrake.exe:\n\n"
              "  { \"model\": \"C:/models/model.gguf\", \"draft\": \"C:/models/draft.gguf\" }\n\n"
              "The draft model is optional and makes writing about 1.5 times as fast. docs/MODELS.md says which files "
              "fit.\n",
              stderr);
        return false;
    }
    for (const auto& [option, path] : {std::pair("--model", o.model), {"--draft", o.draft}, {"--mmproj", o.encoder}})
        if (std::error_code e; !path.empty() && !std::filesystem::is_regular_file(wide(path), e)) {
            fprintf(stderr, "there is no file %s (%s)\n", path.c_str(), option);
            return false;
        }
    return true;
}

// Grey for thinking: the old console window understands colours only if it is asked to. While this exists.
struct Colours {
    HANDLE h = GetStdHandle(STD_ERROR_HANDLE);
    DWORD mode = 0;
    bool window = GetConsoleMode(h, &mode);

    Colours() {
        if (window) SetConsoleMode(h, mode | ENABLE_PROCESSED_OUTPUT | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
    }

    ~Colours() {
        if (window) SetConsoleMode(h, mode);
    }
};

int wmain(int argc, wchar_t** argv) {
    Options o;
    if (!parse(argc, argv, o)) return 1;
    const bool first = !behind::here();
    if (o.update && first) return update_now();
    if (!files_are_there(o.host)) return 1;
    // a single question and --check should not wait for somebody
    if (int result; first && o.update_check && !o.check && o.question.empty() && offer_update(result)) return result;
    const Colours colours;
    if (!behind::here() && env_int("TRIDRAKE_FRONT", uses_npu(o.host))) { // for tests: 0 never, 1 always
        if (const int result = stay_in_front(uses_npu(o.host)); result >= 0) return result;
        // This process may be ended at any time, together with its window, so it must not open the NPU (front.h). It works as with --gpu, which
        // always is one process.
        without_npu(o, "Windows did not start TriDrake's second process, which protects the NPU when the window is "
                       "closed. So TriDrake goes on without the NPU\n");
    }
    if (uses_npu(o.host) && env_int("TRIDRAKE_TEST_ABORT", 0)) abort(); // as the library does if the NPU is stuck
    std::set_terminate([] { leave(3); });
    behind::listen([](unsigned long event) { on_ctrl(event); });
    listen_for_stop([] {
        stop = true;
        stop.notify_all();
    });
    fputs(o.notes.c_str(), stderr);
    const UINT page = GetConsoleOutputCP();
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCtrlHandler(on_ctrl, TRUE);
    int result = 1;
    {
        Tokenizer tok;
        Host host;
        const double t = now_ms();
        if (!tok.open(o.host.model))
            fprintf(stderr, "%s is not a model file that TriDrake can read\n", o.host.model.c_str());
        else if (behind::wait_for_the_last_one(), host.open(o.host)) {
            update_works();
            if (host.eyes) host.eyes->most = o.pieces;
            if (!o.quiet)
                fprintf(stderr,
                        host.with_reader ? "ready after %.0f s; the CPU reads until the %s can\n"
                                         : "ready after %.0f s\n",
                        (now_ms() - t) / 1e3, host.with_reader ? host.reader->name : "");
            if (host.npu_layers && !o.quiet)
                fprintf(stderr, "the %s writes; of the %d layers the NPU reads %d and the GPU the others\n",
                        host.writer->name, N_LAYER, host.npu_layers);
            if (o.serve) {
                serving = true;
                ServeOptions s;
                s.host = o.address;
                s.key = o.key;
                s.port = o.port;
                s.quiet = o.quiet;
                s.keep = o.keep;
                s.defaults.effort = o.effort;
                s.defaults.temperature = o.sampling.temperature;
                s.defaults.top_k = o.sampling.top_k;
                s.defaults.top_p = o.sampling.top_p;
                s.defaults.seed = o.sampling.seed;
                result = serve(host, tok, s, stop) ? 0 : 1;
            } else if (o.check) {
                result = check(host, tok, o.host, stop, o.asked, host.planned);
            } else {
                result = talk(host, tok, o) ? 0 : 1;
            }
            fflush(stdout); // now: with the GPU alone, what waits in the buffer is lost when the process ends
            if (host.with_reader && !o.quiet)
                fprintf(stderr,
                        behind::window(2)
                            ? "the memory of the %s is given back in the background; this takes up to a minute\n"
                        : host.reader->stage == Reader::STARTING
                            ? "still starting the %s, which must not be interrupted; this takes up to two minutes\n"
                            : "giving back the memory of the %s; this takes up to a minute\n",
                        host.reader->name);
            behind::done(result);
        }
    } // waits for the reader if it is still starting
    SetConsoleOutputCP(page);
    return result;
}
