// The NPU as prompt reader: accuracy of the state it hands over, speed, choosing between CPU and NPU, start-up
#include "npu_jobs.h"
#include "accel/room.h"
#include "base/options.h"
#include "run/saved.h"
#include <algorithm>
#include <array>
#include <psapi.h>
#include <thread>

namespace tridrake::lab {

// keys or values of the first n tokens as floats: [sparse layer][token][head][HEAD_DIM]
static std::vector<float> cache_rows(const Engine& e, bool values, int n) {
    std::vector<float> x(size_t(N_SPARSE) * n * N_KV_HEAD * HEAD_DIM);
    float* o = x.data();
    for (int a = 0; a < N_SPARSE; ++a)
        for (int p = 0; p < n; ++p)
            for (int g = 0; g < N_KV_HEAD; ++g, o += HEAD_DIM)
                e.cache.read(a, g, p, values, o);
    return x;
}

// An error over a whole text hides a few bad tokens, so show the spread over the tokens and where the worst are. x and y: [n][width].
static void token_errors(const char* what, const float* x, const float* y, int first, int n, int width) {
    std::vector<std::pair<double, int>> e(n);
    for (int p = 0; p < n; ++p) e[p] = {relative_error(x + size_t(p) * width, y + size_t(p) * width, width), first + p};
    std::sort(e.rbegin(), e.rend());
    printf("    %-14s median %.3f, 1 in 10 above %.3f, 1 in 100 above %.3f; worst:", what, e[n / 2].first,
           e[n / 10].first, e[n / 100].first);
    for (int i = 0; i < std::min(n, 8); ++i) printf(" %d (%.2f)", e[i].second, e[i].first);
    puts("");
}

int npu_state(NpuBench b, const std::string& names) {
    Engine& e = b.e;
    Drafter& d = b.d;
    Reader& r = b.r;
    const std::string& ref = b.ref;
    for (const std::string& nm : split(names, ';')) {
        auto t = load<int>(ref + "/" + nm + ".ids"), g = load<int>(ref + "/" + nm + ".greedy");
        const int n = (int) t.size();
        e.reset();
        d.reset();
        {
            const double t0 = now_ms();
            read_cpu(e, &d, t);
            printf("%s: read on the CPU at %.0f t/s\n", nm.c_str(), n * 1e3 / (now_ms() - t0));
        }
        const auto s = e.save();
        std::vector<float> lg(e.logits.p, e.logits + N_VOCAB);
        // later the NPU writes into the same cache, so the comparison needs a copy
        const std::vector<float> K = cache_rows(e, false, n), V = cache_rows(e, true, n);
        const std::vector<f16> I(e.index_pool.p, e.index_pool + e.index_pool.n), dk(d.K.p, d.K + d.K.n);
        const int cpu_next = e.next[0];
        int ok0 = 0;
        for (int x : g) {
            ok0 += e.next[0] == x;
            e.forward(&x, 1, 1, false);
        }
        if (!r.read(t, Drafter::WINDOW)) return 1;
        e.reset();
        d.reset();
        if (!r.give(e, &d)) return 1;
        printf("%s: ", nm.c_str());
        print_timing(r, n);
        printf("  DeltaNet state error by layer:");
        for (int l = 0; l < 30; ++l)
            printf(" %.3f", relative_error(e.delta_state + size_t(l) * 32 * 16384,
                                           &s.delta_state[size_t(l) * 32 * 16384], 32 * 16384));
        printf("\n  conv history:");
        for (int l = 0; l < N_LAYER; ++l)
            if (l % 4 != 3) {
                double x = 0;
                for (int k = 1; k <= 3; ++k) {
                    const size_t o = (size_t(l) * 64 + ((n - k) & 63)) * 8192;
                    x = std::max(x, relative_error(e.conv_ring + o, &s.conv_ring[o], 8192));
                }
                printf(" %.3f", x);
            }
        double px = 0;
        for (int k = 1; k <= 9; ++k) {
            const size_t o = size_t((n - k) & 63) * 8192;
            px = std::max(px, relative_error(e.ngram_ring + o, &s.ngram_ring[o], 8192));
        }
        printf("\n  n-gram conv history: %.3f\n  keys/values/index keys/last raw index keys:", px);
        const std::vector<float> K2 = cache_rows(e, false, n), V2 = cache_rows(e, true, n);
        for (int a = 0; a < 10; ++a) {
            const size_t part = size_t(n) * N_KV_HEAD * HEAD_DIM, from = a * part;
            const double k = relative_error(&K2[from], &K[from], part), v = relative_error(&V2[from], &V[from], part);
            double w = 0;
            for (int p = n & ~3; p < n; ++p) {
                const size_t o = (size_t(a) * 64 + (p & 63)) * 128;
                w = std::max(w, relative_error(e.index_raw + o, &s.index_raw[o], 128));
            }
            const size_t o = size_t(a) * (e.ctx / 4 + 1) * 128;
            printf(" %.3f/%.3f/%.3f/%.3f", k, v, relative_error(e.index_pool + o, &I[o], size_t(n / 4) * 128), w);
        }
        double dx = 0;
        for (int q = 0; q < 10; ++q) {
            const size_t o = size_t(q) * Drafter::DRING * 128;
            const int from = std::max(0, n - Drafter::WINDOW);
            dx = std::max(
                dx, relative_error(d.K + o + size_t(from) * 128, &dk[o + size_t(from) * 128], size_t(n - from) * 128));
        }
        printf("\n  spread over the tokens:\n");
        const size_t wide = N_KV_HEAD * HEAD_DIM;
        for (int l = 0; l < N_SPARSE; ++l)
            token_errors(("keys, layer " + std::to_string(l * 4 + 3)).c_str(), &K2[l * wide * n], &K[l * wide * n], 0,
                         n, (int) wide);
        const int held = std::min(n, Drafter::WINDOW);
        std::vector<float> dx1(size_t(held) * 128), dx2(dx1.size());
        for (int q = 0; q < 10; q += 2) {
            for (int p = 0; p < held; ++p) {
                const size_t o = (size_t(q) * Drafter::DRING + ((n - held + p) & (Drafter::DRING - 1))) * 128;
                for (int i = 0; i < 128; ++i) {
                    dx1[size_t(p) * 128 + i] = d.K[o + i];
                    dx2[size_t(p) * 128 + i] = dk[o + i];
                }
            }
            token_errors(("drafter, " + std::to_string(q / 2)).c_str(), dx1.data(), dx2.data(), n - held, held, 128);
        }
        printf("  drafter keys %.3f; last logits %.3f; next token %s", dx,
               relative_error(e.logits.p, lg.data(), N_VOCAB), e.next[0] == cpu_next ? "the same" : "DIFFERENT");
        int ok = 0;
        for (int x : g) {
            ok += e.next[0] == x;
            e.forward(&x, 1, 1, false);
        }
        printf("; llama.cpp's next token matched %d of %d after the reader, %d after the CPU\n", ok, (int) g.size(),
               ok0);
    }
    return 0;
}

// text after a split point: how probable is every next token when the prompt was read by the NPU, and when by the CPU?
// text:first+second lets the NPU read in two goes, as in a second turn
int npu_nll(NpuBench b, const std::string& list) {
    Engine& e = b.e;
    Reader& r = b.r;
    const int most = env_int("TRIDRAKE_TAIL", 384);
    std::vector<double> change;
    for (const std::string& it : split(list, ';')) {
        const auto c = it.find(':'), plus = it.find_first_of("+~", c + 1);
        const bool cpu_first = plus != std::string::npos && it[plus] == '~';
        const std::string nm = it.substr(0, c);
        const auto t = load<int>(b.ref + "/" + nm + ".ids");
        const int part = plus == std::string::npos ? 0 : atoi(it.c_str() + c + 1);
        const int cut = part + atoi(it.c_str() + (part ? plus : c) + 1), end = std::min((int) t.size() - 1, cut + most);
        if (cut < 1 || cut >= end) return 1;
        const std::vector<int> prompt(t.begin(), t.begin() + cut);
        std::vector<float> x[2];
        double first[2], read_s[2], score_s[2], sum[2] = {};
        Meter mt;
        mt.begin();
        for (int cpu = 0; cpu < 2; ++cpu) {
            e.reset();
            e.capture = false;
            const double t0 = now_ms();
            if (cpu)
                read_cpu(e, nullptr, prompt);
            else {
                r.clear();
                if (cpu_first) {
                    read_cpu(e, nullptr, {t.begin(), t.begin() + part});
                    if (!r.take(e)) return 1;
                } else if (part && !r.read({t.begin(), t.begin() + part}, 0))
                    return 1;
                if (!r.read(prompt, 0) || !r.give(e, nullptr)) return 1;
            }
            const double t1 = now_ms();
            first[cpu] = nll_of(e.logits.p, t[cut]);
            x[cpu].resize(end - cut);
            score(e, t, cut, end, x[cpu].data());
            read_s[cpu] = (t1 - t0) / 1e3;
            score_s[cpu] = (now_ms() - t1) / 1e3;
        }
        mt.end();
        const size_t n = x[0].size();
        for (size_t i = 0; i < n; ++i) {
            sum[0] += x[0][i];
            sum[1] += x[1][i];
            change.push_back(x[0][i] - x[1][i]);
        }
        if (part) printf("read in two goes, %d%s + %d: ", part, cpu_first ? " by the CPU" : "", cut - part);
        printf("%s, prompt %d tokens, next %d: perplexity %.4f after the reader, %.4f after the CPU (%+.2f%%); first "
               "token %.3f / %.3f\n",
               nm.c_str(), cut, (int) n, std::exp(sum[0] / n), std::exp(sum[1] / n),
               100 * (std::exp((sum[0] - sum[1]) / n) - 1), first[0], first[1]);
        printf("      read in %.1f s (reader) and %.1f s (CPU); the rest %.1f and %.1f s\n", read_s[0], read_s[1],
               score_s[0], score_s[1]);
        if (getenv("TRIDRAKE_POWER")) mt.print(cut * 2 + most * 2, "token");
    }
    print_change("all: after the reader against after the CPU", change);
    printf(", %d tokens\n", (int) change.size());
    return 0;
}

int npu_run(NpuBench bench, const std::string& names, int gen, bool both) {
    Engine& e = bench.e;
    Drafter& d = bench.d;
    Reader& r = bench.r;
    const std::string& ref = bench.ref;
    const Model& M = bench.M;
    const Policy policy(env("TRIDRAKE_POLICY", "4/0.4/32768"));
    for (const std::string& nm : split(names, ';')) {
        auto t = load<int>(ref + "/" + nm + ".ids");
        const int n = (int) t.size();
        Generated b;
        Meter m;
        double cpu_ms = 0;
        int cpu_first = -1;
        if (both) {
            e.reset();
            d.reset();
            d.choose(policy.list);
            const double t0 = now_ms();
            read_cpu(e, &d, t);
            cpu_ms = now_ms() - t0;
            cpu_first = e.next[0];
            b = generate(e, &d, cpu_first, gen, {.policy = policy});
        }
        e.reset();
        d.reset();
        d.choose(policy.list);
        e.team.idle();
        r.clear();
        m.begin();
        const bool ok = r.read(t, Drafter::WINDOW) && r.give(e, &d);
        m.end();
        if (!ok) return 1;
        printf("%s: ", nm.c_str());
        print_timing(r, n);
        m.print(n, "prompt token");
        const int first = e.next[0];
        const auto snap = e.save();
        const Generated a = measured(e, &d, first, gen, policy, m);
        const int k = (int) a.ids.size();
        printf(
            "  then %d tokens with drafts: %.2f t/s, %.2f tokens per pass, %d of %d guesses kept, copied in %d of %d "
            "passes",
            k, k * 1e3 / a.ms, double(k) / a.passes, a.kept, a.guessed, a.copied, a.passes);
        if (both) {
            int same = 0;
            while (same < gen && a.ids[same] == b.ids[same]) ++same;
            printf(" | read on the CPU: %.0f t/s, then %.2f t/s, %.2f tokens per pass, %d of %d kept; first token %s, "
                   "same text for %d of %d",
                   n * 1e3 / cpu_ms, b.ids.size() * 1e3 / b.ms, double(b.ids.size()) / b.passes, b.kept, b.guessed,
                   first == cpu_first ? "the same" : "different", same, gen);
        }
        printf("\n");
        m.print(k, "token");
        e.load(snap);
        Generated o = generate(e, nullptr, first, std::min(gen, 64));
        int same = 0;
        while (same < (int) o.ids.size() && o.ids[same] == a.ids[same]) ++same;
        printf("  one by one: %.2f t/s, %s\n", o.ids.size() * 1e3 / o.ms,
               same == (int) o.ids.size() ? "same text as with drafts" : "TEXT DIFFERS from drafts");
        printf("  text: %s\n", preview(M, a.ids).c_str());
    }
    return 0;
}

// where reading time goes: NPU without and with draft features, then the CPU; with page faults and CPU time
int npu_time(NpuBench b, const std::string& names) {
    Engine& e = b.e;
    Drafter& d = b.d;
    Reader& r = b.r;
    const std::string& ref = b.ref;
    auto use = [] {
        PROCESS_MEMORY_COUNTERS m{};
        m.cb = sizeof m;
        K32GetProcessMemoryInfo(GetCurrentProcess(), &m, sizeof m);
        FILETIME a, b, k, u;
        GetProcessTimes(GetCurrentProcess(), &a, &b, &k, &u);
        auto t = [](FILETIME f) {
            return ((uint64_t(f.dwHighDateTime) << 32) | f.dwLowDateTime) * 1e-4;
        };
        return std::array<double, 3>{(double) m.PageFaultCount, t(k), t(u)};
    };
    for (const std::string& nm : split(names, ';')) {
        auto t = load<int>(ref + "/" + nm + ".ids");
        const int n = (int) t.size();
        auto line = [&](const char* what, auto&& f) {
            const auto a = use();
            const double t0 = now_ms();
            f();
            const double ms = now_ms() - t0;
            const auto b = use();
            printf("  %-28s %6.0f ms, %4.0f t/s | %.0f page faults, CPU %.0f ms in Windows, %.0f ms in the program\n",
                   what, ms, n * 1e3 / ms, b[0] - a[0], b[1] - a[1], b[2] - a[2]);
        };
        printf("%s, %d tokens\n", nm.c_str(), n);
        auto npu = [&](const char* what, int want) {
            r.clear();
            line(what, [&] { r.read(t, want); });
        };
        auto cpu = [&](const char* what, int gen) {
            e.reset();
            d.reset();
            line(what, [&] { read_cpu(e, &d, t); });
            if (gen) {
                const Generated g = generate(e, &d, e.next[0], gen);
                printf("  (then %d tokens at %.1f t/s)\n", gen, g.ids.size() * 1e3 / g.ms);
            }
        };
        npu("reader, no features", 0);
        npu("reader, with draft features", Drafter::WINDOW);
        cpu("CPU", 0);
        npu("reader right after the CPU", Drafter::WINDOW);
        npu("reader again", Drafter::WINDOW);
        cpu("CPU", 96);
        npu("reader after CPU writing", Drafter::WINDOW);
        npu("reader again", Drafter::WINDOW);
    }
    return 0;
}

// turn 1: prompt, 96 generated tokens; turn 2: 400 more tokens of text. The NPU context stops at the end of prompt 1 and reads the rest in one go; a fresh read of everything is the reference.
int npu_turns(NpuBench b, const std::string& nm) {
    Engine& e = b.e;
    Drafter& d = b.d;
    Reader& r = b.r;
    const std::string& ref = b.ref;
    auto t = load<int>(ref + "/" + nm + ".ids");
    const int cut = std::max(1, (int) t.size() - 400), gen = 96;
    std::vector<int> a(t.begin(), t.begin() + cut);
    e.reset();
    d.reset();
    d.choose(32768);
    if (!r.read(a, Drafter::WINDOW) || !r.give(e, &d)) return 1;
    Generated g = generate(e, &d, e.next[0], gen);
    a.insert(a.end(), g.ids.begin(), g.ids.end());
    a.insert(a.end(), t.begin() + cut, t.end());
    std::vector<float> lg[2];
    std::vector<int> ids[2];
    for (int fresh = 0; fresh < 2; ++fresh) {
        if (fresh)
            r.clear();
        else if (r.takes() && !r.take(e))
            return 1;
        const int had = (int) r.seen.size();
        if (!r.read(a, Drafter::WINDOW)) return 1;
        e.reset();
        if (!r.give(e, &d)) return 1;
        printf("%s turn 2, %s: %d tokens, %d new for the reader | ", nm.c_str(),
               fresh ? "read from the start" : "continued", (int) a.size(), (int) a.size() - had);
        print_timing(r, (int) a.size() - had);
        lg[fresh].assign(e.logits.p, e.logits + N_VOCAB);
        Generated q = generate(e, &d, e.next[0], 64);
        ids[fresh] = q.ids;
        printf("  then %.2f t/s, %.2f tokens per pass\n", q.ids.size() * 1e3 / q.ms, double(q.ids.size()) / q.passes);
    }
    int same = 0;
    while (same < 64 && ids[0][same] == ids[1][same]) ++same;
    printf("  last logits differ by %.3f; same text for %d of 64\n",
           relative_error(lg[0].data(), lg[1].data(), N_VOCAB), same);
    return 0;
}

static double process_cpu_ms() {
    FILETIME a, b, k, u;
    GetProcessTimes(GetCurrentProcess(), &a, &b, &k, &u);
    auto ms = [](FILETIME f) { return double(uint64_t(f.dwHighDateTime) << 32 | f.dwLowDateTime) / 1e4; };
    return ms(k) + ms(u);
}

static double free_ram_gib() {
    MEMORYSTATUSEX m = {};
    m.dwLength = sizeof m;
    GlobalMemoryStatusEx(&m);
    return double(m.ullAvailPhys) / (1 << 30);
}

// a question about a text, read by whichever engine is quicker, answered with drafts until the end mark
int npu_ask(NpuBench b, const std::string& names, int gen, bool lookahead) {
    Engine& e = b.e;
    Drafter& d = b.d;
    Reader& r = b.r;
    const std::string& ref = b.ref;
    const Model& M = b.M;
    for (const std::string& nm : split(names, ';')) {
        auto t = load<int>(ref + "/" + nm + ".ids");
        r.clear();
        e.reset();
        PromptReader P{e, &d, &r};
        P.reader_only = true;
        Meter m;
        m.begin();
        P.read(t);
        m.end();
        if (P.failed) return 1;
        printf("%s: %d tokens, %d read on the CPU, %d on the reader, in %.2f s (%.0f t/s; the reader's part %.2f s, "
               "copy out "
               "%.0f ms, into the engine %.0f, drafter %.0f)\n",
               nm.c_str(), (int) t.size(), P.cpu, P.fast, P.ms / 1e3, t.size() * 1e3 / P.ms, r.read_ms / 1e3, r.save_ms,
               r.fill_ms, r.draft_ms);
        m.print((double) t.size(), "prompt token");
        GenerateOptions o;
        o.lookahead = lookahead;
        if (getenv("TRIDRAKE_POLICY")) o.policy = Policy(env("TRIDRAKE_POLICY", "")); // otherwise that of whoever writes
        const double cpu = process_cpu_ms();
        m.begin();
        const Generated g = generate(e, &d, e.next[0], gen, o);
        m.end();
        printf("  writing: %d passes, %d of %d guesses right, %.2f ms to check and %.2f ms to draft per pass, %.2f cores, %.1f GiB of RAM free\n",
               g.passes, g.kept, g.guessed, g.check_ms / g.passes, g.draft_ms / g.passes,
               (process_cpu_ms() - cpu) / g.ms, free_ram_gib());
        m.print((double) g.ids.size(), "token");
        printf("  ids:");
        for (int id : g.ids) printf(" %d", id);
        puts("");
        std::string s;
        for (int x : g.ids) {
            if (x == 248046) break;
            s += M.text(x);
        }
        printf("  %.1f t/s, %.2f tokens per pass; answer:\n    ", g.ids.size() * 1e3 / g.ms,
               double(g.ids.size()) / g.passes);
        for (char ch : s) {
            putchar(ch);
            if (ch == '\n') printf("    ");
        }
        printf("\n");
    }
    return 0;
}

// two draft models (DraftDuel) from states read by the NPU: v = <other model>@<text[:split,...];...>[@<file for all guesses>]
int npu_versus(NpuBench b, const std::string& v) {
    Engine& e = b.e;
    Reader& r = b.r;
    const auto part = split(v, '@');
    if (part.size() < 2) return 1;
    Drafter other(part[0], e, 0);
    DraftDuel duel(e, b.d, other);
    FILE* f = part.size() > 2 ? fopen(part[2].c_str(), "w") : nullptr;
    if (!f && part.size() > 2) return 1;
    for (const TextAt& x : texts_at(b.ref, part[1])) {
        if (x.cut + DraftDuel::RECORD > e.ctx) return 1;
        if (x.first) r.clear();
        e.reset();
        for (Drafter* one : duel.d) one->reset();
        if (!r.read({x.ids.begin(), x.ids.begin() + x.cut}, Drafter::WINDOW) || !r.give(e, &b.d)) return 1;
        r.give_features(other);
        if (f)
            duel.record(x.name, f, DraftDuel::RECORD);
        else
            duel.write(x.name);
    }
    if (!f) return duel.result();
    return fclose(f);
}

// answering while the NPU is still starting: texts are read and continued one after another from the moment the CPU can work; then the same again with everything ready
int npu_early(NpuBench b, const std::string& names, int gen) {
    Engine& e = b.e;
    Drafter& d = b.d;
    Reader& r = b.r;
    const std::string& ref = b.ref;
    PromptReader P{e, &d, &r};

    struct Turn {
        std::string nm;
        std::vector<int> t, ids;
        bool npu;
        double tps, read;
    };

    std::vector<Turn> all;
    auto at = [&] {
        return (now_ms() - b.born) / 1e3;
    };
    const char* st[] = {"starting", "ready", "failed"};
    printf("  the CPU can answer %.1f s after the program started (weights %.1f s, tiles %.1f s)\n", at(),
           r.load_ms / 1e3, r.tiles_ms / 1e3);
    auto who = [&] {
        if (P.fast && P.cpu)
            printf("%d tokens on the CPU, then %d on the NPU", P.cpu, P.fast);
        else
            printf("%d tokens on the %s", P.fast + P.cpu, P.fast ? "NPU" : "CPU");
        if (P.kept) printf(" (%d kept)", P.kept);
    };
    for (const std::string& nm : split(names, ';')) {
        if (nm[0] == '+') {
            Sleep(atoi(nm.c_str() + 1) * 1000);
            continue;
        }
        Turn u;
        u.nm = nm;
        u.t = load<int>(ref + "/" + nm + ".ids");
        const double from = at();
        const int s0 = r.stage;
        e.reset();
        P.read(u.t);
        const double first = at();
        Generated g = generate(e, &d, e.next[0], gen);
        P.rest();
        u.ids = g.ids;
        u.npu = P.fast > 0;
        u.tps = g.ids.size() * 1e3 / g.ms;
        u.read = P.ms;
        printf("  %5.1f s, NPU %-8s %-13s ", from, st[s0], nm.c_str());
        who();
        printf(" in %.2f s, first token at %.1f s, then %.1f t/s", P.ms / 1e3, first, u.tps);
        printf(", done at %.1f s (NPU %s)\n", at(), st[r.stage]);
        all.push_back(std::move(u));
    }
    if (!r.wait()) return 1;
    printf("  NPU ready %.1f s after the program started; mapping took %.1f s\n  the same with everything ready:\n",
           (r.ready_at - b.born) / 1e3, r.map_ms / 1e3);
    for (auto& u : all) {
        r.clear();
        e.reset();
        PromptReader Q{e, &d, u.npu ? &r : nullptr};
        Q.read(u.t);
        Generated g = generate(e, &d, e.next[0], gen);
        int same = 0;
        while (same < gen && g.ids[same] == u.ids[same]) ++same;
        printf("  %-13s read on the %s in %.2f s (before %.2f), then %.1f t/s (before %.1f), %s\n", u.nm.c_str(),
               u.npu ? "NPU" : "CPU", Q.ms / 1e3, u.read / 1e3, g.ids.size() * 1e3 / g.ms, u.tps,
               same == gen ? "same text" : ("TEXT DIFFERS after " + std::to_string(same)).c_str());
    }
    return 0;
}

// a conversation: which engine reads each message, and does going on from the CPU's own state give the very same numbers as reading everything again?
int npu_talk(NpuBench b, const std::string& nm) {
    Engine& e = b.e;
    Drafter& d = b.d;
    Reader& r = b.r;
    const std::string& ref = b.ref;
    auto t = load<int>(ref + "/" + nm + ".ids");
    int bad = 0;
    Writer* const writer = e.writer;
    for (int cpu_only = 1; cpu_only >= 0; --cpu_only) {
        r.clear();
        e.reset();
        d.reset();
        e.writer = cpu_only ? nullptr : writer; // only the CPU's own results are the same in every bit
        PromptReader P{e, &d, cpu_only ? nullptr : &r};
        std::vector<int> a(t.begin(), t.begin() + 300);
        int from = 300;
        printf(cpu_only ? "  CPU only:\n" : "  CPU or reader:\n");
        for (int more : {0, 40, 7, 600}) {
            a.insert(a.end(), t.begin() + from, t.begin() + from + more);
            from += more;
            P.read(a);
            const std::vector<float> lg(e.logits.p, e.logits + N_VOCAB);
            printf("    message of %3d tokens, %4d in all: %d kept, %d read on the CPU, %d on the reader, %.0f ms",
                   more ? more : 300, (int) a.size(), P.kept, P.cpu, P.fast, P.ms);
            Generated g = generate(e, &d, e.next[0], 48);
            if (cpu_only && more) {
                e.reset();
                d.reset();
                d.choose(32768);
                read_cpu(e, &d, a);
                const bool same = !memcmp(lg.data(), e.logits.p, N_VOCAB * 4);
                Generated q = generate(e, &d, e.next[0], 48);
                bad += !same || q.ids != g.ids;
                printf("; read again from the start: logits %s, text %s, tokens per pass %.2f / %.2f",
                       same ? "identical" : "DIFFER", q.ids == g.ids ? "identical" : "DIFFERS", 48. / g.passes,
                       48. / q.passes);
            } else
                printf("; then %.1f t/s, %.2f tokens per pass", 48e3 / g.ms, 48. / g.passes);
            printf("\n");
            a.insert(a.end(), g.ids.begin(), g.ids.end());
        }
    }
    {
        // Text A on the NPU, another conversation on the CPU, and back to A: that one's rows are gone, so the NPU has to start again.
        // Compared are the keys in the cache. Logits would not do: reading in two goes alone changes them as much as wrong rows.
        // The last round skips the check on purpose; the test must notice.
        const std::vector<int> x(t.begin(), t.begin() + 1000), other(t.begin() + 2000, t.begin() + 2600),
            back(t.begin(), t.begin() + 1400);
        // The last two rounds are the state's way into the engine, onto the disk or aside, and back into the NPU, which reads another text meanwhile. Nothing
        // may be lost, so they have to end with exactly the logits of the second round.
        const char* const what[] = {"read at once",
                                    "read in two goes",
                                    "back to it after another text",
                                    "the same without the check",
                                    "saved, another text, loaded",
                                    "put aside for another text"};
        const int expected[] = {1400, 400, 1400, 400, 400, 400};
        const std::string path = env("TEMP", ".") + "/lab-talk.tridrake";
        std::vector<float> keys, logits, two_goes;
        for (int round = 0; round < (r.takes() ? 6 : 4); ++round) {
            r.clear();
            e.reset();
            PromptReader P{e, &d, &r}, cpu{e, &d, nullptr};
            if (round == 5) P.shelf.most = size_t(1) << 30;
            if (round) P.read(x);
            if (round == 5)
                P.read(other);
            else if (round == 4) {
                std::string error = save_conversation(path, e, &d);
                P.read(other);
                if (error.empty()) error = load_conversation(path, e, &d);
                DeleteFileA(path.c_str());
                if (!error.empty()) puts(error.c_str());
            } else if (round >= 2)
                cpu.read(other);
            if (round == 3) e.wrote_from = INT_MAX;
            P.read(back);
            const std::vector<float> now = cache_rows(e, false, 600);
            if (!round) {
                keys = now;
                logits.assign(e.logits.p, e.logits + N_VOCAB);
            }
            const double off = relative_error(now.data(), keys.data(), keys.size());
            if (round == 1) two_goes.assign(e.logits.p, e.logits + N_VOCAB);
            const bool ok = P.fast == expected[round] &&
                            (round == 1   ? off < 0.3
                             : round == 3 ? off > 0.8
                             : round >= 4 ? !memcmp(two_goes.data(), e.logits.p, N_VOCAB * sizeof(float))
                                          : off == 0);
            bad += !ok;
            printf("  a text of 1400 tokens, %s: %d read by the reader; keys differ by %.4f, logits by %.4f: %s\n",
                   what[round], P.fast, off, relative_error(e.logits.p, logits.data(), N_VOCAB),
                   ok ? "as expected" : "WRONG");
        }
    }
    {
        // A read is stopped after its first batch, when the inputs of the second are already prepared. The next text begins the same and goes
        // on differently, so they must not be used.
        const std::vector<int> first(t.begin(), t.begin() + std::min<size_t>(2 * r.batch, t.size()));
        std::vector<int> second = first;
        std::reverse(second.begin() + r.batch, second.end());
        std::atomic<bool> stop{false};
        r.clear();
        r.stop = &stop;
        r.progress = [&](int) {
            stop = true;
        };
        const bool stopped = !r.read(first, 0) && r.stopped && (int) r.seen.size() == r.batch;
        r.stop = nullptr;
        r.progress = {};
        std::vector<float> logits[2];
        for (auto& l : logits) { // from where the first text was stopped, and from the start
            if (!r.read(second, 0) || !r.give(e, nullptr)) return 1;
            l.assign(e.logits.p, e.logits + N_VOCAB);
            r.clear();
        }
        const bool ok = stopped && logits[0] == logits[1];
        bad += !ok;
        printf("  a text that goes on differently after a stopped read%s: %s\n",
               stopped ? "" : ", which was not stopped after one batch", ok ? "as read from the start" : "WRONG");
    }
    if (r.spare().device.silent) { // other programs take the graphics memory and give it back
        const std::vector<int> x(t.begin(), t.begin() + 1000);
        int by_reader[3];
        bool on_gpu[3];
        std::vector<int> text[3];
        for (int k = 0; k < 3; ++k) {
            graphics_room_taken = k == 1 ? 1000 : 0;
            r.clear();
            e.reset();
            PromptReader P{e, &d, &r};
            P.read(x);
            by_reader[k] = P.fast;
            const Generated g = generate(e, &d, e.next[0], 32);
            on_gpu[k] = g.on_writer;
            text[k] = g.ids;
        }
        const bool ok = by_reader[0] == 1000 && !by_reader[1] && by_reader[2] == 1000 && on_gpu[0] == bool(writer) &&
                        !on_gpu[1] && on_gpu[2] == on_gpu[0] && text[2] == text[0];
        bad += !ok;
        printf("  other programs take the graphics memory and give it back: %d, %d, %d tokens read by the reader: %s\n",
               by_reader[0], by_reader[1], by_reader[2], ok ? "as expected" : "WRONG");
    }
    // the NPU fails at the first message and, tried again, at the second
    std::vector<int> ids[2];
    for (int k = 0; k < 2; ++k) {
        std::vector<int> a(t.begin(), t.begin() + 300);
        r.clear();
        e.reset();
        r.broken = k;
        for (int message = 0; message < 2; ++message) {
            PromptReader P{e, &d, k ? &r : nullptr};
            P.read(a);
            bad += message && (P.fast || P.cpu != 300);
            const auto g = generate(e, &d, e.next[0], 48).ids;
            ids[k].insert(ids[k].end(), g.begin(), g.end());
            a.insert(a.end(), g.begin(), g.end());
            a.insert(a.end(), t.begin() + 300, t.begin() + 600);
        }
    }
    r.broken = false;
    bad += ids[0] != ids[1];
    printf("  when the reader fails, the text is %s\n", ids[0] == ids[1] ? "the same as without it" : "DIFFERENT");
    return bad;
}

} // namespace tridrake::lab
