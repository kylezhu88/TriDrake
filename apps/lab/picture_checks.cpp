// Texts with pictures against llama.cpp. The reference folder comes from ref-image; -Ref names it. The vectors of the pictures come from there too, so
// this checks the engines and not the encoder.
#include "gpu/device.h"
#include "npu/device.h"
#include "npu_jobs.h"
#include "picture/encoder.h"

namespace tridrake::lab {
namespace {

struct Case {
    std::vector<int> text, greedy;
    std::vector<float> scores; // llama.cpp's, for every token after the picture
    int after = 0;             // place of the first of them

    const float* row(int i) const { return &scores[size_t(i) * N_VOCAB]; }
};

Case open_case(Model& M, const std::string& ref, const std::string& name) {
    const std::string base = ref + "/" + name;
    const auto grid = load<int>(base + ".grid");
    Case c{load<int>(base + ".ids"), load<int>(base + ".greedy"), load<float>(base + ".scores")};
    const Picture p = M.pictures.add(name, grid[0], grid[1], load<float>(base + ".vectors"));
    int k = 0;
    for (int& t : c.text)
        if (t == PICTURE_WORD) t = p.first + k++;
    c.after = (int) c.text.size() - int(c.scores.size() / N_VOCAB);
    if (k != p.pieces()) printf("%s: %d pieces in the text, %d in the picture\n", name.c_str(), k, p.pieces());
    return c;
}

// how far two sets of scores are apart: the Kullback-Leibler divergence of the probabilities, and whether the best token is the same
struct Distance {
    double sum = 0, most = 0;
    int same = 0, count = 0;

    void add(const float* x, const float* reference) {
        const double top_x = *std::max_element(x, x + N_VOCAB),
                     top_r = *std::max_element(reference, reference + N_VOCAB);
        double zx = 0, zr = 0, d = 0;
        for (int i = 0; i < N_VOCAB; ++i) {
            zx += std::exp(x[i] - top_x);
            zr += std::exp(reference[i] - top_r);
        }
        for (int i = 0; i < N_VOCAB; ++i) {
            const double lr = reference[i] - top_r - std::log(zr);
            if (lr > -25) d += std::exp(lr) * (lr - (x[i] - top_x - std::log(zx)));
        }
        sum += d;
        most = std::max(most, d);
        same += std::max_element(x, x + N_VOCAB) - x == std::max_element(reference, reference + N_VOCAB) - reference;
        ++count;
    }

    void print(const char* what) const {
        printf("  %-34s divergence %.4f, at most %.4f; best token the same %d of %d\n", what, sum / count, most, same,
               count);
    }
};

// writes llama.cpp's answer and says how much of it the engine would have written by itself
void answer(Bench b, const std::vector<int>& greedy, const char* what) {
    int same = 0;
    std::vector<int> ours;
    for (int t : greedy) {
        ours.push_back(b.e.next[0]);
        same += ours.back() == t;
        b.e.forward(&t, 1, 1, false);
    }
    printf("  %-34s %d of %d tokens as llama.cpp: %s\n", what, same, (int) greedy.size(),
           preview(b.M, ours, 24).c_str());
}

// What rotary positions act on, in the first and the last sparse layer: the keys of every token, and the index keys of every finished block.
struct Keys {
    int n;
    std::vector<float> keys[2];
    std::vector<f16> index[2];

    explicit Keys(const Engine& e) : n(e.n) {
        for (int k = 0; k < 2; ++k) {
            const int a = k * (N_SPARSE - 1);
            keys[k].resize(size_t(n) * N_KV_HEAD * HEAD_DIM);
            for (int p = 0; p < n; ++p)
                for (int g = 0; g < N_KV_HEAD; ++g)
                    e.cache.read(a, g, p, false, &keys[k][(size_t(p) * N_KV_HEAD + g) * HEAD_DIM]);
            const f16* const from = e.index_pool + size_t(a) * (e.ctx / BLOCK + 1) * Engine::DIM;
            index[k].assign(from, from + size_t(n / BLOCK) * Engine::DIM);
        }
    }

    // the median error of words and of pieces of pictures; for blocks, the first token decides
    void compare(const Keys& right, const std::vector<int>& text) const {
        auto median = [&](int step, bool pieces, auto&& error) {
            std::vector<double> v;
            for (int p = 0; p + step <= n; p += step)
                if (is_piece(text[p]) == pieces) v.push_back(error(p / step));
            if (v.empty()) return 0.;
            std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
            return v[v.size() / 2];
        };
        for (int k = 0; k < 2; ++k) {
            constexpr int WIDE = N_KV_HEAD * HEAD_DIM, DIM = Engine::DIM;
            auto key = [&](int i) {
                return relative_error(&keys[k][size_t(i) * WIDE], &right.keys[k][size_t(i) * WIDE], WIDE);
            };
            auto block = [&](int i) {
                return relative_error(&index[k][size_t(i) * DIM], &right.index[k][size_t(i) * DIM], DIM);
            };
            printf("  layer %2d against the CPU            keys: words %.3f, pieces %.3f; blocks: words %.3f, pieces "
                   "%.3f\n",
                   k ? N_LAYER - 1 : 3, median(1, false, key), median(1, true, key), median(BLOCK, false, block),
                   median(BLOCK, true, block));
        }
    }
};

} // namespace

int pictures(Bench b, const std::string& names) {
    for (const std::string& name : split(names, ';')) {
        const Case c = open_case(b.M, b.ref, name);
        const int n = (int) c.text.size();
        b.e.reset();
        const double t0 = now_ms();
        read_cpu(b.e, nullptr, {c.text.begin(), c.text.begin() + c.after});
        const double ms = now_ms() - t0;
        Distance d;
        for (int i = c.after; i < n; ++i) {
            b.e.forward(&c.text[i], 1, 1, false);
            d.add(b.e.logits.p, c.row(i - c.after));
        }
        printf("%s: %d tokens, %d of them before the end of the picture, read by the CPU in %.1f s\n", name.c_str(), n,
               c.after, ms / 1e3);
        d.print("CPU against llama.cpp");
        answer(b, c.greedy, "answer after the CPU");
    }
    return 0;
}

int npu_pictures(NpuBench b, const std::string& names) {
    for (const std::string& name : split(names, ';')) {
        const Case c = open_case(b.M, b.ref, name);
        const int n = (int) c.text.size();
        printf("%s: %d tokens\n", name.c_str(), n);
        // the reader's own scores: the picture in one go, then the words behind it
        b.r.clear();
        b.e.reset();
        if (!b.r.read({c.text.begin(), c.text.begin() + c.after}, 0)) return 1;
        Distance own;
        if (!b.r.own(c.text, n, [&](int i, const float* x) { own.add(x, c.row(i - c.after)); })) return 1;
        own.print((std::string(b.r.name) + " against llama.cpp").c_str());
        // the usual way: it reads everything and hands over
        b.e.reset();
        read_cpu(b.e, nullptr, c.text);
        const Keys right(b.e);
        b.r.clear();
        b.e.reset();
        b.d.reset();
        PromptReader P{b.e, &b.d, &b.r};
        P.reader_only = true;
        P.read(c.text);
        if (P.failed) return 1;
        if (P.cpu)
            puts("  so short that the CPU read it");
        else
            Keys(b.e).compare(right, c.text);
        Distance d;
        d.add(b.e.logits.p, c.row(n - 1 - c.after));
        d.print("the last token after hand-over");
        answer(b, c.greedy, "answer after hand-over");
    }
    return 0;
}

// The encoder alone, without the model: its pixels and vectors against llama.cpp's
int encode(const std::string& processor, const std::string& file, const std::string& ref, const std::string& folder,
           const std::string& names) {
    Device device;
    Session lock;
    if (processor == "gpu") {
        const char* problem = nullptr;
        device = gpu_device(problem);
        if (!device.dev) printf("%s\n", problem);
    } else if (processor == "npu") {
        npu_settings();
        device = npu_device();
    }
    if (!device.dev && processor != "cpu") return 1;
    PictureEncoder encoder;
    double t = now_ms();
    if (const std::string s = encoder.open(file, device, &lock); !s.empty()) {
        puts(s.c_str());
        return 1;
    }
    printf("%s: %.0f MiB of weights loaded in %.1f s\n", processor.c_str(), encoder.bytes / 1048576.,
           (now_ms() - t) / 1e3);
    int bad = 0;
    for (const std::string& name : split(names, ';')) {
        std::ifstream f(folder + "/" + name, std::ios::binary);
        const std::string bytes{std::istreambuf_iterator<char>(f), {}},
            base = ref + "/" + name.substr(0, name.find('.'));
        const bool known =
            std::ifstream(base + ".grid").good(); // without llama.cpp's values only the times are of interest
        const auto grid = known ? load<int>(base + ".grid") : std::vector<int>{0, 0};
        const auto right = known ? load<float>(base + ".vectors") : std::vector<float>{},
                   pixels = known ? load<float>(base + ".inp_raw") : std::vector<float>{};
        Image image;
        t = now_ms();
        if (const std::string s = decode_image(bytes.data(), bytes.size(), image); !s.empty()) {
            printf("%s: %s\n", name.c_str(), s.c_str());
            return 1;
        }
        const double unpacked = now_ms() - t;
        int wide, high;
        picture_size(image.w, image.h, 2116, wide, high);
        const Image small = scaled(image, wide * PIECE_PIXELS, high * PIECE_PIXELS);
        const double sized = now_ms() - t - unpacked;
        // llama.cpp's pixels: [color][row][column]
        int differ = 0, most = 0;
        const size_t n = size_t(small.w) * small.h;
        for (size_t i = 0; pixels.size() == n * 3 && i < n * 3; ++i) {
            const int theirs = (int) std::lround((pixels[i] + 1) * 127.5f), ours = small.rgb[i % n * 3 + i / n];
            differ += theirs != ours;
            most = std::max(most, std::abs(theirs - ours));
        }
        std::vector<float> v;
        double first = 0;
        for (int k = 0; k < 3; ++k) { // a library may do more the first time
            if (const std::string s = encoder.encode(small, v); !s.empty()) {
                printf("%s: %s\n", name.c_str(), s.c_str());
                return 1;
            }
            if (!k) first = encoder.ms;
        }
        const bool same_size = wide == grid[0] && high == grid[1] && v.size() == right.size() && pixels.size() == n * 3;
        std::vector<double> e;
        for (size_t p = 0; same_size && p < v.size() / N_EMBD; ++p)
            e.push_back(relative_error(&v[p * N_EMBD], &right[p * N_EMBD], N_EMBD));
        std::sort(e.begin(), e.end());
        printf("  %-14s %d x %d pixels, %d x %d pieces; unpacked in %.0f ms, scaled in %.0f, encoded in %.0f, then "
               "%.0f (%.0f MiB)",
               name.c_str(), image.w, image.h, wide, high, unpacked, sized, first, encoder.ms,
               encoder.working / 1048576.);
        if (same_size)
            printf("; %.2f%% of the pixels differ, at most by %d; vectors: median error %.4f, 9 in 10 below %.4f, "
                   "worst %.4f\n",
                   100. * differ / (n * 3), most, e[e.size() / 2], e[e.size() * 9 / 10], e.back());
        else
            puts(known ? "; NOT llama.cpp's size" : "; no reference values");
        bad += known && !same_size;
    }
    return bad;
}

} // namespace tridrake::lab
