#include "run/saved.h"
#include "base/wide.h"
#include <algorithm>
#include <cstring>
#include <random>
#include <vector>

namespace tridrake {
namespace {

// Raise it when the layout below, the meaning of any part or fingerprint() changes. Up to 2 a file did not say which weights it was made with.
constexpr uint32_t FORMAT = 3;

// The file: this, the tokens, the list of pictures, the engine's state, the drafter's
struct Header {
    char mark[8] = {'T', 'R', 'I', 'D', 'R', 'A', 'K', 'E'};
    uint32_t format = FORMAT; // it and the mark stay where they are in every format
    int32_t tokens = 0;
    uint64_t model = 0;   // fingerprint of the weights
    uint64_t draft = 0;   // and of the draft model's, if the drafter's state is there
    uint64_t bytes = 0;   // of the whole file
    int32_t drafted = 0;  // tokens whose features the drafter has read; 0 = no drafter state in the file
    int32_t pictures = 0; // in the list
};

struct Part {
    void* p;
    size_t bytes;
};

// Pieces of pictures have numbers that only one run of the program knows. The list says which picture each of them was.
struct SavedPicture {
    int32_t first, wide, high, unused = 0;
    char key[64] = {};
};

std::vector<SavedPicture> pictures_of(const Model& m, const std::vector<int>& tokens) {
    std::vector<SavedPicture> all;
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (!is_piece(tokens[i])) continue;
        const Picture p = m.pictures.of(tokens[i]);
        if (!p.pieces()) continue;
        if (std::none_of(all.begin(), all.end(), [&](auto& x) { return x.first == p.first; })) {
            all.push_back({p.first, p.wide, p.high});
            p.key.copy(all.back().key, sizeof all.back().key - 1);
        }
        i += p.first + p.pieces() - 1 - tokens[i]; // to its last piece
    }
    return all;
}

// every piece of memory with the engine's state after n tokens, in the order of the file
std::vector<Part> parts(Engine& e, int tokens) {
    const size_t n = size_t(tokens);
    std::vector<Part> v;
    for (int a = 0; a < N_SPARSE; ++a) {
        v.push_back({e.cache.key(a, 0, 0), n * e.cache.row_bytes()});
        v.push_back({e.cache.value(a, 0, 0), n * e.cache.row_bytes()});
        v.push_back(
            {e.index_pool + size_t(a) * (e.ctx / BLOCK + 1) * Engine::DIM, n / BLOCK * Engine::DIM * sizeof(f16)});
    }
    for (Buffer<float>* b : {&e.index_raw, &e.delta_state, &e.conv_ring, &e.ngram_ring})
        v.push_back({b->p, b->n * sizeof(float)});
    return v;
}

std::vector<Part> parts(Drafter& d) {
    return {{d.K.p, d.K.n * sizeof(f16)}, {d.V.p, d.V.n * sizeof(f16)}};
}

// the same without a drafter
constexpr uint64_t DRAFTER_BYTES =
    uint64_t(2) * Drafter::N_DRAFT_LAYER * 2 * Drafter::DRING * Drafter::DDIM * sizeof(f16);

// of a file with this header
uint64_t total(const Header& head, Engine& e) {
    uint64_t n = sizeof head + size_t(head.tokens) * sizeof(int) + size_t(head.pictures) * sizeof(SavedPicture) +
                 (head.drafted ? DRAFTER_BYTES : 0);
    for (auto& p : parts(e, head.tokens)) n += p.bytes;
    return n;
}

// Gives the pictures in the text numbers of this run. false: the text has a token that does not exist
bool renumber(std::vector<int>& tokens, std::vector<SavedPicture>& pictures, Pictures& known) {
    std::vector<int> now; // the first number of each
    for (SavedPicture& p : pictures) {
        p.key[sizeof p.key - 1] = 0;
        const Picture mine = known.add(p.key, p.wide, p.high, {});
        if (p.first < FIRST_PIECE || !mine.pieces()) return false;
        now.push_back(mine.first);
    }
    for (int& t : tokens) {
        if (t >= 0 && t < N_VOCAB) continue;
        const auto p = std::find_if(pictures.begin(), pictures.end(),
                                    [&](auto& x) { return t >= x.first && t - x.first < x.wide * x.high; });
        if (p == pictures.end()) return false;
        t += now[size_t(p - pictures.begin())] - p->first;
    }
    return true;
}

struct File {
    HANDLE h;

    ~File() {
        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
    }

    // in pieces: one call takes at most 4 GB
    template <class F> bool each(const Part& p, F&& call) {
        for (size_t at = 0; at < p.bytes;) {
            DWORD done = 0;
            const DWORD want = (DWORD) std::min<size_t>(p.bytes - at, 64 << 20);
            if (!call(h, (uint8_t*) p.p + at, want, &done, nullptr) || !done) return false;
            at += done;
        }
        return true;
    }

    bool write(const Part& p) { return each(p, WriteFile); }

    bool read(const Part& p) { return each(p, ReadFile); }
};

} // namespace

// Fine-tunes of a model have tensors with the same names, types and shapes, so some of the weights count too: a few pieces of every tensor, from all
// over it. Reading all 20 GB would take longer than reading most texts again. Two files that differ in a few rows only can go unnoticed.
uint64_t fingerprint(const Model& m) {
    constexpr uint64_t PIECES = 8, BYTES = 1024;
    uint64_t h = 14695981039346656037ull; // FNV-1a
    auto add = [&](const void* p, size_t n) {
        for (size_t i = 0; i < n; ++i) h = (h ^ ((const uint8_t*) p)[i]) * 1099511628211ull;
    };
    for (const std::string& word : m.vocab) add(word.c_str(), word.size() + 1);
    std::vector<uint8_t> data(m.where.size() * PIECES * BYTES);
    std::vector<std::vector<FilePieces::Piece>> wanted(m.files.size());
    uint8_t* to = data.data();
    std::mt19937_64 random(1); // the same places every time
    for (const auto& [name, place] : m.where) {
        const gguf_context* const g = m.files[place.first].g;
        const ggml_type type = gguf_get_tensor_type(g, place.second);
        add(name.c_str(), name.size() + 1);
        add(&type, sizeof type);
        add(gguf_get_tensor_ne(g, place.second), GGML_MAX_DIMS * sizeof(int64_t));
        const uint64_t from = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, place.second),
                       size = gguf_get_tensor_size(g, place.second), part = size / PIECES;
        auto want = [&](uint64_t at, uint64_t bytes) {
            wanted[place.first].push_back({from + at, to, uint32_t(bytes)});
            to += bytes;
        };
        if (size <= PIECES * BYTES)
            want(0, size);
        else
            for (uint64_t k = 0; k < PIECES; ++k) want(k * part + random() % (part - BYTES + 1), BYTES);
    }
    for (size_t f = 0; f < wanted.size(); ++f)
        if (!m.files[f].pieces->read(wanted[f].data(), wanted[f].size())) return 0;
    add(data.data(), size_t(to - data.data()));
    return h;
}

std::string save_conversation(const std::string& path, Engine& e, Drafter* d) {
    if (e.history.empty()) return "there is nothing to save yet";
    e.settle();
    if (d && e.capture && d->have < e.n) d->inject(); // the features of the last pass are still in the engine
    Header head;
    head.tokens = e.n;
    head.drafted = d ? d->have : 0;
    head.model = fingerprint(e.M);
    if (head.drafted) head.draft = fingerprint(d->model());
    if (!head.model || (head.drafted && !head.draft)) return "the model file cannot be read";
    std::vector<SavedPicture> pictures = pictures_of(e.M, e.history);
    head.pictures = (int32_t) pictures.size();
    head.bytes = total(head, e);
    std::vector<Part> v = {{&head, sizeof head},
                           {e.history.data(), e.history.size() * sizeof(int)},
                           {pictures.data(), pictures.size() * sizeof(SavedPicture)}};
    for (auto& p : parts(e, e.n)) v.push_back(p);
    if (head.drafted)
        for (auto& p : parts(*d)) v.push_back(p);
    const std::wstring name = wide(path), temporary = name + L".part";
    bool ok = true;
    {
        File f{CreateFileW(temporary.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_FLAG_SEQUENTIAL_SCAN,
                           nullptr)};
        if (f.h == INVALID_HANDLE_VALUE) return "cannot write " + path;
        for (auto& p : v) ok = ok && f.write(p);
    }
    ok = ok && MoveFileExW(temporary.c_str(), name.c_str(), MOVEFILE_REPLACE_EXISTING);
    if (ok) return "";
    DeleteFileW(temporary.c_str());
    return "writing " + path + " failed; is the disk full?";
}

std::string load_conversation(const std::string& path, Engine& e, Drafter* d) {
    File f{CreateFileW(wide(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                       FILE_FLAG_SEQUENTIAL_SCAN, nullptr)};
    if (f.h == INVALID_HANDLE_VALUE) return "cannot open " + path;
    Header head;
    LARGE_INTEGER size{};
    GetFileSizeEx(f.h, &size);
    // the second mark is from before the program got its present name
    const bool known_mark = f.read({&head, sizeof head}) && (!memcmp(head.mark, Header().mark, sizeof head.mark) ||
                                                             !memcmp(head.mark, "QUARTZKV", sizeof head.mark));
    if (!known_mark) return path + " is not a saved conversation";
    if (head.format < FORMAT)
        return path + " was saved by an older version of TriDrake (format " + std::to_string(head.format) +
               ", now it is " + std::to_string(FORMAT) +
               "). It does not say exactly which weights it was made with, so it cannot be used any more";
    if (head.format > FORMAT)
        return path + " was saved by a newer version of TriDrake (format " + std::to_string(head.format) +
               "; this one knows " + std::to_string(FORMAT) + ")";
    if (head.tokens < 1 || head.pictures < 0 || head.pictures > head.tokens || head.drafted < 0 ||
        head.drafted > head.tokens || head.bytes != total(head, e) || size.QuadPart != (LONGLONG) head.bytes)
        return path + " is incomplete or damaged";
    if (head.tokens > e.ctx)
        return path + " has " + std::to_string(head.tokens) + " tokens; there is room for " + std::to_string(e.ctx);
    const uint64_t mine = fingerprint(e.M);
    if (!mine) return "the model file cannot be read";
    if (head.model != mine) return path + " was made with another model file";
    std::vector<int> tokens((size_t(head.tokens)));
    std::vector<SavedPicture> pictures((size_t(head.pictures)));
    if (!f.read({tokens.data(), tokens.size() * sizeof(int)}) ||
        !f.read({pictures.data(), pictures.size() * sizeof(SavedPicture)}))
        return "reading " + path + " failed";
    if (!renumber(tokens, pictures, e.M.pictures)) return path + " is damaged";
    // What another draft model has made of the text is of no use to this one. It goes on as after a file without drafts.
    const bool drafts = d && head.drafted && head.draft == fingerprint(d->model());

    // Everything that can be checked is right. From here on the old conversation is gone.
    e.team.idle();
    e.reset();
    if (d) d->reset();
    e.reach(head.tokens);
    std::vector<Part> v = parts(e, head.tokens);
    if (drafts)
        for (auto& p : parts(*d)) v.push_back(p);
    e.wrote_from = 0; // the NPU does not know these rows
    for (auto& p : v)
        if (!f.read(p)) {
            e.reset();
            return "reading " + path + " failed in the middle, so the conversation is empty now";
        }
    e.taken(tokens.data(), head.tokens);
    if (d) {
        d->have = drafts ? head.drafted : 0;
        d->choose_again();
    }
    return "";
}

} // namespace tridrake
