#include "run/prompt_reader.h"
#include "base/parallel.h"
#include <algorithm>
#include <cstdio>

namespace tridrake {

// Rows that must be free of other conversations beyond the last token. More than two passes with guesses write, and this is checked after each.
static constexpr int AHEAD = 64;
// Rows for an answer. A cache that grows does so before the answer begins and not in the middle of it, unless the answer is longer.
static constexpr int ANSWER = 2048;

// does the text go on from the tokens h?
static bool starts(const std::vector<int>& all, const std::vector<int>& h) {
    return h.size() < all.size() && std::equal(h.begin(), h.end(), all.begin());
}

int PromptReader::held(const std::vector<int>& all) const {
    const int engine = r->takes() && starts(all, e.history) ? e.n : 0;
    return std::max(engine, r->known(all));
}

double PromptReader::reader_cost(const std::vector<int>& all) const {
    const Reader::Cost c = r->cost();
    return c.start + c.token * (double(all.size()) - held(all));
}

// the rows of the engine's cache with the index keys that belong to them, layer by layer
static Shelf::Rows rows_of(Engine& e) {
    static constexpr size_t KEY = Engine::DIM * sizeof(f16); // of a finished block
    static_assert(Shelf::STEP % BLOCK == 0);
    return {[&e](int from, int to) {
                return N_SPARSE *
                       (2 * size_t(to - from) * e.cache.row_bytes() + size_t(to / BLOCK - from / BLOCK) * KEY);
            },
            [&e](int from, int to, uint8_t* data, bool back) {
                if (back) e.reach(to);
                std::vector<std::function<void()>> work;
                auto piece = [&](void* cache, size_t bytes) {
                    work.push_back([=] { back ? memcpy(cache, data, bytes) : memcpy(data, cache, bytes); });
                    data += bytes;
                };
                for (int a = 0; a < N_SPARSE; ++a) {
                    piece(e.cache.key(a, 0, from), size_t(to - from) * e.cache.row_bytes());
                    piece(e.cache.value(a, 0, from), size_t(to - from) * e.cache.row_bytes());
                    piece(e.index_pool + (size_t(a) * (e.ctx / BLOCK + 1) + from / BLOCK) * Engine::DIM,
                          size_t(to / BLOCK - from / BLOCK) * KEY);
                }
                in_parallel(work);
            }};
}

PromptReader::PromptReader(Engine& e, Drafter* d, Reader* r) : e(e), d(d), r(r), shelf(rows_of(e)) {
    // Rows of waiting conversations lie in the cache until somebody overwrites them. If the engine goes on in other memory, they must be saved first.
    others = std::move(e.cache_moves);
    e.cache_moves = [this] {
        shelf.make_room(INT_MAX);
        if (others) others();
    };
}

void PromptReader::fresh() {
    places.clear();
    lasting = 0;
    e.reset();
    if (d) {
        d->reset();
        d->choose(shortlist);
    }
}

// The first shared beginning stays, usually it is that of the instructions. Of the others the latest is the likeliest to be needed again.
int PromptReader::drops(int size, int lasting, int marks, bool shared) {
    if (shared && lasting == size) return lasting < SHARED ? -1 : SHARED - 1;
    return size - lasting >= marks ? lasting : -1;
}

void PromptReader::remember(bool shared) {
    const bool lasts = shared && lasting == (int) places.size();
    if (const int gone = drops((int) places.size(), lasting, marks, shared); gone >= 0)
        places.erase(places.begin() + gone);
    else if (lasts)
        ++lasting;
    places.push_back(std::make_shared<Place>(e, d, !shared));
}

int PromptReader::in_common(const std::vector<int>& all) const {
    auto shared = [&](const std::vector<int>& other) {
        return int(std::mismatch(all.begin(), all.end(), other.begin(), other.end()).first - all.begin());
    };
    int most = shared(e.history);
    for (auto& x : shelf.items()) most = std::max(most, shared(x->c.tokens));
    return most;
}

// Where to stop on the way from `from` and remember the place. A stop costs a second, because NPU and GPU finish what they have begun, and 85 MB.
std::deque<int> PromptReader::stops(const std::vector<int>& all, int instructions, int from) const {
    std::deque<int> v;
    int at[2] = {instructions, in_common(all)};
    if (at[0] > at[1]) std::swap(at[0], at[1]);
    if (marks > 0)
        for (int s : at)
            if (s - (v.empty() ? from : v.back()) >= WORTH && s < (int) all.size()) v.push_back(s);
    return v;
}

using Places = std::deque<std::shared_ptr<const Place>>;

// The last place that lies in the part which both texts share; nullptr: none. One at the very end of the text will do only if it has the scores for the next
// word: after it nothing is read any more.
static const Place* shared_place(const std::vector<int>& all, const std::vector<int>& text, const Places& places) {
    const auto shared = std::mismatch(all.begin(), all.end(), text.begin(), text.end()).first - all.begin();
    for (auto p = places.rbegin(); p != places.rend(); ++p)
        if ((*p)->n <= shared && ((*p)->n < (int) all.size() || (*p)->scored())) return p->get();
    return nullptr;
}

bool PromptReader::go_back(const std::vector<int>& all) {
    const Place* const p = shared_place(all, e.history, places);
    if (!p) return false;
    while (places.back().get() != p) places.pop_back();
    lasting = std::min(lasting, (int) places.size());
    p->restore(e, d); // keys and values behind it are simply written again
    return true;
}

// tokens of `all` that need not be read again when going on from this conversation
static int usable(const std::vector<int>& all, const std::vector<int>& text, const Places& places) {
    if (starts(all, text)) return (int) text.size();
    const Place* const p = shared_place(all, text, places);
    return p ? p->n : 0;
}

void PromptReader::put_aside() {
    e.settle();
    if (d && e.capture && d->have < e.n) d->inject(); // the last pass's features are still in the engine
    e.team.idle();
    shelf.put(
        {e.history, std::make_shared<Place>(e, d, false), places, d ? d->extra_ids : std::vector<int>(), lasting});
}

// Before a text is read: the engine may hold another conversation, and the text may go on from one that was put aside.
void PromptReader::change_conversation(const std::vector<int>& all) {
    const int here = usable(all, e.history, places);
    int most = r ? std::max(here, r->known(all)) : here;
    uint64_t id = 0;
    for (auto& x : shelf.items())
        if (const int n = usable(all, x->c.tokens, x->c.marks); n > most) {
            most = n;
            id = x->id;
        }
    if (e.n - (id ? 0 : here) >= WORTH) put_aside();
    Conversation c;
    if (id && shelf.take(id, c)) {
        e.taken(c.tokens.data(), (int) c.tokens.size());
        e.wrote_from = 0; // the reader does not know these rows
        if (d) d->recall(c.extra_ids);
        c.end->restore(e, d);
        places = std::move(c.marks);
        lasting = c.lasting;
        returned = true;
        if (e.n - usable(all, e.history, places) >= WORTH) put_aside(); // this text parts from it at an early place
    }
    shelf.make_room((int) all.size() + AHEAD);
}

void PromptReader::before_next() {
    if (e.n % 256 == 0) shelf.give_back();
    shelf.make_room(e.n + AHEAD);
}

void PromptReader::rest() {
    e.team.idle();
    if (r) r->engine_works(false);
    if (r && r->ready()) r->gather(); // if a long text was not read to its end, nobody waits for that now
    if (r && r->shares_cache(e)) r->make_room(std::min(e.n + ANSWER, e.ctx)); // now nobody waits for it
}

// Is there enough memory for the reader now? With reader_only its own error is wanted.
bool PromptReader::reader_can(int tokens) {
    if (reader_only) return true;
    const char* const why = r->shortage(tokens, waits ? AGAIN : 0);
    if (why && !waits) fprintf(stderr, "%s: %s; the CPU reads until there is more\n", r->name, why);
    waits = why;
    return !why;
}

bool PromptReader::read(const std::vector<int>& all, int instructions) {
    if (r) r->engine_works(true); // call rest() when the answer is written
    const double t0 = now_ms();
    const int n = (int) all.size();
    e.team.idle();
    returned = false;
    shelf.give_back();
    std::deque<int> on_the_way = stops(all, instructions, 0); // before the engine forgets the other conversation
    if (shelf.most) change_conversation(all);
    moving_ms = now_ms() - t0;
    const bool goes_on = e.n > 0 && starts(all, e.history);
    bool same = goes_on || go_back(all);
    if (!same)
        fresh();
    else if (d && e.capture && d->have < e.n)
        d->inject(); // the last pass's features, before the next pass overwrites them
    kept = same ? e.n : 0;
    cpu = fast = 0;
    int i = kept;
    while (!on_the_way.empty() && on_the_way.front() - kept < WORTH) on_the_way.pop_front();
    const std::deque<int> all_stops = on_the_way;
    if (r) r->stop = stop, r->progress = progress;
    if (progress) progress(kept);
    const bool pictures = std::any_of(all.begin(), all.end(), is_piece), can_read = r && (r->sees() || !pictures);
    auto seen = [&](int from) {
        problem = pictures && see ? see(all, from) : "";
        return problem.empty();
    };
    if (!seen(i)) return false;
    int cpu_until = 0; // after a shortage the CPU reads at least this far, so that there is always progress
    while (i < n) {
        if (stop && *stop) return false;
        // the reader may have come further in an earlier try
        while (!on_the_way.empty() && on_the_way.front() <= (r ? std::max(i, r->known(all)) : i))
            on_the_way.pop_front();
        const int goal = on_the_way.empty() ? n : on_the_way.front();
        if (r && r->ready() && can_read && i >= cpu_until && reader_cost(all) < cpu_cost(n - i) && reader_can(n)) {
            e.team.idle();
            if (!r->shares_cache(e))
                shelf.make_room(INT_MAX); // the engine is about to give up its own cache for the reader's
            const int better = i || r->known(all) ? 0 : r->better_size(std::min(n + ANSWER, e.ctx));
            if (better && shelf.leave_behind(better)) r->shrink(better);
            // After writing on the GPU, and at a stop on the way, both have the same tokens already.
            const bool both =
                r->takes() && r->shares_cache(e) && i == e.n && i == r->known(all) && starts(all, e.history);
            if (both) e.settle();
            // so if the reader fails, the engine still has what it had
            const bool took = both || (r->takes() && i > r->known(all) && r->take(e));
            if (!took) {
                if (same)
                    e.reset(); // the marks stay: the reader's rows are of the same text
                else
                    fresh();
            }
            const int had = r->known(all);
            if (had < i && !seen(had)) return false;
            const bool read =
                r->read(goal == n ? all : std::vector<int>(all.begin(), all.begin() + goal), Drafter::WINDOW);
            if (e.M.rows_missing.exchange(false)) { // not the reader's fault: it stays, but without what it has read
                r->clear();
                if (!took) fresh();
                problem = Model::NO_ROWS;
                return false;
            }
            // After a long text the GPU needs its layers back before it writes. That is part of the time until the answer begins.
            if (read && goal == n && e.writer) r->gather();
            // The cache has grown along with the text. The answer's room comes now; if there is none, the writer does without.
            if (read && goal == n) r->make_room(std::min(n + ANSWER, e.ctx));
            if (read && r->give(e, d)) {
                fast += goal - had;
                fast_on = r->name;
                i = goal;
                if (goal < n) {
                    remember(true);
                    same = true; // what it remembers now is of this text
                }
                if (!r->ready()) { // while it made room for the answer
                    fprintf(stderr, "the %s failed; from here on the CPU does everything\n", r->name);
                    r = nullptr;
                }
                continue;
            }
            if (!read && r->stopped) {
                if (!took) fresh();
                return false;
            }
            if (reader_only) {
                failed = true;
                fprintf(stderr, "the %s failed\n", r->name);
                return false;
            }
            if (!read && r->short_of_memory) {
                fputs("the CPU reads until there is more\n", stderr);
                waits = true;
                // What it has read is not lost, unless the graphics memory ran out.
                const int got = (int) r->seen.size();
                cpu_until = std::max(took ? i : 0, got) + 1;
                if (got > (took ? i : 0) && r->give_unfinished(e, d)) {
                    fast += got - had;
                    fast_on = r->name;
                    i = got;
                    same = true;
                    continue;
                }
            } else {
                fprintf(stderr, "the %s failed; the CPU reads on its own from here\n", r->name);
                r = nullptr;
            }
            if (took && !read) continue;
            fresh();
            i = kept = 0;
            cpu = fast = 0;
            if (!seen(0)) return false;
            on_the_way = all_stops;
            continue;
        }
        const int k = std::min(Engine::MAX_ROWS, goal - i);
        i += k;
        e.capture = d && goal - i < Drafter::WINDOW;
        if (e.writer) e.writer->wake();
        e.forward(&all[i - k], k, i == n ? 1 : 0, false);
        if (e.M.rows_missing.exchange(false)) { // the engine's state is wrong, but not the last one that was put down
            if (places.empty())
                fresh();
            else
                places.back()->restore(e, d);
            problem = Model::NO_ROWS;
            return false;
        }
        if (e.capture) d->inject();
        cpu += k;
        if (progress) progress(i);
        if (i == goal && goal < n) remember(true);
    }
    if (marks > 0 && (places.empty() || places.back()->n < n)) remember(false);
    ms = now_ms() - t0;
    return true;
}

} // namespace tridrake
