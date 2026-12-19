// Persistent helper threads for small fan-outs on the decode hot path (perf-verify-gate round).
//
// SpecTarget::verify used to spawn one std::thread per extra verify row (n = 1..8 drafts) for
// the row's sampler_probs, i.e. 1..8 pthread_create + join per speculative step. RowPool keeps
// the helpers alive across steps: run(n, fn) executes fn(0) on the calling thread and fn(1..n-1)
// on persistent workers (started lazily, never more than the largest n - 1 seen), then waits
// for all of them. Each index runs exactly once on exactly one thread, so results that depend
// only on the index (sampler_probs of row i into its own buffers) are bitwise the serial ones.
// An exception from any row is rethrown after every row finished (the lowest failing index:
// deterministic, unlike first-to-arrive). Not reentrant: one run() at a time per pool.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace nemo {

class RowPool {
public:
    RowPool() = default;
    RowPool(const RowPool&) = delete;
    RowPool& operator=(const RowPool&) = delete;
    ~RowPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_work_.notify_all();
        for (std::thread& t : threads_) t.join();
    }

    void run(int n, const std::function<void(int)>& fn) {
        if (n <= 0) return;
        if (n == 1) {
            fn(0);
            return;
        }
        std::unique_lock<std::mutex> lk(mu_);
        while (int(threads_.size()) < n - 1) {
            const int idx = int(threads_.size());
            threads_.emplace_back([this, idx, g = gen_] { worker(idx, g); });
            ++spawned_;
        }
        fn_ = &fn;
        n_ = n;
        pending_ = n - 1;
        err_.assign(size_t(n), nullptr);
        ++gen_;
        lk.unlock();
        cv_work_.notify_all();
        std::exception_ptr e0;
        try {
            fn(0);
        } catch (...) {
            e0 = std::current_exception();
        }
        lk.lock();
        cv_done_.wait(lk, [this] { return pending_ == 0; });
        fn_ = nullptr;
        err_[0] = e0;
        std::exception_ptr first;
        for (const std::exception_ptr& e : err_)
            if (e) {
                first = e;
                break;
            }
        ++runs_;
        lk.unlock();
        if (first) std::rethrow_exception(first);
    }

    int workers() const {
        std::lock_guard<std::mutex> lk(mu_);
        return int(threads_.size());
    }
    uint64_t spawned() const {   // threads ever created (== workers(): they are never retired)
        std::lock_guard<std::mutex> lk(mu_);
        return spawned_;
    }
    uint64_t runs() const {      // fanned-out run() calls (n >= 2)
        std::lock_guard<std::mutex> lk(mu_);
        return runs_;
    }

private:
    // Worker idx serves row idx + 1. `seen` = the generation current when it was created (the
    // creating run() increments it after spawning, so a new worker joins that run).
    void worker(int idx, uint64_t seen) {
        const int row = idx + 1;
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_work_.wait(lk, [&] { return stop_ || gen_ != seen; });
            if (stop_) return;
            seen = gen_;
            if (row >= n_) continue;   // this run has fewer rows
            const std::function<void(int)>* f = fn_;
            lk.unlock();
            std::exception_ptr e;
            try {
                (*f)(row);
            } catch (...) {
                e = std::current_exception();
            }
            lk.lock();
            err_[size_t(row)] = e;
            if (--pending_ == 0) cv_done_.notify_one();
        }
    }

    mutable std::mutex mu_;
    std::condition_variable cv_work_, cv_done_;
    std::vector<std::thread> threads_;
    const std::function<void(int)>* fn_ = nullptr;
    uint64_t gen_ = 0, spawned_ = 0, runs_ = 0;
    int n_ = 0, pending_ = 0;
    bool stop_ = false;
    std::vector<std::exception_ptr> err_;
};

}  // namespace nemo
