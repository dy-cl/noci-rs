// gpu/interleaved.cuh
// `Interleaved`, one thread's view of an array spread across the threads of a grid: element `i`
// of thread `t` sits at `base[i * nthread + t]`. When the lanes of a warp read their element `i`
// together, as the generic Wick evaluators do, the reads fall on consecutive addresses and
// combine into whole memory transactions, as the hardware arranges for local memory.

#pragma once

/// @brief One thread's view of an array interleaved across the threads of a grid.
/// @tparam V Element type.
template <typename V>
struct Interleaved {
    /// This thread's element zero.
    V *base;
    /// Distance between consecutive elements of this thread, the number of threads.
    unsigned long long stride;

    /// @brief Element `i` of this thread.
    /// @param i Element index.
    /// @return The element.
    __device__ V &operator[](long long i) const {
        return base[i * stride];
    }

    /// @brief The view starting `i` elements further on.
    /// @param i Element offset.
    /// @return The shifted view.
    __device__ Interleaved operator+(long long i) const {
        return {base + i * stride, stride};
    }

    /// @brief The same elements viewed as type `U`, each element `i` of the view the first `U` of
    /// element `i` here, so one thread's elements stay apart from every other thread's.
    /// @tparam U Element type of the view, no larger than `V`.
    /// @return The reinterpreted view.
    template <typename U>
    __device__ Interleaved<U> reinterpret() const {
        return {reinterpret_cast<U *>(base), stride * (sizeof(V) / sizeof(U))};
    }
};
