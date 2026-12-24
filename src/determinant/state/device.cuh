// determinant/state/device.cuh
// `DeviceDeterminant` and `DeviceSpinString`, laid out as the structs of the same names in
// `device.rs`, with the bitstring operations the device kernels apply to their occupations,
// counterparts of those of `Bits` in `determinant/bits.rs`.

#pragma once

/// @brief One determinant: its occupations in its parent frame, the parent, and the phases of its
/// alpha and beta excitations from that parent.
/// Identical in memory to `DeviceDeterminant` in `state/device.rs`.
struct DeviceDeterminant {
    /// Alpha and beta occupation bitstrings, orbital `p` at bit `p % 64` of word `p / 64`.
    unsigned long long occupation[2][WORDS];
    /// Parent orbital frame.
    unsigned long long parent;
    /// Alpha and beta excitation phases from the parent.
    double phase[2];
};

/// @brief One spin string: its occupation in its parent frame, the parent, and the phase of its
/// excitation from the parent's spin string.
/// Identical in memory to `DeviceSpinString` in `state/device.rs`.
struct DeviceSpinString {
    /// Occupation bitstring, orbital `p` at bit `p % 64` of word `p / 64`.
    unsigned long long occupation[WORDS];
    /// Parent orbital frame.
    unsigned long long parent;
    /// Excitation phase from the parent's spin string.
    double phase;
};

/// @brief One spin string of a determinant, the counterpart of `DeterminantData::alpha` and
/// `beta`.
/// @param determinant Determinant.
/// @param s `0` for alpha, `1` for beta.
/// @return The spin string with its parent and excitation phase.
__device__ DeviceSpinString spin_string(const DeviceDeterminant &determinant, int s) {
    // Copy spin `s`'s occupation words.
    DeviceSpinString string;
    for (int k = 0; k < WORDS; ++k) {
        string.occupation[k] = determinant.occupation[s][k];
    }

    // The parent is shared by both spins; the phase is spin `s`'s own.
    string.parent = determinant.parent;
    string.phase = determinant.phase[s];

    return string;
}

/// @brief Number of set orbitals below `p`, the counterpart of `Bits::count_below`.
/// @param bits Bitstring of `WORDS` words.
/// @param p Orbital.
/// @return The number of set orbitals `q < p`.
__device__ int count_below(const unsigned long long *bits, int p) {
    // `__popcll` counts the set bits of one 64-bit word. Sum the complete words below `p`.
    int full = p >> 6;
    int count = 0;
    for (int k = 0; k < full; ++k) {
        count += __popcll(bits[k]);
    }

    // Add the set bits of `p`'s own word below bit `p % 64`.
    if ((p & 63) != 0) {
        count += __popcll(bits[full] & ((1ULL << (p & 63)) - 1));
    }

    return count;
}

/// @brief Apply `f` to every orbital an occupation holds, in ascending order, reading the bits
/// directly as `Bits::ones` does on the host.
/// @tparam F Callable taking an orbital index.
/// @param occupation Occupation bitstring.
/// @param f Callable applied to each occupied orbital.
template <typename F>
__device__ void for_each_orbital(const unsigned long long *occupation, F f) {
    for (int k = 0; k < WORDS; ++k) {
        unsigned long long word = occupation[k];
        while (word != 0) {
            // `__ffsll` returns the one-based index of the lowest set bit of this word.
            f(64 * k + __ffsll(word) - 1);
            word &= word - 1;
        }
    }
}

/// @brief Set orbitals in increasing order, the counterpart of `Bits::ones`.
/// @param bits Bitstring of `WORDS` words.
/// @param out Orbitals to write, at most `max`.
/// @param max Largest number of orbitals to write.
/// @return The number of set orbitals, which may exceed `max`.
__device__ int ones(const unsigned long long *bits, int *out, int max) {
    // Limit writes while counting all orbitals, including those beyond `max`.
    int count = 0;
    for_each_orbital(bits, [&](int p) {
        if (count < max) {
            out[count] = p;
        }
        ++count;
    });

    return count;
}

/// @brief Fermionic phase of the excitation `a^\dagger_{parts} a_{holes}` of `occupation`, the
/// counterpart of `excitation_phase_bits`: annihilators act from the highest hole down, then
/// creators from the lowest particle up.
/// @param occupation Source bitstring of `WORDS` words.
/// @param holes Hole orbitals, ascending.
/// @param nhole Number of holes.
/// @param particles Particle orbitals, ascending.
/// @param nparticle Number of particles.
/// @return `+1` or `-1`.
__device__ double excitation_phase_bits(
    const unsigned long long *occupation,
    const int *holes,
    int nhole,
    const int *particles,
    int nparticle
) {
    // Work on a copy of the occupation that is updated as operators act.
    unsigned long long occ[WORDS];
    for (int k = 0; k < WORDS; ++k) {
        occ[k] = occupation[k];
    }

    // Annihilate holes from the highest down: each passes the occupied orbitals below it.
    int odd = 0;
    for (int h = nhole - 1; h >= 0; --h) {
        int i = holes[h];
        odd ^= count_below(occ, i) & 1;
        occ[i >> 6] &= ~(1ULL << (i & 63));
    }

    // Create particles from the lowest up, each passing the occupied orbitals below it.
    for (int k = 0; k < nparticle; ++k) {
        int a = particles[k];
        odd ^= count_below(occ, a) & 1;
        occ[a >> 6] |= 1ULL << (a & 63);
    }

    return odd ? -1.0 : 1.0;
}
