// noci/factorise/gpu/onebody.cuh
// Shared determinant indices for packing and gathering spin-factorised products.

#pragma once

using Index = unsigned long long;

/// One parent-local pair of spin strings and its original vector index.
struct DeviceFactorEntry {
    /// Local alpha and beta string indices.
    Index spin[2];
    /// Original position in the determinant vector.
    Index det;
};
