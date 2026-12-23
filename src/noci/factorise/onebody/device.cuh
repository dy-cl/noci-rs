// noci/factorise/onebody/device.cuh
// Shared determinant indices for packing and gathering spin-factorised products.

#pragma once

using Index = unsigned long long;

/// One parent-local pair of spin strings and its original vector index.
struct DeviceFactorEntry {
    Index spin[2], det;
};
