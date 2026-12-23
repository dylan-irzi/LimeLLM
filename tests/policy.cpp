#include "policy.hpp"
using namespace edge;
static_assert(kv_bytes(131072,128,KV::f16) == 777 * MiB);
static_assert(kv_bytes(131072,128,KV::q8) == 777 * MiB * 34 / 64);
static_assert(kv_bytes(131072,128,KV::q4) == 777 * MiB * 18 / 64);
static_assert(kv_bytes(8192,128,KV::f16) == 57 * MiB);
static_assert(kv_bytes(8192,512,KV::f16) == 60 * MiB);
static_assert(kv_bytes(256,128,KV::f16) == 9 * MiB / 2);
int main() {
    Options o;
    o.backend="cpu";
    const auto budget = kv_bytes(o.ctx, o.block, o.kv) + 3072 * MiB;
    check_length(131008, 64, 131072);
    check_memory(budget, 2048 * MiB, o);
    try { check_length(131009, 64, 131072); return 1; } catch (const std::runtime_error &) {}
    try { check_memory(budget - 1, 2048 * MiB, o); return 2; } catch (const std::runtime_error &) {}
    o.backend="hybrid";
    try { check_memory(budget, 2048 * MiB, o); return 3; } catch (const std::runtime_error &) {}
    check_memory(budget + o.npu_mib * MiB, 2048 * MiB, o);
}
