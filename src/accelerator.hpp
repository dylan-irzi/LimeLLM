#pragma once
#include <cstdint>
#include <string>
struct NpuStats {
    uint64_t used, checked, failed, bytes, prepare_us, cpu_check_us, npu_check_us, warm_us;
    double worst_error;
};
extern "C" int edge_prefill(void *, int, int, bool (*)(void*,int,int));
class Accelerator {
public:
    Accelerator(const std::string &file, int block, uint64_t budget, bool automatic);
    Accelerator(const Accelerator&)=delete;
    Accelerator& operator=(const Accelerator&)=delete;
    ~Accelerator();
    NpuStats stats() const;
};
