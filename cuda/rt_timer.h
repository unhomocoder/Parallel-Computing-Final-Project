#ifndef RT_TIMER_H
#define RT_TIMER_H
//==============================================================================================
// Wall-clock timer shared by every CUDA program of this project: cuda/rt_cuda.cu (ours) and
// allen_port/main.cu (Roger Allen's port, for the comparison). A kernel launch returns at once,
// so callers time "launch; cudaDeviceSynchronize()" and the result is the kernel's own time.
//==============================================================================================
#include <chrono>

inline double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

#endif
