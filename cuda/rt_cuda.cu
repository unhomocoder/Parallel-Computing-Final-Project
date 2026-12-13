//==============================================================================================
// CUDA version of the ray tracer: one thread computes one pixel.
//
// The calculation itself is in rt_core.h; this file holds what is specific to the GPU:
// where the scene lives, how a thread finds its pixel, and the timing.
//
// Built three times, once per place the scene can live (-DRT_SCENE=0, 1 or 2):
//   bin/rt_cuda_global     scene read straight from global memory
//   bin/rt_cuda_constant   scene in constant memory
//   bin/rt_cuda_shared     each block first copies the scene into its shared memory
// and each of those again with -DRT_REAL=float (bin/rt_cuda_<where>_f32) for the precision experiment.
//
// usage: rt_cuda_<where> [image_width [samples_per_pixel [max_depth [seed [block_size [count]]]]]]
//   block_size   threads per block, 1D (default 256)
//   count        literal word "count": also count events for the operation model (slower; do not
//                use the times of such a run)
// Environment: RT_CAMERA=allen switches to the camera of Roger Allen's CUDA port (see rt_host.h).
// The image goes to standard output as a plain-text PPM; one report line goes to standard error.
//==============================================================================================

#include "rt_host.h"
#include "rt_timer.h"

#include <chrono>
#include <cstring>
#include <cuda_runtime.h>

#define RT_SCENE_GLOBAL   0
#define RT_SCENE_CONSTANT 1
#define RT_SCENE_SHARED   2
#ifndef RT_SCENE
#define RT_SCENE RT_SCENE_GLOBAL
#endif

#if RT_SCENE == RT_SCENE_CONSTANT
// [decision] The scene never changes during a render and every thread reads the same spheres in
// the same order, so constant memory is the first choice. 512 records * 80 bytes = 40,960 bytes,
// inside the 64 KB limit.
__constant__ Sphere c_scene[RT_MAX_SPHERES];
static const char* scene_name = "constant";
#elif RT_SCENE == RT_SCENE_SHARED
static const char* scene_name = "shared";
#else
static const char* scene_name = "global";
#endif

// One thread = one pixel.
//   g_scene   the scene in global memory (not read by the constant-memory build)
//   fb        frame buffer in global memory, 3 numbers per pixel; thread idx writes only fb[3*idx..]
//   counts    RT_NCOUNT numbers per pixel, written only when COUNT is true
template <bool COUNT>
__global__ void render_kernel(const Sphere* g_scene, int n, Camera cam, real* fb, uint32_t* counts) {
    // [decision] 1D blocks: a warp is 32 consecutive pixels of one image row (wrapping to the
    // next row at the right edge). Nothing is shared between neighbouring pixels, so the shape
    // affects only which pixels wait for each other inside a warp.
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

#if RT_SCENE == RT_SCENE_SHARED
    // Every block copies the whole scene from global memory into its own shared memory first.
    // All threads of the block help (also those past the end of the image), then wait for each
    // other once: nobody may read the copy before it is complete.
    extern __shared__ Sphere s_scene[];
    for (int k = threadIdx.x; k < n; k += blockDim.x)
        s_scene[k] = g_scene[k];
    __syncthreads();
    const Sphere* scene = s_scene;
#elif RT_SCENE == RT_SCENE_CONSTANT
    const Sphere* scene = c_scene;
#else
    const Sphere* scene = g_scene;
#endif

    // The last block has more threads than there are pixels left; those threads do nothing.
    if (idx >= cam.image_width * cam.image_height) return;

    uint32_t cnt[RT_NCOUNT];
    if (COUNT) for (int q = 0; q < RT_NCOUNT; q++) cnt[q] = 0;

    V3 c = render_pixel<COUNT>(scene, n, cam, idx, cnt);

    fb[3 * idx]     = c.x;
    fb[3 * idx + 1] = c.y;
    fb[3 * idx + 2] = c.z;
    if (COUNT) for (int q = 0; q < RT_NCOUNT; q++) counts[(size_t)idx * RT_NCOUNT + q] = cnt[q];
}

#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
    return 1; } } while (0)

// seconds_since() is in rt_timer.h, shared with allen_port/main.cu.

int main(int argc, char* argv[]) {
    int width = (argc > 1) ? std::atoi(argv[1]) : 1200;
    int spp   = (argc > 2) ? std::atoi(argv[2]) : 10;
    int depth = (argc > 3) ? std::atoi(argv[3]) : 20;
    uint64_t seed = (argc > 4) ? std::strtoull(argv[4], nullptr, 10) : 0;
    int block_size = (argc > 5) ? std::atoi(argv[5]) : 256;
    bool count = (argc > 6) && std::strcmp(argv[6], "count") == 0;
    // A block can hold at most 1024 threads; this is a limit of the hardware, not of this program.
    if (block_size < 1 || block_size > 1024) {
        std::fprintf(stderr, "block_size %d is not possible: a thread block holds at most 1024 threads\n", block_size);
        return 1;
    }

    // ---- CPU: scene and camera, as in the serial program ----
    std::vector<Sphere> scene = build_scene();
    Camera cam = build_camera(width, spp, depth, seed);
    int n = int(scene.size());
    if (n > RT_MAX_SPHERES) { std::fprintf(stderr, "scene has %d spheres, limit %d\n", n, RT_MAX_SPHERES); return 1; }
    size_t pixels = size_t(cam.image_width) * cam.image_height;
    int blocks = int((pixels + block_size - 1) / block_size);

    // ---- first contact with the GPU (one-time start-up cost, reported separately) ----
    auto t = std::chrono::steady_clock::now();
    CK(cudaFree(0));
    double init_seconds = seconds_since(t);

    // ---- CPU -> GPU: scene, and room for the result ----
    t = std::chrono::steady_clock::now();
    Sphere* d_scene = nullptr;
    real* d_fb = nullptr;
    uint32_t* d_counts = nullptr;
    CK(cudaMalloc(&d_scene, n * sizeof(Sphere)));
    CK(cudaMemcpy(d_scene, scene.data(), n * sizeof(Sphere), cudaMemcpyHostToDevice));
#if RT_SCENE == RT_SCENE_CONSTANT
    CK(cudaMemcpyToSymbol(c_scene, scene.data(), n * sizeof(Sphere)));
#endif
    CK(cudaMalloc(&d_fb, pixels * 3 * sizeof(real)));
    if (count) CK(cudaMalloc(&d_counts, pixels * RT_NCOUNT * sizeof(uint32_t)));
    CK(cudaDeviceSynchronize());
    double upload_seconds = seconds_since(t);

    size_t shared_bytes = 0;
#if RT_SCENE == RT_SCENE_SHARED
    shared_bytes = n * sizeof(Sphere);
    if (shared_bytes > 48 * 1024) {   // more than the default per-block limit: ask for it
        if (count) CK(cudaFuncSetAttribute(render_kernel<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, int(shared_bytes)));
        else       CK(cudaFuncSetAttribute(render_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(shared_bytes)));
    }
#endif

    // ---- the kernel ----
    t = std::chrono::steady_clock::now();
    if (count) render_kernel<true><<<blocks, block_size, shared_bytes>>>(d_scene, n, cam, d_fb, d_counts);
    else       render_kernel<false><<<blocks, block_size, shared_bytes>>>(d_scene, n, cam, d_fb, d_counts);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());      // the launch returns at once; wait here so the time is the kernel's
    double kernel_seconds = seconds_since(t);

    // ---- GPU -> CPU: the image ----
    t = std::chrono::steady_clock::now();
    std::vector<real> fb(pixels * 3);
    CK(cudaMemcpy(fb.data(), d_fb, pixels * 3 * sizeof(real), cudaMemcpyDeviceToHost));
    double download_seconds = seconds_since(t);

    // ---- CPU: gamma, 0..255, file (color.h write_color, unchanged) ----
    t = std::chrono::steady_clock::now();
    write_ppm(stdout, cam, fb.data());
    double write_seconds = seconds_since(t);

    std::fprintf(stderr,
        "version=cuda real=%s scene=%s block=%d blocks=%d objects=%d world=%s camera=%s width=%d height=%d spp=%d depth=%d seed=%llu counting=%d "
        "init_seconds=%g upload_seconds=%g kernel_seconds=%g download_seconds=%g write_seconds=%g\n",
        (sizeof(real) == 4) ? "float" : "double", scene_name, block_size, blocks, n, world_name(), camera_name(), cam.image_width, cam.image_height, spp, depth, (unsigned long long)seed, int(count),
        init_seconds, upload_seconds, kernel_seconds, download_seconds, write_seconds);

    if (count) {
        std::vector<uint32_t> counts(pixels * RT_NCOUNT);
        CK(cudaMemcpy(counts.data(), d_counts, counts.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        unsigned long long total[RT_NCOUNT] = {0};
        for (size_t p = 0; p < pixels; p++)
            for (int q = 0; q < RT_NCOUNT; q++) total[q] += counts[p * RT_NCOUNT + q];
        print_counts(total, (unsigned long long)pixels);
        CK(cudaFree(d_counts));
    }
    CK(cudaFree(d_fb));
    CK(cudaFree(d_scene));
    return 0;
}
