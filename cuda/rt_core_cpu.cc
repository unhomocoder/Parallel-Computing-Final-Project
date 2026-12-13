//==============================================================================================
// Runs rt_core.h on the CPU. Its only purpose is checking: the image should match the OpenMP
// version's image (same seed) except for rare last-digit differences, which shows that the
// calculation the GPU kernel calls is the same calculation. It can also count events for the
// operation model without a GPU.
//
// usage: rt_core_cpu [image_width [samples_per_pixel [max_depth [seed [count]]]]]
//==============================================================================================
#include "rt_host.h"

#include <chrono>
#include <cstring>

int main(int argc, char* argv[]) {
    int width = (argc > 1) ? std::atoi(argv[1]) : 1200;
    int spp   = (argc > 2) ? std::atoi(argv[2]) : 10;
    int depth = (argc > 3) ? std::atoi(argv[3]) : 20;
    uint64_t seed = (argc > 4) ? std::strtoull(argv[4], nullptr, 10) : 0;
    bool count = (argc > 5) && std::strcmp(argv[5], "count") == 0;

    std::vector<Sphere> scene = build_scene();
    Camera cam = build_camera(width, spp, depth, seed);
    int n = int(scene.size());
    long pixels = long(cam.image_width) * cam.image_height;
    std::vector<real> fb(std::size_t(pixels) * 3);
    unsigned long long total[RT_NCOUNT] = {0};

    auto t0 = std::chrono::steady_clock::now();
    #pragma omp parallel
    {
        unsigned long long mine[RT_NCOUNT] = {0};
        #pragma omp for schedule(dynamic, 1200) nowait
        for (long idx = 0; idx < pixels; idx++) {
            uint32_t cnt[RT_NCOUNT] = {0};
            V3 c = count ? render_pixel<true>(scene.data(), n, cam, int(idx), cnt)
                         : render_pixel<false>(scene.data(), n, cam, int(idx), cnt);
            fb[3 * idx] = c.x; fb[3 * idx + 1] = c.y; fb[3 * idx + 2] = c.z;
            if (count) for (int q = 0; q < RT_NCOUNT; q++) mine[q] += cnt[q];
        }
        #pragma omp critical
        for (int q = 0; q < RT_NCOUNT; q++) total[q] += mine[q];
    }
    auto t1 = std::chrono::steady_clock::now();
    write_ppm(stdout, cam, fb.data());

    std::fprintf(stderr, "version=core_cpu real=%s objects=%d width=%d spp=%d depth=%d seed=%llu render_seconds=%g\n",
                 (sizeof(real) == 4) ? "float" : "double", n, cam.image_width, spp, depth, (unsigned long long)seed,
                 std::chrono::duration<double>(t1 - t0).count());
    if (count) print_counts(total, (unsigned long long)pixels);
    return 0;
}
