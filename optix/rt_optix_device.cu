//==============================================================================================
// RT core version: the OptiX programs. Compiled to OptiX-IR (nvcc -optix-ir), loaded by
// rt_optix_host.cpp at run time.
//
// What changes against the CUDA version, and what does not:
//   - The per-pixel work is the same code: the ray generation program calls render_pixel() from
//     ../cuda/rt_core.h (camera ray, bounce loop, materials, random numbers, all unchanged).
//   - Only the closest-sphere search changes. In the CUDA version every ray tests all spheres
//     in a loop (closest_hit). Here ray_color() calls optixTrace instead (RT_CLOSEST_HIT below):
//     the RT core walks a bounding volume hierarchy (BVH, a tree of boxes) and calls the
//     intersection program only for spheres whose box the ray actually enters.
//   - The intersection program is closest_hit()'s arithmetic for one sphere, so a hit has the
//     same t as in the CUDA version. The RT core does the box tests and the tree walk; the
//     sphere test itself still runs on the SM (spheres are "custom primitives" here: Turing's
//     RT cores intersect only triangles in hardware).
//
// Programs (OptiX names them by prefix):
//   __raygen__render        one launch index = one pixel (like one CUDA thread = one pixel)
//   __intersection__sphere  called by the traversal for each sphere box the ray enters
//   __closesthit__sphere    called once for the nearest accepted hit: returns t and sphere index
//   __miss__sky             called when nothing was hit: returns index -1
//==============================================================================================
#include <optix.h>
#include <cstdint>

#ifndef RT_OPTIX_COUNT
#define RT_OPTIX_COUNT 0
#endif

// [RT core] Tell rt_core.h's ray_color() to use optixTrace for the closest-sphere search.
// Declared here (before rt_core.h) and defined below, once Sphere and V3 are known.
template <bool COUNT, class S, class V, class R>
static __forceinline__ __device__ int optix_closest_hit(const S* scene, int n, V o, V d, R& t, uint32_t* cnt);
#define RT_CLOSEST_HIT optix_closest_hit<COUNT>

#include "rt_optix_params.h"

extern "C" {
__constant__ Params params;   // filled by optixLaunch from the host's Params
}

// ---- the closest-sphere search through the RT core -----------------------------------------------
// Payload: two 32-bit values travel with the ray. p0 = hit distance t, p1 = sphere index (-1 = sky).
// tmin 0.001 is the same lower bound the CUDA version uses (a bounced ray must not hit the surface it
// leaves); the intersection program repeats the exact test, so the result does not depend on how
// OptiX treats the interval ends.
template <bool COUNT, class S, class V, class R>
static __forceinline__ __device__ int optix_closest_hit(const S*, int, V o, V d, R& t, uint32_t*) {
    unsigned int p0 = 0u, p1 = 0xFFFFFFFFu;
    optixTrace(params.handle,
               make_float3(o.x, o.y, o.z), make_float3(d.x, d.y, d.z),
               0.001f, 1e16f,                  // tmin, tmax
               0.0f,                           // ray time (no motion blur)
               OptixVisibilityMask(255),
               OPTIX_RAY_FLAG_DISABLE_ANYHIT,  // opaque spheres: only the nearest hit matters
               0, 1, 0,                        // SBT offset, SBT stride, miss index
               p0, p1);
    t = __uint_as_float(p0);
    return int(p1);
}

// ---- ray generation: one pixel ------------------------------------------------------------------
extern "C" __global__ void __raygen__render() {
    const uint3 li = optixGetLaunchIndex();
    const int idx = int(li.y) * params.cam.image_width + int(li.x);

    uint32_t cnt[RT_NCOUNT];
    if (RT_OPTIX_COUNT) for (int q = 0; q < RT_NCOUNT; q++) cnt[q] = 0;

    V3 c = render_pixel<(RT_OPTIX_COUNT != 0)>(params.scene, params.n, params.cam, idx, cnt);

    params.fb[3 * idx]     = c.x;
    params.fb[3 * idx + 1] = c.y;
    params.fb[3 * idx + 2] = c.z;
    // The intersection program already added its sphere tests to this pixel's counters.
    if (RT_OPTIX_COUNT)
        for (int q = 0; q < RT_NCOUNT; q++) params.counts[(size_t)idx * RT_NCOUNT + q] += cnt[q];
}

// ---- intersection: one sphere, the arithmetic of closest_hit() in rt_core.h ---------------------
// optixGetRayTmax() is the nearest distance accepted so far (closest_so_far in the CUDA loop).
extern "C" __global__ void __intersection__sphere() {
    const int k = int(optixGetPrimitiveIndex());
    const Sphere& s = params.scene[k];
    const float3 o3 = optixGetObjectRayOrigin();
    const float3 d3 = optixGetObjectRayDirection();
    const V3 o = v3(o3.x, o3.y, o3.z), d = v3(d3.x, d3.y, d3.z);

#if RT_OPTIX_COUNT
    const uint3 li = optixGetLaunchIndex();
    uint32_t* c = params.counts + ((size_t)li.y * params.cam.image_width + li.x) * RT_NCOUNT;
    c[C_TESTS]++;
#endif
    V3 oc = v3(s.cx, s.cy, s.cz) - o;
    real a = length_squared(d);
    real h = dot(d, oc);
    real cc = length_squared(oc) - s.radius * s.radius;
    real discriminant = h * h - a * cc;
    if (discriminant < 0) return;
#if RT_OPTIX_COUNT
    c[C_DISC]++;
#endif
    const real closest_so_far = optixGetRayTmax();
    real sqrtd = rt_sqrt(discriminant);
    real root = (h - sqrtd) / a;
    if (!((real)0.001 < root && root < closest_so_far)) {
#if RT_OPTIX_COUNT
        c[C_ROOT2]++;
#endif
        root = (h + sqrtd) / a;
        if (!((real)0.001 < root && root < closest_so_far)) return;
    }
    optixReportIntersection(root, 0);   // hit kind 0; OptiX keeps it if it is the nearest so far
}

// ---- nearest hit and miss ------------------------------------------------------------------------
extern "C" __global__ void __closesthit__sphere() {
    optixSetPayload_0(__float_as_uint(optixGetRayTmax()));   // in closest-hit, tmax is the hit's t
    optixSetPayload_1(optixGetPrimitiveIndex());
}

extern "C" __global__ void __miss__sky() {
    optixSetPayload_1(0xFFFFFFFFu);
}
