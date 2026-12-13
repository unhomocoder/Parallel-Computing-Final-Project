#ifndef RT_OPTIX_PARAMS_H
#define RT_OPTIX_PARAMS_H
//==============================================================================================
// What the host (rt_optix_host.cpp) hands to the OptiX programs (rt_optix_device.cu) for one
// launch. Both sides include this file, so the layout is the same on both.
//==============================================================================================
#include <optix_types.h>          // OptixTraversableHandle
#include <cstdint>
#include "../cuda/rt_core.h"      // Sphere, Camera, real

static_assert(sizeof(real) == 4, "the OptiX version is single precision: build with -DRT_REAL=float");

struct Params {
    real*                  fb;       // 3 numbers per pixel, written by the ray generation program
    const Sphere*          scene;    // the same flat sphere records as the CUDA version, in global memory
    uint32_t*              counts;   // RT_NCOUNT numbers per pixel in the counting build, else nullptr
    OptixTraversableHandle handle;   // the acceleration structure (BVH) built over the spheres
    Camera                 cam;
    int                    n;        // number of spheres
};

#endif
