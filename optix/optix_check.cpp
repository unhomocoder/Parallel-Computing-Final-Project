//==============================================================================================
// Checks, on the machine it runs on, whether OptiX can be used and whether the GPU has RT cores.
// Not a benchmark: it creates an OptiX device context and asks it two questions.
//
// build (headers: OptiX 9.0, github.com/NVIDIA/optix-dev tag v9.0.0, here in third_party/):
//   nvcc -std=c++17 -I third_party/optix_9_0_0/include optix_check.cpp -o optix_check
// run on a GPU node:  ./optix_check
//==============================================================================================
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>   // defines the function table, once per program
#include <optix_stubs.h>                       // optixInit(): finds libnvoptix.so.1 of the driver
#include <cstdio>

int main() {
    int dev = 0;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) { std::printf("no CUDA device\n"); return 1; }
    int driver = 0;
    cudaDriverGetVersion(&driver);
    std::printf("GPU: %s, compute capability %d.%d, SMs %d; CUDA driver API %d.%d\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, driver / 1000, (driver % 1000) / 10);

    cudaFree(0);                                // create the CUDA context that OptiX will use

    OptixResult r = optixInit();                // loads the OptiX implementation from the display driver
    if (r != OPTIX_SUCCESS) {
        // The function table is not loaded, so optixGetErrorName() cannot be called here.
        std::printf("optixInit failed with code %d (7804 = library not found, 7805 = entry symbol not found:\n"
                    "the driver is too old for these headers)\n", int(r));
        return 1;
    }
    std::printf("optixInit: OK (headers OPTIX_VERSION %d, ABI %d)\n", OPTIX_VERSION, OPTIX_ABI_VERSION);

    OptixDeviceContext ctx = nullptr;
    r = optixDeviceContextCreate(0, nullptr, &ctx);   // 0 = the current CUDA context
    if (r != OPTIX_SUCCESS) { std::printf("optixDeviceContextCreate: %s\n", optixGetErrorName(r)); return 1; }

    unsigned int rtcore = 0, max_prims = 0;
    optixDeviceContextGetProperty(ctx, OPTIX_DEVICE_PROPERTY_RTCORE_VERSION, &rtcore, sizeof rtcore);
    optixDeviceContextGetProperty(ctx, OPTIX_DEVICE_PROPERTY_LIMIT_MAX_PRIMITIVES_PER_GAS, &max_prims, sizeof max_prims);
    std::printf("RT core version: %u  (optix_types.h: 0 = no RT cores, 10 = version 1.0)\n", rtcore);
    std::printf("max primitives per acceleration structure: %u\n", max_prims);
    std::printf(rtcore ? "=> OptiX runs and this GPU has RT cores.\n" : "=> OptiX runs, but this GPU has no RT cores.\n");

    optixDeviceContextDestroy(ctx);
    return 0;
}
