//==============================================================================================
// RT core version of the ray tracer: host program (OptiX 9.0).
//
// Same scene, camera, random numbers and per-pixel calculation as the CUDA version
// (../cuda/rt_host.h, ../cuda/rt_core.h); the difference is how a ray finds the nearest sphere:
// through a BVH that the RT core walks (see rt_optix_device.cu).
//
// Steps, in the order OptiX requires them:
//   1. context              optixInit + optixDeviceContextCreate on the current CUDA context
//   2. acceleration struct  one box (AABB) per sphere -> optixAccelBuild -> a BVH (GAS)
//   3. module               the OptiX-IR file of rt_optix_device.cu
//   4. program groups       raygen, miss, hit group (intersection + closest hit)
//   5. pipeline             the program groups linked together, stack sizes set
//   6. shader binding table which program runs for raygen / miss / hit (one record each)
//   7. launch               width x height launch indices = pixels
//
// usage: rt_optix [image_width [samples_per_pixel [max_depth [seed [count]]]]]
//   count   literal word "count": load the counting build of the device programs and print event
//           counts (slower; do not use its times)
// Environment: RT_WORLD=w (scene seed, see rt_host.h), RT_CAMERA=allen (camera preset),
//   RT_OPTIX_IR=<file> (device programs; default: next to this executable).
// The image goes to standard output (plain-text PPM); one report line goes to standard error.
// Two launches are timed: the first (cold, includes one-time setup inside OptiX) and a second,
// identical one (warm). The image is the same both times.
//==============================================================================================
#include <optix.h>                       // .cpp: optix.h selects the host API
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <optix_stack_size.h>
#include <cuda_runtime.h>

#include "rt_optix_params.h"
#include "../cuda/rt_host.h"
#include "../cuda/rt_timer.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); return 1; } } while (0)
#define OX(call) do { OptixResult r_ = (call); if (r_ != OPTIX_SUCCESS) { \
    std::fprintf(stderr, "OptiX error at %s:%d: %s (%d) in %s\n", __FILE__, __LINE__, optixGetErrorName(r_), int(r_), #call); \
    if (logsize > 1) std::fprintf(stderr, "log: %s\n", logbuf); return 1; } } while (0)

static void log_callback(unsigned int level, const char* tag, const char* message, void*) {
    std::fprintf(stderr, "[optix %u][%s] %s\n", level, tag, message);
}

static bool read_file(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::stringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

// One shader binding table record: only the header; the programs read everything from params.
struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) SbtRecord { char header[OPTIX_SBT_RECORD_HEADER_SIZE]; };

int main(int argc, char* argv[]) {
    char logbuf[4096];
    size_t logsize = 0;

    int width = (argc > 1) ? std::atoi(argv[1]) : 1200;
    int spp   = (argc > 2) ? std::atoi(argv[2]) : 10;
    int depth = (argc > 3) ? std::atoi(argv[3]) : 20;
    uint64_t seed = (argc > 4) ? std::strtoull(argv[4], nullptr, 10) : 0;
    bool count = (argc > 5) && std::strcmp(argv[5], "count") == 0;

    std::string ir_path;
    if (const char* e = std::getenv("RT_OPTIX_IR")) ir_path = e;
    else {
        std::string self = argv[0];
        size_t slash = self.find_last_of('/');
        ir_path = (slash == std::string::npos ? std::string(".") : self.substr(0, slash))
                + (count ? "/rt_optix_device_count.optixir" : "/rt_optix_device.optixir");
    }

    // ---- CPU: scene and camera, exactly as the CUDA version ----
    std::vector<Sphere> scene = build_scene();
    Camera cam = build_camera(width, spp, depth, seed);
    const int n = int(scene.size());
    const size_t pixels = size_t(cam.image_width) * cam.image_height;

    // ---- first contact with the GPU ----
    auto t = std::chrono::steady_clock::now();
    CK(cudaFree(0));
    double init_seconds = seconds_since(t);

    // ---- 1. context ----
    auto t_setup = std::chrono::steady_clock::now();
    OX(optixInit());
    OptixDeviceContextOptions ctx_opts = {};
    ctx_opts.logCallbackFunction = &log_callback;
    ctx_opts.logCallbackLevel = 2;                 // errors only
    OptixDeviceContext ctx = nullptr;
    OX(optixDeviceContextCreate(0, &ctx_opts, &ctx));
    unsigned int rtcore_version = 0;
    OX(optixDeviceContextGetProperty(ctx, OPTIX_DEVICE_PROPERTY_RTCORE_VERSION, &rtcore_version, sizeof rtcore_version));

    // ---- scene and buffers on the GPU ----
    Sphere* d_scene = nullptr; real* d_fb = nullptr; uint32_t* d_counts = nullptr;
    CK(cudaMalloc(&d_scene, n * sizeof(Sphere)));
    CK(cudaMemcpy(d_scene, scene.data(), n * sizeof(Sphere), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_fb, pixels * 3 * sizeof(real)));
    if (count) {
        CK(cudaMalloc(&d_counts, pixels * RT_NCOUNT * sizeof(uint32_t)));
        CK(cudaMemset(d_counts, 0, pixels * RT_NCOUNT * sizeof(uint32_t)));
    }

    // ---- 2. acceleration structure: one box per sphere -> BVH ----
    std::vector<OptixAabb> boxes(n);
    for (int k = 0; k < n; k++) {
        const Sphere& s = scene[k];
        boxes[k] = OptixAabb{ s.cx - s.radius, s.cy - s.radius, s.cz - s.radius,
                              s.cx + s.radius, s.cy + s.radius, s.cz + s.radius };
    }
    OptixAabb* d_boxes = nullptr;
    CK(cudaMalloc(&d_boxes, n * sizeof(OptixAabb)));
    CK(cudaMemcpy(d_boxes, boxes.data(), n * sizeof(OptixAabb), cudaMemcpyHostToDevice));

    CUdeviceptr box_ptr = reinterpret_cast<CUdeviceptr>(d_boxes);
    unsigned int geometry_flags[1] = { OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT };
    OptixBuildInput build_input = {};
    build_input.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
    build_input.customPrimitiveArray.aabbBuffers   = &box_ptr;
    build_input.customPrimitiveArray.numPrimitives = unsigned(n);
    build_input.customPrimitiveArray.strideInBytes = sizeof(OptixAabb);
    build_input.customPrimitiveArray.flags         = geometry_flags;
    build_input.customPrimitiveArray.numSbtRecords = 1;    // one hit group for every sphere

    OptixAccelBuildOptions accel_opts = {};
    accel_opts.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
    accel_opts.operation  = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes sizes = {};
    OX(optixAccelComputeMemoryUsage(ctx, &accel_opts, &build_input, 1, &sizes));
    void* d_temp = nullptr; void* d_bvh = nullptr;
    CK(cudaMalloc(&d_temp, sizes.tempSizeInBytes));
    CK(cudaMalloc(&d_bvh, sizes.outputSizeInBytes));
    OptixTraversableHandle handle = 0;
    t = std::chrono::steady_clock::now();
    OX(optixAccelBuild(ctx, 0, &accel_opts, &build_input, 1,
                       reinterpret_cast<CUdeviceptr>(d_temp), sizes.tempSizeInBytes,
                       reinterpret_cast<CUdeviceptr>(d_bvh), sizes.outputSizeInBytes,
                       &handle, nullptr, 0));
    CK(cudaDeviceSynchronize());
    double bvh_seconds = seconds_since(t);
    CK(cudaFree(d_temp));

    // ---- 3. module ----
    std::string ir;
    if (!read_file(ir_path, ir)) { std::fprintf(stderr, "cannot read %s (build with `make optix`)\n", ir_path.c_str()); return 1; }
    OptixModuleCompileOptions module_opts = {};
    module_opts.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
    module_opts.optLevel   = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
    module_opts.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;
    OptixPipelineCompileOptions pipe_opts = {};
    pipe_opts.usesMotionBlur        = 0;
    pipe_opts.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    pipe_opts.numPayloadValues      = 2;     // t and sphere index
    pipe_opts.numAttributeValues    = 2;     // the minimum; no attributes are used
    pipe_opts.exceptionFlags        = OPTIX_EXCEPTION_FLAG_NONE;
    pipe_opts.pipelineLaunchParamsVariableName = "params";
    pipe_opts.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM;
    OptixModule module = nullptr;
    logsize = sizeof logbuf;
    OX(optixModuleCreate(ctx, &module_opts, &pipe_opts, ir.data(), ir.size(), logbuf, &logsize, &module));

    // ---- 4. program groups ----
    OptixProgramGroupOptions pg_opts = {};
    OptixProgramGroupDesc desc[3] = {};
    desc[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    desc[0].raygen.module = module;
    desc[0].raygen.entryFunctionName = "__raygen__render";
    desc[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    desc[1].miss.module = module;
    desc[1].miss.entryFunctionName = "__miss__sky";
    desc[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    desc[2].hitgroup.moduleCH = module;
    desc[2].hitgroup.entryFunctionNameCH = "__closesthit__sphere";
    desc[2].hitgroup.moduleIS = module;
    desc[2].hitgroup.entryFunctionNameIS = "__intersection__sphere";
    OptixProgramGroup groups[3] = {};
    logsize = sizeof logbuf;
    OX(optixProgramGroupCreate(ctx, desc, 3, &pg_opts, logbuf, &logsize, groups));

    // ---- 5. pipeline ----
    OptixPipelineLinkOptions link_opts = {};
    link_opts.maxTraceDepth = 1;              // raygen traces; closest hit and miss do not trace again
    OptixPipeline pipeline = nullptr;
    logsize = sizeof logbuf;
    OX(optixPipelineCreate(ctx, &pipe_opts, &link_opts, groups, 3, logbuf, &logsize, &pipeline));
    OptixStackSizes stack = {};
    for (auto& g : groups) OX(optixUtilAccumulateStackSizes(g, &stack, pipeline));
    unsigned int dc_traversal = 0, dc_state = 0, continuation = 0;
    OX(optixUtilComputeStackSizes(&stack, 1, 0, 0, &dc_traversal, &dc_state, &continuation));
    OX(optixPipelineSetStackSize(pipeline, dc_traversal, dc_state, continuation, 1));

    // ---- 6. shader binding table ----
    SbtRecord rec[3];
    for (int g = 0; g < 3; g++) OX(optixSbtRecordPackHeader(groups[g], &rec[g]));
    SbtRecord* d_rec = nullptr;
    CK(cudaMalloc(&d_rec, sizeof rec));
    CK(cudaMemcpy(d_rec, rec, sizeof rec, cudaMemcpyHostToDevice));
    OptixShaderBindingTable sbt = {};
    sbt.raygenRecord                = reinterpret_cast<CUdeviceptr>(&d_rec[0]);
    sbt.missRecordBase              = reinterpret_cast<CUdeviceptr>(&d_rec[1]);
    sbt.missRecordStrideInBytes     = sizeof(SbtRecord);
    sbt.missRecordCount             = 1;
    sbt.hitgroupRecordBase          = reinterpret_cast<CUdeviceptr>(&d_rec[2]);
    sbt.hitgroupRecordStrideInBytes = sizeof(SbtRecord);
    sbt.hitgroupRecordCount         = 1;

    // ---- launch parameters ----
    Params p = {};
    p.fb = d_fb; p.scene = d_scene; p.counts = d_counts; p.handle = handle; p.cam = cam; p.n = n;
    Params* d_params = nullptr;
    CK(cudaMalloc(&d_params, sizeof(Params)));
    CK(cudaMemcpy(d_params, &p, sizeof(Params), cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
    double setup_seconds = seconds_since(t_setup);   // context .. parameters, BVH build included

    // ---- 7. launch: width x height indices = pixels ----
    t = std::chrono::steady_clock::now();
    OX(optixLaunch(pipeline, 0, reinterpret_cast<CUdeviceptr>(d_params), sizeof(Params), &sbt,
                   unsigned(cam.image_width), unsigned(cam.image_height), 1));
    CK(cudaDeviceSynchronize());   // the launch returns at once; wait so the time is the render's
    double first_launch_seconds = seconds_since(t);
    double kernel_seconds = first_launch_seconds;
    if (!count) {                  // second, identical launch (the counting build would count twice)
        t = std::chrono::steady_clock::now();
        OX(optixLaunch(pipeline, 0, reinterpret_cast<CUdeviceptr>(d_params), sizeof(Params), &sbt,
                       unsigned(cam.image_width), unsigned(cam.image_height), 1));
        CK(cudaDeviceSynchronize());
        kernel_seconds = seconds_since(t);
    }

    // ---- GPU -> CPU: the image, and the file (same code as the CUDA version) ----
    t = std::chrono::steady_clock::now();
    std::vector<real> fb(pixels * 3);
    CK(cudaMemcpy(fb.data(), d_fb, pixels * 3 * sizeof(real), cudaMemcpyDeviceToHost));
    double download_seconds = seconds_since(t);
    t = std::chrono::steady_clock::now();
    write_ppm(stdout, cam, fb.data());
    double write_seconds = seconds_since(t);

    std::fprintf(stderr,
        "version=optix real=float scene=bvh objects=%d world=%s camera=%s width=%d height=%d spp=%d depth=%d "
        "seed=%llu counting=%d rtcore_version=%u bvh_bytes=%zu init_seconds=%g setup_seconds=%g bvh_seconds=%g "
        "first_launch_seconds=%g kernel_seconds=%g download_seconds=%g write_seconds=%g\n",
        n, world_name(), camera_name(), cam.image_width, cam.image_height, spp, depth, (unsigned long long)seed,
        int(count), rtcore_version, size_t(sizes.outputSizeInBytes), init_seconds, setup_seconds, bvh_seconds,
        first_launch_seconds, kernel_seconds, download_seconds, write_seconds);

    if (count) {
        // sphere_tests here = calls of the intersection program (tests done on the SM after the
        // RT core's box tests); the operation model counts only that SM arithmetic.
        std::vector<uint32_t> h(pixels * RT_NCOUNT);
        CK(cudaMemcpy(h.data(), d_counts, h.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        unsigned long long total[RT_NCOUNT] = {0};
        for (size_t q = 0; q < pixels; q++)
            for (int k = 0; k < RT_NCOUNT; k++) total[k] += h[q * RT_NCOUNT + k];
        print_counts(total, (unsigned long long)pixels);
        CK(cudaFree(d_counts));
    }

    optixPipelineDestroy(pipeline);
    for (auto& g : groups) optixProgramGroupDestroy(g);
    optixModuleDestroy(module);
    optixDeviceContextDestroy(ctx);
    cudaFree(d_params); cudaFree(d_rec); cudaFree(d_bvh); cudaFree(d_boxes); cudaFree(d_fb); cudaFree(d_scene);
    return 0;
}
