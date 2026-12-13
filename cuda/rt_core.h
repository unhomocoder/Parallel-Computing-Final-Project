#ifndef RT_CORE_H
#define RT_CORE_H
//==============================================================================================
// The ray tracing calculation, written once so that the same source runs
//   - on the GPU, called from the kernel in rt_cuda.cu, and
//   - on the CPU, called from rt_core_cpu.cc (used to check this file against the OpenMP version).
//
// It is a port of Peter Shirley's "Ray Tracing in One Weekend" v4.0.2 (CC0, see ../COPYING.txt)
// as localized in ../openmp/. The arithmetic follows that code expression by expression, and
// the random numbers are drawn in the same order, so one pixel takes the same path here as in
// the OpenMP version. Lines marked [decision] record a choice made for the CUDA version.
//==============================================================================================

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define RT_FN __host__ __device__ inline
#else
#define RT_FN inline
#endif

// [decision] Arithmetic stays in double, as in the original. Building with -DRT_REAL=float
// switches the whole calculation to single precision for the comparison experiment (the ground
// sphere of radius 1000 is the place to watch).
#ifndef RT_REAL
#define RT_REAL double
#endif
typedef RT_REAL real;

// Math functions picked by type, so the float build contains no double-precision call.
RT_FN float  rt_sqrt(float x)  { return sqrtf(x); }
RT_FN double rt_sqrt(double x) { return sqrt(x); }
RT_FN float  rt_fabs(float x)  { return fabsf(x); }
RT_FN double rt_fabs(double x) { return fabs(x); }
RT_FN float  rt_fmin(float a, float b)   { return fminf(a, b); }
RT_FN double rt_fmin(double a, double b) { return fmin(a, b); }
RT_FN float  rt_pow(float a, float b)    { return powf(a, b); }
RT_FN double rt_pow(double a, double b)  { return pow(a, b); }

// ---- vector: three numbers (vec3.h) ----------------------------------------------------------
struct V3 { real x, y, z; };

RT_FN V3 v3(real x, real y, real z) { V3 r; r.x = x; r.y = y; r.z = z; return r; }
RT_FN V3 operator+(V3 a, V3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
RT_FN V3 operator-(V3 a, V3 b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
RT_FN V3 operator-(V3 a)       { return v3(-a.x, -a.y, -a.z); }
RT_FN V3 operator*(V3 a, V3 b) { return v3(a.x * b.x, a.y * b.y, a.z * b.z); }
RT_FN V3 operator*(real t, V3 v) { return v3(t * v.x, t * v.y, t * v.z); }
RT_FN V3 operator/(V3 v, real t) { return (1 / t) * v; }
RT_FN real dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
RT_FN real length_squared(V3 a) { return a.x * a.x + a.y * a.y + a.z * a.z; }
RT_FN V3 cross(V3 u, V3 v) {
    return v3(u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x);
}
RT_FN V3 unit_vector(V3 v) { return v / rt_sqrt(length_squared(v)); }
RT_FN V3 reflect(V3 v, V3 n) { return v - 2 * dot(v, n) * n; }
RT_FN V3 refract(V3 uv, V3 n, real etai_over_etat) {
    real cos_theta = rt_fmin(dot(-uv, n), (real)1.0);
    V3 r_out_perp = etai_over_etat * (uv + cos_theta * n);
    V3 r_out_parallel = -rt_sqrt(rt_fabs((real)1.0 - length_squared(r_out_perp))) * n;
    return r_out_perp + r_out_parallel;
}

// ---- scene: one plain record per sphere ------------------------------------------------------
// [decision] The original keeps the scene as pointers to objects scattered in CPU memory, with
// virtual functions. A pointer into CPU memory means nothing on the GPU, so each sphere becomes
// one record of plain numbers, and the material kind becomes a number tested with if.
enum { MAT_LAMBERTIAN = 0, MAT_METAL = 1, MAT_DIELECTRIC = 2 };

struct Sphere {
    real cx, cy, cz, radius;   // sphere.h: center, radius
    real ar, ag, ab;           // material.h: albedo (lambertian, metal)
    real fuzz;                 // metal
    real ior;                  // dielectric: refraction_index
    int  mat;                  // MAT_*
    int  pad;
};                             // 80 bytes in double; 487 spheres = 38,960 bytes

#define RT_MAX_SPHERES 512     // room reserved in constant memory: 512 * 80 = 40,960 bytes < 64 KB

// ---- camera constants (camera.h, the values initialize() computes once) ----------------------
struct Camera {
    int  image_width, image_height, samples_per_pixel, max_depth;
    real pixel_samples_scale;
    real defocus_angle;
    V3   center, pixel00_loc, pixel_delta_u, pixel_delta_v, defocus_disk_u, defocus_disk_v;
    uint64_t seed;
};

// ---- random numbers (openmp/rtweekend.h) -----------------------------------------------------
// [decision] Each thread owns its generator: the state is one 64-bit integer held by the thread,
// started from the pixel index. Nothing is shared, and nothing is read from memory.
RT_FN uint64_t splitmix64_mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
RT_FN uint64_t pixel_seed(uint64_t seed, int i, int j, int image_width) {
    uint64_t index = uint64_t(j) * uint64_t(image_width) + uint64_t(i);
    return splitmix64_mix(splitmix64_mix(seed + 0x9e3779b97f4a7c15ULL) ^ (index + 1));
}
RT_FN real random_real(uint64_t& s) {            // [0,1)
    uint64_t z = splitmix64_mix(s += 0x9e3779b97f4a7c15ULL);
    if (sizeof(real) == 4)
        return real(float(z >> 40) * 5.9604644775390625e-8f);   // float: top 24 bits times 2^-24
    return real(double(z >> 11) * 1.1102230246251565e-16);      // double: top 53 bits times 2^-53
}
RT_FN real random_real(uint64_t& s, real min, real max) { return min + (max - min) * random_real(s); }

// ---- event counters (only filled when COUNT is true) -----------------------------------------
// The number of floating-point operations cannot be read from the hardware and is not fixed by
// the problem size (every path is different), so the code counts events and rt_host.h multiplies
// each count by the operations that event costs.
enum {
    C_TESTS = 0,      // ray-sphere tests started
    C_DISC,           // tests with discriminant >= 0 (square root and first root computed)
    C_ROOT2,          // tests that also computed the second root
    C_HITS,           // rays that hit something
    C_LAMB, C_METAL, C_DIEL_REFLECT, C_DIEL_REFRACT,   // scatter calls by kind
    C_SKY,            // rays that left the scene
    C_UV_TRIES,       // draws inside random_unit_vector
    C_DISK_TRIES,     // draws inside random_in_unit_disk
    C_SAMPLES,        // camera rays
    RT_NCOUNT
};

// vec3.h random_unit_vector(). The original builds vec3(random, random, random); g++ evaluates
// those three arguments last to first, so z is drawn first here.
template <bool COUNT>
RT_FN V3 random_unit_vector(uint64_t& rng, uint32_t* cnt) {
    while (true) {
        real pz = random_real(rng, -1, 1);
        real py = random_real(rng, -1, 1);
        real px = random_real(rng, -1, 1);
        V3 p = v3(px, py, pz);
        real lensq = length_squared(p);
        if (COUNT) cnt[C_UV_TRIES]++;
        if ((real)1e-160 < lensq && lensq <= (real)1.0)
            return p / rt_sqrt(lensq);
    }
}

// hittable_list::hit() and sphere::hit(): the closest sphere along the ray, or -1.
// The lower bound 0.001 on t is what keeps a bounced ray from hitting the surface it just left.
template <bool COUNT>
RT_FN int closest_hit(const Sphere* scene, int n, V3 o, V3 d, real& t_hit, uint32_t* cnt) {
    int best = -1;
    real closest_so_far = (real)INFINITY;
    for (int k = 0; k < n; k++) {
        V3 oc = v3(scene[k].cx, scene[k].cy, scene[k].cz) - o;
        real a = length_squared(d);
        real h = dot(d, oc);
        real c = length_squared(oc) - scene[k].radius * scene[k].radius;
        real discriminant = h * h - a * c;
        if (discriminant < 0) continue;
        if (COUNT) cnt[C_DISC]++;
        real sqrtd = rt_sqrt(discriminant);
        real root = (h - sqrtd) / a;
        if (!((real)0.001 < root && root < closest_so_far)) {
            if (COUNT) cnt[C_ROOT2]++;
            root = (h + sqrtd) / a;
            if (!((real)0.001 < root && root < closest_so_far)) continue;
        }
        closest_so_far = root;
        best = k;
    }
    if (COUNT) cnt[C_TESTS] += (uint32_t)n;
    t_hit = closest_so_far;
    return best;
}

// [RT core] The closest-sphere search that ray_color() calls. By default the linear loop above.
// The OptiX version (../optix/rt_optix_device.cu) defines RT_CLOSEST_HIT before including this
// file, so ray_color() asks the RT core (optixTrace) instead; nothing else in this file changes,
// and every other build is preprocessed exactly as before.
#ifndef RT_CLOSEST_HIT
#define RT_CLOSEST_HIT closest_hit<COUNT>
#endif

// camera.h ray_color(), with the recursion written as a loop.
// [decision] Recursion needs a call stack per thread; a loop needs only the three values below,
// which fit in registers. What one turn hands to the next:
//     o, d        the current ray
//     throughput  the product of the attenuations so far (starts at 1,1,1)
//     bounce      how many times the ray has bounced
// The four returns of the original map to: sky -> return throughput * sky colour;
// absorbed -> return black; depth used up -> the loop ends, return black;
// the recursive call -> the last three lines of the loop body.
// The original multiplies a1*(a2*(...*sky)); this multiplies ((a1*a2)*...)*sky. The values agree
// except possibly in the last binary digit.
template <bool COUNT>
RT_FN V3 ray_color(const Sphere* scene, int n, V3 o, V3 d, int max_depth, uint64_t& rng, uint32_t* cnt) {
    V3 throughput = v3(1, 1, 1);
    int bounce = 0;
    while (bounce < max_depth) {
        real t;
        int k = RT_CLOSEST_HIT(scene, n, o, d, t, cnt);

        if (k < 0) {                                   // nothing hit: sky
            V3 unit_direction = unit_vector(d);
            real a = (real)0.5 * (unit_direction.y + (real)1.0);
            V3 sky = ((real)1.0 - a) * v3(1.0, 1.0, 1.0) + a * v3(0.5, 0.7, 1.0);
            if (COUNT) cnt[C_SKY]++;
            return throughput * sky;
        }
        if (COUNT) cnt[C_HITS]++;

        // sphere::hit(), the part that fills hit_record
        V3 p = o + t * d;
        V3 outward_normal = (p - v3(scene[k].cx, scene[k].cy, scene[k].cz)) / scene[k].radius;
        bool front_face = dot(d, outward_normal) < 0;
        V3 normal = front_face ? outward_normal : -outward_normal;

        // material.h scatter(), chosen by the material kind
        V3 attenuation, scattered;
        if (scene[k].mat == MAT_LAMBERTIAN) {
            scattered = normal + random_unit_vector<COUNT>(rng, cnt);
            if (rt_fabs(scattered.x) < (real)1e-8 && rt_fabs(scattered.y) < (real)1e-8 && rt_fabs(scattered.z) < (real)1e-8)
                scattered = normal;
            attenuation = v3(scene[k].ar, scene[k].ag, scene[k].ab);
            if (COUNT) cnt[C_LAMB]++;
        } else if (scene[k].mat == MAT_METAL) {
            V3 reflected = reflect(d, normal);
            V3 fuzzed = scene[k].fuzz * random_unit_vector<COUNT>(rng, cnt);
            scattered = unit_vector(reflected) + fuzzed;
            attenuation = v3(scene[k].ar, scene[k].ag, scene[k].ab);
            if (COUNT) cnt[C_METAL]++;
            if (!(dot(scattered, normal) > 0))
                return v3(0, 0, 0);                    // absorbed
        } else {
            attenuation = v3(1.0, 1.0, 1.0);
            real ri = front_face ? ((real)1.0 / scene[k].ior) : scene[k].ior;
            V3 unit_direction = unit_vector(d);
            real cos_theta = rt_fmin(dot(-unit_direction, normal), (real)1.0);
            real sin_theta = rt_sqrt((real)1.0 - cos_theta * cos_theta);
            bool cannot_refract = ri * sin_theta > (real)1.0;
            bool do_reflect = cannot_refract;
            if (!do_reflect) {                         // Schlick's approximation
                real r0 = (1 - ri) / (1 + ri);
                r0 = r0 * r0;
                real reflectance = r0 + (1 - r0) * rt_pow((1 - cos_theta), (real)5);
                do_reflect = reflectance > random_real(rng);
            }
            if (do_reflect) { scattered = reflect(unit_direction, normal);     if (COUNT) cnt[C_DIEL_REFLECT]++; }
            else            { scattered = refract(unit_direction, normal, ri); if (COUNT) cnt[C_DIEL_REFRACT]++; }
        }

        throughput = throughput * attenuation;         // what the next turn needs
        o = p;
        d = scattered;
        bounce += 1;
    }
    return v3(0, 0, 0);                                // depth used up
}

// camera.h get_ray(): one camera ray through a random point of pixel (i, j).
template <bool COUNT>
RT_FN void get_ray(const Camera& cam, int i, int j, uint64_t& rng, V3& o, V3& d, uint32_t* cnt) {
    // sample_square(): vec3(random - 0.5, random - 0.5, 0), arguments evaluated last to first
    real oy = random_real(rng) - (real)0.5;
    real ox = random_real(rng) - (real)0.5;
    V3 pixel_sample = cam.pixel00_loc + ((i + ox) * cam.pixel_delta_u) + ((j + oy) * cam.pixel_delta_v);

    o = cam.center;
    if (!(cam.defocus_angle <= 0)) {                   // defocus_disk_sample()
        real px, py;
        while (true) {
            py = random_real(rng, -1, 1);
            px = random_real(rng, -1, 1);
            if (COUNT) cnt[C_DISK_TRIES]++;
            if (px * px + py * py + (real)0 * (real)0 < 1) break;
        }
        o = cam.center + (px * cam.defocus_disk_u) + (py * cam.defocus_disk_v);
    }
    d = pixel_sample - o;
    if (COUNT) cnt[C_SAMPLES]++;
}

// camera.h render(), the body of the two pixel loops: everything one pixel needs.
// [decision] One thread does one pixel and loops over that pixel's samples itself, so the sum
// below is a local variable and no two threads ever write the same location.
template <bool COUNT>
RT_FN V3 render_pixel(const Sphere* scene, int n, const Camera& cam, int idx, uint32_t* cnt) {
    int i = idx % cam.image_width;
    int j = idx / cam.image_width;
    uint64_t rng = pixel_seed(cam.seed, i, j, cam.image_width);
    V3 pixel_color = v3(0, 0, 0);
    for (int sample = 0; sample < cam.samples_per_pixel; sample++) {
        V3 o, d;
        get_ray<COUNT>(cam, i, j, rng, o, d, cnt);
        pixel_color = pixel_color + ray_color<COUNT>(scene, n, o, d, cam.max_depth, rng, cnt);
    }
    return cam.pixel_samples_scale * pixel_color;
}

#endif
