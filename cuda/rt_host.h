#ifndef RT_HOST_H
#define RT_HOST_H
//==============================================================================================
// CPU-side helpers shared by rt_cuda.cu and rt_core_cpu.cc: build the scene and the camera
// exactly as ../serial/main.cc and camera.h do, write the image, and turn event counts into a
// floating-point operation count.
//==============================================================================================

#include "rt_core.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

// rtweekend.h random_double(), the std::rand() form used while the scene is built.
inline double scene_random() { return std::rand() / (RAND_MAX + 1.0); }
inline double scene_random(double min, double max) { return min + (max - min) * scene_random(); }

// main.cc scene construction. The random numbers are drawn in the order g++ draws them in the
// original (constructor arguments are evaluated last to first), so the scene is the same
// 487 spheres. rt_core_cpu prints objects= so this can be checked.
// [50 worlds] RT_WORLD=w seeds std::rand() with w before the scene is drawn, so every program
// given the same w builds the same world. Unset gives the original 487-sphere scene; so does w = 1,
// because the C standard makes an unseeded rand() behave as srand(1).
inline const char* world_name() { const char* w = std::getenv("RT_WORLD"); return w ? w : "1"; }

inline std::vector<Sphere> build_scene() {
    if (const char* w = std::getenv("RT_WORLD")) std::srand(unsigned(std::strtoul(w, nullptr, 10)));
    std::vector<Sphere> s;
    auto add = [&](double cx, double cy, double cz, double r, int mat,
                   double ar, double ag, double ab, double fuzz, double ior) {
        Sphere q;
        q.cx = cx; q.cy = cy; q.cz = cz; q.radius = std::fmax(0.0, r);
        q.ar = ar; q.ag = ag; q.ab = ab; q.fuzz = fuzz; q.ior = ior; q.mat = mat; q.pad = 0;
        s.push_back(q);
    };
    add(0, -1000, 0, 1000, MAT_LAMBERTIAN, 0.5, 0.5, 0.5, 0, 0);

    for (int a = -11; a < 11; a++) {
        for (int b = -11; b < 11; b++) {
            double choose_mat = scene_random();
            double cz = b + 0.9 * scene_random();      // point3 center(x, 0.2, z): z drawn first
            double cx = a + 0.9 * scene_random();
            double dx = cx - 4, dy = 0.2 - 0.2, dz = cz - 0;
            if (std::sqrt(dx * dx + dy * dy + dz * dz) > 0.9) {
                if (choose_mat < 0.8) {                 // diffuse: color::random() * color::random()
                    double q[6];
                    for (int k = 0; k < 6; k++) q[k] = scene_random();
                    // each color::random() fills z, y, x in that order; the product is per component
                    add(cx, 0.2, cz, 0.2, MAT_LAMBERTIAN, q[2] * q[5], q[1] * q[4], q[0] * q[3], 0, 0);
                } else if (choose_mat < 0.95) {         // metal
                    double az = scene_random(0.5, 1), ay = scene_random(0.5, 1), ax = scene_random(0.5, 1);
                    double fuzz = scene_random(0, 0.5);
                    add(cx, 0.2, cz, 0.2, MAT_METAL, ax, ay, az, fuzz < 1 ? fuzz : 1, 0);
                } else {                                // glass
                    add(cx, 0.2, cz, 0.2, MAT_DIELECTRIC, 0, 0, 0, 0, 1.5);
                }
            }
        }
    }
    add(0, 1, 0, 1.0, MAT_DIELECTRIC, 0, 0, 0, 0, 1.5);
    add(-4, 1, 0, 1.0, MAT_LAMBERTIAN, 0.4, 0.2, 0.1, 0, 0);
    add(4, 1, 0, 1.0, MAT_METAL, 0.7, 0.6, 0.5, 0.0, 0);
    return s;
}

// [comparison] Camera preset. Default: the v4.0.2 main.cc camera below. RT_CAMERA=allen: the
// camera of Roger Allen's CUDA port (allen_port/main.cu), so the two programs render the same view:
//   image 3:2 (1200 x 800), vfov 30, same lookfrom / lookat / vup / focus distance 10,
//   lens radius 0.05 (Allen: aperture 0.1 / 2). v4 expresses the lens as an angle:
//   radius = focus_dist * tan(angle / 2), so angle = 2 * atan(0.05 / 10) = 0.5730 degrees.
// Only the camera changes; the scene stays our 487 spheres.
inline bool camera_is_allen() {
    const char* e = std::getenv("RT_CAMERA");
    return e && e[0] == 'a' && e[1] == 'l' && e[2] == 'l' && e[3] == 'e' && e[4] == 'n' && e[5] == 0;
}
inline const char* camera_name() { return camera_is_allen() ? "allen" : "v4"; }

// main.cc camera settings and camera.h initialize().
inline Camera build_camera(int image_width, int samples_per_pixel, int max_depth, uint64_t seed) {
    const double pi = 3.1415926535897932385;
    const bool allen = camera_is_allen();
    const double aspect_ratio  = allen ? 1200.0 / 800.0 : 16.0 / 9.0;
    const double vfov          = allen ? 30 : 20;
    const double defocus_angle = allen ? 2 * std::atan(0.05 / 10.0) * 180.0 / pi : 0.6;
    const double focus_dist    = 10.0;
    const V3 lookfrom = v3(13, 2, 3), lookat = v3(0, 0, 0), vup = v3(0, 1, 0);

    Camera c;
    c.image_width = image_width;
    c.image_height = int(image_width / aspect_ratio);
    c.image_height = (c.image_height < 1) ? 1 : c.image_height;
    c.samples_per_pixel = samples_per_pixel;
    c.max_depth = max_depth;
    c.pixel_samples_scale = 1.0 / samples_per_pixel;
    c.defocus_angle = defocus_angle;
    c.seed = seed;
    c.center = lookfrom;

    double theta = vfov * pi / 180.0;
    double h = std::tan(theta / 2);
    double viewport_height = 2 * h * focus_dist;
    double viewport_width = viewport_height * (double(image_width) / c.image_height);

    V3 w = unit_vector(lookfrom - lookat);
    V3 u = unit_vector(cross(vup, w));
    V3 v = cross(w, u);

    V3 viewport_u = viewport_width * u;
    V3 viewport_v = viewport_height * -v;
    c.pixel_delta_u = viewport_u / image_width;
    c.pixel_delta_v = viewport_v / c.image_height;

    V3 viewport_upper_left = c.center - (focus_dist * w) - viewport_u / 2 - viewport_v / 2;
    c.pixel00_loc = viewport_upper_left + 0.5 * (c.pixel_delta_u + c.pixel_delta_v);

    double defocus_radius = focus_dist * std::tan((defocus_angle / 2) * pi / 180.0);
    c.defocus_disk_u = defocus_radius * u;
    c.defocus_disk_v = defocus_radius * v;
    return c;
}

// color.h write_color(), unchanged in meaning: gamma 2, clamp, 0..255, plain-text PPM.
inline void write_ppm(FILE* out, const Camera& cam, const real* fb) {
    std::fprintf(out, "P3\n%d %d\n255\n", cam.image_width, cam.image_height);
    std::size_t n = std::size_t(cam.image_width) * cam.image_height;
    for (std::size_t p = 0; p < n; p++) {
        int byte[3];
        for (int k = 0; k < 3; k++) {
            double x = fb[3 * p + k];
            x = (x > 0) ? std::sqrt(x) : 0;
            if (x < 0.000) x = 0.000;
            if (x > 0.999) x = 0.999;
            byte[k] = int(256 * x);
        }
        std::fprintf(out, "%d %d %d\n", byte[0], byte[1], byte[2]);
    }
    std::fflush(out);
}

// ---- floating-point operation model ----------------------------------------------------------
// Operations (+ - * / sqrt pow, each counted as 1; comparisons, negation and fabs as 0) that one
// event costs, counted by hand from rt_core.h. A random number costs 1 (the final multiply);
// a random number in a range costs 4.
//   sphere test up to the discriminant ........ 3 (oc) + 5 (a) + 5 (h) + 7 (c) + 3 = 23
//   discriminant >= 0: sqrt and first root .... 3
//   second root ............................... 2
//   hit record: p, normal, front_face ......... 6 + 7 + 5 = 18
//   one draw in random_unit_vector ............ 3 * 4 + 5 = 17, plus 5 once to normalize
//   lambertian ................................ 3 + 5, plus the draws; + 3 for the throughput
//   metal ..................................... 12 + 10 + 3 + 3 + 5 + 5, plus the draws; + 3
//   dielectric, common part ................... 1 + 10 + 5 + 3 + 1 + 9 + 1 = 30; + 3
//     then reflect 12, or refract 27
//   sky ....................................... 10 + 2 + 10 + 3 = 25
//   camera ray ................................ 4 + 14 + 12 + 3 = 33, plus 13 per disk draw; + 3 to add the sample
// Per pixel: 3 for the final scale (added by the caller).
inline double flop_model(const unsigned long long* c, unsigned long long pixels) {
    double f = 0;
    f += 23.0 * c[C_TESTS] + 3.0 * c[C_DISC] + 2.0 * c[C_ROOT2];
    f += 18.0 * c[C_HITS];
    f += 17.0 * c[C_UV_TRIES];
    f += (3 + 5 + 3) * double(c[C_LAMB]);
    f += (12 + 10 + 3 + 3 + 5 + 5 + 3) * double(c[C_METAL]);
    f += (30 + 3 + 12) * double(c[C_DIEL_REFLECT]) + (30 + 3 + 27) * double(c[C_DIEL_REFRACT]);
    f += 25.0 * c[C_SKY];
    f += (33 + 3) * double(c[C_SAMPLES]) + 13.0 * c[C_DISK_TRIES];
    f += 3.0 * pixels;
    return f;
}

inline void print_counts(const unsigned long long* c, unsigned long long pixels) {
    std::fprintf(stderr,
        "counts sphere_tests=%llu disc_nonneg=%llu second_root=%llu hits=%llu lambertian=%llu metal=%llu "
        "dielectric_reflect=%llu dielectric_refract=%llu sky=%llu unit_vector_draws=%llu disk_draws=%llu "
        "samples=%llu\n",
        c[C_TESTS], c[C_DISC], c[C_ROOT2], c[C_HITS], c[C_LAMB], c[C_METAL], c[C_DIEL_REFLECT],
        c[C_DIEL_REFRACT], c[C_SKY], c[C_UV_TRIES], c[C_DISK_TRIES], c[C_SAMPLES]);
    std::fprintf(stderr, "flops_model=%.6e ray_color_turns_per_sample=%.4f\n", flop_model(c, pixels),
                 double(c[C_HITS] + c[C_SKY]) / double(c[C_SAMPLES] ? c[C_SAMPLES] : 1));
}

#endif
