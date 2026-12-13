//==============================================================================================
// Originally written in 2016 by Peter Shirley <ptrshrl@gmail.com>
//
// To the extent possible under law, the author(s) have dedicated all copyright and related and
// neighboring rights to this software to the public domain worldwide. This software is
// distributed without any warranty.
//
// You should have received a copy (see file COPYING.txt) of the CC0 Public Domain Dedication
// along with this software. If not, see <http://creativecommons.org/publicdomain/zero/1.0/>.
//==============================================================================================

#include "rtweekend.h"

#include "camera.h"
#include "hittable.h"
#include "hittable_list.h"
#include "material.h"
#include "sphere.h"

// [openmp] Added for the command-line parameters and the report line.
#include <cstdlib>
#include <algorithm>
#include <numeric>
#include <cstdio>


// [openmp] Optional arguments: image_width samples_per_pixel max_depth seed.
// With no arguments the scene and settings are the upstream ones (1200, 10, 20) and seed 0.
int main(int argc, char* argv[]) {
    hittable_list world;

    auto ground_material = make_shared<lambertian>(color(0.5, 0.5, 0.5));
    world.add(make_shared<sphere>(point3(0,-1000,0), 1000, ground_material));

    for (int a = -11; a < 11; a++) {
        for (int b = -11; b < 11; b++) {
            auto choose_mat = random_double();
            point3 center(a + 0.9*random_double(), 0.2, b + 0.9*random_double());

            if ((center - point3(4, 0.2, 0)).length() > 0.9) {
                shared_ptr<material> sphere_material;

                if (choose_mat < 0.8) {
                    // diffuse
                    auto albedo = color::random() * color::random();
                    sphere_material = make_shared<lambertian>(albedo);
                    world.add(make_shared<sphere>(center, 0.2, sphere_material));
                } else if (choose_mat < 0.95) {
                    // metal
                    auto albedo = color::random(0.5, 1);
                    auto fuzz = random_double(0, 0.5);
                    sphere_material = make_shared<metal>(albedo, fuzz);
                    world.add(make_shared<sphere>(center, 0.2, sphere_material));
                } else {
                    // glass
                    sphere_material = make_shared<dielectric>(1.5);
                    world.add(make_shared<sphere>(center, 0.2, sphere_material));
                }
            }
        }
    }

    auto material1 = make_shared<dielectric>(1.5);
    world.add(make_shared<sphere>(point3(0, 1, 0), 1.0, material1));

    auto material2 = make_shared<lambertian>(color(0.4, 0.2, 0.1));
    world.add(make_shared<sphere>(point3(-4, 1, 0), 1.0, material2));

    auto material3 = make_shared<metal>(color(0.7, 0.6, 0.5), 0.0);
    world.add(make_shared<sphere>(point3(4, 1, 0), 1.0, material3));

    camera cam;

    cam.aspect_ratio      = 16.0 / 9.0;
    cam.image_width       = (argc > 1) ? std::atoi(argv[1]) : 1200;
    cam.samples_per_pixel = (argc > 2) ? std::atoi(argv[2]) : 10;
    cam.max_depth         = (argc > 3) ? std::atoi(argv[3]) : 20;
    cam.seed              = (argc > 4) ? std::strtoull(argv[4], nullptr, 10) : 0;

    cam.vfov     = 20;
    cam.lookfrom = point3(13,2,3);
    cam.lookat   = point3(0,0,0);
    cam.vup      = vec3(0,1,0);

    cam.defocus_angle = 0.6;
    cam.focus_dist    = 10.0;

    cam.render(world);

    // [openmp] One machine-readable report line on standard error.
    omp_sched_t kind; int chunk;
    omp_get_schedule(&kind, &chunk);
    kind = omp_sched_t(int(kind) & 0x7fffffff);   // drop the "monotonic" modifier bit, if set
    const char* kind_name = (kind == omp_sched_static) ? "static"
                          : (kind == omp_sched_dynamic) ? "dynamic"
                          : (kind == omp_sched_guided) ? "guided" : "auto";
    const auto& busy = cam.thread_seconds;
    double busy_max  = *std::max_element(busy.begin(), busy.end());
    double busy_mean = std::accumulate(busy.begin(), busy.end(), 0.0) / busy.size();

    const char* variant =
#if defined(RT_RNG_CRAND) && defined(RT_HITREC_SHARED_PTR)
        "openmp_naive";
#elif defined(RT_RNG_CRAND)
        "openmp_crand";
#elif defined(RT_HITREC_SHARED_PTR)
        "openmp_sharedptr";
#else
        "openmp";
#endif

    std::clog << "version=" << variant << " objects=" << world.objects.size()
              << " width=" << cam.image_width << " spp=" << cam.samples_per_pixel
              << " depth=" << cam.max_depth << " seed=" << cam.seed
              << " threads=" << omp_get_max_threads()
              << " schedule=" << kind_name << ',' << chunk
              << " render_seconds=" << cam.render_seconds
              << " write_seconds=" << cam.write_seconds
              << " imbalance_max_over_mean=" << (busy_mean > 0 ? busy_max / busy_mean : 0)
              << '\n';

    // [openmp] Optional per-row timing table, written when RT_ROW_TIMES names a file.
    if (const char* path = std::getenv("RT_ROW_TIMES")) {
        if (FILE* f = std::fopen(path, "w")) {
            std::fprintf(f, "row,seconds\n");
            for (std::size_t j = 0; j < cam.row_seconds.size(); j++)
                std::fprintf(f, "%zu,%.9f\n", j, cam.row_seconds[j]);
            std::fclose(f);
        }
    }
}
