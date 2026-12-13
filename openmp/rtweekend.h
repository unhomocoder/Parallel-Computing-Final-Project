#ifndef RTWEEKEND_H
#define RTWEEKEND_H
//==============================================================================================
// To the extent possible under law, the author(s) have dedicated all copyright and related and
// neighboring rights to this software to the public domain worldwide. This software is
// distributed without any warranty.
//
// You should have received a copy (see file COPYING.txt) of the CC0 Public Domain Dedication
// along with this software. If not, see <http://creativecommons.org/publicdomain/zero/1.0/>.
//==============================================================================================

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>


// C++ Std Usings

using std::make_shared;
using std::shared_ptr;


// Constants

const double infinity = std::numeric_limits<double>::infinity();
const double pi = 3.1415926535897932385;


// Utility Functions

inline double degrees_to_radians(double degrees) {
    return degrees * pi / 180.0;
}

// [openmp] Random numbers.
//
// Upstream draws every random number from std::rand(), which has one hidden state shared by the
// whole program. glibc protects that state with a lock, so many threads calling it at once wait
// for each other, and the numbers each pixel receives depend on how the threads happen to
// interleave (the image changes from run to run).
//
// Here each thread owns a small generator (splitmix64). The render loop reseeds it at the start
// of every pixel from the pixel's coordinates, so a pixel always receives the same numbers no
// matter which thread computes it or how many threads there are.
//
// Before the first reseed (that is, while main() builds the scene) the generator falls back to
// std::rand(), so the scene is the same 488 spheres the serial version builds.
//
// Compile with -DRT_RNG_CRAND to keep the upstream std::rand() everywhere (for comparison only).

struct rng_state {
    std::uint64_t s = 0;
    bool seeded = false;
};

inline rng_state& thread_rng() {
    static thread_local rng_state r;
    return r;
}

inline std::uint64_t splitmix64_mix(std::uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline void seed_thread_rng(std::uint64_t seed) {
#ifndef RT_RNG_CRAND
    auto& r = thread_rng();
    r.s = seed;
    r.seeded = true;
#else
    (void)seed;
#endif
}

inline double random_double() {
    // Returns a random real in [0,1).
#ifndef RT_RNG_CRAND
    auto& r = thread_rng();
    if (r.seeded) {
        std::uint64_t z = splitmix64_mix(r.s += 0x9e3779b97f4a7c15ULL);
        return double(z >> 11) * 0x1.0p-53;   // top 53 bits -> [0,1)
    }
#endif
    return std::rand() / (RAND_MAX + 1.0);
}

inline double random_double(double min, double max) {
    // Returns a random real in [min,max).
    return min + (max-min)*random_double();
}


// Common Headers

#include "color.h"
#include "interval.h"
#include "ray.h"
#include "vec3.h"


#endif
