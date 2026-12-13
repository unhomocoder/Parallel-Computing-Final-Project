// Compares two P3 (plain text) PPM images of the same size.
// Prints: identical (yes/no), mean absolute difference per channel value (0-255 scale),
// root mean square difference, peak signal-to-noise ratio in dB, largest single difference,
// and the mean brightness of each image.
//
// usage: ppm_compare a.ppm b.ppm
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static bool read_ppm(const char* path, int& w, int& h, std::vector<int>& v) {
    std::ifstream in(path);
    std::string magic; int maxval;
    if (!(in >> magic >> w >> h >> maxval) || magic != "P3") return false;
    v.resize(std::size_t(w) * h * 3);
    for (auto& x : v) if (!(in >> x)) return false;
    return true;
}

int main(int argc, char* argv[]) {
    if (argc != 3) { std::cerr << "usage: ppm_compare a.ppm b.ppm\n"; return 2; }
    int wa, ha, wb, hb; std::vector<int> a, b;
    if (!read_ppm(argv[1], wa, ha, a)) { std::cerr << "cannot read " << argv[1] << '\n'; return 2; }
    if (!read_ppm(argv[2], wb, hb, b)) { std::cerr << "cannot read " << argv[2] << '\n'; return 2; }
    if (wa != wb || ha != hb) { std::cerr << "size mismatch\n"; return 2; }

    double sum_abs = 0, sum_sq = 0, mean_a = 0, mean_b = 0; int max_abs = 0;
    for (std::size_t k = 0; k < a.size(); k++) {
        int d = a[k] - b[k];
        sum_abs += std::abs(d); sum_sq += double(d) * d;
        if (std::abs(d) > max_abs) max_abs = std::abs(d);
        mean_a += a[k]; mean_b += b[k];
    }
    double n = double(a.size());
    double rmse = std::sqrt(sum_sq / n);
    double psnr = (rmse > 0) ? 20.0 * std::log10(255.0 / rmse) : INFINITY;
    std::printf("identical=%s mean_abs_diff=%.4f rmse=%.4f psnr_db=%.2f max_abs_diff=%d "
                "mean_a=%.4f mean_b=%.4f\n",
                (sum_abs == 0) ? "yes" : "no", sum_abs / n, rmse, psnr, max_abs,
                mean_a / n, mean_b / n);
    return 0;
}
