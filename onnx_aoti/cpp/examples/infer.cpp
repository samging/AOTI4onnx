// Runs a .pt2 package once on a sine wave and prints its output.
// Usage: infer model.pt2 [shape]     the shape is 1,3,8,8 (tests/artifacts/small_net.pt2) unless given
#include "aoti_ffi.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

static int failed(const char* what) {
    char message[4096];
    aoti_last_error(message, sizeof message);
    std::fprintf(stderr, "%s failed: %s\n", what, message);
    return 1;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: infer model.pt2 [shape]\n");
        return 2;
    }
    std::vector<int64_t> shape;
    std::stringstream sizes(argc > 2 ? argv[2] : "1,3,8,8");
    size_t count = 1;
    for (std::string size; std::getline(sizes, size, ',');) {
        shape.push_back(std::stoll(size));
        count *= static_cast<size_t>(shape.back());
    }
    std::vector<float> input(count);
    for (size_t i = 0; i < count; i++) input[i] = std::sin(static_cast<float>(i) * 0.01f);

    AotiModel* model = aoti_load(argv[1], 1);
    if (model == nullptr) return failed("load");
    AotiOutput out;
    if (aoti_run_view(model, input.data(), input.size(), shape.data(), shape.size(), &out) != 0) {
        aoti_free(model);
        return failed("inference");
    }
    std::printf("shape");
    for (size_t i = 0; i < out.shape_len; i++) std::printf(" %lld", static_cast<long long>(out.shape_ptr[i]));
    std::printf("\nvalues");
    for (size_t i = 0; i < out.data_len; i++) std::printf(" %g", out.data_ptr[i]);
    std::printf("\n");
    aoti_result_free(out.raw_handle);
    aoti_free(model);
    return 0;
}
