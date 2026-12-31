// AOTInductor packages on the LibTorch C++ API (torch::inductor::AOTIModelPackageLoader), behind the C ABI of aoti_ffi.h.
#include "aoti_ffi.h"

#include <ATen/ATen.h>
#include <c10/util/Exception.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

using Loader = torch::inductor::AOTIModelPackageLoader;

// The caller's reference. A call takes its own, so aoti_free can't unload the model underneath it.
struct AotiModel {
    std::shared_ptr<Loader> loader;
};

namespace {

// What raw_handle points to. The tensor goes first, then the model whose code may own its memory.
struct Result {
    std::shared_ptr<Loader> loader;
    at::Tensor tensor;
};

thread_local std::string last_error;

// LibTorch 2.11 doesn't construct loaders safely side by side: the first ones of a process, made by several threads at once,
// fail ("No device information found") or crash
std::mutex loading;

// Runs f; no exception crosses the C ABI: it becomes `failed` and this thread's message
template <typename T, typename F>
T guarded(T failed, F f) {
    try {
        return f();
    } catch (const c10::Error& e) {
        last_error = e.what_without_backtrace();
    } catch (const std::exception& e) {
        last_error = e.what();
    } catch (...) {
        last_error = "unknown C++ exception";
    }
    return failed;
}

void require(bool holds, const std::string& message) {
    if (!holds) throw std::invalid_argument(message);
}

size_t element_count(const std::vector<int64_t>& shape) {
    require(!shape.empty(), "invalid shape: shape is empty");
    size_t count = 1;
    for (int64_t size : shape) {
        require(size > 0, "invalid shape: dimension " + std::to_string(size) + " is not positive");
        require(count <= static_cast<size_t>(std::numeric_limits<int64_t>::max()) / static_cast<size_t>(size),
                "invalid shape: shape is too large");
        count *= static_cast<size_t>(size);
    }
    return count;
}

// Runs the model on the caller's memory, read in place, and returns its one output: float32, row-major, on the CPU
Result run(const AotiModel* model, const float* input, size_t input_len, const int64_t* shape, size_t ndim) {
    require(model != nullptr, "null model");
    std::shared_ptr<Loader> loader = model->loader;
    require(shape != nullptr || ndim == 0, "null shape");
    const std::vector<int64_t> sizes(shape, shape + ndim);
    const size_t expected = element_count(sizes);
    require(expected == input_len,
            "input has " + std::to_string(input_len) + " elements, shape implies " + std::to_string(expected));
    require(input != nullptr, "null input");

    const at::Tensor in = at::from_blob(const_cast<float*>(input), sizes, at::kFloat);
    std::vector<at::Tensor> outputs = loader->run({in});
    require(outputs.size() == 1, "model returned " + std::to_string(outputs.size()) + " outputs, expected 1");
    require(outputs[0].scalar_type() == at::kFloat,
            std::string("only float32 outputs are supported, not ") + at::toString(outputs[0].scalar_type()));
    at::Tensor out = outputs[0].to(at::kCPU).contiguous();
    // A model that hands its input back: the output must outlive the caller's memory
    if (out.is_alias_of(in)) out = out.clone();
    return {std::move(loader), std::move(out)};
}

}  // namespace

AotiModel* aoti_load(const char* path, size_t num_runners) {
    return guarded<AotiModel*>(nullptr, [&] {
        require(path != nullptr, "null path");
        require(num_runners >= 1, "num_runners must be at least 1");
        const std::lock_guard<std::mutex> one_at_a_time(loading);
        // "model" is the name aoti_compile_and_package gives a package's only model
        auto loader = std::make_shared<Loader>(path, "model", /*run_single_threaded=*/false, num_runners);
        return new AotiModel{std::move(loader)};
    });
}

void aoti_free(AotiModel* model) { delete model; }

int32_t aoti_run_into(const AotiModel* model, const float* input, size_t input_len, const int64_t* shape, size_t ndim,
                      float* out, size_t out_len) {
    return guarded<int32_t>(-1, [&] {
        const Result result = run(model, input, input_len, shape, ndim);
        const size_t count = static_cast<size_t>(result.tensor.numel());
        require(count == out_len,
                "output has " + std::to_string(count) + " elements, buffer holds " + std::to_string(out_len));
        require(out != nullptr || count == 0, "null output");
        if (count > 0) std::memcpy(out, result.tensor.const_data_ptr<float>(), count * sizeof(float));
        return 0;
    });
}

int32_t aoti_run_view(const AotiModel* model, const float* input, size_t input_len, const int64_t* shape, size_t ndim,
                      AotiOutput* out) {
    return guarded<int32_t>(-1, [&] {
        require(out != nullptr, "null output");
        auto result = std::make_unique<Result>(run(model, input, input_len, shape, ndim));
        const at::Tensor& tensor = result->tensor;
        out->data_ptr = tensor.const_data_ptr<float>();
        out->data_len = static_cast<size_t>(tensor.numel());
        out->shape_ptr = tensor.sizes().data();
        out->shape_len = tensor.sizes().size();
        out->raw_handle = result.release();
        return 0;
    });
}

void aoti_result_free(void* raw_handle) { delete static_cast<Result*>(raw_handle); }

size_t aoti_last_error(char* buf, size_t cap) {
    if (buf != nullptr && cap > 0) {
        const size_t n = std::min(last_error.size(), cap - 1);
        std::memcpy(buf, last_error.data(), n);
        buf[n] = '\0';
    }
    return last_error.size();
}
