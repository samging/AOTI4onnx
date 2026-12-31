"""libaoti_ffi, the C++ library on LibTorch, called through its C ABI: answers against PyTorch, threads and lifetime, errors.

Build the library first (onnx_aoti/build.sh); without it these tests are skipped. AOTI_FFI_LIB names another one.
"""
import ctypes as C
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from onnx_aoti import compiling_for_this_python  # noqa: E402

BUILD = Path(__file__).resolve().parent.parent / "cpp" / "build"
LIBRARY = next((p for p in (Path(os.environ.get("AOTI_FFI_LIB", "")), BUILD / "libaoti_ffi.dylib", BUILD / "libaoti_ffi.so")
                if p.is_file()), None)
pytestmark = pytest.mark.skipif(LIBRARY is None, reason="libaoti_ffi isn't built: run onnx_aoti/build.sh")


class Output(C.Structure):
    _fields_ = [("data", C.POINTER(C.c_float)), ("data_len", C.c_size_t),
                ("shape", C.POINTER(C.c_int64)), ("shape_len", C.c_size_t), ("raw", C.c_void_p)]


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv, self.fc = nn.Conv2d(3, 4, 3, padding=1), nn.Linear(4 * 8 * 8, 10)

    def forward(self, x):
        return self.fc(self.conv(x).relu().flatten(1))


class Transposed(nn.Module):
    def forward(self, x):
        return (x + 1).transpose(1, 3)


class Same(nn.Module):
    def forward(self, x):
        return x


class Two(nn.Module):
    def forward(self, x):
        return x + 1, x * 2


class Whole(nn.Module):
    def forward(self, x):
        return x.argmax(1)


X = torch.randn(1, 3, 8, 8, generator=torch.Generator().manual_seed(0))


@pytest.fixture(scope="module")
def lib():
    lib = C.CDLL(str(LIBRARY))
    floats, sizes = C.POINTER(C.c_float), C.POINTER(C.c_int64)
    lib.aoti_load.argtypes, lib.aoti_load.restype = [C.c_char_p, C.c_size_t], C.c_void_p
    lib.aoti_free.argtypes, lib.aoti_free.restype = [C.c_void_p], None
    lib.aoti_run_into.argtypes = [C.c_void_p, floats, C.c_size_t, sizes, C.c_size_t, floats, C.c_size_t]
    lib.aoti_run_view.argtypes = [C.c_void_p, floats, C.c_size_t, sizes, C.c_size_t, C.POINTER(Output)]
    lib.aoti_result_free.argtypes, lib.aoti_result_free.restype = [C.c_void_p], None
    lib.aoti_last_error.argtypes, lib.aoti_last_error.restype = [C.c_char_p, C.c_size_t], C.c_size_t
    return lib


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    folder, made = tmp_path_factory.mktemp("packages"), {}

    def of(module):
        if module not in made:
            torch.manual_seed(0)
            net = module().eval()
            path = str(folder / f"{module.__name__}.pt2")
            with torch.no_grad(), compiling_for_this_python():
                torch._inductor.aoti_compile_and_package(torch.export.export(net, (X,)), package_path=path)
                made[module] = path.encode(), net(X)
        return made[module]
    return of


@pytest.fixture
def load(lib):
    models = []

    def of(path, runners=1):
        model = lib.aoti_load(path, runners)
        assert model, error(lib)
        models.append(model)
        return model
    yield of
    for model in models:
        lib.aoti_free(model)


def error(lib):
    text = C.create_string_buffer(4096)
    lib.aoti_last_error(text, len(text))
    return text.value.decode()


def given(x):
    data = (C.c_float * x.numel())(*x.flatten().tolist())
    return data, x.numel(), (C.c_int64 * x.dim())(*x.shape), x.dim()


def view(lib, model, x):
    out, arguments = Output(), given(x)
    assert lib.aoti_run_view(model, *arguments, C.byref(out)) == 0, error(lib)
    C.memset(arguments[0], 0, C.sizeof(arguments[0]))  # the output is its own: the caller's input may go before it
    answer = torch.tensor(out.data[:out.data_len]).reshape(out.shape[:out.shape_len])
    lib.aoti_result_free(out.raw)
    return answer


@pytest.mark.parametrize("module", [Net, Transposed, Same])
def test_view_answers_as_pytorch(lib, load, package, module):
    path, expected = package(module)
    torch.testing.assert_close(view(lib, load(path), X), expected, atol=1e-5, rtol=1e-5)


def test_run_into_the_callers_memory(lib, load, package):
    path, expected = package(Net)
    out = (C.c_float * 10)()
    assert lib.aoti_run_into(load(path), *given(X), out, 10) == 0, error(lib)
    torch.testing.assert_close(torch.tensor(list(out)).reshape(1, 10), expected, atol=1e-5, rtol=1e-5)


def test_threads_share_a_model(lib, load, package):
    path, expected = package(Net)
    model = load(path, 4)
    with ThreadPoolExecutor(8) as pool:  # more than there are runners: the others wait
        for answer in pool.map(lambda _: view(lib, model, X), range(200)):
            torch.testing.assert_close(answer, expected, atol=1e-5, rtol=1e-5)


def test_a_view_outlives_its_model(lib, package):
    path, expected = package(Net)
    model, out = lib.aoti_load(path, 1), Output()
    assert lib.aoti_run_view(model, *given(X), C.byref(out)) == 0, error(lib)
    lib.aoti_free(model)
    torch.testing.assert_close(torch.tensor(out.data[:10]).reshape(1, 10), expected, atol=1e-5, rtol=1e-5)
    lib.aoti_result_free(out.raw)


def test_a_package_that_does_not_load(lib, package, tmp_path):
    broken = tmp_path / "broken.pt2"
    broken.write_text("not a package")
    for path in (str(tmp_path / "none.pt2").encode(), str(broken).encode()):
        assert lib.aoti_load(path, 1) is None
        assert error(lib)
    assert lib.aoti_load(None, 1) is None and error(lib) == "null path"
    assert lib.aoti_load(package(Net)[0], 0) is None and "num_runners" in error(lib)


def test_wrong_arguments(lib, load, package):
    model = load(package(Net)[0])
    data, count, shape, ndim = given(X)
    out = (C.c_float * 10)()
    for arguments, message in [
        ((None, data, count, shape, ndim, out, 10), "null model"),
        ((model, None, count, shape, ndim, out, 10), "null input"),
        ((model, data, count, None, ndim, out, 10), "null shape"),
        ((model, data, count, shape, ndim, None, 10), "null output"),
        ((model, data, count, shape, 0, out, 10), "shape is empty"),
        ((model, data, count - 1, shape, ndim, out, 10), "input has 191 elements, shape implies 192"),
        ((model, data, count, (C.c_int64 * 4)(1, 3, -8, 8), ndim, out, 10), "dimension -8 is not positive"),
        ((model, data, count, (C.c_int64 * 4)(2**62, 2**62, 8, 8), ndim, out, 10), "too large"),
        ((model, data, count, shape, ndim, out, 9), "output has 10 elements, buffer holds 9"),
    ]:
        assert lib.aoti_run_into(*arguments) == -1
        assert message in error(lib)


@pytest.mark.parametrize("module, message", [(Two, "returned 2 outputs"), (Whole, "only float32 outputs")])
def test_outputs_it_does_not_support(lib, load, package, module, message):
    assert lib.aoti_run_view(load(package(module)[0]), *given(X), C.byref(Output())) == -1
    assert message in error(lib)
