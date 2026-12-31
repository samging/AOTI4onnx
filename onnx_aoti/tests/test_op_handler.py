import sys
import warnings
from pathlib import Path

import numpy as np
import onnx
import onnx.helper as oh
import onnx.numpy_helper as nh
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from onnx_aoti import AOTIModule, compile_onnx_to_pt2  # noqa: E402
from onnx_op_handler import (  # noqa: E402
    CUSTOM_CONVERTERS,
    ONNXConversionError,
    convert_checked,
    register_converter,
)

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)


def make_model(nodes, inputs, outputs, initializers=(), domains=None, opset=21):
    graph = oh.make_graph(
        nodes,
        "g",
        [oh.make_tensor_value_info(n, onnx.TensorProto.FLOAT, s) for n, s in inputs],
        [onnx.ValueInfoProto(name=o) for o in outputs],
        initializer=list(initializers),
    )
    opsets = [oh.make_opsetid("", opset)] + [oh.make_opsetid(d, 1) for d in (domains or [])]
    model = oh.make_model(graph, opset_imports=opsets)
    model.ir_version = 10
    return onnx.shape_inference.infer_shapes(model)


def test_unknown_ops_reported_together():
    model = make_model(
        [
            oh.make_node("FooOp", ["x"], ["a"], name="foo"),
            oh.make_node("BarOp", ["a"], ["y"], name="bar"),
        ],
        inputs=[("x", [2, 3])],
        outputs=["y"],
    )
    try:
        convert_checked(model)
    except ONNXConversionError as e:
        nodes = sorted(p.node for p in e.problems)
        assert nodes == ["bar", "foo"], nodes
        assert all(p.level == "error" for p in e.problems)
    else:
        raise AssertionError("expected ONNXConversionError")
    print("[ok] unknown ops are reported together")


def test_custom_domain_rejected():
    model = make_model(
        [oh.make_node("Gelu", ["x"], ["y"], name="mse", domain="com.microsoft")],
        inputs=[("x", [2, 3])],
        outputs=["y"],
        domains=["com.microsoft"],
    )
    try:
        convert_checked(model)
    except ONNXConversionError as e:
        assert any("custom domain" in p.message for p in e.problems), e.problems
    else:
        raise AssertionError("expected ONNXConversionError")
    print("[ok] custom domain op is rejected")


def test_registered_converter_is_used():
    register_converter("FooOp", lambda node, c, opset: (lambda x, *_: x * 2))
    try:
        model = make_model(
            [oh.make_node("FooOp", ["x"], ["y"], name="foo")],
            inputs=[("x", [2, 3])],
            outputs=["y"],
        )
        torch_model = convert_checked(model)
        x = torch.randn(2, 3)
        with torch.no_grad():
            out = torch_model(x)
        assert torch.allclose(out, x * 2), "custom converter output mismatch"
    finally:
        CUSTOM_CONVERTERS.pop("FooOp", None)
    print("[ok] registered converter is used")


def test_constant_gather_exports():
    # A ViT's CLS token is a Gather with a constant scalar index: traced as data, it stopped torch.export
    for indices, axis in ((0, 1), (-1, 2), ([2, 0], 1), ([[0, -1]], 2)):
        model = make_model(
            [oh.make_node("Gather", ["x", "i"], ["y"], name="gather", axis=axis)],
            inputs=[("x", [1, 4, 6])],
            outputs=["y"],
            initializers=[nh.from_array(np.array(indices, np.int64), "i")],
        )
        x = torch.randn(1, 4, 6)
        exported = torch.export.export(convert_checked(model).eval(), (x,))
        want = ort.InferenceSession(model.SerializeToString()).run(None, {"x": x.numpy()})[0]
        got = exported.module()(x).numpy()
        assert got.shape == want.shape and np.array_equal(got, want), (indices, axis, got.shape, want.shape)
    print("[ok] a Gather with constant indices exports")


def check_exports(model, *inputs):
    """The converted model exports, and gives what ONNX Runtime gives."""
    exported = torch.export.export(convert_checked(model).eval(), tuple(torch.from_numpy(x) for x in inputs))
    names = [i.name for i in model.graph.input]
    want = ort.InferenceSession(model.SerializeToString()).run(None, dict(zip(names, inputs)))
    got = exported.module()(*(torch.from_numpy(x) for x in inputs))
    got = [got] if isinstance(got, torch.Tensor) else list(got)
    assert len(got) == len(want)
    for a, b in zip(got, want):
        assert a.shape == b.shape and np.allclose(a.detach().numpy(), b, atol=1e-5), (a.shape, b.shape)


def test_pad_with_attributes():
    # Before opset 11, pads and value are attributes
    for mode, value in (("constant", 0.0), ("constant", 2.5), ("reflect", 0.0), ("edge", 0.0)):
        node = oh.make_node("Pad", ["x"], ["y"], name="pad", mode=mode, pads=[0, 0, 0, 1, 0, 0, 1, 2], value=value)
        model = make_model([node], inputs=[("x", [1, 2, 5, 5])], outputs=["y"], initializers=[], opset=9)
        check_exports(model, np.random.rand(1, 2, 5, 5).astype(np.float32))
    # -inf before a MaxPool, as TensorFlow's "same" padding comes: no infinity is left in the program
    nodes = [
        oh.make_node("Pad", ["x"], ["p"], name="pad", pads=[0, 0, 0, 0, 0, 0, 1, 1], value=float("-inf")),
        oh.make_node("MaxPool", ["p"], ["y"], name="pool", kernel_shape=[2, 2], strides=[2, 2]),
    ]
    model = make_model(nodes, inputs=[("x", [1, 2, 5, 5])], outputs=["y"], opset=9)
    x = -np.random.rand(1, 2, 5, 5).astype(np.float32)
    check_exports(model, x)
    exported = torch.export.export(convert_checked(model).eval(), (torch.from_numpy(x),))
    assert "inf" not in str(exported.graph)
    print("[ok] a Pad of opset 9 exports")


def test_resize_nearest_by_any_scale():
    x = np.random.rand(1, 2, 7, 10).astype(np.float32)
    for scale in (0.25, 0.5, 1.5, 0.7):
        for coord in ("asymmetric", "half_pixel", "pytorch_half_pixel"):
            for rounding in ("floor", "ceil", "round_prefer_floor", "round_prefer_ceil"):
                node = oh.make_node("Resize", ["x", "", "s"], ["y"], name="resize", mode="nearest", coordinate_transformation_mode=coord, nearest_mode=rounding)
                scales = nh.from_array(np.array([1, 1, scale, scale], np.float32), "s")
                check_exports(make_model([node], inputs=[("x", [1, 2, 7, 10])], outputs=["y"], initializers=[scales], opset=13), x)
    print("[ok] a nearest Resize by any scale exports")


def test_matmul_with_constants():
    # onnx2pytorch reads any constant operand as the 2-D weight of a Linear
    r = lambda *shape: np.random.rand(*shape).astype(np.float32)
    for x, w, left in (
        ((1, 3, 4), r(4, 5), False),
        ((1, 3, 4), r(4), False),
        ((1, 2, 3, 4), r(1, 2, 4, 5), False),
        ((1, 4, 3), r(5, 4), True),
        ((1, 4, 4), r(4, 4), True),
        ((1, 2, 4, 3), r(1, 2, 5, 4), True),
    ):
        node = oh.make_node("MatMul", ["w", "x"] if left else ["x", "w"], ["y"], name="matmul")
        model = make_model([node], inputs=[("x", list(x))], outputs=["y"], initializers=[nh.from_array(w, "w")])
        check_exports(model, r(*x))
    print("[ok] a MatMul with a constant on either side exports")


def test_split_and_tile_export():
    # Their sizes, read as data, left the next Conv or Concat without a known shape
    x = np.random.rand(1, 6, 2).astype(np.float32)
    split = oh.make_node("Split", ["x", "s"], ["a", "b"], name="split", axis=1)
    model = make_model([split], inputs=[("x", [1, 6, 2])], outputs=["a", "b"], initializers=[nh.from_array(np.array([2, 4], np.int64), "s")])
    check_exports(model, x)
    equal = oh.make_node("Split", ["x"], ["a", "b", "c"], name="split", axis=1)
    model = make_model([equal], inputs=[("x", [1, 6, 2])], outputs=["a", "b", "c"], initializers=[], opset=13)
    check_exports(model, x)
    tile = oh.make_node("Tile", ["x", "t"], ["y"], name="tile")
    model = make_model([tile], inputs=[("x", [1, 6, 2])], outputs=["y"], initializers=[nh.from_array(np.array([1, 1, 4], np.int64), "t")])
    check_exports(model, x)
    print("[ok] a Split and a Tile with constant sizes export")


def test_data_dependent_warning():
    model = make_model(
        [oh.make_node("NonZero", ["x"], ["y"], name="nz")],
        inputs=[("x", [2, 3])],
        outputs=["y"],
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        convert_checked(model)
    messages = [str(w.message) for w in caught]
    assert any("NonZero" in m and "depends on the input values" in m for m in messages), messages
    print("[ok] data-dependent op emits a warning")


def _same_as_onnxruntime(nodes, feeds, outputs, initializers=(), tolerance=1e-5):
    """The converted graph, exported, gives what ONNX Runtime gives"""
    model = make_model(nodes, [(n, list(v.shape)) for n, v in feeds.items()], outputs, initializers, domains=["com.microsoft"])
    for given, value in zip(model.graph.input, feeds.values()):
        given.type.tensor_type.elem_type = oh.np_dtype_to_tensor_dtype(value.dtype)
    for out in model.graph.output:
        out.type.tensor_type.elem_type = onnx.TensorProto.FLOAT
    expected = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, feeds)
    given = tuple(torch.from_numpy(v) for v in feeds.values())
    exported = torch.export.export(convert_checked(model), given)
    got = exported.module()(*given)
    for name, a, b in zip(outputs, got if isinstance(got, (tuple, list)) else [got], expected):
        assert a.shape == b.shape, (name, a.shape, b.shape)
        assert np.allclose(a.numpy(), b, atol=tolerance), (name, float(np.abs(a.numpy() - b).max()))


def _tables(size, length=32):
    angles = np.outer(np.arange(length), 1.0 / 10000 ** (np.arange(0, size, 2) / size))
    return [nh.from_array(f(angles).astype(np.float32), n) for f, n in ((np.cos, "cos"), (np.sin, "sin"))]


def test_rms_norms_of_onnxruntime():
    rng = np.random.default_rng(1)
    x, skip = (rng.standard_normal((2, 5, 16)).astype(np.float32) for _ in range(2))
    scale = nh.from_array(rng.standard_normal(16).astype(np.float32), "scale")
    _same_as_onnxruntime([oh.make_node("SimplifiedLayerNormalization", ["x", "scale"], ["y"], axis=-1, epsilon=1e-6, stash_type=1)], {"x": x}, ["y"], [scale])
    _same_as_onnxruntime(
        [oh.make_node("SkipSimplifiedLayerNormalization", ["x", "skip", "scale"], ["y", "", "", "sum"], domain="com.microsoft", epsilon=1e-6)],
        {"x": x, "skip": skip}, ["y", "sum"], [scale])
    print("[ok] ONNX Runtime's RMS norms match it")


def test_rotary_embedding_of_onnxruntime():
    rng = np.random.default_rng(2)
    side, split = rng.standard_normal((2, 6, 32)).astype(np.float32), rng.standard_normal((2, 4, 6, 8)).astype(np.float32)
    each, first = np.stack([np.arange(6), np.arange(3, 9)]), np.array([4])
    for x in (side, split):
        for positions in (each, first):
            for interleaved in (0, 1):
                _same_as_onnxruntime([oh.make_node("RotaryEmbedding", ["x", "at", "cos", "sin"], ["y"], domain="com.microsoft", interleaved=interleaved)],
                                     {"x": x, "at": positions}, ["y"], _tables(8))
    print("[ok] ONNX Runtime's RotaryEmbedding matches it")


def test_group_query_attention_of_onnxruntime():
    rng = np.random.default_rng(3)
    size = 6

    def check(past=0, bias=False, heads=4, kept=2, **attributes):
        feeds = {"q": rng.standard_normal((1, size, heads * 16)).astype(np.float32)}
        feeds.update({n: rng.standard_normal((1, size, kept * 16)).astype(np.float32) for n in ("k", "v")})
        if past:
            feeds.update({n: rng.standard_normal((1, kept, past, 16)).astype(np.float32) for n in ("pk", "pv")})
        if bias:
            feeds["bias"] = rng.standard_normal((1, 1, size, past + size)).astype(np.float32)
        kept_size = [nh.from_array(np.array([past + size - 1], np.int32), "len"), nh.from_array(np.array(past + size, np.int32), "total")]
        turned = attributes.get("do_rotary")
        inputs = ["q", "k", "v", *(("pk", "pv") if past else ("", "")), "len", "total", *(("cos", "sin") if turned else ("", "")), "", "bias" if bias else ""]
        _same_as_onnxruntime([oh.make_node("GroupQueryAttention", inputs, ["y", "nk", "nv"], domain="com.microsoft", num_heads=heads, kv_num_heads=kept, **attributes)],
                             feeds, ["y", "nk", "nv"], kept_size + (_tables(16) if turned else []))

    check()
    check(kept=4, scale=0.125)
    check(kept=1, do_rotary=1)
    check(do_rotary=1, rotary_interleaved=1)
    check(local_window_size=3)
    check(local_window_size=64)
    check(bias=True, local_window_size=2, do_rotary=1)
    check(past=4)
    check(past=4, bias=True, local_window_size=5, do_rotary=1)
    print("[ok] ONNX Runtime's GroupQueryAttention matches it")


def test_group_query_attention_refuses_what_it_does_not_do():
    q = np.zeros((1, 2, 8), np.float32)
    model = make_model([oh.make_node("GroupQueryAttention", ["q", "q", "q", "", "", "len", "total"], ["y"], name="gqa", domain="com.microsoft",
                                     num_heads=1, kv_num_heads=1, softcap=30.0)],
                       [("q", list(q.shape))], ["y"],
                       [nh.from_array(np.array([1], np.int32), "len"), nh.from_array(np.array(2, np.int32), "total")], domains=["com.microsoft"])
    try:
        convert_checked(model)
    except ONNXConversionError as e:
        assert "softcap=30.0" in str(e), e
    else:
        raise AssertionError("expected ONNXConversionError")
    print("[ok] an attribute that isn't converted is refused")


def test_aoti_end_to_end():
    # Reshape, Slice, ReduceMean, Unsqueeze: all need constant-folding to export.
    shape_c = nh.from_array(np.array([2, 12], np.int64), "shape")
    starts = nh.from_array(np.array([0], np.int64), "starts")
    ends = nh.from_array(np.array([1], np.int64), "ends")
    axes0 = nh.from_array(np.array([0], np.int64), "axes0")
    axes1 = nh.from_array(np.array([1], np.int64), "axes1")
    model = make_model(
        [
            oh.make_node("Reshape", ["x", "shape"], ["r"], name="reshape"),
            oh.make_node("Slice", ["r", "starts", "ends", "axes0"], ["s"], name="slice"),
            oh.make_node("ReduceMean", ["s", "axes1"], ["m"], name="mean", keepdims=0),
            oh.make_node("Unsqueeze", ["m", "axes0"], ["y"], name="unsqueeze"),
        ],
        inputs=[("x", [1, 4, 6])],
        outputs=["y"],
        initializers=[shape_c, starts, ends, axes0, axes1],
    )
    onnx_path = ARTIFACTS / "handler_net.onnx"
    pt2_path = ARTIFACTS / "handler_net.pt2"
    onnx.save(model, str(onnx_path))

    x = np.random.default_rng(0).standard_normal((1, 4, 6)).astype(np.float32)
    ref = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]

    compile_onnx_to_pt2(onnx_path, pt2_path, input_shape=[1, 4, 6])
    out = AOTIModule(pt2_path)(torch.from_numpy(x)).numpy()

    assert out.shape == ref.shape, (out.shape, ref.shape)
    assert np.allclose(out, ref, atol=1e-5), float(np.abs(out - ref).max())
    print("[ok] AOTI compile + run matches onnxruntime")


if __name__ == "__main__":
    test_unknown_ops_reported_together()
    test_custom_domain_rejected()
    test_registered_converter_is_used()
    test_constant_gather_exports()
    test_pad_with_attributes()
    test_resize_nearest_by_any_scale()
    test_matmul_with_constants()
    test_split_and_tile_export()
    test_data_dependent_warning()
    test_rms_norms_of_onnxruntime()
    test_rotary_embedding_of_onnxruntime()
    test_group_query_attention_of_onnxruntime()
    test_group_query_attention_refuses_what_it_does_not_do()
    test_aoti_end_to_end()
