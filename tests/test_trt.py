"""Phase 5 (D-056): Conv+BN folding before the fp16 cast, and the TensorRT runtime wrapper."""

import copy

import pytest
import torch
from torch import nn

from perception.export_trt import HalfIO, fold_batchnorm
from perception.model import PillarUNet


def _randomise_bn(m: nn.Module, var_max: float = 4.0) -> nn.Module:
    g = torch.Generator().manual_seed(0)
    for b in m.modules():
        if isinstance(b, nn.BatchNorm2d):
            b.running_mean.uniform_(-1, 1, generator=g)
            b.running_var.uniform_(0.5, var_max, generator=g)
            b.weight.data.uniform_(0.5, 1.5, generator=g)
            b.bias.data.uniform_(-0.2, 0.2, generator=g)
    return m.eval()


def test_fold_removes_bn_and_keeps_fp32_output():
    torch.manual_seed(0)
    m = _randomise_bn(PillarUNet(base=8))
    x = torch.rand(2, 7, 160, 96) * 4
    with torch.no_grad():
        ref = m(x)
    folded = fold_batchnorm(m)
    assert not any(isinstance(b, nn.BatchNorm2d) for b in folded.modules())
    with torch.no_grad():
        assert torch.allclose(folded(x), ref, atol=1e-3, rtol=1e-4)


def test_large_running_var_overflows_fp16_unless_folded_first():
    """The bug we hit: running_var 1.9e5 > fp16 max 65504 -> inf -> scale 0 -> dead channels."""
    conv = nn.Conv2d(4, 4, 3, padding=1, bias=False)
    bn = nn.BatchNorm2d(4)
    with torch.no_grad():
        conv.weight.fill_(0.05)
        bn.running_var.fill_(1.9e5)
        bn.running_mean.zero_()
    seq = nn.Sequential(conv, bn).eval()
    x = torch.full((1, 4, 8, 8), 100.0)
    with torch.no_grad():
        ref = seq(x)
        assert torch.isinf(bn.running_var.half()).all()  # what a plain .half() would store
        folded = fold_batchnorm(nn.Sequential(nn.Sequential(conv, bn))).eval()
        assert not any(isinstance(b, nn.BatchNorm2d) for b in folded.modules())
        if torch.cuda.is_available():
            out = HalfIO(folded).cuda()(x.cuda()).cpu()
            assert torch.allclose(out, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_trt_module_matches_torch_fp32(tmp_path):
    trt = pytest.importorskip("tensorrt")  # noqa: F841
    from perception.export_trt import build_engine
    from perception.trt_runtime import TRTModule

    torch.manual_seed(0)
    m = fold_batchnorm(_randomise_bn(PillarUNet(base=8))).eval()
    onnx_p, eng_p = tmp_path / "m.onnx", tmp_path / "m.engine"
    torch.onnx.export(HalfIO(copy.deepcopy(m)).cuda().eval(), (torch.zeros(2, 7, 160, 96, device="cuda"),), str(onnx_p),
                      input_names=["x"], output_names=["y"], opset_version=18,
                      dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}}, dynamo=False)
    build_engine(onnx_p, eng_p, (7, 160, 96))
    rt = TRTModule(eng_p)
    x = torch.rand(3, 7, 160, 96, device="cuda") * 4
    with torch.no_grad():
        ref = m.cuda()(x)
    out = rt(x)
    assert out.shape == ref.shape and out.dtype == torch.float32
    assert ((torch.sigmoid(out) > 0.5) == (torch.sigmoid(ref) > 0.5)).float().mean() > 0.999
