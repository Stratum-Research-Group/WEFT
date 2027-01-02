import torch
import torch.nn as nn

from weft.converter import convert_model_to_weft
from weft.e8_polytope import IncoherentE8Linear, quantize_linear_e8_incoherent
from weft.format import WeftModelContainer


def test_e8_incoherent_container_roundtrip(tmp_path):
    torch.manual_seed(42)
    W = torch.randn(16, 32)
    b = torch.randn(16)
    layer = quantize_linear_e8_incoherent(W, bias=b, seed=7)

    c = WeftModelContainer()
    c.add_incoherent_e8_linear("proj", layer)
    out_file = tmp_path / "incoherent.weft"
    c.save(str(out_file))

    loaded = WeftModelContainer.load(str(out_file))
    restored = loaded.get_e8_linear("proj")
    assert isinstance(restored, IncoherentE8Linear)

    x = torch.randn(4, 32)
    torch.testing.assert_close(layer(x), restored(x), atol=5e-3, rtol=5e-3)


def test_convert_model_e8_incoherent(tmp_path):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 8))
    out_file = tmp_path / "model_incoherent.weft"
    convert_model_to_weft(model.state_dict(), {"arch": "test"}, str(out_file), quant_mode="e8_incoherent")

    loaded = WeftModelContainer.load(str(out_file))
    assert "0" in loaded.e8_layers
    assert loaded.e8_layers["0"].get("kind") == "e8_incoherent"
    restored = loaded.get_e8_linear("0")
    assert isinstance(restored, IncoherentE8Linear)


def test_e8_incoherent_pack_int4_roundtrip(tmp_path):
    torch.manual_seed(12)
    W = torch.randn(8, 32)
    b = torch.randn(8)
    layer = quantize_linear_e8_incoherent(W, bias=b, pack_int4=True, seed=5)
    c = WeftModelContainer()
    c.add_incoherent_e8_linear("p4", layer, pack_int4=True)
    out_file = tmp_path / "incoh_p4.weft"
    c.save(str(out_file))
    loaded = WeftModelContainer.load(str(out_file))
    assert loaded.e8_layers["p4"].get("packed_int4") is True
    restored = loaded.get_e8_linear("p4")
    x = torch.randn(2, 32)
    torch.testing.assert_close(layer(x), restored(x), atol=5e-3, rtol=5e-3)


def test_convert_model_pack_int4_e2e(tmp_path):
    torch.manual_seed(3)
    model = nn.Sequential(nn.Linear(48, 16))
    for mode in ("e8_incoherent", "leech24"):
        out_file = tmp_path / f"{mode}_p4.weft"
        convert_model_to_weft(model.state_dict(), {"arch": "test"}, str(out_file), quant_mode=mode, pack_int4=True)
        loaded = WeftModelContainer.load(str(out_file))
        assert loaded.e8_layers["0"].get("packed_int4") is True
