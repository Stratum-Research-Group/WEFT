import pytest
import torch
import torch.nn as nn

from weft.converter import convert_model_to_weft
from weft.format import WeftModelContainer


@pytest.mark.parametrize("quant_mode", ["e8_incoherent", "leech24"])
def test_container_load_polytope_modes_inference(tmp_path, quant_mode):
    torch.manual_seed(7)
    model = nn.Sequential(nn.Linear(48, 24), nn.ReLU(), nn.Linear(24, 8))
    out_file = tmp_path / f"model_{quant_mode}.weft"
    convert_model_to_weft(model.state_dict(), {"arch": "test"}, str(out_file), quant_mode=quant_mode)

    loaded = WeftModelContainer.load(str(out_file))
    l0 = loaded.get_e8_linear("0")
    l2 = loaded.get_e8_linear("2")
    x = torch.randn(2, 48)
    y = l2(torch.relu(l0(x)))
    assert y.shape == (2, 8)
    assert torch.isfinite(y).all()
