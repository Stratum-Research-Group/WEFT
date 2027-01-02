import torch
import torch.nn as nn

from weft.calibration import capture_linear_activation_stats, refit_row_scales_closed_form
from weft.converter import factorize_linear_layer


def test_riemannian_calibration_beats_unweighted_on_anisotropic_activations():
    torch.manual_seed(123)
    m, n = 64, 128

    class TwoBlockNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(n, n, bias=False)
            self.fc2 = nn.Linear(n, m, bias=False)

        def forward(self, x):
            return self.fc2(torch.relu(self.fc1(x)))

    model = TwoBlockNet()
    # Anisotropic activations: 12 active high-variance channels + weak background
    calib_batches = []
    for _ in range(8):
        x = torch.randn(32, n) * 0.05
        x[:, :12] *= 35.0
        calib_batches.append(x)

    stats = capture_linear_activation_stats(model, calib_batches)
    assert "fc1" in stats and "fc2" in stats
    h_diag = stats["fc1"]["hessian_diag"]
    X_fc1 = stats["fc1"]["activations"]
    assert h_diag[:12].mean() > 20.0 * h_diag[12:].mean()

    W = model.fc1.weight.data
    unweighted = factorize_linear_layer(W, base_rank=32, adaptive_rank=False, num_paths=1, itq_iterations=8)
    riemannian = factorize_linear_layer(
        W, base_rank=32, adaptive_rank=False, num_paths=1, itq_iterations=8, hessian_diag=h_diag
    )
    riemannian = refit_row_scales_closed_form(riemannian, W, X_fc1, layer_name="fc1")

    y_ref = X_fc1 @ W.t()
    err_unw = (torch.norm(unweighted(X_fc1) - y_ref) / torch.norm(y_ref)).item()
    err_rie = (torch.norm(riemannian(X_fc1) - y_ref) / torch.norm(y_ref)).item()

    assert err_rie < err_unw, f"Riemannian calibrated error ({err_rie:.4f}) should be < unweighted ({err_unw:.4f})"
