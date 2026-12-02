import torch
from models.flow_matching import compute_ot_cfm


def test_output_shapes():

    B, M, T = 4, 80, 128

    x0 = torch.randn(B, M, T)
    x1 = torch.randn_like(x0)
    t = torch.rand(B)

    xt, u = compute_ot_cfm(x0, x1, t)

    # Check the output dimensions
    assert xt.shape == x0.shape
    assert u.shape == x0.shape

def test_initial_state():

    B, M, T = 4, 80, 128

    x0 = torch.randn(B, M, T)
    x1 = torch.randn_like(x0)

    # Set the flow matching time to zero
    t = torch.zeros(B)
    

    xt, u = compute_ot_cfm(x0, x1, t)

    # Check that the trajectory starts from the initial noise
    assert torch.allclose(xt , x0)

def test_final_state():

    B, M, T = 4, 80, 128
    sigma_min = 1e-4

    x0 = torch.randn(B, M, T)
    x1 = torch.randn_like(x0)

    # Set the flow matching time to one
    t = torch.ones(B)
    xt, u = compute_ot_cfm(x0, x1, t, sigma_min)

    # Compute the expected final state
    expected = x1 + sigma_min * x0

    # Check the final state
    assert torch.allclose(xt, expected, atol=1e-6)

def test_target_velocity():

    B, M, T = 4, 80, 128
    sigma_min = 1e-4

    x0 = torch.randn(B, M, T)
    x1 = torch.randn_like(x0)
    t = torch.rand(B)

    xt, u = compute_ot_cfm(x0, x1, t, sigma_min)

    # Compute the expected target velocity
    expected = x1 - ( 1 - sigma_min) * x0

    # Check the target velocity
    assert torch.allclose(u, expected)

def test_zero_sigma():

    B, M, T = 4, 80, 128

    x0 = torch.full((B, M, T), 2.)
    x1 = torch.full((B, M, T), 10.)

    sigma_min = 0.
    t = torch.full((B,), 0.5)

    xt, u = compute_ot_cfm(x0, x1, t, sigma_min)

    # Reshape t for broadcasting
    t = t.reshape(B, 1, 1)

    # Compute the expected intermediate state
    expected_xt = (1 - t) * x0 + t * x1

    # Compute the expected target velocity
    expected_u = x1 - x0

    # Check both outputs
    assert torch.allclose(xt, expected_xt)
    assert torch.allclose(u, expected_u)