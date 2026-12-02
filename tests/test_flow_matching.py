import torch
from models.flow_matching import compute_ot_cfm, compute_cfm_loss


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

def test_cfm_loss_value():

    u = torch.tensor([[[2., 4., 6., 0.],
                       [1., 3., 5., 0.]]])

    u_pred = torch.tensor([[[3., 6., 5., 8.],
                            [2., 1., 5., 9.]]])

    mask = torch.tensor([[[1., 1., 1., 0.]]])

    # Compute the loss
    loss = compute_cfm_loss(u_pred, u, mask)

    # Define the expected value
    expected = torch.tensor(11.0 / 6.0)

    # Check the result
    assert torch.allclose(expected, loss)

    # Check that the loss is a scalar
    assert loss.ndim == 0

def test_cfm_loss_perfect_prediction():

    B, M, T = 4, 80, 128

    u = torch.randn(B, M, T)

    u_pred = u.clone()

    mask = torch.ones(B, 1, T)

    loss = compute_cfm_loss(u_pred, u, mask)

    expected = torch.tensor(0.0)

    assert torch.allclose(loss, expected)


def test_cfm_loss_without_padding():

    B, M, T = 4, 80, 128

    u = torch.randn(B, M, T)
    u_pred = torch.randn_like(u)

    mask = torch.ones(B, 1, T)

    # Compute our FM loss
    loss = compute_cfm_loss(u_pred, u, mask)

    # Compute the standard MSE
    expected = 1 / (B * M * T) * ((u_pred - u) ** 2).sum()

    # Compare both losses
    assert torch.allclose(loss, expected)

def test_cfm_loss_padding_invariance():

    u = torch.tensor([[[2., 4., 0., 0.]]])

    u_pred = torch.tensor([[[3., 6., 0., 0.]]])

    mask = torch.tensor([[[1., 1., 0., 0.]]])

    # Compute the initial loss
    loss1 = compute_cfm_loss(u_pred, u, mask)

    # Clone the prediction
    u_pred2 = u_pred.clone()

    # Modify only the padding values
    u_pred2[:, :, 2:] = torch.tensor([100., 200.])

    # Compute the new loss
    loss2 = compute_cfm_loss(u_pred2, u, mask)

    # Check that both losses are identical
    assert torch.allclose(loss1, loss2)

def test_cfm_loss_gradient():

    u = torch.tensor([[[0., 0., 0.]]])

    u_pred = torch.tensor([[[1., 2., 100.]]],
                          requires_grad=True)

    mask = torch.tensor([[[1., 1., 0.]]])

    # Compute the loss
    loss = compute_cfm_loss(u_pred, u, mask)

    # Compute the gradients
    loss.backward()

    # Define the expected gradients
    expected = torch.tensor([[[1., 2., 0.]]])

    # Compare the gradients
    assert torch.allclose(u_pred.grad, expected)