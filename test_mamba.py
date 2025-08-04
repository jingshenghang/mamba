import torch
from torch_npu.contrib import transfer_to_npu
from mamba_ssm import Mamba2

batch, length, dim = 2, 64, 64
x = torch.randn(batch, length, dim).to("npu")
model = Mamba2(
    # This module uses roughly 3 * expand * d_model^2 parameters
    d_model=dim, # Model dimension d_model
    d_state=16,  # SSM state expansion factor
    d_conv=4,    # Local convolution width
    expand=2,    # Block expansion factor
).to("npu")


y = model(x)
print(y)
assert y.shape == x.shape
