from .Kernels import *

def weighted_sum(
    x: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    assert x.is_cuda and weight.is_cuda
    assert x.device == weight.device
    assert x.ndim == 2 and weight.ndim == 1
    assert x.shape[1] == weight.shape[0]
    assert x.dtype == weight.dtype == torch.float32

    M, K = x.shape

    output = torch.empty((M,), device=x.device, dtype=x.dtype)

    BLOCK_M = 16
    BLOCK_K = 16

    grid = (triton.cdiv(M, BLOCK_M),)

    weighted_sum_fwd[grid](
        x,
        weight,
        output,
        x.stride(0),
        x.stride(1),
        weight.stride(0),
        output.stride(0),
        M,
        K,
        BLOCK_M,
        BLOCK_K,
    )

    return output