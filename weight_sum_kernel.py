import torch
import triton
import triton.language as tl


# @triton.jit
# def weighted_sum_kernel(
#     x_ptr,
#     weight_ptr,
#     output_ptr,
#     x_stride_m,
#     x_stride_k,
#     weight_stride_k,
#     output_stride_m,
#     M,
#     K,
#     BLOCK_M: tl.constexpr,
#     BLOCK_K: tl.constexpr,
# ):
#     pid_m = tl.program_id(0)

#     offset_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
#     offset_k = tl.arange(0, BLOCK_K)

#     weight_ptrs = weight_ptr + offset_k * weight_stride_k
#     x_ptrs = x_ptr + offset_m[:, None] * x_stride_m + offset_k[None, :] * x_stride_k

#     # 每个 Program 累加 BLOCK_M 个输出
#     acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

#     for k in range(0, K, BLOCK_K):

#         row = tl.load(x_ptrs, mask=(offset_m[:, None] < M) & (offset_k[None, :] + k < K), other=0.0)
#         weight = tl.load(weight_ptrs, mask=(offset_k + k < K), other=0.0)

#         acc += tl.sum(row * weight[None, :], axis=-1)

#         x_ptrs += BLOCK_K * x_stride_k
#         weight_ptrs += BLOCK_K * weight_stride_k

#     output_ptrs = output_ptr + offset_m * output_stride_m
#     tl.store(output_ptrs, acc, mask=(offset_m < M))

@triton.jit
def weighted_sum_fwd(
    x_ptr,
    weight_ptr,
    output_ptr,
    x_stride_m,
    x_stride_k,
    weight_stride_k,
    output_stride_m,
    M,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)

    x_block_ptr = tl.make_block_ptr(
        x_ptr,
        shape=(M, K),
        strides=(x_stride_m, x_stride_k),
        offsets=(pid_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, BLOCK_K),
        order=(1, 0),
    )

    weight_block_ptr = tl.make_block_ptr(
        weight_ptr,
        shape=(K,),
        strides=(weight_stride_k,),
        offsets=(0,),
        block_shape=(BLOCK_K,),
        order=(0,),
    )

    output_block_ptr = tl.make_block_ptr(
        output_ptr,
        shape=(M,),
        strides=(output_stride_m,),
        offsets=(pid_m * BLOCK_M,),
        block_shape=(BLOCK_M,),
        order=(0,),
    )

    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

    for _ in range(0, K, BLOCK_K):
        row = tl.load(x_block_ptr, boundary_check=(0, 1), padding_option="zero")

        weight = tl.load(weight_block_ptr, boundary_check=(0,), padding_option="zero")

        acc += tl.sum(row * weight[None, :], axis=1)

        x_block_ptr = x_block_ptr.advance((0, BLOCK_K))
        weight_block_ptr = weight_block_ptr.advance((BLOCK_K,))

    tl.store(output_block_ptr, acc, boundary_check=(0,))

@triton.jit
def weighted_sum_backward_kernel(
    x_ptr,
    weight_ptr,
    grad_output_ptr,
    grad_x_ptr,
    partial_grad_weight_ptr,
    x_stride_m,x_stride_k,
    weight_stride_k,
    grad_output_stride_m,
    grad_x_stride_m,grad_x_stride_k,
    partial_grad_weight_stride_m,partial_grad_weight_stride_k,
    M,K,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)

    x_block_ptr = tl.make_block_ptr(
        x_ptr,
        shape=(M, K),
        strides=(x_stride_m, x_stride_k),
        offsets=(pid_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, BLOCK_K),
        order=(1, 0),
    )

    weight_block_ptr = tl.make_block_ptr(
        weight_ptr,
        shape=(K,),
        strides=(weight_stride_k,),
        offsets=(0,),
        block_shape=(BLOCK_K,),
        order=(0,),
    )

    grad_output_block_ptr = tl.make_block_ptr(
        grad_output_ptr,
        shape=(M,),
        strides=(grad_output_stride_m,),
        offsets=(pid_m * BLOCK_M,),
        block_shape=(BLOCK_M,),
        order=(0,),
    )

    grad_x_block_ptr = tl.make_block_ptr(
        grad_x_ptr,
        shape=(M, K),
        strides=(grad_x_stride_m, grad_x_stride_k),
        offsets=(pid_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, BLOCK_K),
        order=(1, 0),
    )

    num_m_tiles = tl.num_programs(0)

    partial_grad_weight_block_ptr = tl.make_block_ptr(
        partial_grad_weight_ptr,
        shape=(num_m_tiles, K),
        strides=(partial_grad_weight_stride_m,partial_grad_weight_stride_k,),
        offsets=(pid_m, 0),
        block_shape=(1, BLOCK_K),
        order=(1, 0),
    )

    grad_output = tl.load(grad_output_block_ptr, boundary_check=(0,), padding_option="zero")

    for k in range(0, K, BLOCK_K):
        x = tl.load(x_block_ptr, boundary_check=(0, 1),padding_option="zero")
        weight = tl.load(weight_block_ptr, boundary_check=(0,), padding_option="zero")

        grad_x = grad_output[:, None] * weight[None, :]
        partial_grad_weight = tl.sum(grad_output[:, None] * x, axis=0, keep_dims=True)

        tl.store(grad_x_block_ptr, grad_x,boundary_check=(0, 1))
        tl.store(partial_grad_weight_block_ptr, partial_grad_weight, boundary_check=(1,))

        x_block_ptr = x_block_ptr.advance((0, BLOCK_K))
        weight_block_ptr = weight_block_ptr.advance((BLOCK_K,))
        grad_x_block_ptr = grad_x_block_ptr.advance((0, BLOCK_K))
        partial_grad_weight_block_ptr = partial_grad_weight_block_ptr.advance((0, BLOCK_K))

class WeightedSumFunc(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor):
        assert x.is_cuda and weight.is_cuda
        assert x.device == weight.device
        assert x.ndim == 2 and weight.ndim == 1
        assert x.shape[1] == weight.shape[0]
        assert x.dtype == weight.dtype == torch.float32

        M, K = x.shape

        BLOCK_M = 16
        BLOCK_K = 16

        output = torch.empty((M,),device=x.device,dtype=x.dtype)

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

        ctx.save_for_backward(x, weight)
        ctx.BLOCK_M = BLOCK_M
        ctx.BLOCK_K = BLOCK_K

        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, weight = ctx.saved_tensors

        M, K = x.shape
        BLOCK_M = ctx.BLOCK_M
        BLOCK_K = ctx.BLOCK_K

        num_m_tiles = triton.cdiv(M, BLOCK_M)

        grad_x = torch.empty_like(x)

        partial_grad_weight = torch.empty(
            (num_m_tiles, K),
            device=x.device,
            dtype=x.dtype,
        )

        grid = (num_m_tiles,)

        weighted_sum_backward_kernel[grid](
            x,
            weight,
            grad_output,
            grad_x,
            partial_grad_weight,
            x.stride(0),
            x.stride(1),
            weight.stride(0),
            grad_output.stride(0),
            grad_x.stride(0),
            grad_x.stride(1),
            partial_grad_weight.stride(0),
            partial_grad_weight.stride(1),
            M,
            K,
            BLOCK_M,
            BLOCK_K,
        )

        grad_weight = partial_grad_weight.sum(dim=0)

        return grad_x, grad_weight


weighted_sum = WeightedSumFunc.apply