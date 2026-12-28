import torch
import triton
from einops import einsum
import triton.language as tl

def flash_attention_pytorch(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    BLOCK_Q: int = 16,
    BLOCK_K: int = 16,
    is_causal: bool = False
):
    B, N, d = Q.shape

    output = torch.empty_like(Q)
    L = torch.empty((B, N), device=Q.device, dtype=torch.float32)

    scale = d ** -0.5

    for q_start in range(0, N, BLOCK_Q):
        q = Q[:, q_start:q_start + BLOCK_Q, :].float()
        block_q = q.shape[1]
        q_offset = q_start + torch.arange(0, block_q, device=Q.device)

        m = torch.full((B, block_q), -float("inf"), device=Q.device)
        l = torch.zeros((B, block_q), device=Q.device)
        acc = torch.zeros((B, block_q, d), device=Q.device)

        for k_start in range(0, K.shape[1], BLOCK_K):
            k = K[:, k_start:k_start + BLOCK_K, :].float()
            v = V[:, k_start:k_start + BLOCK_K, :].float()
            block_k = k.shape[1]
            k_offset = k_start + torch.arange(0, block_k, device=Q.device)

            S = einsum(q, k, "b q d, b k d -> b q k") * scale

            if is_causal:
                causal_mask = q_offset[:, None] < k_offset[None, :]
                S = S.masked_fill(causal_mask[None, :, :], -float("inf"))

            m_new = torch.maximum(m, S.max(dim=-1).values)
            alpha = torch.exp(m - m_new)

            P = torch.exp(S - m_new[:, :, None])

            l = alpha * l + P.sum(dim=-1)
            acc = alpha[:,:,None] * acc + einsum(P, v, "b q k, b k d -> b q d")

            m = m_new

        output[:, q_start:q_start + block_q, :] = (acc / l[:, :, None]).to(output.dtype)

        L[:, q_start:q_start + block_q] = m + torch.log(l)

    return output, L

@torch.compile
def flash_attention_pytorch_backward(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    O: torch.Tensor,
    dO: torch.Tensor,
    L: torch.Tensor,
    is_causal: bool = False
):
    dtype = Q.dtype
    scale = Q.shape[-1] ** -0.5
    D = torch.sum(dO.float() * O.float(), dim=-1, keepdim=True)  # (B, N_query, 1), fp32
    S = (Q @ K.transpose(-1, -2)).float() * scale  # (B, N_query, N_key), fp32
    if is_causal:
        causal_mask = (
            torch.arange(Q.shape[1], device=Q.device)[:, None]
            < torch.arange(K.shape[1], device=K.device)[None, :]
        )
        S = S.masked_fill(causal_mask[None, :, :], -float("inf"))
    P = torch.exp(S - L[:, :, None])  # (B, N_query, N_key), fp32
    grad_V = P.to(dtype).transpose(-1, -2) @ dO  # (B, N_key, d), dtype
    grad_P = (dO @ V.transpose(-1, -2)).float()  # (B, N_query, N_key), fp32
    grad_S = P * (grad_P - D)                    # (B, N_query, N_key), fp32
    grad_S_cast = grad_S.to(dtype)
    grad_Q = (grad_S_cast @ K) * scale                  # (B, N_query, d), dtype
    grad_K = (grad_S_cast.transpose(-1, -2) @ Q) * scale  # (B, N_key, d), dtype

    return grad_Q, grad_K, grad_V


class FlashAttentionPyTorch(torch.autograd.Function):

    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):
        output, L = flash_attention_pytorch(Q, K, V, is_causal=is_causal)

        ctx.save_for_backward(L, Q, K, V, output)
        ctx.is_causal = is_causal

        return output

    @staticmethod
    def backward(ctx, grad_output):
        L, Q, K, V, output = ctx.saved_tensors
        is_causal = ctx.is_causal
        grad_Q, grad_K, grad_V = flash_attention_pytorch_backforward(Q, K, V, output, grad_output, L, is_causal=is_causal)
        return grad_Q, grad_K, grad_V, None

@triton.jit
def flash_forward_kernel(
    Q_ptr, K_ptr, V_ptr,
    O_ptr, L_ptr,
    Q_stride_b, Q_stride_n, Q_stride_d,
    K_stride_b, K_stride_n, K_stride_d,
    V_stride_b, V_stride_n, V_stride_d,
    O_stride_b, O_stride_n, O_stride_d,
    L_stride_b, L_stride_n,
    N_QUERIES, N_KEYS,
    scale,
    D: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    pid_q = tl.program_id(0)
    pid_b = tl.program_id(1)

    # Q: (N_QUERIES, D)
    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + pid_b * Q_stride_b,
        shape=(N_QUERIES, D),
        strides=(Q_stride_n, Q_stride_d),
        offsets=(pid_q * BLOCK_Q, 0),
        block_shape=(BLOCK_Q, D),
        order=(1, 0),
    )

    # K、V: (N_KEYS, D)
    K_block_ptr = tl.make_block_ptr(
        K_ptr + pid_b * K_stride_b,
        shape=(N_KEYS, D),
        strides=(K_stride_n, K_stride_d),
        offsets=(0, 0),
        block_shape=(BLOCK_K, D),
        order=(1, 0),
    )
    V_block_ptr = tl.make_block_ptr(
        V_ptr + pid_b * V_stride_b,
        shape=(N_KEYS, D),
        strides=(V_stride_n, V_stride_d),
        offsets=(0, 0),
        block_shape=(BLOCK_K, D),
        order=(1, 0),
    )
    # O:    (N_QUERIES, D)
    O_block_ptr = tl.make_block_ptr(
        O_ptr + pid_b * O_stride_b,
        shape=(N_QUERIES, D),
        strides=(O_stride_n, O_stride_d),
        offsets=(pid_q * BLOCK_Q, 0),
        block_shape=(BLOCK_Q, D),
        order=(1, 0),
    )
    # L:    (N_QUERIES,)
    L_block_ptr = tl.make_block_ptr(
        L_ptr + pid_b * L_stride_b,
        shape=(N_QUERIES,),
        strides=(L_stride_n,),
        offsets=(pid_q * BLOCK_Q,),
        block_shape=(BLOCK_Q,),
        order=(0,),
    )

    Q_tile = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")
    q_offsets = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    m = tl.full((BLOCK_Q,), -float("inf"), tl.float32)
    l = tl.zeros((BLOCK_Q,), tl.float32)
    acc = tl.zeros((BLOCK_Q, D), tl.float32)

    for k_start in range(0, N_KEYS, BLOCK_K):
        K_tile = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
        V_tile = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")
        k_offsets = k_start + tl.arange(0, BLOCK_K)

        S = tl.dot(
            Q_tile,
            tl.trans(K_tile),
            input_precision="tf32x3",
            ) * scale

        if IS_CAUSAL:
            causal_mask = q_offsets[:, None] >= k_offsets[None, :]
        else:
            causal_mask = True
        S = tl.where(
            causal_mask & (k_offsets[None, :] < N_KEYS),
            S,
            -1e6,
        )


        m_new = tl.maximum(m, tl.max(S, axis=-1))
        alpha = tl.exp(m - m_new)
        P = tl.exp(S - m_new[:, None])
        l = l * alpha + tl.sum(P, axis=-1)

        # 先缩放旧 acc，再累加 P @ V
        acc = tl.dot(
            P.to(V_tile.dtype),
            V_tile,
            acc=alpha[:, None] * acc,
            input_precision="tf32x3",
        )
        m = m_new

        K_block_ptr = K_block_ptr.advance((BLOCK_K, 0))
        V_block_ptr = V_block_ptr.advance((BLOCK_K, 0))

    output = acc / l[:, None]
    output_type = O_block_ptr.type.element_ty
    output = output.to(output_type)
    tl.store(O_block_ptr, output, boundary_check=(0, 1))
    L = m + tl.log(l)
    tl.store(L_block_ptr, L, boundary_check=(0,))

class FlashAttentionTriton(torch.autograd.Function):
    
    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):
        B, N, D = Q.shape
        O = torch.empty_like(Q)
        L = torch.empty((B, N), device=Q.device, dtype=torch.float32)

        BLOCK_Q = 16
        BLOCK_K = 16
        scale = D ** -0.5

        grid = (triton.cdiv(N, BLOCK_Q), B)
        flash_forward_kernel[grid](
            Q, K, V,
            O, L,
            Q.stride(0), Q.stride(1), Q.stride(2),
            K.stride(0), K.stride(1), K.stride(2),
            V.stride(0), V.stride(1), V.stride(2),
            O.stride(0), O.stride(1), O.stride(2),
            L.stride(0), L.stride(1),
            N, K.shape[1],
            scale,
            D=D,
            BLOCK_Q=BLOCK_Q,
            BLOCK_K=BLOCK_K,
            IS_CAUSAL=is_causal,
        )

        ctx.save_for_backward(L, Q, K, V, O)
        ctx.is_causal = is_causal

        return O