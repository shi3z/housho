#!/usr/bin/env python3
"""CPU prototype of the chunkwise gated delta rule used by the recurrent layers.

Sequential rule (src/native/qwen38_ref.cpp), one head, state S (d x d), per token t:
    S <- g_t S;  u_t = b_t (v_t - S^T k_t);  S <- S + k_t u_t^T;  o_t = S^T q_t / sqrt(d)
i.e. S_t = g_t (I - b_t k_t k_t^T) S_{t-1} + b_t k_t v_t^T.  It is not a cumulative sum: u_t depends on the state.

Chunk form for tokens 1..C from S_0, with G_t = prod_{i<=t} g_i and R[t,i] = G_t / G_i:
    (I + B * strict_lower(R * (K K^T))) U = B (V - diag(G) K S_0)          (unit lower triangular solve)
    O = (diag(G) Q S_0 + lower_incl_diag(R * (Q K^T)) U) / sqrt(d)
    S_C = G_C S_0 + K^T diag(R[C,:]) U
Everything except the C x C triangular solve is a matrix product. This script checks the algebra against the
sequential rule in float32 and reports the error, including with the state stored as float16 between chunks.
Synthetic inputs only (unit-norm q and k as in the model); it says nothing about speed."""
import sys
import numpy as np

def sequential(S, K, Q, V, g, b, store16=False):
    d = S.shape[0]
    O = np.zeros_like(V)
    S = S.copy()
    for t in range(K.shape[0]):
        S *= g[t]
        u = b[t] * (V[t] - S.T @ K[t])
        S += np.outer(K[t], u)
        O[t] = S.T @ Q[t] / np.float32(np.sqrt(d))
        if store16: S = S.astype(np.float16).astype(np.float32)
    return S, O

def chunk(S0, K, Q, V, g, b):
    C, d = K.shape
    logG = np.cumsum(np.log(g.astype(np.float64)))
    G = np.exp(logG).astype(np.float32)
    R = np.exp(logG[:, None] - logG[None, :]).astype(np.float32)     # G_t / G_i, used for i <= t only
    KS = K @ S0                                                       # rows: S0^T k_t
    A = np.tril(R * (K @ K.T), -1)
    rhs = b[:, None] * (V - G[:, None] * KS)
    U = np.zeros_like(V)
    for t in range(C):                                                # forward substitution, C x C
        U[t] = rhs[t] - b[t] * (A[t, :t] @ U[:t])
    O = (G[:, None] * (Q @ S0) + np.tril(R * (Q @ K.T)) @ U) / np.float32(np.sqrt(d))
    S = G[-1] * S0 + K.T @ (R[-1][:, None] * U)
    return S, O

def main():
    rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
    d, T = 128, 2048
    f = np.float32
    K = rng.standard_normal((T, d)).astype(f); K /= np.linalg.norm(K, axis=1, keepdims=True)
    Q = rng.standard_normal((T, d)).astype(f); Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    V = rng.standard_normal((T, d)).astype(f)
    g = np.exp(-rng.uniform(0.0, 0.15, T)).astype(f)
    b = rng.uniform(0.05, 0.95, T).astype(f)
    S_ref, O_ref = sequential(np.zeros((d, d), f), K, Q, V, g, b)
    S16, O16 = sequential(np.zeros((d, d), f), K, Q, V, g, b, store16=True)
    sn, on = np.abs(S_ref).max(), np.abs(O_ref).max()
    print(f"d {d}, tokens {T}, max|S| {sn:.3f}, max|o| {on:.3f}")
    print(f"sequential, f16 state every token : state max err {np.abs(S16 - S_ref).max():.3e}  output max err {np.abs(O16 - O_ref).max():.3e}")
    for C in (16, 32, 64, 128):
        for store16 in (False, True):
            S = np.zeros((d, d), f); Os = []
            for t0 in range(0, T, C):
                S, O = chunk(S, K[t0:t0 + C], Q[t0:t0 + C], V[t0:t0 + C], g[t0:t0 + C], b[t0:t0 + C])
                if store16: S = S.astype(np.float16).astype(f)
                Os.append(O)
            O = np.concatenate(Os)
            print(f"chunk {C:4d}, state {'f16 per chunk' if store16 else 'f32          '}: state max err {np.abs(S - S_ref).max():.3e}"
                  f"  output max err {np.abs(O - O_ref).max():.3e}  rel {np.abs(O - O_ref).max() / on:.2e}")

if __name__ == "__main__":
    main()
