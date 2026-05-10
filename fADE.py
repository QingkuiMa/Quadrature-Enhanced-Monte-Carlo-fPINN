import argparse
import copy
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.special import roots_jacobi


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Time-dependent fractional diffusion PINN: "
            "space MC discretization same as 12.py + Caputo(Gauss-Jacobi) time quadrature"
        )
    )

    # setup
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dim", type=int, default=3)
    parser.add_argument("--alpha", type=float, default=1.5)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--c", type=float, default=1.0, help="diffusion coefficient for space operator")
    parser.add_argument("--T", type=float, default=1.0, help="terminal time")
    parser.add_argument("--t_min",type=float,default=1e-5,help="lower bound of sampled time to avoid singular endpoint",
    )
    parser.add_argument(
        "--problem",
        type=int,
        default=1,
        choices=[0, 1],
        help="0: smooth solution, 1: singular solution",
    )
    parser.add_argument("--problem0_affine_only",type=int,default=0,help="for problem=0, use an affine-in-x head with exact boundary/time template",)
    parser.add_argument("--use_drift", type=int, default=1, help="include v·grad u term")

    # training
    parser.add_argument("--epochs", type=int, default=100001)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--p", type=int, default=16)
    parser.add_argument("--n_f", type=int, default=100)
    parser.add_argument("--n_test", type=int, default=20000)
    parser.add_argument("--log_interval", type=int, default=200)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--ema_decay", type=float, default=0.995)
    parser.add_argument("--eval_with_ema", type=int, default=1)
    parser.add_argument("--fixed_collocation", type=int, default=0)
    parser.add_argument("--fixed_directions", type=int, default=0)

    # spatial operator quadrature (same pattern as 12.py)
    parser.add_argument("--n_mc_near", type=int, default=64)
    parser.add_argument("--n_mc_far1", type=int, default=64)
    parser.add_argument("--n_mc_far2", type=int, default=256)
    parser.add_argument("--n_jacobi", type=int, default=8)
    parser.add_argument("--n_gauss", type=int, default=10)

    # Caputo time quadrature
    parser.add_argument("--n_tau", type=int, default=8)

    # runtime
    parser.add_argument("--save_dir", type=str, default="logtime")
    parser.add_argument("--device", type=str, default='cuda:2' if torch.cuda.is_available() else 'cpu', help="e.g. cuda:0")
    parser.add_argument("--dtype", type=str, default="float64", choices=["float32", "float64"])

    # chunk controls for spatial operator
    parser.add_argument("--chunk_near", type=int, default=0)
    parser.add_argument("--chunk_far1", type=int, default=0)
    parser.add_argument("--chunk_far2", type=int, default=0)
    parser.add_argument("--max_points_forward", type=int, default=131072)
    parser.add_argument("--max_buffer_mb", type=float, default=256.0)
    parser.add_argument("--torch_compile", type=int, default=0)
    return parser.parse_args()


def choose_device(device_arg):
    if device_arg:
        return torch.device(device_arg)
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def choose_dtype(dtype_arg):
    return torch.float64 if dtype_arg == "float64" else torch.float32


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_normalize(x, dim=1, eps=1e-14):
    return x / torch.clamp(torch.norm(x, dim=dim, keepdim=True), min=eps)


def sample_ball_reference_style(n, dim, device, dtype):
    x = torch.randn(n, dim, device=device, dtype=dtype)
    x = safe_normalize(x, dim=1)
    r = torch.rand(n, 1, device=device, dtype=dtype)
    return x * r


def sample_time(n, T, t_min, device, dtype):
    if not (0.0 <= t_min < T):
        raise ValueError(f"require 0 <= t_min < T, got t_min={t_min}, T={T}")
    return t_min + torch.rand(n, 1, device=device, dtype=dtype) * (T - t_min)


def sample_hemisphere(n, dim, device, dtype):
    if dim == 1:
        return torch.ones(n, 1, device=device, dtype=dtype)
    x = torch.randn(n, dim, device=device, dtype=dtype)
    x = safe_normalize(x, dim=1)
    mask = x[:, 0] < 0
    x[mask] = -x[mask]
    return x


def fl_hemisphere_prefactor(dim, alpha):
    # Stable log-space prefactor for c_{d,alpha} * |S^{d-1}| / 2.
    log_pref = (
        math.log(alpha)
        + (alpha - 1.0) * math.log(2.0)
        + math.lgamma((dim + alpha) / 2.0)
        - math.lgamma(1.0 - alpha / 2.0)
        - math.lgamma(dim / 2.0)
    )
    if log_pref > 700.0:
        return math.inf
    if log_pref < -745.0:
        return 0.0
    return math.exp(log_pref)


def build_problem_coeffs(args):
    rng = np.random.default_rng(args.seed)
    coeffs = {}
    if args.problem == 0:
        coeffs["coeff2"] = rng.standard_normal(args.dim + 1)
    elif args.problem == 1:
        coeffs["coeff1"] = rng.standard_normal(args.dim + 1)
        coeffs["coeff2"] = rng.standard_normal(args.dim + 1)
    v = rng.standard_normal(args.dim)
    return coeffs, v


def affine_part(x, coeff):
    coeff = x.new_tensor(coeff)
    return x @ coeff[:-1] + coeff[-1]


def spatial_profile_g(x, alpha, problem, coeffs):
    """
    Spatial profile g(x), with exact solution u(x,t)=t^(1+alpha)*g(x).
    problem 0 (smooth):
      g = (1-r^2)^(1+alpha/2) * (c2_0 + sum_i c2_i x_i)
    problem 1 (singular):
      g = (1-r^2)^(alpha/2)   * (c1_0 + sum_i c1_i x_i)
        + (1-r^2)^(1+alpha/2) * (c2_0 + sum_i c2_i x_i)
    """
    r2 = torch.sum(x ** 2, dim=1)
    b = torch.relu(1.0 - r2)
    base0 = b ** (alpha / 2.0)
    base1 = b ** (1.0 + alpha / 2.0)

    if problem == 0:
        return base1 * affine_part(x, coeffs["coeff2"])
    if problem == 1:
        return base0 * affine_part(x, coeffs["coeff1"]) + base1 * affine_part(x, coeffs["coeff2"])
    raise ValueError("unsupported problem")


def exact_solution(x, t, alpha, problem, coeffs):
    beta_time = 1.0 + alpha
    t_safe = torch.clamp(t.squeeze(-1), min=1e-12)
    return (t_safe ** beta_time) * spatial_profile_g(x, alpha, problem, coeffs)


def rhs_fractional_lap_g(x, dim, alpha, problem, coeffs):
    """
    Closed-form (-Delta)^{alpha/2} g(x) for selected exact g.
    """
    r2 = torch.sum(x ** 2, dim=1)

    c1 = math.exp(
        alpha * math.log(2.0)
        + math.lgamma(alpha / 2.0 + 2.0)
        + math.lgamma((alpha + dim) / 2.0)
        - math.lgamma(dim / 2.0)
    )
    c1x = math.exp(
        alpha * math.log(2.0)
        + math.lgamma(alpha / 2.0 + 2.0)
        + math.lgamma((alpha + dim) / 2.0 + 1.0)
        - math.lgamma(dim / 2.0 + 1.0)
    )
    c0 = math.exp(
        alpha * math.log(2.0)
        + math.lgamma(alpha / 2.0 + 1.0)
        + math.lgamma((alpha + dim) / 2.0)
        - math.lgamma(dim / 2.0)
    )
    c0x = math.exp(
        alpha * math.log(2.0)
        + math.lgamma(alpha / 2.0 + 1.0)
        + math.lgamma((alpha + dim) / 2.0 + 1.0)
        - math.lgamma(dim / 2.0 + 1.0)
    )

    if problem == 0:
        coeff2 = coeffs["coeff2"]
        linear2 = affine_part(x, np.r_[coeff2[:-1], 0.0])
        const2 = coeff2[-1]
        return c1x * (1.0 - (1.0 + alpha / (dim + 2.0)) * r2) * linear2 + c1 * (
            1.0 - (1.0 + alpha / dim) * r2
        ) * const2

    if problem == 1:
        coeff1 = coeffs["coeff1"]
        coeff2 = coeffs["coeff2"]
        rhs1 = c0x * affine_part(x, np.r_[coeff1[:-1], 0.0]) + c0 * coeff1[-1]
        rhs2 = c1x * (1.0 - (1.0 + alpha / (dim + 2.0)) * r2) * affine_part(
            x, np.r_[coeff2[:-1], 0.0]
        ) + c1 * (1.0 - (1.0 + alpha / dim) * r2) * coeff2[-1]
        return rhs1 + rhs2

    raise ValueError("unsupported problem")


def directional_derivative_base_affine(x, alpha_pow, coeff, v):
    """ v · grad_x [ (1-r^2)^alpha_pow * (a·x + b) ].
    """
    a = x.new_tensor(coeff[:-1]).view(1, -1)
    b0 = x.new_tensor(coeff[-1])

    r2 = torch.sum(x ** 2, dim=1)
    one_minus_r2 = torch.clamp(1.0 - r2, min=1e-14)
    base = one_minus_r2 ** alpha_pow
    affine = torch.sum(x * a, dim=1) + b0

    a_dot_v = torch.sum(a.view(-1) * v)
    x_dot_v = torch.sum(x * v.view(1, -1), dim=1)
    dbase_v = -2.0 * alpha_pow * (one_minus_r2 ** (alpha_pow - 1.0)) * x_dot_v
    return base * a_dot_v + affine * dbase_v


def exact_directional_derivative_g(x, alpha, problem, coeffs, v):
    if problem == 0:
        return directional_derivative_base_affine(x, 1.0 + alpha / 2.0, coeffs["coeff2"], v)
    if problem == 1:
        part1 = directional_derivative_base_affine(x, alpha / 2.0, coeffs["coeff1"], v)
        part2 = directional_derivative_base_affine(x, 1.0 + alpha / 2.0, coeffs["coeff2"], v)
        return part1 + part2
    raise ValueError("unsupported problem")


def rhs_function_time(x, t, args, coeffs, v):
    """
    PDE:
      D_t^gamma u + c * (-Delta)^(alpha/2) u + v·grad u = f
    with exact u(x,t)=t^(1+alpha)*g(x).
    """
    g = spatial_profile_g(x, args.alpha, args.problem, coeffs)
    lap_g = rhs_fractional_lap_g(x, args.dim, args.alpha, args.problem, coeffs)

    # Caputo derivative for t^beta_time:
    # D_t^gamma[t^beta] = Gamma(beta+1)/Gamma(beta+1-gamma) * t^(beta-gamma).
    beta_time = 1.0 + args.alpha
    t_safe = torch.clamp(t.squeeze(-1), min=1e-12)
    caputo_coeff = math.gamma(beta_time + 1.0) / math.gamma(beta_time + 1.0 - args.gamma)
    caputo_exact = caputo_coeff * (t_safe ** (beta_time - args.gamma)) * g

    t_pow_beta = t_safe ** beta_time
    rhs = caputo_exact + args.c * t_pow_beta * lap_g
    if args.use_drift:
        rhs = rhs + t_pow_beta * exact_directional_derivative_g(x, args.alpha, args.problem, coeffs, v)
    return rhs


class PINNTime(nn.Module):
    """
    Trial solution:
      u_theta(x,t) = t^mu_time * q_theta(x,t),
      q_theta(x,t) = sum_j b(x)^{mu_j} * phi_j(x,t;theta),
      b(x)=max(1-||x||^2, 0).
    """

    def __init__(self, dim, hidden, depth, alpha, gamma, mu_time, problem, p, problem0_affine_only):
        super().__init__()
        self.dim = dim
        self.alpha = alpha
        self.gamma = gamma
        self.mu_time = mu_time
        self.problem = problem
        self.p = p
        self.problem0_affine_only = bool(problem0_affine_only)

        self.affine_w = nn.Parameter(torch.zeros(dim))
        self.affine_b = nn.Parameter(torch.zeros(1))

        self.main_net = self._build_mlp(dim + 1, hidden, depth, p)
        self.aux_net = self._build_mlp(dim + 1, hidden, depth, p) if problem == 1 else None

    @staticmethod
    def _build_mlp(in_dim, hidden, depth, out_dim):
        layers = [nn.Linear(in_dim, hidden), nn.Tanh()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(hidden, hidden), nn.Tanh()])
        layers.append(nn.Linear(hidden, out_dim))
        return nn.Sequential(*layers)

    def _mu_list(self, mu_p, x):
        if self.p == 1:
            mu = torch.tensor([self.alpha / 2.0], dtype=x.dtype, device=x.device)
        else:
            mu = torch.linspace(self.alpha / 2.0, mu_p, self.p, dtype=x.dtype, device=x.device)
        return mu.view(1, -1)

    @staticmethod
    def _compose(phi, b, mu):
        return torch.sum(phi * (b ** mu), dim=1, keepdim=True)

    def q_value(self, x, t):
        r2 = torch.sum(x ** 2, dim=1, keepdim=True)
        b = torch.relu(1.0 - r2)
        xt = torch.cat([x, t], dim=1)
        phi_main = self.main_net(xt)
        t_safe = torch.clamp(t, min=1e-12)
        # To match u_exact ~ t^(1+alpha), use q ~ t^(1+alpha-gamma), since u=t^gamma q.
        time_lift = t_safe ** (1.0 + self.alpha - self.gamma)

        if self.problem == 0:
            # Include an exact-template affine branch for the smooth manufactured solution.
            affine = torch.sum(x * self.affine_w.view(1, -1), dim=1, keepdim=True) + self.affine_b.view(1, 1)
            q_aff = time_lift * (b ** (1.0 + self.alpha / 2.0)) * affine
            if self.problem0_affine_only:
                return q_aff

            mu_main = self._mu_list(1.0 + self.alpha / 2.0, x)
            q_nn = time_lift * self._compose(phi_main, b, mu_main)
            return q_aff + q_nn

        if self.problem == 1:
            # Singular profile: same two-branch idea as problem 7 in 12.py.
            phi_aux = self.aux_net(xt)
            mu_main = self._mu_list(self.alpha / 2.0, x)
            mu_aux = self._mu_list(1.0 + self.alpha / 2.0, x)
            q_space = self._compose(phi_main, b, mu_main) + self._compose(phi_aux, b, mu_aux)
            return time_lift * q_space

        raise ValueError("unsupported problem")

    def forward(self, x, t):
        t_safe = torch.clamp(t, min=1e-12)
        return (t_safe ** self.mu_time) * self.q_value(x, t)


def jacobi_rule_space(alpha, n, device, dtype):
    nodes, weights = roots_jacobi(n, 0.0, 1.0 - alpha)
    nodes = torch.tensor((nodes + 1.0) / 2.0, dtype=dtype, device=device)
    weights = torch.tensor(weights * (0.5 ** (2.0 - alpha)), dtype=dtype, device=device)
    return nodes, weights


def legendre_rule(n, device, dtype):
    nodes, weights = np.polynomial.legendre.leggauss(n)
    nodes = torch.tensor((nodes + 1.0) / 2.0, dtype=dtype, device=device)
    weights = torch.tensor(weights / 2.0, dtype=dtype, device=device)
    return nodes, weights


def jacobi_rule_time(gamma, mu_time, n, device, dtype):
    """
    On [0,1], for weight: (1-tau)^(-gamma) * tau^(mu_time-1).
    """
    a = -gamma
    b = mu_time - 1.0
    nodes, weights = roots_jacobi(n, a, b)
    tau = (nodes + 1.0) / 2.0
    scale = 0.5 ** (a + b + 1.0)
    w = weights * scale
    return torch.tensor(tau, dtype=dtype, device=device), torch.tensor(w, dtype=dtype, device=device)


def distance_to_boundary(x, xi):
    x_dot_xi = torch.sum(x.unsqueeze(1) * xi, dim=2)
    r2 = torch.sum(x ** 2, dim=1, keepdim=True)
    return -x_dot_xi + torch.sqrt(torch.clamp(x_dot_xi ** 2 + 1.0 - r2, min=1e-14))


def auto_chunk_size(n, dim, q, max_chunk, dtype, max_points_forward, max_buffer_mb, manual_chunk):
    if manual_chunk > 0:
        return max(1, min(max_chunk, manual_chunk))

    dtype_bytes = torch.finfo(dtype).bits // 8
    by_points = max(1, max_points_forward // max(1, n * q))
    by_mem = max(
        1,
        int((max_buffer_mb * (1024 ** 2)) // max(1, n * q * dim * dtype_bytes)),
    )
    return max(1, min(max_chunk, by_points, by_mem))


def resolve_chunks(args, n, dim, dtype):
    near_chunk = auto_chunk_size(
        n=n,
        dim=dim,
        q=args.n_jacobi,
        max_chunk=args.n_mc_near,
        dtype=dtype,
        max_points_forward=args.max_points_forward,
        max_buffer_mb=args.max_buffer_mb,
        manual_chunk=args.chunk_near,
    )
    far1_chunk = auto_chunk_size(
        n=n,
        dim=dim,
        q=args.n_gauss,
        max_chunk=args.n_mc_far1,
        dtype=dtype,
        max_points_forward=args.max_points_forward,
        max_buffer_mb=args.max_buffer_mb,
        manual_chunk=args.chunk_far1,
    )
    far2_chunk = auto_chunk_size(
        n=n,
        dim=dim,
        q=1,
        max_chunk=args.n_mc_far2,
        dtype=dtype,
        max_points_forward=args.max_points_forward,
        max_buffer_mb=args.max_buffer_mb,
        manual_chunk=args.chunk_far2,
    )
    return near_chunk, far1_chunk, far2_chunk


def generalized_mc_fl_chunked_time(
    model,
    x,
    t,
    alpha,
    args,
    tau,
    w_tau,
    s,
    w_s,
    prefactor,
    chunks,
    xi_near_fixed=None,
    xi_far1_fixed=None,
    xi_far2_fixed=None,
):
    """
    Space fractional Laplacian using the same near/far split as 12.py.
    """
    device = x.device
    dtype = x.dtype
    n, dim = x.shape
    chunk_near, chunk_far1, chunk_far2 = chunks

    r_norm = torch.norm(x, dim=1, keepdim=True)
    r0 = torch.clamp(1.0 - r_norm, min=1e-12)
    u_x = model(x, t).squeeze(-1)

    tau_sq = tau ** 2
    near_sum = torch.zeros(n, device=device, dtype=dtype)
    x0 = x.unsqueeze(1).unsqueeze(2)
    r00 = r0.view(n, 1, 1, 1)
    tau0 = tau.view(1, 1, -1, 1)

    for start in range(0, args.n_mc_near, chunk_near):
        m = min(chunk_near, args.n_mc_near - start)
        if xi_near_fixed is None:
            xi = sample_hemisphere(n * m, dim, device, dtype).view(n, m, dim)
        else:
            xi = xi_near_fixed[:, start : start + m, :]
        xi0 = xi.unsqueeze(2)

        x_plus = x0 + r00 * tau0 * xi0
        t_plus = t.view(n, 1, 1, 1).expand(n, m, args.n_jacobi, 1)
        u_plus = model(x_plus.reshape(-1, dim), t_plus.reshape(-1, 1)).view(n, m, args.n_jacobi)

        x_minus = x0 - r00 * tau0 * xi0
        t_minus = t.view(n, 1, 1, 1).expand(n, m, args.n_jacobi, 1)
        u_minus = model(x_minus.reshape(-1, dim), t_minus.reshape(-1, 1)).view(n, m, args.n_jacobi)

        f_near = 2.0 * u_x.view(n, 1, 1) - u_plus - u_minus
        near_chunk = torch.sum(w_tau.view(1, 1, -1) * f_near / tau_sq.view(1, 1, -1), dim=2)
        near_sum = near_sum + torch.sum(near_chunk, dim=1)

    term_near = (r0.squeeze(-1) ** (-alpha)) * (near_sum / args.n_mc_near)

    far1_sum = torch.zeros(n, device=device, dtype=dtype)
    x1 = x.unsqueeze(1).unsqueeze(2)
    r0v = r0.view(n, 1, 1)

    for start in range(0, args.n_mc_far1, chunk_far1):
        m = min(chunk_far1, args.n_mc_far1 - start)
        if xi_far1_fixed is None:
            xi = sample_hemisphere(n * m, dim, device, dtype).view(n, m, dim)
        else:
            xi = xi_far1_fixed[:, start : start + m, :]

        d_pos = distance_to_boundary(x, xi)
        d_neg = distance_to_boundary(x, -xi)

        r_pos = r0v + (d_pos.unsqueeze(-1) - r0v) * s.view(1, 1, -1)
        r_neg = r0v + (d_neg.unsqueeze(-1) - r0v) * s.view(1, 1, -1)

        x_far_pos = x1 + r_pos.unsqueeze(-1) * xi.unsqueeze(2)
        t_far_pos = t.view(n, 1, 1, 1).expand(n, m, args.n_gauss, 1)
        u_far_pos = model(x_far_pos.reshape(-1, dim), t_far_pos.reshape(-1, 1)).view(n, m, args.n_gauss)
        q1_pos = (d_pos - r0.view(n, 1)) * torch.sum(
            w_s.view(1, 1, -1) * (u_x.view(n, 1, 1) - u_far_pos) / (r_pos ** (1.0 + alpha)),
            dim=2,
        )

        x_far_neg = x1 - r_neg.unsqueeze(-1) * xi.unsqueeze(2)
        t_far_neg = t.view(n, 1, 1, 1).expand(n, m, args.n_gauss, 1)
        u_far_neg = model(x_far_neg.reshape(-1, dim), t_far_neg.reshape(-1, 1)).view(n, m, args.n_gauss)
        q1_neg = (d_neg - r0.view(n, 1)) * torch.sum(
            w_s.view(1, 1, -1) * (u_x.view(n, 1, 1) - u_far_neg) / (r_neg ** (1.0 + alpha)),
            dim=2,
        )

        far1_sum = far1_sum + torch.sum(q1_pos + q1_neg, dim=1)

    term_far1 = far1_sum / args.n_mc_far1

    far2_sum = torch.zeros(n, device=device, dtype=dtype)
    for start in range(0, args.n_mc_far2, chunk_far2):
        m = min(chunk_far2, args.n_mc_far2 - start)
        if xi_far2_fixed is None:
            xi2 = sample_hemisphere(n * m, dim, device, dtype).view(n, m, dim)
        else:
            xi2 = xi_far2_fixed[:, start : start + m, :]
        d2_pos = distance_to_boundary(x, xi2)
        d2_neg = distance_to_boundary(x, -xi2)
        q2_pos = u_x.view(n, 1) / (alpha * d2_pos ** alpha)
        q2_neg = u_x.view(n, 1) / (alpha * d2_neg ** alpha)
        far2_sum = far2_sum + torch.sum(q2_pos + q2_neg, dim=1)

    term_far2 = far2_sum / args.n_mc_far2

    return x.new_tensor(prefactor) * (term_near + term_far1 + term_far2)


def caputo_time_derivative_gj(model, x, t, gamma, mu_time, tau_nodes, tau_weights):
    """
    D_t^gamma [ t^mu_time q(x,t) ] via Gauss-Jacobi:
      D_t^gamma [ t^mu q ]
      = t^(mu-gamma) / Gamma(1-gamma)
        * integral_0^1 (1-tau)^(-gamma) tau^(mu-1)
          [mu q(x,t tau) + t tau q_t(x,t tau)] dtau.
    """
    n = x.shape[0]
    out = torch.zeros(n, device=x.device, dtype=x.dtype)
    inv_gamma_1_minus = 1.0 / math.gamma(1.0 - gamma)

    t_safe = torch.clamp(t, min=1e-12)
    pref = t_safe.squeeze(-1) ** (mu_time - gamma)

    for k in range(tau_nodes.numel()):
        tau_k = tau_nodes[k]
        w_k = tau_weights[k]

        t_k = (t_safe * tau_k).clone().detach().requires_grad_(True)
        q_k = model.q_value(x, t_k)  # [n,1]
        dq_dt = torch.autograd.grad(q_k.sum(), t_k, create_graph=True)[0]

        s1 = mu_time * q_k + t_k * dq_dt
        out = out + w_k * s1.squeeze(-1)

    return x.new_tensor(inv_gamma_1_minus) * pref * out


def directional_derivative_pred(model, x, t, v):
    x_req = x.clone().detach().requires_grad_(True)
    u = model(x_req, t).squeeze(-1)
    grad_u = torch.autograd.grad(u.sum(), x_req, create_graph=True)[0]
    return torch.sum(grad_u * v.view(1, -1), dim=1)


def evaluate(model, x_test, t_test, u_test):
    with torch.no_grad():
        pred = model(x_test, t_test).squeeze(-1)
        return (torch.norm(pred - u_test) / torch.norm(u_test)).item()


def main():
    args = parse_args()
    if not (0.0 < args.gamma < 1.0):
        raise ValueError("gamma must be in (0,1)")
    # Keep mu_time fixed to gamma as requested.
    args.mu_time = args.gamma
    if not (0.0 <= args.t_min < args.T):
        raise ValueError(f"require 0 <= t_min < T, got t_min={args.t_min}, T={args.T}")

    set_seed(args.seed)
    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype)

    os.makedirs(args.save_dir, exist_ok=True)

    coeffs, v_np = build_problem_coeffs(args)
    v = torch.tensor(v_np, device=device, dtype=dtype)

    model = PINNTime(
        args.dim,
        args.hidden,
        args.depth,
        args.alpha,
        args.gamma,
        args.mu_time,
        args.problem,
        args.p,
        args.problem0_affine_only,
    ).to(device=device, dtype=dtype)
    ema_model = copy.deepcopy(model).to(device=device, dtype=dtype)
    for p_ema in ema_model.parameters():
        p_ema.requires_grad_(False)
    if args.torch_compile and hasattr(torch, "compile"):
        try:
            model = torch.compile(model)
        except Exception as exc:
            print(f"[warn] torch.compile failed, continue in eager mode: {exc}")

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    x_test = sample_ball_reference_style(args.n_test, args.dim, device, dtype)
    t_test = sample_time(args.n_test, args.T, args.t_min, device, dtype)
    u_test = exact_solution(x_test, t_test, args.alpha, args.problem, coeffs)

    tau_space, w_tau_space = jacobi_rule_space(args.alpha, args.n_jacobi, device, dtype)
    s_leg, w_s_leg = legendre_rule(args.n_gauss, device, dtype)
    tau_time, w_tau_time = jacobi_rule_time(args.gamma, args.mu_time, args.n_tau, device, dtype)

    prefactor = fl_hemisphere_prefactor(args.dim, args.alpha)
    if not np.isfinite(prefactor):
        raise OverflowError(
            f"prefactor overflow/invalid for dim={args.dim}, alpha={args.alpha}; "
            f"log-space value produced {prefactor}"
        )

    chunks = resolve_chunks(args, args.n_f, args.dim, dtype)
    history = {"epoch": [], "loss_res": [], "rel_l2": []}

    # Optional fixed collocation (low stochastic noise for small MC samples).
    x_f_fixed = None
    t_f_fixed = None
    rhs_fixed = None
    xi_near_fixed = None
    xi_far1_fixed = None
    xi_far2_fixed = None
    if args.fixed_collocation:
        x_f_fixed = sample_ball_reference_style(args.n_f, args.dim, device, dtype)
        t_f_fixed = sample_time(args.n_f, args.T, args.t_min, device, dtype)
        rhs_fixed = rhs_function_time(x_f_fixed, t_f_fixed, args, coeffs, v)

        if args.fixed_directions:
            xi_near_fixed = sample_hemisphere(
                args.n_f * args.n_mc_near, args.dim, device, dtype
            ).view(args.n_f, args.n_mc_near, args.dim)
            xi_far1_fixed = sample_hemisphere(
                args.n_f * args.n_mc_far1, args.dim, device, dtype
            ).view(args.n_f, args.n_mc_far1, args.dim)
            xi_far2_fixed = sample_hemisphere(
                args.n_f * args.n_mc_far2, args.dim, device, dtype
            ).view(args.n_f, args.n_mc_far2, args.dim)

    train_start_time = time.perf_counter()
    total_iter_time = 0.0
    total_iter_count = 0
    last_log_time = time.perf_counter()
    last_log_epoch = -1

    problem_name = "smooth" if args.problem == 0 else "singular"
    beta_time = 1.0 + args.alpha
    print("=" * 80)
    print("14_time.py: time-dependent fractional diffusion (space MC from 12.py)")
    print(
        f"device={device}, dim={args.dim}, alpha={args.alpha}, gamma={args.gamma}, "
        f"mu_time={args.mu_time}, beta_time={beta_time}, problem={args.problem}({problem_name}), "
        f"use_drift={args.use_drift}, chunks(near/far1/far2)={chunks}, n_tau={args.n_tau}, "
        f"t_min={args.t_min}, fixed_collocation={args.fixed_collocation}, "
        f"fixed_directions={args.fixed_directions}, problem0_affine_only={args.problem0_affine_only}, "
        f"eval_with_ema={args.eval_with_ema}"
    )
    print("=" * 80)

    for epoch in range(args.epochs):
        iter_start_time = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)

        if args.fixed_collocation:
            x_f, t_f, rhs = x_f_fixed, t_f_fixed, rhs_fixed
        else:
            x_f = sample_ball_reference_style(args.n_f, args.dim, device, dtype)
            t_f = sample_time(args.n_f, args.T, args.t_min, device, dtype)
            rhs = rhs_function_time(x_f, t_f, args, coeffs, v)

        lhs_time = caputo_time_derivative_gj(
            model, x_f, t_f, args.gamma, args.mu_time, tau_time, w_tau_time
        )
        lhs_space = generalized_mc_fl_chunked_time(
            model,
            x_f,
            t_f,
            args.alpha,
            args,
            tau_space,
            w_tau_space,
            s_leg,
            w_s_leg,
            prefactor,
            chunks,
            xi_near_fixed=xi_near_fixed,
            xi_far1_fixed=xi_far1_fixed,
            xi_far2_fixed=xi_far2_fixed,
        )

        lhs = lhs_time + args.c * lhs_space
        if args.use_drift:
            lhs = lhs + directional_derivative_pred(model, x_f, t_f, v)

        loss_res = torch.mean((lhs - rhs) ** 2)
        loss = loss_res

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        if args.eval_with_ema:
            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.mul_(args.ema_decay).add_(p, alpha=1.0 - args.ema_decay)
        scheduler.step()

        iter_elapsed = time.perf_counter() - iter_start_time
        total_iter_time += iter_elapsed
        total_iter_count += 1

        if epoch % args.log_interval == 0 or epoch == args.epochs - 1:
            now = time.perf_counter()
            iters_since_log = max(1, epoch - last_log_epoch)
            elapsed = max(1e-12, now - last_log_time)
            it_per_sec = iters_since_log / elapsed
            avg_iter_time = total_iter_time / max(1, total_iter_count)

            eval_model = ema_model if args.eval_with_ema else model
            rel_l2 = evaluate(eval_model, x_test, t_test, u_test)
            history["epoch"].append(epoch)
            history["loss_res"].append(loss_res.item())
            history["rel_l2"].append(rel_l2)

            print(
                f"epoch={epoch:6d}  loss_res={loss_res.item():.3e}  "
                f"rel_l2={rel_l2:.3e}  "
                f"{it_per_sec:.2f}it/s  iter_time={iter_elapsed:.4f}s  avg_iter_time={avg_iter_time:.4f}s"
            )
            last_log_time = now
            last_log_epoch = epoch

    total_train_time = time.perf_counter() - train_start_time
    avg_iter_time_all = total_iter_time / max(1, total_iter_count)
    overall_it_per_sec = total_iter_count / max(1e-12, total_train_time)

    print("=" * 80)
    print(
        f"timing summary: total_train_time={total_train_time:.4f}s, "
        f"avg_iter_time={avg_iter_time_all:.6f}s, overall_speed={overall_it_per_sec:.2f}it/s"
    )
    print("=" * 80)

    model_path = os.path.join(
        args.save_dir,
        f"14_time_model_d{args.dim}_a{args.alpha}_g{args.gamma}_p{args.problem}.pth",
    )
    hist_path = os.path.join(
        args.save_dir,
        f"14_time_history_d{args.dim}_a{args.alpha}_g{args.gamma}_p{args.problem}.json",
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "ema_model_state_dict": ema_model.state_dict() if args.eval_with_ema else None,
            "args": vars(args),
            "coeffs": {k: np.asarray(vv).tolist() for k, vv in coeffs.items()},
            "drift_v": v_np.tolist(),
            "chunks": {"near": chunks[0], "far1": chunks[1], "far2": chunks[2]},
            "prefactor": prefactor,
        },
        model_path,
    )

    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "args": vars(args),
                "coeffs": {k: np.asarray(vv).tolist() for k, vv in coeffs.items()},
                "drift_v": v_np.tolist(),
                "chunks": {"near": chunks[0], "far1": chunks[1], "far2": chunks[2]},
                "prefactor": prefactor,
                "timing": {
                    "total_train_time_sec": total_train_time,
                    "avg_iter_time_sec": avg_iter_time_all,
                    "overall_it_per_sec": overall_it_per_sec,
                },
                "history": history,
            },
            f,
            indent=2,
        )

    print(f"model saved to {model_path}")
    print(f"history saved to {hist_path}")


if __name__ == "__main__":
    main()
