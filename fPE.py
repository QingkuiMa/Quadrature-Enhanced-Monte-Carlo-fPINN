import argparse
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
        description="Chunked generalized MC-fPINN (high-dim stable variant of 09.py)"
    )
    parser.add_argument("--seed", type=int, default=1314)

    parser.add_argument("--dim", type=int, default=2)
    parser.add_argument("--alpha", type=float, default= 1.5)
    parser.add_argument("--problem", type=int, default= 1, choices=range(1, 8))

    parser.add_argument("--epochs", type=int, default=20001)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--p", type=int, default=16)
    parser.add_argument("--n_f", type=int, default=100)
    parser.add_argument("--n_test", type=int, default=20000)


    parser.add_argument("--n_mc_near", type=int, default=64)
    parser.add_argument("--n_mc_far1", type=int, default=64)
    parser.add_argument("--n_mc_far2", type=int, default=256)

    parser.add_argument("--n_jacobi", type=int, default=8)
    parser.add_argument("--n_gauss", type=int, default=10)

    parser.add_argument("--log_interval", type=int, default=200)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--save_dir", type=str, default="log")
    parser.add_argument("--device", type=str, default="cuda:4", help="e.g. cuda:2")
    parser.add_argument("--dtype", type=str, default="float64", choices=["float32", "float64"])

    # chunk controls: 0 means auto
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
    return torch.device('cuda:2' if torch.cuda.is_available() else 'cpu')


def choose_dtype(dtype_arg):
    return torch.float64 if dtype_arg == "float64" else torch.float32


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def safe_normalize(x, dim=1, eps=1e-14):
    return x / torch.clamp(torch.norm(x, dim=dim, keepdim=True), min=eps)


def sample_ball_reference_style(n, dim, device, dtype):
    x = torch.randn(n, dim, device=device, dtype=dtype)
    x = safe_normalize(x, dim=1)
    r = torch.rand(n, 1, device=device, dtype=dtype)
    return x * r


def sample_hemisphere(n, dim, device, dtype):
    if dim == 1:
        return torch.ones(n, 1, device=device, dtype=dtype)
    x = torch.randn(n, dim, device=device, dtype=dtype)
    x = safe_normalize(x, dim=1)
    mask = x[:, 0] < 0
    x[mask] = -x[mask]
    return x


def fl_hemisphere_prefactor(dim, alpha):
    # stable log-space prefactor for c_{d,alpha} * |S^{d-1}| / 2
    # log pref = log(alpha) + (alpha-1)log(2) + lgamma((d+alpha)/2) - lgamma(1-alpha/2) - lgamma(d/2)
    log_pref = (
        math.log(alpha)
        + (alpha - 1.0) * math.log(2.0)
        + math.lgamma((dim + alpha) / 2.0)
        - math.lgamma(1.0 - alpha / 2.0)
        - math.lgamma(dim / 2.0)
    )
    # keep robust for extreme dimensions
    if log_pref > 700.0:
        return math.inf
    if log_pref < -745.0:
        return 0.0
    return math.exp(log_pref)


def build_problem_coeffs(args):
    rng = np.random.default_rng(args.seed)
    coeffs = {}
    if args.problem in (3, 6):
        coeffs["coeff"] = rng.standard_normal(args.dim + 1)
    elif args.problem == 7:
        coeffs["coeff1"] = rng.standard_normal(args.dim + 1)
        coeffs["coeff2"] = rng.standard_normal(args.dim + 1)
    return coeffs


def affine_part(x, coeff):
    coeff = x.new_tensor(coeff)
    return x @ coeff[:-1] + coeff[-1]


def exact_solution(x, alpha, problem, coeffs):
    r2 = torch.sum(x ** 2, dim=1)
    base0 = torch.relu(1.0 - r2) ** (alpha / 2.0)
    base1 = torch.relu(1.0 - r2) ** (1.0 + alpha / 2.0)

    if problem == 1:
        return base1
    if problem == 2:
        return base1 * x[:, 0]
    if problem == 3:
        return base1 * affine_part(x, coeffs["coeff"])
    if problem == 4:
        return base0
    if problem == 5:
        return base0 * x[:, 0]
    if problem == 6:
        return base0 * affine_part(x, coeffs["coeff"])
    if problem == 7:
        return base0 * affine_part(x, coeffs["coeff1"]) + base1 * affine_part(x, coeffs["coeff2"])
    raise ValueError("unsupported problem")


def rhs_function(x, dim, alpha, problem, coeffs):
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

    if problem == 1:
        return c1 * (1.0 - (1.0 + alpha / dim) * r2)
    if problem == 2:
        return c1x * (1.0 - (1.0 + alpha / (dim + 2.0)) * r2) * x[:, 0]
    if problem == 3:
        coeff = coeffs["coeff"]
        linear = affine_part(x, np.r_[coeff[:-1], 0.0])
        const = coeff[-1]
        return c1x * (1.0 - (1.0 + alpha / (dim + 2.0)) * r2) * linear + c1 * (
            1.0 - (1.0 + alpha / dim) * r2
        ) * const
    if problem == 4:
        return x.new_full((x.shape[0],), c0)
    if problem == 5:
        return c0x * x[:, 0]
    if problem == 6:
        coeff = coeffs["coeff"]
        linear = affine_part(x, np.r_[coeff[:-1], 0.0])
        const = coeff[-1]
        return c0x * linear + c0 * const
    if problem == 7:
        coeff1 = coeffs["coeff1"]
        coeff2 = coeffs["coeff2"]
        rhs1 = c0x * affine_part(x, np.r_[coeff1[:-1], 0.0]) + c0 * coeff1[-1]
        rhs2 = c1x * (1.0 - (1.0 + alpha / (dim + 2.0)) * r2) * affine_part(
            x, np.r_[coeff2[:-1], 0.0]
        ) + c1 * (1.0 - (1.0 + alpha / dim) * r2) * coeff2[-1]
        return rhs1 + rhs2
    raise ValueError("unsupported problem")


class PINN(nn.Module):
    def __init__(self, dim, hidden, depth, alpha, problem, p):
        super().__init__()
        self.alpha = alpha
        self.problem = problem
        self.p = p
        self.main_net = self._build_mlp(dim, hidden, depth, p)
        self.aux_net = self._build_mlp(dim, hidden, depth, p) if problem == 7 else None

    @staticmethod
    def _build_mlp(dim, hidden, depth, p):
        layers = [nn.Linear(dim, hidden), nn.Tanh()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(hidden, hidden), nn.Tanh()])
        layers.append(nn.Linear(hidden, p))
        return nn.Sequential(*layers)

    def _mu_list(self, mu_p, x):
        if self.p == 1:
            mu = torch.tensor([self.alpha / 2.0], dtype=x.dtype, device=x.device)
        else:
            mu = torch.linspace(
                self.alpha / 2.0,
                mu_p,
                self.p,
                dtype=x.dtype,
                device=x.device,
            )
        return mu.view(1, -1)

    @staticmethod
    def _compose_trial(phi, b, mu):
        return torch.sum(phi * (b ** mu), dim=1, keepdim=True)

    def forward(self, x):
        r2 = torch.sum(x ** 2, dim=1, keepdim=True)
        b = torch.relu(1.0 - r2)
        phi_main = self.main_net(x)

        if self.problem in (1, 2, 3):
            mu_main = self._mu_list(1.0 + self.alpha / 2.0, x)
            return self._compose_trial(phi_main, b, mu_main)
        if self.problem in (4, 5, 6):
            mu_main = self._mu_list(self.alpha / 2.0, x)
            return self._compose_trial(phi_main, b, mu_main)
        if self.problem == 7:
            phi_aux = self.aux_net(x)
            mu_main = self._mu_list(self.alpha / 2.0, x)
            mu_aux = self._mu_list(1.0 + self.alpha / 2.0, x)
            return self._compose_trial(phi_main, b, mu_main) + self._compose_trial(phi_aux, b, mu_aux)
        raise ValueError("unsupported problem")


def jacobi_rule(alpha, n, device, dtype):
    nodes, weights = roots_jacobi(n, 0.0, 1.0 - alpha)
    nodes = torch.tensor((nodes + 1.0) / 2.0, dtype=dtype, device=device)
    weights = torch.tensor(weights * (0.5 ** (2.0 - alpha)), dtype=dtype, device=device)
    return nodes, weights


def legendre_rule(n, device, dtype):
    nodes, weights = np.polynomial.legendre.leggauss(n)
    nodes = torch.tensor((nodes + 1.0) / 2.0, dtype=dtype, device=device)
    weights = torch.tensor(weights / 2.0, dtype=dtype, device=device)
    return nodes, weights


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


def generalized_mc_fl_chunked(model, x, alpha, args, tau, w_tau, t, w_t, prefactor, chunks):
    device = x.device
    dtype = x.dtype
    n, dim = x.shape
    chunk_near, chunk_far1, chunk_far2 = chunks

    r_norm = torch.norm(x, dim=1, keepdim=True)
    r0 = torch.clamp(1.0 - r_norm, min=1e-12)
    u_x = model(x).squeeze(-1)

    tau_sq = tau ** 2
    near_sum = torch.zeros(n, device=device, dtype=dtype)
    x0 = x.unsqueeze(1).unsqueeze(2)
    r00 = r0.view(n, 1, 1, 1)
    tau0 = tau.view(1, 1, -1, 1)

    for start in range(0, args.n_mc_near, chunk_near):
        m = min(chunk_near, args.n_mc_near - start)
        xi = sample_hemisphere(n * m, dim, device, dtype).view(n, m, dim)
        xi0 = xi.unsqueeze(2)

        x_plus = x0 + r00 * tau0 * xi0
        u_plus = model(x_plus.reshape(-1, dim)).view(n, m, args.n_jacobi)

        x_minus = x0 - r00 * tau0 * xi0
        u_minus = model(x_minus.reshape(-1, dim)).view(n, m, args.n_jacobi)

        f_near = 2.0 * u_x.view(n, 1, 1) - u_plus - u_minus
        near_chunk = torch.sum(w_tau.view(1, 1, -1) * f_near / tau_sq.view(1, 1, -1), dim=2)
        near_sum = near_sum + torch.sum(near_chunk, dim=1)

    term_near = (r0.squeeze(-1) ** (-alpha)) * (near_sum / args.n_mc_near)

    far1_sum = torch.zeros(n, device=device, dtype=dtype)
    x1 = x.unsqueeze(1).unsqueeze(2)
    r0v = r0.view(n, 1, 1)

    for start in range(0, args.n_mc_far1, chunk_far1):
        m = min(chunk_far1, args.n_mc_far1 - start)
        xi = sample_hemisphere(n * m, dim, device, dtype).view(n, m, dim)

        d_pos = distance_to_boundary(x, xi)
        d_neg = distance_to_boundary(x, -xi)

        r_pos = r0v + (d_pos.unsqueeze(-1) - r0v) * t.view(1, 1, -1)
        r_neg = r0v + (d_neg.unsqueeze(-1) - r0v) * t.view(1, 1, -1)

        x_far_pos = x1 + r_pos.unsqueeze(-1) * xi.unsqueeze(2)
        u_far_pos = model(x_far_pos.reshape(-1, dim)).view(n, m, args.n_gauss)
        q1_pos = (d_pos - r0.view(n, 1)) * torch.sum(
            w_t.view(1, 1, -1) * (u_x.view(n, 1, 1) - u_far_pos) / (r_pos ** (1.0 + alpha)),
            dim=2,
        )

        x_far_neg = x1 - r_neg.unsqueeze(-1) * xi.unsqueeze(2)
        u_far_neg = model(x_far_neg.reshape(-1, dim)).view(n, m, args.n_gauss)
        q1_neg = (d_neg - r0.view(n, 1)) * torch.sum(
            w_t.view(1, 1, -1) * (u_x.view(n, 1, 1) - u_far_neg) / (r_neg ** (1.0 + alpha)),
            dim=2,
        )

        far1_sum = far1_sum + torch.sum(q1_pos + q1_neg, dim=1)

    term_far1 = far1_sum / args.n_mc_far1

    far2_sum = torch.zeros(n, device=device, dtype=dtype)
    for start in range(0, args.n_mc_far2, chunk_far2):
        m = min(chunk_far2, args.n_mc_far2 - start)
        xi2 = sample_hemisphere(n * m, dim, device, dtype).view(n, m, dim)
        d2_pos = distance_to_boundary(x, xi2)
        d2_neg = distance_to_boundary(x, -xi2)
        q2_pos = u_x.view(n, 1) / (alpha * d2_pos ** alpha)
        q2_neg = u_x.view(n, 1) / (alpha * d2_neg ** alpha)
        far2_sum = far2_sum + torch.sum(q2_pos + q2_neg, dim=1)

    term_far2 = far2_sum / args.n_mc_far2

    return x.new_tensor(prefactor) * (term_near + term_far1 + term_far2)


def evaluate(model, x_test, u_test):
    with torch.no_grad():
        pred = model(x_test).squeeze(-1)
        return (torch.norm(pred - u_test) / torch.norm(u_test)).item()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype)

    os.makedirs(args.save_dir, exist_ok=True)

    coeffs = build_problem_coeffs(args)
    model = PINN(args.dim, args.hidden, args.depth, args.alpha, args.problem, args.p).to(device=device, dtype=dtype)
    if args.torch_compile and hasattr(torch, "compile"):
        try:
            model = torch.compile(model)
        except Exception as exc:
            print(f"[warn] torch.compile failed, continue in eager mode: {exc}")

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    x_test = sample_ball_reference_style(args.n_test, args.dim, device, dtype)
    u_test = exact_solution(x_test, args.alpha, args.problem, coeffs)

    tau, w_tau = jacobi_rule(args.alpha, args.n_jacobi, device, dtype)
    t, w_t = legendre_rule(args.n_gauss, device, dtype)
    prefactor = fl_hemisphere_prefactor(args.dim, args.alpha)
    if not np.isfinite(prefactor):
        raise OverflowError(
            f"prefactor overflow/invalid for dim={args.dim}, alpha={args.alpha}; "
            f"log-space value produced {prefactor}"
        )

    chunks = resolve_chunks(args, args.n_f, args.dim, dtype)
    history = {"epoch": [], "loss": [], "rel_l2": []}
    train_start_time = time.perf_counter()
    total_iter_time = 0.0
    total_iter_count = 0
    last_log_time = time.perf_counter()
    last_log_epoch = -1

    print("=" * 70)
    print("12.py: chunked generalized MC-fPINN (high-dim stable)")
    print(
        f"device={device}, dim={args.dim}, alpha={args.alpha}, problem={args.problem}, "
        f"chunks(near/far1/far2)={chunks}"
    )
    print("=" * 70)

    for epoch in range(args.epochs):
        iter_start_time = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        x_f = sample_ball_reference_style(args.n_f, args.dim, device, dtype)
        rhs = rhs_function(x_f, args.dim, args.alpha, args.problem, coeffs)
        lhs = generalized_mc_fl_chunked(model, x_f, args.alpha, args, tau, w_tau, t, w_t, prefactor, chunks)
        loss = torch.mean((lhs - rhs) ** 2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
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
            rel_l2 = evaluate(model, x_test, u_test)
            history["epoch"].append(epoch)
            history["loss"].append(loss.item())
            history["rel_l2"].append(rel_l2)
            print(
                f"epoch={epoch:6d}  loss={loss.item():.3e}  rel_l2={rel_l2:.3e}  "
                f"{it_per_sec:.2f}it/s (iteration per second)  "
                f"iter_time={iter_elapsed:.4f}s  avg_iter_time={avg_iter_time:.4f}s"
            )
            last_log_time = now
            last_log_epoch = epoch

    total_train_time = time.perf_counter() - train_start_time
    avg_iter_time_all = total_iter_time / max(1, total_iter_count)
    overall_it_per_sec = total_iter_count / max(1e-12, total_train_time)
    print("=" * 70)
    print(
        f"timing summary: total_train_time={total_train_time:.4f}s, "
        f"avg_iter_time={avg_iter_time_all:.6f}s, "
        f"overall_speed={overall_it_per_sec:.2f}it/s"
    )
    print("=" * 70)

    model_path = os.path.join(args.save_dir, f"12_model_d{args.dim}_a{args.alpha}_p{args.problem}.pth")
    hist_path = os.path.join(args.save_dir, f"12_history_d{args.dim}_a{args.alpha}_p{args.problem}.json")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "args": vars(args),
            "coeffs": {k: np.asarray(v).tolist() for k, v in coeffs.items()},
            "chunks": {"near": chunks[0], "far1": chunks[1], "far2": chunks[2]},
            "prefactor": prefactor,
        },
        model_path,
    )
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "args": vars(args),
                "coeffs": {k: np.asarray(v).tolist() for k, v in coeffs.items()},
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
