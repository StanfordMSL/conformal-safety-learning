import numpy as np
import torch
from math import inf

class TorchDrone:
    """Low-level quadcopter dynamics computed in PyTorch (I/O still NumPy)."""
    def __init__(self, dt, Q=None, sat_lim_lb=None, sat_lim_ub=None, device=None):
        self.dt = float(dt)
        self.g = 9.81
        self.Q = None if Q is None else np.array(Q, dtype=np.float64)
        if sat_lim_lb is None:
            sat_lim_lb = -inf * np.ones(4)
        if sat_lim_ub is None:
            sat_lim_ub =  inf * np.ones(4)
        self.sat_lim_lb = np.asarray(sat_lim_lb, dtype=np.float64).reshape(4)
        self.sat_lim_ub = np.asarray(sat_lim_ub, dtype=np.float64).reshape(4)
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

    # ---- Dim helpers ----
    def _ensure_batch_np(self, X, D_expected):
        """
        Accept (D,) or (B,D). Returns (B,D) and a flag was_single.
        """
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            assert arr.shape[0] == D_expected, f"Expected shape ({D_expected},) got {arr.shape}"
            return arr.reshape(1, D_expected), True
        elif arr.ndim == 2:
            assert arr.shape[1] == D_expected, f"Expected last dim {D_expected} got {arr.shape}"
            return arr, False
        else:
            raise ValueError(f"Expected 1D or 2D array with last dim {D_expected}, got {arr.shape}")

    def _maybe_squeeze(self, out, was_single):
        """
        out: np.ndarray with leading batch dim.
        If was_single, squeeze the leading dim and return shape (...).
        """
        if was_single:
            return np.squeeze(out, axis=0)
        return out

    # ========= Batch helpers =========
    def _np_to_t_batch(self, x, requires_grad=False):
        arr = np.asarray(x, dtype=np.float64)
        t = torch.tensor(arr, dtype=torch.float64, device=self.device)
        if requires_grad:
            t.requires_grad_()
        return t

    def _rot_mats_batch(self, phi, theta, psi):
        # phi,theta,psi: (B,)
        c, s = torch.cos, torch.sin
        B = phi.shape[0]
        zero = torch.zeros(B, device=self.device, dtype=torch.float64)
        one  = torch.ones(B,  device=self.device, dtype=torch.float64)

        Rx = torch.stack([
            torch.stack([one,  zero, zero], dim=-1),
            torch.stack([zero, c(phi), -s(phi)], dim=-1),
            torch.stack([zero, s(phi),  c(phi)], dim=-1),
        ], dim=1)  # (B,3,3)

        Ry = torch.stack([
            torch.stack([c(theta), zero,  s(theta)], dim=-1),
            torch.stack([zero,     one,   zero],    dim=-1),
            torch.stack([-s(theta),zero,  c(theta)], dim=-1),
        ], dim=1)  # (B,3,3)

        Rz = torch.stack([
            torch.stack([c(psi), -s(psi), zero], dim=-1),
            torch.stack([s(psi),  c(psi), zero], dim=-1),
            torch.stack([zero,    zero,   one],  dim=-1),
        ], dim=1)  # (B,3,3)

        return Rx, Ry, Rz

    def _body2euler_rate_batch(self, phi, theta):
        c, s, t = torch.cos, torch.sin, torch.tan
        sec = lambda x: 1.0/torch.cos(x)
        B = phi.shape[0]
        zero = torch.zeros(B, device=self.device, dtype=torch.float64)
        one  = torch.ones(B,  device=self.device, dtype=torch.float64)

        # (B,3,3)
        M = torch.stack([
            torch.stack([one,  s(phi)*t(theta),     c(phi)*t(theta)],  dim=-1),
            torch.stack([zero, c(phi),             -s(phi)],           dim=-1),
            torch.stack([zero, s(phi)*sec(theta),   c(phi)*sec(theta)], dim=-1),
        ], dim=1)
        return M

    # ========= Continuous-time dynamics (batched) =========
    def _f_cont_batch(self, x_t, u_t):
        """
        x_t: (B,9), u_t: (B,4) -> f(x,u): (B,9)
        """
        phi   = x_t[:, 3]
        theta = x_t[:, 4]
        psi   = x_t[:, 5]

        u0 = u_t[:, 0]
        wx = u_t[:, 1]
        wy = u_t[:, 2]
        wz = u_t[:, 3]

        Rx, Ry, Rz = self._rot_mats_batch(phi, theta, psi)
        body2world = Rz @ (Ry @ Rx)  # (B,3,3)

        grav = torch.tensor([0., 0., self.g], device=self.device, dtype=torch.float64)\
                 .expand(x_t.shape[0], -1)  # (B,3)
        zb   = torch.tensor([0., 0., 1.], device=self.device, dtype=torch.float64)\
                 .expand(x_t.shape[0], -1)  # (B,3)

        a = -grav + torch.matmul(body2world, (u0.unsqueeze(-1) * zb).unsqueeze(-1)).squeeze(-1)  # (B,3)

        B_eul = self._body2euler_rate_batch(phi, theta)   # (B,3,3)
        w_vec = torch.stack([wx, wy, wz], dim=-1).unsqueeze(-1)  # (B,3,1)
        euler_rates = (B_eul @ w_vec).squeeze(-1)  # (B,3)

        p_dot  = x_t[:, 6:9]   # (B,3)
        th_dot = euler_rates   # (B,3)
        v_dot  = a             # (B,3)

        return torch.cat([p_dot, th_dot, v_dot], dim=-1)  # (B,9)

    # ---- public API (NumPy in/out) ----
    def dynamics_step(self, states, actions):
        """
        Accepts:
            states: (9,) or (B,9)
            actions: (4,) or (B,4)
        Returns:
            next_states: (9,) if single input else (B,9)
        """
        X, single_x = self._ensure_batch_np(states, 9)
        U, single_u = self._ensure_batch_np(actions, 4)
        # Sanity: if one is single and the other is batch, broadcast not supported here
        assert single_x == single_u or (not single_x and not single_u and X.shape[0] == U.shape[0]), \
            "states/actions must both be single or both be same-length batches"

        # clip per-sample
        U = np.clip(U,
                    self.sat_lim_lb.reshape(1, 4),
                    self.sat_lim_ub.reshape(1, 4))

        x_t = self._np_to_t_batch(X)
        u_t = self._np_to_t_batch(U)

        xdot = self._f_cont_batch(x_t, u_t)   # (B,9)
        xnew = x_t + self.dt * xdot
        out = xnew.detach().cpu().numpy()

        if self.Q is not None:
            Bsz = out.shape[0]
            noise = np.random.multivariate_normal(np.zeros(9), self.Q, size=Bsz)  # (B,9)
            out = out + noise

        return self._maybe_squeeze(out, single_x)

    def dynamics_jac(self, states, actions):
        """
        Accepts:
            states:  (9,) or (B,9)
            actions: (4,) or (B,4)
        Returns:
            If single: A (9,9), B (9,4), C (9,)
            If batch:  A (B,9,9), B (B,9,4), C (B,9)
        """
        X, single_x = self._ensure_batch_np(states, 9)
        U, single_u = self._ensure_batch_np(actions, 4)
        assert single_x == single_u or (not single_x and not single_u and X.shape[0] == U.shape[0]), \
            "states/actions must both be single or both be same-length batches"

        Bsz = X.shape[0]
        I9 = torch.eye(9, dtype=torch.float64, device=self.device).unsqueeze(0).expand(Bsz, -1, -1)

        A_list, B_list, C_list = [], [], []
        for b in range(Bsz):
            x_t = self._np_to_t_batch(X[b], requires_grad=True)
            u_t = self._np_to_t_batch(U[b], requires_grad=True)

            def f_z(z):
                x = z[:9]
                u = z[9:]
                return self._f_cont_batch(x[None,:], u[None,:]).squeeze()

            z = torch.cat([x_t, u_t], dim=0)  # (13,)
            J = torch.autograd.functional.jacobian(f_z, z, vectorize=False)  # (9,13)

            Ac = J[:, :9]
            Bc = J[:, 9:]

            f0 = self._f_cont_batch(x_t[None,:], u_t[None,:]).squeeze()
            Cc = f0 - (Ac @ x_t) - (Bc @ u_t)

            A_d = I9[b] + self.dt * Ac
            B_d = self.dt * Bc
            C_d = self.dt * Cc

            A_list.append(A_d.detach())
            B_list.append(B_d.detach())
            C_list.append(C_d.detach())

        A = torch.stack(A_list, dim=0).cpu().numpy()
        Bm = torch.stack(B_list, dim=0).cpu().numpy()
        C  = torch.stack(C_list, dim=0).cpu().numpy()

        if single_x:
            return A[0], Bm[0], C[0]
        return A, Bm, C

# ---- quick parity check (example) ----
if __name__ == "__main__":
    dt = 0.05
    m = 1.0
    sat_lb = np.array([0, -3, -3, -3], dtype=np.float64)
    sat_ub = np.array([2*m*9.81, 3, 3, 3], dtype=np.float64)
    sys = TorchDrone(dt, Q=None, sat_lim_lb=sat_lb, sat_lim_ub=sat_ub)

    seed = 0
    np.random.seed(seed)

    x0 = np.random.rand(9)
    u0 = np.random.rand(4)

    x = x0 + 0.1 * np.random.rand(9)
    u = u0 + 0.1 * np.random.rand(4)

    next_state = sys.dynamics_step(x, u)
    A, B, C = sys.dynamics_jac(x0, u0)
    lin_next_state = A @ x + B @ u + C

    print('next_state', next_state, '\nlin_next_state', lin_next_state)
