"""
Joint featuremetric bundle adjustment: simultaneous pose + point optimization.
Follows PixelSfM feature-reference BA with Schur complement LM.

Fixed:    reference pose, intrinsics, feature maps, reference descriptors
Optimized: query 6DoF pose (per candidate), N x 3DoF 3D points (per candidate)
"""
import torch
from ..geometry import Pose
from ..geometry.costs import JointFeatureCost


def _schur_lm_step(A, B, C, g_T, g_P, lam):
    """
    Schur-complement LM step.
    A [6,6], B [N,6,3], C [N,3,3], g_T [6], g_P [N,3] -> dT [6], dP [N,3]
    """
    device = A.device
    N = C.shape[0]
    A_lam = A + lam * torch.eye(6, device=device, dtype=A.dtype)
    C_lam = C + lam * torch.eye(3, device=device, dtype=C.dtype).unsqueeze(0)
    C_inv = torch.linalg.lstsq(C_lam, torch.eye(3, device=device, dtype=C.dtype).unsqueeze(0).expand(N,-1,-1)).solution  # [N,3,3]
    BC_inv = B @ C_inv                                        # [N,6,3]
    S = A_lam - (BC_inv @ B.permute(0, 2, 1)).sum(0)         # [6,6]
    b = -(g_T - (BC_inv @ g_P.unsqueeze(-1)).squeeze(-1).sum(0))  # [6]
    try:
        dT = torch.linalg.solve(S, b)
    except RuntimeError:
        dT = torch.zeros(6, device=device, dtype=A.dtype)
    rhs_P = g_P + (B.permute(0, 2, 1) @ dT.unsqueeze(-1)).squeeze(-1)  # [N,3]
    dP = -(C_inv @ rhs_P.unsqueeze(-1)).squeeze(-1)           # [N,3]
    return dT, dP


class FeatureMetricBundleLM:
    """
    Joint pose + point featuremetric LM optimizer.
    Handles a batch of N candidate poses, each with an independent point cloud copy.
    """

    def __init__(self, num_iters=10, lam_init=1e-3, lam_factor=10.0):
        self.num_iters = num_iters
        self.lam_init = lam_init
        self.lam_factor = lam_factor
        self.cost_fn = JointFeatureCost()

    def _total_cost(self, p3d, F_ref, T_ref_flat, cam_ref,
                    F_query, T_q, cam_query, f_ref_fixed, c_ref, c_query):
        r_ref = self.cost_fn.compute(p3d, F_ref, T_ref_flat, cam_ref,
                                     f_ref_fixed, c_ref, T_is_query=False)
        r_q   = self.cost_fn.compute(p3d, F_query, T_q, cam_query,
                                     f_ref_fixed, c_query, T_is_query=False)
        return (r_ref['feature_cost'] + r_q['feature_cost']).item()

    def _blocks(self, p3d, F_ref, T_ref_flat, cam_ref,
                F_query, T_q, cam_query, f_ref_fixed, c_ref, c_query):
        r_ref = self.cost_fn.compute(p3d, F_ref, T_ref_flat, cam_ref,
                                     f_ref_fixed, c_ref, T_is_query=False)
        r_q   = self.cost_fn.compute(p3d, F_query, T_q, cam_query,
                                     f_ref_fixed, c_query, T_is_query=True)
        return (r_ref['H_pose_pose'] + r_q['H_pose_pose'],
                r_ref['H_pose_pt']   + r_q['H_pose_pt'],
                r_ref['H_pp']        + r_q['H_pp'],
                r_ref['g_pose']      + r_q['g_pose'],
                r_ref['g_point']     + r_q['g_point'],
                r_ref['feature_cost']+ r_q['feature_cost'])

    def run(self, p3d, F_ref, T_ref, cam_ref,
            F_query, T_query_init, cam_query,
            f_ref_fixed, c_ref, c_query):
        """
        Args:
            p3d:           [M,3]   noisy 3D points (local ECEF, float32 cuda)
            F_ref:         [1,C,H,W]
            T_ref:         Pose    reference w2c (fixed, shape [1] or scalar)
            cam_ref:       [1,6]
            F_query:       [1,C,H,W]
            T_query_init:  Pose    candidate query poses, shape [N]
            cam_query:     [1,6]  (broadcast over N)
            f_ref_fixed:   [M,C]  fixed reference descriptors
            c_ref:         [1,1,H,W]
            c_query:       [1,1,H,W]

        Returns:
            T_refined:   Pose [N]   refined candidate poses
            p3d_batch:   [N,M,3]   refined point clouds (one per candidate)
            costs:       [N]       final feature cost per candidate
        """
        device = p3d.device
        M = p3d.shape[0]
        N = T_query_init.shape[0]

        # per-candidate independent point cloud copies
        p3d_batch = p3d.float().unsqueeze(0).expand(N, -1, -1).clone()  # [N,M,3]

        T_ref_flat = T_ref.to_flat()
        if T_ref_flat.dim() > 1:
            T_ref_flat = T_ref_flat.squeeze(0)

        cam_ref   = cam_ref.float()
        cam_query = cam_query.float()
        f_ref_fixed = f_ref_fixed.float()

        T_R = T_query_init.R.clone().float()  # [N,3,3]
        T_t = T_query_init.t.clone().float()  # [N,3]

        # per-candidate damping and cost
        lams  = torch.full((N,), self.lam_init, device=device)
        costs = torch.zeros(N, device=device)
        for n in range(N):
            T_q = Pose.from_Rt(T_R[n:n+1], T_t[n:n+1])
            costs[n] = self._total_cost(p3d_batch[n], F_ref, T_ref_flat, cam_ref,
                                        F_query, T_q, cam_query,
                                        f_ref_fixed, c_ref, c_query)

        for _ in range(self.num_iters):
            for n in range(N):
                T_q = Pose.from_Rt(T_R[n:n+1], T_t[n:n+1])
                A, B, C, g_T, g_P, _ = self._blocks(
                    p3d_batch[n], F_ref, T_ref_flat, cam_ref,
                    F_query, T_q, cam_query, f_ref_fixed, c_ref, c_query)

                dT, dP = _schur_lm_step(A, B, C, g_T, g_P, lams[n].item())

                dw, dt = dT.split([3, 3])
                T_delta = Pose.from_aa(dw.unsqueeze(0), dt.unsqueeze(0))
                T_cand  = T_q @ T_delta
                p3d_cand = p3d_batch[n] + dP

                new_cost = self._total_cost(p3d_cand, F_ref, T_ref_flat, cam_ref,
                                            F_query, T_cand, cam_query,
                                            f_ref_fixed, c_ref, c_query)
                if new_cost < costs[n]:
                    T_R[n] = T_cand.R[0]
                    T_t[n] = T_cand.t[0]
                    p3d_batch[n] = p3d_cand
                    costs[n] = new_cost
                    lams[n] = max(lams[n].item() / self.lam_factor, 1e-10)
                else:
                    lams[n] = min(lams[n].item() * self.lam_factor, 1e10)

        T_refined = Pose.from_Rt(T_R, T_t)
        return T_refined, p3d_batch, costs
