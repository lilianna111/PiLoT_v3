"""
Joint featuremetric Bundle Adjustment (PixelSfM-style) for PiLoT.

Setting:
  - 1 reference image. Its GT point cloud is back-projected from the rendered
    depth and kept fixed. Reference descriptors are sampled ONCE from the GT
    cloud and never recomputed (PixelSfM "feature reference" BA).
  - K query images that all observe the SAME 3D point cloud.
  - The noisy point cloud (GT + noise) is the optimization initialization.

We jointly optimize:
  - the K query poses (6DoF each, w2c), and
  - the shared 3D point cloud (3DoF per point).

Residual for query k, point j:
    r = F_qk( pi(T_qk, P_noisy_j) )  -  f_ref_fixed_j

f_ref_fixed is computed from the CLEAN GT cloud and never changes.
Only the query-side projection uses the (optimized) noisy points.
"""
import torch
from ..pixlib.geometry import Pose
from ..pixlib.geometry.costs import (
    DirectAbsoluteCost2, transform_p3d, project_p3d, J_project, skew_symmetric,
)


class JointFeatureMetricBA:
    def __init__(self, num_iters=15, lam_init=1e-2, lam_factor=10.0,
                 point_damping=1e-3):
        self.cost = DirectAbsoluteCost2()
        self.num_iters = num_iters
        self.lam_init = lam_init
        self.lam_factor = lam_factor
        self.point_damping = point_damping

    def _ref_descriptors(self, F_ref, c_ref, cam_ref, T_ref_flat, p3d_clean):
        """Sample fixed reference descriptors from CLEAN GT points (called once)."""
        p3d_r = transform_p3d(T_ref_flat.view(1, -1), p3d_clean.unsqueeze(0))
        p2d_r, vis_r = project_p3d(cam_ref.view(1, -1), p3d_r)
        fp_r, valid_r, _ = self.cost.interpolate_feature_map(F_ref, p2d_r[0].unsqueeze(0))
        fp_r = fp_r[0]                          # [M,C]
        valid_r = (valid_r[0] & vis_r[0])       # [M]
        w_r, _, _ = self.cost.interpolate_feature_map(c_ref, p2d_r[0].unsqueeze(0))
        w_r = w_r[0].squeeze(-1)                # [M]
        return fp_r, valid_r, w_r

    def _query_blocks(self, F_q, c_q, cam_q, T_q_flat, p3d,
                      f_ref_fixed, w_ref, valid_ref):
        """Jacobian blocks for one query. Returns g_pose[6], H_pose[6,6],
        g_pt[M,3], H_pt[M,3,3], H_cross[M,6,3], cost_scalar."""
        M = p3d.shape[0]

        p3d_q = transform_p3d(T_q_flat.view(1, -1), p3d.unsqueeze(0))
        p2d_q, vis_q = project_p3d(cam_q.view(1, -1), p3d_q)
        fp_q, valid_q, J_f = self.cost.interpolate_feature_map(
            F_q, p2d_q.reshape(1, -1, 2), return_gradients=True)
        fp_q = fp_q[0]; J_f = J_f[0]
        valid = (valid_q[0] & vis_q[0] & valid_ref)

        res = fp_q - f_ref_fixed
        cost_sq = (res ** 2).sum(-1)
        cost_rob, w_loss, _ = self.cost.loss_fn1(cost_sq)

        w_q, _, _ = self.cost.interpolate_feature_map(c_q, p2d_q.reshape(1, -1, 2))
        w_q = w_q[0].squeeze(-1)
        w = (w_loss * w_ref * w_q * valid.float())

        R = T_q_flat[:9].view(3, 3)
        fx, fy = cam_q[2], cam_q[3]
        f_diag = torch.stack([fx, torch.zeros_like(fx),
                               torch.zeros_like(fx), fy]).view(2, 2)
        J_proj = J_project(p3d_q[0])
        J_p2d_p3d = f_diag.view(1, 2, 2) @ J_proj

        J_rot = R.view(1, 3, 3) @ (-skew_symmetric(p3d))
        J_tran = R.view(1, 3, 3).expand(M, -1, -1)
        J_pose_geo = torch.cat([J_rot, J_tran], dim=-1)
        J_pose = J_f @ J_p2d_p3d @ J_pose_geo
        J_pt = J_f @ J_p2d_p3d @ R.view(1, 3, 3)

        wr = w.view(M, 1) * res
        g_pose = -(J_pose.transpose(1, 2) @ wr.unsqueeze(-1)).squeeze(-1).sum(0)
        g_pt = -(J_pt.transpose(1, 2) @ wr.unsqueeze(-1)).squeeze(-1)

        wexp = w.view(M, 1, 1)
        H_pose = (J_pose.transpose(1, 2) @ (wexp * J_pose)).sum(0)
        H_pt = (J_pt.transpose(1, 2) @ (wexp * J_pt))
        H_cross = (J_pose.transpose(1, 2) @ (wexp * J_pt))

        return g_pose, H_pose, g_pt, H_pt, H_cross, (cost_rob * valid.float()).sum()

    def _total_cost(self, F_q_list, cam_q_list, T_q_flats, p3d,
                    f_ref_fixed, w_ref, valid_ref):
        total = 0.0
        for k in range(len(F_q_list)):
            p3d_q = transform_p3d(T_q_flats[k].view(1, -1), p3d.unsqueeze(0))
            p2d_q, vis_q = project_p3d(cam_q_list[k].view(1, -1), p3d_q)
            fp_q, valid_q, _ = self.cost.interpolate_feature_map(
                F_q_list[k], p2d_q.reshape(1, -1, 2))
            fp_q = fp_q[0]
            valid = (valid_q[0] & vis_q[0] & valid_ref)
            cost_rob, _, _ = self.cost.loss_fn1(((fp_q - f_ref_fixed) ** 2).sum(-1))
            total = total + (cost_rob * valid.float()).sum()
        return total.item()

    def run(self, F_q_list, c_q_list, cam_q_list, T_q_init_list,
            F_ref, c_ref, cam_ref, T_ref, p3d_clean, p3d_noisy):
        """
        Args:
            F_q_list:      list of K query feature maps [1,C,H,W]
            c_q_list:      list of K query confidence maps [1,1,H,W]
            cam_q_list:    list of K camera tensors [6]
            T_q_init_list: list of K initial query poses (Pose, w2c)
            F_ref/c_ref/cam_ref: reference feature/confidence/camera
            T_ref:         reference pose (Pose, w2c)
            p3d_clean:     [M,3] GT clean points — used ONLY to fix ref descriptors
            p3d_noisy:     [M,3] noisy points — optimization initialization
        Returns:
            T_q_opt_list:  list of K optimized poses (Pose)
            p3d_opt:       [M,3] optimized shared point cloud
            info:          dict with 'costs' and 'valid_points'
        """
        device = p3d_clean.device
        K = len(F_q_list)
        M = p3d_clean.shape[0]

        cam_q_list = [c.float().to(device) for c in cam_q_list]
        cam_ref = cam_ref.float().to(device)
        p3d = p3d_noisy.clone().float().to(device)

        T_ref_flat = T_ref.to_flat()
        if T_ref_flat.dim() > 1:
            T_ref_flat = T_ref_flat.squeeze(0)
        T_ref_flat = T_ref_flat.float().to(device)

        # Fix reference descriptors once from GT clean cloud — never recomputed
        f_ref_fixed, valid_ref, w_ref = self._ref_descriptors(
            F_ref, c_ref, cam_ref, T_ref_flat, p3d_clean.float().to(device))

        T_flats = []
        for k in range(K):
            tf = T_q_init_list[k].to_flat()
            if tf.dim() > 1:
                tf = tf.squeeze(0)
            T_flats.append(tf.float().to(device))

        I3 = torch.eye(3, device=device)
        I6 = torch.eye(6, device=device)
        lam = self.lam_init
        prev_cost = self._total_cost(F_q_list, cam_q_list, T_flats, p3d,
                                     f_ref_fixed, w_ref, valid_ref)
        info = {'costs': [prev_cost]}

        for it in range(self.num_iters):
            g_poses, H_poses = [], []
            gP = torch.zeros(M, 3, device=device)
            HP = torch.zeros(M, 3, 3, device=device)
            Hc = torch.zeros(K, M, 6, 3, device=device)
            for k in range(K):
                g_pose, H_pose, g_pt, H_pt, H_cross, _ = self._query_blocks(
                    F_q_list[k], c_q_list[k], cam_q_list[k], T_flats[k], p3d,
                    f_ref_fixed, w_ref, valid_ref)
                g_poses.append(g_pose)
                H_poses.append(H_pose)
                gP += g_pt
                HP += H_pt
                Hc[k] = H_cross

            # Schur complement: marginalize shared points -> [6K,6K] pose system
            C_lam = HP + (lam + self.point_damping) * I3.unsqueeze(0)
            C_inv = torch.linalg.inv(C_lam + 1e-8 * I3.unsqueeze(0))

            S = torch.zeros(6 * K, 6 * K, device=device)
            b = torch.zeros(6 * K, device=device)
            for a in range(K):
                S[6*a:6*a+6, 6*a:6*a+6] = H_poses[a] + lam * I6
                b[6*a:6*a+6] = g_poses[a]
            for a in range(K):
                HaCinv = Hc[a] @ C_inv
                b[6*a:6*a+6] -= (HaCinv @ gP.unsqueeze(-1)).squeeze(-1).sum(0)
                for bb in range(K):
                    S[6*a:6*a+6, 6*bb:6*bb+6] -= (
                        HaCinv @ Hc[bb].transpose(1, 2)).sum(0)

            try:
                dT = torch.linalg.solve(S, b)
            except RuntimeError:
                lam = min(lam * self.lam_factor, 1e6)
                info['costs'].append(prev_cost)
                continue

            # back-substitute point updates
            dT_k = dT.view(K, 6)
            rhs = gP.clone()
            for a in range(K):
                rhs -= (Hc[a].transpose(1, 2) @ dT_k[a].view(1, 6, 1)).squeeze(-1)
            dP = (C_inv @ rhs.unsqueeze(-1)).squeeze(-1)

            cand_flats = []
            for k in range(K):
                dw, dt = dT_k[k].split([3, 3])
                T_delta = Pose.from_aa(dw.unsqueeze(0), dt.unsqueeze(0))
                T_new = Pose.from_Rt(T_flats[k][:9].view(1, 3, 3),
                                     T_flats[k][9:].view(1, 3)) @ T_delta
                cand_flats.append(T_new.to_flat().squeeze(0))
            p3d_cand = p3d + dP

            new_cost = self._total_cost(F_q_list, cam_q_list, cand_flats, p3d_cand,
                                        f_ref_fixed, w_ref, valid_ref)
            if new_cost < prev_cost:
                T_flats = cand_flats
                p3d = p3d_cand
                prev_cost = new_cost
                lam = max(lam / self.lam_factor, 1e-8)
            else:
                lam = min(lam * self.lam_factor, 1e6)
            info['costs'].append(prev_cost)

        T_q_opt_list = [Pose.from_Rt(tf[:9].view(1, 3, 3), tf[9:].view(1, 3))
                        for tf in T_flats]
        info['valid_points'] = int(valid_ref.sum().item())
        return T_q_opt_list, p3d, info
