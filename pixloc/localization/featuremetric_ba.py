"""
Joint featuremetric Bundle Adjustment (PixelSfM-style) for PiLoT.

Setting:
  - 1 reference image with a KNOWN (clean) 3D point cloud (back-projected from
    the rendered reference depth).
  - K query images that all observe the SAME 3D point cloud.
  - The reference descriptors are fixed once (sampled at the clean-point
    reference projections) and act as the optimization target, exactly like
    PixelSfM's "feature reference" bundle adjustment.

We jointly optimize:
  - the K query poses (6DoF each, w2c), and
  - the shared 3D point cloud (3DoF per point),
starting the points from a NOISY copy of the clean cloud.

Residual for query k, point j:
    r = F_qk( pi(T_qk, P_j) )  -  f_ref_fixed_j

The reference side (f_ref_fixed) is computed from the CLEAN points and never
moves -- only the query-side projection uses the (optimized) noisy points.

This reuses PiLoT's own DirectAbsoluteCost2 for feature interpolation and
projection so the geometry/indexing matches the rest of the codebase.
"""
import torch
from ..pixlib.geometry import Pose
from ..pixlib.geometry.costs import (
    DirectAbsoluteCost2, transform_p3d, project_p3d, J_project, skew_symmetric,
)


class JointFeatureMetricBA:
    def __init__(self, num_iters=15, lam_init=1e-2, lam_factor=10.0,
                 point_damping=1e-3, use_ref_anchor=True, point_prior=1e-1,
                 max_disp=None):
        self.cost = DirectAbsoluteCost2()
        self.num_iters = num_iters
        self.lam_init = lam_init
        self.lam_factor = lam_factor
        self.point_damping = point_damping
        self.use_ref_anchor = use_ref_anchor   # ref view as observing camera
        self.point_prior = point_prior         # soft prior ||P - P_init||^2 weight
        self.max_disp = max_disp               # trust-region cap on |P - P_init|

    # ---- fixed reference descriptors from CLEAN points ----
    def _ref_descriptors(self, F_ref, c_ref, cam_ref, T_ref_flat, p3d_clean):
        """Sample fixed reference descriptors + confidence at clean projections."""
        p3d_r = transform_p3d(T_ref_flat.view(1, -1), p3d_clean.unsqueeze(0))  # [1,M,3]
        p2d_r, vis_r = project_p3d(cam_ref.view(1, -1), p3d_r)
        p2d_r = p2d_r[0]
        vis_r = vis_r[0]
        fp_r, valid_r, _ = self.cost.interpolate_feature_map(F_ref, p2d_r.unsqueeze(0))
        fp_r = fp_r[0]                                    # [M,C]
        valid_r = (valid_r[0] & vis_r)                    # [M]
        # NOTE: F_ref and F_query are expected to be channel-normalized maps
        # (caller does it), so sampled features are ~unit and ref/query are
        # consistent -> residual is ~0 at the true pose+clean points.
        w_r, _, _ = self.cost.interpolate_feature_map(c_ref, p2d_r.unsqueeze(0))
        w_r = w_r[0].squeeze(-1)                          # [M]
        return fp_r, valid_r, w_r

    def _ref_point_blocks(self, F_ref, c_ref, cam_ref, T_ref_flat, p3d,
                          f_ref_fixed, w_ref, valid_ref):
        """
        Reference view treated as an observing camera (PixelSfM-style anchor).
        Reference pose is FIXED, so this contributes only to the point blocks:
        it pulls each point back toward the position that reprojects to its
        clean reference pixel, anchoring points in the ref image plane.
        Returns g_pt [M,3], H_pt [M,3,3].
        """
        M = p3d.shape[0]
        p3d_r = transform_p3d(T_ref_flat.view(1, -1), p3d.unsqueeze(0))
        p2d_r, vis_r = project_p3d(cam_ref.view(1, -1), p3d_r)
        fp_r, valid_r, J_f = self.cost.interpolate_feature_map(
            F_ref, p2d_r.reshape(1, -1, 2), return_gradients=True)
        fp_r = fp_r[0]; J_f = J_f[0]
        valid = (valid_r[0] & vis_r[0] & valid_ref)
        res = fp_r - f_ref_fixed
        cost_sq = (res ** 2).sum(-1)
        _, w_loss, _ = self.cost.loss_fn1(cost_sq)
        w = (w_loss * w_ref * valid.float())
        R = T_ref_flat[:9].view(3, 3)
        fx, fy = cam_ref[2], cam_ref[3]
        f_diag = torch.stack([fx, torch.zeros_like(fx), torch.zeros_like(fx), fy]).view(2, 2)
        J_p2d_p3d = f_diag.view(1, 2, 2) @ J_project(p3d_r[0])
        J_pt = J_f @ J_p2d_p3d @ R.view(1, 3, 3)          # [M,C,3]
        wr = (w.view(M, 1) * res)
        g_pt = -(J_pt.transpose(1, 2) @ wr.unsqueeze(-1)).squeeze(-1)
        H_pt = (J_pt.transpose(1, 2) @ (w.view(M, 1, 1) * J_pt))
        return g_pt, H_pt

    def _query_blocks(self, F_q, c_q, cam_q, T_q_flat, p3d,
                      f_ref_fixed, w_ref, valid_ref):
        """
        Compute residual/Jacobian blocks for a single query at current state.
        Returns:
            g_pose [6], H_pose [6,6],
            g_pt [M,3], H_pt [M,3,3], H_cross [M,6,3],
            cost_scalar
        """
        M = p3d.shape[0]
        C = f_ref_fixed.shape[-1]

        p3d_q = transform_p3d(T_q_flat.view(1, -1), p3d.unsqueeze(0))       # [1,M,3]
        p2d_q, vis_q = project_p3d(cam_q.view(1, -1), p3d_q)
        fp_q, valid_q, J_f = self.cost.interpolate_feature_map(
            F_q, p2d_q.reshape(1, -1, 2), return_gradients=True)
        fp_q = fp_q[0]                                    # [M,C]
        J_f = J_f[0]                                      # [M,C,2]
        valid = (valid_q[0] & vis_q[0] & valid_ref)       # [M]

        res = fp_q - f_ref_fixed                          # [M,C]

        # robust loss weight
        cost_sq = (res ** 2).sum(-1)                      # [M]
        cost_rob, w_loss, _ = self.cost.loss_fn1(cost_sq)

        w_q, _, _ = self.cost.interpolate_feature_map(c_q, p2d_q.reshape(1, -1, 2))
        w_q = w_q[0].squeeze(-1)                          # [M]

        w = (w_loss * w_ref * w_q * valid.float())        # [M]

        # Jacobians
        R = T_q_flat[:9].view(3, 3)                       # w2c rotation
        fx, fy = cam_q[2], cam_q[3]
        f_diag = torch.stack([fx, torch.zeros_like(fx), torch.zeros_like(fx), fy]).view(2, 2)
        J_proj = J_project(p3d_q[0])                      # [M,2,3]
        J_p2d_p3d = f_diag.view(1, 2, 2) @ J_proj         # [M,2,3]

        # pose Jacobian: d(P_cam)/d(pose) = [R@-skew(P_world) | R]
        J_rot = R.view(1, 3, 3) @ (-skew_symmetric(p3d))  # [M,3,3]
        J_tran = R.view(1, 3, 3).expand(M, -1, -1)        # [M,3,3]
        J_pose_geo = torch.cat([J_rot, J_tran], dim=-1)   # [M,3,6]
        J_pose = J_f @ J_p2d_p3d @ J_pose_geo             # [M,C,6]

        # point Jacobian: d(P_cam)/d(P_world) = R
        J_pt = J_f @ J_p2d_p3d @ R.view(1, 3, 3)          # [M,C,3]

        wr = (w.view(M, 1) * res)                         # [M,C]
        g_pose = -(J_pose.transpose(1, 2) @ wr.unsqueeze(-1)).squeeze(-1).sum(0)  # [6]
        g_pt = -(J_pt.transpose(1, 2) @ wr.unsqueeze(-1)).squeeze(-1)             # [M,3]

        wexp = w.view(M, 1, 1)
        H_pose = (J_pose.transpose(1, 2) @ (wexp * J_pose)).sum(0)   # [6,6]
        H_pt = (J_pt.transpose(1, 2) @ (wexp * J_pt))                # [M,3,3]
        H_cross = (J_pose.transpose(1, 2) @ (wexp * J_pt))           # [M,6,3]

        cost_scalar = (cost_rob * valid.float()).sum()
        return g_pose, H_pose, g_pt, H_pt, H_cross, cost_scalar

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
            res = fp_q - f_ref_fixed
            cost_sq = (res ** 2).sum(-1)
            cost_rob, _, _ = self.cost.loss_fn1(cost_sq)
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
            p3d_clean:     [M,3] clean points (fix reference descriptors)
            p3d_noisy:     [M,3] noisy points (initialization of optimization)
        Returns:
            T_q_opt_list:  list of K optimized poses (Pose)
            p3d_opt:       [M,3] optimized points
            info:          dict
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

        f_ref_fixed, valid_ref, w_ref = self._ref_descriptors(
            F_ref, c_ref, cam_ref, T_ref_flat, p3d_clean.float().to(device))

        T_flats = []
        for k in range(K):
            tf = T_q_init_list[k].to_flat()
            if tf.dim() > 1:
                tf = tf.squeeze(0)
            T_flats.append(tf.float().to(device))

        p3d_init = p3d.clone()
        I3 = torch.eye(3, device=device)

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

            # reference view as an observing camera: anchors points (no pose)
            if self.use_ref_anchor:
                g_ptr, H_ptr = self._ref_point_blocks(
                    F_ref, c_ref, cam_ref, T_ref_flat, p3d,
                    f_ref_fixed, w_ref, valid_ref)
                gP += g_ptr
                HP += H_ptr

            # soft prior pulling points toward their initial (noisy) position;
            # bounds depth drift where parallax is insufficient to observe it.
            if self.point_prior > 0:
                gP += -self.point_prior * (p3d - p3d_init)
                HP += self.point_prior * I3.unsqueeze(0)

            # Schur complement: marginalize shared points -> [6K,6K] system
            I3 = torch.eye(3, device=device)
            C_lam = HP + (lam + self.point_damping) * I3.unsqueeze(0)      # [M,3,3]
            C_inv = torch.linalg.inv(
                C_lam + 1e-8 * I3.unsqueeze(0))                            # [M,3,3]

            S = torch.zeros(6 * K, 6 * K, device=device)
            b = torch.zeros(6 * K, device=device)
            I6 = torch.eye(6, device=device)
            for a in range(K):
                S[6*a:6*a+6, 6*a:6*a+6] = H_poses[a] + lam * I6
                b[6*a:6*a+6] = g_poses[a]
            # subtract coupling through shared points
            for a in range(K):
                Ha = Hc[a]                                # [M,6,3]
                HaCinv = Ha @ C_inv                       # [M,6,3]
                b[6*a:6*a+6] -= (HaCinv @ gP.unsqueeze(-1)).squeeze(-1).sum(0)
                for bb in range(K):
                    Hb = Hc[bb]                           # [M,6,3]
                    S[6*a:6*a+6, 6*bb:6*bb+6] -= (
                        HaCinv @ Hb.transpose(1, 2)).sum(0)

            try:
                dT = torch.linalg.solve(S, b)             # [6K]
            except RuntimeError:
                lam = min(lam * self.lam_factor, 1e6)
                info['costs'].append(prev_cost)
                continue

            # back-substitute point updates: dP = C_inv (gP - H_PT dT)
            dT_k = dT.view(K, 6)
            rhs = gP.clone()                              # [M,3]
            for a in range(K):
                rhs -= (Hc[a].transpose(1, 2) @ dT_k[a].view(1, 6, 1)).squeeze(-1)
            dP = (C_inv @ rhs.unsqueeze(-1)).squeeze(-1)   # [M,3]

            # candidate update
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
                # trust region: keep points within max_disp of their init.
                # Depth is unobservable without parallax, so bound the drift
                # using the known noise magnitude (max_disp set by caller).
                if self.max_disp is not None:
                    disp = p3d_cand - p3d_init
                    dn = disp.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                    scale = (dn.clamp(max=self.max_disp) / dn)
                    p3d_cand = p3d_init + disp * scale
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
