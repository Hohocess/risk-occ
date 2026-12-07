"""阶段3：采样轨迹规划器。

候选轨迹 = {速度 ∈ speeds} × {曲率 ∈ curvatures} 的圆弧族（含直行 κ=0）：
  弧长 s = v*t；x = sin(κ*s)/κ，y = (1-cos(κ*s))/κ；航向角 ψ = κ*s。
将自车足迹（外扩 footprint_margin）逐时刻栅格化到 BEV。

代价（与用户给的公式对应）：
  total = collision_cost
        + 2.0 * risk_cost            （risk_weight，仅"风险版"启用）
        + 0.5 * smoothness_cost
        + lane_weight * lane_cost
        + progress_weight * (-progress)
几何基线 = 除 risk_cost 外的全部项（"只考虑几何距离"对照）。

碰撞检验：对候选时刻 t，若足迹格与 occ_at(t)（占用按目标速度外推）重叠，
则加 collision_penalty。风险图天然外推 1s，使"提前避让"成为可因果验证的行为。
"""
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from config import Config, PlannerCfg
from datasets.rasterizer import GridGeometry


def _point_seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    t = float(np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-9), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def lane_deviation(pts: np.ndarray, lane_pts: np.ndarray) -> float:
    """轨迹点到参考车道中心线（折线）的平均横向距离。"""
    if lane_pts is None or len(lane_pts) < 2:
        return 0.0
    total = 0.0
    for p in pts:
        d = min(_point_seg_dist(p, lane_pts[i], lane_pts[i + 1])
                for i in range(len(lane_pts) - 1))
        total += d
    return total / len(pts)


class TrajectoryPlanner(object):
    def __init__(self, cfg: Config):
        p: PlannerCfg = cfg.planner
        self.cfg = p
        self.grid = GridGeometry(cfg.grid.half_range, cfg.grid.cell_size)
        self.dt = p.dt_s
        self.n_steps = int(round(p.horizon_s / p.dt_s))
        self.half_l = p.ego_length / 2.0 + p.footprint_margin
        self.half_w = p.ego_width / 2.0 + p.footprint_margin
        self._candidates = self._build_candidates()

    # ------------------------------------------------------------------
    def _build_candidates(self) -> List[dict]:
        out = []
        for v in self.cfg.speeds:
            for k in self.cfg.curvatures:
                pts = np.zeros((self.n_steps + 1, 2))
                yaws = np.zeros(self.n_steps + 1)
                for i in range(self.n_steps + 1):
                    t = i * self.dt
                    s = v * t
                    if abs(k) < 1e-9:
                        pts[i] = [s, 0.0]
                    else:
                        pts[i, 0] = np.sin(k * s) / k
                        pts[i, 1] = (1.0 - np.cos(k * s)) / k
                    yaws[i] = k * s
                out.append({"speed": v, "curv": k, "pts": pts, "yaws": yaws})
        if self.cfg.max_candidates:
            out = out[: self.cfg.max_candidates]
        return out

    def footprint_mask(self, pose: Tuple[float, float, float]) -> np.ndarray:
        """自车矩形足迹（含 margin）栅格化 -> (N,N) bool。"""
        x, y, yaw = pose
        hl, hw = self.half_l, self.half_w
        local = np.asarray([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]], dtype=np.float64)
        c, s = np.cos(yaw), np.sin(yaw)
        R = np.asarray([[c, -s], [s, c]])
        corners = local @ R.T + np.asarray([x, y])
        return self.grid.polygon_mask(corners)

    # ------------------------------------------------------------------
    def trajectory_costs(self, cand: dict, risk_map: np.ndarray,
                         occ_at: Optional[Callable[[float], np.ndarray]] = None,
                         lane_pts: Optional[np.ndarray] = None) -> dict:
        """单个候选的代价分解。risk_map: (N,N) 风险；occ_at: t -> (N,N) bool。"""
        p, grid = self.cfg, self.grid
        pts, yaws = cand["pts"], cand["yaws"]
        t_arr = np.arange(self.n_steps + 1) * self.dt

        risk_sum = 0.0
        n_cells = 0
        collision = False
        for i in range(self.n_steps + 1):
            m = self.footprint_mask((float(pts[i, 0]), float(pts[i, 1]), float(yaws[i])))
            risk_sum += float(risk_map[m].sum())
            n_cells += int(m.sum())
            if occ_at is not None:
                occ = occ_at(float(t_arr[i]))
                if occ is not None and bool((m & occ).any()):
                    collision = True
        mean_risk = risk_sum / max(n_cells, 1)

        # 平滑：航向变化率均方（圆弧族恒定时为 0）
        dtheta = np.diff(yaws) / self.dt
        smooth = float(np.mean(dtheta ** 2)) if len(dtheta) else 0.0

        # 车道偏离（以半车道宽归一）
        lane_dev = lane_deviation(pts, lane_pts) / 1.75 if lane_pts is not None else 0.0

        progress = float(pts[-1, 0] - pts[0, 0])
        total = (p.collision_penalty if collision else 0.0)             + p.risk_weight * risk_sum             + p.smoothness_weight * smooth             + p.lane_weight * lane_dev             - p.progress_weight * progress
        # 几何基线：无风险项
        baseline = (p.collision_penalty if collision else 0.0)             + 0.0 * risk_sum             + p.smoothness_weight * smooth             + p.lane_weight * lane_dev             - p.progress_weight * progress
        return {"collision": bool(collision), "mean_risk": mean_risk, "risk_sum": risk_sum,
                "smooth": smooth, "lane_dev": lane_dev, "progress": progress,
                "total": float(total), "baseline": float(baseline)}

    def plan(self, risk_map: np.ndarray,
             occ_at: Optional[Callable[[float], np.ndarray]] = None,
             lane_pts: Optional[np.ndarray] = None, use_risk: bool = True) -> dict:
        """返回最优候选 {idx, cand, costs, traj, yaws}。use_risk=False 即几何基线。"""
        best = None
        for idx, cand in enumerate(self._candidates):
            c = self.trajectory_costs(cand, risk_map, occ_at, lane_pts)
            cost = c["total"] if use_risk else c["baseline"]
            if best is None or cost < best["cost"]:
                best = {"idx": idx, "cand": cand, "costs": c, "cost": float(cost),
                        "traj": cand["pts"], "yaws": cand["yaws"]}
        best["planned_risk"] = self.trajectory_costs(best["cand"], risk_map, None, lane_pts)
        return best

    def risk_cost_of_traj(self, traj: np.ndarray, yaws: np.ndarray, risk_map: np.ndarray) -> float:
        """任意给定轨迹的风险代价（用于评估已采样/预测轨迹）。"""
        s = 0.0
        n = 0
        for i in range(len(traj)):
            m = self.footprint_mask((float(traj[i, 0]), float(traj[i, 1]), float(yaws[i])))
            s += float(risk_map[m].sum())
            n += int(m.sum())
        return s / max(n, 1)
