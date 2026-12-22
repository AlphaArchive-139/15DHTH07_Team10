import joblib
import numpy as np

RESULT_DIR = "results/toddlerbot_2xc_walk_mujoco_20261001_223120"
N_STEPS_FIXED = 2100
# SEED 0 "results/toddlerbot_2xc_walk_mujoco_20260930_171230"
# SEED 1 "results/toddlerbot_2xc_walk_mujoco_20260930_190541"
# SEED 2 "results/toddlerbot_2xc_walk_mujoco_20260930_191423"
# BASELINE "results/toddlerbot_2xc_walk_mujoco_20260930_192605"
# WEIGHT +20% "results/toddlerbot_2xc_walk_mujoco_20261001_220130"
# WEIGHT -20% "results/toddlerbot_2xc_walk_mujoco_20261001_222528"
# FRICTION +20% "results/toddlerbot_2xc_walk_mujoco_20261001_222807"
# FRICTION -20% "results/toddlerbot_2xc_walk_mujoco_20261001_223120"
data = joblib.load(f"{RESULT_DIR}/log_data.lz4")
obs_list = data["obs_list"][:N_STEPS_FIXED]

cmd_vx, cmd_vy, cmd_wz = 0.1, 0.0, 0.0

pos = np.array([o.pos for o in obs_list])
lin_vel = np.array([o.lin_vel for o in obs_list])
ang_vel = np.array([o.ang_vel for o in obs_list])

dt = 0.02
n = len(obs_list)
t = np.arange(n) * dt

ref_x = pos[0, 0] + cmd_vx * t
ref_y = pos[0, 1] + cmd_vy * t
pos_error = np.sqrt((pos[:, 0] - ref_x) ** 2 + (pos[:, 1] - ref_y) ** 2)
lin_vel_error = np.sqrt((lin_vel[:, 0] - cmd_vx) ** 2 + (lin_vel[:, 1] - cmd_vy) ** 2)
ang_vel_error = np.abs(ang_vel[:, 2] - cmd_wz)

rmse_pos = np.sqrt(np.mean(pos_error ** 2))
rmse_lin_vel = np.sqrt(np.mean(lin_vel_error ** 2))
rmse_ang_vel = np.sqrt(np.mean(ang_vel_error ** 2))

print(f"Số bước dùng để tính: {n} (~{n*dt:.1f}s, đã cắt về cố định)")
print(f"Sai số vị trí (RMSE):        {rmse_pos:.4f} m   | Bài báo: 0.082 m")
print(f"Sai số vận tốc dài (RMSE):   {rmse_lin_vel:.4f} m/s | Bài báo: 0.016 m/s")
print(f"Sai số vận tốc góc (RMSE):   {rmse_ang_vel:.4f} rad/s | Bài báo: 0.056 rad/s")