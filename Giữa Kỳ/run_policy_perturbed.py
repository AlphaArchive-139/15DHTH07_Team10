"""Wrapper chạy run_policy.py với model MuJoCo bị nhiễu (mass/friction),
dùng cho thí nghiệm sim2sim (V5). Bắt tại mj_step để tóm gọn model."""
import os
import sys
import mujoco

MASS_SCALE = float(os.environ.get("MASS_SCALE", "1.0"))
FRICTION_SCALE = float(os.environ.get("FRICTION_SCALE", "1.0"))

_original_mj_step = mujoco.mj_step
_perturbation_applied = False

def _patched_mj_step(model, data, *args, **kwargs):
    global _perturbation_applied

    # Chỉ can thiệp đúng 1 lần ở bước mô phỏng đầu tiên để không làm chậm code
    if not _perturbation_applied:
        if MASS_SCALE != 1.0:
            model.body_mass[:] *= MASS_SCALE
            print(f"\n[sim2sim] >>> Đã CHÍNH THỨC nhân khối lượng x{MASS_SCALE} <<<\n")

        if FRICTION_SCALE != 1.0:
            model.geom_friction[:, 0] *= FRICTION_SCALE
            print(f"\n[sim2sim] >>> Đã CHÍNH THỨC nhân ma sát trượt x{FRICTION_SCALE} <<<\n")

        _perturbation_applied = True

    return _original_mj_step(model, data, *args, **kwargs)

# Tráo đổi hàm step của MuJoCo
mujoco.mj_step = _patched_mj_step

from toddlerbot.policies.run_policy import main

if __name__ == "__main__":
    main()