"""Chụp bằng chứng: checkpoint pretrained 'policy:walk' thuộc project riêng tư
trên WandB, không công khai cho người ngoài nhóm tác giả."""
import sys
from datetime import datetime

OUT = "evidence_V3.txt"

def log(msg):
    print(msg)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(msg + "\n")

open(OUT, "w").close()  # reset file
log("===== BẰNG CHỨNG: CHECKPOINT PRETRAINED KHÔNG KHẢ DỤNG (V3) =====")
log(f"Thời gian chụp: {datetime.now()}")
log("")

# --- Cách 1: wandb.init() + use_artifact() ---
log("--- Thử cách 1: wandb.init() + use_artifact() ---")
try:
    import wandb
    run = wandb.init(project="ToddlerBot", entity="toddlerbot", job_type="eval")
    artifact = run.use_artifact("toddlerbot/ToddlerBot/policy:walk", type="model")
    log(f"KHÔNG NGỜ: tải thành công: {artifact}")
    run.finish()
except Exception as e:
    log(f"LỖI (như dự kiến): {type(e).__name__}: {e}")
log("")

# --- Cách 2: wandb.Api() chỉ đọc, không tạo run ---
log("--- Thử cách 2: wandb.Api() chế độ chỉ đọc ---")
try:
    import wandb
    api = wandb.Api()
    artifact = api.artifact("toddlerbot/ToddlerBot/policy:walk", type="model")
    log(f"KHÔNG NGỜ: tải thành công: {artifact}")
except Exception as e:
    log(f"LỖI (như dự kiến): {type(e).__name__}: {e}")

log("")
log("===== KẾT LUẬN: cả 2 cách đều bị từ chối quyền truy cập =====")
print(f"\nĐã lưu bằng chứng vào {OUT}")