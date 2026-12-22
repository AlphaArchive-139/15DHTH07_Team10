import wandb

api = wandb.Api()  # chỉ đọc, KHÔNG tạo run, không cần quyền ghi vào entity "toddlerbot"
artifact = api.artifact("toddlerbot/ToddlerBot/policy:walk", type="model")
artifact.download(root="ckpts/walk")
print("Đã tải xong vào ckpts/walk/")