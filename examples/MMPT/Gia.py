import torch

ckpt = torch.load(
    "/home/iec/disk2/TrongTV/signclip_demo/examples/MMPT/runs/retri_asl/asl_citizen_finetune/checkpoint_best.pt",
    map_location="cpu",
    weights_only=False
)

print("Epoch:", ckpt["extra_state"]["train_iterator"]["epoch"])
print("Best val loss:", ckpt["extra_state"]["best"])
print("Val loss:", ckpt["extra_state"]["val_loss"])