import sys, zipfile, torch
ckpt = "checkpoints_lidar_dominant/ppo_lidar_routecbc.zip"
with zipfile.ZipFile(ckpt) as z:
    names = z.namelist()
    print("zip entries:", names)
    with z.open("policy.pth") as f:
        sd = torch.load(f, map_location="cpu", weights_only=True)

# find the first policy_net / value_net Linear (the 652->653 surgical layer)
print("\n== candidate input layers ==")
for k, v in sd.items():
    if v.ndim == 2 and v.shape[1] == 653:
        col652 = v[:, 652]
        col0   = v[:, 0]      # speed slot, definitely trained
        col10  = v[:, 10]     # another trained state slot
        print(f"{k}  shape={tuple(v.shape)}")
        print(f"  col652(command)  norm={col652.norm().item():.6f}  max|.|={col652.abs().max().item():.6f}")
        print(f"  col0  (speed)    norm={col0.norm().item():.6f}   max|.|={col0.abs().max().item():.6f}")
        print(f"  col10 (other)    norm={col10.norm().item():.6f}   max|.|={col10.abs().max().item():.6f}")
