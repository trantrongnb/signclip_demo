import os
import numpy as np
from pose_format import Pose

vfeat_dir = "/home/iec/disk2/TrongTV/signclip_demo/examples/MMPT/Data_ASLCitizen_POSE/train_landmark_files/FIT"
# Lấy đại 1 file
sample_file = os.listdir(vfeat_dir)[0]
filepath = os.path.join(vfeat_dir, sample_file)

with open(filepath, "rb") as f:
    pose = Pose.read(f.read())

print(f"=== ĐANG KIỂM TRA FILE: {sample_file} ===")
print(f"Shape ban đầu: {pose.body.data.shape}")
print(f"Tổng giá trị gốc: {np.sum(pose.body.data):.4f}")

# Cắt gọn thành 609 chiều giống mô hình
try:
    pose = pose.get_components(["POSE_LANDMARKS", "FACE_LANDMARKS", "LEFT_HAND_LANDMARKS", "RIGHT_HAND_LANDMARKS"])
    
    # Mô phỏng phép chuẩn hóa của tác giả
    info = pose.header.normalization_info(p1=("POSE_LANDMARKS", "RIGHT_SHOULDER"), p2=("POSE_LANDMARKS", "LEFT_SHOULDER"))
    pose = pose.normalize(info)
    
    # Ép lỗi
    feat = np.nan_to_num(pose.body.data)
    
    print(f"\n✅ CHUẨN HÓA THÀNH CÔNG!")
    print(f"Shape đưa vào mạng Neural: {feat.shape}")
    print(f"Tổng giá trị sau khi xử lý: {np.sum(feat):.4f}")
    
    if np.sum(feat) == 0:
        print("🚨 BÁO ĐỘNG ĐỎ: TOÀN BỘ SỐ LIỆU ĐÃ BIẾN THÀNH SỐ 0! MÔ HÌNH BỊ MÙ!")
    else:
        print("👍 Dữ liệu bình thường, ma trận không bị rỗng.")

except Exception as e:
    print(f"🚨 LỖI TRONG QUÁ TRÌNH XỬ LÝ: {e}")