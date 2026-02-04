import os
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path  # Sử dụng pathlib để quản lý đường dẫn chuyên nghiệp hơn

# =========================
# 1. CẤU HÌNH ĐƯỜNG DẪN (Dùng Path cho chuẩn)
# =========================
DATA_DIR = Path("/home/iec/TrongTV/fairseq/examples/MMPT/Data_sign")
OUTPUT_DIR = Path("/home/iec/TrongTV/fairseq/examples/MMPT/Output_parquet")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =========================
# 2. MEDIAPIPE HOLISTIC
# =========================
mp_holistic = mp.solutions.holistic
holistic = mp_holistic.Holistic(
    static_image_mode=False,
    model_complexity=1,
    refine_face_landmarks=True
)

# =========================
# 3. HÀM EXTRACT LANDMARK (ĐÃ FIX LỖI typo right_hand_landmarks)
# =========================
def extract_landmarks(results):
    landmarks = []
    # Pose (33)
    if results.pose_landmarks:
        for lm in results.pose_landmarks.landmark: landmarks.append([lm.x, lm.y, lm.z])
    else: landmarks.extend([[0, 0, 0]] * 33)

    # Face (468)
    if results.face_landmarks:
        for lm in results.face_landmarks.landmark: landmarks.append([lm.x, lm.y, lm.z])
    else: landmarks.extend([[0, 0, 0]] * 468)

    # Left hand (21)
    if results.left_hand_landmarks:
        for lm in results.left_hand_landmarks.landmark: landmarks.append([lm.x, lm.y, lm.z])
    else: landmarks.extend([[0, 0, 0]] * 21)

    # Right hand (21) - ĐÃ FIX: thêm 's' và '.landmark'
    if results.right_hand_landmarks:
        for lm in results.right_hand_landmarks.landmark:
            landmarks.append([lm.x, lm.y, lm.z])
    else: landmarks.extend([[0, 0, 0]] * 21)

    return np.array(landmarks, dtype=np.float32)

# =========================
# 4. XỬ LÝ VIDEO
# =========================
def video_to_parquet(video_path, output_path):
    cap = cv2.VideoCapture(str(video_path))
    rows = []
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(image_rgb)
        lm = extract_landmarks(results)
        
        for lm_idx, (x, y, z) in enumerate(lm):
            rows.append({"frame": frame_idx, "row_id": f"{frame_idx}-{lm_idx}", "x": x, "y": y, "z": z})
        frame_idx += 1

    cap.release()
    
    if rows:
        df = pd.DataFrame(rows)
        # Tự động tạo thư mục con nếu chưa có
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output_path, engine="pyarrow")

# =========================
# 5. CHẠY TOÀN BỘ
# =========================
# Tìm tất cả file mp4 trong mọi thư mục con của DATA_DIR
video_files = list(DATA_DIR.rglob("*.mp4"))
print(f"🎥 Tổng số video tìm thấy: {len(video_files)}")

for v_path in tqdm(video_files):
    # Lấy đường dẫn tương đối (Ví dụ: 'Chấp nhận/000070.mp4')
    rel_path = v_path.relative_to(DATA_DIR)
    
    # Tạo đường dẫn output tương ứng (Ví dụ: 'Output_parquet/Chấp nhận/000070.parquet')
    out_path = OUTPUT_DIR / rel_path.with_suffix(".parquet")
    
    try:
        video_to_parquet(v_path, out_path)
    except Exception as e:
        print(f"❌ Lỗi tại {v_path}: {e}")

print("✅ Hoàn thành!")