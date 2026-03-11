import os
import multiprocessing

# ==========================================
# 🛡️ BƯỚC 1: BẢO VỆ SERVER KHỎI SẬP & TRÀN RAM
# ==========================================
# Ép các lõi CPU không tranh giành tài nguyên của nhau khi chạy đa tiến trình
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['TF_NUM_INTEROP_THREADS'] = '1'
os.environ['TF_NUM_INTRAOP_THREADS'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' # Chặn log rác
os.environ['GLOG_minloglevel'] = '2'

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

# ==========================================
# 2. CẤU HÌNH ĐƯỜNG DẪN
# ==========================================
DATA_DIR = Path("/home/iec/disk2/TrongTV/signclip_demo/examples/MMPT/DATA/WLASL")
OUTPUT_DIR = Path("/home/iec/disk2/TrongTV/signclip_demo/examples/MMPT/DATA/Out_parquet")

# GIỚI HẠN WORKER TỐI ƯU: Đừng để quá cao (như 20). 
# MediaPipe chạy thuần trên CPU, để quá cao sẽ làm CPU quá tải và sập server.
MAX_WORKERS = min(8, os.cpu_count() or 4) 

# ==========================================
# 3. HÀM CHUẨN HÓA TÊN THƯ MỤC
# ==========================================
def rename_folders():
    print("🔄 Đang chuẩn hóa tên thư mục...")
    if not DATA_DIR.exists():
        return
    folders = [f for f in os.listdir(DATA_DIR) if os.path.isdir(DATA_DIR / f)]
    for folder_name in folders:
        new_name = folder_name.replace(" ", "_")
        if folder_name != new_name:
            os.rename(DATA_DIR / folder_name, DATA_DIR / new_name)
    print("✅ Chuẩn hóa xong!")

# ==========================================
# 4. HÀM TRÍCH XUẤT (Cố định 543 Landmarks/Frame)
# ==========================================
def extract_landmarks(results, frame_idx):
    all_rows = []
    # Thứ tự chuẩn: Face (468) -> Left Hand (21) -> Pose (33) -> Right Hand (21)
    parts = [
        (results.face_landmarks, 468, 'face'),
        (results.left_hand_landmarks, 21, 'left_hand'),
        (results.pose_landmarks, 33, 'pose'),
        (results.right_hand_landmarks, 21, 'right_hand')
    ]
    
    for res, count, label in parts:
        if res:
            for i in range(count):
                if i < len(res.landmark):
                    lm = res.landmark[i]
                    all_rows.append({
                        'frame': frame_idx, 'type': label, 'landmark_index': i,
                        'x': lm.x, 'y': lm.y, 'z': lm.z
                    })
                else:
                    all_rows.append({'frame': frame_idx, 'type': label, 'landmark_index': i, 'x': np.nan, 'y': np.nan, 'z': np.nan})
        else:
            for i in range(count):
                all_rows.append({'frame': frame_idx, 'type': label, 'landmark_index': i, 'x': np.nan, 'y': np.nan, 'z': np.nan})
    return all_rows

# ==========================================
# 5. HÀM XỬ LÝ 1 VIDEO
# ==========================================
def process_single_video(video_path, output_path):
    mp_holistic = mp.solutions.holistic
    
    # Hạ model_complexity=1 để CPU gánh vác nổi khối lượng hàng vạn video
    with mp_holistic.Holistic(
        static_image_mode=False, 
        model_complexity=1, 
        refine_face_landmarks=True
    ) as holistic:
        
        cap = cv2.VideoCapture(str(video_path))
        video_data = []
        frame_idx = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            
            # Khung hình nhảy cóc (Frame Skipping): Bỏ qua khung hình lẻ để tăng tốc x2
            # Nhận dạng ký hiệu (Sign Language) ở 15 FPS là đã quá đủ cho mô hình
            if frame_idx % 2 == 0:
                image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = holistic.process(image_rgb)
                
                frame_rows = extract_landmarks(results, frame_idx)
                video_data.extend(frame_rows)
            
            frame_idx += 1
        
        cap.release()
        
        if video_data:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            df = pd.DataFrame(video_data)
            df = df.sort_values(['frame', 'type', 'landmark_index'])
            
            # --- TỐI ƯU DUNG LƯỢNG PARQUET SIÊU NHỎ ---
            df['type'] = df['type'].astype('category')
            df['frame'] = df['frame'].astype('int16')
            df['landmark_index'] = df['landmark_index'].astype('int16')
            df['x'] = df['x'].astype('float32')
            df['y'] = df['y'].astype('float32')
            df['z'] = df['z'].astype('float32')

            df.to_parquet(output_path, engine="pyarrow", index=False)
            return True
    return False

# ==========================================
# 6. CHƯƠNG TRÌNH CHÍNH
# ==========================================
if __name__ == "__main__":
    # 🛡️ BƯỚC QUAN TRỌNG NHẤT: Bắt Linux dùng cơ chế 'spawn' thay vì 'fork'
    # Điều này ngăn chặn OpenCV và MediaPipe gây Deadlock làm sập server
    try:
        multiprocessing.set_start_method('spawn')
    except RuntimeError:
        pass

    rename_folders()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    video_files = list(DATA_DIR.rglob("*.mp4"))
    print(f"🎥 Tìm thấy: {len(video_files)} video. Đang chạy {MAX_WORKERS} luồng an toàn...")

    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {}
        for v_path in video_files:
            rel_path = v_path.relative_to(DATA_DIR)
            out_path = OUTPUT_DIR / rel_path.with_suffix(".parquet")
            
            if not out_path.exists():
                futures[executor.submit(process_single_video, v_path, out_path)] = v_path

        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing"):
            try:
                future.result()
            except Exception as e:
                print(f"❌ Lỗi xử lý file: {e}")

    print(f"✅ Hoàn thành! Kết quả tại: {OUTPUT_DIR}")
    