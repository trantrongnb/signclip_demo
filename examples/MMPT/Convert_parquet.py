# import os
# import cv2
# import mediapipe as mp
# import numpy as np
# import pandas as pd
# from tqdm import tqdm
# from pathlib import Path  # Sử dụng pathlib để quản lý đường dẫn chuyên nghiệp hơn

# # =========================
# # 1. CẤU HÌNH ĐƯỜNG DẪN (Dùng Path cho chuẩn)
# # =========================
# DATA_DIR = Path("/home/iec/TrongTV/fairseq/examples/MMPT/Data_sign")
# OUTPUT_DIR = Path("/home/iec/TrongTV/fairseq/examples/MMPT/Output_parquet")

# OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# # =========================
# # 2. MEDIAPIPE HOLISTIC
# # =========================
# mp_holistic = mp.solutions.holistic
# holistic = mp_holistic.Holistic(
#     static_image_mode=False,
#     model_complexity=1,
#     refine_face_landmarks=True
# )

# # =========================
# # 3. HÀM EXTRACT LANDMARK (ĐÃ FIX LỖI typo right_hand_landmarks)
# # =========================
# def extract_landmarks(results):
#     landmarks = []
#     # Pose (33)
#     if results.pose_landmarks:
#         for lm in results.pose_landmarks.landmark: landmarks.append([lm.x, lm.y, lm.z])
#     else: landmarks.extend([[0, 0, 0]] * 33)

#     # Face (468)
#     if results.face_landmarks:
#         for lm in results.face_landmarks.landmark: landmarks.append([lm.x, lm.y, lm.z])
#     else: landmarks.extend([[0, 0, 0]] * 468)

#     # Left hand (21)
#     if results.left_hand_landmarks:
#         for lm in results.left_hand_landmarks.landmark: landmarks.append([lm.x, lm.y, lm.z])
#     else: landmarks.extend([[0, 0, 0]] * 21)

#     # Right hand (21) - ĐÃ FIX: thêm 's' và '.landmark'
#     if results.right_hand_landmarks:
#         for lm in results.right_hand_landmarks.landmark:
#             landmarks.append([lm.x, lm.y, lm.z])
#     else: landmarks.extend([[0, 0, 0]] * 21)

#     return np.array(landmarks, dtype=np.float32)

# # =========================
# # 4. XỬ LÝ VIDEO
# # =========================
# def video_to_parquet(video_path, output_path):
#     cap = cv2.VideoCapture(str(video_path))
#     rows = []
#     frame_idx = 0

#     while cap.isOpened():
#         ret, frame = cap.read()
#         if not ret: break
        
#         image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         results = holistic.process(image_rgb)
#         lm = extract_landmarks(results)
        
#         for lm_idx, (x, y, z) in enumerate(lm):
#             rows.append({"frame": frame_idx, "row_id": f"{frame_idx}-{lm_idx}", "x": x, "y": y, "z": z})
#         frame_idx += 1

#     cap.release()
    
#     if rows:
#         df = pd.DataFrame(rows)
#         # Tự động tạo thư mục con nếu chưa có
#         output_path.parent.mkdir(parents=True, exist_ok=True)
#         df.to_parquet(output_path, engine="pyarrow")

# # =========================
# # 5. CHẠY TOÀN BỘ
# # =========================
# # Tìm tất cả file mp4 trong mọi thư mục con của DATA_DIR
# video_files = list(DATA_DIR.rglob("*.mp4"))
# print(f"🎥 Tổng số video tìm thấy: {len(video_files)}")

# for v_path in tqdm(video_files):
#     # Lấy đường dẫn tương đối (Ví dụ: 'Chấp nhận/000070.mp4')
#     rel_path = v_path.relative_to(DATA_DIR)
    
#     # Tạo đường dẫn output tương ứng (Ví dụ: 'Output_parquet/Chấp nhận/000070.parquet')
#     out_path = OUTPUT_DIR / rel_path.with_suffix(".parquet")
    
#     try:
#         video_to_parquet(v_path, out_path)
#     except Exception as e:
#         print(f"❌ Lỗi tại {v_path}: {e}")

# print("✅ Hoàn thành!")



import os
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

# ==========================================
# 1. CẤU HÌNH ĐƯỜNG DẪN
# ==========================================
DATA_DIR = Path("/home/iec/TrongTV/fairseq/examples/MMPT/Data_sign")
OUTPUT_DIR = Path("/home/iec/TrongTV/fairseq/examples/MMPT/Output_parquet")
# RTX 5080 xử lý rất nhanh, tăng workers để tận dụng CPU lấp đầy hàng đợi GPU
MAX_WORKERS = 6

# ==========================================
# 2. HÀM CHUẨN HÓA TÊN THƯ MỤC
# ==========================================
def rename_folders():
    print("🔄 Đang chuẩn hóa tên thư mục...")
    folders = [f for f in os.listdir(DATA_DIR) if os.path.isdir(DATA_DIR / f)]
    for folder_name in folders:
        new_name = folder_name.replace(" ", "_")
        if folder_name != new_name:
            os.rename(DATA_DIR / folder_name, DATA_DIR / new_name)
    print("✅ Chuẩn hóa xong!")

# ==========================================
# 3. HÀM TRÍCH XUẤT (Cố định 543 Landmarks/Frame)
# ==========================================
def extract_landmarks(results, frame_idx):
    all_rows = []
    # Thứ tự chuẩn: Face (468) -> Left Hand (21) -> Pose (33) -> Right Hand (21)
    # Tổng cộng chính xác: 543 landmarks
    parts = [
        (results.face_landmarks, 468, 'face'),
        (results.left_hand_landmarks, 21, 'left_hand'),
        (results.pose_landmarks, 33, 'pose'),
        (results.right_hand_landmarks, 21, 'right_hand')
    ]
    
    for res, count, label in parts:
        if res:
            # Lấy đúng 'count' điểm đầu tiên, phòng trường hợp MediaPipe trả về dư
            for i in range(count):
                if i < len(res.landmark):
                    lm = res.landmark[i]
                    all_rows.append({
                        'frame': frame_idx, 'type': label, 'landmark_index': i,
                        'x': lm.x, 'y': lm.y, 'z': lm.z
                    })
                else:
                    # Nếu thiếu điểm (hiếm gặp), điền NaN
                    all_rows.append({
                        'frame': frame_idx, 'type': label, 'landmark_index': i,
                        'x': np.nan, 'y': np.nan, 'z': np.nan
                    })
        else:
            # Điền NaN nếu không phát hiện được bộ phận
            for i in range(count):
                all_rows.append({
                    'frame': frame_idx, 'type': label, 'landmark_index': i,
                    'x': np.nan, 'y': np.nan, 'z': np.nan
                })
    return all_rows
# ==========================================
# 4. HÀM XỬ LÝ 1 VIDEO
# ==========================================
def process_single_video(video_path, output_path):
    mp_holistic = mp.solutions.holistic
    # model_complexity=2 cho độ chính xác cao nhất trên RTX 5080
    with mp_holistic.Holistic(
        static_image_mode=False, 
        model_complexity=2, 
        refine_face_landmarks=True
    ) as holistic:
        
        cap = cv2.VideoCapture(str(video_path))
        video_data = []
        frame_idx = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(image_rgb)
            
            frame_rows = extract_landmarks(results, frame_idx)
            video_data.extend(frame_rows)
            
            frame_idx += 1
        
        cap.release()
        
        if video_data:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            df = pd.DataFrame(video_data)
            # Sắp xếp để đảm bảo lệnh reshape ở bước train không bị lệch index
            df = df.sort_values(['frame', 'type', 'landmark_index'])
            df.to_parquet(output_path, engine="pyarrow")
            return True
    return False

# ==========================================
# 5. CHƯƠNG TRÌNH CHÍNH
# ==========================================
if __name__ == "__main__":
    rename_folders()
    
    video_files = list(DATA_DIR.rglob("*.mp4"))
    print(f"🎥 Tìm thấy: {len(video_files)} video. Đang xử lý...")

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
                print(f"❌ Lỗi: {e}")

    print(f"✅ Hoàn thành! Kết quả tại: {OUTPUT_DIR}")