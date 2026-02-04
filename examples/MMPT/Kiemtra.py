import os
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# Đường dẫn tới thư mục chứa file parquet đã sinh ra
OUTPUT_DIR = Path("/home/iec/TrongTV/fairseq/examples/MMPT/Output_parquet")

def validate_parquet_files(directory):
    files = list(directory.rglob("*.parquet"))
    print(f"🔍 Đang kiểm tra {len(files)} file parquet...")
    
    error_files = []
    
    for file_path in tqdm(files):
        try:
            df = pd.read_parquet(file_path)
            
            # 1. Kiểm tra số lượng landmarks mỗi frame
            num_frames = df['frame'].nunique()
            total_rows = len(df)
            
            # Tính toán số landmark mỗi frame (kỳ vọng là 543)
            landmarks_per_frame = total_rows / num_frames if num_frames > 0 else 0
            
            if landmarks_per_frame != 543:
                error_files.append({
                    "file": str(file_path),
                    "reason": f"Sai số lượng landmarks: {landmarks_per_frame} (Kỳ vọng: 543)",
                    "total_rows": total_rows,
                    "frames": num_frames
                })
                
            # 2. Kiểm tra sự hiện diện của các cột bắt buộc
            required_cols = {'frame', 'type', 'landmark_index', 'x', 'y', 'z'}
            if not required_cols.issubset(df.columns):
                error_files.append({
                    "file": str(file_path),
                    "reason": f"Thiếu cột. Hiện có: {list(df.columns)}"
                })
                
        except Exception as e:
            error_files.append({"file": str(file_path), "reason": f"Lỗi đọc file: {str(e)}"})

    # Hiển thị kết quả
    if not error_files:
        print("\n✅ Tuyệt vời! Tất cả các file đều đúng định dạng (543 landmarks/frame).")
        print("🚀 Bạn có thể bắt đầu huấn luyện ngay bây giờ.")
    else:
        print(f"\n❌ Phát hiện {len(error_files)} file bị lỗi:")
        for err in error_files:
            print(f"- {err['file']}: {err['reason']}")
            
    return error_files

if __name__ == "__main__":
    validate_parquet_files(OUTPUT_DIR)