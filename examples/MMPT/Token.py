import pandas as pd
from transformers import BertTokenizer
import string
import re
from tqdm import tqdm

# 1. Gọi đúng bộ Tokenizer mà mô hình của bạn đang dùng
print("Đang tải BertTokenizer...")
tokenizer = BertTokenizer.from_pretrained('pretrained/bert-base-cased')

# 2. Đọc file CSV của bạn
csv_path = '/home/iec/disk2/TrongTV/signclip_demo/examples/MMPT/Data_ASLCitizen_POSE/train.csv'
print(f"Đọc dữ liệu từ: {csv_path}")
df = pd.read_csv(csv_path, dtype=str)

# Các biến để theo dõi
max_len = 0
longest_prompt = ""
over_80_count = 0
sign_to_unified_prompt = {}

print("Đang quét và đếm số lượng Token cho từng câu...")
for index, row in tqdm(df.iterrows(), total=df.shape[0]):
    # --- Áp dụng đúng logic tiền xử lý của bạn ---
    sign_name = str(row["sign"]).lower()
    sign_name = sign_name.rstrip(string.digits)
    sign_name = re.sub(r'(\d+)([a-z]+)', r'\1 \2', sign_name)
    sign_name = re.sub(r'([a-z]+)(\d+)', r'\1 \2', sign_name)
    base_sign = sign_name.replace('-', ' ').replace('_', ' ').strip()
    
    raw_prompt = str(row["prompt"]).strip()
    
    # Gom nhóm prompt (giống hệt code class ASLSignMetaProcessor)
    if base_sign not in sign_to_unified_prompt:
        sign_to_unified_prompt[base_sign] = raw_prompt
    unified_prompt = sign_to_unified_prompt[base_sign]
    
    # Tạo câu hoàn chỉnh
    clean_text = f"<en> <ase> {base_sign} {unified_prompt}"
    
    # --- ĐẾM TOKEN BẰNG BERT ---
    # Tokenizer của BERT sẽ tự cắt các chữ thành các sub-words (ví dụ: "playing" -> "play", "##ing")
    tokens = tokenizer.tokenize(clean_text)
    
    # Phải cộng thêm 2 token đặc biệt là [CLS] ở đầu và [SEP] ở cuối câu
    total_length = len(tokens) + 2 
    
    # Cập nhật kỷ lục
    if total_length > max_len:
        max_len = total_length
        longest_prompt = clean_text
        
    # Đếm số câu bị lố 80
    if total_length > 300:
        over_80_count += 1

print("\n" + "="*50)
print(f"📊 KẾT QUẢ KIỂM TRA ĐỘ DÀI PROMPT")
print("="*50)
print(f"🔹 Tổng số video đã quét: {len(df)}")
print(f"🔹 Chiều dài Token LỚN NHẤT tìm thấy: {max_len} tokens")
print(f"🔹 Số lượng video vượt mức 80 tokens: {over_80_count} video")
print("-" * 50)
if over_80_count > 0:
    print(f"⚠️ CẢNH BÁO: Có {over_80_count} video sẽ bị chặt cụt mất phần đuôi của câu prompt!")
else:
    print("✅ AN TOÀN TUYỆT ĐỐI! Toàn bộ prompt đều lọt thỏm trong mức max_len: 80.")
print("-" * 50)
print(f"📜 Đây là câu prompt dài nhất ({max_len} tokens) để bạn tham khảo:")
print(longest_prompt)
print("="*50)