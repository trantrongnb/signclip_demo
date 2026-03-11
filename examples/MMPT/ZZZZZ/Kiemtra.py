import os
import re

# Đường dẫn tuyệt đối đến file configs.py của fairseq
# Dựa trên log của bạn: /home/iec/disk2/TrongTV/signclip_demo/fairseq/fairseq/dataclass/configs.py
TARGET_FILE = "/home/iec/disk2/TrongTV/signclip_demo/fairseq/fairseq/dataclass/configs.py"

def patch_file():
    if not os.path.exists(TARGET_FILE):
        print(f"❌ Không tìm thấy file: {TARGET_FILE}")
        return

    with open(TARGET_FILE, 'r', encoding='utf-8') as f:
        content = f.read()

    print("🔍 Đang quét và sửa lỗi Dataclass...")

    # 1. Thêm import 'field' nếu chưa có
    if "from dataclasses import dataclass, field" not in content:
        content = content.replace("from dataclasses import dataclass", "from dataclasses import dataclass, field")
        print("   -> Đã thêm import 'field'")

    # 2. Regex để tìm và sửa lỗi:
    # Tìm:  name: Type = Type()
    # Sửa:  name: Type = field(default_factory=Type)
    # Regex giải thích:
    #   (\s+)           : Nhóm 1 - Khoảng trắng thụt đầu dòng
    #   ([a-z0-9_]+)    : Nhóm 2 - Tên biến (ví dụ: common)
    #   (\s*:\s*)       : Nhóm 3 - Dấu hai chấm và khoảng trắng
    #   ([A-Za-z0-9_]+) : Nhóm 4 - Tên Class (ví dụ: CommonConfig)
    #   (\s*=\s*)       : Nhóm 5 - Dấu bằng
    #   \4\(\)          : Tên Class lặp lại và dấu ngoặc () -> CommonConfig()
    
    pattern = r"(\s+)([a-z0-9_]+)(\s*:\s*)([A-Za-z0-9_]+)(\s*=\s*)\4\(\)"
    replacement = r"\1\2\3\4\5field(default_factory=\4)"
    
    new_content, count = re.subn(pattern, replacement, content)
    
    if count > 0:
        with open(TARGET_FILE, 'w', encoding='utf-8') as f:
            f.write(new_content)
        print(f"✅ Đã sửa thành công {count} lỗi tương thích Python 3.12!")
    else:
        print("⚠️ Không tìm thấy lỗi nào (hoặc file đã được sửa trước đó).")

if __name__ == "__main__":
    patch_file()