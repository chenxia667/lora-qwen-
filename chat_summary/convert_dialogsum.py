# convert_dialogsum.py
from datasets import load_dataset
import json
import os

# 下载 DialogSum 数据集
dataset = load_dataset("knkarthick/dialogsum")

# 定义输出目录
output_dir = "dataset"
os.makedirs(output_dir, exist_ok=True)

# 处理训练、验证、测试集
for split in ["train", "validation", "test"]:
    data = dataset[split]
    output_file = os.path.join(output_dir, f"dialogsum-{split}.jsonl")
    with open(output_file, "w", encoding="utf-8") as f:
        for item in data:
            # 字段映射：dialog -> dialogue, summary -> summary
            json_line = json.dumps({
                "dialogue": item["dialogue"],
                "summary": item["summary"]
            }, ensure_ascii=False)
            f.write(json_line + "\n")
    print(f"Saved {split} set to {output_file}")