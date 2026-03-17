import os
import shutil
import pandas as pd
import json
import kagglehub


# 1 原始csv数据集文件夹
dataset_dir = "dataset"
# 2. 遍历 CSV 文件并处理
for file_name in os.listdir(dataset_dir):
    if file_name.endswith(".csv"):
        csv_file = os.path.join(dataset_dir, file_name)
        file_name = file_name.replace(".csv", "")
        jsonl_file = os.path.join(dataset_dir, f"{file_name}.jsonl")
        print("Processing:", csv_file)
        
        # 读取 CSV
        df = pd.read_csv(csv_file)
        
        # 筛选指定语言，我们这里只使用了英语、中文、日语，三种语言。
        # df = df[df['language'].isin(['en', 'zh', 'ja'])]
        
        # 只保留 review_body 和 review_title
        df = df[['dialogue', 'summary']]
        
        # 输出到 jsonl
        with open(jsonl_file, 'w', encoding='utf-8') as f_out:
            for _, row in df.iterrows():
                json_line = json.dumps({
                    "dialogue": str(row['dialogue']),
                    "summary": str(row['summary'])
                }, ensure_ascii=False)
                f_out.write(json_line + "\n")
        
        print("Saved filtered JSONL to:", jsonl_file)

print("All CSV files processed.")
