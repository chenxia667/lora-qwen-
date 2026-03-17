# 对话摘要生成流程

对话摘要数据集主要用于训练模型自动把多轮聊天浓缩成简洁要点。
它广泛应用于客服工单总结、会议纪要生成、医疗对话记录整理以及智能助手的长期对话记忆管理。
.
├── dataset/                # 存放原始和划分后的训练/验证/测试数据集
├── dataset_process.py      # 数据格式转换、切分等预处理脚本
├── download_model.py       # 下载预训练模型或权重文件的脚本
├── fintune_llm.py          # 大语言模型微调主程序（训练入口）
├── inference_batch.py      # 批量推理脚本
├── model_weights/          # 存放训练后或下载得到的模型权重
├── output/                 # 推理结果、日志或中间输出文件目录
├── requirements.txt        # 项目依赖的 Python 包列表
├── readme.md               # 项目说明文档与使用指南
├── train_loss.txt          # 训练损失的文本记录文件
├── utils.py                # 公共工具函数（如日志、评估、数据处理等）

---

## 0. 环境安装

请确保已安装 Python ≥ 3.10，并创建虚拟环境：
### 配置代理（国内网络访问不了huggingface）
source /etc/network_turbo

### 安装环境
```bash
pip install -r requirements.txt
```

> requirements.txt 中包含 `transformers`, `torch`, `peft`, `datasets`, `rouge_score` 等依赖。

---

## 1. 数据下载及处理(我已经下载好了)

对话摘要数据集来源：Kaggle 平台：[Samsum Dataset Text summarization](https://www.kaggle.com/datasets/nileshmalode1/samsum-dataset-text-summarization/data)

### 运行方式
运行以下命令处理数据,将原始的csv数据格式更改为jsonl格式：

```bash
python3 dataset_process.py
```

处理后，生成训练集、验证集和测试集：

| 数据集 | 样本数量    |
| --- | ------- |
| 训练集 | 14,732 |
| 验证集 | 817  |
| 测试集 | 818  |


```json
{
  "dialogue": "Hannah: Hey, do you have Betty's number?
                    Amanda: Lemme check
                    Hannah: <file_gif>
                    Amanda: Sorry, can't find it.
                    Amanda: Ask Larry
                    Amanda: He called her last time we were at the park together
                    Hannah: I don't know him well
                    Hannah: <file_gif>
                    Amanda: Don't be shy, he's very nice
                    Hannah: If you say so..
                    Hannah: I'd rather you texted him
                    Amanda: Just text him 🙂
                    Hannah: Urgh.. Alright
                    Hannah: Bye
                    Amanda: Bye bye",
  "summary": "Hannah needs Betty's number but Amanda doesn't have it. She needs to contact Larry."
}
```

* `dialogue`：对话内容
* `summary`：对话摘要

---

## 2. 模型权重下载

项目使用预训练模型 `Qwen/Qwen3-0.6B`，方便快速学习，也可根据算力选择更大模型。

```bash
python3 download_model.py
```

模型文件结构示例：

```
├── LICENSE
├── README.md
├── config.json
├── configuration.json
├── generation_config.json
├── merges.txt
├── model.safetensors      # 模型权重 (~1.5G)
├── tokenizer.json
├── tokenizer_config.json
└── vocab.json
```

> `model.safetensors` 为模型权重，其余文件用于 tokenizer 配置和模型生成参数。

---
## 3. 更改地方
### fintune_llm

#### 数据
```python
parser.add_argument("--data_path", type=str, default="./dataset/samsum-train.jsonl", help="训练数据路径")
```

将：

* `review_body` ➜ `dialogue`
* `review_title` ➜ `summary`

#### 更改 prompt

将：

* `generate_summary_prompt_tmp0` ➜ `generate_dialogue_summary_prompt`

---

### inference_batch.py 文件

```python
parser.add_argument("--input", type=str, default='./dataset/samsum-test.jsonl', help="输入 JSONL 文件路径")
```

将：

* `review_body` ➜ `dialogue`
* `review_title` ➜ `summary`
* `generate_summary_prompt_tmp0` ➜ `generate_dialogue_summary_prompt`
* `summary` ➜ `generate`

## 4. 模型微调

此脚本用于对大语言模型进行LoRA微调，支持通过命令行参数灵活调整训练超参数。

### 运行方式

```bash
python3 fintune_llm.py \
    --model_path ./model_weights/Qwen/Qwen3-0.6B \
    --data_path ./dataset/samsum-train.jsonl \
    --output_dir ./output \
    --batch_size 8 \
    --gradient_accumulation_steps 4 \
    --logging_steps 10 \
    --epochs 5 \
    --save_steps 100 \
    --learning_rate 1e-4 \
    --use_lora True
```

### 参数说明

| 参数                              | 类型    | 默认值                               | 说明               |
| ------------------------------- | ----- | --------------------------------- | ---------------- |
| `--model_path`                  | str   | `./model_weights/Qwen/Qwen3-0.6B` | 预训练模型路径          |
| `--data_path`                   | str   | `./dataset/samsum-train.jsonl`           | 训练数据路径           |
| `--output_dir`                  | str   | `./output`                        | 模型保存路径           |
| `--batch_size`                  | int   | 12                                | 每个设备训练的batch大小   |
| `--gradient_accumulation_steps` | int   | 4                                 | 梯度累积步数，模拟更大batch |
| `--logging_steps`               | int   | 10                                | 日志记录步数，用于监控训练状态  |
| `--epochs`                      | int   | 3                                 | 训练轮数             |
| `--save_steps`                  | int   | 100                               | 保存检查点间隔          |
| `--learning_rate`               | float | 1e-4                              | 学习率              |
| `--sample_size`                 | int   | 60000                             | 数据采样大小，可选        |
| `--use_lora`                    | bool  | True                              | 是否启用LoRA微调       |


* 可根据显存调整 `batch_size` 和 `gradient_accumulation_steps`。
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 580.105.08             Driver Version: 580.105.08     CUDA Version: 13.0     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA GeForce RTX 4090        On  |   00000000:57:00.0 Off |                  Off |
|  0%   33C    P2            210W /  450W |   14027MiB /  24564MiB |     50%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|    0   N/A  N/A            3070      C   python                                14018MiB |
+-----------------------------------------------------------------------------------------+

---

## 5. 模型推理

### 运行方式

对整个测试集进行批量推理，并计算 ROUGE 评估指标。

### 运行方式

```bash
python3 inference_batch.py \
    --input ./dataset/samsum-test.jsonl \
    --output ./output/inference_result.jsonl \
    --lora_path ./output/checkpoint-2000 \
    --model_name ./model_weights/Qwen/Qwen3-0.6B
```


### 参数说明

| 参数                     | 类型    | 默认值                               | 说明                                              |
| ---------------------- | ----- | --------------------------------- | ----------------------------------------------- |
| `--input`              | str   | `./dataset/samsum-test.jsonl`            | 输入 JSONL 文件，每行包含 `review_body` 和 `review_title` |
| `--output`             | str   | `inference_result.jsonl`          | 输出 JSONL 文件，每条记录增加 `summary` 字段                 |
| `--model_name`         | str   | `./model_weights/Qwen/Qwen3-0.6B` | 基础模型路径                                          |
| `--lora_path`          | str   | None                              | LoRA 权重路径（可选）                                   |
| `--batch_size`         | int   | 64                                | 一次推理的批量大小                                       |
| `--sample_size`        | int   | 640                               | 随机抽样验证条数                                        |
| `--max_new_tokens`     | int   | 64                                | 生成的最大 token 数                                   |
| `--min_new_tokens`     | int   | 0                                 | 生成的最小 token 数                                   |
| `--do_sample`          | bool  | False                             | 是否启用随机采样生成（启用时使用 `--do_sample`）                 |
| `--top_p`              | float | 0.9                               | top-p 采样的累积概率阈值                                 |
| `--temperature`        | float | 0.7                               | 控制生成文本的创造性                                      |
| `--repetition_penalty` | float | 1.1                               | 重复惩罚系数                                          |

---

### 输出示例

输出文件为 JSONL 格式，每条数据增加 `summary` 字段：


```json
{
  "dialogue": "Hannah: Hey, do you have Betty's number?
                    Amanda: Lemme check
                    Hannah: <file_gif>
                    Amanda: Sorry, can't find it.
                    Amanda: Ask Larry
                    Amanda: He called her last time we were at the park together
                    Hannah: I don't know him well
                    Hannah: <file_gif>
                    Amanda: Don't be shy, he's very nice
                    Hannah: If you say so..
                    Hannah: I'd rather you texted him
                    Amanda: Just text him 🙂
                    Hannah: Urgh.. Alright
                    Hannah: Bye
                    Amanda: Bye bye",
  "summary": "Hannah needs Betty's number but Amanda doesn't have it. She needs to contact Larry.",
  "generate":"Hannah wants Betty’s phone number, but Amanda doesn’t have it and suggests contacting Larry instead."
}
```

* `dialogue`：对话内容
* `summary`：对话摘要
* `generate`: LLM生成内容

终端输出 ROUGE 结果示例：

```
Sampled 1280 entries
BLEU-1: 0.0561, BLEU-2: 0.0258
```