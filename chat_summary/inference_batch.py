import json
import random
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from peft import PeftModel
from utils import *
from tqdm import tqdm
import argparse
from nltk.translate.bleu_score import sentence_bleu

def load_model(model_name, lora_path=None):
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto"
    ).eval()

    if lora_path:
        model = PeftModel.from_pretrained(model, lora_path)
    return tokenizer, model

def generate_summary_batch(model, tokenizer, review_bodies,
                                                        max_new_tokens=1024,
                                                        min_new_tokens=0,
                                                        do_sample=False,
                                                        top_p=0.9,
                                                        temperature=0.7,
                                                        repetition_penalty=1.1):
    texts = [generate_dialogue_summary_prompt(body) for body in review_bodies]
    
    inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True).to(model.device)
    generate_config = {
        "max_new_tokens": max_new_tokens,
        "min_new_tokens": min_new_tokens,
        "do_sample": do_sample,
        "top_p": top_p,
        "temperature": temperature,
        "repetition_penalty": repetition_penalty,
    }

    with torch.no_grad():
        outputs = model.generate(**inputs, **generate_config)
    
    generates = []
    for i, input_ids in enumerate(inputs["input_ids"]):
        generated_ids = outputs[i, input_ids.shape[0]:]
        generate = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        generates.append(generate)
    return generates

def compute_bleu(reference_titles, generated_summaries, tokenizer):
    """
    计算 BLEU-1 和 BLEU-2 分数，并返回每条样本的 BLEU-1 列表
    """
    bleu1_scores = []
    bleu2_scores = []
    
    for ref, gen in zip(reference_titles, generated_summaries):
        ref_tokens = tokenizer.tokenize(ref)
        gen_tokens = tokenizer.tokenize(gen)
        
        if not ref_tokens or not gen_tokens:
            bleu1_scores.append(0.0)
            bleu2_scores.append(0.0)
            continue
        
        bleu1 = sentence_bleu([ref_tokens], gen_tokens, weights=(1.0,))
        bleu2 = sentence_bleu([ref_tokens], gen_tokens, weights=(0.5, 0.5))
        
        bleu1_scores.append(bleu1)
        bleu2_scores.append(bleu2)
    
    avg_bleu1 = sum(bleu1_scores) / len(bleu1_scores)
    avg_bleu2 = sum(bleu2_scores) / len(bleu2_scores)
    
    return avg_bleu1, avg_bleu2, bleu1_scores  # 新增返回每条 BLEU-1 分数

def batch_process(input_jsonl, output_jsonl, model_name, lora_path=None, batch_size=8, sample_size=100,
                    max_new_tokens=1024, min_new_tokens=1, do_sample=False, top_p=0.9, temperature=0.7, repetition_penalty=1.1):

    random.seed(42)
    tokenizer, model = load_model(model_name, lora_path)

    with open(input_jsonl, "r", encoding="utf-8") as fr:
        all_lines = [json.loads(line.strip()) for line in fr if line.strip()]

    sampled_data = random.sample(all_lines, min(sample_size, len(all_lines)))

    buffer = []
    buffer_data = []
    all_refs = []
    all_preds = []

    with open(output_jsonl, "w", encoding="utf-8") as fw:
        for data in tqdm(sampled_data, desc="Processing sampled data"):
            dialogue = data.get("dialogue", "")
            summary = data.get("summary", "")
            buffer.append(dialogue)
            buffer_data.append(data)
            all_refs.append(summary)

            if len(buffer) == batch_size:
                generates = generate_summary_batch(model, tokenizer, buffer,
                                                        max_new_tokens, min_new_tokens, do_sample, top_p, temperature, repetition_penalty)
                
                all_preds.extend(generates)
                for d, s in zip(buffer_data, generates):
                    d["generate"] = s
                    fw.write(json.dumps(d, ensure_ascii=False) + "\n")
                buffer = []
                buffer_data = []

        if buffer:
            generates = generate_summary_batch(model, tokenizer, buffer, max_new_tokens, min_new_tokens, do_sample, top_p, temperature, repetition_penalty)
            all_preds.extend(generates)
            for d, s in zip(buffer_data, generates):
                d["generate"] = s
                fw.write(json.dumps(d, ensure_ascii=False) + "\n")

    # 计算 BLEU 并保存每条分数
    bleu1, bleu2, bleu1_scores = compute_bleu(all_refs, all_preds, tokenizer)

    # 将每条 BLEU-1 分数写入文件（用于后续绘图）
    with open("bleu_scores.txt", "w", encoding="utf-8") as f:
        for score in bleu1_scores:
            f.write(f"{score}\n")

    print(f"Sampled {len(sampled_data)} entries")
    print(f"BLEU-1: {bleu1:.4f}, BLEU-2: {bleu2:.4f}")
    print("Individual BLEU-1 scores saved to bleu_scores.txt")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default='./dataset/samsum-test.jsonl', help="输入 JSONL 文件路径")
    parser.add_argument("--output", type=str, default="./output/inference_result.jsonl", help="输出 JSONL 文件路径")
    parser.add_argument("--model_name", type=str, default="./model_weights/Qwen/Qwen3-0.6B", help="基础模型路径")
    parser.add_argument("--lora_path", type=str, default=None, help="LoRA 权重路径（可选）")
    parser.add_argument("--batch_size", type=int, default=64, help="一次推理的批量大小")
    parser.add_argument("--sample_size", type=int, default=1280, help="随机抽样验证条数")
    parser.add_argument("--max_new_tokens", type=int, default=1024, help="生成的最大 token 数")
    parser.add_argument("--min_new_tokens", type=int, default=0, help="生成的最小 token 数")
    parser.add_argument("--do_sample", type=bool, default=False, help="是否开启采样生成")
    parser.add_argument("--top_p", type=float, default=0.9, help="top-p 采样的累积概率阈值")
    parser.add_argument("--temperature", type=float, default=0.7, help="生成温度")
    parser.add_argument("--repetition_penalty", type=float, default=1.1, help="重复惩罚系数")

    args = parser.parse_args()

    batch_process(
        input_jsonl=args.input,
        output_jsonl=args.output,
        model_name=args.model_name,
        lora_path=args.lora_path,
        batch_size=args.batch_size,
        sample_size=args.sample_size,
        max_new_tokens=args.max_new_tokens,
        min_new_tokens=args.min_new_tokens,
        do_sample=args.do_sample,
        top_p=args.top_p,
        temperature=args.temperature,
        repetition_penalty=args.repetition_penalty
    )