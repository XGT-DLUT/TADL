'''多进程脚本'''
import os
import json
import time
import random
import multiprocessing
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from tqdm import tqdm
import ast

# ======================== 配置区 ========================
# OpenAI API
API_KEY = ""  # ← 替换为你的 API Key
BASE_URL = ""
MODEL = "gpt-5.6-luna"           # 模型名称
TEMPERATURE = 1e-8              # 关闭采样
SEED = 42                    # 保证可复现

# 任务配置  +
DATA_DIR = 'ASTE_G'
SYSTEM_PROMPT = "You're an expert in textual sentiment analysis."
DATASET_LIST = ['14lap', '14res', '15res', '16res']

# Prompt 模板
template = '''You are given the following nine error types:

(1) Triplet Merging: Multiple gold-standard triplets are incorrectly combined into a single predicted triplet, typically by merging multiple opinion expressions associated with the same aspect.

(2) Triplet Splitting: A single gold-standard triplet is incorrectly split into multiple predicted triplets due to redundant or fragmented extraction.

(3) Boundary Mismatch: The predicted aspect or opinion boundaries differ from those in the gold-standard triplets, including over-extension or under-extension.

(4) Pairing Mismatch: An aspect term is incorrectly associated with an opinion term, resulting in a pairing that is inconsistent with the gold-standard triplets.

(5) Polarity Mismatch: The predicted aspect and opinion terms are correct, but the sentiment polarity differs from the gold-standard label.

(6) Over-Abstraction: The model predicts overly abstract or generalized concepts instead of the specific expressions specified in the gold-standard annotations.

(7) Spelling Normalization: The model alters the surface form of an expression through spelling or morphological corrections, resulting in a mismatch with the gold-standard annotations.

(8) Abbreviation Normalization: The model converts an abbreviation into its full form or vice versa, resulting in a mismatch with the gold-standard annotations.

(9) Spurious Prediction: The model predicts an additional triplet that does not correspond to any gold-standard triplet and cannot be explained by any of the preceding error types.

Given the following information:

Original review: {review}
Gold-standard triplets: {triplets}
All predicted triplets: {pred_triplets}
Target incorrect triplet: {pred_triplet}

Identify the error type that best describes the target incorrect triplet. If multiple error types appear applicable, select the most specific one. Assign Spurious Prediction only when none of the preceding error types applies.

Output only the corresponding error type number (e.g., 1). Do not provide any explanation or additional text.'''


omission_template = '''Given the following information:

Original review: {review}
Gold-standard triplets: {triplets}
Predicted triplets: {pred_triplets}
Target unmatched gold-standard triplet: {gold_triplet}

Determine whether the target gold-standard triplet is genuinely omitted or has a corresponding prediction that fails exact matching due to extraction errors.

(1) Triplet Omission: The target gold-standard triplet is entirely overlooked, with no corresponding triplet in the predicted results.

(2) Incorrect Extraction: The target gold-standard triplet has one or more corresponding predicted triplets but fails exact matching due to triplet merging, triplet splitting, boundary mismatch, pairing mismatch, polarity mismatch, over-abstraction, spelling normalization, or abbreviation normalization. This also includes cases where the predicted triplet is semantically equivalent to the target triplet but differs in its surface form.

Output only 1 or 2. Do not provide any explanation or additional text.'''


# ======================== 工具函数 ========================
def init_worker():
    from openai import OpenAI
    global client
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

def lowerize(x):
    # 递归把 list/tuple/dict 里的字符串转小写
    if isinstance(x, str):
        return x.strip().lower()
    if isinstance(x, list):
        return [lowerize(i) for i in x]
    if isinstance(x, tuple):
        return tuple(lowerize(i) for i in x)
    if isinstance(x, dict):
        return {lowerize(k): lowerize(v) for k, v in x.items()}
    return x

def judge(prompt):
    completion = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        stream=False,
        temperature=TEMPERATURE,
        seed=SEED,
    )
    return completion.choices[0].message.content.strip()


def worker(args):
    dataset, output_file, data_chunk = args
    results = []

    for record_id, data in data_chunk:
        review = data["input"]
        triplets = data["label"]
        response = data["response"]
        gold_by_key = {tuple(lowerize(t)): t for t in triplets}
        pred_by_key = {tuple(lowerize(t)): t for t in response}
        context = {
            "review": review,
            "triplets": json.dumps(triplets, ensure_ascii=False),
            "pred_triplets": json.dumps(response, ensure_ascii=False),
        }

        for key, target in pred_by_key.items():
            if key in gold_by_key:
                continue
            prompt = template.format(
                **context, pred_triplet=json.dumps(target, ensure_ascii=False),
            )
            try:
                error = judge(prompt)
                if error not in {"1", "2", "3", "4", "5", "6", "7", "8", "9"}:
                    raise ValueError(f"Invalid error type: {error!r}")
            except Exception as e:
                error = f"[ERROR] {e}"
            results.append({
                "id": record_id,
                "error": error,
                "target_triplet": target,
                "gold_label": triplets,
                "response": data["response_text"],
            })

        for key, target in gold_by_key.items():
            if key in pred_by_key:
                continue
            prompt = omission_template.format(
                **context, gold_triplet=json.dumps(target, ensure_ascii=False),
            )
            try:
                decision = judge(prompt)
                if decision not in {"1", "2"}:
                    raise ValueError(f"Invalid omission decision: {decision!r}")
            except Exception as e:
                logging.warning(
                    "%s record %s: omission judgment failed for %r: %s",
                    dataset, record_id, target, e,
                )
                continue
            if decision == "1":
                results.append({
                    "id": record_id,
                    "error": "10",
                    "target_triplet": target,
                    "gold_label": triplets,
                    "response": data["response_text"],
                })

    with open(output_file, 'w', encoding='utf8') as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')


# ======================== 主任务函数 ========================
def load_tasks(data_path, test_path):
    with open(data_path, encoding="utf-8") as f:
        predictions = json.load(f)
    with open(test_path, encoding="utf-8") as f:
        reviews = [json.loads(line) for line in f if line.strip()]

    if len(predictions) != len(reviews):
        raise ValueError(f"{data_path}: {len(predictions)} predictions for {len(reviews)} test records")

    tasks = []
    for record_id, (prediction, review) in enumerate(zip(predictions, reviews), 1):
        fields = {key.strip(): value for key, value in prediction.items()}
        triplets = json.loads(review["label"]) if isinstance(review["label"], str) else review["label"]
        predicted_gold = ast.literal_eval(fields["label"])
        if {tuple(lowerize(t)) for t in predicted_gold} != {tuple(lowerize(t)) for t in triplets}:
            raise ValueError(f"{data_path}: gold labels differ from {test_path} at record {record_id}")
        tasks.append((record_id, {
            "input": review["input"],
            "label": triplets,
            "response": ast.literal_eval(fields["predict_final"]),
            "response_text": fields["predict_final"],
        }))
    return tasks


def get_response(dataset):
    print(f"\n📘 Processing dataset: {dataset}")
    dataset_dir = os.path.join(DATA_DIR, dataset)
    data_path = os.path.join(dataset_dir, "gpt4o_TADL_predict.json")
    output_path = os.path.join(dataset_dir, "gpt4o_TADL_test_error.jsonl")
    tasks = load_tasks(data_path, os.path.join(dataset_dir, "test.jsonl"))
    run_tasks(dataset, tasks, output_path)


def run_tasks(dataset, tasks, output_path):
    if not tasks:
        raise ValueError(f"{dataset}: no tasks to evaluate")
    # 分块并行
    cpu_count = multiprocessing.cpu_count()
    num_chunks = min(cpu_count, len(tasks))
    chunk_size = (len(tasks) + num_chunks - 1) // num_chunks
    chunks = [tasks[i * chunk_size:(i + 1) * chunk_size] for i in range(num_chunks)]
    start_time = time.time()
    output_path = Path(output_path)
    with TemporaryDirectory(dir=output_path.parent) as workdir:
        paths = [Path(workdir) / f"{i}.jsonl" for i in range(len(chunks))]
        args_list = [(dataset, path, chunk) for path, chunk in zip(paths, chunks)]
        with multiprocessing.Pool(processes=len(chunks), initializer=init_worker) as pool:
            list(tqdm(pool.imap(worker, args_list), total=len(chunks), desc=f"⏳ {dataset}"))
        merged = Path(workdir) / "merged.jsonl"
        with merged.open("wb") as target:
            for path in paths:
                target.write(path.read_bytes())
        merged.replace(output_path)

    print(f"✅ Finished: {dataset} | Records: {len(tasks)} | Time: {time.time() - start_time:.1f}s")


# ======================== 主入口 ========================
def main():
    random.seed(SEED)
    for dataset in DATASET_LIST:
        get_response(dataset)
    print("\n🎉 All datasets processed.")


if __name__ == "__main__":
    # import multiprocessing as mp
    # mp.set_start_method("spawn", force=True)
    main()

