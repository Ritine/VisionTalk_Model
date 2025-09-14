import json
import os
import re
from PIL import Image
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import argparse
import subprocess
from tqdm import tqdm

# 配置参数解析
parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="3d_perception_fixture_location",
                    choices=["3d_perception_fixture_interaction_counting", "3d_perception_object_contents_retrieval",
                             "3d_perception_object_location", "object_motion_object_movement_counting",
                             "object_motion_object_movement_itinerary", "object_motion_stationary_object_localization"]
                    )
parser.add_argument("--hd_epic_vqa_annotations", type=str, default="/mnt/data_3/home_aiglasses/hd-epic-annotations/vqa-benchmark/")
parser.add_argument("--hd_epic_database", type=str, default="/mnt/data_3/home_aiglasses/HD-EPIC/")
parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
parser.add_argument("--print_intermediate", action="store_true",
                    help="Print intermediate question and prediction for each sample.")
parser.add_argument("--inference_percentage", type=int, default=100,
                    help="Percentage of samples to use for inference (0-100). Default is 100.")
parser.add_argument("--task_name", type=str, default="PreprocessedVideos")
parser.add_argument("--voting_ensemble", type=str, default="")

args = parser.parse_args()

model_name = args.base_model

# 初始化模型和处理器
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    attn_implementation="flash_attention_2",
    device_map="auto",
)
processor = AutoProcessor.from_pretrained(model_name)

task = args.task
json_dir = args.hd_epic_vqa_annotations
HD_EPIC_database = args.hd_epic_database
# 路径配置
input_json_path = os.path.join(json_dir, f"{task}.json")
preprocessed_videos_base = os.path.join(HD_EPIC_database, args.task_name)
image_base_dir = os.path.join(preprocessed_videos_base, f"{task}/images")
output_dir = os.path.join(os.path.join(preprocessed_videos_base, f"{task}"))
narration_dir = os.path.join(output_dir, "narration")
os.makedirs(narration_dir, exist_ok=True)

print('\n', "Task:", task, "Model:", model_name, "Inference Percentage:", args.inference_percentage, '\n')

# 加载原始数据
with open(input_json_path, "r") as f:
    data = json.load(f)

# 计算需要推理的样本数量
total_samples = len(data)
clamped_percentage = max(0, min(100, args.inference_percentage))
num_samples_to_process = int(total_samples * (clamped_percentage / 100.0))

print(f"Total samples available: {total_samples}")
print(f"Processing {num_samples_to_process} samples ({clamped_percentage}%) for inference...")

def extract_bbox_coordinates(question):
    """从问题中提取BBOX坐标"""
    match = re.search(r"<BBOX (.*?)>", question)
    if not match:
        return None
    return list(map(float, match.group(1).split()))


def generate_narration(image_path, bbox_coords):
    """使用Qwen生成物体描述"""
    try:
        with Image.open(image_path) as img:
            width, height = img.size
    except Exception as e:
        print(f"Error opening image: {e}")
        return None

    # 坐标归一化
    # x1, y1, x2, y2 = bbox_coords
    # x1_norm = x1 / width
    # y1_norm = y1 / height
    # x2_norm = x2 / width
    # y2_norm = y2 / height

    x1_norm, y1_norm, x2_norm, y2_norm = bbox_coords

    # 构造prompt
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image_path},
            {"type": "text",
             "text": f"<box>{x1_norm},{y1_norm},{x2_norm},{y2_norm}</box> What is this object? Answer with simple noun only."}
        ]
    }]

    # 处理输入
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    vision_inputs, _ = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=vision_inputs,
        padding=True,
        return_tensors="pt"
    ).to(model.device)

    # 生成回答
    generated_ids = model.generate(**inputs, max_new_tokens=20)
    response = processor.batch_decode(generated_ids[:, inputs.input_ids.shape[1]:],
                                      skip_special_tokens=True)[0].strip().lower()

    # 清理响应
    # return re.sub(r"[^a-z ]", "", response).split()[-1]  # 提取最后一个有效单词
    if args.print_intermediate:
        print(response)
    return response

all_keys = list(data.keys())

# 处理每个条目
for key in tqdm(all_keys[0:num_samples_to_process], desc="Inferencing"):
    entry = data[key]
    narration_path = os.path.join(narration_dir, f"{key}.txt")

    # 如果narration已存在，直接读取
    if os.path.exists(narration_path):
        with open(narration_path, "r") as f:
            narration = f.read().strip()
        if args.print_intermediate:
            print(f"Loaded existing narration for {key}: {narration}")
    else:
        # 获取图片路径
        image_path = os.path.join(image_base_dir, f"{key}.png")
        if not os.path.exists(image_path):
            print(f"Image not found: {image_path}")
            continue

        # 提取BBOX坐标
        bbox_coords = extract_bbox_coordinates(entry["question"])
        if not bbox_coords:
            print(f"No BBOX found in: {key}")
            continue

        # 生成narration
        narration = generate_narration(image_path, bbox_coords)
        if not narration:
            continue

        # 保存narration
        with open(os.path.join(narration_dir, f"{key}.txt"), "w") as f:
            f.write(narration)

    # 更新问题
    entry["question"] = re.sub(
        r"(item|object) (indicated|identified) by( bounding box)? <BBOX [^>]+>",
        f"{narration}",
        entry["question"]
    )

    entry["question"] = re.sub(
        r"the (object|item) <BBOX [^>]+>",      # (?:\s*seen at <TIME [^>]+>)?
        f"{narration}",
        entry["question"]
    )

    if args.print_intermediate:
        print(entry["question"])

# 保存新数据
output_path = os.path.join(output_dir, "reformatted_questions_narration.json")
with open(output_path, "w") as f:
    json.dump(data, f, indent=4)

print("Processing completed!")

