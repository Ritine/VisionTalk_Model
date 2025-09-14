import json
import os
import re
import subprocess
from pathlib import Path
import shutil
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import argparse
from tqdm import tqdm
from datetime import timedelta


parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="recipe_multi_step_localization",
                    choices=["recipe_multi_step_localization", "recipe_rough_step_localization",
                             "ingredient_ingredient_adding_localization", "recipe_step_localization",
                             "fine_grained_action_localization", "recipe_prep_localization",
                             "ingredient_ingredients_order", "ingredient_ingredient_weight"]
                    )
parser.add_argument("--multi_video", action='store_true')
parser.add_argument("--wobbox", action='store_true')

parser.add_argument("--video_segment", type=str, default="full",
                   choices=["full", "segment", "interval"])
parser.add_argument("--video_merge_strategy", type=str, default="multi_input",
                   choices=["concat", "multi_input"])
parser.add_argument("--chunk_video", action='store_true',
                   help="是否将视频分块处理")
parser.add_argument("--chunk_duration", type=int, default=10,        # 10
                   help="视频分块时长（分钟）")
parser.add_argument("--hd_epic_vqa_annotations", type=str, default="/mnt/data_3/home_aiglasses/hd-epic-annotations/vqa-benchmark/")
parser.add_argument("--hd_epic_database", type=str, default="/mnt/data_3/home_aiglasses/HD-EPIC/")
parser.add_argument("--inference_percentage", type=int, default=100,
                    help="Percentage of samples to use for inference (0-100). Default is 100.")
parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
parser.add_argument("--print_intermediate", action="store_true",
                    help="Print intermediate question and prediction for each sample.")
parser.add_argument("--task_name", type=str, default="PreprocessedVideos")
parser.add_argument("--voting_ensemble", type=str, default="")

args = parser.parse_args()

task = args.task
model_name = args.base_model
HD_EPIC_database = args.hd_epic_database
preprocessed_videos_base = os.path.join(HD_EPIC_database, args.task_name)
# 配置路径
if args.wobbox:
    input_json_path = os.path.join(preprocessed_videos_base, f"{task}/{task}.json")
else:
    input_json_path = os.path.join(args.hd_epic_vqa_annotations, f"{task}.json")
output_dir = os.path.join(preprocessed_videos_base, f"{task}")
narration_dir = os.path.join(output_dir, "narration")
temp_dir = Path("/tmp/thinking_video_segments")


# 初始化模型和处理器
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    attn_implementation="flash_attention_2",
    device_map="auto",
)
processor = AutoProcessor.from_pretrained(model_name)


# 创建目录
os.makedirs(narration_dir, exist_ok=True)
temp_dir.mkdir(parents=True, exist_ok=True)

# 加载原始数据
with open(input_json_path, "r") as f:
    data = json.load(f)

# 计算需要推理的样本数量
total_samples = len(data)
clamped_percentage = max(0, min(100, args.inference_percentage))
num_samples_to_process = int(total_samples * (clamped_percentage / 100.0))

print(f"Total samples available: {total_samples}")
print(f"Processing {num_samples_to_process} samples ({clamped_percentage}%) for inference...")

def split_video_into_chunks(input_path, chunk_duration_min=10):
    """将视频按指定时长分割成多个片段"""
    chunk_duration = chunk_duration_min * 60  # 转换为秒
    duration = get_video_duration(input_path)

    chunks = []
    start = 0
    while start < duration:
        end = min(start + chunk_duration, duration)
        chunk_name = f"{Path(input_path).stem}_chunk_{len(chunks)}.mp4"
        output_path = temp_dir / chunk_name

        # 使用ffmpeg精确切割
        command = [
            'ffmpeg', '-y',
            '-ss', str(start),
            '-i', input_path,
            '-t', str(end - start),
            '-c', 'copy',
            '-c:v', 'libx264',
            str(output_path)
        ]
        subprocess.run(command, check=True, stderr=subprocess.DEVNULL)

        chunks.append({
            "path": output_path,
            "start": start,
            "end": end
        })
        start = end
    return chunks


def process_video_chunks(original_path, args):
    """处理视频分块"""
    if not args.chunk_video:
        return [{"path": Path(original_path), "start": 0, "end": get_video_duration(original_path)}]

    return split_video_into_chunks(original_path, args.chunk_duration)


def parse_time(time_str):
    """将时间字符串转换为秒数"""
    h, m, s = time_str.split(":")
    s, ms = s.split(".")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def extract_segments(choice_str):
    """从选项字符串中提取时间段"""
    segments = []
    time_matches = re.findall(r"<TIME (.*?) video 1>", choice_str)
    for i in range(0, len(time_matches), 2):
        start = parse_time(time_matches[i])
        end = parse_time(time_matches[i + 1])
        segments.append((start, end))
    return segments


def trim_video(input_path, output_path, start, end):
    """使用ffmpeg剪切视频片段"""
    duration = end - start
    command = [
        'ffmpeg',
        '-y',
        '-ss', str(start),
        '-i', input_path,
        '-t', str(duration),
        '-c', 'copy',
        '-c:v', 'libx264',
        output_path
    ]
    subprocess.run(command, check=True, stderr=subprocess.DEVNULL)


def generate_video_narration(video_path):
    """使用Qwen生成视频描述"""
    try:
        messages = [{
            "role": "user",
            "content": [
                {"type": "video", "video": str(video_path)},
                {"type": "text", "text": "Describe in detail the cooking steps that take place in this video; answers need to be concise and clear, directly describing the action itself."}
            ]
        }]

        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)

        # 处理输入
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to("cuda")

        generated_ids = model.generate(**inputs, max_new_tokens=128)
        generated_ids = [ids[len(input_ids):] for input_ids, ids in zip(inputs.input_ids, generated_ids)]
        output_text = processor.batch_decode(
            generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        return output_text.replace('\n', ' ')
    except Exception as e:
        print(f"生成描述失败: {str(e)}")
        return "无法生成描述"


def extract_target_time(question_text):
    """从问题中提取目标时间点"""
    match = re.search(r"shown in (\d+:\d+:\d+\.\d+)", question_text)
    if not match:
        return None
    return parse_time(match.group(1))


def get_video_duration(input_path):
    """获取视频总时长（秒）"""
    result = subprocess.run([
        'ffprobe',
        '-v', 'error',
        '-show_entries', 'format=duration',
        '-of', 'default=noprint_wrappers=1:nokey=1',
        input_path
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return float(result.stdout)


def process_video_segment(original_path, question_text, segment_duration):
    """处理视频片段并返回(处理后的路径, 时间偏移量)"""
    target_time = extract_target_time(question_text)
    if not target_time:
        return original_path, 0  # 返回原路径和0偏移量

    # 计算截取区间
    video_duration = get_video_duration(original_path)
    start_time = max(target_time - segment_duration, 0)
    end_time = min(target_time + segment_duration, video_duration)
    duration = end_time - start_time

    # 生成临时文件名
    output_path = temp_dir / f"{Path(original_path).stem}_trimmed_{start_time:.1f}-{end_time:.1f}.mp4"

    if not output_path.exists():
        trim_video(original_path, output_path, start_time, duration)

    # 计算新视频中的相对时间（原时间点 - 片段开始时间）
    time_offset = target_time - start_time
    return output_path, time_offset


def process_video_interval(original_path, start_time, end_time):
    """处理指定时间区间的视频片段"""
    duration = end_time - start_time
    output_path = temp_dir / f"{Path(original_path).stem}_interval_{start_time:.1f}-{end_time:.1f}.mp4"

    if not output_path.exists():
        trim_video(original_path, output_path, start_time, duration)

    return output_path, duration


def process_multi_videos(q_data, args):
    """处理多视频输入"""
    video_entries = [v for k, v in q_data['inputs'].items() if k.startswith('video ')]
    processed_paths = []
    temp_files = []
    time_offset = 0

    for idx, video_info in enumerate(video_entries):
        video_id = video_info['id']
        dir_part = video_id.split('-')[0]
        original_path = f"/mnt/data_3/home_aiglasses/HD-EPIC/Videos/{dir_part}/{video_id}.mp4"

        if args.video_segment == "segment":
            path, offset = process_video_segment(original_path, q_data['question'], args.segment_duration)
            if idx == 0:  # 只调整第一个视频的时间偏移
                time_offset = offset
        elif args.video_segment == "interval":
            if 'start_time' not in video_info or 'end_time' not in video_info:
                raise ValueError("视频信息缺少时间区间")
            path, _ = process_video_interval(
                original_path,
                parse_time(video_info['start_time']),
                parse_time(video_info['end_time'])
            )
        else:
            path = original_path

        processed_paths.append(path)
        if path != original_path:
            temp_files.append(path)

    return processed_paths, temp_files, time_offset


def build_video_content(video_paths, merge_strategy, q_id):
    """构建视频内容并计算时间偏移"""
    if merge_strategy == "concat" and len(video_paths) > 1:
        output_path = temp_dir / f"concat_{q_id}.mp4"
        concat_path, durations = concatenate_videos(video_paths, output_path)

        # 计算累积时间偏移 [0, duration1, duration1+duration2, ...]
        time_offsets = [sum(durations[:i]) for i in range(len(durations))]
        return [concat_path], [concat_path], time_offsets
    return video_paths, [], [0]  # 非拼接模式偏移为0


def concatenate_videos(input_paths, output_path):
    """拼接多个视频文件并返回各视频时长信息"""
    durations = [get_video_duration(p) for p in input_paths]

    list_file = temp_dir / "concat_list.txt"
    with open(list_file, 'w') as f:
        for path in input_paths:
            f.write(f"file '{path}'\n")

    command = [
        'ffmpeg',
        '-y',
        '-f', 'concat',
        '-safe', '0',
        '-i', str(list_file),
        '-c', 'copy',
        str(output_path)
    ]
    result = subprocess.run(command, stderr=subprocess.PIPE)
    if result.returncode != 0:
        raise RuntimeError(f"拼接视频失败: {result.stderr.decode()}")
    return output_path, durations  # 返回拼接后的视频路径和各段时长


def seconds_to_time_str(seconds):
    """将秒数转换为HH:MM:SS.sss格式"""
    td = timedelta(seconds=seconds)
    hours, remainder = divmod(td.seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    milliseconds = td.microseconds // 1000
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"


def adjust_choices_time(choices, time_offsets):
    """将选项中的分段时间转换为拼接后的绝对时间"""
    adjusted = []
    for choice in choices:
        # 分离选项前缀（如"A. "）和内容
        prefix, content = re.match(r"([A-E]\.\s*)(.*)", choice).groups()

        # 解析所有时间段及其所属视频段
        time_segments = re.findall(r'\[V(\d+)\]\s*(\d+:\d+:\d+\.\d+)\s*-\s*(\d+:\d+:\d+\.\d+)', content)

        # 转换每个时间段
        converted_times = []
        for vid_idx, start_str, end_str in time_segments:
            vid_idx = int(vid_idx) - 1  # V1对应索引0
            offset = time_offsets[vid_idx] if vid_idx < len(time_offsets) else 0

            # 计算绝对时间
            start = parse_time(start_str) + offset
            end = parse_time(end_str) + offset

            converted_times.append(
                f"{seconds_to_time_str(start)} - {seconds_to_time_str(end)}"
            )

        # 重构选项内容
        new_content = "; ".join(converted_times)
        adjusted.append(f"{prefix}{new_content}")

    return adjusted


def get_video_chunk_specs(video_path, args):
    """获取视频分块时间方案（示例实现）"""
    # 这里需要实现你的分块逻辑，示例：
    duration = get_video_duration(video_path)  # 需要实现视频时长获取
    chunk_size = args.chunk_duration * 60        # 600 for 10 mins
    overlap = 0

    specs = []
    start = 0.0
    while start < duration:
        end = min(start + chunk_size, duration)
        specs.append({"start": round(start, 2), "end": round(end, 2)})
        start = end - overlap
    return specs


# 处理每个条目
for q_id, key in tqdm(enumerate(list(data.keys())[0:num_samples_to_process]), desc="Processing questions"):
    entry = data[key]

    try:

        if args.multi_video:
            video_paths, temp_video_files, _ = process_multi_videos(entry, args)

            # 构建视频内容并获取时间偏移信息
            final_videos, concat_files, time_offsets = build_video_content(
                video_paths, args.video_merge_strategy, q_id
            )

            # 调整选项时间戳
            adjusted_choices = adjust_choices_time(entry.get('choices', []), time_offsets)
            # adjusted_question = entry['question'] + "\n".join(adjusted_choices)
            #
            # # 构建消息内容
            # content = []
            # for video_path in final_videos:
            #     content.append({"type": "video", "video": str(video_path)})  # "max_pixels": 160 * 200
            # content.append({"type": "text", "text": adjusted_question})

            if args.video_merge_strategy == "concat":
                original_video_path = str(final_videos[0])
            if not Path(original_video_path).exists():
                print(f"视频不存在: {original_video_path}")
                continue

            for choice_idx, choice_str in enumerate(adjusted_choices):
                option_letter = chr(65 + choice_idx)  # 转换为A、B、C...
                # segments = extract_segments(choice_str)

                # 处理每个时间段
                for seg_idx, segment in enumerate(choice_str[3:].split("; "), 0):  # 从0开始编号
                    start_, end_ = segment.split(" - ")
                    start = parse_time(start_)
                    end = parse_time(end_)
                    try:
                        # 生成唯一文件名
                        base_name = f"{key}_{option_letter}_{seg_idx}"
                        temp_video_path = temp_dir / f"{base_name}.mp4"
                        narration_path = os.path.join(narration_dir, f"{base_name}.txt")

                        if os.path.exists(narration_path):
                            continue
                        else:
                            # 剪切视频
                            trim_video(original_video_path, temp_video_path, start, end)

                            # 生成描述
                            narration = generate_video_narration(temp_video_path)

                            # 保存描述结果
                            with open(narration_path, "w") as f:
                                f.write(narration)

                            os.remove(temp_video_path)

                    except Exception as e:
                        print(f"处理 {key} 选项 {option_letter} 时间段 {seg_idx} 失败: {str(e)}")
                        continue

            # 清理临时文件
            for f in temp_video_files + concat_files:
                if Path(f).exists():
                    os.remove(f)

        if args.chunk_video:
            try:
                video_id = entry["inputs"]["video 1"]["id"]
                video_prefix = video_id.split("-")[0]
                original_video_path = f"/mnt/data_3/home_aiglasses/HD-EPIC/Videos/{video_prefix}/{video_id}.mp4"

                if not Path(original_video_path).exists():
                    print(f"视频不存在: {original_video_path}")
                    continue

                # 预计算分块信息（不实际分割视频）
                chunk_specs = get_video_chunk_specs(original_video_path, args)  # 返回 [{"start":s, "end":e}, ...]

                # ===== 第一阶段：纯文件状态检查 =====
                need_process = False
                expected_files = []

                # 生成所有预期的narration文件路径
                for spec in chunk_specs:
                    base_name = f"{key}_chunk_{spec['start']:.0f}-{spec['end']:.0f}"
                    narration_path = os.path.join(narration_dir, f"{base_name}.txt")
                    expected_files.append(narration_path)

                    # 快速路径：只要有一个文件不存在立即标记需要处理
                    if not os.path.exists(narration_path):
                        need_process = True
                        break

                # 如果所有文件都存在，继续验证内容有效性
                if not need_process:
                    if args.print_intermediate:
                        print(f"正在验证 {video_id} 分块描述有效性...")
                    for path in expected_files:
                        try:
                            with open(path, "r") as f:
                                if f.read().strip() in ["", "无法生成描述"]:
                                    need_process = True
                                    break
                        except Exception as e:
                            print(f"文件验证失败 {path}: {str(e)}")
                            need_process = True
                            break

                # 所有分块描述均有效则跳过
                if not need_process:
                    if args.print_intermediate:
                        print(f"视频 {video_id} 所有分块描述已就绪")
                    continue

                # ===== 第二阶段：实际分块处理 =====
                print(f"开始处理视频分块 {video_id}...")

                # 处理视频分块
                video_chunks = process_video_chunks(original_video_path, args)

                # 处理每个分块
                for chunk in video_chunks:
                    chunk_path = chunk["path"]
                    start_time = chunk["start"]
                    end_time = chunk["end"]

                    # 生成唯一文件名
                    base_name = f"{key}_chunk_{start_time:.0f}-{end_time:.0f}"
                    narration_path = os.path.join(narration_dir, f"{base_name}.txt")

                    if os.path.exists(narration_path):
                        continue

                    try:
                        # 生成描述
                        narration = generate_video_narration(chunk_path)

                        # 保存描述结果
                        with open(narration_path, "w") as f:
                            f.write(narration)

                        # 删除临时分块视频（保留原始视频）
                        if args.chunk_video and chunk_path.exists():
                            os.remove(chunk_path)

                    except Exception as e:
                        print(f"处理分块 {chunk_path} 失败: {str(e)}")
                        continue

            except Exception as e:
                print(f"处理 {key} 失败: {str(e)}")
                continue

        else:

            video_id = entry["inputs"]["video 1"]["id"]
            video_prefix = video_id.split("-")[0]
            original_video_path = f"/mnt/data_3/home_aiglasses/HD-EPIC/Videos/{video_prefix}/{video_id}.mp4"

            if not Path(original_video_path).exists():
                print(f"视频不存在: {original_video_path}")
                continue

            # 遍历所有选项
            for choice_idx, choice_str in enumerate(entry["choices"]):
                option_letter = chr(65 + choice_idx)  # 转换为A、B、C...
                segments = extract_segments(choice_str)

                # 处理每个时间段
                for seg_idx, (start, end) in enumerate(segments, 0):  # 从0开始编号
                    try:
                        # 生成唯一文件名
                        base_name = f"{key}_{option_letter}_{seg_idx}"
                        temp_video_path = temp_dir / f"{base_name}.mp4"
                        narration_path = os.path.join(narration_dir, f"{base_name}.txt")

                        if os.path.exists(narration_path):
                            continue
                        else:
                            # 剪切视频
                            trim_video(original_video_path, temp_video_path, start, end)

                            # 生成描述
                            narration = generate_video_narration(temp_video_path)

                            # 保存描述结果
                            with open(narration_path, "w") as f:
                                f.write(narration)

                            os.remove(temp_video_path)

                    except Exception as e:
                        print(f"处理 {key} 选项 {option_letter} 时间段 {seg_idx} 失败: {str(e)}")
                        continue

    except Exception as e:
        print(f"处理 {key} 失败: {str(e)}")
        continue

    # break

# 保存修改后的数据
output_json_path = os.path.join(output_dir, "reformatted_questions_narration.json")
with open(output_json_path, "w") as f:
    json.dump(data, f, indent=4, ensure_ascii=False)


# 清理临时目录
# shutil.rmtree(temp_dir)