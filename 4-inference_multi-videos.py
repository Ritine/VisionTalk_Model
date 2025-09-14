
import json
import re
import argparse
import subprocess
from pathlib import Path
from datetime import timedelta
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import torch
import os
from tqdm import tqdm # Import tqdm for progress bar
import cv2
import base64
import numpy as np # OpenCV 使用 numpy 数组
import datetime

# 配置参数解析
parser = argparse.ArgumentParser()
parser.add_argument("--video_segment", type=str, default="full",
                   choices=["full", "segment", "interval"],
                   help="使用完整视频、截取片段或指定时间区间")
parser.add_argument("--segment_duration", type=int, default=10,
                   help="截取片段的持续时间（前后各多少秒）")
parser.add_argument("--task", type=str, default="ingredient_exact_ingredient_recognition",
                   choices=["ingredient_exact_ingredient_recognition", "ingredient_ingredient_recognition",
                            "recipe_recipe_recognition", "recipe_prep_localization",
                            "recipe_step_localization"
                           ])
parser.add_argument("--video_merge_strategy", type=str, default="multi_input",
                   choices=["concat", "multi_input"],
                   help="合并视频策略：拼接(concat)或多输入(multi_input)")
parser.add_argument("--wobbox", action='store_true')

# 新增的两个参数
parser.add_argument("--start_index", type=int, default=0,
                   help="从问题列表中的哪个索引（包含）开始处理，0-based")
parser.add_argument("--end_index", type=int, default=None,
                   help="到问题列表中的哪个索引（不包含）结束处理。如果为None，则处理到列表末尾")
parser.add_argument("--hd_epic_vqa_annotations", type=str, default="/mnt/data_3/home_aiglasses/hd-epic-annotations/vqa-benchmark/")
parser.add_argument("--hd_epic_database", type=str, default="/mnt/data_3/home_aiglasses/HD-EPIC/")
parser.add_argument("--inference_percentage", type=int, default=100,
                    help="Percentage of samples to use for inference (0-100). Default is 100.")
parser.add_argument("--evaluate_accuracy", action='store_true')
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
    questions_path = os.path.join(preprocessed_videos_base, f"{task}/{task}{args.voting_ensemble}.json")
else:
    questions_path = os.path.join(preprocessed_videos_base, f"{task}/reformatted_questions_with_narration_video{args.voting_ensemble}.json")
output_dir = Path(os.path.join(preprocessed_videos_base, f"{task}/"))
TEMP_VIDEO_DIR = Path("/tmp/qwen_video_segments")
TEMP_VIDEO_DIR.mkdir(parents=True, exist_ok=True)


def concatenate_videos(input_paths, output_path):
    """拼接多个视频文件并返回各视频时长信息"""
    durations = [get_video_duration(p) for p in input_paths]

    now = datetime.datetime.now()
    timestamp_str = now.strftime("%Y%m%d_%H%M%S_%f")

    list_file = TEMP_VIDEO_DIR / f"concat_list_{timestamp_str}.txt"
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


def adjust_question_for_multi_video(question, time_offset):
    """调整多视频问题的提问方式"""
    return re.sub(
        r"(shown in )(\d+:\d+:\d+\.\d+)",
        f"\\g<1>{seconds_to_time_str(time_offset)}",
        question
    ) if time_offset > 0 else question


def build_video_content(video_paths, merge_strategy, q_id):
    """构建视频内容并计算时间偏移"""
    if merge_strategy == "concat" and len(video_paths) > 1:
        output_path = TEMP_VIDEO_DIR / f"concat_{q_id}.mp4"
        concat_path, durations = concatenate_videos(video_paths, output_path)

        # 计算累积时间偏移 [0, duration1, duration1+duration2, ...]
        time_offsets = [sum(durations[:i]) for i in range(len(durations))]
        return [concat_path], [concat_path], time_offsets
    return video_paths, [], [0]  # 非拼接模式偏移为0


def load_model():
    """加载Qwen模型和处理器"""
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(model_name)
    return model, processor


def seconds_to_time_str(seconds):
    """将秒数转换为HH:MM:SS.sss格式"""
    td = timedelta(seconds=seconds)
    hours, remainder = divmod(td.seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    milliseconds = td.microseconds // 1000
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"


def parse_choice_time(choice_str):
    """从选项字符串中解析时间区间"""
    time_matches = re.findall(r'\d+:\d+:\d+\.\d+', choice_str)
    if len(time_matches) == 2:
        return parse_time(time_matches[0]), parse_time(time_matches[1])
    return None, None


def process_video_interval(original_path, start_time, end_time):
    """处理指定时间区间的视频片段"""
    duration = end_time - start_time
    output_path = TEMP_VIDEO_DIR / f"{Path(original_path).stem}_interval_{start_time:.1f}-{end_time:.1f}.mp4"

    if not output_path.exists():
        trim_video(original_path, output_path, start_time, duration)

    return output_path, duration


def adjust_choices_time(choices, time_offsets):
    """将选项中的分段时间转换为拼接后的绝对时间"""
    adjusted = []
    for choice in choices:
        # 分离选项前缀（如"A. "）和内容
        prefix, content = re.match(r"([A-E]\.\s*)(.*)", choice).groups()

        # 解析所有时间段及其所属视频段
        time_segments = re.findall(r'\[V(\d+)\]\s*(\d+:\d+:\d+\.\d+)\s*-\s*(\d+:\d+:\d+\.\d+)', content)
        # 转换每个时间段
        if time_segments:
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
        else:
            return choices

        # 重构选项内容
        new_content = "; ".join(converted_times)
        adjusted.append(f"{prefix}{new_content}")

    return adjusted


def parse_time(time_str):
    """将时间字符串转换为秒数"""
    try:
        h, m, s = time_str.split(':')
        return int(h) * 3600 + int(m) * 60 + float(s)
    except:
        raise ValueError(f"Invalid time format: {time_str}")


def extract_target_time(question_text):
    """从问题中提取目标时间点"""
    match = re.search(r"shown in (\d+:\d+:\d+\.\d+)", question_text)
    if not match:
        return None
    return parse_time(match.group(1))


def trim_video(input_path, output_path, start_time, duration):
    """使用ffmpeg修剪视频"""
    command = [
        'ffmpeg',
        '-y',
        '-ss', str(max(start_time, 0)),
        '-i', input_path,
        '-t', str(duration),
        # '-avoid_negative_ts', '1',
        # '-copyts',  # 保留原始时间戳
        '-c', 'copy',
        '-c:v', 'libx264',
        output_path
    ]
    result = subprocess.run(command, stderr=subprocess.PIPE)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg error: {result.stderr.decode()}")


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
    output_path = TEMP_VIDEO_DIR / f"{Path(original_path).stem}_trimmed_{start_time:.1f}-{end_time:.1f}.mp4"

    if not output_path.exists():
        trim_video(original_path, output_path, start_time, duration)

    # 计算新视频中的相对时间（原时间点 - 片段开始时间）
    time_offset = target_time - start_time
    return output_path, time_offset


def adjust_question_time(question_text, new_time):
    """调整问题中的时间描述"""
    # 将时间格式化为 HH:MM:SS.sss
    adjusted_time = str(timedelta(seconds=new_time)).split('.')[0] + f".{int(new_time%1*1000):03d}"
    return re.sub(
        r"(shown in )(\d+:\d+:\d+\.\d+)",
        f"\\g<1>{adjusted_time}",       #  (originally at \\2)
        question_text
    )



def main():
    # 初始化
    model, processor = load_model()
    output_dir.mkdir(parents=True, exist_ok=True)

    # 加载问题数据
    print(f"Loading questions from {questions_path}...")
    with open(questions_path, 'r') as f:
        questions = json.load(f)
    print(f"Loaded {len(questions)} questions.")

    # 计算需要推理的样本数量
    total_samples = len(questions)
    clamped_percentage = max(0, min(100, args.inference_percentage))
    num_samples_to_process = int(total_samples * (clamped_percentage / 100.0))

    print(f"Total samples available: {total_samples}")
    print(f"Processing {num_samples_to_process} samples ({clamped_percentage}%) for inference...")

    # 获取问题列表并应用切片
    # questions is a dict, convert to list of items to slice
    question_items = list(questions.items())
    start_index = args.start_index
    end_index = args.end_index if args.end_index is not None else len(question_items)

    # Validate indices
    if start_index < 0 or start_index >= len(question_items):
        print(f"Warning: start_index ({start_index}) out of bounds. Resetting to 0.")
        start_index = 0
    if end_index is not None and (end_index < 0 or end_index > len(question_items)):
        print(f"Warning: end_index ({end_index}) out of bounds. Resetting to end of list.")
        end_index = len(question_items)
    if start_index >= end_index:
        print(f"Warning: start_index ({start_index}) is >= end_index ({end_index}). No questions will be processed.")
        question_items_to_process = []
    else:
        question_items_to_process = question_items[start_index:end_index]

    print(
        f"Processing questions from index {start_index} to {end_index - 1} (total {len(question_items_to_process)} questions)...")

    predictions = {}
    intermediate = []

    for q_id, q_data in tqdm(question_items_to_process[0:num_samples_to_process], desc="Processing questions"):
    # for q_id, q_data in tqdm(question_items_to_process, desc="Processing questions"):
        try:
            # 处理多视频输入（获取视频路径和临时文件）
            video_paths, temp_video_files, _ = process_multi_videos(q_data, args)

            # 构建视频内容并获取时间偏移信息
            final_videos, concat_files, time_offsets = build_video_content(
                video_paths, args.video_merge_strategy, q_id
            )

            # 调整选项时间戳
            adjusted_choices = adjust_choices_time(q_data.get('choices', []), time_offsets)
            adjusted_question = q_data['question'] + "\n".join(adjusted_choices)

            # 构建消息内容
            content = []
            for video_path in final_videos:
                content.append({"type": "video", "video": str(video_path), "fps": 1.0})       # "max_pixels": 160 * 200
            content.append({"type": "text", "text": adjusted_question})

            messages = [
                {"role": "system", "content": "You are an expert video analyzer. Answer the multiple choice question by giving ONLY the letter identifying the answer. Example: A or B or C or D or E. You MUST answer even if unsure."},
                {"role": "user", "content": content}
            ]

            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)

            # num_frames, _, resized_height, resized_width = video_inputs[0].shape
            # print("num of video tokens:", int(num_frames / 2 * resized_height / 28 * resized_width / 28))
            # 处理输入
            inputs = processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to("cuda")

            # 生成回答
            generated_ids = model.generate(**inputs, max_new_tokens=128)
            generated_ids = [ids[len(input_ids):] for input_ids, ids in zip(inputs.input_ids, generated_ids)]
            output_text = processor.batch_decode(
                generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]

            # 保存中间结果
            intermediate.append(f"{q_id}\nQuestion: {q_data['question']}\nOutput: {output_text}\n{'=' * 50}")
            if args.print_intermediate:
            # if True:
                print(f"{q_id}\nQuestion: {content}\nOutput: {output_text}\n{'=' * 50}")

            predictions[q_id] = output_text

            # 清理临时文件
            for f in temp_video_files + concat_files:
                if Path(f).exists():
                    os.remove(f)

        except Exception as e:
            print(f"Error processing {q_id}: {str(e)}")
            predictions[q_id] = -1
            intermediate.append(f"{q_id}\nError: {str(e)}\n{'=' * 50}")

    # 保存结果
    with open(output_dir / f"predictions_{task}{args.voting_ensemble}.json", 'w') as f:
        json.dump(predictions, f, indent=2)

    with open(output_dir / f"intermediate_results{args.voting_ensemble}.txt", 'w') as f:
        f.write("\n\n".join(intermediate))


if __name__ == "__main__":
    """
    40662
    160 * 200
    
    300 * 360
    Token indices sequence length is longer than the specified maximum sequence length for this model (348125 > 131072). Running this sequence through the model will result in
 indexing errors
 
 360 * 420
 Token indices sequence length is longer than the specified maximum sequence length for this model (486173 > 131072). Running this sequence through the model will result in
 indexing errors
Error processing ingredient_exact_ingredient_recognition_0: CUDA error: an illegal memory access was encountered
CUDA kernel errors might be asynchronously reported at some other API call, so the stacktrace below might be incorrect.
For debugging consider passing CUDA_LAUNCH_BLOCKING=1
Compile with `TORCH_USE_CUDA_DSA` to enable device-side assertions.

    """
    main()

    if args.evaluate_accuracy:
        evaluate_result = os.path.join(preprocessed_videos_base, f"{task}/evaluation_results{args.voting_ensemble}.txt")
        evaluate_cmd = [
            'python', "evaluate_script.py", output_dir / f"predictions_{task}{args.voting_ensemble}.json", args.hd_epic_vqa_annotations, evaluate_result, args.voting_ensemble
        ]
        try:
            subprocess.run(evaluate_cmd, check=True, stderr=subprocess.PIPE)

        except subprocess.CalledProcessError as e:
            print(e.stderr.decode())

    # x = ['A. Pickled Cucumber Relish', 'B. Tzatziki Dip', 'C. Waldorf Salad', 'D. Crispy Cucumber Salad', 'E. Greek Salad with Cucumbers']
    # y = [[0, 198.8, 1210.733333, 2298.6333329999998, 3522.966666, 3681.433333, 4690.0, 6683.566667, 8556.533334, 10534.633334, 11719.166667, 13409.833333999999]]
    # print(adjust_choices_time(x, y))


'''

import json
import re
import argparse
import subprocess
from pathlib import Path
from datetime import timedelta
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import torch
import os
from tqdm import tqdm # Import tqdm for progress bar
import cv2
import base64
import numpy as np # OpenCV 使用 numpy 数组
import math


# 配置参数解析
parser = argparse.ArgumentParser()
parser.add_argument("--video_segment", type=str, default="full",
                   choices=["full", "segment", "interval"],
                   help="使用完整视频、截取片段或指定时间区间")
parser.add_argument("--segment_duration", type=int, default=10,
                   help="截取片段的持续时间（前后各多少秒）")
parser.add_argument("--task", type=str, default="3d_perception_fixture_location",
                   choices=["ingredient_exact_ingredient_recognition",
                           ])
parser.add_argument("--video_merge_strategy", type=str, default="multi_input",
                   choices=["concat", "multi_input"],
                   help="合并视频策略：拼接(concat)或多输入(multi_input)")
parser.add_argument("--max_total_duration", type=int, default=0,
                   help="允许的最大总视频时长（秒）")
parser.add_argument("--wobbox", action='store_true')

# 新增的两个参数
parser.add_argument("--start_index", type=int, default=0,
                   help="从问题列表中的哪个索引（包含）开始处理，0-based")
parser.add_argument("--end_index", type=int, default=None,
                   help="到问题列表中的哪个索引（不包含）结束处理。如果为None，则处理到列表末尾")
args = parser.parse_args()

task = args.task

# 配置路径
if args.wobbox:
    questions_path = f"/mnt/data_3/home_aiglasses/HD-EPIC/PreprocessedVideos/{task}/{task}.json"
else:
    questions_path = f"/mnt/data_3/home_aiglasses/HD-EPIC/PreprocessedVideos/{task}/reformatted_questions_with_narration_video.json"
output_dir = Path(f"/mnt/data_3/home_aiglasses/HD-EPIC/PreprocessedVideos/{task}/")
TEMP_VIDEO_DIR = Path("/tmp/qwen_video_segments")
TEMP_VIDEO_DIR.mkdir(parents=True, exist_ok=True)


def calculate_speed_factor(video_paths, max_duration):
    """动态计算加速倍数"""
    total_duration = sum(get_video_duration(p) for p in video_paths)
    return max(1, math.ceil(total_duration / max_duration)) if max_duration > 0 else 1

def accelerate_video(input_path, speed_factor, output_dir):
    """仅加速视频不修改其他参数"""
    if speed_factor == 1:
        return input_path

    output_path = output_dir / f"spd{speed_factor}x_{Path(input_path).name}"
    if output_path.exists():
        return output_path

    command = [
        'ffmpeg',
        '-y',
        '-i', input_path,
        '-filter:v', f'setpts=PTS/{speed_factor}',  # 仅加速视频
        '-an',  # 移除音频
        '-c:v', 'libx264',
        '-preset', 'fast',
        str(output_path)
    ]
    subprocess.run(command, check=True)
    return output_path


def concatenate_videos(input_paths, output_path):
    """拼接多个视频文件"""
    list_file = TEMP_VIDEO_DIR / "concat_list.txt"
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
    return output_path


def process_multi_videos(q_data, args):
    """优化后的视频处理流程"""
    # 获取所有视频路径
    video_infos = [v for k, v in q_data['inputs'].items() if k.startswith('video ')]
    original_paths = [
        f"/mnt/data_3/home_aiglasses/HD-EPIC/Videos/{v['id'].split('-')[0]}/{v['id']}.mp4"
        for v in video_infos
    ]

    # 计算加速倍数（取视频数量和时长的最大值）
    num_videos = len(original_paths)
    speed_by_count = num_videos if num_videos > 0 else 1
    speed_by_duration = calculate_speed_factor(original_paths, args.max_total_duration)
    final_speed = max(speed_by_count, speed_by_duration)

    # 加速处理
    processed_paths = []
    temp_files = []
    for path in original_paths:
        accelerated_path = accelerate_video(path, final_speed, TEMP_VIDEO_DIR)
        if accelerated_path != path:
            temp_files.append(accelerated_path)
        processed_paths.append(accelerated_path)

    # 时间戳缩放
    scaled_data = scale_all_timestamps(q_data, final_speed)

    return processed_paths, temp_files, scaled_data


def scale_all_timestamps(data, speed_factor):
    """统一缩放所有时间相关数据"""
    scaled = copy.deepcopy(data)

    # 缩放问题中的时间戳
    scaled['question'] = re.sub(
        r'(\d+:\d+:\d+\.\d+)',
        lambda m: scale_single_time(m.group(), speed_factor),
        scaled['question']
    )

    # 缩放选项中的时间戳
    if 'choices' in scaled:
        scaled['choices'] = [
            re.sub(r'(\d+:\d+:\d+\.\d+)',
                   lambda m: scale_single_time(m.group(), speed_factor), c)
            for c in scaled['choices']
        ]

    # 缩放视频区间时间
    for v_info in scaled['inputs'].values():
        for t_key in ['start_time', 'end_time']:
            if t_key in v_info:
                v_info[t_key] = scale_single_time(v_info[t_key], speed_factor)

    return scaled


def scale_single_time(time_str, speed_factor):
    """单个时间字符串缩放"""
    seconds = parse_time(time_str)
    return seconds_to_time_str(seconds / speed_factor)


def adjust_question_for_multi_video(question, time_offset):
    """调整多视频问题的提问方式"""
    return re.sub(
        r"(shown in )(\d+:\d+:\d+\.\d+)",
        f"\\g<1>{seconds_to_time_str(time_offset)}",
        question
    ) if time_offset > 0 else question


def build_video_content(video_paths, merge_strategy, q_id):
    """构建视频输入内容"""
    if merge_strategy == "concat" and len(video_paths) > 1:
        output_path = TEMP_VIDEO_DIR / f"concat_{q_id}.mp4"
        concatenate_videos(video_paths, output_path)
        return [output_path], [output_path]
    return video_paths, []


def load_model():
    """加载Qwen模型和处理器"""
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct",
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
    return model, processor


def seconds_to_time_str(seconds):
    """将秒数转换为HH:MM:SS.sss格式"""
    td = timedelta(seconds=seconds)
    hours, remainder = divmod(td.seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    milliseconds = td.microseconds // 1000
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"


def parse_choice_time(choice_str):
    """从选项字符串中解析时间区间"""
    time_matches = re.findall(r'\d+:\d+:\d+\.\d+', choice_str)
    if len(time_matches) == 2:
        return parse_time(time_matches[0]), parse_time(time_matches[1])
    return None, None


def process_video_interval(original_path, start_time, end_time):
    """处理指定时间区间的视频片段"""
    duration = end_time - start_time
    output_path = TEMP_VIDEO_DIR / f"{Path(original_path).stem}_interval_{start_time:.1f}-{end_time:.1f}.mp4"

    if not output_path.exists():
        trim_video(original_path, output_path, start_time, duration)

    return output_path, duration


def adjust_choices_time(choices, start_time):
    """调整选项中的时间区间"""
    adjusted_choices = []
    for choice in choices:
        parts = choice.split('. ', 1)
        if len(parts) < 2:
            adjusted_choices.append(choice)
            continue

        prefix, content = parts
        t1, t2 = parse_choice_time(content)
        if t1 is None or t2 is None:
            adjusted_choices.append(choice)
            continue

        new_t1 = t1 - start_time
        new_t2 = t2 - start_time
        new_content = f"{seconds_to_time_str(new_t1)} - {seconds_to_time_str(new_t2)}"
        adjusted_choices.append(f"{prefix}. {new_content}")
    return adjusted_choices


def parse_time(time_str):
    """将时间字符串转换为秒数"""
    try:
        h, m, s = time_str.split(':')
        return int(h) * 3600 + int(m) * 60 + float(s)
    except:
        raise ValueError(f"Invalid time format: {time_str}")


def extract_target_time(question_text):
    """从问题中提取目标时间点"""
    match = re.search(r"shown in (\d+:\d+:\d+\.\d+)", question_text)
    if not match:
        return None
    return parse_time(match.group(1))


def trim_video(input_path, output_path, start_time, duration):
    """使用ffmpeg修剪视频"""
    command = [
        'ffmpeg',
        '-y',
        '-ss', str(max(start_time, 0)),
        '-i', input_path,
        '-t', str(duration),
        # '-avoid_negative_ts', '1',
        # '-copyts',  # 保留原始时间戳
        '-c', 'copy',
        '-c:v', 'libx264',
        output_path
    ]
    result = subprocess.run(command, stderr=subprocess.PIPE)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg error: {result.stderr.decode()}")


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
    output_path = TEMP_VIDEO_DIR / f"{Path(original_path).stem}_trimmed_{start_time:.1f}-{end_time:.1f}.mp4"

    if not output_path.exists():
        trim_video(original_path, output_path, start_time, duration)

    # 计算新视频中的相对时间（原时间点 - 片段开始时间）
    time_offset = target_time - start_time
    return output_path, time_offset


def adjust_question_time(question_text, new_time):
    """调整问题中的时间描述"""
    # 将时间格式化为 HH:MM:SS.sss
    adjusted_time = str(timedelta(seconds=new_time)).split('.')[0] + f".{int(new_time%1*1000):03d}"
    return re.sub(
        r"(shown in )(\d+:\d+:\d+\.\d+)",
        f"\\g<1>{adjusted_time}",       #  (originally at \\2)
        question_text
    )



def main():
    # 初始化
    model, processor = load_model()
    output_dir.mkdir(parents=True, exist_ok=True)

    # 加载问题数据
    print(f"Loading questions from {questions_path}...")
    with open(questions_path, 'r') as f:
        questions = json.load(f)
    print(f"Loaded {len(questions)} questions.")

    # 获取问题列表并应用切片
    # questions is a dict, convert to list of items to slice
    question_items = list(questions.items())
    start_index = args.start_index
    end_index = args.end_index if args.end_index is not None else len(question_items)

    # Validate indices
    if start_index < 0 or start_index >= len(question_items):
        print(f"Warning: start_index ({start_index}) out of bounds. Resetting to 0.")
        start_index = 0
    if end_index is not None and (end_index < 0 or end_index > len(question_items)):
        print(f"Warning: end_index ({end_index}) out of bounds. Resetting to end of list.")
        end_index = len(question_items)
    if start_index >= end_index:
        print(f"Warning: start_index ({start_index}) is >= end_index ({end_index}). No questions will be processed.")
        question_items_to_process = []
    else:
        question_items_to_process = question_items[start_index:end_index]

    print(
        f"Processing questions from index {start_index} to {end_index - 1} (total {len(question_items_to_process)} questions)...")

    predictions = {}
    intermediate = []

    for q_id, q_data in tqdm(question_items_to_process):
        try:
            # 处理视频并获取缩放后的数据
            video_paths, temp_files, scaled_data = process_multi_videos(q_data, args)

            # 构建问题文本
            adjusted_question = scaled_data['question']
            if 'choices' in scaled_data:
                adjusted_question += "\n" + "\n".join(scaled_data['choices'])

            # 构建消息内容（保持多视频输入）
            content = []
            for v_path in video_paths:
                content.append({"type": "video", "video": str(v_path)})  # 不指定fps
            content.append({"type": "text", "text": adjusted_question})

            messages = [
                {"role": "system", "content": "You are an expert video analyzer. Answer the multiple choice question by giving ONLY the letter identifying the answer. Example: A or B or C or D or E. You MUST answer even if unsure."},
                {"role": "user", "content": content}
            ]

            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)

            # 处理输入
            inputs = processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to("cuda")

            # 生成回答
            generated_ids = model.generate(**inputs, max_new_tokens=128)
            generated_ids = [ids[len(input_ids):] for input_ids, ids in zip(inputs.input_ids, generated_ids)]
            output_text = processor.batch_decode(
                generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]

            # 保存中间结果
            intermediate.append(f"{q_id}\nQuestion: {q_data['question']}\nOutput: {output_text}\n{'=' * 50}")
            print(f"{q_id}\n{messages}\nOutput: {output_text}\n{'=' * 50}")

            predictions[q_id] = output_text

            # 清理临时文件
            for f in temp_files:
                os.remove(f)

        except Exception as e:
            print(f"Error processing {q_id}: {str(e)}")
            predictions[q_id] = -1
            intermediate.append(f"{q_id}\nError: {str(e)}\n{'=' * 50}")

    # 保存结果
    with open(output_dir / f"predictions_{task}.json", 'w') as f:
        json.dump(predictions, f, indent=2)

    with open(output_dir / "intermediate_results.txt", 'w') as f:
        f.write("\n\n".join(intermediate))


if __name__ == "__main__":
    """
    40662
    160 * 200
    
    300 * 360
    Token indices sequence length is longer than the specified maximum sequence length for this model (348125 > 131072). Running this sequence through the model will result in
 indexing errors
 
 360 * 420
 Token indices sequence length is longer than the specified maximum sequence length for this model (486173 > 131072). Running this sequence through the model will result in
 indexing errors
Error processing ingredient_exact_ingredient_recognition_0: CUDA error: an illegal memory access was encountered
CUDA kernel errors might be asynchronously reported at some other API call, so the stacktrace below might be incorrect.
For debugging consider passing CUDA_LAUNCH_BLOCKING=1
Compile with `TORCH_USE_CUDA_DSA` to enable device-side assertions.

    """
    main()

'''