import json
import os
import re
import argparse
import glob


# 配置参数解析
parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="3d_perception_fixture_location",
                    choices=["3d_perception_fixture_interaction_counting", "3d_perception_object_contents_retrieval",
                             "3d_perception_object_location", "object_motion_object_movement_counting",
                             "object_motion_object_movement_itinerary", "object_motion_stationary_object_localization",
                             "recipe_multi_step_localization", "recipe_rough_step_localization",
                             "ingredient_ingredient_adding_localization", "recipe_step_localization",
                             "recipe_prep_localization", "ingredient_ingredients_order", "ingredient_ingredient_weight",
                             "fine_grained_action_localization"]
                    )
parser.add_argument("--pattern", type=str, default="video",
                    choices=["video", "image"]
                    )
parser.add_argument("--wobbox", action='store_true')
parser.add_argument("--hd_epic_vqa_annotations", type=str, default="/mnt/data_3/home_aiglasses/hd-epic-annotations/vqa-benchmark/")
parser.add_argument("--hd_epic_database", type=str, default="/mnt/data_3/home_aiglasses/HD-EPIC/")
parser.add_argument("--task_name", type=str, default="PreprocessedVideos")
parser.add_argument("--voting_ensemble", type=str, default="")
args = parser.parse_args()
task = args.task
json_dir = args.hd_epic_vqa_annotations
HD_EPIC_database = args.hd_epic_database
preprocessed_videos_base = os.path.join(HD_EPIC_database, args.task_name)
if args.wobbox:
    input_path = os.path.join(json_dir, f"{task}.json")
else:
    input_path = os.path.join(preprocessed_videos_base, f"{task}/reformatted_questions_narration.json")

# 路径定义
output_dir = os.path.join(os.path.join(preprocessed_videos_base, f"{task}"))
output_path = os.path.join(output_dir, f"reformatted_questions_with_narration_{args.pattern}{args.voting_ensemble}.json")
narration_base_dir = os.path.join(preprocessed_videos_base, f"{task}/narration/")

# 创建输出目录
os.makedirs(output_dir, exist_ok=True)

def index_to_letter(idx):
    """将数字索引转换为大写字母 (0->A, 1->B, ...)"""
    if 0 <= idx < 26: # Support up to 26 choices
        return chr(ord('A') + idx)
    return str(idx) # Fallback for more than 26 choices or invalid index

def process_bbox(match):
    """将BBOX坐标转换为整数格式"""
    numbers = list(map(lambda x: str(int(float(x))), match.groups()))
    return f"[{', '.join(numbers)}]"


def process_time(match):
    """提取时间戳"""
    if args.pattern == "video":
        return " (shown in " + (match.group(1)) + ")"
    elif args.pattern == "image":
        return ""

def reformat_question(original_question):
    """重新格式化问题"""
    # 处理BBOX
    formatted = re.sub(
        r'<BBOX (\d+\.\d+) (\d+\.\d+) (\d+\.\d+) (\d+\.\d+)>',
        process_bbox,
        original_question
    )

    # 处理TIME
    formatted = re.sub(
        r' in <TIME (.*?) video 1>',
        process_time,
        formatted
    )

    formatted = re.sub(
        r' seen at <TIME (.*?) video 1>',
        process_time,
        formatted
    )

    formatted = re.sub(
        r' at <TIME (.*?) video 1>',
        process_time,
        formatted
    )

    return formatted


def parse_narration(content):
    """
    解析文本描述。
    如果看起来像编号列表，则解析为步骤并用逗号连接（后续步骤首字母小写，不加句号）。
    如果不是编号列表，则作为普通段落处理，用逗号连接句子，后续句子首字母小写，最后加句号。

    Args:
        content: 包含描述的文本。

    Returns:
        一个字符串，包含格式化后的描述。
    """
    if not content or not content.strip():
        return ""

    content = content.strip()

    # --- 尝试判断是否是编号列表 ---
    # 检查文本开头是否符合 "数字. " 的模式
    # re.M 使 ^ 和 $ 匹配行的开头和结尾（虽然这里content.strip()后通常是单块）
    # 更好的检查是看是否包含至少一个编号模式
    # is_numbered_list = bool(re.search(r'\d+\.\s', content))
    # 稍微更严谨一点，看开头是否是数字点或者文本中有多个数字点
    # 但为了简单区分，就直接看开头是否是数字点
    looks_like_numbered_list = bool(re.match(r'^\s*\d+\.\s', content))

    if looks_like_numbered_list:
        # --- 处理编号列表 ---
        # 使用 findall 查找所有步骤描述
        # r'\d+\.\s*(.*?)(?=\s*\d+\.|$)' : 匹配 "数字. " 并捕获后面的内容 (非贪婪匹配)
        # '(?=\s*\d+\.|$)' : 正向先行断言，确保后面跟着 " 数字. " 或字符串结束
        steps_raw = re.findall(r'\d+\.\s*(.*?)(?=\s*\d+\.|$)', content)

        cleaned_steps = []
        for step_text in steps_raw:
            # 移除步骤文本两端的空白符
            cleaned_step = step_text.strip()
            # 移除步骤末尾可能的句号、感叹号、问号等标点符号
            cleaned_step = re.sub(r'[.!?]+$', '', cleaned_step)
            # 确保清理后的步骤不为空再添加
            if cleaned_step:
                cleaned_steps.append(cleaned_step)

        # 现在，格式化步骤：第一个步骤保留原样，后续步骤首字母小写
        formatted_steps = []
        for i, step in enumerate(cleaned_steps):
            if i > 0:
                # 对于后续步骤，将首字母转换为小写 (如果步骤非空)
                if step:
                    step = step[0].lower() + step[1:]
            # 将处理后的步骤添加到列表中 (即使是第一个步骤也可能被清空)
            if step: # 再次检查非空，防止清理后变空
                 formatted_steps.append(step)


        # 使用逗号和空格连接所有格式化后的步骤
        return ', '.join(formatted_steps) + '.'

    else:
        # --- 处理普通段落 ---
        # 将段落按句子末尾标点 (., !, ?) 分割
        # re.split(r'[.!?]+\s*', content) 会将文本按一个或多个标点符号加零个或多个空格分割
        sentences_raw = re.split(r'[.!?]+\s*', content)

        # 清理并过滤掉分割后产生的空字符串
        sentences = [s.strip() for s in sentences_raw if s.strip()]

        if not sentences:
            return "" # 如果分割后没有有效的句子，返回空字符串

        formatted_sentences = []
        for i, sentence in enumerate(sentences):
            if i == 0:
                # 第一个句子/部分保留原始大小写
                formatted_sentences.append(sentence)
            else:
                # 对于后续句子/部分，将首字母转换为小写 (如果句子非空)
                if sentence:
                    formatted_sentences.append(sentence[0].lower() + sentence[1:])
                else:
                     formatted_sentences.append("") # 应该不会发生，因为前面过滤了空的

        # 使用逗号和空格连接所有格式化后的句子，并在末尾加上句号
        # 过滤掉 formatted_sentences 中可能存在的空字符串（尽管前面清理过了，这里再保险一下）
        final_parts = [part for part in formatted_sentences if part]

        if not final_parts:
             return "" # 再次检查，避免生成一个只有 "." 的结果

        return ', '.join(final_parts) + '.'


# 读取原始数据
with open(input_path, 'r') as f:
    data = json.load(f)

# 处理数据
new_data = {}
for key, value in data.items():
    # 格式化问题
    new_question = reformat_question(value["question"])

    # 构建选项字符串
    if task == "object_motion_stationary_object_localization":
        # print(new_question)
        processed_choices = []
        for idx, choice in enumerate(value["choices"]):
            time_match = re.search(
                r"(\d{2}:\d{2}:\d{2}\.\d{3})",
                choice
            )
            if not time_match:
                raise ValueError(f"Invalid time format in choice: {choice}")
            # 格式化选项
            letter = index_to_letter(idx)
            processed_choice = f"{letter}. {time_match.group(1)}"
            processed_choices.append(processed_choice)
            options = '\n'.join(processed_choices)
        # final_question = f"{new_question} Choose the answer from the options below: \n{options}"

        regex_pattern = r"After (\w+) \(shown in (\d{2}:\d{2}:\d{2}\.\d{3})\) is first moved, from which of the following starting times does the object remain static for more than (\d+) seconds\?"
        match = re.search(regex_pattern, new_question)
        if match:
            # 提取捕获组
            feature_item = match.group(1)
            timestamp = match.group(2)
            duration = match.group(3)
            final_question = f"After {feature_item} (shown in {timestamp}) is first moved, from which of the following starting times does the object remain static for more than {duration} seconds? Choose the answer from the options below: \n{options}"
            if args.voting_ensemble == "1":
                final_question = (
                    f"Following the initial movement of {feature_item} (seen at {timestamp}), identify the starting time from which the object remains static for a period longer than {duration} seconds. "
                    f"Select the correct option below: \n{options}"
                )
            if args.voting_ensemble == "2":
                final_question = (
                    f"Subsequent to the first observed movement of {feature_item} (at {timestamp}), which of the following starting times marks the beginning of a period where the object remains motionless for more than {duration} seconds? "
                    f"Choose the answer from the options below: \n{options}"
                )
            if args.voting_ensemble == "3":
                final_question = (
                    f"Considering the time after {feature_item} was first moved (at {timestamp}), identify the starting time from which the object stays static for over {duration} seconds. "
                    f"Select the correct option: \n{options}"
                )
            if args.voting_ensemble == "4":
                final_question = (
                    f"From the options provided below, select the starting time from which the object {feature_item}, after being first moved (as seen at {timestamp}), remains static for a duration exceeding {duration} seconds: \n{options}"
                )

    elif task == "recipe_rough_step_localization":
        # 提取关键步骤名称
        step_match = re.search(r"recipe step (.*?)\?$", new_question)
        if not step_match:
            raise ValueError("Could not extract cooking step from question")

        # 简化步骤描述（保留核心动作+关键食材）
        step_desc = re.sub(r",?\s*chopped\s+", " ", step_match.group(1))  # 移除重复的chopped描述
        step_desc = re.sub(r"\s+", " ", step_desc).strip()  # 合并多余空格
        step_desc = f"<{step_desc}>"  # 用尖括号强调步骤名称

        processed_choices = []
        for idx in range(len(value["choices"])):
            # 构建narration文件路径
            narration_file = os.path.join(narration_base_dir, f"{key}_{index_to_letter(idx)}_0.txt")
            try:
                with open(narration_file, 'r') as f:
                    content = f.read()
                # 解析步骤描述
                steps_str = parse_narration(content)
                letter = index_to_letter(idx)
                processed_choice = f"{letter}. {steps_str}"
                processed_choices.append(processed_choice)
            except Exception as e:
                raise RuntimeError(f"Error processing {narration_file}: {str(e)}")
        options = '\n'.join(processed_choices)
        # final_question = f"{new_question} Choose the answer from the options below: \n{options}"
        final_question = (
            f"Identify the cooking step {step_desc}. Select the precise step when this action occurs: \n{options}"
        )
        if args.voting_ensemble == "1":
            final_question = (
                f"From the options below, which one is the precise label for the cooking step described as '{step_desc}'? "
                f"Select the correct option:\n{options}"
            )
        if args.voting_ensemble == "2":
            final_question = (
                f"Identify the precise cooking step that corresponds to the description: '{step_desc}'. "
                f"Select the correct step from the options:\n{options}"
            )
        if args.voting_ensemble == "3":
            final_question = (
                f"Which of the following options is the precise label for the cooking step described as '{step_desc}'? "
                f"Choose the best match:\n{options}"
            )
        if args.voting_ensemble == "4":
            final_question = (
                f"From the options below, select the one that precisely represents the cooking step described as '{step_desc}'. "
                f"Select the correct option:\n{options}"
            )

    elif task == "recipe_multi_step_localization":
        # new_question = new_question.replace("In this video, when", "When")
        steps_matches = re.findall(r'\"(.*?)\"', new_question)
        if not steps_matches or len(steps_matches) < 2:
            raise ValueError("Could not extract recipe steps from question")

        # 重构问题描述
        steps_str = "; ".join([f"{idx + 1}. {step}" for idx, step in enumerate(steps_matches)])
        # print(steps_str)

        processed_choices = []
        if not value["choices"]:
            # Handle case where there are no choices (unlikely for this problem type)
            num_steps_per_choice = 0
        else:
            # Get the first choice string
            first_choice_string = value["choices"][0]
            # Split by comma and space to get individual time segments/steps
            # Example: "<TIME ...>, <TIME ...>, <TIME ...>" -> 3 segments
            time_segments = first_choice_string.split(', ')
            num_steps_per_choice = len(time_segments)
        for idx in range(len(value["choices"])):
            letter = index_to_letter(idx)
            current_choice_steps_descriptions = []  # List to hold descriptions for steps in this choice

            # Loop through each expected step within the current choice
            # step_idx goes from 0 up to num_steps_per_choice - 1
            for step_idx in range(num_steps_per_choice):
                # Construct the narration file path for the specific step within the choice
                # The file name format is key_Letter_step_idx.txt
                narration_file = os.path.join(narration_base_dir, f"{key}_{letter}_{step_idx}.txt")

                try:
                    with open(narration_file, 'r', encoding='utf-8') as f:  # Added encoding for safety
                        content = f.read()
                    # Parse the step description from the file content
                    step_description = parse_narration(content)
                    # Add the description for this specific step to the list for the current choice
                    current_choice_steps_descriptions.append(step_description)
                except FileNotFoundError:
                    # If a narration file for a step is missing, it's likely a data error.
                    # Raising an error is usually better than silently skipping or failing.
                    raise RuntimeError(
                        f"Narration file not found for step {step_idx} of choice {letter}: {narration_file}")
                except Exception as e:
                    # Handle other potential errors during file reading or parsing
                    raise RuntimeError(f"Error processing narration file {narration_file}: {str(e)}")
            formatted_choice_string = f"{letter}."

            if current_choice_steps_descriptions:  # Check if any descriptions were successfully processed
                for i, desc in enumerate(current_choice_steps_descriptions):
                    # Append each step description as an indented numbered list item
                    formatted_choice_string += f" {i + 1}. \"{desc}\""
            else:
                # Handle the case where no step descriptions were found for this choice
                # (e.g., num_steps_per_choice was 0, or all files failed to open/parse)
                formatted_choice_string += " (No step descriptions found)"  # Or handle differently as needed

            # Add the fully formatted choice string to the main list
            processed_choices.append(formatted_choice_string)

        # Join the formatted choices into the final options string
        options = '\n'.join(processed_choices)
        final_question = f"Identify for these recipe steps: {steps_str}\n Choose the option where all sequences match the steps in order. \n{options}"
        if args.voting_ensemble == "1":
            final_question = (
                f"For the following recipe steps: {steps_str}, identify the sequence of time intervals that precisely corresponds to them. "
                f"Choose the option below where the time sequences match the steps in the correct order:\n{options}"
            )
        if args.voting_ensemble == "2":
            final_question = (
                f"From the options below, select the one that correctly provides the time intervals for the recipe steps: {steps_str}, ensuring all sequences match the steps in their listed order:\n{options}"
            )
        if args.voting_ensemble == "3":
            final_question = (
                f"What are the time intervals that precisely correspond to the sequence of recipe steps: {steps_str}? "
                f"Choose the option below where the time sequences are listed to match each step in the correct order:\n{options}"
            )
        if args.voting_ensemble == "4":
            final_question = (
                f"Associate the correct time intervals with each of the following recipe steps: {steps_str}. "
                f"Select the option below where the sequence of time intervals precisely matches the steps in the correct order:\n{options}"
            )

    elif task == "fine_grained_action_localization":

        processed_choices = []
        for idx in range(len(value["choices"])):
            # 构建narration文件路径
            narration_file = os.path.join(narration_base_dir, f"{key}_{index_to_letter(idx)}_0.txt")
            try:
                with open(narration_file, 'r') as f:
                    content = f.read()
                # 解析步骤描述
                steps_str = parse_narration(content)
                letter = index_to_letter(idx)
                processed_choice = f"{letter}. {steps_str}"
                processed_choices.append(processed_choice)
            except Exception as e:
                raise RuntimeError(f"Error processing {narration_file}: {str(e)}")
        options = '\n'.join(processed_choices)

        # 提取动作名称
        action_match = re.search(r"the action <(.*?)> happen", new_question)
        if not action_match:
            raise ValueError("Could not extract action name from question")

        action_name = action_match.group(1)

        # 重构问题描述
        final_question = (
            f"When did the action <{action_name}> occur? Choose the answer from the options below: \n{options}"
        )
        if args.voting_ensemble == "1":
            final_question = (
                f"Please identify the time when the action <{action_name}> took place. "
                f"Choose the answer from the options below: \n{options}"
            )
        if args.voting_ensemble == "2":
            final_question = (
                f"From the options below, select the one that indicates when the action <{action_name}> occurred: \n{options}"
            )
        if args.voting_ensemble == "3":
            final_question = (
                f"At what point in time did the action <{action_name}> occur? "
                f"Choose the answer from the options below: \n{options}"
            )
        if args.voting_ensemble == "4":
            final_question = (
                f"Choose the option below that correctly states when the action <{action_name}> occurred: \n{options}"
            )

    elif task == "recipe_step_localization":

        # 提取关键信息
        step_match = re.search(r"step (.*?) from recipe (.*?)\?", new_question)
        if not step_match:
            raise ValueError("Could not extract cooking step and recipe name")

        step_name = step_match.group(1).lower()
        recipe_name = step_match.group(2)

        processed_choices = []
        if not value["choices"]:
            # Handle case where there are no choices (unlikely for this problem type)
            num_steps_per_choice = 0
        else:
            # Get the first choice string
            first_choice_string = value["choices"][0]
            # Split by comma and space to get individual time segments/steps
            # Example: "<TIME ...>, <TIME ...>, <TIME ...>" -> 3 segments
            time_segments = first_choice_string.split(', ')
            # num_steps_per_choice = len(time_segments)
        for idx in range(len(value["choices"])):
            letter = index_to_letter(idx)
            current_choice_steps_descriptions = []  # List to hold descriptions for steps in this choice

            # Loop through each expected step within the current choice
            # step_idx goes from 0 up to num_steps_per_choice - 1
            # import pdb; pdb.set_trace()
            for step_idx in range(len(value["choices"][idx].split(', '))):
                # Construct the narration file path for the specific step within the choice
                # The file name format is key_Letter_step_idx.txt
                narration_file = os.path.join(narration_base_dir, f"{key}_{letter}_{step_idx}.txt")

                try:
                    with open(narration_file, 'r', encoding='utf-8') as f:  # Added encoding for safety
                        content = f.read()
                    # Parse the step description from the file content
                    step_description = parse_narration(content)
                    # Add the description for this specific step to the list for the current choice
                    current_choice_steps_descriptions.append(step_description)
                except FileNotFoundError:
                    # If a narration file for a step is missing, it's likely a data error.
                    # Raising an error is usually better than silently skipping or failing.
                    raise RuntimeError(
                        f"Narration file not found for step {step_idx} of choice {letter}: {narration_file}")
                except Exception as e:
                    # Handle other potential errors during file reading or parsing
                    raise RuntimeError(f"Error processing narration file {narration_file}: {str(e)}")
            formatted_choice_string = f"{letter}."

            if current_choice_steps_descriptions:  # Check if any descriptions were successfully processed
                for i, desc in enumerate(current_choice_steps_descriptions):
                    # Append each step description as an indented numbered list item
                    formatted_choice_string += f" {i + 1}. \"{desc}\""
            else:
                # Handle the case where no step descriptions were found for this choice
                # (e.g., num_steps_per_choice was 0, or all files failed to open/parse)
                formatted_choice_string += " (No step descriptions found)"  # Or handle differently as needed

            # Add the fully formatted choice string to the main list
            processed_choices.append(formatted_choice_string)

        # Join the formatted choices into the final options string
        options = '\n'.join(processed_choices)
        # 构建强化认知的prompt
        final_question = (
            f"During the preparation of {recipe_name}, identify the EXACT steps(s) when the participant performed the step: '{step_name}'. Choose the cooking sequence. \n{options}"
        )
        if args.voting_ensemble == "1":
            final_question = (
                f"During the preparation of {recipe_name}, identify the precise cooking sequence where the participant performed the action described as: '{step_name}'. "
                f"Choose the correct sequence from the options below:\n{options}"
            )
        if args.voting_ensemble == "2":
            final_question = (
                f"Which of the following options is the precise cooking sequence that corresponds to the participant performing the step: '{step_name}' during the preparation of {recipe_name}? "
                f"Select the correct sequence:\n{options}"
            )
        if args.voting_ensemble == "3":
            final_question = (
                f"What is the precise cooking sequence during the preparation of {recipe_name} when the participant performed the action described as: '{step_name}'? "
                f"Choose the correct sequence from the options below:\n{options}"
            )
        if args.voting_ensemble == "4":
            final_question = (
                f"From the options below, select the precise cooking sequence that reflects the participant performing the step: '{step_name}' during the preparation of {recipe_name}. "
                f"Choose the best fit sequence:\n{options}"
            )

    elif task == "ingredient_ingredient_adding_localization":
        processed_choices = []
        for idx in range(len(value["choices"])):
            # 构建narration文件路径
            narration_file = os.path.join(narration_base_dir, f"{key}_{index_to_letter(idx)}_0.txt")
            try:
                with open(narration_file, 'r') as f:
                    content = f.read()
                # 解析步骤描述
                steps_str = parse_narration(content)
                letter = index_to_letter(idx)
                processed_choice = f"{letter}. {steps_str}"
                processed_choices.append(processed_choice)
            except Exception as e:
                raise RuntimeError(f"Error processing {narration_file}: {str(e)}")
        options = '\n'.join(processed_choices)
        # final_question = f"{new_question} Choose the answer from the options below: \n{options}"

        # 提取关键信息
        ingredient_match = re.search(
            r"ingredient\s+([\w\s\-\(\)]+?)\s+added\s+to\s+recipe\s+([\w\s\-,\(\)]+?)\?",
            new_question,
            re.IGNORECASE
        )
        if not ingredient_match:
            raise ValueError("Could not extract ingredient and recipe name")

        ingredient, recipe = ingredient_match.groups()

        # 重构问题描述
        final_question = (
            f"Identify the {ingredient} was added during the preparation of {recipe}. Select the answer from the options below: \n{options}"
        )
        if args.voting_ensemble == "1":
            final_question = (
                f"When was {ingredient} added during the preparation of {recipe}? "
                f"Choose the answer from the options below: \n{options}"
            )
        if args.voting_ensemble == "2":
            final_question = (
                f"Identify the time or moment when {ingredient} was added during the preparation of {recipe}. "
                f"Select the correct answer from the options below: \n{options}"
            )
        if args.voting_ensemble == "3":
            final_question = (
                f"During the preparation of {recipe}, at what precise point was {ingredient} added? "
                f"Choose the answer from the options below: \n{options}"
            )
        if args.voting_ensemble == "4":
            final_question = (
                f"From the options below, select the one that indicates when {ingredient} was added during the preparation of {recipe}: \n{options}"
            )

    elif task == "recipe_prep_localization":
        processed_choices = []
        for idx in range(len(value["choices"])):
            # 构建narration文件路径
            narration_file = os.path.join(narration_base_dir, f"{key}_{index_to_letter(idx)}_0.txt")
            try:
                with open(narration_file, 'r') as f:
                    content = f.read()
                # 解析步骤描述
                steps_str = parse_narration(content)
                letter = index_to_letter(idx)
                processed_choice = f"{letter}. {steps_str}"
                processed_choices.append(processed_choice)
            except Exception as e:
                raise RuntimeError(f"Error processing {narration_file}: {str(e)}")
        options = '\n'.join(processed_choices)

        # 提取菜谱名称和具体步骤
        step_match = re.search(r"perform prep for (.*?) from recipe (.*?)\?", new_question)
        if not step_match:
            raise ValueError("Could not extract cooking step and recipe name")

        step_description = step_match.group(1).strip()
        recipe_name = step_match.group(2).strip()

        # 构建强化理解的prompt
        final_question = (
            f"When preparing {recipe_name}, during which actions did the participant perform: '{step_description}'? Select segments. \n{options}"
        )
        if args.voting_ensemble == "1":
            final_question = (
                f"During the preparation of {recipe_name}, identify the time segments during which the participant performed the action described as: '{step_description}'. "
                f"Select the correct segments from the options below:\n{options}"
            )
        if args.voting_ensemble == "2":
            final_question = (
                f"From the options below, select all time segments during the preparation of {recipe_name} that show the participant performing the action described as: '{step_description}'.\n{options}"
            )
        if args.voting_ensemble == "3":
            final_question = (
                f"Considering the preparation of {recipe_name}, which of the following time segments include the participant performing the action described as: '{step_description}'? Select all correct segments.\n{options}"
            )
        if args.voting_ensemble == "4":
            final_question = (
                f"Pinpoint the precise time segments where the participant performed the action described as: '{step_description}' during the preparation of {recipe_name}. "
                f"Select all correct segments from the options below:\n{options}"
            )

    elif task == "ingredient_ingredients_order":
        # 收集所有chunk文件并排序
        chunk_files = sorted(
            glob.glob(os.path.join(narration_base_dir, f"{key}_chunk_*.txt")),
            key=lambda x: [int(n) for n in re.findall(r'chunk_(\d+)-(\d+)', x)[0]]
        )

        # 读取并解析所有步骤
        full_steps = []
        for cf in chunk_files:
            try:
                with open(cf, 'r') as f:
                    full_steps.append(parse_narration(f.read()))
            except Exception as e:
                raise RuntimeError(f"Error reading {cf}: {str(e)}")

        # 生成上下文描述
        context_desc = "\n\n".join([
            f"Segment {i + 1}:\n{step}"
            for i, step in enumerate(full_steps)
        ])

        # # 处理选项格式
        # processed_choices = []
        # for idx, choice in enumerate(value["choices"]):
        #     # 将列表转换为带序号的步骤描述
        #     # steps = [f"{i + 1}. {ingredient}" for i, ingredient in enumerate(choice)]
        #     sequence_str = " → ".join(choice)  # 添加箭头符号表示时序
        #
        #     # 构建带字母序号和视觉分隔符的选项
        #     letter = index_to_letter(idx)
        #     processed_choice = (
        #         f"{letter}. SEQUENCE: {sequence_str}"
        #         # f"    Details: {' | '.join(steps)}"
        #     )
        #     processed_choices.append(processed_choice)
        #
        # options = '\n'.join(processed_choices)
        #
        # # 构建增强版问题
        # final_question = (
        #     f"Observing the cooking preparation process:\n{context_desc}\n\n"
        #     "What is the CORRECT chronological order of ingredients being added to the dish? Select the exact sequence from first to last: \n"
        #     f"{options}"
        # )

        # 保持原始选项处理逻辑
        processed_choices = [
            f"{index_to_letter(idx)}. {', '.join(choice)}"
            for idx, choice in enumerate(value["choices"])
        ]
        options = '\n'.join(processed_choices)

        # 构建增强版问题
        final_question = (
            f"{value['question']}\n\n"
            f"Video Preparation Process:\n{context_desc}\n\n"
            f"Possible Ingredient Orders:\n{options}"
        )

        if args.voting_ensemble == "1":
            final_question = (
                f"Observing the cooking preparation process:\n{context_desc}\n\n"
                "What is the CORRECT chronological order of ingredients being added to the dish? Select the exact sequence from first to last: \n"
                f"{options}"
            )
        if args.voting_ensemble == "2":
            final_question = (
                f"Observing the cooking preparation process:\n{context_desc}\n\n"
                "Which of the following options represents the CORRECT chronological order of ingredients added to the dish? "
                "Select the exact sequence from first to last: \n"
                f"{options}"
            )
        if args.voting_ensemble == "3":
            final_question = (
                f"According to the cooking preparation process:\n{context_desc}\n\n"
                "What is the precise chronological sequence in which the ingredients were added to the dish? "
                "Choose the exact sequence from first to last from the options below: \n"
                f"{options}"
            )
        if args.voting_ensemble == "4":
            final_question = (
                f"Reviewing the cooking preparation process:\n{context_desc}\n\n"
                "Identify the option below that lists the ingredients in the CORRECT chronological order they were added to the dish. "
                "Select the exact sequence from first to last: \n"
                f"{options}"
            )

    elif task == "ingredient_ingredient_weight":
        # 收集所有chunk文件并排序
        chunk_files = sorted(
            glob.glob(os.path.join(narration_base_dir, f"{key}_chunk_*.txt")),
            key=lambda x: [int(n) for n in re.findall(r'chunk_(\d+)-(\d+)', x)[0]]
        )

        # 读取并解析所有步骤
        full_steps = []
        for cf in chunk_files:
            try:
                with open(cf, 'r') as f:
                    full_steps.append(parse_narration(f.read()))
            except Exception as e:
                raise RuntimeError(f"Error reading {cf}: {str(e)}")

        # 生成上下文描述
        context_desc = "\n\n".join([
            f"Segment {i + 1}:\n{step}"
            for i, step in enumerate(full_steps)
        ])

        # 提取测量对象
        item_match = re.search(r"weigh of (.*?) in this video\?", value["question"])
        if not item_match:
            raise ValueError("Could not extract measured item from question")
        item_name = item_match.group(1).strip()

        # 标准化选项格式
        processed_choices = []
        for idx, choice in enumerate(value["choices"]):
            # 统一数字和单位格式（确保无空格）
            clean_choice = re.sub(r"(\d+)\s*([a-zA-Z]+)", r"\1\2", choice.strip())

            # 添加字母序号
            letter = index_to_letter(idx)
            processed_choice = f"{letter}. {clean_choice}"

            processed_choices.append(processed_choice)
        options = '\n'.join(processed_choices)
        # 构建增强版问题
        final_question = (
            f"What was the precise measurement result for {item_name}? "
            f"Preparation Process:\n{context_desc}\n\n"
            f"Select the exact numerical value: \n{options}"
        )

        if args.voting_ensemble == "1":
            final_question = (
                f"Based on the details in the Preparation Process:\n{context_desc}\n\n"
                f"Identify the precise measurement result for {item_name}. "
                f"Select the exact numerical value from the options below: \n{options}"
            )
        if args.voting_ensemble == "2":
            final_question = (
                f"According to the Preparation Process:\n{context_desc}\n\n"
                f"What was the precise numerical value obtained for the measurement of {item_name}? "
                f"Select the exact result from the options below: \n{options}"
            )
        if args.voting_ensemble == "3":
            final_question = (
                f"Referencing the Preparation Process:\n{context_desc}\n\n"
                f"Find the precise numerical value that represents the measurement result for {item_name}. "
                f"Choose the exact value from the options below: \n{options}"
            )
        if args.voting_ensemble == "4":
            final_question = (
                f"Using the information in the Preparation Process:\n{context_desc}\n\n"
                f"Which of the following options is the precise numerical value for the measurement result of {item_name}? "
                f"Select the correct option: \n{options}"
            )

    else:
        options = '\n'.join([f"{index_to_letter(idx)}: {choice} times" for idx, choice in enumerate(value["choices"])])
        final_question = f"{new_question} Choose the answer from the options below: \n{options}"

    # 创建新条目
    new_entry = {
        "inputs": {
            "video": {
                "id": list(value["inputs"].values())[0]["id"]
            }
        },
        "question": final_question,
        # "choices": value["choices"],
    }
    new_data[key] = new_entry

# 保存结果
with open(output_path, 'w') as f:
    json.dump(new_data, f, indent=2)

print(f"Processing completed. Results saved to: {output_path}")