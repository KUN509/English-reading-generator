from flask import Flask, request, jsonify, send_file, send_from_directory
from flask_cors import CORS
import os
import json
import uuid
import re
import time
from datetime import datetime
from docx import Document
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import requests
import base64
from PIL import Image, ImageDraw
import io

app = Flask(__name__, static_folder='static', template_folder='templates')
CORS(app, resources={r"/api/*": {"origins": "*"}})

# 全局变量
model = None
tokenizer = None
history_file = "history.json"
device = None

# Stability AI API配置
STABILITY_API_KEY = os.environ.get("STABILITY_API_KEY", "sk-pAyBBqRncbm1Np6pWQM804BohIWDuirLQO8C6BiplHsIxcAE")
STABILITY_API_URL = "https://api.stability.ai/v1/generation/stable-diffusion-xl-1024-v1-0/text-to-image"


# 可选的其他模型：
# STABILITY_API_URL = "https://api.stability.ai/v1/generation/stable-diffusion-v1-6/text-to-image"
# STABILITY_API_URL = "https://api.stability.ai/v1/generation/esrgan-v1-x2plus/image-to-image/upscale"

# 加载模型
def load_model():
    global model, tokenizer, device
    try:
        model_path = "/root/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/f2826a00ceef68f0f2b946d945ecc0477ce4450c"  # 替换为您的实际模型路径

        print(f"正在加载模型: {model_path}")

        # 检测可用设备
        if torch.cuda.is_available():
            device = torch.device("cuda")
            print(f"使用GPU: {torch.cuda.get_device_name()}")
        else:
            device = torch.device("cpu")
            print("使用CPU")

        # 加载tokenizer和模型
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

        # 根据设备选择加载方式
        if torch.cuda.is_available():
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float32,
                device_map=None,
                trust_remote_code=True
            )
            model = model.to(device)

        print("✅ 模型加载成功")
        return True
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return False


# 加载历史记录
def load_history():
    try:
        if os.path.exists(history_file):
            with open(history_file, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception as e:
        print(f"加载历史记录失败: {e}")
    return []


# 保存历史记录
def save_history(history):
    try:
        with open(history_file, "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"保存历史记录失败: {e}")


# 改进的JSON提取函数 - 提取最后一个JSON而不是第一个
def extract_json_from_text(text):
    """从文本中提取最后一个JSON内容（忽略示例JSON）"""
    print("开始提取JSON...")

    # 清理文本：移除代码块标记
    text = re.sub(r'```json\s*', '', text)
    text = re.sub(r'```\s*', '', text)

    # 策略1: 查找所有的JSON对象，返回最后一个
    def find_all_json_objects(text):
        objects = []
        stack = []
        start_index = -1

        for i, char in enumerate(text):
            if char == '{':
                if not stack:
                    start_index = i
                stack.append(char)
            elif char == '}':
                if stack:
                    stack.pop()
                    if not stack and start_index != -1:
                        objects.append(text[start_index:i + 1])
                        start_index = -1
        return objects

    # 策略2: 查找所有的JSON数组，返回最后一个
    def find_all_json_arrays(text):
        arrays = []
        stack = []
        start_index = -1

        for i, char in enumerate(text):
            if char == '[':
                if not stack:
                    start_index = i
                stack.append(char)
            elif char == ']':
                if stack:
                    stack.pop()
                    if not stack and start_index != -1:
                        arrays.append(text[start_index:i + 1])
                        start_index = -1
        return arrays

    # 尝试提取所有JSON对象，取最后一个
    json_objects = find_all_json_objects(text)
    if json_objects:
        # 取最后一个JSON对象（应该是模型生成的，而不是示例）
        json_str = json_objects[-1]
        try:
            # 清理JSON字符串
            json_str = re.sub(r',\s*(\}|\])', r'\1', json_str)  # 修复尾随逗号
            result = json.loads(json_str)
            print("✅ 成功提取最后一个JSON对象")
            return result, 'object'
        except json.JSONDecodeError as e:
            print(f"最后一个JSON对象解析失败: {e}")
            # 如果最后一个失败，尝试倒数第二个
            if len(json_objects) > 1:
                json_str = json_objects[-2]
                try:
                    json_str = re.sub(r',\s*(\}|\])', r'\1', json_str)
                    result = json.loads(json_str)
                    print("✅ 成功提取倒数第二个JSON对象")
                    return result, 'object'
                except json.JSONDecodeError as e2:
                    print(f"倒数第二个JSON对象解析失败: {e2}")

    # 尝试提取所有JSON数组，取最后一个
    json_arrays = find_all_json_arrays(text)
    if json_arrays:
        json_str = json_arrays[-1]
        try:
            json_str = re.sub(r',\s*\]', ']', json_str)  # 修复数组尾随逗号
            result = json.loads(json_str)
            print("✅ 成功提取最后一个JSON数组")
            return result, 'array'
        except json.JSONDecodeError as e:
            print(f"最后一个JSON数组解析失败: {e}")
            # 如果最后一个失败，尝试倒数第二个
            if len(json_arrays) > 1:
                json_str = json_arrays[-2]
                try:
                    json_str = re.sub(r',\s*\]', ']', json_str)
                    result = json.loads(json_str)
                    print("✅ 成功提取倒数第二个JSON数组")
                    return result, 'array'
                except json.JSONDecodeError as e2:
                    print(f"倒数第二个JSON数组解析失败: {e2}")

    # 策略3: 使用正则表达式查找所有可能的JSON，取最后一个
    json_patterns = [
        r'\{[^{}]*\{[^{}]*\}[^{}]*\}|\{[^{}]*\}',  # 嵌套对象
        r'\[[^\[\]]*\[[^\[\]]*\][^\[\]]*\]|\[[^\[\]]*\]'  # 嵌套数组
    ]

    for pattern in json_patterns:
        matches = re.findall(pattern, text, re.DOTALL)
        if matches:
            # 取最后一个匹配项
            match = matches[-1]
            try:
                cleaned = re.sub(r',\s*(\}|\])', r'\1', match)
                result = json.loads(cleaned)
                print("✅ 通过正则表达式提取最后一个JSON成功")
                return result, 'regex'
            except:
                # 如果最后一个失败，尝试倒数第二个
                if len(matches) > 1:
                    match = matches[-2]
                    try:
                        cleaned = re.sub(r',\s*(\}|\])', r'\1', match)
                        result = json.loads(cleaned)
                        print("✅ 通过正则表达式提取倒数第二个JSON成功")
                        return result, 'regex'
                    except:
                        continue

    print("❌ 所有JSON提取策略都失败了")
    print(f"原始文本片段: {text[:500]}...")
    return None, None


# 备用的简单题目生成函数
def generate_simple_questions(article, question_types):
    """生成简单的示例题目"""
    print("使用备用题目生成方案")

    questions = []
    article_preview = article[:100] + "..." if len(article) > 100 else article

    for i, q_type in enumerate(question_types):
        question = {
            "type": q_type,
            "question": f"What is the main idea of the passage regarding {q_type}?",
            "options": {
                "A": f"Option A about {q_type}",
                "B": f"Option B about {q_type}",
                "C": f"Option C about {q_type}",
                "D": f"Option D about {q_type}"
            },
            "answer": "A",
            "explanation": f"这道题考察对文章{q_type}的理解。文章内容为: {article_preview}"
        }
        questions.append(question)

    return {"questions": questions}


# 生成题目
def generate_questions(article, question_types):
    global model, tokenizer, device

    if model is None or tokenizer is None:
        return {"error": "模型未正确加载"}

    # 限制文章长度
    if len(article) > 800:
        article = article[:800] + "..."
        print(f"文章过长，已截取前800字符")

    # 构建更明确的提示词 - 要求题目和选项用英文，解析用中文
    prompt = f"""请根据以下英语文章，生成高中英语阅读题目。

文章内容：
{article}

请生成以下类型的题目：{", ".join(question_types)}

重要语言要求：
1. 题目（question）必须使用英文
2. 选项（options）必须使用英文
3. 解析（explanation）必须使用中文
4. 答案（answer）使用选项字母（A/B/C/D）

其他要求：
1. 每种题型至少生成1道题目
2. 每道题目要有4个选项（A、B、C、D）
3. 干扰项要具有合理的误导性
4. 提供正确答案和解析
5. 确保答案和解析内容完整且有教育意义
6. 请只输出JSON格式，不要包含其他任何文本
7. 不要重复我给出的示例格式，直接生成新的题目内容

请严格按照以下JSON格式输出，但不要重复这个示例结构，而是填充实际的内容：

{{
    "questions": [
        {{
            "type": "题型名称",
            "question": "完整的问题描述（必须使用英文）",
            "options": {{
                "A": "选项A的完整内容（必须使用英文）",
                "B": "选项B的完整内容（必须使用英文）", 
                "C": "选项C的完整内容（必须使用英文）",
                "D": "选项D的完整内容（必须使用英文）"
            }},
            "answer": "正确选项字母，例如'A'",
            "explanation": "详细的解析说明（必须使用中文），解释为什么这个答案是正确的"
        }}
    ]
}}

重要：请直接生成基于文章内容的实际题目，不要复制示例结构。只输出最终的JSON结果，不要包含任何其他文本。
请严格遵守语言要求：题目和选项用英文，解析用中文。
"""

    try:
        print(f"开始生成题目，文章长度: {len(article)}")
        print(f"使用设备: {device}")
        start_time = time.time()

        # 使用模型生成
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)

        # 确保输入张量在正确设备上
        inputs = {key: value.to(device) for key, value in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_new_tokens=1024,  # 增加token数量以容纳更完整的响应
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1
            )

        generation_time = time.time() - start_time
        print(f"模型生成完成，耗时: {generation_time:.2f}秒")

        # 将输出移回CPU进行解码
        if outputs.is_cuda:
            outputs = outputs.cpu()

        response = tokenizer.decode(outputs[0], skip_special_tokens=True)

        print("=" * 50)
        print("模型原始响应:")
        print(response)
        print("=" * 50)

        # 提取JSON部分 - 现在会提取最后一个JSON而不是第一个
        questions_data, json_type = extract_json_from_text(response)

        if questions_data is None:
            print("JSON解析失败，使用备用方案")
            return generate_simple_questions(article, question_types)

        # 处理不同的JSON格式
        if json_type == 'array':
            print("检测到数组格式的JSON，转换为对象格式")
            questions_data = {"questions": questions_data}

        # 验证questions数据结构
        if "questions" not in questions_data:
            print("返回数据缺少'questions'字段，使用备用方案")
            return generate_simple_questions(article, question_types)

        # 验证每个问题的完整性
        valid_questions = []
        for i, question in enumerate(questions_data["questions"]):
            # 检查必需字段
            required_fields = ["type", "question", "options", "answer", "explanation"]
            missing_fields = [field for field in required_fields if field not in question]

            if missing_fields:
                print(f"问题{i + 1}缺少字段: {missing_fields}")
                continue

            # 确保选项完整
            if not all(opt in question["options"] for opt in ["A", "B", "C", "D"]):
                print(f"问题{i + 1}的选项不完整")
                continue

            # 确保答案和解析不为空
            if not question.get("answer") or not question.get("explanation"):
                print(f"问题{i + 1}的答案或解析为空")
                continue

            valid_questions.append(question)

        if not valid_questions:
            print("没有有效的问题生成，使用备用方案")
            return generate_simple_questions(article, question_types)

        print(f"✅ 成功生成 {len(valid_questions)} 道题目")
        return {"questions": valid_questions}

    except Exception as e:
        print(f"生成题目时出错: {str(e)}")
        import traceback
        traceback.print_exc()
        return generate_simple_questions(article, question_types)


# 导出为Word文档
def export_to_word(article, questions_data, filename):
    doc = Document()

    # 标题
    doc.add_heading('英语阅读理解题目', 0)

    # 文章部分
    doc.add_heading('阅读文章', level=1)
    doc.add_paragraph(article)

    # 题目部分
    doc.add_heading('题目', level=1)

    for i, question in enumerate(questions_data["questions"], 1):
        doc.add_heading(f'题目 {i}: {question["type"]}', level=2)
        doc.add_paragraph(question["question"])

        # 选项
        for option, text in question["options"].items():
            doc.add_paragraph(f"{option}. {text}")

        # 答案和解析
        doc.add_paragraph(f"正确答案: {question['answer']}")
        doc.add_paragraph(f"解析: {question['explanation']}")
        doc.add_paragraph()  # 空行

    # 保存文件
    doc.save(filename)
    print(f"✅ 已导出文件: {filename}")


# Stability AI图片生成函数
def generate_article_image(article_text, image_style="realistic"):
    """
    根据文章内容生成配图 - 使用Stability AI API

    Args:
        article_text: 文章内容
        image_style: 图片风格 (realistic, cartoon, oil_painting, watercolor等)

    Returns:
        dict: 包含图片base64编码的字典
    """
    try:
        print(f"开始生成图片，文章长度: {len(article_text)}")

        # 从文章中提取关键信息作为提示词
        prompt = extract_image_prompt(article_text, image_style)
        print(f"生成的提示词: {prompt}")

        # 调用Stability AI API生成图片
        return generate_with_stability_ai(prompt, image_style)

    except Exception as e:
        print(f"生成图片时出错: {str(e)}")
        import traceback
        traceback.print_exc()
        return {
            "success": False,
            "error": str(e)
        }


def extract_image_prompt(article_text, style="realistic"):
    """
    从文章中提取关键信息生成图片提示词
    """
    # 截取文章前300个字符作为基础
    text_snippet = article_text[:300]

    # 简单的关键词提取
    keywords = extract_keywords(text_snippet)

    # 根据风格构建风格描述词
    style_prompts = {
        "realistic": "photorealistic, high detail, realistic lighting, 8k, ultra detailed",
        "cartoon": "cartoon style, animated, colorful, vibrant, illustration",
        "oil_painting": "oil painting, artistic, brush strokes, masterpiece, classical art",
        "watercolor": "watercolor painting, soft edges, transparent, artistic, gentle",
        "minimalist": "minimalist, simple, clean lines, elegant, modern",
        "fantasy": "fantasy art, magical, ethereal, mystical, dreamlike"
    }

    style_desc = style_prompts.get(style, "photorealistic, high detail")

    # 构建完整的提示词（Stability AI对提示词格式要求较高）
    # 添加负面提示词以提高质量
    negative_prompt = "blurry, low quality, distorted, deformed, ugly, bad anatomy"

    # 返回包含正面和负面提示词的字典
    return {
        "positive": f"{keywords}, {style_desc}, beautiful, detailed, high resolution",
        "negative": negative_prompt
    }


def extract_keywords(text):
    """
    简单关键词提取函数
    """
    # 这里可以使用更复杂的关键词提取算法
    # 简单实现：取文章中的名词和动词

    # 移除标点，转换为小写
    text = re.sub(r'[^\w\s]', ' ', text.lower())
    words = text.split()

    # 过滤常见停用词
    stopwords = set(
        ['the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was',
         'were', 'be', 'been', 'being'])
    filtered_words = [w for w in words if w not in stopwords and len(w) > 3]

    # 取前5-8个词作为关键词
    keywords = filtered_words[:8] if filtered_words else ["reading", "education", "book", "learning", "study",
                                                          "knowledge", "literature"]

    return ", ".join(keywords)


def generate_with_stability_ai(prompt_dict, style="realistic"):
    """
    使用Stability AI API生成图片 - 修正版
    """
    headers = {
        "Authorization": f"Bearer {STABILITY_API_KEY}",
        "Content-Type": "application/json",
        "Accept": "application/json"
    }

    # 1. 正确的style_preset映射（将前端选择映射到API认可的值）
    style_preset_mapping = {
        "realistic": "photographic",  # 写实 -> 照片
        "cartoon": "comic-book",  # 卡通 -> 漫画书 (也可用"anime")
        "oil_painting": "fantasy-art",  # 油画 -> 奇幻艺术
        "watercolor": "watercolor",  # 水彩 (API可能不支持，先尝试)
        "minimalist": "line-art",  # 极简 -> 线条艺术
        "fantasy": "fantasy-art"  # 奇幻 -> 奇幻艺术
    }

    # 获取映射后的style_preset，如果未映射则设为None（API将不使用此参数）
    mapped_style_preset = style_preset_mapping.get(style)

    # 2. 根据风格调整其他参数（如采样器、步数）
    style_params = {
        "realistic": {
            "cfg_scale": 7,
            "steps": 30,
            "sampler": "K_DPMPP_2M"
        },
        "cartoon": {
            "cfg_scale": 7,
            "steps": 30,
            "sampler": "K_DPM_2_ANCESTRAL"
        },
        "oil_painting": {
            "cfg_scale": 8,
            "steps": 40,
            "sampler": "K_DPMPP_2M"
        },
        "watercolor": {
            "cfg_scale": 7,
            "steps": 35,
            "sampler": "K_DPM_2_ANCESTRAL"
        },
        "minimalist": {
            "cfg_scale": 6,
            "steps": 25,
            "sampler": "DDIM"
        },
        "fantasy": {
            "cfg_scale": 8,
            "steps": 40,
            "sampler": "K_DPMPP_2M"
        }
    }

    params = style_params.get(style, style_params["realistic"])

    # 3. 构建请求数据
    data = {
        "text_prompts": [
            {
                "text": prompt_dict["positive"],
                "weight": 1.0
            },
            {
                "text": prompt_dict["negative"],
                "weight": -1.0
            }
        ],
        "cfg_scale": params["cfg_scale"],
        "height": 1024,
        "width": 1024,
        "samples": 1,
        "steps": params["steps"],
        "sampler": params["sampler"]
    }

    # 4. 只有当映射值有效且在API列表中时，才添加style_preset
    # API官方列表：['analog-film','anime','cinematic','comic-book','digital-art','enhance','fantasy-art','isometric','line-art','low-poly','modeling-compound','neon-punk','origami','photographic','pixel-art','3d-model','tile-texture']
    valid_presets = ['analog-film', 'anime', 'cinematic', 'comic-book', 'digital-art', 'enhance', 'fantasy-art',
                     'isometric', 'line-art', 'low-poly', 'modeling-compound', 'neon-punk', 'origami', 'photographic',
                     'pixel-art', '3d-model', 'tile-texture']

    if mapped_style_preset and mapped_style_preset in valid_presets:
        data["style_preset"] = mapped_style_preset
        print(f"使用Style Preset: {mapped_style_preset}")
    else:
        print(f"警告: 风格 '{style}' 映射为 '{mapped_style_preset}'，未在API预设列表中，将不使用style_preset参数。")

    # 5. 调用API（其余代码保持不变）
    print(f"调用Stability AI API，参数: {json.dumps({k: v for k, v in data.items() if k != 'text_prompts'}, indent=2)}")

    try:
        response = requests.post(STABILITY_API_URL, headers=headers, json=data, timeout=60)

        if response.status_code == 200:
            result = response.json()
            print(f"Stability AI API调用成功！")

            if "artifacts" in result and len(result["artifacts"]) > 0:
                image_base64 = result["artifacts"][0]["base64"]
                finish_reason = result["artifacts"][0].get("finishReason", "UNKNOWN")

                print(f"图片生成完成，完成原因: {finish_reason}")

                if finish_reason == "SUCCESS":
                    return {
                        "success": True,
                        "image_base64": image_base64,
                        "prompt": prompt_dict["positive"],
                        "negative_prompt": prompt_dict["negative"],
                        "finish_reason": finish_reason,
                        "style_used": mapped_style_preset or "none"
                    }
                else:
                    print(f"图片生成未完成，原因: {finish_reason}")
                    return {
                        "success": False,
                        "error": f"图片生成未完成: {finish_reason}",
                        "finish_reason": finish_reason
                    }
            else:
                print(f"API返回数据格式错误: {result}")
                return {
                    "success": False,
                    "error": "API返回数据格式错误"
                }
        else:
            error_msg = f"Stability AI API调用失败: {response.status_code}"
            try:
                error_detail = response.json()
                error_msg += f", 详情: {json.dumps(error_detail)}"
            except:
                error_msg += f", 响应: {response.text[:200]}"

            print(error_msg)
            return {
                "success": False,
                "error": error_msg
            }

    except requests.exceptions.Timeout:
        print("Stability AI API请求超时")
        return {
            "success": False,
            "error": "API请求超时，请稍后重试"
        }
    except requests.exceptions.RequestException as e:
        print(f"Stability AI API请求异常: {str(e)}")
        return {
            "success": False,
            "error": f"网络请求失败: {str(e)}"
        }


def save_image_base64(image_base64, filename):
    """
    将base64图片保存到文件
    """
    try:
        # 解码base64
        image_data = base64.b64decode(image_base64)

        # 保存为文件
        with open(filename, 'wb') as f:
            f.write(image_data)

        print(f"图片已保存: {filename}")
        return True
    except Exception as e:
        print(f"保存图片失败: {str(e)}")
        return False


# API路由
@app.route('/')
def index():
    return send_file('templates/index.html')


@app.route('/static/<path:path>')
def serve_static(path):
    return send_from_directory('static', path)


@app.route('/api/generate', methods=['POST'])
def generate():
    try:
        if request.is_json:
            data = request.json
        else:
            data = request.form

        article = data.get('article', '')
        question_types = data.get('question_types', [])

        if isinstance(question_types, str):
            question_types = json.loads(question_types)

        print(f"收到生成请求，文章长度: {len(article)}，题型: {question_types}")

        if not article:
            return jsonify({"error": "文章内容不能为空"})

        if not question_types:
            return jsonify({"error": "请至少选择一种题型"})

        result = generate_questions(article, question_types)

        if "error" not in result:
            # 保存到历史记录
            history_item = {
                "id": str(uuid.uuid4()),
                "timestamp": datetime.now().isoformat(),
                "article": article,
                "questions": result["questions"],
                "filename": "手动输入"
            }

            history = load_history()
            history.append(history_item)
            save_history(history)

        return jsonify(result)

    except Exception as e:
        print(f"API处理错误: {str(e)}")
        return jsonify({"error": f"服务器内部错误: {str(e)}"})


@app.route('/api/health', methods=['GET'])
def health_check():
    """健康检查端点"""
    model_status = "loaded" if model is not None else "not loaded"
    device_info = str(device) if device else "unknown"

    # 检查Stability API连接
    stability_status = "configured" if STABILITY_API_KEY != "sk-your-stability-api-key-here" else "not configured"

    return jsonify({
        "status": "ok",
        "model": model_status,
        "device": device_info,
        "stability_api": stability_status,
        "cuda_available": torch.cuda.is_available(),
        "timestamp": datetime.now().isoformat()
    })


@app.route('/api/history', methods=['GET'])
def get_history():
    history = load_history()
    return jsonify(history)


@app.route('/api/history/<history_id>', methods=['GET'])
def get_history_item(history_id):
    history = load_history()
    for item in history:
        if item["id"] == history_id:
            return jsonify(item)
    return jsonify({"error": "未找到该历史记录"})


@app.route('/api/history/<history_id>', methods=['DELETE'])
def delete_history_item(history_id):
    history = load_history()
    history = [item for item in history if item["id"] != history_id]
    save_history(history)
    return jsonify({"success": True})


@app.route('/api/export', methods=['POST'])
def export():
    try:
        # 支持JSON和表单两种格式
        if request.is_json:
            data = request.json
            article = data.get('article', '')
            questions_data = data.get('questions_data', {})
            filename = data.get('filename', '英语阅读题目.docx')
        else:
            article = request.form.get('article', '')
            questions_data_str = request.form.get('questions_data', '{}')
            filename = request.form.get('filename', '英语阅读题目.docx')
            questions_data = json.loads(questions_data_str)

        print(f"收到导出请求，文件名: {filename}")

        if not article or not questions_data:
            return jsonify({"error": "导出数据不完整"})

        export_to_word(article, questions_data, filename)
        return send_file(filename, as_attachment=True)
    except Exception as e:
        print(f"导出失败: {str(e)}")
        return jsonify({"error": f"导出失败: {str(e)}"})


@app.route('/api/generate_image', methods=['POST'])
def generate_image():
    """
    生成文章配图API接口 - 使用Stability AI
    """
    try:
        if request.is_json:
            data = request.json
        else:
            data = request.form

        article = data.get('article', '')
        image_style = data.get('style', 'realistic')

        if not article:
            return jsonify({"error": "文章内容不能为空"})

        # 检查API密钥是否配置
        if STABILITY_API_KEY == "sk-your-stability-api-key-here":
            return jsonify({
                "success": False,
                "message": "Stability AI API密钥未配置，请设置STABILITY_API_KEY环境变量",
                "placeholder": True,
                "placeholder_url": "/static/images/placeholder.jpg"
            })

        # 生成图片
        result = generate_article_image(article, image_style)

        if result.get("success", False):
            # 如果有base64图片，保存到本地
            if "image_base64" in result:
                filename = f"static/images/article_{uuid.uuid4().hex[:8]}.png"
                os.makedirs(os.path.dirname(filename), exist_ok=True)

                if save_image_base64(result["image_base64"], filename):
                    result["local_url"] = f"/{filename}"

            return jsonify(result)
        else:
            # 生成失败时返回占位图片信息
            return jsonify({
                "success": False,
                "message": result.get("error", "图片生成失败"),
                "placeholder": True,
                "placeholder_url": "/static/images/placeholder.jpg"
            })

    except Exception as e:
        print(f"图片生成API错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({
            "success": False,
            "error": f"服务器内部错误: {str(e)}"
        })


# 添加一个获取图片风格列表的接口
@app.route('/api/image_styles', methods=['GET'])
def get_image_styles():
    """
    获取可用的图片风格列表
    """
    styles = [
        {"id": "realistic", "name": "写实风格", "description": "照片般真实的图像，适合正式文章"},
        {"id": "cartoon", "name": "卡通风格", "description": "动漫卡通风格的图像，适合轻松内容"},
        {"id": "oil_painting", "name": "油画风格", "description": "古典油画效果的图像，富有艺术感"},
        {"id": "watercolor", "name": "水彩风格", "description": "水彩画效果的图像，柔和自然"},
        {"id": "minimalist", "name": "极简风格", "description": "简洁线条和形状的图像，现代感强"},
        {"id": "fantasy", "name": "奇幻风格", "description": "奇幻魔法主题的图像，富有想象力"}
    ]

    # 检查API状态
    api_configured = STABILITY_API_KEY != "sk-your-stability-api-key-here"

    return jsonify({
        "styles": styles,
        "default_style": "realistic",
        "api_configured": api_configured,
        "api_name": "Stability AI"
    })


# 错误处理
@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "请求的资源不存在"}), 404


@app.errorhandler(500)
def server_error(e):
    return jsonify({"error": "服务器内部错误"}), 500


if __name__ == '__main__':
    # 创建必要的目录
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    os.makedirs('static/images', exist_ok=True)

    # 创建占位图片文件（如果不存在）
    placeholder_path = 'static/images/placeholder.jpg'
    if not os.path.exists(placeholder_path):
        # 创建一个简单的占位图片
        img = Image.new('RGB', (400, 300), color='lightgray')
        draw = ImageDraw.Draw(img)
        draw.text((100, 140), "配图生成区域", fill='gray')
        img.save(placeholder_path)

    print("=" * 60)
    print("🚀 英语阅读题生成系统启动中...")
    print("=" * 60)

    # 显示Stability AI配置状态
    if STABILITY_API_KEY == "sk-your-stability-api-key-here":
        print("⚠️  Stability AI API密钥未配置，图片生成功能将不可用")
        print("   请设置环境变量: export STABILITY_API_KEY='your-api-key'")
    else:
        print("✅  Stability AI API已配置")

    # 加载模型
    model_loaded = load_model()

    if not model_loaded:
        print("❌ 模型加载失败，系统将以有限功能运行")

    # 获取主机IP
    try:
        import socket

        hostname = socket.gethostname()
        local_ip = socket.gethostbyname(hostname)
        print(f"📍 本地IP地址: {local_ip}")
    except:
        local_ip = "无法获取"
        print("❌ 无法获取本地IP地址")

    print("=" * 60)
    print("✅ 英语阅读题生成系统已启动!")
    print(f"🖥️  本地访问: http://127.0.0.1:5000")
    print(f"🌐 网络访问: http://{local_ip}:5000")
    print("=" * 60)

    # 监听所有网络接口，允许外部访问
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)