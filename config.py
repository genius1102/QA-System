"""
全局配置 —— 模型、路径、生成参数集中管理

使用方式：
    from config import MODEL_NAME, GENERATION_CONFIG
"""

import os
import sys

# --- Windows 终端编码修复 ---
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# --- 国内 HuggingFace 镜像 ---
if not os.environ.get("HF_ENDPOINT"):
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# ============================================================
# 1. 模型选择
# ============================================================

# 推荐模型（按优先级排列）
#   方案 A: Qwen2.5-1.5B-Instruct  ← 首选，中文最佳，指令微调完善
#   方案 B: Qwen2.5-1.5B            ← 基座模型，需自己写 prompt 引导
#   方案 C: deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B  ← 推理强，但偏啰嗦
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
LOCAL_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "models", "Qwen2.5-1.5B-Instruct")

# ============================================================
# 2. 路径配置
# ============================================================

# 项目根目录
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# 模型缓存目录（下载的预训练模型存这里）
MODEL_CACHE_DIR = os.path.join(PROJECT_ROOT, "data", "models")

# 数据目录
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

# LoRA 微调输出目录
LORA_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "lora_output")

# 确保目录存在
for _dir in [MODEL_CACHE_DIR, DATA_DIR, LORA_OUTPUT_DIR]:
    os.makedirs(_dir, exist_ok=True)

# ============================================================
# 3. 生成参数（推理时使用）
# ============================================================

GENERATION_CONFIG = {
    "max_new_tokens": 512,        # 最大生成长度
    "temperature": 0.7,           # 随机性：0=确定，1=随机
    "top_p": 0.9,                 # 核采样：只从累积概率 top 90% 的词中采样
    "top_k": 50,                  # Top-K 采样：只考虑概率最高的 50 个词
    "repetition_penalty": 1.1,    # 防重复：>1 惩罚已出现的词
    "do_sample": True,            # 是否采样（False = 贪心解码）
    "pad_token_id": None,         # 稍后从 tokenizer 自动获取
    "eos_token_id": None,         # 同上
}

# ============================================================
# 4. Prompt 模板
# ============================================================

# Qwen2.5 系列使用 ChatML 格式
# 参考：https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct
QWEN_CHAT_TEMPLATE = """<|im_start|>system
{system_prompt}<|im_end|>
<|im_start|>user
{question}<|im_end|>
<|im_start|>assistant
"""

# 系统提示词
SYSTEM_PROMPT = "你是一个 IT 技术专家，擅长回答编程、框架、工具、架构等技术问题。请提供准确、实用的回答，必要时给出代码示例。"

# DeepSeek-R1 模板（如果选方案 C，取消下面注释）
# DEEPSEEK_CHAT_TEMPLATE = """<｜begin▁of▁sentence｜>User: {system_prompt}\n\n{question}\n\nAssistant:"""

# ============================================================
# 5. 微调超参数（任务二用）
# ============================================================

LORA_CONFIG = {
    "r": 8,                      # LoRA 秩
    "lora_alpha": 32,            # 缩放系数
    "lora_dropout": 0.1,         # Dropout 防过拟合
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
}

TRAINING_CONFIG = {
    "num_epochs": 3,
    "batch_size": 4,
    "learning_rate": 2e-4,
    "fp16": True,
    "logging_steps": 10,
    "save_steps": 200,
    "warmup_ratio": 0.03,
    "max_seq_length": 1024,
}

# ============================================================
# 6. 设备检测
# ============================================================

def detect_device():
    """检测可用设备并返回设备类型字符串"""
    try:
        import mindspore as ms
        if ms.get_context("device_target") == "GPU":
            return "gpu"
        return "cpu"
    except Exception:
        pass

    try:
        import torch
        if torch.cuda.is_available():
            return "gpu"
    except ImportError:
        pass

    return "cpu"


if __name__ == "__main__":
    print(f"项目根目录: {PROJECT_ROOT}")
    print(f"默认模型:   {MODEL_NAME}")
    print(f"模型缓存:   {MODEL_CACHE_DIR}")
    print(f"检测到设备: {detect_device()}")
