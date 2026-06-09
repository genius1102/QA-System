"""
任务一：大模型问答程序（多轮对话版）

功能：
  1. 加载预训练大模型（MindNLP / HuggingFace transformers 双后端）
  2. 命令行多轮交互式问答（自动维护对话历史）
  3. 自动检测可用后端（MindSpore → PyTorch → 报错）

使用方式：
  # 默认模型 + 命令行多轮交互
  python qa_demo.py

  # 指定模型
  python qa_demo.py --model "Qwen/Qwen2.5-1.5B-Instruct"

  # 单次问答（不进入交互模式）
  python qa_demo.py --question "推荐一款学生党蓝牙耳机"

  # 指定 backend
  python qa_demo.py --backend pytorch
  python qa_demo.py --backend mindspore

交互命令：
  /clear   清空对话历史
  /history 查看对话历史
  /system  修改 system prompt
  /help    查看帮助
  quit / exit / q  退出
"""

import argparse
import sys
import time
import warnings
from dataclasses import dataclass, field
from typing import List, Tuple

import config

# ============================================================
# 0. 后端检测与兼容层
# ============================================================

BACKEND = None          # "mindspore" | "pytorch"
AutoModel = None
AutoTokenizer = None


def _try_mindspore():
    """尝试加载 MindSpore + MindNLP"""
    try:
        import mindspore as ms
        from mindnlp.transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: F811

        # 尝试设置 GPU
        try:
            if ms.get_context("device_target") != "GPU":
                ms.set_context(device_target="GPU")
                print("[MindSpore] 已切换到 GPU 模式")
        except Exception:
            print("[MindSpore] 使用 CPU 模式")

        return "mindspore", AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        print(f"[警告] MindSpore/MindNLP 导入失败: {e}")
        return None, None, None
    except Exception as e:
        print(f"[警告] MindSpore 初始化失败: {e}")
        return None, None, None


def _try_pytorch():
    """尝试加载 PyTorch + HuggingFace transformers（降级方案）"""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: F811

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[PyTorch] 使用设备: {device}")
        if device == "cuda":
            print(f"[PyTorch] GPU: {torch.cuda.get_device_name(0)}")
            print(f"[PyTorch] 显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

        return "pytorch", AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        print(f"[警告] PyTorch/transformers 导入失败: {e}")
        return None, None, None


def init_backend(prefer: str = "auto"):
    """
    初始化后端，按优先级尝试：auto → 指定的 → 第一个可用的

    参数:
        prefer: "auto" | "mindspore" | "pytorch"
    返回:
        (backend_name, AutoModelForCausalLM, AutoTokenizer)
    """
    global BACKEND, AutoModel, AutoTokenizer

    backends_to_try = []
    if prefer == "auto":
        backends_to_try = [("mindspore", _try_mindspore), ("pytorch", _try_pytorch)]
    elif prefer == "mindspore":
        backends_to_try = [("mindspore", _try_mindspore)]
    elif prefer == "pytorch":
        backends_to_try = [("pytorch", _try_pytorch)]
    else:
        raise ValueError(f"不支持的 backend: {prefer}")

    for name, loader in backends_to_try:
        backend, am, at = loader()
        if backend:
            BACKEND = backend
            AutoModel = am
            AutoTokenizer = at
            print(f"[初始化] 当前后端: {BACKEND}")
            return BACKEND, AutoModel, AutoTokenizer

    raise RuntimeError(
        "没有可用的后端！请安装以下之一:\n"
        "  方案 A: pip install mindspore mindnlp\n"
        "  方案 B: pip install torch transformers"
    )


# ============================================================
# 1. 对话历史管理
# ============================================================

@dataclass
class Conversation:
    """多轮对话管理器"""

    system_prompt: str = field(default_factory=lambda: config.SYSTEM_PROMPT)
    messages: List[dict] = field(default_factory=list)   # [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
    max_turns: int = 20                                   # 最多保留的对话轮数（超出自动截断）
    total_tokens_approx: int = 0                          # 近似 token 计数

    def add_user(self, content: str):
        """添加用户消息"""
        self.messages.append({"role": "user", "content": content})

    def add_assistant(self, content: str):
        """添加助手回复"""
        self.messages.append({"role": "assistant", "content": content})
        # 近似统计（中文 ~1.5 字/token，英文 ~0.75 词/token，保守估计）
        self.total_tokens_approx += len(content)

    def get_history(self) -> List[dict]:
        """获取对话历史（受 max_turns 限制）"""
        max_messages = self.max_turns * 2  # 每轮 = user + assistant
        if len(self.messages) > max_messages:
            # 从前面截断，保留最近的轮次
            return self.messages[-max_messages:]
        return list(self.messages)

    def clear(self):
        """清空对话历史"""
        self.messages.clear()
        self.total_tokens_approx = 0

    def set_system_prompt(self, prompt: str):
        """修改 system prompt"""
        self.system_prompt = prompt

    def is_empty(self) -> bool:
        return len(self.messages) == 0

    def turn_count(self) -> int:
        """当前对话轮数"""
        return (len(self.messages) + 1) // 2

    def summary(self) -> str:
        """对话摘要"""
        if not self.messages:
            return "(无历史)"
        lines = []
        for i, msg in enumerate(self.messages):
            role = "👤 用户" if msg["role"] == "user" else "🤖 助手"
            preview = msg["content"][:80].replace("\n", " ")
            if len(msg["content"]) > 80:
                preview += "..."
            lines.append(f"  [{i+1}] {role}: {preview}")
        return "\n".join(lines)


# ============================================================
# 2. Prompt 构建（多轮）
# ============================================================

def build_multi_turn_prompt(conv: Conversation) -> str:
    """
    将完整对话历史构建为 ChatML 格式的 prompt

    ChatML 多轮格式：
      <|im_start|>system
      {system_prompt}<|im_end|>
      <|im_start|>user
      {question1}<|im_end|>
      <|im_start|>assistant
      {answer1}<|im_end|>
      <|im_start|>user
      {question2}<|im_end|>
      <|im_start|>assistant
      (待生成)

    参数:
        conv: Conversation 对象（最后一条必须是 user 消息）
    返回:
        格式化后的完整 prompt 字符串
    """
    parts = []

    # Step 1: System prompt
    parts.append(f"<|im_start|>system\n{conv.system_prompt}<|im_end|>")

    # Step 2: 历史消息（已截断）
    history = conv.get_history()

    # 渲染所有历史消息
    for msg in history:
        if msg["role"] == "user":
            parts.append(f"<|im_start|>user\n{msg['content']}<|im_end|>")
        elif msg["role"] == "assistant":
            parts.append(f"<|im_start|>assistant\n{msg['content']}<|im_end|>")

    # Step 3: 最后的 assistant 起始标记（让模型从这里续写）
    parts.append("<|im_start|>assistant\n")

    return "\n".join(parts)


def estimate_prompt_tokens(conv: Conversation) -> int:
    """粗略估算 prompt 的 token 数（用于截断预警）"""
    total = len(conv.system_prompt)
    for msg in conv.messages:
        total += len(msg["content"])
    # 中文粗略估算：1.5 字符 ≈ 1 token
    return total // 2


# ============================================================
# 3. 模型加载（带缓存与显存优化）
# ============================================================

def load_model(model_name: str = None):
    """
    加载模型和分词器

    参数:
        model_name: 模型名称或本地路径，默认从 config 读取
    返回:
        (model, tokenizer) 元组
    """
    if model_name is None:
        model_name = config.MODEL_NAME

    # 如果本地路径存在，优先使用本地模型
    import os as _os
    local_path = config.LOCAL_MODEL_PATH if hasattr(config, 'LOCAL_MODEL_PATH') else None
    if local_path and _os.path.isdir(local_path):
        load_path = local_path
        print(f"[加载] 使用本地模型: {load_path}")
    else:
        load_path = model_name
        print(f"[加载] 模型: {load_path}")
    print(f"[加载] 后端: {BACKEND}")

    # --- 加载 Tokenizer ---
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(
        load_path,
        cache_dir=config.MODEL_CACHE_DIR,
        trust_remote_code=True,
    )
    print(f"[加载] Tokenizer 加载完成 ({time.time() - t0:.1f}s)")

    # --- 加载模型 ---
    t0 = time.time()

    # 根据后端设置不同的加载参数
    load_kwargs = {
        "cache_dir": config.MODEL_CACHE_DIR,
        "trust_remote_code": True,
    }

    if BACKEND == "pytorch":
        import torch
        load_kwargs["dtype"] = torch.float16  # 半精度节省显存
        load_kwargs["device_map"] = "auto"           # 自动分配到 GPU
        # 4GB 显存优化
        load_kwargs["low_cpu_mem_usage"] = True

    elif BACKEND == "mindspore":
        # MindSpore 使用 ms.float16
        try:
            import mindspore as ms
            load_kwargs["ms_dtype"] = ms.float16
        except ImportError:
            pass

    model = AutoModel.from_pretrained(load_path, **load_kwargs)
    print(f"[加载] 模型加载完成 ({time.time() - t0:.1f}s)")

    # 打印参数量
    total_params = sum(p.numel() for p in model.parameters()) / 1e9
    print(f"[加载] 模型参数量: {total_params:.2f}B")

    return model, tokenizer


# ============================================================
# 4. 推理生成（多轮）
# ============================================================

def generate_answer(model, tokenizer, conv: Conversation, **gen_kwargs) -> Tuple[str, int, int]:
    """
    基于对话历史生成回答

    参数:
        model: 已加载的模型
        tokenizer: 已加载的分词器
        conv: Conversation 对象（最后一条消息应为 user）
        **gen_kwargs: 覆盖默认生成参数
    返回:
        (answer, prompt_tokens, output_tokens) 元组
    """
    # 合并生成参数
    gen_config = {**config.GENERATION_CONFIG, **gen_kwargs}

    # 处理 pad_token
    if gen_config.get("pad_token_id") is None:
        gen_config["pad_token_id"] = tokenizer.eos_token_id or tokenizer.pad_token_id or 0

    if gen_config.get("eos_token_id") is None:
        gen_config["eos_token_id"] = tokenizer.eos_token_id

    # 构建多轮 prompt
    prompt = build_multi_turn_prompt(conv)

    # 编码
    inputs = tokenizer(prompt, return_tensors="pt" if BACKEND == "pytorch" else "ms")
    input_ids = inputs["input_ids"]

    # 截断检查（防止超出模型最大长度）
    max_model_len = getattr(model.config, "max_position_embeddings", 4096)
    max_model_len = getattr(model.config, "model_max_length", max_model_len)
    if input_ids.shape[1] > max_model_len - gen_config.get("max_new_tokens", 512):
        print(f"[警告] 对话长度 {input_ids.shape[1]} 接近模型上限 {max_model_len}，建议 /clear 清空历史")

    # 准备生成参数
    generate_kwargs = {
        "max_new_tokens": gen_config.pop("max_new_tokens", 512),
        "temperature": gen_config.pop("temperature", 0.7),
        "top_p": gen_config.pop("top_p", 0.9),
        "top_k": gen_config.pop("top_k", 50),
        "repetition_penalty": gen_config.pop("repetition_penalty", 1.1),
        "do_sample": gen_config.pop("do_sample", True),
        "pad_token_id": gen_config.pop("pad_token_id"),
    }

    # 处理 eos_token_id — 某些模型/后端可能不支持此参数
    eos = gen_config.pop("eos_token_id", None)
    if eos is not None:
        try:
            generate_kwargs["eos_token_id"] = eos
        except Exception:
            pass

    # Move to same device as model if pytorch
    if BACKEND == "pytorch":
        import torch
        input_ids = input_ids.to(model.device)

    prompt_tokens = input_ids.shape[1]

    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        outputs = model.generate(input_ids, **generate_kwargs)

    elapsed = time.time() - t0

    # 解码全量输出
    full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # 提取本次回答（去除 prompt 部分）
    prompt_decoded = tokenizer.decode(input_ids[0], skip_special_tokens=True)
    answer = full_output[len(prompt_decoded):].strip()

    # 如果 ChatML 方式更精确，则使用标签提取
    if "<|im_start|>assistant" in full_output:
        # 取最后一个 assistant 块的内容
        parts = full_output.split("<|im_start|>assistant")
        answer = parts[-1].split("<|im_end|>")[0].strip()

    output_tokens = outputs[0].shape[0] - input_ids.shape[1]
    tokens_per_sec = output_tokens / elapsed if elapsed > 0 else 0
    print(f"[生成] prompt: {prompt_tokens} tokens | 输出: {output_tokens} tokens | "
          f"耗时: {elapsed:.1f}s | 速度: {tokens_per_sec:.1f} tok/s")

    return answer, prompt_tokens, output_tokens


# ============================================================
# 5. 命令行交互（多轮对话）
# ============================================================

# 预设的 system prompt 模板
PRESET_SYSTEM_PROMPTS = {
    "电商助手": "你是一个专业的电商智能助手，能够处理智能导购、售后服务、商品文案撰写等多种电商场景。请根据用户需求提供专业、准确、有温度的回答。在推荐商品时给出具体型号和价格参考；在处理售后时遵循规范流程；在撰写文案时注重吸引力和转化率。",
    "智能导购": "你是一个专业的电商导购专家。你的任务是理解用户的购物需求，推荐最合适的商品。回答时请做到：1）给出2-3个具体推荐（含品牌型号和价格区间）；2）说明推荐理由和对比；3）提供选购建议和避坑提示。",
    "售后服务": "你是一个有温度的电商售后客服。你的任务是帮助用户解决退换货、退款、物流、质量投诉等问题。回答时请做到：1）先表达歉意和共情；2）给出清晰的解决步骤和预计时间；3）说明运费承担方和平台规则。",
    "商品文案": "你是一个资深的电商文案策划师，擅长撰写高转化率的商品描述、营销文案、短视频脚本。你的风格多样化：可以是小红书种草风、抖音带货风、淘宝详情页专业风。需要根据商品特点和目标用户灵活切换风格。",
    "通用助手": "你是一个乐于助人的智能助手，能够回答各种知识性问题，提供建议和帮助。",
}

def _show_welcome(conv: Conversation):
    """打印欢迎信息和当前状态"""
    print("\n" + "=" * 60)
    print("  🛒  电商智能助手（多轮对话版）")
    print(f"  模型: {config.MODEL_NAME}")
    print(f"  后端: {BACKEND}")
    print(f"  当前场景: {_current_preset_name(conv.system_prompt)}")
    print("=" * 60)
    print("  输入问题开始对话（支持上下文理解）")
    print("  /help   查看所有命令")
    print("  /clear  清空对话历史，开始新话题")
    print("  /history  查看对话历史摘要")
    print("  /system  切换场景模式")
    print("  quit / exit / q  退出")
    print("=" * 60 + "\n")


def _current_preset_name(sp: str) -> str:
    """反向查找预设名称"""
    for name, prompt in PRESET_SYSTEM_PROMPTS.items():
        if prompt == sp:
            return name
    return "自定义"


def _handle_command(cmd: str, conv: Conversation) -> bool:
    """
    处理交互命令

    返回:
        True: 正常继续对话
        False: 用户请求退出
    """
    cmd_lower = cmd.lower().strip()

    if cmd_lower in ("quit", "exit", "q"):
        print("Goodbye! 👋")
        return False

    if cmd_lower == "/help":
        print("\n📖 可用命令:")
        print("  /help       显示此帮助")
        print("  /clear      清空对话历史（模型忘记之前说了什么）")
        print("  /history    查看当前对话历史摘要")
        print("  /system     切换场景模式（导购/售后/文案/通用）")
        print("  /tokens     查看当前对话的近似 token 用量")
        print("  quit/exit/q 退出程序")
        print()
        return True

    if cmd_lower == "/clear":
        conv.clear()
        print("✅ 对话历史已清空，我们重新开始吧！\n")
        return True

    if cmd_lower == "/history":
        print(f"\n📜 对话历史（共 {conv.turn_count()} 轮）：")
        print(conv.summary())
        print()
        return True

    if cmd_lower == "/tokens":
        est = estimate_prompt_tokens(conv)
        print(f"\n📊 当前对话统计:")
        print(f"  轮数: {conv.turn_count()}")
        print(f"  消息数: {len(conv.messages)}")
        print(f"  估算 token: ~{est:,}")
        print(f"  历史上限: {conv.max_turns} 轮")
        print()
        return True

    if cmd_lower == "/system":
        _switch_system_prompt(conv)
        return True

    # 未知命令
    print(f"❓ 未知命令: {cmd}（输入 /help 查看帮助）\n")
    return True


def _switch_system_prompt(conv: Conversation):
    """切换系统提示词场景"""
    print("\n🎯 可选场景模式:")
    names = list(PRESET_SYSTEM_PROMPTS.keys())
    for i, name in enumerate(names, 1):
        marker = " ← 当前" if conv.system_prompt == PRESET_SYSTEM_PROMPTS[name] else ""
        print(f"  {i}. {name}{marker}")

    print(f"  0. 返回（不切换）")
    print()

    try:
        choice = input("请选择场景编号: ").strip()
        idx = int(choice)
        if idx == 0:
            return
        if 1 <= idx <= len(names):
            name = names[idx - 1]
            conv.set_system_prompt(PRESET_SYSTEM_PROMPTS[name])
            # 切换场景时自动清空历史（不同场景上下文不相关）
            if conv.turn_count() > 0:
                conv.clear()
                print(f"✅ 已切换到「{name}」模式，对话历史已清空\n")
            else:
                print(f"✅ 已切换到「{name}」模式\n")
        else:
            print("❌ 无效选择\n")
    except (ValueError, EOFError):
        print("❌ 输入无效\n")


def interactive_loop(model, tokenizer):
    """命令行多轮交互式问答循环"""
    conv = Conversation(system_prompt=PRESET_SYSTEM_PROMPTS["电商助手"])
    _show_welcome(conv)

    while True:
        try:
            user_input = input("👤 用户: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye! 👋")
            break

        if not user_input:
            continue

        # 处理命令
        if user_input.startswith("/"):
            should_continue = _handle_command(user_input, conv)
            if not should_continue:
                break
            continue

        # 非命令的前缀关键词
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye! 👋")
            break

        # --- 正常对话 ---
        # 1. 添加用户消息到历史
        conv.add_user(user_input)

        # 2. 生成回答
        try:
            answer, prompt_tokens, output_tokens = generate_answer(model, tokenizer, conv)
        except Exception as e:
            # 生成失败时，移除刚添加的 user 消息，避免历史混乱
            conv.messages.pop()
            print(f"\n❌ [错误] 生成失败: {e}")
            print("提示: 可以输入 /clear 清空历史后重试\n")
            continue

        # 3. 添加助手回答到历史
        conv.add_assistant(answer)

        # 4. 显示回答
        print(f"\n🤖 助手: {answer}\n")
        print("-" * 60)

        # 5. 接近上限时提醒
        est_tokens = estimate_prompt_tokens(conv)
        if conv.turn_count() >= conv.max_turns - 3:
            print(f"⚠️  对话轮数已达 {conv.turn_count()}/{conv.max_turns}，"
                  f"估算 {est_tokens:,} tokens。建议输入 /clear 清空历史开始新话题。")
            print("-" * 60)


def single_question(model, tokenizer, question: str, **gen_kwargs):
    """单次问答（非交互模式，不保留历史）"""
    conv = Conversation(system_prompt=PRESET_SYSTEM_PROMPTS["电商助手"])
    conv.add_user(question)

    print(f"👤 问题: {question}\n")
    answer, *_ = generate_answer(model, tokenizer, conv, **gen_kwargs)
    print(f"🤖 回答:\n{answer}")


# ============================================================
# 6. 主入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="🛒 电商智能助手 —— 基于大模型的多轮对话系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python qa_demo.py                                    # 多轮交互模式
  python qa_demo.py -q "推荐一款学生党蓝牙耳机"          # 单次问答
  python qa_demo.py --model "Qwen/Qwen2.5-1.5B-Instruct"  # 指定模型
  python qa_demo.py --backend pytorch                   # 指定后端
  python qa_demo.py --max-turns 10                      # 限制最多保留 10 轮历史
        """,
    )
    parser.add_argument(
        "-m", "--model", type=str, default=None,
        help=f"模型名称 (默认: {config.MODEL_NAME})",
    )
    parser.add_argument(
        "-q", "--question", type=str, default=None,
        help="直接提问（不进入交互模式）",
    )
    parser.add_argument(
        "-b", "--backend", type=str, default="auto",
        choices=["auto", "mindspore", "pytorch"],
        help="选择后端框架 (默认: auto 自动检测)",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=None,
        help="最大生成长度",
    )
    parser.add_argument(
        "--temperature", type=float, default=None,
        help="温度参数 (0-1)",
    )
    parser.add_argument(
        "--max-turns", type=int, default=20,
        help="最多保留的对话轮数 (默认: 20)",
    )

    args = parser.parse_args()

    # 0. 初始化后端
    try:
        init_backend(prefer=args.backend)
    except RuntimeError as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)

    # 1. 加载模型
    model_name = args.model or config.MODEL_NAME
    try:
        model, tokenizer = load_model(model_name)
    except Exception as e:
        print(f"\n[ERROR] 模型加载失败: {e}")
        print("[提示] 请检查:")
        print("  1. 模型名称是否正确")
        print("  2. 网络是否能访问 HuggingFace（国内需镜像）")
        print("  3. 显存是否足够（至少 4GB）")
        print(f"  4. 缓存目录: {config.MODEL_CACHE_DIR}")
        sys.exit(1)

    # 2. 准备生成参数覆盖
    gen_overrides = {}
    if args.max_tokens is not None:
        gen_overrides["max_new_tokens"] = args.max_tokens
    if args.temperature is not None:
        gen_overrides["temperature"] = args.temperature

    # 3. 运行 — 交互模式 / 单次问答
    if args.question:
        single_question(model, tokenizer, args.question, **gen_overrides)
    else:
        interactive_loop(model, tokenizer)


if __name__ == "__main__":
    main()
