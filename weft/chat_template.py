"""
weft/chat_template.py
=====================
Unified chat-template detection, Jinja-free built-in rendering, HuggingFace
`apply_chat_template` integration, and turn-stop token resolution for WEFT
evaluation, CLI chat, and HTTP serving.

Supported built-in families (matching `csrc/cli/weft_chat_template.h`):
- `gemma4`: `<bos><|turn>system\n...<turn|>\n<|turn>user\n...<turn|>\n<|turn>model\n`
- `gemma3`: `<bos><start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n`
- `gemma2`: `<bos><start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n` (no system role)
- `qwen25` / `chatml`: `<|im_start|>system\n...<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n`
- `llama3`: `<|begin_of_text|><|start_header_id|>...<|end_header_id|>\n\n...<|eot_id|>`
- `phi3`: `<|user|>\n...<|end|>\n<|assistant|>\n`
- `mistral3`: `<s>[INST] ...[/INST] ...</s>`
"""

from __future__ import annotations

import datetime
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

_PHI3_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}{{'<|system|>\n' + message['content'] + '<|end|>\n'}}"
    "{% elif message['role'] == 'user' %}{{'<|user|>\n' + message['content'] + '<|end|>\n'}}"
    "{% elif message['role'] == 'assistant' %}{{'<|assistant|>\n' + message['content'] + '<|end|>\n'}}"
    "{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|assistant|>\n' }}{% else %}{{ eos_token }}{% endif %}"
)

_TURN_STOP_CANDIDATES: Tuple[str, ...] = (
    "<turn|>",
    "<end_of_turn>",
    "<|im_end|>",
    "<|eot_id|>",
    "<|end|>",
)

_GEMMA4_THOUGHT_RE = re.compile(r"<\|channel>thought\n.*?\n?<channel\|>", flags=re.DOTALL)


def _strip_gemma4_thinking(text: str) -> str:
    return _GEMMA4_THOUGHT_RE.sub("", text).strip()


def detect_chat_family(chat_template: Optional[str]) -> Optional[str]:
    if not chat_template:
        return None
    c = chat_template
    if "Google Gemma 4 Canonical Chat Template" in c or ("<|turn>" in c and "<turn|>" in c):
        return "gemma4"
    if "<|im_start|>" in c and "You are Qwen, created by Alibaba Cloud" in c:
        return "qwen25"
    if "<|start_header_id|>" in c and "Cutting Knowledge Date" in c:
        return "llama3"
    if "<start_of_turn>" in c and "System role not supported" in c:
        return "gemma2"
    if "<start_of_turn>" in c and "first_user_prefix" in c and "<start_of_image>" in c:
        return "gemma3"
    if c == _PHI3_TEMPLATE:
        return "phi3"
    if "[AVAILABLE_TOOLS]" in c and "[INST]" in c and "[TOOL_CALLS]" in c:
        return "mistral3"
    if "<|im_start|>" in c and "<|im_end|>" in c:
        return "chatml"
    return None


def render_builtin_chat_template(
    messages: Sequence[Dict[str, str]],
    family: str,
    bos_token: str = "",
    eos_token: str = "",
    add_generation_prompt: bool = True,
    enable_thinking: bool = False,
) -> str:
    ms = [{"role": str(m["role"]), "content": str(m["content"])} for m in messages]
    out: List[str] = []

    if family == "gemma4":
        if bos_token:
            out.append(bos_token)
        idx = 0
        if ms and ms[0]["role"] in ("system", "developer"):
            out.append(f"<|turn>system\n{ms[0]['content'].strip()}<turn|>\n")
            idx = 1
        elif enable_thinking:
            out.append("<|turn>system\n<|think|><turn|>\n")
        for i in range(idx, len(ms)):
            role = ms[i]["role"]
            if role not in ("user", "assistant", "model"):
                raise ValueError(f"gemma4 template: unsupported role {role!r}")
            g_role = "model" if role in ("assistant", "model") else "user"
            body = _strip_gemma4_thinking(ms[i]["content"]) if g_role == "model" else ms[i]["content"].strip()
            out.append(f"<|turn>{g_role}\n{body}<turn|>\n")
        if add_generation_prompt:
            out.append("<|turn>model\n")
            if enable_thinking:
                out.append("<|channel>thought\n")
        return "".join(out)

    if family in ("qwen25", "chatml"):
        if not ms or ms[0]["role"] != "system":
            if family == "qwen25":
                out.append("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n")
        for m in ms:
            out.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        if add_generation_prompt:
            out.append("<|im_start|>assistant\n")
        return "".join(out)

    if family == "llama3":
        today = datetime.date.today().strftime("%d %b %Y")
        if bos_token:
            out.append(bos_token)
        idx = 0
        sys_txt = ""
        if ms and ms[0]["role"] == "system":
            sys_txt = ms[0]["content"].strip()
            idx = 1
        out.append(
            f"<|start_header_id|>system<|end_header_id|>\n\n"
            f"Cutting Knowledge Date: December 2023\nToday Date: {today}\n\n"
            f"{sys_txt}<|eot_id|>"
        )
        for m in ms[idx:]:
            out.append(f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content'].strip()}<|eot_id|>")
        if add_generation_prompt:
            out.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        return "".join(out)

    if family == "phi3":
        for m in ms:
            if m["role"] in ("system", "user", "assistant"):
                out.append(f"<|{m['role']}|>\n{m['content']}<|end|>\n")
        out.append("<|assistant|>\n" if add_generation_prompt else eos_token)
        return "".join(out)

    if family == "mistral3":
        if bos_token:
            out.append(bos_token)
        idx = 0
        sys_txt = ""
        has_sys = False
        if ms and ms[0]["role"] == "system":
            sys_txt = ms[0]["content"]
            has_sys = True
            idx = 1
        for k in range(idx, len(ms)):
            role = ms[k]["role"]
            if role not in ("user", "assistant"):
                raise ValueError(f"mistral3 template: unsupported role {role!r}")
            if (role == "user") != ((k - idx) % 2 == 0):
                raise ValueError("Conversation roles must alternate user/assistant")
            if role == "user":
                prefix = f"{sys_txt}\n\n" if (k + 1 == len(ms) and has_sys) else ""
                out.append(f"[INST] {prefix}{ms[k]['content']}[/INST]")
            else:
                out.append(f" {ms[k]['content'].strip()}{eos_token}")
        return "".join(out)

    if family == "gemma3":
        if bos_token:
            out.append(bos_token)
        idx = 1 if (ms and ms[0]["role"] == "system") else 0
        prefix = f"{ms[0]['content']}\n\n" if idx else ""
        for i in range(idx, len(ms)):
            role = ms[i]["role"]
            if (role == "user") != (((i - idx) % 2) == 0):
                raise ValueError("Conversation roles must alternate user/assistant")
            g_role = "model" if role == "assistant" else "user"
            p = prefix if i == idx else ""
            out.append(f"<start_of_turn>{g_role}\n{p}{ms[i]['content'].strip()}<end_of_turn>\n")
        if add_generation_prompt:
            out.append("<start_of_turn>model\n")
        return "".join(out)

    if family == "gemma2":
        if bos_token:
            out.append(bos_token)
        for i, m in enumerate(ms):
            if m["role"] == "system":
                raise ValueError("System role not supported")
            expect = "user" if (i % 2 == 0) else "assistant"
            if m["role"] != expect:
                raise ValueError("Conversation roles must alternate user/assistant")
            g_role = "model" if m["role"] == "assistant" else "user"
            out.append(f"<start_of_turn>{g_role}\n{m['content'].strip()}<end_of_turn>\n")
        if add_generation_prompt:
            out.append("<start_of_turn>model\n")
        return "".join(out)

    raise ValueError(f"Unsupported chat template family: {family!r}")


def render_chat_messages(
    messages: Sequence[Dict[str, str]],
    tokenizer: Any = None,
    chat_template: Optional[str] = None,
    bos_token: Optional[str] = None,
    eos_token: Optional[str] = None,
    add_generation_prompt: bool = True,
    enable_thinking: bool = False,
    prefer_builtin: bool = False,
) -> str:
    tpl = chat_template if chat_template is not None else getattr(tokenizer, "chat_template", None)
    bos = bos_token if bos_token is not None else (getattr(tokenizer, "bos_token", None) or "")
    eos = eos_token if eos_token is not None else (getattr(tokenizer, "eos_token", None) or "")

    if not prefer_builtin and tokenizer is not None and hasattr(tokenizer, "apply_chat_template") and tpl:
        kwargs: Dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": add_generation_prompt,
        }
        if detect_chat_family(tpl) == "gemma4":
            kwargs["enable_thinking"] = enable_thinking
        return tokenizer.apply_chat_template(list(messages), **kwargs)

    fam = detect_chat_family(tpl)
    if fam is None:
        raise ValueError("No supported chat_template found on tokenizer or arguments")
    return render_builtin_chat_template(
        messages,
        family=fam,
        bos_token=bos,
        eos_token=eos,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=enable_thinking,
    )


def get_chat_stop_token_ids(tokenizer: Any) -> List[int]:
    stop_ids: List[int] = []
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, int):
        stop_ids.append(eos_id)
    elif isinstance(eos_id, (list, tuple, set)):
        stop_ids.extend(int(x) for x in eos_id)

    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if callable(convert):
        for tok_str in _TURN_STOP_CANDIDATES:
            tid = convert(tok_str)
            if isinstance(tid, int) and tid >= 0 and tid != unk_id and tid not in stop_ids:
                stop_ids.append(tid)
    return stop_ids


def prepare_prompt_ids(
    prompt: str,
    tokenizer: Any,
    use_chat_template: Optional[bool] = None,
    system_prompt: Optional[str] = None,
    enable_thinking: bool = False,
) -> Tuple[torch.Tensor, str, List[int]]:
    """
    Formats `prompt` with the model's chat template (auto-enabled when `tokenizer.chat_template`
    is present unless `use_chat_template=False`) and returns `(input_ids, rendered_text, stop_ids)`.
    """
    has_tpl = bool(getattr(tokenizer, "chat_template", None))
    apply_tpl = has_tpl if use_chat_template is None else bool(use_chat_template and has_tpl)
    stop_ids = get_chat_stop_token_ids(tokenizer)

    if apply_tpl:
        msgs: List[Dict[str, str]] = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": prompt})
        rendered = render_chat_messages(
            msgs,
            tokenizer=tokenizer,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        # `rendered` already contains explicit BOS tokens when required by the template
        enc = tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
        return enc["input_ids"], rendered, stop_ids

    enc = tokenizer(prompt, return_tensors="pt")
    return enc["input_ids"], prompt, stop_ids
