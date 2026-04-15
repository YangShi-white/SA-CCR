from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, Optional

import httpx
import yaml
from openai import OpenAI


def _extract_text_from_response(resp: Any) -> str:
    """
    兼容多种 OpenAI-compatible 返回格式：
    1. 标准 OpenAI ChatCompletion 对象
    2. 直接返回字符串
    3. 返回 dict
    4. message.content 是 list block
    """

    # 1) provider 直接返回 str
    if isinstance(resp, str):
        return resp.strip()

    # 2) provider 返回 dict
    if isinstance(resp, dict):
        # 标准 chat completion dict
        if "choices" in resp:
            choices = resp.get("choices", [])
            if choices:
                msg = choices[0].get("message", {})
                content = msg.get("content", "")
                if isinstance(content, str):
                    return content.strip()
                if isinstance(content, list):
                    texts = []
                    for item in content:
                        if isinstance(item, dict):
                            if "text" in item:
                                texts.append(str(item["text"]))
                            elif item.get("type") == "text" and "text" in item:
                                texts.append(str(item["text"]))
                        else:
                            texts.append(str(item))
                    return "\n".join(texts).strip()
                return str(content).strip()

        # 兼容极简 {"content": "..."} 返回
        if "content" in resp:
            content = resp["content"]
            if isinstance(content, str):
                return content.strip()
            return str(content).strip()

        # 兜底
        return json.dumps(resp, ensure_ascii=False)

    # 3) 标准 OpenAI SDK 对象
    if hasattr(resp, "choices"):
        choices = getattr(resp, "choices", None)
        if choices:
            first = choices[0]
            if hasattr(first, "message"):
                msg = first.message
                if hasattr(msg, "content"):
                    content = msg.content
                    if isinstance(content, str):
                        return content.strip()
                    if isinstance(content, list):
                        texts = []
                        for item in content:
                            # SDK block object
                            if hasattr(item, "text"):
                                texts.append(str(item.text))
                            elif isinstance(item, dict) and "text" in item:
                                texts.append(str(item["text"]))
                            else:
                                texts.append(str(item))
                        return "\n".join(texts).strip()
                    return str(content).strip()

    # 4) 最后兜底
    return str(resp).strip()


class LLMClient:
    def __init__(self, llm_config_path: str = "configs/llm.yaml"):
        with open(llm_config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        api_key_env = cfg["api_env"]["api_key_env"]
        base_url_env = cfg["api_env"]["base_url_env"]
        model_name_env = cfg["api_env"]["model_name_env"]

        self.api_key = os.getenv(api_key_env)
        self.base_url = os.getenv(base_url_env)
        self.model = os.getenv(model_name_env, cfg["default_model"]["fallback_model_name"])

        if not self.api_key:
            raise ValueError(f"环境变量 {api_key_env} 未设置")
        if not self.base_url:
            raise ValueError(f"环境变量 {base_url_env} 未设置")

        self.temperature = float(cfg["request"]["temperature"])
        self.timeout_seconds = int(cfg["request"]["timeout_seconds"])
        self.max_retries = int(cfg["request"]["max_retries"])

        timeout = httpx.Timeout(
            connect=15.0,
            read=float(self.timeout_seconds),
            write=30.0,
            pool=30.0,
        )

        self.http_client = httpx.Client(
            timeout=timeout,
            trust_env=False,
        )

        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            http_client=self.http_client,
        )

        print(
            f"[LLMClient] initialized | base_url={self.base_url} | model={self.model} | "
            f"timeout={self.timeout_seconds}s | max_retries={self.max_retries}",
            flush=True,
        )

    def chat_text(self, system_prompt: str, user_prompt: str, request_name: str = "") -> str:
        last_err: Optional[Exception] = None

        for attempt in range(1, self.max_retries + 1):
            try:
                print(
                    f"[LLMClient] request_start | name={request_name} | attempt={attempt}/{self.max_retries}",
                    flush=True,
                )

                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=self.temperature,
                )

                text = _extract_text_from_response(resp)

                print(
                    f"[LLMClient] request_ok | name={request_name} | chars={len(text)}",
                    flush=True,
                )
                return text

            except Exception as e:
                last_err = e
                print(
                    f"[LLMClient] request_error | name={request_name} | attempt={attempt}/{self.max_retries} | "
                    f"type={type(e).__name__} | error={e}",
                    flush=True,
                )
                if attempt < self.max_retries:
                    time.sleep(1.5 * attempt)
                else:
                    raise last_err

    def chat_json(self, system_prompt: str, user_prompt: str, request_name: str = "") -> Dict[str, Any]:
        text = self.chat_text(system_prompt, user_prompt, request_name=request_name)

        cleaned = text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            if lines and lines[0].strip().lower() == "json":
                lines = lines[1:]
            cleaned = "\n".join(lines).strip()

        def _extract_json_object(s: str) -> str:
            start = s.find("{")
            end = s.rfind("}")
            if start >= 0 and end > start:
                return s[start:end + 1]
            return s

        def _quote_is_escaped(s: str, idx: int) -> bool:
            k = 0
            j = idx - 1
            while j >= 0 and s[j] == "\\":
                k += 1
                j -= 1
            return (k % 2) == 1

        def _escape_invalid_backslashes(s: str) -> str:
            # Inside JSON string literals, convert odd backslash runs before
            # non-JSON-escape characters into even runs.
            out: list[str] = []
            i = 0
            in_string = False
            valid = {'"', "\\", "/", "b", "f", "n", "r", "t", "u"}

            while i < len(s):
                ch = s[i]

                if ch == '"' and not _quote_is_escaped(s, i):
                    in_string = not in_string
                    out.append(ch)
                    i += 1
                    continue

                if in_string and ch == "\\":
                    j = i
                    while j < len(s) and s[j] == "\\":
                        j += 1
                    run = j - i
                    nxt = s[j] if j < len(s) else ""

                    if run % 2 == 1 and (not nxt or nxt not in valid):
                        run += 1

                    out.append("\\" * run)
                    i = j
                    continue

                out.append(ch)
                i += 1

            return "".join(out)

        def _repair_common_json_issues(s: str) -> str:
            t = s.strip()
            t = _extract_json_object(t)
            t = t.replace("\ufeff", "")
            t = re.sub(r",\s*([}\]])", r"\1", t)  # remove trailing commas
            t = t.replace('[]"}', "[]}")  # common malformed empty fragments tail
            t = _escape_invalid_backslashes(t)

            # Remove extra trailing unmatched closers.
            while t and t.count("[") < t.count("]") and t.endswith("]"):
                t = t[:-1].rstrip()
            while t and t.count("{") < t.count("}") and t.endswith("}"):
                t = t[:-1].rstrip()

            # Add missing trailing closers.
            if t.count("[") > t.count("]"):
                t += "]" * (t.count("[") - t.count("]"))
            if t.count("{") > t.count("}"):
                t += "}" * (t.count("{") - t.count("}"))
            return t

        try:
            return json.loads(cleaned)
        except Exception:
            repaired = _repair_common_json_issues(cleaned)
            try:
                return json.loads(repaired)
            except Exception as e:
                raise ValueError(f"LLM 返回不是合法 JSON。\n原始返回：\n{cleaned}") from e
