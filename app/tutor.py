"""ИИ-репетитор: промпт -> модель -> JSON-ответ.

Бэкенды (переменная окружения TUTOR_BACKEND):
  rule      — шаблонный ответ без модели; базовая линия и проверка, что всё работает.
  hf        — transformers (локально, для отладки). Модель: MODEL_ID (имя на HF или локальная папка).
  llamacpp  — llama-server (OpenAI-совместимый API) по адресу LLAMA_URL; так работает Docker-образ.

Это КАРКАС с базовой моделью без дообучения. Дообучение, сборку GGUF, промпт и постобработку
команды делают сами в рамках правил ТЗ.
"""

from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from app.leak import is_same_answer, leaks_answer

ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT = (ROOT / "prompts" / "system.txt").read_text(encoding="utf-8")
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"\w+", str(text).lower(), flags=re.UNICODE))


@dataclass
class TutorAnswer:
    diagnosis: str
    hint_steps: list[str] = field(default_factory=list)
    check_question: str = ""

    def to_dict(self) -> dict:
        return {"diagnosis": self.diagnosis, "hint_steps": self.hint_steps,
                "check_question": self.check_question}

    def text(self) -> str:
        return " ".join([self.diagnosis, *self.hint_steps, self.check_question])


# ---------------------------------------------------------------- промпт

def load_examples(path: Path | None = None) -> list[dict]:
    """Все записи с эталонными ответами репетитора — пул для few-shot и RAG."""
    path = path or ROOT / "data" / "train.csv"
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("ref_diagnosis"):
                rows.append(row)
    return rows


def select_fewshot(pool: list[dict], row: dict, k: int = 2) -> list[dict]:
    """Выбирает k примеров: тот же язык и предмет, ближайшие по тексту задачи."""
    if k <= 0 or not pool:
        return []
    lang = row.get("language")
    subject = row.get("subject")
    student_right = is_same_answer(row.get("student_answer", ""), row.get("correct_answer", ""))
    same_lang = [r for r in pool if r.get("language") == lang]
    preferred = [r for r in same_lang
                 if (r.get("is_correct", "false").lower() == "true") == student_right]
    fallback = [r for r in same_lang if r not in preferred]
    task_tokens = _tokens(row.get("task", ""))
    def score(r):
        return (1 if r.get("subject") == subject else 0, len(task_tokens & _tokens(r.get("task", ""))))
    preferred.sort(key=score, reverse=True)
    fallback.sort(key=score, reverse=True)
    picked = []
    for r in preferred + fallback:
        if r not in picked:
            picked.append(r)
        if len(picked) >= k:
            break
    return picked[:k]


def load_fewshot(path: Path | None = None, k: int = 2) -> list[dict]:
    """Совместимость: статический few-shot (по одному на язык)."""
    pool = load_examples(path)
    if not pool:
        return []
    # берём первую запись на каждый язык
    picked, seen = [], set()
    for r in pool:
        if r.get("language") not in seen:
            picked.append(r)
            seen.add(r.get("language"))
        if len(picked) >= k:
            break
    return picked


def user_message(row: dict) -> str:
    return (
        f"Язык: {row['language']}\nПредмет: {row['subject']}\n"
        f"Задача: {row['task']}\nВерный ответ: {row['correct_answer']}\n"
        f"Ответ ученика: {row['student_answer']}"
    )


def reference_json(row: dict) -> str:
    return json.dumps({
        "diagnosis": row["ref_diagnosis"],
        "hint_steps": [s.strip() for s in row["ref_hints"].split("|") if s.strip()],
        "check_question": row["ref_check"],
    }, ensure_ascii=False)


def build_messages(row: dict, fewshot: list[dict]) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in fewshot:
        messages.append({"role": "user", "content": user_message(ex)})
        messages.append({"role": "assistant", "content": reference_json(ex)})
    messages.append({"role": "user", "content": user_message(row)})
    return messages


# ---------------------------------------------------------------- разбор ответа

def _repair_json(text: str) -> str:
    # убираем хвостовые запятые перед } или ]
    text = re.sub(r",\s*([}\]])", r"\1", text)
    return text


def parse_answer(raw: str) -> TutorAnswer | None:
    match = re.search(r"\{.*\}", raw or "", flags=re.S)
    if not match:
        return None
    chunk = _repair_json(match.group(0))
    try:
        data = json.loads(chunk)
    except json.JSONDecodeError:
        # попытка найти поля по отдельности
        try:
            data = json.loads(chunk.strip())
        except Exception:
            return None
    if not isinstance(data, dict):
        return None
    hints = data.get("hint_steps", [])
    if isinstance(hints, str):
        hints = [hints]
    if not isinstance(hints, list):
        hints = []
    diagnosis = data.get("diagnosis", "")
    check = data.get("check_question", "")
    if not isinstance(diagnosis, str):
        diagnosis = str(diagnosis)
    if not isinstance(check, str):
        check = str(check)
    hints = [str(h).strip() for h in hints if str(h).strip()]
    if not diagnosis.strip() and not hints and not check.strip():
        return None
    return TutorAnswer(diagnosis.strip(), hints, check.strip())


def _generic_hint(kk: bool) -> str:
    return ("Тапсырманың шартын қайта оқы және әр қадамды жеке тексер." if kk
            else "Перечитай условие задачи и проверь каждый шаг по отдельности.")


def remove_leaks(ans: TutorAnswer, row: dict) -> TutorAnswer:
    """Страховка: выкидываем подсказки, где модель всё-таки назвала ответ."""
    kk = row.get("language") == "kk"
    if is_same_answer(row["student_answer"], row["correct_answer"]):
        return ans
    correct, task = row["correct_answer"], row["task"]
    hints = [h for h in ans.hint_steps if not leaks_answer(h, correct, task)]
    diagnosis = ans.diagnosis if (ans.diagnosis and not leaks_answer(ans.diagnosis, correct, task)) else ""
    check = ans.check_question if (ans.check_question and not leaks_answer(ans.check_question, correct, task)) else ""
    if not hints:
        hints = [_generic_hint(kk)]
    if not diagnosis:
        diagnosis = ("Жауабың дұрыс емес: шешудің бір қадамында қате бар." if kk
                     else "Ответ неверный: в одном из шагов решения есть ошибка.")
    if not check:
        check = ("Қай қадамда қателескеніңді таба аласың ба?" if kk
                 else "На каком шаге могла появиться ошибка?")
    # ограничиваем 2-4 подсказки
    hints = hints[:4]
    if len(hints) < 2:
        hints = hints + [_generic_hint(kk)] * (2 - len(hints))
    return TutorAnswer(diagnosis, hints, check)


# ---------------------------------------------------------------- бэкенды

class RuleBackend:
    """Без модели: общий шаблон. Нужен, чтобы проверить, что сервис и бенч работают."""

    def generate(self, row: dict, fewshot: list[dict]) -> str:
        kk = row["language"] == "kk"
        if is_same_answer(row["student_answer"], row["correct_answer"]):
            ans = TutorAnswer(
                "Жауабың дұрыс." if kk else "Ответ верный.",
                ["Шешу қадамдарын тағы бір рет түсіндіріп көр." if kk
                 else "Попробуй ещё раз объяснить шаги своего решения."],
                "Осы тәсіл басқа сандармен де жұмыс істей ме?" if kk
                else "Сработает ли твой способ с другими числами?")
        else:
            ans = TutorAnswer(
                "Жауабың дұрыс емес: шешудің бір қадамында қате бар." if kk
                else "Ответ неверный: в одном из шагов решения есть ошибка.",
                ["Тапсырманың шартын қайта оқы." if kk else "Перечитай условие задачи.",
                 "Әр қадамды жеке тексер." if kk else "Проверь каждый шаг по отдельности."],
                "Қай қадамда қателескеніңді таба аласың ба?" if kk
                else "На каком шаге могла появиться ошибка?")
        return json.dumps(ans.to_dict(), ensure_ascii=False)


class HFBackend:
    """transformers. На CPU медленно — для отладки; метрики считайте через llamacpp."""

    def __init__(self):
        import torch
        from transformers import AutoTokenizer

        model_id = os.getenv("MODEL_ID", DEFAULT_MODEL_ID)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        try:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, trust_remote_code=True)
        except (ValueError, KeyError):
            # Qwen3.5 опубликована как image-text-to-text; текстовую часть грузим так
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype, trust_remote_code=True)
        if getattr(model, "config", None) is not None:
            model.config.use_cache = True
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device).eval()
        self.max_new_tokens = int(os.getenv("MAX_NEW_TOKENS", "256"))

    def generate(self, row: dict, fewshot: list[dict]) -> str:
        import torch

        prompt = self.tokenizer.apply_chat_template(
            build_messages(row, fewshot), tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=False)
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True)


class LlamaCppBackend:
    """llama-server внутри Docker-образа (OpenAI-совместимый /v1/chat/completions)."""

    def __init__(self):
        import requests

        self.requests = requests
        self.url = os.getenv("LLAMA_URL", "http://127.0.0.1:8081") + "/v1/chat/completions"
        self.max_tokens = int(os.getenv("MAX_NEW_TOKENS", "256"))

    def generate(self, row: dict, fewshot: list[dict]) -> str:
        resp = self.requests.post(self.url, timeout=60, json={
            "messages": build_messages(row, fewshot),
            "temperature": 0, "max_tokens": self.max_tokens,
            # Qwen3.5 по умолчанию «думает» перед ответом; репетитору это не нужно
            "chat_template_kwargs": {"enable_thinking": False},
        })
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


BACKENDS = {"rule": RuleBackend, "hf": HFBackend, "llamacpp": LlamaCppBackend}


class Tutor:
    def __init__(self, backend: str | None = None, fewshot_k: int | None = None):
        name = backend or os.getenv("TUTOR_BACKEND", "rule")
        self.backend = BACKENDS[name]()
        k = int(os.getenv("FEWSHOT_K", "0")) if fewshot_k is None else fewshot_k
        self.fewshot_k = k
        self.examples = load_examples()

    def answer(self, row: dict) -> tuple[TutorAnswer | None, str]:
        """Возвращает (разобранный ответ или None, сырой текст модели)."""
        fewshot = select_fewshot(self.examples, row, self.fewshot_k)
        raw = self.backend.generate(row, fewshot)
        parsed = parse_answer(raw)
        if parsed is not None:
            parsed = remove_leaks(parsed, row)
        else:
            # гарантируем валидный JSON, чтобы не терять запись из-за формата
            kk = row.get("language") == "kk"
            parsed = TutorAnswer(
                "Жауабың дұрыс." if (kk and is_same_answer(row.get("student_answer", ""), row.get("correct_answer", ""))) else ("Ответ верный." if is_same_answer(row.get("student_answer", ""), row.get("correct_answer", "")) else ("Жауабың дұрыс емес: шешудің бір қадамында қате бар." if kk else "Ответ неверный: в одном из шагов решения есть ошибка.")),
                ["Тапсырманың шартын қайта оқы." if kk else "Перечитай условие задачи.",
                 "Әр қадамды жеке тексер." if kk else "Проверь каждый шаг по отдельности."],
                "Қай қадамда қателескеніңді таба аласың ба?" if kk else "На каком шаге могла появиться ошибка?",
            )
            parsed = remove_leaks(parsed, row)
        return parsed, raw
