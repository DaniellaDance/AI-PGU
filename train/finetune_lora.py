"""LoRA-дообучение базовой модели на открытом CSV (запускать в Kaggle на GPU).

Обучающие примеры: строки CSV, где заполнены эталонные ответы
(ref_diagnosis, ref_hints, ref_check). Вход — тот же промпт, что у сервиса,
цель — эталонный JSON.

  python -m train.finetune_lora --csv /kaggle/input/<dataset>/open.csv --out models/adapter

Результат: LoRA-адаптер в --out. Его можно:
  * подключить в hf-бэкенде (ADAPTER_DIR=models/adapter);
  * слить с базой и сконвертировать в GGUF для Docker (см. README, раздел «Сборка образа»).
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import time

from app.tutor import DEFAULT_MODEL_ID, SYSTEM_PROMPT, reference_json, user_message


def load_examples(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r.get("ref_diagnosis")]


def main() -> None:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="data/open_sample.csv")
    p.add_argument("--out", default="models/adapter")
    p.add_argument("--model", default=os.getenv("MODEL_ID", DEFAULT_MODEL_ID))
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--limit", type=int, default=0, help="взять только N примеров (0 — все)")
    p.add_argument("--max-len", type=int, default=1024, help="обрезать примеры длиннее N токенов")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32

    tok = AutoTokenizer.from_pretrained(args.model)
    try:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    except (ValueError, KeyError):
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(args.model, torch_dtype=dtype)
    model = model.to(device)
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
        target_modules="all-linear", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    # токенизация: лосс считаем только по ответу ассистента
    rows = load_examples(args.csv)
    random.shuffle(rows)
    if args.limit:
        rows = rows[:args.limit]
    samples = []
    for row in rows:
        prompt_msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                       {"role": "user", "content": user_message(row)}]
        prompt = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        target = reference_json(row) + tok.eos_token
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        t_ids = tok(target, add_special_tokens=False)["input_ids"]
        ids, labels = p_ids + t_ids, [-100] * len(p_ids) + t_ids
        samples.append((ids[:args.max_len], labels[:args.max_len]))
    print(f"Обучающих примеров: {len(samples)}")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    model.train()
    t0 = time.time()
    for epoch in range(args.epochs):
        random.shuffle(samples)
        total = 0.0
        for step, (ids, labels) in enumerate(samples, 1):
            ids_t = torch.tensor([ids], device=device)
            out = model(input_ids=ids_t, labels=torch.tensor([labels], device=device))
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            opt.zero_grad()
            total += out.loss.item()
            if step % 100 == 0:
                print(f"  эпоха {epoch + 1}, шаг {step}/{len(samples)}: loss {total / step:.4f}, "
                      f"{time.time() - t0:.0f} с", flush=True)
        print(f"эпоха {epoch + 1}: loss {total / max(len(samples), 1):.4f}", flush=True)

    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"Адаптер сохранён в {args.out}")


if __name__ == "__main__":
    main()
