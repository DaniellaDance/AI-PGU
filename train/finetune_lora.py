"""LoRA-дообучение базовой модели на CPU, не дольше 30 минут.

По правилам хакатона дообучение идёт только на CPU и укладывается в 30 минут.
Скрипт сам следит за временем: когда бюджет (--max-minutes) исчерпан, он
прекращает обучение и сохраняет адаптер.

Чтобы на CPU успеть больше шагов:
  * LoRA ставится только на последние --layers слоёв модели — обратный проход
    идёт лишь через них, нижние слои считаются один раз вперёд;
  * длинные примеры обрезаются до --max-len токенов.

Обучающие примеры — строки CSV с эталонными ответами (ref_diagnosis, ref_hints,
ref_check). Вход — тот же промпт, что у сервиса, цель — эталонный JSON.

  python -m train.finetune_lora --csv data/train.csv --out models/adapter

Результат: LoRA-адаптер в --out. Его можно подключить в hf-бэкенде
(ADAPTER_DIR=models/adapter) или слить с базой и сконвертировать в GGUF
(train/merge_adapter.py, затем convert_hf_to_gguf.py из llama.cpp).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import time

from app.tutor import DEFAULT_MODEL_ID, SYSTEM_PROMPT, reference_json, user_message


def load_examples(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r.get("ref_diagnosis")]


def load_model(model_id: str, dtype):
    try:
        from transformers import AutoModelForCausalLM
        return AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
    except (ValueError, KeyError):
        # Qwen3.5 опубликована как image-text-to-text; грузим так, если иначе нельзя
        from transformers import AutoModelForImageTextToText
        return AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype)


def lora_targets(model, n_layers: int) -> list[str]:
    """Имена линейных слоёв в последних n_layers блоках языковой модели."""
    import torch

    found = {}
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear) or "visual" in name or "vision" in name:
            continue
        m = re.search(r"\.layers\.(\d+)\.", name)
        if m:
            found.setdefault(int(m.group(1)), []).append(name)
    if not found:
        raise SystemExit("Не нашёл слои модели (.layers.N.) для LoRA")
    last = sorted(found)[-n_layers:]
    return [n for i in last for n in found[i]]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="data/open_sample.csv")
    p.add_argument("--out", default="models/adapter")
    p.add_argument("--model", default=os.getenv("MODEL_ID", DEFAULT_MODEL_ID))
    p.add_argument("--max-minutes", type=float, default=25.0,
                   help="бюджет на обучение в минутах; по правилам всё дообучение — не дольше 30")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--layers", type=int, default=8, help="LoRA только на последних N слоях")
    p.add_argument("--limit", type=int, default=0, help="взять только N примеров (0 — сколько успеем)")
    p.add_argument("--max-len", type=int, default=512, help="обрезать примеры длиннее N токенов")
    p.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stats", default="", help="куда записать статистику обучения (по умолчанию <out>/train_stats.json)")
    args = p.parse_args()

    t_start = time.time()
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer

    # по правилам хакатона — только CPU
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    print(f"Устройство: CPU, потоков: {args.threads}; бюджет: {args.max_minutes:g} мин", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = load_model(args.model, torch.float32)
    model.config.use_cache = False
    targets = lora_targets(model, args.layers)
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0,
        target_modules=targets, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    # токенизация: лосс считаем только по ответу ассистента
    rows = load_examples(args.csv)
    random.shuffle(rows)
    if args.limit:
        rows = rows[:args.limit]
    def encode(row):
        prompt_msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                       {"role": "user", "content": user_message(row)}]
        prompt = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
        target = reference_json(row) + tok.eos_token
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        t_ids = tok(target, add_special_tokens=False)["input_ids"]
        ids, labels = p_ids + t_ids, [-100] * len(p_ids) + t_ids
        return ids[:args.max_len], labels[:args.max_len]

    print(f"Примеров в наличии: {len(rows)}; модель загружена за "
          f"{time.time() - t_start:.0f} с", flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr)
    deadline = t_start + args.max_minutes * 60
    model.train()
    t0, done, stop = time.time(), 0, False
    loss_log, tokens_seen = [], 0
    load_s = t0 - t_start
    for epoch in range(args.epochs):
        random.shuffle(rows)
        total, n = 0.0, 0
        for row in rows:
            ids, labels = encode(row)
            ids_t = torch.tensor([ids])
            out = model(input_ids=ids_t, labels=torch.tensor([labels]))
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad()
            total += out.loss.item()
            n += 1
            done += 1
            tokens_seen += len(ids)
            loss_log.append(round(out.loss.item(), 4))
            if done % 10 == 0:
                spent = time.time() - t0
                print(f"  шаг {done}: loss {total / n:.4f}, {spent / done:.1f} с/шаг, "
                      f"прошло {(time.time() - t_start) / 60:.1f} мин", flush=True)
            # оставляем запас на сохранение адаптера
            if time.time() + 30 > deadline:
                stop = True
                break
        print(f"эпоха {epoch + 1}: loss {total / max(n, 1):.4f}, шагов {n}", flush=True)
        if stop:
            print("Бюджет времени исчерпан — останавливаю обучение", flush=True)
            break

    train_s = time.time() - t0
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    total_s = time.time() - t_start
    stats = {
        "device": "cpu", "threads": args.threads, "budget_min": args.max_minutes,
        "examples_available": len(rows), "examples_trained": done,
        "stopped_by_budget": stop, "epochs": args.epochs,
        "layers": args.layers, "rank": args.rank, "lr": args.lr, "max_len": args.max_len,
        "trainable_params": sum(p.numel() for p in params),
        "load_min": round(load_s / 60, 2), "train_min": round(train_s / 60, 2), "total_min": round(total_s / 60, 2),
        "sec_per_example": round(train_s / max(done, 1), 2),
        "tokens_per_sec": round(tokens_seen / max(train_s, 1e-9), 1),
        "loss_first10": round(sum(loss_log[:10]) / max(len(loss_log[:10]), 1), 4),
        "loss_last10": round(sum(loss_log[-10:]) / max(len(loss_log[-10:]), 1), 4),
        "loss": loss_log,
    }
    stats_path = args.stats or os.path.join(args.out, "train_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)
    print(f"Адаптер сохранён в {args.out}. Обучено на {done} из {len(rows)} примеров "
          f"за {train_s / 60:.1f} мин, всего {total_s / 60:.1f} мин. Статистика: {stats_path}", flush=True)


if __name__ == "__main__":
    main()
