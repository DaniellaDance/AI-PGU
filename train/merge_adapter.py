"""Сливает LoRA-адаптер с базовой моделью и сохраняет полную модель (для конвертации в GGUF).

  python -m train.merge_adapter --adapter /kaggle/working/adapter --out /kaggle/working/merged
"""

from __future__ import annotations

import argparse
import os

from app.tutor import DEFAULT_MODEL_ID


def main() -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser()
    p.add_argument("--adapter", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default=os.getenv("MODEL_ID", DEFAULT_MODEL_ID))
    args = p.parse_args()

    try:
        from transformers import AutoModelForCausalLM
        base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    except (ValueError, KeyError):
        from transformers import AutoModelForImageTextToText
        base = AutoModelForImageTextToText.from_pretrained(args.model, torch_dtype=torch.float32)
    merged = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    merged.save_pretrained(args.out)
    AutoTokenizer.from_pretrained(args.model).save_pretrained(args.out)
    print(f"Полная модель сохранена в {args.out}")


if __name__ == "__main__":
    main()
