# Kaggle notebook (Python) for fine-tuning Qwen3.5-0.8B -> GGUF for CPU.
# Run in Kaggle: Accelerator GPU T4 x2, Internet On.
# Steps: clone repo -> train (LoRA/SFT) -> merge -> convert to GGUF -> quantize.

import os, subprocess, sys
REPO = "https://github.com/DaniellaDance/AI-PGU.git"  # change if forked
WORK = "/kaggle/working/ai-pgu"
if not os.path.exists(WORK):
    subprocess.run(["git", "clone", REPO, WORK], check=True)
os.chdir(WORK)
sys.path.insert(0, WORK)

# 1. deps
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers>=4.45", "peft", "trl", "datasets", "accelerate", "bitsandbytes"], check=True)

import pandas as pd, json
from datasets import Dataset

df = pd.read_csv("data/train.csv")
# keep rows with reference
df = df[df["ref_diagnosis"].notna() & (df["ref_diagnosis"].astype(str).str.len() > 0)]

def to_text(row):
    hints = [s.strip() for s in str(row["ref_hints"]).split("|") if s.strip()]
    assistant = json.dumps({
        "diagnosis": row["ref_diagnosis"],
        "hint_steps": hints,
        "check_question": row["ref_check"],
    }, ensure_ascii=False)
    user = (f"Язык: {row['language']}\nПредмет: {row['subject']}\n"
            f"Задача: {row['task']}\nВерный ответ: {row['correct_answer']}\n"
            f"Ответ ученика: {row['student_answer']}")
    return {"messages": [
        {"role": "system", "content": open("prompts/system.txt", encoding="utf-8").read()},
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]}

records = [to_text(r) for _, r in df.iterrows()]
ds = Dataset.from_list(records)

# 2. model
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
MODEL_ID = "Qwen/Qwen3.5-0.8B"
tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
base = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16,
                                           device_map="auto", trust_remote_code=True)
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                  target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
                  task_type="CAUSAL_LM")
model = get_peft_model(base, lora)

# 3. train
from trl import SFTTrainer, SFTConfig
def fmt(ex):
    return tok.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=False)
cfg = SFTConfig(output_dir="/kaggle/working/out", num_train_epochs=2,
                 per_device_train_batch_size=2, gradient_accumulation_steps=4,
                 learning_rate=2e-4, bf16=True, logging_steps=20, save_steps=500,
                 max_seq_length=1024)
trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, formatting_func=fmt,
                     tokenizer=tok)
trainer.train()
model.save_pretrained("/kaggle/working/adapter")
tok.save_pretrained("/kaggle/working/adapter")

# 4. merge
from peft import PeftModel
merged = base
merged = PeftModel.from_pretrained(merged, "/kaggle/working/adapter")
merged = merged.merge_and_unload()
merged.save_pretrained("/kaggle/working/merged")
tok.save_pretrained("/kaggle/working/merged")

# 5. convert to GGUF (llama.cpp)
subprocess.run(["git", "clone", "https://github.com/ggerganov/llama.cpp", "/kaggle/working/llama.cpp"], check=True)
subprocess.run(["pip", "install", "-q", "-r", "/kaggle/working/llama.cpp/requirements.txt"], check=True)
subprocess.run([sys.executable, "/kaggle/working/llama.cpp/convert_hf_to_gguf.py",
                "/kaggle/working/merged", "--outfile", "/kaggle/working/model-f16.gguf",
                "--outtype", "f16"], check=True)
# build llama-quantize
subprocess.run(["cmake", "-S", "/kaggle/working/llama.cpp", "-B", "/kaggle/working/llama.cpp/build", "-DCMAKE_BUILD_TYPE=Release"], check=True)
subprocess.run(["cmake", "--build", "/kaggle/working/llama.cpp/build", "--target", "llama-quantize", "-j", "4"], check=True)
subprocess.run(["/kaggle/working/llama.cpp/build/bin/llama-quantize",
                "/kaggle/working/model-f16.gguf", "/kaggle/working/model.gguf", "Q4_K_M"], check=True)
print("DONE: /kaggle/working/model.gguf")
