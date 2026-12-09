## AI-репетитор — дообученная Qwen3.5-0.8B (GGUF Q8_0)

Файл `model.gguf` — итоговая модель сервиса `POST /tutor` для ИИ-хакатона AI for Education
(9–11 декабря 2026, Павлодар). Это merged SFT-модель на базе обязательной
`Qwen/Qwen3.5-0.8B`, сконвертированная в GGUF Q8_0 для llama.cpp на CPU.

### Что внутри

- База: `Qwen/Qwen3.5-0.8B` (не заменена, как требует ТЗ).
- Дообучение: SFT/LoRA, r=8, alpha=16, 3 эпохи, lr=1e-4, FP16 (не QLoRA).
- Данные: `data/train.csv`, 1900 записей после отсева слишком длинных.
- Проверка: `data/check.csv`, 100 записей; в обучении не участвовали.
- Few-shot при обучении и инференсе выключен (`FEWSHOT_K=0`), контекст совпадает.
- Ответ сервиса: JSON `{diagnosis, hint_steps, check_question}` на языке записи (ru/kk), без верного ответа.

### Файл

| Параметр | Значение |
| --- | --- |
| Имя | `model.gguf` |
| Размер | {{SIZE_MB}} МБ |
| SHA-256 | `{{SHA256}}` |
| Квантование | Q8_0 (llama.cpp) |

### Как запустить

```bash
git clone https://github.com/DaniellaDance/AI-PGU && cd AI-PGU
mkdir -p models
curl -L -o models/model.gguf https://github.com/DaniellaDance/AI-PGU/releases/download/v1.0.0/model.gguf
make docker-build
make docker-run
```

Проверка сервиса:

```bash
curl -s http://localhost:8000/health
make docker-bench
```

### Ссылки

- Репозиторий: https://github.com/DaniellaDance/AI-PGU
- Kaggle-ноутбук: https://www.kaggle.com/code/PASTE_NOTEBOOK_URL
- Отчёт с метриками: `BENCH_REPORT.md` в репозитории

### ИИ-инструменты

Разработка велась с ИИ-ассистентом (Codebuff/Buffy): правки кода, Kaggle-ноутбук, документация.
Внутри образа работает только базовая модель Qwen3.5-0.8B.
