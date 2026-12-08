"""llama.cpp для ноутбука и локальной проверки: установка, конвертация в GGUF, сервер.

Модель в Docker-образе работает через llama.cpp на CPU, поэтому и в Kaggle
метрики считаем так же: конвертируем модель в GGUF и поднимаем llama-server.

  from tools import llamacpp
  server, src = llamacpp.install()
  llamacpp.convert("/path/to/hf_model", "model.gguf", src)
  proc = llamacpp.serve(server, "model.gguf")
  ...
  llamacpp.stop(proc)
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

REPO = "ggml-org/llama.cpp"
SKIP = ("vulkan", "rocm", "cuda", "sycl", "openvino", "s390x", "arm64", "aarch64", "hip", "kompute")


def install(dest: str = "/kaggle/working/llama") -> tuple[Path, Path]:
    """Скачивает готовую CPU-сборку llama.cpp и исходники той же версии (для конвертера)."""
    dest_p = Path(dest)
    dest_p.mkdir(parents=True, exist_ok=True)
    rel = json.load(urllib.request.urlopen(f"https://api.github.com/repos/{REPO}/releases/latest"))
    tag = rel["tag_name"]
    asset = next(a for a in rel["assets"]
                 if "ubuntu-x64" in a["name"] and not any(s in a["name"].lower() for s in SKIP))
    archive = dest_p / asset["name"]
    if not archive.exists():
        print(f"Скачиваю {asset['name']} ({tag})", flush=True)
        urllib.request.urlretrieve(asset["browser_download_url"], archive)
    bin_dir = dest_p / "bin"
    if not bin_dir.exists():
        if archive.name.endswith(".zip"):
            zipfile.ZipFile(archive).extractall(bin_dir)
        else:
            with tarfile.open(archive) as t:
                t.extractall(bin_dir)
    server = Path(next(p for p in glob.glob(str(bin_dir / "**" / "llama-server"), recursive=True)))
    for f in server.parent.iterdir():
        if f.is_file():
            f.chmod(0o755)

    src = dest_p / "src"
    if not src.exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", tag,
                        f"https://github.com/{REPO}", str(src)], check=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", str(src / "gguf-py")], check=True)
    print(f"llama.cpp {tag}: {server}", flush=True)
    return server, src


def convert(hf_dir: str, out: str, src: Path, outtype: str = "q8_0") -> str:
    """HF-модель (папка) → GGUF."""
    subprocess.run([sys.executable, str(Path(src) / "convert_hf_to_gguf.py"), hf_dir,
                    "--outtype", outtype, "--outfile", out], check=True)
    print(f"GGUF: {out} ({os.path.getsize(out) / 2**20:.0f} МБ)", flush=True)
    return out


def serve(server: Path, gguf: str, port: int = 8081, threads: int | None = None,
          timeout: int = 180) -> subprocess.Popen:
    """Запускает llama-server и ждёт, пока модель загрузится."""
    env = dict(os.environ, LD_LIBRARY_PATH=f"{Path(server).parent}:{os.environ.get('LD_LIBRARY_PATH', '')}")
    threads = threads or os.cpu_count() or 4
    proc = subprocess.Popen([str(server), "-m", gguf, "--host", "127.0.0.1", "--port", str(port),
                             "-t", str(threads), "-c", "4096"],
                            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError("llama-server завершился при запуске")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
            print(f"llama-server готов за {time.time() - t0:.0f} с", flush=True)
            os.environ["LLAMA_URL"] = f"http://127.0.0.1:{port}"
            return proc
        except Exception:
            time.sleep(1)
    proc.kill()
    raise RuntimeError("llama-server не поднялся")


def stop(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        proc.kill()
