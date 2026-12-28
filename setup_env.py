# -*- coding: utf-8 -*-
"""One-shot environment setup for manga-toolkit (Windows / macOS / Linux).

Creates an isolated .venv in the toolkit folder, installs CPU PyTorch + pinned runtime
packages + manga-ocr (--no-deps so torch is not overwritten), copies config.example.json
to config.json (empty API key template), downloads model weights, and runs offline selfcheck.

Usage:
  python setup_env.py                     # standard setup (CPU torch, official PyPI)
  python setup_env.py --mirror tuna       # use Tsinghua PyPI mirror (faster in China)
  python setup_env.py --skip-models       # skip downloading model weights now
  python setup_env.py --gpu               # install default (CUDA-capable) torch instead of CPU-only
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
VENV = os.path.join(ROOT, '.venv')
PY = os.path.join(VENV, 'Scripts', 'python.exe') if sys.platform == 'win32' else os.path.join(VENV, 'bin', 'python')
LOG = os.path.join(ROOT, 'setup_log.txt')

CPU_TORCH_INDEX = 'https://download.pytorch.org/whl/cpu'
TUNA = 'https://pypi.tuna.tsinghua.edu.cn/simple'


def run(cmd, logf, extra_index=None):
    shown = ' '.join(str(c) for c in cmd)
    logf.write(f'\n>>> {shown}\n')
    logf.flush()
    print(f'>>> {shown}', flush=True)
    env = dict(os.environ)
    env['PYTHONUTF8'] = '1'
    subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=ROOT, env=env, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mirror', default=None, help='PyPI 镜像 URL（可选，例如 https://pypi.tuna.tsinghua.edu.cn/simple）')
    ap.add_argument('--gpu', action='store_true', help='安装默认 torch（可支持 CUDA）而非 CPU-only 版')
    ap.add_argument('--skip-models', action='store_true', help='跳过模型自动下载（之后可运行 python -m src.asset_fetch）')
    args = ap.parse_args()

    t0 = time.time()
    with open(LOG, 'w', encoding='utf-8') as logf:
        if not os.path.exists(PY):
            run([sys.executable, '-m', 'venv', VENV], logf)
        pip_base = [PY, '-m', 'pip', 'install']
        if args.mirror:
            pip_base += ['-i', args.mirror]

        run([PY, '-m', 'pip', 'install', '--upgrade', 'pip'] + (['-i', args.mirror] if args.mirror else []), logf)

        # 1. Torch first (CPU-only wheel by default to avoid multi-GB CUDA downloads)
        if args.gpu:
            run(pip_base + ['torch==2.16.0'], logf)
        elif sys.platform in ('win32', 'linux') and sys.maxsize > 2**32:
            run(pip_base + ['torch==2.16.0+cpu', '--index-url', CPU_TORCH_INDEX], logf)
        else:
            run(pip_base + ['torch==2.16.0'], logf)

        # 2. Pinned runtime dependencies
        with open(os.path.join(ROOT, 'requirements.txt'), encoding='utf-8') as f:
            reqs = [l.strip() for l in f if l.strip() and not l.strip().startswith('#')]
        run(pip_base + reqs, logf)

        # 3. manga-ocr with --no-deps so it never replaces torch / transformers
        run(pip_base + ['manga-ocr==0.1.16', '--no-deps'], logf)

        run([PY, '-c', 'import torch,transformers,manga_ocr,cv2,onnxruntime,jieba,PIL,fastapi,uvicorn; '
                       f'print("VERIFY OK torch=", torch.__version__)'], logf)

    # 4. Local config template (never overwrites an existing config.json)
    cfg_path = os.path.join(ROOT, 'config.json')
    if not os.path.exists(cfg_path):
        shutil.copy2(os.path.join(ROOT, 'config.example.json'), cfg_path)
        print('[配置] 已生成 config.json（请编辑填入你的 api_key；base_url/model 也可改）', flush=True)

    # 5. Model weights & offline selfcheck (skipped together when --skip-models)
    if not args.skip_models:
        env = dict(os.environ, PYTHONUTF8='1')
        subprocess.run([PY, '-m', 'src.asset_fetch'], cwd=ROOT, env=env, check=True)
        subprocess.run([PY, '-m', 'src.cli', 'selfcheck'], cwd=ROOT, env=dict(os.environ, PYTHONUTF8='1'), check=True)
    else:
        print('[跳过模型] 已按 --skip-models 跳过模型下载与模型自检。之后请运行 python -m src.asset_fetch 下载模型。', flush=True)
    print(f'\nSETUP COMPLETE in {round(time.time() - t0, 1)}s', flush=True)
    print('下一步：编辑 config.json 填入 api_key，然后双击 一键全自动.bat 或 启动审校台.bat。', flush=True)


if __name__ == '__main__':
    main()
