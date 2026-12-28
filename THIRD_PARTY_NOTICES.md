# Third-Party Notices / 第三方许可证声明

本项目使用或分发以下第三方模型权重与字体。模型权重不直接存放于 git 仓库中，而是由 `src/asset_fetch.py` 在首次使用或按需运行时从上游地址拉取；模型与字体的全部权利归原作者及上游项目所有。
Model weights are not stored directly in this git repository; they are fetched from upstream sources by `src/asset_fetch.py` on demand. All rights in the models and fonts belong to their respective original authors and upstream projects.

## 1. 模型权重 / Model Weights

| 资产 / Asset | 本地路径 / Local path | 上游项目与来源 / Upstream project & source | 许可证 / License |
| --- | --- | --- | --- |
| 漫画文字与气泡检测器 `detector.onnx`（上游实际文件名 `detector-v4-s_int8.onnx`，ONNX INT8） | `models/detector.onnx` | HF 模型 `ogkalu/comic-text-and-bubble-detector`：<https://huggingface.co/ogkalu/comic-text-and-bubble-detector>；下载 URL：<https://huggingface.co/ogkalu/comic-text-and-bubble-detector/resolve/main/detector-v4-s_int8.onnx> | Apache-2.0 |
| LaMa 图像修复权重 `big-lama.pt` | `models/big-lama.pt` | 上游研究项目 `advimman/lama`（Copyright 2021 Samsung Research）：<https://github.com/advimman/lama>；实际权重下载 URL（`Sanster/models` release 镜像）：<https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt> | Apache-2.0 |
| OCR 模型权重 `kha-white/manga-ocr-base`（固定 revision `aa6573bd10b0d446cbf622e29c3e084914df9741`） | `models/manga-ocr/`（6 个文件） | HF 模型：<https://huggingface.co/kha-white/manga-ocr-base>（固定版本解析前缀 `https://huggingface.co/kha-white/manga-ocr-base/resolve/aa6573bd10b0d446cbf622e29c3e084914df9741/`） | Apache-2.0 |
| `manga-ocr` Python 推理包（作者 kha-white；非 git 权重文件，通常经 pip 安装） | 运行时 Python 依赖 | GitHub 仓库：<https://github.com/kha-white/manga-ocr>（仓库声明为 Apache-2.0） | Apache-2.0 |

版权与权利归属说明 / Copyright notes：
- `big-lama.pt`：上游 LaMa 项目标注 **Copyright 2021 Samsung Research**，采用 Apache License 2.0 授权；权重文件由 Sanster 的公开 release 仓库托管分发。LaMa upstream is **Copyright 2021 Samsung Research**, licensed under Apache License 2.0; the weight binary is hosted via Sanster's public release mirror.
- 其余模型与代码片段的权利归各自作者（ogkalu、kha-white 等）所有。详见对应上游链接中的 LICENSE。

## 2. 字体 / Fonts

字体文件随仓库直接分发于 `fonts/` 目录（默认无需联网下载；`asset_fetch.py` 中的 `fonts` 组仅作本地缺失时的可选兜底）。
Font files are redistributed directly in `fonts/` (no download needed by default; the `fonts` group in `asset_fetch.py` is only an optional fallback).

| 字体 / Font | 文件 / File | 来源 / Source | 许可证 / License |
| --- | --- | --- | --- |
| Noto Sans SC | `fonts/NotoSansSC-VF.ttf`（兜底：<https://raw.githubusercontent.com/google/fonts/main/ofl/notosanssc/NotoSansSC%5Bwght%5D.ttf>） | Google Fonts / Noto CJK（<https://github.com/notofonts/noto-cjk>） | SIL Open Font License 1.1，全文见 `fonts/OFL.txt` |
| Noto Serif SC | `fonts/NotoSerifSC-VF.ttf`（兜底：<https://raw.githubusercontent.com/google/fonts/main/ofl/notoserifsc/NotoSerifSC%5Bwght%5D.ttf>） | Google Fonts / Noto CJK（<https://github.com/notofonts/noto-cjk>） | SIL Open Font License 1.1，全文见 `fonts/OFL.txt` |

说明 / Note：`fonts/OFL.txt` 为官方 SIL Open Font License 1.1 标准全文（来源于 <https://openfontlicense.org/documents/OFL.txt>，与 Noto CJK 官方 `LICENSE` 正文一致；各字体文件内嵌各自的 Copyright 与 Reserved Font Name 声明）。具体字体版权信息（如 Adobe / Google 的版权声明）同时嵌入于 TTF 文件元数据中，字体使用与再分发须保留许可证文本且不得单独以原 Reserved Font Name 销售字体本身。

## 3. 主要 Python 依赖 / Key Python Dependencies

以下仅列出已确认许可证的常见依赖；完整依赖列表及各自许可证以各发行包元数据为准。Only confirmed licenses are listed below; refer to each package's metadata for the authoritative terms.

| Python 库 / Package | 许可证 / License | 项目链接 / Project link |
| --- | --- | --- |
| PyTorch (`torch`) | BSD-3-Clause | <https://github.com/pytorch/pytorch> |
| Transformers (`transformers`) | Apache-2.0 | <https://github.com/huggingface/transformers> |
| ONNX Runtime (`onnxruntime`) | MIT | <https://github.com/microsoft/onnxruntime> |
| OpenCV (`opencv-python` / `cv2`) | Apache-2.0（发行包可能另含第三方组件声明） | <https://github.com/opencv/opencv> |
| FastAPI (`fastapi`) | MIT | <https://github.com/fastapi/fastapi> |
| Pillow (`PIL`) | HPND / MIT-CMU | <https://github.com/python-pillow/Pillow> |
