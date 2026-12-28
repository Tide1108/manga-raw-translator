# 漫画生肉翻译（manga-raw-translator）

> **项目介绍**：只提供自动切图、翻译与自动贴图功能，生肉资源要自己找，或者这里有一部分链接，但相当有限。可以选用机翻但效果应该不太好，最好接API，我测试的翻译成本大概是几分钱一话。

[使用说明（新手手把手版）](使用说明.md) ｜ [English README](README_EN.md) ｜ 许可证：[Apache-2.0](LICENSE) ｜ 第三方组件声明：[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)

把日漫原图（单页或长条）自动翻译成带竖排中文的 PDF：**本地原图进（长条自动切分）→ PDF 出**，全链路默认 CPU 可跑（不需要显卡），自带本地网页审校台。

本工具**不包含任何漫画下载爬虫**，也不内置受版权保护的原图或译文。请只处理你自己合法持有、有权加工的图像文件，并对生成内容的使用自行负责。

---

## 核心特性

- **纯 CPU 自包含**：检测（RT-DETR int8 ONNX）+ 日文 OCR（manga-ocr）+ LaMa 擦字全部离线本地推理，无需 NVIDIA 显卡与 CUDA。
- **背景连续性擦字**（`src/texture_fill.py`）：字形级紧掩膜 + 4-连通气泡壁保护，不再用简单白块涂抹。纯白气泡直接平填，带网点/渐变/线稿的非均匀背景按局部像素连续性取样覆盖（LaMa 兜底）。
- **极性护栏与自动后修正**：自动识别黑底白字（被模型误标黑字时纠正）、纯白泡内误判白字（翻回黑字），强制白字与擦除模式配对；页脚扫图水印/网址自动保护不贴字；空心描边美术音效误识别自动跳过；同话短词条译名自动多数统一。
- **长程可靠性（`src/chapter_worker.py` + `src/batch.py`）**：
  - 单话最多 **2 轮本地 QA 自修**（改样式/降字号/翻极性后局部重清重排，**自修不额外调翻译 API**）；低置信度音效反复出错时自动回退保留原图，避免死循环。
  - 多话**断点续跑 + 独立子进程隔离 + 心跳状态文件 + 熔断停机**（遇到大问题停机待人工处理，不盲目硬跑）。
- **长条自动切图**（`src/strip_slicer.py`）：纯本地图像处理（零网络），支持长条与单页混合输入（文件夹或 zip）；自动在目标页高附近的连续纯白 gutter 处下刀并合并过短尾巴页，避免硬切气泡。可用 `--no-slice` 关闭。
- **三种翻译模式可选**：API 视觉看图翻译（推荐，实测成本约几分钱一话）、免费机翻（无需 API Key，效果一般仅供粗读）、纯手动排版。
- **本地 Web 审校台**（`http://127.0.0.1:8765`）：可视化气泡框定位、改译文/切换横竖排与白字样式、单页重排预览、一键导出 PDF、在线编辑术语表与 API 设置。仅监听本机回环地址，文件读取带根目录沙箱，配置读取自动掩码 API Key。
- **竖排排版细节**：竖排标点替换（`…`→`︙`、`—`→`︱`）、助词粘连防孤词开头、按作品术语表/glossary 自动加入分词保护（防止人名被从中间断列）。
- **配套产物**：除成品 PDF 外，自动输出中日双语对照 Markdown 与全话缩略总览图。

---

## 生肉资源去哪找（链接相当有限）

工具只负责翻译与自动贴图，**不内置爬虫下载**。如果你手头没有原图，之前找资源时接触过以下几个平台，可以把入口链接给你顺着去搜一搜——但收录**相当有限**，不保证能找到你要的作品（比如某些站在我们实测时缺话），部分站点可能需要代理才能访问、链接也可能随时变动：

- **Soraraw**：https://soraraw.com/ （在线日文生肉阅读站，收录不全）
- **RawKuma**：https://rawkuma.net/ （日文生肉检索）
- **MangaRaw**：https://mangaraw.ai/ （在线生肉聚合）
- **Raw1001**：https://raw1001.net/ （同类生肉聚合）
- **Manga-Zip**：https://manga-zip.is/ （漫画压缩包资源博客，部分网盘链接会失效）

> 支持直接导入单页图或长条图（长条会自动在干净页间白边切分；如需精确页块切分也可自动识别固定页块倍数）。外部资源版权合规请使用者自行判断。

## 快速开始（Windows 推荐路径）

环境要求：Python **3.11 / 3.12**（64 位），磁盘预留约 4～6 GB（含 `.venv` 与模型权重）。

### 1. 一键安装（建 venv + 装依赖 + 下模型 + 自检）

双击 **`setup_env.bat`**（或在命令行运行）：

```bash
python setup_env.py
```

- 国内网络较慢可加镜像参数：`python setup_env.py --mirror https://pypi.tuna.tsinghua.edu.cn/simple`
- HuggingFace 模型下载慢时，可用 HF 镜像运行模型下载：
  `python -m src.asset_fetch --hf-endpoint https://hf-mirror.com --proxy http://127.0.0.1:7890`
- 安装脚本会自动创建 `config.json`（从 `config.example.json` 复制，API Key 留空）。

模型与字体明细（模型权重不入 git，首次由脚本自动拉取并校验 SHA256）：

| 模型 | 来源 | 落盘位置 |
|---|---|---|
| 气泡/文字检测器 | `ogkalu/comic-text-and-bubble-detector`（int8 ONNX，Apache-2.0） | `models/detector.onnx` |
| 文字擦除修复 | LaMa `big-lama.pt`（Apache-2.0） | `models/big-lama.pt` |
| 日文 OCR | `kha-white/manga-ocr-base`（固定 revision，Apache-2.0） | `models/manga-ocr/` |
| 中文字体（随仓库附带） | Noto Sans SC / Noto Serif SC（SIL OFL 1.1） | `fonts/*.ttf` |

### 2. 配置翻译大模型 API

工具箱**不绑定、不预填任何默认 API 服务商**，接口三项（`base_url` / `model` / `api_key`）默认全部留空，完全由你自行接入。可以编辑根目录 **`config.json`**（不要提交到 git，`.gitignore` 已默认屏蔽），也可以直接在审校台的「术语与设置」页面填写保存：

- `base_url`：兼容 OpenAI `/chat/completions` 格式的接口根地址（例如 `https://你的服务商域名/v1`；若直接填完整 `.../chat/completions` 地址工具也会识别，不会重复拼接）。
- `model`：视觉模型名称。**自动翻译默认走 `vision_api` 模式，模型必须支持图片输入**（接收 base64 图片 + 文本 prompt 并返回 JSON）。
- `api_key`：该接口对应的 API Key。
- `text_model`：可选。仅当你使用 `--translator text_api` 纯文本翻译时生效；留空则自动复用 `model`。
- `proxy`（或 `api_proxy`）：调用翻译接口需要走的 HTTP 代理（如 `http://127.0.0.1:7890`），直连可留空（审校台保存的 `proxy` 同样对翻译 API 生效）。
- `out_dir` / `extras_dir`：PDF 输出目录（默认 `output/pdf`）与双语稿/总览图目录（默认 `output`）。相对路径均相对工具箱根目录解析。

> 接口兼容性要求：请求走 `POST <base_url>/chat/completions`（Header 携带 `Authorization: Bearer <api_key>`），支持 JSON 模式（`response_format: {"type": "json_object"}`）。若你自填的 `model` 或 `base_url` 含 `deepseek` 字样，工具会自动附加 `thinking: {"type": "disabled"}` 关闭长思考链；也可通过 `extra_body` 字段（在 `config.json` 中手写 JSON 对象）自定义覆盖其他请求体参数。未填齐 `base_url` / `model` / `api_key` 时，API 翻译任务会在跑 OCR 之前直接报错提示缺失项，不会空耗时间；若选择 `--translator machine` 免费机翻模式则无需填任何 API Key。

验证环境（默认不联网，加 `--api` 会真实调用一次极短的文本测试验证 Key）：

```bash
.venv\Scripts\python.exe -m src.cli selfcheck
.venv\Scripts\python.exe -m src.cli selfcheck --api
```

### 3. 准备原图与作品配置

**原图要求**：单页图片或网页长条图均可（`.png` / `.jpg` / `.jpeg` / `.webp`），建议分辨率宽 ≥1000（常见连载扫图约 1125×1600）。支持长条与单页混合放在一个目录或 zip 中，默认自动识别长条并在干净白边处切分成单页（加 `--no-slice` 可关闭）。文件名不限（乱序名、日文原名都可以），最终统一整理为 `01.png`、`02.png`……（超过 99 页为 `001.png` 等宽编号）。

两种放图方式（二选一）：

1. 放到工具箱内约定位置：`sources/<作品key>/ch1/`（放 zip/cbz 压缩包 `sources/<作品key>/ch1.zip` 也可以），之后命令里不带 `--src` 即可自动找到。
2. 任意本地目录或 zip 路径，用 `--src` 显式指定。

新建作品配置：复制 `profiles/example.json` 为 `profiles/<作品key>.json`（`<作品key>` 仅限英文字母数字下划线），把 `name` 改成作品中文名（用于 PDF 文件名），按需填写人名术语表。

### 4. 跑单话 / 跑整部作品

单话一键全流程（默认带护栏与 QA 自修）：

```bash
# 用 profiles/example.json，原图在 sources/example/ch1/
.venv\Scripts\python.exe -m src.cli auto --work example --ch 1 --title "第一话中文标题"

# 显式指定外部本地目录或 zip（--title 可省略，自动从封面/标题框解析）
.venv\Scripts\python.exe -m src.cli auto --work example --ch 1 --src D:/my_raw/ch01
```

多话顺序批处理（一话接一话，支持断点续跑与熔断）：

```bash
# 目录结构示例：D:/my_raw/ch1/*.png、D:/my_raw/ch2/*.png 或 D:/my_raw/ch3.zip
.venv\Scripts\python.exe -m src.cli batch --work example --src-root D:/my_raw

# 只跑指定话、从某话续跑
.venv\Scripts\python.exe -m src.cli batch --work example --src-root D:/my_raw --only 2,3,5
```

双击 **`一键全自动.bat`** 可按提示交互式跑单话；双击 **`启动审校台.bat`** 打开网页精修界面。

---

## 审校台使用要点

1. **任务中心**：选择作品与话数，点「一键全自动」（内部走带护栏与 QA 自修的 `chapter_worker`）或「只跑前段」。
   - 用审校台前请先把本地原图放进 `sources/<作品key>/ch<N>/`（或同名 `.zip`），工具箱不会替你下载原图。
2. **审校工作台**：
   - 勾选「贴字」但中文留空的格子会保留原图不动；把「贴字」取消勾选（`ts=False`）则会保留该区域原图不被擦除。
   - 「重排预览本页」只重排不重新擦字，几秒出结果；「导出最终 PDF」直接调用后段，**尊重你在审校页手动改的译文与样式**（不会再跑自动护栏覆盖你的修改）。
3. **术语与设置**：在线改 `glossary` 与 `protected_terms` 会即时作用于后续排版的分词保护；API Key 在这里保存只写入本地 `config.json`。

---

## 作品配置 `profiles/<作品key>.json` 说明

| 字段 | 作用 |
|---|---|
| `name` | 作品中文名，用于输出文件名（如 `示例作品_第1话——标题.pdf`） |
| `body_font` / `title_font` | 正文字体与标题字体路径（相对工具箱根目录或绝对路径），支持可变字体 |
| `title_variation` | 标题字体可变字重名（如 `"Black"`） |
| `body_font_scale` / `bubble_font_extra` / `bubble_font_offset` | 正文字号微调系数、气泡内字号补偿、额外偏移 |
| `glossary` | 日→中固定译名表（`{"日文原名": "中文译名"}`），翻译提示词与术语自检会参考它；非空中文值会自动加入排版防断列保护词 |
| `protected_terms` | 竖排防断列保护词列表（人名、特定术语不被拆到两列），排版时自动以高优先级注入 jieba |
| `zh_replace_rules` | 可选：译文后处理确定性规则列表（见下） |

`zh_replace_rules` 规则示例（用于作品特定的固定称呼纠错，避免写死在通用代码里）：

```json
"zh_replace_rules": [
  {
    "jp_contains_all": ["メーリー"],
    "zh_replace": [["玛丽", "梅莉"], ["梅丽", "梅莉"]]
  },
  {
    "jp_contains_all": ["麻酔医", "Dr."],
    "if_zh_contains": "麻醉医生",
    "if_zh_endswith": "医生",
    "strip_suffix": "医生"
  }
]
```

规则按顺序匹配：`jp_contains_all` 中所有子串都出现在日文 OCR 文本里，`if_zh_contains` 包含、`if_zh_endswith` 后缀条件满足时，才执行 `zh_replace` 替换对和 `strip_suffix` 去后缀（保证去后缀后译文非空）。

---

## 长程运行机制与熔断说明

### 缓存与断点续跑

- **阶段缓存**：`runs/<work>/ch<N>/` 下保存 `det_full.json`、`ocr.json`、`translations.json`、`clean/` 等。`run_prepare` 会校验源图文件大小签名，源图变化才自动重做检测/OCR。
- **翻译逐页缓存**：`translator.translate_work_root` 按页保存已完成翻译；中途失败/中断后重跑只会补未完成页，**不会重复为已翻译页付 API 费用**。API 报失败的页最多额外重试 2 轮，仍未清零则以退出码 11 停止。
- **断点续跑**：`batch` 的状态文件位于 `runs/<work>/batch_state.json`。重跑命令时，`completed[话号].status == "ok"` 且 PDF 文件仍在硬盘上的话会自动跳过；未跑完的话接着跑（源图相同则复用前段与翻译缓存）。
- **心跳监控**：运行期间每 10 秒更新 `runs/<work>/batch_heartbeat.json`（含当前话、已运行秒数、最近 3 行子进程日志）。日志位于 `runs/<work>/logs/`。

### 熔断条件与批处理退出码

| 批处理退出码 | 含义 |
|---|---|
| `0` | 本批全部完成（`--continue-on-qa-error` 模式下允许带 QA 警告完成的话进入此分支，状态中标记 `continued_with_qa_issues`） |
| `3` | 熔断：某话本地原图缺失、无有效图片或无法读取 |
| `4` | 熔断：某话 QA 自修后仍有错误（默认行为），或 worker 超时/崩溃连续达到 `--max-attempts`（默认 2 次） |
| `99` | 编排器自身发生未捕获异常 |

单话 worker（`src/chapter_worker.py`）退出码：`0` 正常且 QA 0 错误；`20` 产出 PDF 但 QA/排版仍有残留错误；`11` API 未配置 Key 或失败页未清零；`12` 前段检测/OCR 异常（包装为通用失败记录 `stage`）；`21` 后段排版导出抛异常。

> 默认 `--timeout-s 2400`（单话 40 分钟超时，Windows 超时会清理整棵子进程树）。如果你的 CPU 较慢或单话页数很多，可调大该值。

---

## 命令速查

所有命令均可从工具箱根目录用 `.venv\Scripts\python.exe -m ...` 调用：

| 命令 | 作用 |
|---|---|
| `python -m src.asset_fetch [--check] [--only detector,lama,ocr] [--hf-endpoint URL] [--proxy URL]` | 下载或校验模型权重（`--check` 只检查不下载） |
| `python -m src.cli selfcheck [--api]` | 本地环境与模型自检；`--api` 额外测一次 API 连通 |
| `python -m src.cli fetch-models` | 等价于 `asset_fetch`（可配 `--check`） |
| `python -m src.cli auto --work W --ch N [--src 路径] [--title 标题]` | 单话全流程（默认 `vision_api`，也可 `--translator machine` 免费机翻、`text_api` 或 `manual`） |
| `python -m src.cli auto ... --local-finish-only --reclean-all` | 跳过检测/OCR/API，用已有译文本地重新擦字+护栏+重排（0 API） |
| `python -m src.cli batch --work W [--src-root 目录] [--only 1,2] [--start-from 3]` | 多话长程顺序批处理 |
| `python -m src.cli prepare / translate / finish` | 分阶段单独运行（`finish` 不加自动护栏，尊重已改译文） |
| `python -m src.cli review [--port 8765]` | 启动本地 Web 审校台 |

---

## 已知边界（诚实说明）

- **CPU 速度**：离线检测 + manga-ocr 在纯 CPU 上跑一话（约 30 页）通常需要数分钟量级（视 CPU 核数而定），API 视觉翻译再占一部分时间。适合挂机批处理，不适合追求秒出的场景。
- **特效字与复杂网点**：极性护栏与紧掩膜覆盖了白泡黑字、黑底白字、常见描边字与页脚水印，但手绘艺术字、跨格出血大标题、极密集网点背景仍可能需要审校台手动改 `mode_hint`（如切 `lama_wide`）或标记 `ts=False` 保留原字。
- **切图策略**：自动切图针对「页间有纯白 gutter 的长条」或「固定尺寸页块直接拼接的长条」效果最好；对于完全无边距满版出血且非固定块高的特殊长条，建议核对一下 `sources/<作品>/ch<N>/` 切分结果（可用 `--no-slice` 关闭自动切图）。网页下载爬虫不在开源版中。
- **API 模型兼容性**：提示词针对多模态模型读整页图 + OCR 框清单输出 JSON 做了工程约束，换用其他厂商模型时翻译质量与 JSON 稳定性可能有差异（文本模式失败会自动降级保护）。

---

## 目录结构

```
manga-toolkit/
├── config.example.json         # API（留空自接）与机翻/目录配置模板（复制为 config.json 使用）
├── requirements.txt            # 运行依赖（配合 setup_env.py 使用）
├── setup_env.py / setup_env.bat# 一键环境安装 + 模型下载 + 自检
├── 一键全自动.bat / 启动审校台.bat / 环境自检.bat
├── README.md / README_EN.md / 使用说明.md
├── LICENSE / THIRD_PARTY_NOTICES.md
├── fonts/                      # Noto 字体（OFL 许可，附 OFL.txt）
├── profiles/example.json       # 作品配置示例
├── models/                     # [gitignore] 模型权重（首次安装自动下载到这里）
├── sources/                    # [gitignore] 本地原图存放目录（自己放图）
├── runs/                       # [gitignore] 各话运行缓存、断点状态与日志
├── output/                     # [gitignore] 默认成品 PDF、双语对照 MD 与总览图
├── scripts/                    # 辅助脚本（如有）
└── src/
    ├── bootstrap.py            # 根目录/模型路径与配置加载
    ├── asset_fetch.py          # 模型下载器（断点续传 + SHA256 校验）
    ├── local_source.py         # 本地目录 / zip 导入与页码规范化（绝不联网）
    ├── strip_slicer.py         # 长条自动切图（gutter 切点 + 精确页块识别，纯本地）
    ├── detect_full.py          # ONNX 检测器推理
    ├── ocr_stage.py            # manga-ocr 离线推理
    ├── group_bubbles.py        # OCR 框聚类与气泡分组
    ├── translator.py           # 多模态 / 文本 API / 免费机翻统一调度与缓存
    ├── machine_translate.py    # 免费机翻（Google gtx / MyMemory 公开端点，无需 Key）
    ├── texture_fill.py         # 字形级紧掩膜 + 背景连续性取样擦字引擎
    ├── cleaner.py / run_clean.py # 擦字调度（LaMa + Telea + 平填）
    ├── typeset_core.py         # 竖排/横排文字排版核心与标点映射
    ├── layout_v2.py            # 排版布局与保护词分词
    ├── qa_v2.py                # OCR 残字 / 压字 / 出界等自动质检
    ├── pipeline.py             # 前段/后段阶段缓存封装与 PDF 导出
    ├── chapter_worker.py       # 单话护栏、QA 自修与结果汇总
    ├── batch.py                # 多话子进程编排、断点续跑与熔断
    ├── cli.py                  # 统一命令行入口
    └── review_server.py        # FastAPI 本地审校台（src/static/index.html 为前端）
```

## 运行测试

纯函数单元测试（无需 API Key、无需模型权重、不消耗任何 token）：

```bash
pip install -r requirements-dev.txt
pytest tests/test_core_pure.py -v
```

本地完整测试（需已安装全部运行依赖，会用合成图片测试像素极性护栏）：

```bash
pytest tests/ -v
```

## 许可证

本仓库源代码采用 [Apache License 2.0](LICENSE) 开源。所用预训练模型权重与字体的许可证及版权归属见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 与 `fonts/OFL.txt`。
