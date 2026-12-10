# email-classifier

邮件分类器项目（开发中）。由 [`uv`](https://docs.astral.sh/uv/) 管理依赖与虚拟环境，提供数据探索入口 `e`、FastAPI 分类服务（fastText 与 BERT 两套模型），以及离线训练脚本。

本文档主要说明**如何把项目跑起来**。

---

## 环境要求

| 项目 | 要求 | 说明 |
| --- | --- | --- |
| Python | `>= 3.14` | 由 [`.python-version`](.python-version) 指定，uv 可自动下载安装 |
| uv | `>= 0.13.9` | 依赖管理与构建后端（`uv_build`） |
| 操作系统 | Windows / macOS / Linux | 命令示例以 Windows PowerShell 为主，其他平台见括号内说明 |

安装 uv：

```powershell
# Windows
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

若本机没有 Python 3.14，可先安装：

```powershell
uv python install 3.14
```

---

## 快速开始

```powershell
# 1. 克隆仓库后进入项目目录
cd email_classifier

# 2. 创建虚拟环境并安装项目（首次运行必需）
uv sync

# 3. 运行数据探索入口（加载数据集并弹出图表）
uv run e
```

说明：

- `uv sync` 会在项目根目录创建 `.venv/`，把本项目以**可编辑模式**（editable）安装进去，并按 [`uv.lock`](uv.lock) 锁定依赖版本。
- `uv run` 会在**不手动激活虚拟环境**的情况下，用 `.venv` 中的解释器执行命令；若环境未同步，它会先自动同步。
- `uv run e` 执行 [`main()`](src/email_classifier/__init__.py)，即 `abnormal_length_analysis(load_data())`：加载 `dataset/full/index` 并绘制各标签的邮件长度分布。首次运行需解析 6 万余封邮件（约 20 秒），之后读取 `dataset/email_data.csv` 缓存可秒级启动。

---

## 常用命令

| 命令 | 作用 |
| --- | --- |
| `uv sync` | 创建 / 更新 `.venv` 并安装项目依赖 |
| `uv run e` | 运行数据探索入口：加载数据集并绘制长度分布图 |
| `uv run python` | 在项目虚拟环境中启动交互式 Python |
| `uv run python -c "..."` | 在项目虚拟环境中执行一段代码 |
| `uv add <包名>` | 添加运行时依赖，并更新 `pyproject.toml` 与 `uv.lock` |
| `uv add --dev <包名>` | 添加仅开发期使用的依赖（如 pytest、ruff） |
| `uv lock --upgrade` | 升级锁文件中的依赖版本 |
| `uv run uvicorn email_classifier.api:app --reload` | 启动 FastAPI 服务（开发模式，自动重载） |
| `uv run python -m email_classifier.fasttext_test.fasttext_model` | 训练 fastText 基线模型 |

`e` 命令来自 [`pyproject.toml`](pyproject.toml) 的 `[project.scripts]` 配置，指向 [`src/email_classifier/__init__.py`](src/email_classifier/__init__.py) 中的 `main()`：

```toml
[project.scripts]
e = "email_classifier:main"
```

---

## 启动 API 服务

项目内置 FastAPI 接口服务，应用对象定义在 [`src/email_classifier/api.py`](src/email_classifier/api.py) 的 `app`，通过 uvicorn 启动：

```powershell
uv run uvicorn email_classifier.api:app --reload
```

启动成功后终端输出：

```
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
INFO:     Application startup complete.
```

参数说明：

| 部分 | 含义 |
| --- | --- |
| `email_classifier.api` | 模块路径，对应 `src/email_classifier/api.py` |
| `app` | 模块内的 FastAPI 实例名（`app = FastAPI()`） |
| `--reload` | 监听代码变化自动重启，仅开发时使用；部署时应去掉 |

默认监听 `127.0.0.1:8000`。如需对外开放或更换端口：

```powershell
uv run uvicorn email_classifier.api:app --reload --host 0.0.0.0 --port 8080
```

### 接口文档

启动后可直接在浏览器打开自动生成的文档：

- Swagger UI：<http://127.0.0.1:8000/docs>
- OpenAPI JSON：<http://127.0.0.1:8000/openapi.json>

### Web 页面

服务同时托管一个简洁的网页界面，启动后浏览器打开 <http://127.0.0.1:8000/> 即可使用：

1. 在输入框中粘贴或输入邮件正文（右上角显示字数）
2. 选择模型：fastText（`/v1`）或 BERT（`/v2`）
3. 点击「开始检测」，结果与耗时显示在右侧面板

页面文件位于 [`frontend/`](frontend)，由 [`api.py`](src/email_classifier/api.py) 中的 `app.frontend("/", directory="frontend")` 挂载到根路径。前端请求使用 `location.origin`，与页面同源，因此切换端口或通过局域网 IP 访问都无需改代码。

### 接口一览

| 路径 | 模型 | 说明 |
| --- | --- | --- |
| `POST /v1/email/classify` | fastText | 轻量基线，读取 `models/fasttext_baseline.bin` |
| `POST /v2/email/classify` | BERT | 读取 `models/bert-email-classifier/`，在线程池中推理 |

两个接口的请求体相同，均为 `{"content": "邮件正文"}`；响应字段也一致：

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `content` | string | 原样返回的邮件正文 |
| `duration` | string | 本次预测耗时，如 `0.08s` |
| `classify` | string | 分类结果，取值为「垃圾邮件」或「正常邮件」 |

### 运行前准备模型

`models/` 已被 [.gitignore](.gitignore) 忽略，模型文件需自行训练或向团队获取：

- fastText：`models/fasttext_baseline.bin`
- BERT：`models/bert-email-classifier/best_model.pt`，同目录下还需 `tokenizer/`

BERT 检查点路径可用环境变量覆盖：

```powershell
$env:BERT_MODEL_CHECKPOINT = 'D:\models\best_model.pt'
```

模型缺失不会导致服务启动失败，而是在调用对应接口时抛出 `FileNotFoundError`。

### 调用示例

fastText（`/v1`）：

PowerShell：

```powershell
$body = '{"content": "恭喜您中奖了，请点击链接领取"}'
Invoke-RestMethod -Uri http://127.0.0.1:8000/v1/email/classify `
  -Method Post -ContentType 'application/json' -Body $body
```

curl：

```bash
curl -X POST http://127.0.0.1:8000/v1/email/classify \
  -H 'Content-Type: application/json' \
  -d '{"content": "恭喜您中奖了，请点击链接领取"}'
```

响应示例：

```json
{
  "content": "恭喜您中奖了，请点击链接领取",
  "duration": "0.42s",
  "classify": "垃圾邮件"
}
```

BERT（`/v2`）只需把 URL 换成 `http://127.0.0.1:8000/v2/email/classify`，响应结构相同：

```json
{
  "content": "恭喜您中奖了，请点击链接领取",
  "duration": "0.09s",
  "classify": "垃圾邮件"
}
```

> 实现差异：`/v1` 在 async 处理函数中同步调用 fastText，且每次请求都会重新加载模型；`/v2` 通过 `run_in_threadpool` 调用 BERT，并在进程内缓存模型（首次请求加载约 400 MB 检查点，之后复用）。

---

## 其他运行方式

### 方式一：手动激活虚拟环境

```powershell
# PowerShell（Windows）
.\.venv\Scripts\Activate.ps1

# Git Bash / cmd
.venv\Scripts\activate.bat

# macOS / Linux
source .venv/bin/activate

# 激活后直接使用命令
e
```

> 首次在 PowerShell 中激活若提示「禁止运行脚本」，可先执行：
> `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`

### 方式二：直接调用可执行文件（无需激活）

```powershell
.\.venv\Scripts\e.exe
```

### 方式三：不使用 uv 的 pip

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
e
```

> 该方式要求本机已有 Python 3.14，且 `pip` 需要能访问 PyPI 下载构建依赖 `uv_build`。

---

## 项目结构

```
email_classifier/
├── pyproject.toml          # 项目元数据、依赖、入口脚本、构建配置
├── uv.lock                 # 依赖锁定文件（应提交到版本库）
├── .python-version         # 指定 Python 3.14
├── .gitignore
├── README.md
├── dataset/                # 语料与解析缓存（内容被忽略，仅保留 .gitkeep）
├── models/                 # 训练产物（被忽略，仅保留 .gitkeep）
├── frontend/               # Web 页面（index.html、style.css、app.js）
├── src/
│   └── email_classifier/
│       ├── __init__.py     # 包入口，定义 main()
│       ├── api.py          # FastAPI 应用，提供 v1（fastText）与 v2（BERT）接口
│       ├── data.py         # 数据集加载与数据探索绘图
│       ├── bert/           # BERT 训练、预测与配置
│       └── fasttext_test/  # fastText 基线：数据处理、训练与预测
└── .venv/                  # 本地虚拟环境（自动生成，不提交）
```

采用 `src` 布局：代码放在 `src/email_classifier/` 下，通过可编辑安装暴露给 `.venv`，因此新增模块只要位于该目录内即可被直接导入。

---

## 开发说明

当前项目尚未配置代码检查与测试工具，可按需补充：

```powershell
uv add --dev pytest ruff
uv run pytest
uv run ruff check .
```

修改 [`src/email_classifier/__init__.py`](src/email_classifier/__init__.py) 后无需重新安装，可直接 `uv run e` 验证效果（editable 安装）。

---

## 训练模型（可选）

两套模型都依赖 `dataset/email_data.csv`（由 `load_data()` 生成），训练产物写入被忽略的 `models/` 目录。

### fastText 基线

```powershell
# 默认 segment=True 使用 jieba 分词，需先补装（当前依赖列表中没有）
uv add jieba

uv run python -m email_classifier.fasttext_test.fasttext_model
```

- 读取 `dataset/email_data.csv`，按 [`fasttext_test/config.py`](src/email_classifier/fasttext_test/config.py) 的配置划分训练 / 验证 / 测试集
- 自动调参 60 秒，结束后保存到 `models/fasttext_baseline.bin`
- 未安装 jieba 时训练会抛 `ImportError`；也可把 `Config.segment` 设为 `False`，改用字符 n-gram（`ngram` 控制窗口）
- 采样比例、截断长度、分词方式等都在 `Config` 中调整

### BERT

训练入口为 [`bert_train()`](src/email_classifier/bert/train.py)，需传入数据表、本地基座模型路径与输出目录：

```python
from email_classifier.bert import bert_train
from email_classifier.data import load_data

bert_train(
    load_data(),
    bert_path='models/bert-base-chinese',          # 本地已下载的基座模型
    output_dir='models/bert-email-classifier',
)
```

> 默认 `local_files_only=True`，基座模型需提前下载到本地。训练结束后输出目录下会生成 `best_model.pt`、`tokenizer/` 与 `metrics.json`，其中前两者正是 `/v2` 接口所需的检查点。

---

## 常见问题

**Q：`uv run e` 提示找不到命令 / `No such file or directory`**

先执行 `uv sync` 重新安装项目；若仍失败，删除 `.venv/` 后重试：

```powershell
Remove-Item -Recurse -Force .venv
uv sync
```

**Q：提示找不到 Python 3.14**

```powershell
uv python install 3.14
```

**Q：依赖安装很慢或失败**

为 uv 配置国内镜像后重试（PowerShell 中设置环境变量 `UV_DEFAULT_INDEX`），或检查网络代理。

**Q：修改代码后运行结果没变化**

确认改的是 `src/email_classifier/` 下的文件；`e` 入口只调用 `main()`，新增逻辑需在 `main()` 中被调用才会执行。

**Q：启动 API 时提示端口 8000 已被占用**

换一个端口启动，例如 `--port 8080`；或先查出占用进程：

```powershell
Get-NetTCPConnection -LocalPort 8000 -ErrorAction SilentlyContinue
```

**Q：调用接口报 `FileNotFoundError` / 模型加载失败**

说明 `models/` 下缺少对应模型文件，按上文「运行前准备模型」补齐；BERT 也可用 `$env:BERT_MODEL_CHECKPOINT` 指定检查点路径。

**Q：首次运行很慢**

首次 `uv run e` 需解析 6 万余封邮件（约 20 秒）并写出 `dataset/email_data.csv` 缓存；BERT 首次请求需加载约 400 MB 检查点。之后均复用缓存，速度正常。

**Q：`uv.lock` 要不要提交？**

要。它保证所有环境安装完全一致的依赖版本；仅在升级依赖时由 `uv lock --upgrade` 更新。
