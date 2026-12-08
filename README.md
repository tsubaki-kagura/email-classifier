# email-classifier

邮件分类器项目（开发中）。目前仓库是一个可运行的最小骨架：由 [`uv`](https://docs.astral.sh/uv/) 管理依赖与虚拟环境，入口命令为 `e`。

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

# 3. 运行
uv run e
```

正常输出：

```
Hello from email-classifier!
```

说明：

- `uv sync` 会在项目根目录创建 `.venv/`，把本项目以**可编辑模式**（editable）安装进去，并按 [`uv.lock`](uv.lock) 锁定依赖版本。
- `uv run` 会在**不手动激活虚拟环境**的情况下，用 `.venv` 中的解释器执行命令；若环境未同步，它会先自动同步。

---

## 常用命令

| 命令 | 作用 |
| --- | --- |
| `uv sync` | 创建 / 更新 `.venv` 并安装项目依赖 |
| `uv run e` | 在项目虚拟环境中运行入口命令 `e` |
| `uv run python` | 在项目虚拟环境中启动交互式 Python |
| `uv run python -c "..."` | 在项目虚拟环境中执行一段代码 |
| `uv add <包名>` | 添加运行时依赖，并更新 `pyproject.toml` 与 `uv.lock` |
| `uv add --dev <包名>` | 添加仅开发期使用的依赖（如 pytest、ruff） |
| `uv lock --upgrade` | 升级锁文件中的依赖版本 |

`e` 命令来自 [`pyproject.toml`](pyproject.toml) 的 `[project.scripts]` 配置，指向 [`src/email_classifier/__init__.py`](src/email_classifier/__init__.py) 中的 `main()`：

```toml
[project.scripts]
e = "email_classifier:main"
```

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
├── README.md
├── src/
│   └── email_classifier/
│       └── __init__.py     # 包入口，目前仅定义 main()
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

**Q：`uv.lock` 要不要提交？**

要。它保证所有环境安装完全一致的依赖版本；仅在升级依赖时由 `uv lock --upgrade` 更新。
