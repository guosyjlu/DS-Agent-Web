# <img src="static/ds-agent-logo.png" alt="DS-Agent" width="150" align="absmiddle"> Web 中文部署指南

[English](README.md) · [单机部署](#单机部署) · [双机部署](#双机部署) · [常见问题](#常见问题)

用一台 Linux GPU 服务器搭建个人数据科学工作台。你可以在网页里上传文件、描述预测目标，和 [Pi](https://pi.dev/) 确认任务，再观察它编写代码、训练模型和评估结果。每个任务有独立的对话、实验版本和产物。

| 界面 | 操作 |
| --- | --- |
| **Data** | 上传文件，说明目标和约束。可以修改已发送的文字和附件、重新生成回复、切换历史版本或停止当前对话。 |
| **Experiments** | 审阅任务说明，选择轮数和模型，观察工具调用。每个指标可单独查看逐轮结果和历史最佳曲线。 |
| **版本详情** | 查看算法摘要、耗时、分数，下载单个文件或整版产物。独立的 Pi 调用负责总结实验，实验会话继续保留。 |
| **后续对话** | 运行结束后，直接提问或追加轮数。发生故障时，根据可恢复记录继续实验，或从第一轮新开一次尝试。 |

> **建议仅供一名可信用户使用。** 网页只监听回环地址，没有用户登录系统。Pi 可以使用计算账号的权限执行代码、读取和修改文件。Bubblewrap 限制实验可见的 GPU，但宿主机文件系统仍然可访问。建议使用专用普通账号、可信数据和 SSH 隧道，避免开放公网端口。提示词、代码、数据片段和指标可能发送到所选模型服务，上传前请确认数据使用权限。

## 单机部署

在 Linux 服务器上激活准备好的 Python 环境。需要 CUDA 版 PyTorch、NVIDIA 驱动、Bubblewrap 和已配置默认模型的 Pi。环境尚未就绪时，先按[准备服务器](#准备服务器)配置。

```bash
git clone https://github.com/guosyjlu/DS-Agent-Web.git
cd DS-Agent-Web
python3 deploy.py install --local --gpus 0
python3 deploy.py start
```

保持服务运行。在自己的电脑上另开一个终端，把 `user@server` 换成实际 SSH 地址或别名。

```bash
ssh -N -L 8793:127.0.0.1:8793 user@server
```

浏览器打开 **[http://127.0.0.1:8793](http://127.0.0.1:8793)**。如果浏览器也在服务器上，可以跳过隧道。单机模式直接启动工作进程，无需配置服务器 SSH 登录自己。网页使用 Python 标准库和随项目提供的静态文件，无需构建前端或安装数据库。

## 准备服务器

**普通用户就可以安装和运行 DS-Agent Web。** 在 Linux 计算服务器上进入项目目录，先确认当前账号能访问所选的 NVIDIA GPU，且系统提供 Bubblewrap 和 GNU coreutils。

```bash
nvidia-smi --query-gpu=index,name,memory.total --format=csv
bwrap --version
cp --version
```

若缺少驱动或系统工具，或服务器限制了 Bubblewrap 所需的命名空间，请联系管理员。安装程序会实际检查 GPU 隔离是否可用。

### 1. 选择 Python 环境

可以直接激活已有的 Conda 或虚拟环境。计算端要求 Python 3.9+，推荐使用 Python 3.12。若需要新环境，可在自己的主目录创建。

```bash
python3 -m venv ~/.venvs/dsagent
source ~/.venvs/dsagent/bin/activate
python -m pip install --upgrade pip
```

如果当前环境已有可用的 CUDA 版 PyTorch，可跳过安装。否则根据驱动和显卡，在 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/) 选择兼容的 Linux CUDA 版本。下面以兼容 CUDA 12.8 的环境为例。最后一行安装可选的表格学习依赖，其他类型任务可按需增补。

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -c 'import torch; print(torch.__version__); assert torch.cuda.is_available()'
python -m pip install -r requirements-compute.txt
```

### 2. 配置 Pi 和模型

使用将来运行实验的 Linux 账号，按照 [Pi 快速入门](https://docs.pi.dev/latest/quickstart) 安装。也可使用官方安装命令。

```bash
curl -fsSL https://pi.dev/install.sh | sh
# 按安装提示更新 PATH，然后运行
pi --version
pi
```

在 Pi 里输入 `/login` 配置模型服务，再用 `/model` 选择默认模型并退出。使用自建端点时参考 [Pi 模型配置](https://docs.pi.dev/latest/models)。密钥和登录文件保留在计算端的用户配置中，避免放入项目。可用 `pi -p 'Reply with OK'` 测试真实调用，这一步可能计费。

### 3. 安装、检查、启动

在已激活的 Python 环境里执行以下命令。单机模式默认使用当前解释器。

```bash
python3 deploy.py install --local --gpus 0
python3 deploy.py check
python3 deploy.py start
```

`install` 会把计算代码写入独立的版本目录，检查 Pi 模型列表、默认模型和 Bubblewrap，并逐张核对 PyTorch 在隔离环境中读到的 GPU UUID。安装成功后会打印 Python、PyTorch、Pi 版本、模型数量及 GPU 编号。`check` 可随时复检，不发送模型请求、不训练。启动后按上文建立隧道。

| 参数 | 用法 |
| --- | --- |
| `--local` 或 `--host compute` | 二选一。前者在当前机器执行计算，后者使用 SSH 别名或 `user@host`。 |
| `--gpus 0` 或 `--gpus 0,1` | 按 `nvidia-smi` 物理编号选一或两张卡。同一账号下每张卡同时跑一个实验，多余请求排队。实验内部的 `cuda:0` 表示分配给它的那张卡。 |
| `--python PATH` | 指定计算端**已经存在**的 Python 解释器。上面的虚拟环境由 `python3 -m venv` 创建。已有 Conda 环境也可以填它的 Python 绝对路径。省略时单机沿用当前解释器，双机使用远端 `python3`。 |
| `--pi-bin DIR` | 填包含 `pi` 的目录。默认先查 `~/.pi/agent/bin`，再查 PATH。 |
| `--profile lab` | 建立单独配置。install、check、start 都使用同一个名字。默认 `default`。 |
| `--root /mnt/work/lab` | 计算端存储目录。默认 `~/dsagent-portable/<profile>`。建议给数据、模型和各轮产物留足空间。 |
| `--port 8793` | 网页端口。浏览器地址和隧道两端使用相同端口。 |

## 双机部署

计算端按上文准备。网页端用 macOS 或 Linux，安装 Python 3.9+ 和 OpenSSH，确认可免交互登录计算服务器。以下命令在网页端项目目录执行，`compute` 是你的 SSH 别名。若计算端已有单机实例，请使用不同的配置和任务目录。

```bash
ssh -oBatchMode=yes compute 'python3 --version && nvidia-smi -L'
python3 deploy.py install --profile lab --host compute --gpus 0,1 \
  --python '~/.venvs/dsagent/bin/python'
python3 deploy.py start --profile lab
```

单引号让 `~` 在计算端展开。安装程序通过 SSH 传输计算代码。网页端直接访问 [127.0.0.1:8793](http://127.0.0.1:8793)，无需额外建立端口转发。

## 常见问题

| 现象 | 排查方法 |
| --- | --- |
| 没有模型或默认模型 | 以实际计算账号运行 Pi，完成 `/login` 和 `/model`，重试安装。双机模式还需检查非交互 SSH 环境的 PATH 和凭据。 |
| 检查通过但 API 失败 | 环境检查只读取模型目录。用计算端 Pi 单独发一条测试消息，核查额度、访问权限和服务状态。 |
| CUDA 或 UUID 不匹配 | 核对 `nvidia-smi -L`、所选 Python 环境的 CUDA 支持、上层设备可见性限制和物理卡号。 |
| Bubblewrap 无法创建命名空间 | 请管理员检查用户命名空间和设备挂载权限。无法验证隔离时安装会停止。 |
| 端口冲突或 HTTP 403 | 使用终端打印的回环地址。修改端口需带 `--port` 重装，同步修改隧道两端。 |
| 配置被占用或指向其他主机 | 停止旧实例，或另选 `--profile` 和独立的计算目录。 |
| SSH 启动失败 | 先交互登录确认主机指纹，再验证 `ssh -oBatchMode=yes compute true`。远端非交互 shell 应避免向标准输出写欢迎信息。 |

源码入口见[项目结构](README.md#project-map)。项目暂未添加整体许可证，随附的 markdown-it 保留[第三方许可](static/markdown-it.LICENSE.txt)。
