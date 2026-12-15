# <img src="static/ds-agent-logo.png" alt="DS-Agent" width="150" align="absmiddle"> Web

[中文部署指南](README.zh-CN.md) · [Quick start](#quick-start-on-one-server) · [Two-machine setup](#two-machine-setup) · [Troubleshooting](#troubleshooting)

Turn a Linux GPU server into a personal data science workspace. Upload a dataset, describe what you want to predict, then watch [Pi](https://pi.dev/) write and run experiments. Each task keeps its own conversation, results and downloadable artifacts.

```mermaid
flowchart LR
  A["Files + goal"] --> B["Data chat"]
  B --> C["Review task"]
  C --> D["Pi experiments"]
  D --> E["Metrics + artifacts"]
  E --> F["Ask a question or request more rounds"]
  F --> D
```

| In the workspace | What you can do |
| --- | --- |
| **Data** | Check files and labels with Pi. Edit a message and its attachments, regenerate a reply, switch versions or stop a turn. |
| **Experiments** | Review the task description, select a model and round count, and follow live tool activity. Switch between metrics and compare each round with the best result so far. |
| **Results** | Inspect a version's method, runtime and scores. Download files or the version bundle. A separate Pi call summarizes the evidence without interrupting the experiment conversation. |
| **Follow-up** | Once a run stops, use the same chat to ask questions or request more rounds. Recover unfinished rounds when available, or restart a failed attempt from round one. |

**Intended for one trusted operator.** The web server binds to loopback and has no user accounts. Pi can execute code with your compute account's permissions. Use a dedicated unprivileged account, trusted inputs and an SSH tunnel. GPU isolation leaves the host filesystem accessible. Model providers may receive prompts, code, file contents and metrics. Check your data policy before uploading anything.

## Quick start on one server

Already have Pi with a default model, CUDA PyTorch and Bubblewrap? Run these commands on the Linux server in the Python environment you want experiments to use. Otherwise follow [Prepare the server](#prepare-the-server) first.

```bash
git clone https://github.com/guosyjlu/DS-Agent-Web.git
cd DS-Agent-Web
python3 deploy.py install --local --gpus 0
python3 deploy.py start
```

Keep the process running. On your laptop, replace `user@server` with your SSH destination and run this in a separate terminal.

```bash
ssh -N -L 8793:127.0.0.1:8793 user@server
```

Open **[http://127.0.0.1:8793](http://127.0.0.1:8793)**. With a browser on the server itself, skip the tunnel. Local mode starts worker processes directly and requires no SSH connection back to the same machine. The web app uses the Python standard library and bundled static assets. No frontend build or database setup is required.

## Prepare the server

**You can install and run DS-Agent Web as a regular user.** From the project directory on the Linux compute host, check that your account can access the selected NVIDIA GPUs and that Bubblewrap and GNU coreutils are available.

```bash
nvidia-smi --query-gpu=index,name,memory.total --format=csv
bwrap --version
cp --version
```

If drivers or system tools are missing, or the host restricts the namespaces Bubblewrap needs, contact the administrator. The installer checks that GPU isolation works on each selected card.

### 1. Choose a Python environment

Activate an existing Conda or virtual environment with Python 3.9 or newer. Python 3.12 is recommended. To create a new environment in your home directory, run the following commands.

```bash
python3 -m venv ~/.venvs/dsagent
source ~/.venvs/dsagent/bin/activate
python -m pip install --upgrade pip
```

If your environment already has working CUDA PyTorch, skip the torch install command. Otherwise choose a compatible Linux CUDA wheel in the [PyTorch installer](https://pytorch.org/get-started/locally/). For example, for a compatible CUDA 12.8 system, install the following inside the active environment.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -c 'import torch; print(torch.__version__); assert torch.cuda.is_available()'
python -m pip install -r requirements-compute.txt
```

The last command installs optional packages for tabular ML. Add packages for your own data as needed. The deployment tool records an existing interpreter. It does not provision Python environments, drivers or credentials.

### 2. Configure Pi

Follow the [Pi quickstart](https://docs.pi.dev/latest/quickstart) under the same Linux account that will run experiments. The official shell installer is one option.

```bash
curl -fsSL https://pi.dev/install.sh | sh
# Follow the installer's PATH instructions, then run
pi --version
pi
```

Inside Pi, run `/login` to configure a provider and `/model` to select a default model. Exit Pi. For custom endpoints see [Pi model configuration](https://docs.pi.dev/latest/models). Keep credentials on the compute host, outside this repository. An optional `pi -p 'Reply with OK'` tests live access and may incur charges.

### 3. Install and start

Run these commands in the active environment. Local mode uses the current Python interpreter by default.

```bash
python3 deploy.py install --local --gpus 0
python3 deploy.py check
python3 deploy.py start
```

The installer stages a versioned worker and checks Pi's model catalog, the default model, Bubblewrap and the GPU UUID visible to PyTorch on each selected card. A successful check prints Python, torch and Pi versions, a model count and GPU indices. It sends no model prompt. Use the [tunnel above](#quick-start-on-one-server) to open the app.

| Install option | Meaning |
| --- | --- |
| `--local` or `--host compute` | Choose one. The latter uses an SSH alias or `user@host`. |
| `--gpus 0` or `--gpus 0,1` | Physical indices from `nvidia-smi`. One concurrent experiment per selected card for this account. Extra runs wait in a queue. Each experiment sees its assigned card as `cuda:0`. |
| `--python PATH` | Existing Python on the compute host. Defaults to the Python running deploy.py locally, or remote `python3` over SSH. |
| `--pi-bin DIR` | Directory containing the `pi` executable. Defaults to `~/.pi/agent/bin`, then searches PATH. |
| `--profile lab` | Separate settings and task history. Pass the same profile to install, check and start. Default is `default`. |
| `--root /mnt/work/lab` | Compute storage, including datasets and results. Defaults to `~/dsagent-portable/<profile>`. |
| `--port 8793` | Loopback port. Use the same port on both sides of the tunnel and in the browser. |

## Two-machine setup

Run the web process on a Mac or Linux laptop with Python 3.9+ and OpenSSH. Prepare the Linux compute host as above. The laptop must be able to run `ssh compute` non-interactively. Use a distinct profile if the compute host already runs a local instance.

```bash
# On the laptop, in the repository
ssh -oBatchMode=yes compute 'python3 --version && nvidia-smi -L'
python3 deploy.py install --profile lab --host compute --gpus 0,1 \
  --python '~/.venvs/dsagent/bin/python'
python3 deploy.py start --profile lab
```

The quotes keep `~` for expansion on the server. Install transfers the worker source over SSH. Pi and the environment must already exist there. The laptop serves the web page at [127.0.0.1:8793](http://127.0.0.1:8793) directly. No extra tunnel is needed.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| No models or no default | Run `pi` as the compute user, configure `/login` and `/model`, then retry install. In SSH mode check non-interactive PATH and credentials. |
| Model calls fail after a successful check | Check only reads the catalog. Test one live prompt on the worker and check provider access, quotas and availability. |
| CUDA or UUID mismatch | Compare `nvidia-smi -L` and the selected Python's PyTorch CUDA support. Check inherited device restrictions and the requested physical indices. |
| Bubblewrap or namespace error | Ask the host administrator to enable the necessary namespaces and device mounts. Deployment stops when isolation cannot be verified. |
| Port in use or HTTP 403 | Use the printed loopback URL. If changing the port, repeat install with `--port` and update both tunnel ports. |
| Profile in use or different host | Stop the existing supervisor or choose a new profile and a separate compute root. |
| SSH startup hangs | Confirm the server's host key interactively and test `ssh -oBatchMode=yes compute true`. The installer expects clean stdout from the remote shell. |

## Project map

- [deploy.py](deploy.py), [setup_compute.py](setup_compute.py) and [preflight.py](preflight.py) install and validate worker releases.
- [server.py](server.py) and [static/](static/) provide the local HTTP API and browser workspace.
- [node_worker.py](node_worker.py) and [intake_rpc.py](intake_rpc.py) manage files, job journals and Pi sessions.
- [agent/run_agent.py](agent/run_agent.py) schedules experiments. [experiment_analysis.py](experiment_analysis.py) reads round artifacts and generates summaries.

The bundled markdown-it library retains its [third-party license](static/markdown-it.LICENSE.txt). No project-wide license has been added.
