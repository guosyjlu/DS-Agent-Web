"""Validate the exact noninteractive worker environment on the compute server. No model prompts."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import node_worker as worker


def main():
    if sys.version_info < (3,9):
        sys.exit("Worker Python must be 3.9+")
    worker.activate_runtime()
    sys.path.insert(0,str(worker.PROJECT/"agent"))
    import run_agent as runner
    from intake_rpc import model_catalog
    catalog = model_catalog()
    if not catalog["models"] or not catalog["default"]:
        sys.exit("Configure pi models and a default model on the compute server first")
    devices = runner.experiment_devices()
    if set(runner.EXPERIMENT_GPUS) != {item[0] for item in devices}:
        sys.exit("Some selected GPUs are unavailable. Check nvidia-smi and --gpus")
    probe = """import torch,os
assert torch.cuda.device_count()==1, "Expected one visible GPU"
uuid=str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')
assert uuid==os.environ['CUDA_VISIBLE_DEVICES'][4:], "GPU UUID mismatch"
print(torch.__version__)"""
    for index, gpu, _ in devices:
        with tempfile.TemporaryFile() as settings:
            cmd=runner.pi_command([sys.executable,"-c",probe],gpu,settings)
            torch_version=subprocess.check_output(cmd,pass_fds=(settings.fileno(),),text=True,
                                                   env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu)).strip()
    print(json.dumps(dict(python=sys.version.split()[0],torch=torch_version,
                          pi=subprocess.check_output(["pi","--version"],text=True).strip(),
                          models=len(catalog["models"]),gpus=list(runner.EXPERIMENT_GPUS))))


if __name__=="__main__":
    main()
