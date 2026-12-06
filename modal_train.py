"""Launch with modal run modal_train.py; download the verified best weights to weights/modal/."""
import hashlib
import os
from pathlib import Path
import uuid
import modal

ROOT = Path(__file__).resolve().parent
app = modal.App("photo-layer-model")
volume = modal.Volume.from_name("photo-layer-training-v1",create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch==2.6.0","numpy==2.2.6","Pillow==11.3.0","safetensors==0.5.3","pycocotools==2.0.10","matplotlib==3.10.3"
)
for script in ["model.py","scenes.py","train.py","coco_data.py"]:
    image = image.add_local_file(ROOT/script,"/root/"+script)
image = image.add_local_file(ROOT/"weights/model.safetensors","/root/initial.safetensors")


@app.function(image=image,volumes={"/data":volume},timeout=3600,max_containers=1,cpu=2,memory=4096)
def prepare():
    from coco_data import prepare as build
    result = build("/data/coco-v1")
    volume.commit()
    return result


@app.function(image=image,gpu="L4",volumes={"/data":volume},timeout=3600,max_containers=1,cpu=4,memory=8192)
def fit(run_id: str):
    from train import train
    import torch
    volume.reload()
    torch.set_float32_matmul_precision("high")
    root = Path("/data/runs")/run_id
    metrics = train("/data/coco-v1",root,steps=1800,size=224,batch_size=12,
                    initial="/root/initial.safetensors",commit=volume.commit,device="cuda")
    file = root/"model.safetensors"
    return metrics,hashlib.sha256(file.read_bytes()).hexdigest()


@app.local_entrypoint()
def main(run_id: str = ""):
    import json
    run_id = run_id or uuid.uuid4().hex
    if not run_id.isascii() or not run_id.replace("-","").isalnum():
        raise ValueError("Use letters, digits or hyphens for the run ID")
    print("Modal training run",run_id,flush=True)
    print("Sources prepared",prepare.remote(),flush=True)
    metrics,digest = fit.remote(run_id)
    destination = ROOT/"weights"/"modal"/run_id
    destination.mkdir(parents=True,exist_ok=True)
    temp = destination/(uuid.uuid4().hex+".part")
    try:
        with temp.open("wb") as stream:
            for chunk in volume.read_file(f"runs/{run_id}/model.safetensors"):
                stream.write(chunk)
        if hashlib.sha256(temp.read_bytes()).hexdigest() != digest:
            raise OSError("Downloaded checkpoint checksum differs from the training worker")
        os.replace(temp,destination/"model.safetensors")
    finally:
        temp.unlink(missing_ok=True)
    (destination/"metrics.json").write_text(json.dumps(metrics,indent=2))
    print("Downloaded",destination,flush=True)
