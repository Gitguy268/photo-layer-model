"""Fit the matte refinement using uncropped training photos and wider framing."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from PIL import Image

from model import LayerModel, load_checkpoint
from scenes import Scenes, tensor
from train import atomic_weights, lower_score, measure, weighted_error


@torch.inference_mode()
def original_iou(model, scenes):
    values = []
    for path in scenes.objects:
        with Image.open(path) as photo:
            shape = (scenes.size,scenes.size)
            rgb = tensor(photo.convert("RGB").resize(shape))[None]
            alpha = tensor(photo.getchannel("A").convert("RGB").resize(shape))[None,:1]
        logits,_,_ = model(rgb)
        a,b = logits > 0,alpha > .5
        values.append(((a&b).sum()/(a|b).sum().clamp_min(1)).item())
    return sum(values)/len(values)


def scores(model, val):
    ordinary = original_iou(model,val)
    front = measure(model,val,"cpu",2**30,40)["alpha_iou"]
    lower = lower_score(model,val,"cpu")
    return dict(photo_iou=ordinary,front_iou=front,lower_iou=lower,
                selection_score=(2*ordinary+front+lower)/4)


def fit(data, initial, output, steps):
    torch.manual_seed(19)
    torch.set_num_threads(4)
    output.mkdir(parents=True,exist_ok=True)
    model = LayerModel()
    load_checkpoint(model,initial)
    model.requires_grad_(False)
    model.matte_refiner.requires_grad_(True)
    optim = torch.optim.AdamW(model.matte_refiner.parameters(),lr=.002)
    train,val = (Scenes(data,s,168) for s in ("train","val"))
    initial_metrics = scores(model,val)
    best = initial_metrics["selection_score"]
    history = dict(initial=initial_metrics,validation=[],selected_step=0)
    atomic_weights(model,output/"model.safetensors")
    for step in range(1,steps+1):
        ids = range(500000+step*6,500000+(step+1)*6)
        image,alpha,_,_,known,lower,_ = (torch.stack(items) for items in zip(*[train.sample(i,True,True) for i in ids]))
        logits,_,bg = model(image)
        pred = logits.sigmoid()
        dice = 1-(2*(pred*alpha).sum()+1)/(pred.sum()+alpha.sum()+1)
        loss = F.binary_cross_entropy_with_logits(logits,alpha) + dice
        edge = F.max_pool2d(alpha,5,1,2) + F.max_pool2d(-alpha,5,1,2)
        loss += .3 * weighted_error(pred,alpha,edge)
        second,_,_ = model(bg.detach())
        loss += .4 * (F.binary_cross_entropy_with_logits(second,lower,reduction="none")*known[:,None,None,None]).mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        if step%100 == 0 or step == steps:
            result = scores(model,val)
            print(step,result,flush=True)
            history["validation"].append(dict(step=step,**result))
            if result["selection_score"] > best:
                best = result["selection_score"]
                history["selected_step"] = step
                atomic_weights(model,output/"model.safetensors")
    (output/"metrics.json").write_text(json.dumps(history,indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True,type=Path)
    p.add_argument("--initial",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--steps",type=int,default=800)
    fit(**vars(p.parse_args()))
