import argparse
import json
import os
from pathlib import Path
import tempfile

import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from model import LayerModel, initialize_encoder, load_checkpoint
from scenes import Scenes


def atomic_weights(model, path):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = handle.name
    try:
        save_file({k: v.detach().cpu().contiguous() for k,v in model.state_dict().items()}, temp)
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def batch(scenes, ids, device, stack=False):
    return [torch.stack(items).to(device) for items in zip(*(scenes.sample(i,stack) for i in ids))]


def weighted_error(predicted, target, mask):
    return ((predicted - target).abs() * mask).sum() / (mask.sum() * predicted.shape[1]).clamp_min(1)


@torch.inference_mode()
def measure(model, scenes, device, start, count):
    totals = dict(alpha_abs=0., intersection=0., union=0., center_intersection=0., center_union=0.,
                  recompose_abs=0., hidden_abs=0., hidden_samples=0)
    for i in range(start, start+count):
        rgb, alpha, _, bg, known = batch(scenes,[i],device)
        logit, fg, predicted_bg = model(rgb)
        matte = logit.sigmoid()
        truth = alpha > .5
        pred = matte > .5
        axis = torch.linspace(-1,1,scenes.size,device=device)
        center = axis[:,None].square() + axis[None,:].square() < .49
        totals["intersection"] += (truth & pred).sum().item()
        totals["union"] += (truth | pred).sum().item()
        totals["center_intersection"] += (truth & center).sum().item()
        totals["center_union"] += (truth | center).sum().item()
        totals["alpha_abs"] += (matte-alpha).abs().mean().item()
        totals["recompose_abs"] += (predicted_bg.lerp(fg,matte)-rgb).abs().mean().item()
        if known.item() and truth.any():
            totals["hidden_abs"] += weighted_error(predicted_bg,bg,truth).item()
            totals["hidden_samples"] += 1
    return dict(count=count, alpha_iou=totals["intersection"]/max(1,totals["union"]),
                center_disk_iou=totals["center_intersection"]/max(1,totals["center_union"]),
                alpha_mae=totals["alpha_abs"]/count, recompose_mae=totals["recompose_abs"]/count,
                hidden_background_mae=totals["hidden_abs"]/max(1,totals["hidden_samples"]))


@torch.inference_mode()
def lower_score(model, scenes, device):
    intersection, union = 0, 0
    for i in range(2**30,2**30+64):
        rgb, _, _, _, known, lower, _ = batch(scenes,[i],device,stack=True)
        if known.item():
            _, _, peeled = model(rgb)
            logits, _, _ = model(peeled)
            detected, target = logits > 0, lower > .5
            intersection += (detected & target).sum().item()
            union += (detected | target).sum().item()
    return intersection / max(1,union)


def train(data, output, steps, size, batch_size, base=None, initial=None, commit=None, device="cpu",
          stage="stack"):
    if stage not in ("initial","boundary","stack"):
        raise ValueError(f"Unknown training stage: {stage}")
    torch.manual_seed(107)
    torch.set_num_threads(4)
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    model = LayerModel()
    if initial:
        load_checkpoint(model,initial)
    elif base:
        initialize_encoder(model, base)
    else:
        raise ValueError("Provide an encoder or a trained checkpoint")
    model.to(device)
    model.encoder.requires_grad_(False)
    model.matte_refiner.requires_grad_(False)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=8e-4)
    training = Scenes(data,"train",size)
    validation = Scenes(data,"val",size)
    start, best = 0, -1.
    resume = output/"resume.pt"
    config = dict(size=size, batch_size=batch_size, steps=steps, stage=stage)
    if resume.exists():
        state = torch.load(resume,map_location=device,weights_only=True)
        if state["config"] != config:
            raise ValueError("Run configuration changed. Choose a new output directory.")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start, best = state["step"],state["best"]
        saved_best = state.get("best_model")
        if saved_best is not None:
            save_file({k:v.cpu().contiguous() for k,v in saved_best.items()},str(output/"recovered.tmp"))
            os.replace(output/"recovered.tmp",output/"model.safetensors")
    metrics_path = output/"metrics.json"
    if start:
        history = state["history"] if "history" in state else json.loads(metrics_path.read_text())
    else:
        baseline = measure(model,validation,device,2**30,40)
        if stage == "stack":
            baseline["lower_iou"] = lower_score(model,validation,device)
            best = (baseline["alpha_iou"] + baseline["lower_iou"])/2
            atomic_weights(model,output/"model.safetensors")
        history = {"selected_step":0, "config":config, "initial_validation":baseline, "validation":[]}
        print("initial validation",baseline,flush=True)
    for step in range(start,steps):
        offset = 100000 if stage == "stack" else 0
        ids = range(offset+step*batch_size,offset+(step+1)*batch_size)
        rgb,alpha,fg,bg,known,lower,base_bg = batch(training,ids,device,stack=True)
        logit,pred_fg,pred_bg = model(rgb)
        pred = logit.sigmoid()
        dice = 1 - (2*(pred*alpha).sum()+1)/(pred.sum()+alpha.sum()+1)
        loss = F.binary_cross_entropy_with_logits(logit,alpha) + dice
        loss = loss + weighted_error(pred_bg,bg,alpha*known[:,None,None,None])
        loss = loss + weighted_error(pred_fg,fg,alpha) + 2*F.l1_loss(pred_bg.lerp(pred_fg,pred),rgb)
        # Emphasize uncertain boundary pixels so soft mattes do not grow wide halos.
        boundary = F.max_pool2d(alpha,5,1,2) + F.max_pool2d(-alpha,5,1,2)
        if stage != "initial":
            loss = loss + .45 * weighted_error(pred,alpha,boundary)
        if stage == "stack":
            # Use our own completion as the actual input for the next subject.
            next_logits, _, next_bg = model(pred_bg.detach())
            valid = known[:,None,None,None]
            next_prob = next_logits.sigmoid()
            lower_bce = F.binary_cross_entropy_with_logits(next_logits,lower,reduction="none")
            lower_dice = 1 - (2*(next_prob*lower*valid).sum()+1)/(((next_prob+lower)*valid).sum()+1)
            loss += .8 * ((lower_bce*valid).mean() + lower_dice)
            loss += .3 * weighted_error(next_bg,base_bg,lower*valid)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2)
        opt.step()
        if (step+1)%25 == 0:
            print(f"step {step+1}/{steps} loss {loss.item():.4f}",flush=True)
        if (step+1)%100 == 0 or step+1 == steps:
            result = measure(model,validation,device,2**30,40)
            score = result["alpha_iou"]
            if stage == "stack":
                result["lower_iou"] = lower_score(model,validation,device)
                score = (score + result["lower_iou"])/2
            print("validation",step+1,result,flush=True)
            history["validation"].append({"step":step+1,**result})
            if score > best:
                best = score
                history["selected_step"] = step + 1
                atomic_weights(model,output/"model.safetensors")
            torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step+1,
                            best=best,config=config,history=history,
                            best_model=load_file(str(output/"model.safetensors"))),output/"resume.tmp")
            os.replace(output/"resume.tmp",resume)
            metrics_path.write_text(json.dumps(history,indent=2))
            if commit:
                commit()
    model.load_state_dict(load_file(str(output/"model.safetensors")))
    history["held_out"] = measure(model,validation,device,2**31,128)
    metrics_path.write_text(json.dumps(history,indent=2))
    if commit:
        commit()
    return history


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data",required=True)
    p.add_argument("--output",required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--base")
    source.add_argument("--initial")
    p.add_argument("--steps",type=int,default=600)
    p.add_argument("--size",type=int,default=112)
    p.add_argument("--batch-size",type=int,default=6)
    p.add_argument("--device",default="cpu")
    p.add_argument("--stage",choices=["initial","boundary","stack"],default="stack")
    train(**vars(p.parse_args()))
