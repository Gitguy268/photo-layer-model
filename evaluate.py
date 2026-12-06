"""Measure exported layer geometry and reconstruction on a source-disjoint test set."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch
from safetensors.torch import load_file

from model import LayerModel
from separate import separate, export


def two_subject_scene(objects, textures, seed):
    rng = np.random.default_rng(seed)
    size = (288,224)
    background = ImageOps.fit(Image.open(textures[seed%len(textures)]).convert("RGBA"),size)
    subjects = []
    left_first = rng.random() < .5
    for i, index in enumerate(rng.choice(len(objects),size=2,replace=False)):
        with Image.open(objects[index]) as img:
            subject = img.crop(img.getchannel("A").getbbox())
        subject.thumbnail((int(rng.uniform(138,180)),int(rng.uniform(145,188))))
        cx = size[0]*(.37 if (i == 0) == left_first else .63)
        layer = Image.new("RGBA",size)
        layer.paste(subject,(int(cx-subject.width/2),int(rng.uniform(90,125)-subject.height/2)))
        subjects.append(layer)
    composite = Image.alpha_composite(Image.alpha_composite(background,subjects[0]),subjects[1])
    return composite.convert("RGB"),subjects


def iou(a,b):
    return float((a&b).sum()/max(1,(a|b).sum()))


def mask(layer):
    return np.asarray(layer.getchannel("A")) >= 128


def center(size):
    w,h = size
    y,x = np.ogrid[-1:1:complex(h),-1:1:complex(w)]
    return x*x+y*y < .49


def border_contrast(image):
    array = np.asarray(image).astype(float)
    border = np.concatenate([array[0],array[-1],array[:,0],array[:,-1]])
    distance = np.linalg.norm(array-np.median(border,axis=0),axis=-1)
    return distance > np.percentile(distance,60)


def summarize(rows):
    return {key:float(np.mean([row[key] for row in rows])) for key in rows[0]}


def evaluate(weights, data, size, demo=None):
    torch.set_num_threads(4)
    model = LayerModel().eval()
    model.load_state_dict(load_file(str(weights)))
    root = Path(data)/"test"
    objects = sorted((root/"objects").glob("*.png"))
    textures = sorted((root/"textures").glob("*.jpg"))
    if len(objects) < 2 or not textures:
        raise ValueError("Prepare the separate test assets with stock_data.py")
    photos = []
    for path in objects:
        original = Image.open(path)
        # PNG stores the complete stock RGB under the hand-marked alpha.
        rgb = original.convert("RGB")
        layers = separate(model,rgb,1,size)
        truth = mask(original)
        pred = mask(layers[-1]) if len(layers)>1 else np.zeros_like(truth)
        photos.append(dict(subject=path.stem,alpha_iou=iou(pred,truth),
                           centered_disk_iou=iou(center(rgb.size),truth),
                           border_contrast_iou=iou(border_contrast(rgb),truth)))
    stacks = []
    for seed in range(64):
        image, truths = two_subject_scene(objects,textures,seed)
        layers = separate(model,image,2,size)
        empty = np.zeros_like(mask(truths[0]))
        pred = [mask(layer) for layer in layers[1:]]
        front = pred[-1] if pred else empty
        lower = pred[0] if len(pred)==2 else empty
        merged = layers[0]
        for layer in layers[1:]:
            merged = Image.alpha_composite(merged,layer)
        error = np.abs(np.asarray(merged.convert("RGB"),dtype=float)-np.asarray(image)).mean()/255
        stacks.append(dict(front_iou=iou(front,mask(truths[1])),
                           lower_iou=iou(lower,mask(truths[0])),
                           union_iou=iou(lower|front,mask(truths[0])|mask(truths[1])),
                           two_subjects_exported=int(len(pred)==2),recompose_mae=error))
        if demo and seed==0:
            export(layers,demo)
            image.save(Path(demo)/"input.png")
    return dict(photo_count=len(photos),photos=photos,
                photo_means=summarize([{k:v for k,v in x.items() if k!="subject"} for x in photos]),
                two_subject_count=len(stacks),two_subject_means=summarize(stacks))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--size",type=int,required=True)
    p.add_argument("--demo",type=Path)
    p.add_argument("--output",type=Path,required=True)
    args = vars(p.parse_args())
    dest = args.pop("output")
    result = evaluate(**args)
    dest.write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!="photos"},indent=2))
