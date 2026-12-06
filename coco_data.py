"""Prepare image-disjoint instance cutouts and background crops from public COCO 2017 val."""
import hashlib
import io
import json
from pathlib import Path
import random
import urllib.request
from zipfile import ZipFile

import numpy as np
from PIL import Image
from pycocotools.coco import COCO


def download(url, path):
    if path.exists():
        return
    temp = path.with_suffix(".part")
    urllib.request.urlretrieve(url,temp)
    with ZipFile(temp) as archive:
        if archive.testzip() is not None:
            raise OSError(f"Invalid archive from {url}")
    temp.replace(path)


def prepare(root, ntrain=1100, nval=200):
    root = Path(root)
    root.mkdir(exist_ok=True,parents=True)
    marker = root/"ready-v1.json"
    if marker.is_file():
        return json.loads(marker.read_text())
    archives = root/"archives"
    archives.mkdir(exist_ok=True)
    origin = "https://s3.amazonaws.com/images.cocodataset.org"
    photos = archives/"val2017.zip"
    anns = archives/"annotations_trainval2017.zip"
    download(origin+"/zips/val2017.zip",photos)
    download(origin+"/annotations/annotations_trainval2017.zip",anns)
    annotation = archives/"instances_val2017.json"
    with ZipFile(anns) as archive:
        annotation.write_bytes(archive.read("annotations/instances_val2017.json"))
    coco = COCO(str(annotation))
    keys = sorted(coco.imgs, key=lambda i:hashlib.sha256(str(i).encode()).digest())
    counts = {"train":0,"val":0}
    with ZipFile(photos) as archive:
        for index,key in enumerate(keys):
            split = "val" if index%5 == 0 else "train"
            if counts[split] >= (nval if split == "val" else ntrain):
                if counts["train"] >= ntrain and counts["val"] >= nval:
                    break
                continue
            info = coco.imgs[key]
            h,w = info["height"],info["width"]
            all_anns = coco.imgToAnns[key]
            eligible = [a for a in all_anns if not a["iscrowd"] and .045*h*w < a["area"] < .8*h*w]
            if not eligible:
                continue
            rgb = Image.open(io.BytesIO(archive.read("val2017/"+info["file_name"]))).convert("RGB")
            objects = root/split/"objects"
            textures = root/split/"textures"
            objects.mkdir(parents=True,exist_ok=True)
            textures.mkdir(parents=True,exist_ok=True)
            # One dominant object per original. Keep RGB beneath transparency for original-photo supervision.
            chosen = max(eligible,key=lambda a:a["area"])
            subject = rgb.copy()
            subject.thumbnail((448,448),Image.Resampling.LANCZOS)
            matte = Image.fromarray(coco.annToMask(chosen)*255)
            subject.putalpha(matte.resize(subject.size,Image.Resampling.LANCZOS))
            subject.save(objects/f"{key}.png")
            annotated = np.zeros((h,w),dtype=bool)
            for ann in all_anns:
                annotated |= coco.annToMask(ann).astype(bool)
            rng = random.Random(key)
            side = max(1,min(w,h)//3)
            boxes = [(rng.randint(0,w-side),rng.randint(0,h-side)) for _ in range(32)]
            x,y = min(boxes,key=lambda pt:annotated[pt[1]:pt[1]+side,pt[0]:pt[0]+side].mean())
            if annotated[y:y+side,x:x+side].mean() < .02:
                rgb.crop((x,y,x+side,y+side)).save(textures/f"{key}.jpg")
            counts[split] += 1
    if counts != {"train":ntrain,"val":nval}:
        raise RuntimeError(f"Too few usable source images: {counts}")
    marker.write_text(json.dumps(counts))
    return counts
