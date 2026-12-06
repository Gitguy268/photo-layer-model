"""Small independent foreground check on example photos bundled with darktable."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch

from model import LayerModel, load_checkpoint
from separate import separate
from evaluate import center, border_contrast, iou, mask, summarize

# Points marked on a 300 x 200 view of each source, before cropping its credit strip.
OUTLINES = {
    "pixmaps/splashscreen-01.jpg": [(87,78),(92,67),(104,59),(121,54),(147,52),(173,56),(184,59),(197,60),(207,68),(211,81),(220,88),(228,94),(225,98),(210,98),(207,109),(201,121),(193,131),(181,134),(162,129),(145,126),(121,125),(104,122),(91,119),(86,112),(85,104),(93,102)],
    "pixmaps/splashscreen-02.jpg": [(2,115),(1,72),(6,60),(7,40),(10,12),(14,10),(15,39),(23,40),(32,44),(33,56),(39,58),(43,52),(47,57),(52,68),(46,78),(40,82),(41,98),(35,100),(39,121),(37,148),(38,164),(44,168),(43,172),(27,177),(23,173),(23,157),(21,145),(20,160),(20,170),(13,174),(10,168),(10,139),(12,115)],
    "pixmaps/splashscreen-03.jpg": [(0,91),(22,100),(42,99),(61,89),(72,76),(79,72),(86,42),(89,34),(93,35),(96,66),(101,58),(103,44),(115,36),(121,37),(127,65),(132,50),(145,21),(149,24),(158,39),(164,65),(168,78),(189,91),(198,91),(204,61),(210,55),(218,66),(219,87),(229,86),(233,58),(242,54),(249,31),(254,33),(262,48),(267,73),(273,85),(300,97),(300,184),(0,184)],
}


def check(weights, resources):
    torch.set_num_threads(4)
    model = LayerModel().eval()
    load_checkpoint(model,weights)
    rows = []
    for path in [*OUTLINES,"style/image-1.jpg"]:
        image = Image.open(resources/path).convert("RGB")
        if path in OUTLINES:
            outline = Image.new("L",image.size)
            ImageDraw.Draw(outline).polygon([(x*image.width/300,y*image.height/200) for x,y in OUTLINES[path]],fill=255)
            box = (0,0,image.width,round(.90*image.height))
            truth = np.asarray(outline.crop(box)) > 128
            image = image.crop(box)
        else:
            pixels = np.asarray(image).astype(float)
            truth = (pixels[:,:,1] > 45) & (pixels[:,:,1] > pixels[:,:,0]*.91) & (pixels[:,:,1] > pixels[:,:,2]*1.18)
        layers = separate(model,image,1,168)
        predicted = mask(layers[-1]) if len(layers)>1 else np.zeros_like(truth)
        rows.append(dict(file=path,model_iou=iou(predicted,truth),centered_disk_iou=iou(center(image.size),truth),
                         border_contrast_iou=iou(border_contrast(image),truth)))
    return dict(photos=rows,means=summarize([{k:v for k,v in row.items() if k!="file"} for row in rows]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--resources",type=Path,default=Path("/Applications/darktable.app/Contents/Resources/share/darktable"))
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    a.output.write_text(json.dumps(check(a.weights,a.resources),indent=2))
