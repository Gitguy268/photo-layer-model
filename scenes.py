from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch

R = Image.Resampling


@lru_cache(maxsize=64)
def load(path):
    with Image.open(path) as image:
        return image.copy()


def tensor(image):
    return torch.from_numpy(np.array(image, dtype=np.float32) / 255).permute(2, 0, 1)


class Scenes:
    def __init__(self, root, split, size):
        directory = Path(root) / split
        self.objects = sorted((directory / "objects").glob("*.png"))
        self.textures = sorted((directory / "textures").glob("*.jpg"))
        self.size = size
        if not self.objects or not self.textures:
            raise ValueError(f"Missing cutouts or backgrounds in {directory}")

    def sample(self, seed, stack=False, framing=False):
        rng = np.random.default_rng(seed)
        size = self.size
        def choose(files):
            return files[int(rng.integers(len(files)))]
        def subject():
            return load(choose(self.objects))
        empty = torch.zeros((1,size,size))
        def pack(rgb, alpha, fg, bg, known, lower, base):
            first = (rgb,alpha,fg,bg,torch.tensor(float(known)))
            return first + (lower,base) if stack else first
        obj = subject()
        if rng.random() < (.36 if framing else .18):
            # RGB channels outside the alpha retain the original camera image.
            rgb = tensor(ImageOps.fit(obj.convert("RGB"), (size,size), method=R.BILINEAR))
            alpha = tensor(ImageOps.fit(obj.getchannel("A").convert("RGB"), (size,size), method=R.BILINEAR))[:1]
            return pack(rgb,alpha,rgb,rgb,False,empty,rgb)
        photo = load(choose(self.textures)).convert("RGB")
        if rng.random() < .5:
            photo = ImageOps.mirror(photo)
        crop = rng.uniform(.35, 1)
        w, h = photo.size
        left, top = int(rng.uniform(0, w*(1-crop))), int(rng.uniform(0, h*(1-crop)))
        photo = photo.crop((left, top, left+max(1,int(w*crop)), top+max(1,int(h*crop))))
        bg = tensor(ImageOps.fit(photo,(size,size),method=R.BILINEAR))
        if rng.random() < .5:
            color = torch.tensor(rng.random((3,1,1)),dtype=bg.dtype)
            bg = bg.lerp(color, float(rng.uniform(.25,.95)))
        def place(obj, lo, hi):
            if rng.random() < .5:
                obj = ImageOps.mirror(obj)
            obj = obj.crop(obj.getchannel("A").getbbox())
            scale = size * rng.uniform(lo, hi) / max(obj.size)
            obj = obj.resize(tuple(max(1, round(d*scale)) for d in obj.size), R.BILINEAR)
            obj = obj.rotate(float(rng.uniform(-25,25)), R.BILINEAR, expand=True)
            out = Image.new("RGBA",(size,size))
            x,y = (round(rng.uniform(.27,.73)*size - d/2) for d in obj.size)
            out.paste(obj, (x,y))
            return tensor(out)
        base = bg
        lower = empty
        if rng.random() < .10:
            return pack(bg,empty,bg,bg,True,empty,bg)
        if rng.random() < .53:
            back = place(subject(),.35,.85)
            lower = back[3:]
            bg = bg.lerp(back[:3],lower)
        front = place(obj,.32,1.52 if framing else .94)
        return pack(bg.lerp(front[:3],front[3:]),front[3:],front[:3],bg,True,lower,base)
