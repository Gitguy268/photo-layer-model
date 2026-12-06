"""Build a local-only photo experiment from macOS stock account pictures."""
from pathlib import Path
import argparse
import subprocess
import numpy as np

from PIL import Image, ImageDraw

# Rough silhouettes in a 0..100 coordinate system. Different subjects are held out.
ELLIPSES = {
    "Medal": (0,0,100,100),
    "8ball": (0, 0, 100, 100), "Baseball": (-1, -1, 101, 101),
    "Basketball": (0, -1, 100, 101), "Earth": (0, 0, 100, 100),
    "Golf": (0, -1, 100, 101), "Soccer": (0, 0, 100, 100),
    "Target": (-1, -1, 101, 101), "Tennis": (0, 0, 100, 100),
    "Yin-Yang": (0, 0, 100, 100), "Sandollar": (10, 12, 88, 88),
}
POLYGONS = {
    "Hockey": [(5,0),(13,0),(23,33),(29,45),(36,51),(45,54),(61,52),(85,45),(90,46),(91,51),(90,70),(88,77),(80,80),(63,81),(50,79),(37,76),(29,71),(24,63),(20,51)],
    "Yellow Daisy": [(0,48),(10,44),(25,41),(7,30),(8,27),(17,26),(31,31),(25,17),(25,9),(28,8),(40,22),(40,12),(44,4),(51,0),(56,7),(58,24),(69,10),(73,8),(72,20),(66,33),(82,21),(90,18),(92,20),(87,29),(74,41),(89,39),(95,40),(92,46),(81,51),(92,57),(96,63),(89,66),(76,65),(85,79),(86,87),(80,86),(65,75),(65,89),(62,96),(55,92),(51,80),(45,96),(40,99),(38,94),(38,77),(29,84),(22,86),(23,79),(32,64),(15,71),(7,71),(12,64),(28,54),(9,55),(2,53)],
    "Eagle": [(0,100),(0,86),(11,83),(17,77),(21,66),(32,64),(35,46),(26,48),(20,57),(15,49),(14,39),(19,31),(23,19),(38,9),(53,7),(64,12),(73,24),(79,45),(86,74),(91,90),(100,94),(100,100)],
    "Parrot": [(0,23),(17,17),(39,10),(56,11),(74,16),(83,23),(85,31),(81,39),(86,47),(86,66),(81,79),(69,93),(70,86),(60,86),(56,92),(57,100),(0,100)],
    "Penguin": [(18,25),(35,23),(44,20),(55,20),(64,23),(66,28),(67,38),(72,45),(77,60),(83,75),(93,100),(32,100),(34,80),(36,62),(42,49),(48,42),(42,37),(31,31),(15,29)],
    "Zebra": [(0,38),(15,27),(29,19),(45,10),(55,7),(62,9),(57,19),(64,10),(68,11),(66,24),(76,40),(82,55),(85,67),(80,76),(73,78),(58,74),(45,65),(32,89),(29,100),(0,100)],
    "Football": [(13,82),(13,72),(19,55),(29,41),(46,28),(65,20),(85,18),(87,26),(83,45),(71,61),(56,73),(35,81),(19,84)],
    "Fortune Cookie": [(12,30),(25,33),(40,42),(49,54),(47,35),(44,20),(44,12),(55,12),(69,21),(80,36),(87,53),(86,71),(76,85),(58,91),(40,91),(27,81),(18,65),(13,47)],
    "Gingerbread Man": [(38,6),(48,5),(56,10),(58,20),(74,24),(81,30),(79,38),(67,43),(70,53),(86,70),(89,79),(83,86),(77,88),(69,85),(52,74),(45,88),(37,94),(26,92),(22,88),(25,64),(26,52),(18,56),(13,51),(14,44),(23,31),(30,28),(26,21),(28,12)],
    "Dandelion": [(47,4),(67,9),(80,20),(90,38),(92,53),(83,70),(69,80),(54,84),(54,100),(46,100),(47,84),(30,79),(16,69),(7,53),(8,36),(17,21),(31,10)],
    "Lotus": [(1,63),(15,67),(7,47),(12,44),(26,50),(20,33),(30,31),(36,37),(39,27),(50,34),(59,24),(64,31),(72,28),(72,37),(87,30),(86,46),(96,40),(88,56),(79,70),(63,82),(53,87),(49,99),(44,99),(42,87),(26,81),(14,74)],
    "Poppy": [(0,49),(13,39),(25,36),(24,25),(37,19),(48,20),(54,13),(65,15),(72,18),(75,15),(82,18),(85,33),(84,47),(79,61),(77,74),(72,86),(79,100),(74,100),(66,89),(55,87),(39,75),(26,66),(12,61)],
}
TEST = {"Medal","Hockey","Smack","Flower","Yellow Daisy","Guitar","Bowling"}
COLOR_MASKS = {"Smack","Flower"}
HOLDOUT = {"Soccer", "Parrot", "Poppy", "Sandollar", "Gingerbread Man"}
TEXTURES = {"Guitar","Bowling","Zen","Cactus","Chalk","Lightning","Leaf","Piano","Dahlia","Whiterose","Snowflake","Nest","Red Rose","Violin","Owl","Drum","Sunflower","Turntable"}


def prepare(destination):
    for source in sorted(Path("/Library/User Pictures").glob("*/*.heic")):
        name = source.stem
        if name not in ELLIPSES and name not in POLYGONS and name not in TEXTURES and name not in COLOR_MASKS:
            continue
        split = "val" if name in HOLDOUT or name in {"Owl","Snowflake","Piano","Violin"} else "train"
        if name in TEST:
            split = "test"
        folder = destination / split / ("textures" if name in TEXTURES else "objects")
        folder.mkdir(parents=True, exist_ok=True)
        import io
        encoded = subprocess.check_output(["magick", str(source), "-resize", "320x320", "png:-"])
        image = Image.open(io.BytesIO(encoded)).convert("RGB")
        if name in TEXTURES:
            image.save(folder / (name + ".jpg"), quality=95)
            continue
        mask = Image.new("L", (400, 400))
        draw = ImageDraw.Draw(mask)
        if name in COLOR_MASKS:
            pixels = np.array(image).astype(float)
            strength = pixels.max(2)-pixels.min(2) if name == "Smack" else 255-pixels.min(2)
            mask = Image.fromarray(np.uint8(255*np.clip((strength-8)/28,0,1)))
        elif name in ELLIPSES:
            draw.ellipse([4*x for x in ELLIPSES[name]], fill=255)
        else:
            draw.polygon([(4*x,4*y) for x,y in POLYGONS[name]], fill=255)
        image.putalpha(mask.resize(image.size, Image.Resampling.LANCZOS))
        image.save(folder / (name + ".png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    prepare(parser.parse_args().destination)
