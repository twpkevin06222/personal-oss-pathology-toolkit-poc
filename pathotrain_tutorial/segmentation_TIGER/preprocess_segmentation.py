import random
import shutil
from pathlib import Path

from patchology.utilities.xml_to_geojson import convert

wsi_dir = Path(
    "/home/kevinteng/Desktop/dataset/tiger-training/wsirois/wsi-level-annotations/images"
)
wsa_dir = Path(
    "/home/kevinteng/Desktop/dataset/tiger-training/wsirois/wsi-level-annotations/annotations-tissue-bcss-xmls"
)
output_dir = Path("/home/kevinteng/Desktop/dataset/tiger-training/pathotrain_TIGER/")

train_split = 0.8
seed = 42


def main():
    slides = {p.stem: p for p in wsi_dir.glob("*.tif")}
    xmls = {p.stem: p for p in wsa_dir.glob("*.xml")}
    # Only slides that have an annotation (and vice versa) are usable.
    stems = sorted(slides.keys() & xmls.keys())
    print(f"{len(slides)} slides, {len(xmls)} annotations, {len(stems)} paired")

    random.Random(seed).shuffle(stems)
    n_train = int(len(stems) * train_split)
    splits = {"train": stems[:n_train], "test": stems[n_train:]}
    assert not set(splits["train"]) & set(splits["test"])

    for name, split in splits.items():
        slide_dir = output_dir / name / "slides"
        ann_dir = output_dir / name / "annotations"
        slide_dir.mkdir(parents=True, exist_ok=True)
        for s in split:
            convert(xmls[s], ann_dir)
            shutil.move(slides[s], slide_dir / slides[s].name)
        print(f"{name}: {len(split)}")


if __name__ == "__main__":
    main()
