"""Build the lymphocyte detection dataset: per split, symlinks to the slides and their
cell annotations converted to GeoJSON. Nothing is moved or copied.

TCGA slides keep the train/val split of the segmentation dataset; the other slides
with lymphocyte annotations are split 80/20 here. Slides whose annotations have ROIs
but no lymphocytes are left out (no tile would have an object).
"""

import random
from pathlib import Path

from patchology.utilities.xml_to_geojson import convert

tiger = Path("/home/kevinteng/Desktop/dataset/tiger-training")
xml_dir = tiger / "wsirois/wsi-level-annotations/annotations-tissue-cells-xmls"
other_slides = tiger / "wsirois/wsi-level-annotations/images"
segmentation = tiger / "pathotrain_TIGER"
output_dir = tiger / "pathotrain_TIGER_cells"
cell_class = "lymphocytes and plasma cells"

train_split = 0.8
seed = 42


def main():
    all_xmls = {p.stem: p for p in xml_dir.glob("*.xml")}
    xmls = {
        k: p
        for k, p in all_xmls.items()
        if f'PartOfGroup="{cell_class}"' in p.read_text()
    }
    print(f"{len(all_xmls) - len(xmls)} cell annotations have no {cell_class}, skipped")
    splits = {
        name: sorted(
            p for p in (segmentation / name / "slides").glob("*.tif") if p.stem in xmls
        )
        for name in ("train", "val")
    }
    others = sorted(p for p in other_slides.glob("*.tif") if p.stem in xmls)
    random.Random(seed).shuffle(others)
    n_train = int(len(others) * train_split)
    splits["train"] += others[:n_train]
    splits["val"] += others[n_train:]
    assert not {p.stem for p in splits["train"]} & {p.stem for p in splits["val"]}

    for name, slides in splits.items():
        slide_dir = output_dir / name / "slides"
        ann_dir = output_dir / name / "annotations"
        slide_dir.mkdir(parents=True, exist_ok=True)
        for slide in slides:
            link = slide_dir / slide.name
            if not link.exists():
                link.symlink_to(slide)
            convert(xmls[slide.stem], ann_dir)
        print(f"{name}: {len(slides)} slides")
    unused = len(xmls) - sum(len(s) for s in splits.values())
    print(f"{unused} cell annotations have no slide on disk")


if __name__ == "__main__":
    main()
