import time
from torch.utils.data import DataLoader
from transformers import AutoProcessor
from pathotrain.dataloader.caption import CaptionDataset
from pathotrain.pathoclip.data import CaptionCollator
from pathotrain.pathoclip.models import CLIPS

if __name__ == "__main__":
    import multiprocessing as mp, sys
    if sys.argv[1:] == ["preload"]:
        mp.set_forkserver_preload(["pathotrain.pathoclip.data", "transformers.models.siglip.image_processing_siglip", "transformers.models.gemma.tokenization_gemma", "transformers.models.siglip.processing_siglip", "tokenizers", "torchvision.transforms.v2"])
    c = CLIPS["siglip2-base-224"]
    proc = AutoProcessor.from_pretrained(c.repo, revision=c.revision)
    data = CaptionDataset("/home/kevinteng/Desktop/dataset/arch/train.jsonl")
    for ctx in ("forkserver", "forkserver"):
        t = time.perf_counter()
        loader = DataLoader(data, batch_size=64, shuffle=True, num_workers=8,
                            multiprocessing_context=ctx, collate_fn=CaptionCollator(proc))
        next(iter(loader))
        print(f"{ctx}: first batch after {time.perf_counter() - t:.1f} s")
