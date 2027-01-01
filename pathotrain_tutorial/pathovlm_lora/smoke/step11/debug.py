import sys, yaml, torch
from pathotrain.pathovlm import stages, train
orig = stages.QwenDistillationTrainer._get_last_hidden_state
def spy(self, model, input_ids, attention_mask, logits_to_keep, **mm):
    g = mm.get("image_grid_thw"); t = mm.get("mm_token_type_ids")
    print("ids", tuple(input_ids.shape), "mask sums", attention_mask.sum(1).tolist(),
          "mm", None if t is None else (tuple(t.shape), (t == 1).sum(1).tolist()),
          "grid tokens", None if g is None else (g.prod(1) // 4).tolist(),
          "pixel rows", tuple(mm["pixel_values"].shape) if "pixel_values" in mm else None, flush=True)
    import itertools
    for b in range(input_ids.shape[0]):
        m = attention_mask[b].bool()
        groups = [(k, len(list(g))) for k, g in itertools.groupby(t[b][m].tolist())]
        lead = int((~m).cumsum(0).eq(torch.arange(1, m.numel() + 1, device=m.device)).sum())
        print("row", b, "groups", groups, "left pad", lead, "mask zeros total", int((~m).sum()), flush=True)
    return orig(self, model, input_ids, attention_mask, logits_to_keep, **mm)
stages.QwenDistillationTrainer._get_last_hidden_state = spy
cfg = yaml.safe_load(open("distill.yaml"))
cfg["output_dir"] += "_debug"; cfg["name"] += "_debug"
cfg["stage"]["teacher"] = cfg["stage"]["parent"]
cfg["stage"]["args"]["max_steps"] = 2
cfg["eval"]["max_samples"] = 16
train.train(cfg)
