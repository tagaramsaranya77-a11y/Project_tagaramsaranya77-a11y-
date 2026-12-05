"""utils.py - data loading, text processing, feature caching and torch datasets."""
import os
import random
import re
from collections import Counter

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

PAD, SOS, EOS, UNK = "<pad>", "<sos>", "<eos>", "<unk>"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------
# Loading StoryReasoning
# --------------------------------------------------------------------------
_FRAME_RE = re.compile(r"<gdi\s+image(\d+)>(.*?)</gdi>", re.S)
_TAG_RE = re.compile(r"</?gd[oal]\b[^>]*>")  # grounding tags: <gdo ..> <gda ..> <gdl ..> and closers


def split_frames(story_text, n_frames):
    """Return one clean description per frame (frames numbered 1..n_frames)."""
    found = {int(i): body for i, body in _FRAME_RE.findall(story_text)}
    texts = []
    for k in range(1, n_frames + 1):
        body = _TAG_RE.sub("", found.get(k, ""))
        texts.append(re.sub(r"\s+", " ", body).strip())
    return texts


def load_stories(cfg):
    """Stream the dataset, keep valid stories in the frame range, return plain python dicts.

    Each story: {"id", "images": [PIL 224x224 RGB], "texts": [str per frame]}
    """
    from datasets import load_dataset

    d, size = cfg["data"], cfg["image"]["size"]
    streaming = d.get("streaming", True)
    ds = load_dataset(d["dataset_name"], split="train", streaming=streaming)
    if streaming:
        ds = ds.shuffle(seed=d["seed"], buffer_size=d.get("shuffle_buffer", 300))
    else:
        ds = ds.shuffle(seed=d["seed"])

    stories = []
    for ex in ds:
        n = ex["frame_count"]
        if not (d["min_frames"] <= n <= d["max_frames"]):
            continue
        texts = split_frames(ex["story"], n)
        if len(ex["images"]) != n or any(len(t.split()) < 3 for t in texts):
            continue  # skip stories with missing images / empty frame text
        imgs = [im.convert("RGB").resize((size, size)) for im in ex["images"]]
        stories.append({"id": ex["story_id"], "images": imgs, "texts": texts})
        if len(stories) >= d["target_samples"]:
            break
    return stories


def split_stories(stories, train_ratio, val_ratio, seed):
    """Split by STORY (never by prefix) so no story leaks across partitions."""
    order = list(range(len(stories)))
    random.Random(seed).shuffle(order)
    n_tr = int(len(order) * train_ratio)
    n_va = int(len(order) * val_ratio)
    pick = lambda ids: [stories[i] for i in ids]
    return pick(order[:n_tr]), pick(order[n_tr:n_tr + n_va]), pick(order[n_tr + n_va:])


# --------------------------------------------------------------------------
# Text -> ids
# --------------------------------------------------------------------------
_TOK_RE = re.compile(r"[a-z0-9']+|[.,!?;:]")


def tokenize(text):
    return _TOK_RE.findall(text.lower())


def build_vocab(texts, min_freq=2):
    counts = Counter(tok for t in texts for tok in tokenize(t))
    vocab = {PAD: 0, SOS: 1, EOS: 2, UNK: 3}
    for w, c in counts.most_common():
        if c >= min_freq:
            vocab[w] = len(vocab)
    return vocab


def encode(text, vocab, max_len):
    """-> (ids padded to max_len, true length incl. <sos>/<eos>)."""
    ids = [vocab.get(t, vocab[UNK]) for t in tokenize(text)][: max_len - 2]
    ids = [vocab[SOS]] + ids + [vocab[EOS]]
    n = len(ids)
    return ids + [vocab[PAD]] * (max_len - n), n


# --------------------------------------------------------------------------
# Frozen ResNet18 features (computed ONCE, cached)
# --------------------------------------------------------------------------
@torch.no_grad()
def get_grid_features(stories, cache_path, device):
    """ResNet18 layer4 grid for every frame -> dict story_id -> (F, 49, 512) float16."""
    ids = [s["id"] for s in stories]
    if os.path.exists(cache_path):
        cached = torch.load(cache_path)
        if all(i in cached for i in ids):
            return {i: cached[i] for i in ids}

    from torchvision import models, transforms

    net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    body = torch.nn.Sequential(*list(net.children())[:-2]).to(device).eval()  # drop avgpool + fc
    prep = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    feats = {}
    for s in stories:
        x = torch.stack([prep(im) for im in s["images"]]).to(device)
        f = body(x)  # (F, 512, 7, 7)
        feats[s["id"]] = f.flatten(2).transpose(1, 2).half().cpu()  # (F, 49, 512)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    torch.save(feats, cache_path)
    return feats


def build_records(stories, grids, vocab, max_len):
    recs = []
    for s in stories:
        enc = [encode(t, vocab, max_len) for t in s["texts"]]
        grid = grids[s["id"]]
        recs.append({
            "id": s["id"],
            "n": len(s["texts"]),
            "grid": grid,                       # (F, 49, 512) fp16
            "pooled": grid.float().mean(1),     # (F, 512)  == ResNet avgpool output
            "tok": torch.tensor([e[0] for e in enc], dtype=torch.long),
            "tlen": torch.tensor([e[1] for e in enc], dtype=torch.long),
        })
    return recs


def feature_stats(train_records):
    """Mean/std of pooled features over TRAIN frames; used to standardise image targets."""
    allp = torch.cat([r["pooled"] for r in train_records], 0)
    return allp.mean(0), allp.std(0).clamp(min=1e-2)


# --------------------------------------------------------------------------
# Prefix dataset: first k frames -> predict frame k+1
# --------------------------------------------------------------------------
class PrefixDataset(Dataset):
    def __init__(self, records):
        self.records = records
        self.index = [(s, k) for s, r in enumerate(records) for k in range(1, r["n"])]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        s, k = self.index[i]
        r = self.records[s]
        return {
            "grid": r["grid"][:k], "pooled": r["pooled"][:k],
            "tok": r["tok"][:k], "tlen": r["tlen"][:k],
            "tgt_tok": r["tok"][k], "tgt_pooled": r["pooled"][k],
            "story": s, "step": k,
        }


def collate_prefix(batch):
    B = len(batch)
    K = max(b["step"] for b in batch)
    R, C = batch[0]["grid"].shape[1:]
    L = batch[0]["tok"].shape[1]
    grid = torch.zeros(B, K, R, C, dtype=torch.float16)
    pooled = torch.zeros(B, K, C)
    tok = torch.zeros(B, K, L, dtype=torch.long)
    tlen = torch.ones(B, K, dtype=torch.long)       # >=1 so packing never sees length 0
    mask = torch.zeros(B, K, dtype=torch.bool)      # True = real frame
    for i, b in enumerate(batch):
        k = b["step"]
        grid[i, :k], pooled[i, :k] = b["grid"], b["pooled"]
        tok[i, :k], tlen[i, :k], mask[i, :k] = b["tok"], b["tlen"], True
    return {
        "grid": grid, "pooled": pooled, "tok": tok, "tlen": tlen, "mask": mask,
        "tgt_tok": torch.stack([b["tgt_tok"] for b in batch]),
        "tgt_pooled": torch.stack([b["tgt_pooled"] for b in batch]),
        "story": torch.tensor([b["story"] for b in batch]),
        "step": torch.tensor([b["step"] for b in batch]),
    }


def make_loader(records, batch_size, shuffle, seed=0, drop_last=False):
    g = torch.Generator().manual_seed(seed)
    return DataLoader(PrefixDataset(records), batch_size=batch_size, shuffle=shuffle,
                      drop_last=drop_last, collate_fn=collate_prefix, generator=g)


def to_device(batch, device):
    out = {k: v.to(device) for k, v in batch.items()}
    out["grid"] = out["grid"].float()
    return out
