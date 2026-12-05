"""explain.py - explainability and qualitative tools.

1. history_attention   : which earlier frames does the additive attention rely on?
2. uniform_attention_check : does the learned attention matter? (replace it with uniform weights)
3. region_attention    : which image regions does each word attend to (cross-attention model only)?
4. show_generations / retrieval_examples : qualitative inspection.
"""
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from train import compute_losses, collect_embeddings, ids_to_words
from utils import EOS, PAD, SOS, collate_prefix, to_device

STOP = {"the", "and", "with", "that", "this", "their", "there", "while", "from", "into",
        "were", "was", "his", "her", "its", "they", "them", "which", "about", "over"}


# ---- 1. attention over history frames -----------------------------------
@torch.no_grad()
def history_attention(model, loader, device):
    """Mean additive-attention weight by distance to the prediction point (1 = most recent frame)."""
    model.eval()
    by_len = {}
    for batch in loader:
        b = to_device(batch, device)
        w = model(b)["attn_hist"].cpu()
        ks = b["mask"].sum(1).cpu()
        for i in range(len(w)):
            k = int(ks[i])
            by_len.setdefault(k, []).append(w[i, :k].flip(0))  # flip: index 0 = most recent
    return {k: torch.stack(v).mean(0).numpy() for k, v in sorted(by_len.items())}


def plot_history_attention(avg, path=None, title="Attention over history frames"):
    Kmax = max(avg)
    grid = np.full((len(avg), Kmax), np.nan)
    for r, (k, w) in enumerate(avg.items()):
        grid[r, :k] = w
    fig, ax = plt.subplots(figsize=(1 + 0.8 * Kmax, 1 + 0.6 * len(avg)))
    im = ax.imshow(grid, cmap="viridis", aspect="auto")
    for r in range(grid.shape[0]):
        for c in range(Kmax):
            if not np.isnan(grid[r, c]):
                ax.text(c, r, f"{grid[r, c]:.2f}", ha="center", va="center", color="w", fontsize=8)
    ax.set_xticks(range(Kmax)); ax.set_xticklabels(range(1, Kmax + 1))
    ax.set_yticks(range(len(avg))); ax.set_yticklabels([f"K={k}" for k in avg])
    ax.set_xlabel("distance from prediction point (1 = last seen frame)")
    ax.set_ylabel("number of history frames")
    ax.set_title(title + "\n(uniform would be 1/K per cell)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    plt.show()


# ---- 2. is the attention actually used? ---------------------------------
@torch.no_grad()
def uniform_attention_check(model, loader, device, pad_idx, loss_cfg):
    model.eval()
    res = {}
    for label, uniform in [("learned", False), ("uniform", True)]:
        t, c, n = 0.0, 0.0, 0
        for batch in loader:
            b = to_device(batch, device)
            l = compute_losses(model(b, uniform_hist=uniform), b, pad_idx, loss_cfg, False)
            t, c, n = t + l["text"].item(), c + l["cos"].item(), n + 1
        res[label] = {"text_loss": t / n, "cos_loss": c / n}
    return res


# ---- 3. word -> image-region attention (cross-attention variant) --------
@torch.no_grad()
def region_attention(model, dataset, idx, device, vocab, n_words=4):
    """Return (words, maps[n_words,7,7], mean_map) for the last input frame of prefix `idx`."""
    model.eval()
    b = to_device(collate_prefix([dataset[idx]]), device)
    out = model(b, return_attn=True)
    if "t2i" not in out:
        raise ValueError("This model has no cross-attention (use a cross_attn variant).")
    f = int(b["mask"].sum()) - 1
    att = out["t2i"][0, f].cpu()              # (L, 49)
    length = int(b["tlen"][0, f])
    inv = {v: k for k, v in vocab.items()}
    cand = []
    for pos in range(1, length - 1):          # skip <sos>/<eos>
        w = inv[int(b["tok"][0, f, pos])]
        if len(w) >= 5 and w.isalpha() and w not in STOP:
            cand.append((float(att[pos].max()), pos, w))
    cand = sorted(cand, reverse=True)[:n_words]
    words = [c[2] for c in cand]
    maps = np.stack([att[c[1]].reshape(7, 7).numpy() for c in cand]) if cand else np.zeros((0, 7, 7))
    mean_map = att[1:length - 1].mean(0).reshape(7, 7).numpy()
    return words, maps, mean_map, f


def _overlay(ax, img, amap, title):
    m = amap - amap.min()
    m = m / (m.max() + 1e-8)
    m = np.array(Image.fromarray((m * 255).astype(np.uint8)).resize(img.size, Image.BILINEAR)) / 255.0
    ax.imshow(img)
    ax.imshow(m, cmap="jet", alpha=0.45)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def plot_region_attention(model, dataset, stories, idx, device, vocab, path=None):
    words, maps, mean_map, f = region_attention(model, dataset, idx, device, vocab)
    s, k = dataset.index[idx]
    img = stories[s]["images"][f]
    fig, axes = plt.subplots(1, 2 + len(words), figsize=(3 * (2 + len(words)), 3.2))
    axes[0].imshow(img); axes[0].set_title("input frame", fontsize=9); axes[0].axis("off")
    _overlay(axes[1], img, mean_map, "all words (mean)")
    for ax, w, m in zip(axes[2:], words, maps):
        _overlay(ax, img, m, f'"{w}"')
    fig.suptitle(f"Word -> region cross-attention (story idx {s}, frame {f + 1})")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    plt.show()


# ---- 4. qualitative -------------------------------------------------------
@torch.no_grad()
def show_generations(model, dataset, stories, idxs, device, vocab, max_len=64):
    model.eval()
    inv = {v: k for k, v in vocab.items()}
    for i in idxs:
        b = to_device(collate_prefix([dataset[i]]), device)
        gen = model.generate(b, vocab[SOS], vocab[EOS], max_len)[0]
        s, k = dataset.index[i]
        print(f"--- story {stories[s]['id']}, predicting frame {k + 1} of {len(stories[s]['texts'])}")
        print("LAST INPUT :", stories[s]["texts"][k - 1][:200])
        print("REFERENCE  :", stories[s]["texts"][k][:200])
        print("GENERATED  :", " ".join(ids_to_words(gen, inv, vocab[EOS], vocab[PAD])))


def retrieval_examples(model, loader, dataset, stories, idxs, device, path=None, top=3):
    """For each chosen prefix show: last input | true next frame | top-k retrieved next frames."""
    P, T = collect_embeddings(model, loader, device)
    sim = torch.nn.functional.normalize(P, dim=-1) @ torch.nn.functional.normalize(T, dim=-1).T
    fig, axes = plt.subplots(len(idxs), 2 + top, figsize=(3 * (2 + top), 3 * len(idxs)), squeeze=False)
    for r, i in enumerate(idxs):
        s, k = dataset.index[i]
        axes[r][0].imshow(stories[s]["images"][k - 1]); axes[r][0].set_title("last input", fontsize=9)
        axes[r][1].imshow(stories[s]["images"][k]); axes[r][1].set_title("TRUE next", fontsize=9)
        for c, j in enumerate(sim[i].topk(top).indices.tolist()):
            sj, kj = dataset.index[j]
            axes[r][2 + c].imshow(stories[sj]["images"][kj])
            axes[r][2 + c].set_title(f"retrieved #{c + 1}" + (" (correct)" if j == i else ""), fontsize=9)
        for ax in axes[r]:
            ax.axis("off")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    plt.show()
