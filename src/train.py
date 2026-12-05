"""train.py - losses, training loop, evaluation, experiment runner and statistics."""
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

from model import StoryModel
from utils import EOS, PAD, SOS, make_loader, set_seed, to_device


# --------------------------------------------------------------------------
# Losses
# --------------------------------------------------------------------------
def info_nce(pred, target, temperature):
    """Symmetric in-batch InfoNCE: the i-th prediction must match the i-th target."""
    p, t = F.normalize(pred, dim=-1), F.normalize(target, dim=-1)
    logits = p @ t.T / temperature
    labels = torch.arange(len(p), device=p.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def compute_losses(out, batch, pad_idx, lc, use_nce):
    logits = out["logits"]
    text = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                           batch["tgt_tok"][:, 1:].reshape(-1), ignore_index=pad_idx)
    cos = (1 - F.cosine_similarity(out["pred_img"], out["tgt_img"], dim=-1)).mean()
    nce = info_nce(out["pred_img"], out["tgt_img"], lc["temperature"]) if len(logits) > 1 else cos * 0
    total = text + lc["lambda_img"] * cos + (lc["lambda_nce"] * nce if use_nce else 0.0)
    # Model selection uses the SAME criterion for every variant (no NCE term),
    # so variants trained with/without the contrastive loss are comparable.
    select = text + lc["lambda_img"] * cos
    return {"total": total, "text": text, "cos": cos, "nce": nce, "select": select}


def run_epoch(model, loader, device, pad_idx, lc, use_nce, optimizer=None, grad_clip=1.0):
    train = optimizer is not None
    model.train(train)
    sums, n = {}, 0
    with torch.set_grad_enabled(train):
        for batch in loader:
            batch = to_device(batch, device)
            losses = compute_losses(model(batch), batch, pad_idx, lc, use_nce)
            if train:
                optimizer.zero_grad()
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + v.item()
            n += 1
    return {k: v / n for k, v in sums.items()}


def fit(model, train_loader, val_loader, device, pad_idx, cfg, use_nce, ckpt_path):
    t, lc = cfg["training"], cfg["loss"]
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    best, bad, history = float("inf"), 0, []
    for ep in range(1, t["epochs"] + 1):
        tr = run_epoch(model, train_loader, device, pad_idx, lc, use_nce, opt, t["grad_clip"])
        va = run_epoch(model, val_loader, device, pad_idx, lc, use_nce)
        history.append({"epoch": ep, "train": tr, "val": va})
        print(f"  ep{ep:02d} train text={tr['text']:.3f} cos={tr['cos']:.3f} | "
              f"val text={va['text']:.3f} cos={va['cos']:.3f} nce={va['nce']:.3f}")
        if va["select"] < best - 1e-4:
            best, bad = va["select"], 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            bad += 1
            if bad >= t["patience"]:
                print(f"  early stop (best val select={best:.4f})")
                break
    model.load_state_dict(torch.load(ckpt_path, map_location=device))  # restore BEST weights
    return history


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def ids_to_words(ids, inv, eos_idx, pad_idx):
    words = []
    for i in ids:
        i = int(i)
        if i in (eos_idx, pad_idx):
            break
        words.append(inv.get(i, "<unk>"))
    return words


@torch.no_grad()
def collect_embeddings(model, loader, device):
    model.eval()
    P, T = [], []
    for batch in loader:
        out = model(to_device(batch, device))
        P.append(out["pred_img"].cpu())
        T.append(out["tgt_img"].cpu())
    return torch.cat(P), torch.cat(T)


@torch.no_grad()
def evaluate(model, loader, device, vocab, max_len):
    """Returns (summary metrics, per-sample arrays). Loader must not shuffle."""
    model.eval()
    pad, sos, eos = vocab[PAD], vocab[SOS], vocab[EOS]
    inv = {v: k for k, v in vocab.items()}
    smooth = SmoothingFunction().method1
    rows = {"bleu": [], "nll": [], "ntok": [], "story": []}
    preds, tgts = [], []
    for batch in loader:
        b = to_device(batch, device)
        out = model(b)
        target = b["tgt_tok"][:, 1:]
        ce = F.cross_entropy(out["logits"].transpose(1, 2), target, ignore_index=pad, reduction="none")
        rows["nll"] += ce.sum(1).tolist()
        rows["ntok"] += (target != pad).sum(1).tolist()
        rows["story"] += b["story"].tolist()
        gen = model.generate(b, sos, eos, max_len)
        for i in range(gen.size(0)):
            hyp = ids_to_words(gen[i], inv, eos, pad) or ["<empty>"]
            ref = ids_to_words(target[i], inv, eos, pad)
            rows["bleu"].append(sentence_bleu([ref], hyp, smoothing_function=smooth))
        preds.append(out["pred_img"].cpu())
        tgts.append(out["tgt_img"].cpu())

    pred, tgt = torch.cat(preds), torch.cat(tgts)
    sim = F.normalize(pred, dim=-1) @ F.normalize(tgt, dim=-1).T
    rank = (sim > sim.diag()[:, None]).sum(1)  # 0 = correct target ranked first
    n = len(pred)
    pn = F.normalize(pred, dim=-1)
    pair = pn @ pn.T
    off_diag = (pair.sum() - pair.diag().sum()) / (n * (n - 1))

    ps = {k: np.array(v) for k, v in rows.items()}
    ps["top1"] = (rank == 0).float().numpy()
    ps["top5"] = (rank < 5).float().numpy()
    summary = {
        "perplexity": float(np.exp(ps["nll"].sum() / ps["ntok"].sum())),
        "bleu4": float(ps["bleu"].mean()),
        "top1": float(ps["top1"].mean()),
        "top5": float(ps["top5"].mean()),
        "chance_top1": 1.0 / n,
        "pred_std": float(pred.std(0).mean()),
        "tgt_std": float(tgt.std(0).mean()),
        "pair_cos": float(off_diag),
        "n_test_prefixes": n,
    }
    return summary, ps


# --------------------------------------------------------------------------
# Experiment runner
# --------------------------------------------------------------------------
def run_experiment(name, spec, seed, cfg, data, device, out_dir):
    set_seed(seed)
    vocab, tcfg = data["vocab"], cfg["training"]
    run_dir = os.path.join(out_dir, name, f"seed{seed}")
    os.makedirs(run_dir, exist_ok=True)
    ckpt, hist_path = os.path.join(run_dir, "model.pt"), os.path.join(run_dir, "history.json")

    model = StoryModel(len(vocab), vocab[PAD], cfg["model"], spec["fusion"], data["stats"]).to(device)
    train_l = make_loader(data["train"], tcfg["batch_size"], True, seed, drop_last=True)
    val_l = make_loader(data["val"], tcfg["batch_size"], False)
    test_l = make_loader(data["test"], tcfg["batch_size"], False)

    print(f"[{name} | seed {seed}]")
    if tcfg.get("reuse_checkpoints", True) and os.path.exists(ckpt) and os.path.exists(hist_path):
        model.load_state_dict(torch.load(ckpt, map_location=device))
        history = json.load(open(hist_path))
        print("  loaded existing checkpoint")
    else:
        history = fit(model, train_l, val_l, device, vocab[PAD], cfg, spec["nce"], ckpt)
        json.dump(history, open(hist_path, "w"))

    summary, ps = evaluate(model, test_l, device, vocab, tcfg["max_gen_len"])
    json.dump(summary, open(os.path.join(run_dir, "test_metrics.json"), "w"), indent=2)
    print("  test:", {k: round(v, 4) for k, v in summary.items() if k != "n_test_prefixes"})
    return {"name": name, "seed": seed, "summary": summary, "per_sample": ps,
            "history": history, "model": model.cpu()}


def run_all(cfg, data, device, out_dir):
    results = {}
    for name, spec in cfg["experiments"].items():
        results[name] = [run_experiment(name, spec, s, cfg, data, device, out_dir)
                         for s in cfg["training"]["seeds"]]
    return results


# --------------------------------------------------------------------------
# Summaries and statistics
# --------------------------------------------------------------------------
METRICS = ["perplexity", "bleu4", "top1", "top5", "pred_std", "pair_cos"]


def summarise(results):
    rows = []
    for name, runs in results.items():
        row = {"variant": name}
        for m in METRICS:
            vals = np.array([r["summary"][m] for r in runs])
            row[m] = f"{vals.mean():.4f} ± {vals.std():.4f}"
        rows.append(row)
    return pd.DataFrame(rows).set_index("variant")


def average_per_sample(runs):
    keys = ["bleu", "nll", "ntok", "top1", "top5"]
    avg = {k: np.mean([r["per_sample"][k] for r in runs], axis=0) for k in keys}
    avg["story"] = runs[0]["per_sample"]["story"]
    return avg


def _story_aggregates(ps):
    stories = np.unique(ps["story"])
    agg = np.zeros((len(stories), 6))
    for j, s in enumerate(stories):
        m = ps["story"] == s
        agg[j] = [ps["bleu"][m].sum(), m.sum(), ps["nll"][m].sum(),
                  ps["ntok"][m].sum(), ps["top1"][m].sum(), ps["top5"][m].sum()]
    return agg


def _metrics(a):
    n = a[..., 1]
    return {"bleu4": a[..., 0] / n, "perplexity": np.exp(a[..., 2] / a[..., 3]),
            "top1": a[..., 4] / n, "top5": a[..., 5] / n}


def bootstrap_compare(results, base, other, n_boot=5000, seed=0):
    """Cluster bootstrap over TEST STORIES (prefixes of one story are correlated).

    Per-sample scores are first averaged over training seeds. Returns the paired
    difference (other - base) with a 95% percentile interval.
    """
    a = _story_aggregates(average_per_sample(results[base]))
    b = _story_aggregates(average_per_sample(results[other]))
    S = len(a)
    idx = np.random.default_rng(seed).integers(0, S, size=(n_boot, S))
    ma, mb = _metrics(a.sum(0)), _metrics(b.sum(0))
    ba, bb = _metrics(a[idx].sum(1)), _metrics(b[idx].sum(1))
    rows = []
    for m in ["bleu4", "perplexity", "top1", "top5"]:
        d = bb[m] - ba[m]
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append({"metric": m, f"{base}": float(ma[m]), f"{other}": float(mb[m]),
                     "diff": float(mb[m] - ma[m]), "ci_low": float(lo), "ci_high": float(hi),
                     "excludes_0": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows).set_index("metric")
