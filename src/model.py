"""model.py - story model: visual/text encoders -> fusion -> LSTM -> attention -> dual heads.

fusion="concat"      : baseline (pooled image vector + final text state -> linear)
fusion="cross_attn"  : innovation (words <-> image regions, bidirectional cross-attention)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def masked_mean(x, mask):
    m = mask.unsqueeze(-1).float()
    return (x * m).sum(1) / m.sum(1).clamp(min=1.0)


class TextEncoder(nn.Module):
    """LSTM over word embeddings. Uses packing so padding never reaches the final state."""

    def __init__(self, vocab_size, embed_dim, hidden_dim, pad_idx, dropout):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.rnn = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, tok, tlen):
        x = self.drop(self.emb(tok))
        packed = pack_padded_sequence(x, tlen.cpu(), batch_first=True, enforce_sorted=False)
        out, (h, _) = self.rnn(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=tok.size(1))
        return out, h[-1]  # (N, L, H), (N, H)


class ConcatFusion(nn.Module):
    def __init__(self, img_dim, txt_dim, out_dim, dropout, **_):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(img_dim + txt_dim, out_dim), nn.ReLU(), nn.Dropout(dropout))

    def forward(self, grid, pooled, t_out, t_last, t_mask, return_attn=False):
        return self.net(torch.cat([pooled, t_last], dim=-1)), {}


class CrossAttnFusion(nn.Module):
    """Words attend to the 7x7 image regions AND regions attend to the words.

    Unlike a length-1 'attention', both sides have real sequences (L words, 49 regions),
    so the softmax weights are meaningful and can be visualised.
    """

    def __init__(self, img_dim, txt_dim, out_dim, dropout, num_heads=4):
        super().__init__()
        d = out_dim
        self.img_proj = nn.Sequential(nn.Linear(img_dim, d), nn.LayerNorm(d))
        self.txt_proj = nn.Sequential(nn.Linear(txt_dim, d), nn.LayerNorm(d))
        self.words_to_regions = nn.MultiheadAttention(d, num_heads, dropout=dropout, batch_first=True)
        self.regions_to_words = nn.MultiheadAttention(d, num_heads, dropout=dropout, batch_first=True)
        self.norm_t, self.norm_v = nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Dropout(dropout))

    def forward(self, grid, pooled, t_out, t_last, t_mask, return_attn=False):
        v = self.img_proj(grid)      # (N, 49, d)
        t = self.txt_proj(t_out)     # (N, L, d)
        t_ctx, w_t2i = self.words_to_regions(t, v, v, need_weights=return_attn)
        v_ctx, w_i2t = self.regions_to_words(v, t, t, key_padding_mask=~t_mask, need_weights=return_attn)
        t_new = self.norm_t(t + self.drop(t_ctx))
        v_new = self.norm_v(v + self.drop(v_ctx))
        fused = self.out(torch.cat([masked_mean(t_new, t_mask), v_new.mean(1)], dim=-1))
        extra = {"t2i": w_t2i, "i2t": w_i2t} if return_attn else {}
        return fused, extra


FUSIONS = {"concat": ConcatFusion, "cross_attn": CrossAttnFusion}


class SequenceModel(nn.Module):
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.rnn = nn.LSTM(in_dim, hidden_dim, batch_first=True)

    def forward(self, x, mask):
        lengths = mask.sum(1).clamp(min=1).cpu()
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out, (h, _) = self.rnn(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        return out, h[-1]


class AdditiveAttention(nn.Module):
    """Bahdanau attention: last hidden state queries all history states."""

    def __init__(self, dim):
        super().__init__()
        self.wq, self.wk, self.v = nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, 1)

    def forward(self, query, keys, mask):
        score = self.v(torch.tanh(self.wq(query).unsqueeze(1) + self.wk(keys))).squeeze(-1)
        w = F.softmax(score.masked_fill(~mask, -1e9), dim=-1)
        return torch.bmm(w.unsqueeze(1), keys).squeeze(1), w


class TextDecoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, pad_idx, dropout):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.rnn = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim, vocab_size)

    def forward(self, ctx, tgt_tok):
        """Teacher forcing: feed tokens[:-1], predict tokens[1:]."""
        h0 = ctx.unsqueeze(0).contiguous()
        out, _ = self.rnn(self.drop(self.emb(tgt_tok[:, :-1])), (h0, torch.zeros_like(h0)))
        return self.out(self.drop(out))

    @torch.no_grad()
    def generate(self, ctx, sos, eos, max_len):
        h = ctx.unsqueeze(0).contiguous()
        c = torch.zeros_like(h)
        tok = torch.full((ctx.size(0), 1), sos, dtype=torch.long, device=ctx.device)
        done = torch.zeros(ctx.size(0), dtype=torch.bool, device=ctx.device)
        steps = []
        for _ in range(max_len - 1):
            out, (h, c) = self.rnn(self.emb(tok), (h, c))
            nxt = self.out(out[:, -1]).argmax(-1)
            nxt = nxt.masked_fill(done, 0)  # 0 == <pad>
            steps.append(nxt)
            done = done | (nxt == eos)
            tok = nxt.unsqueeze(1)
            if done.all():
                break
        return torch.stack(steps, dim=1)


class StoryModel(nn.Module):
    def __init__(self, vocab_size, pad_idx, mcfg, fusion, stats, img_dim=512):
        super().__init__()
        H, D = mcfg["hidden_dim"], mcfg["fused_dim"]
        p = mcfg["dropout"]
        self.text_enc = TextEncoder(vocab_size, mcfg["embed_dim"], H, pad_idx, p)
        self.fusion = FUSIONS[fusion](img_dim, H, D, p, num_heads=mcfg["num_heads"])
        self.seq = SequenceModel(D, H)
        self.attn = AdditiveAttention(H)
        self.mix = nn.Linear(2 * H, H)  # [last state ; attended history] -> context
        self.dec = TextDecoder(vocab_size, mcfg["embed_dim"], H, pad_idx, p)
        self.img_head = nn.Sequential(nn.Linear(H, H), nn.ReLU(), nn.Linear(H, img_dim))
        self.register_buffer("mu", stats[0].clone())
        self.register_buffer("sd", stats[1].clone())

    def encode_history(self, b, return_attn=False, uniform_hist=False):
        B, K, L = b["tok"].shape
        tok, tlen = b["tok"].reshape(B * K, L), b["tlen"].reshape(-1)
        t_out, t_last = self.text_enc(tok, tlen)
        t_mask = torch.arange(L, device=tok.device)[None, :] < tlen[:, None]
        grid = b["grid"].reshape(B * K, *b["grid"].shape[2:])
        pooled = b["pooled"].reshape(B * K, -1)
        fused, extra = self.fusion(grid, pooled, t_out, t_last, t_mask, return_attn)
        seq_out, h_last = self.seq(fused.reshape(B, K, -1), b["mask"])
        hist, w = self.attn(h_last, seq_out, b["mask"])
        if uniform_hist:  # explainability control: ignore learned attention
            w = b["mask"].float() / b["mask"].float().sum(1, keepdim=True)
            hist = (w.unsqueeze(-1) * seq_out).sum(1)
        ctx = torch.tanh(self.mix(torch.cat([h_last, hist], dim=-1)))
        extra = {k: v.reshape(B, K, *v.shape[1:]) for k, v in extra.items() if v is not None}
        return ctx, w, extra

    def forward(self, b, return_attn=False, uniform_hist=False):
        ctx, w, extra = self.encode_history(b, return_attn, uniform_hist)
        out = {
            "logits": self.dec(ctx, b["tgt_tok"]),
            "pred_img": self.img_head(ctx),
            "tgt_img": (b["tgt_pooled"] - self.mu) / self.sd,  # standardised target
            "attn_hist": w,
        }
        out.update(extra)
        return out

    @torch.no_grad()
    def generate(self, b, sos, eos, max_len):
        ctx, _, _ = self.encode_history(b)
        return self.dec.generate(ctx, sos, eos, max_len)
