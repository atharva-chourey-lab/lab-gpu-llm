"""
Train a tiny character-level LLM *on* Lab GPU v0.

Every matmul in forward AND backward passes goes through
gpu_sim.SystolicGPU.matmul -- the same kernel API the FPGA version
will expose.  Backprop itself is written by hand in numpy (no autograd,
no PyTorch): dA = dY @ B^T and dB = A^T @ dY are also systolic launches.

Model: nanoGPT-style, 1 transformer block
  token + position embedding -> LN -> causal multi-head attention
  -> residual -> LN -> MLP (GELU) -> residual -> LN -> LM head
"""

import argparse, math, time
import numpy as np
from gpu_sim import GPU

rng = np.random.default_rng(42)

# ----------------------------------------------------------------------
# Embedded corpus: short original tales written for this project,
# repeated with small variations to ~15 KB.  Simple, repetitive
# language is deliberate -- a 60k-parameter model can actually learn it.
# ----------------------------------------------------------------------
BASE = """the sun rose over the river and the town woke slowly. the baker lit his oven and the smell of warm bread filled the lane. mira walked to the well with a clay pot on her head and sang an old song. her brother ran beside her and laughed at the birds.
the old teacher opened the school under the big tree. he wrote letters on a black board and the children read them aloud. a is for apple, b is for boat, c is for cat. the children clapped and read again.
in the lab on the hill, ana built a small machine. the machine had wheels and lights and a kind heart. when ana pressed the green button, the machine hummed and rolled across the floor. it could add numbers and sort stones by size. ana smiled and wrote in her book, day one, the machine works.
the farmer sowed seeds in the dark earth. rain came in the night and the fields drank deep. in ten days green shoots rose in neat rows. the farmer said, patience is the first tool of the farm.
a boat went down the river with a load of grain. the boatman knew every stone and every bend. he sang to the water and the water carried him home. at dusk the lamps of the town shone on the river like stars.
the king asked his minister, what makes a town rich? the minister said, roads and wells and honest scales, and schools where every child may learn. the king nodded and built a road, a well, and a school.
mira asked ana, how does your machine think? ana said, it does not think like you or me. it counts and it matches and it never gets tired. we must tell it what is true, and check what it says. a machine is a tool, and a tool needs a wise hand.
the children came to the lab to see the machine. it sorted red stones from blue stones and sang a tune of beeps. tomo asked, can it tell a story? ana said, not yet. first it must learn letters, then words, then the order of words. learning takes time, even for a machine.
at night the town was quiet. the river moved in the dark and the stars came out one by one. mira lay on the roof and counted them. she thought of the road, the well, the school, and the small machine on the hill, all asleep under the same sky.
the next day ana taught the machine the letters. a is for apple, b is for boat, c is for cat. the machine beeped and lit its lights in order. good, said ana. now we learn words. cat and dog and sun and rain. word by word, step by step, the machine began to read.
"""
TEXT = ""
for i in range(7):
    TEXT += BASE.replace("day one", f"day {['one','two','three','four','five','six','seven'][i]}")
TEXT = TEXT[:16000]

chars = sorted(set(TEXT))
V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
DATA = np.array([stoi[c] for c in TEXT], dtype=np.int64)

# ----------------------------------------------------------------------
D, H, T, HID = 64, 4, 48, 256
DH = D // H
BATCH = 16

def init_params():
    s = lambda *sh: rng.normal(0, 0.02 if min(sh) > 1 else 0.0, size=sh) if False else rng.normal(0, 1.0, size=sh) * math.sqrt(2.0 / sh[0]) if len(sh) == 2 else rng.normal(0, 0.02, size=sh)
    p = {
        'E':  rng.normal(0, 0.1, (V, D)),
        'P':  rng.normal(0, 0.1, (T, D)),
        'ln1g': np.ones(D), 'ln1b': np.zeros(D),
        'Wqkv': s(D, 3 * D), 'bqkv': np.zeros(3 * D),
        'Wo': s(D, D), 'bo': np.zeros(D),
        'ln2g': np.ones(D), 'ln2b': np.zeros(D),
        'W1': s(D, HID), 'b1': np.zeros(HID),
        'W2': s(HID, D), 'b2': np.zeros(D),
        'lnfg': np.ones(D), 'lnfb': np.zeros(D),
        'Wh': s(D, V), 'bh': np.zeros(V),
    }
    return p

# ----------------------------------------------------------------------
def ln_fwd(x, g, b):
    mu = x.mean(-1, keepdims=True)
    xc = x - mu
    var = (xc ** 2).mean(-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + 1e-5)
    xhat = xc * inv
    return xhat * g + b, (x, xc, inv, xhat, g)

def ln_bwd(dy, cache):
    x, xc, inv, xhat, g = cache
    N = x.shape[-1]
    axes = tuple(range(dy.ndim - 1))
    dg = (dy * xhat).sum(axes); db = dy.sum(axes)
    dxhat = dy * g
    dvar = (dxhat * xc * (-0.5) * inv ** 3).sum(-1, keepdims=True)
    dmu = (dxhat * (-inv)).sum(-1, keepdims=True) + dvar * (-2 * xc).mean(-1, keepdims=True)
    dx = dxhat * inv + dvar * (2 * xc / N) + dmu / N
    return dx, dg, db

def gelu(x):
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))

def gelu_bwd(dy, x):
    c = math.sqrt(2 / math.pi)
    u = c * (x + 0.044715 * x ** 3)
    t = np.tanh(u)
    du = c * (1 + 3 * 0.044715 * x ** 2)
    return dy * (0.5 * (1 + t) + 0.5 * x * (1 - t ** 2) * du)

def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)

MASK = np.triu(np.full((T, T), -1e9), 1)

def forward(p, idx, train=True):
    Bsz, Ts = idx.shape
    x = p['E'][idx] + p['P'][:Ts]
    x1, c_ln1 = ln_fwd(x, p['ln1g'], p['ln1b'])
    qkv = GPU.linear(x1.reshape(-1, D), p['Wqkv'], p['bqkv']).reshape(Bsz, Ts, 3 * D)
    q, k, v = qkv[..., :D], qkv[..., D:2 * D], qkv[..., 2 * D:]
    qh = q.reshape(Bsz, Ts, H, DH).transpose(0, 2, 1, 3)
    kh = k.reshape(Bsz, Ts, H, DH).transpose(0, 2, 1, 3)
    vh = v.reshape(Bsz, Ts, H, DH).transpose(0, 2, 1, 3)
    attns, outs = [], []
    for b in range(Bsz):
        ob = []
        for h in range(H):
            sc = GPU.matmul(qh[b, h], kh[b, h].T) / math.sqrt(DH) + MASK[:Ts, :Ts]
            a = softmax(sc)
            attns.append(a)
            ob.append(GPU.matmul(a, vh[b, h]))
        outs.append(np.stack(ob, 0))          # (H, T, DH) per sample
    att = np.stack(outs)                       # (B, H, T, DH)
    att_cat = att.transpose(0, 2, 1, 3).reshape(Bsz, Ts, D)
    proj = GPU.linear(att_cat.reshape(-1, D), p['Wo'], p['bo']).reshape(Bsz, Ts, D)
    x = x + proj
    x2, c_ln2 = ln_fwd(x, p['ln2g'], p['ln2b'])
    hpre = GPU.linear(x2.reshape(-1, D), p['W1'], p['b1']).reshape(Bsz, Ts, HID)
    hact = gelu(hpre)
    mlp = GPU.linear(hact.reshape(-1, HID), p['W2'], p['b2']).reshape(Bsz, Ts, D)
    x = x + mlp
    xf, c_lnf = ln_fwd(x, p['lnfg'], p['lnfb'])
    logits = GPU.linear(xf.reshape(-1, D), p['Wh'], p['bh']).reshape(Bsz, Ts, V)
    cache = dict(idx=idx, x1=x1, c_ln1=c_ln1, qh=qh, kh=kh, vh=vh, attns=attns,
                 att_cat=att_cat, x_mid=x, x2=x2, c_ln2=c_ln2, hpre=hpre,
                 hact=hact, xf=xf, c_lnf=c_lnf)
    return logits, cache

def backward(p, cache, dlogits):
    Bsz, Ts, _ = dlogits.shape
    g = {kk: np.zeros_like(vv) for kk, vv in p.items()}
    dl = dlogits.reshape(-1, V)
    g['Wh'] = GPU.matmul(cache['xf'].reshape(-1, D).T, dl)
    g['bh'] = dl.sum(0)
    dxf = GPU.matmul(dl, p['Wh'].T).reshape(Bsz, Ts, D)
    dx, g['lnfg'], g['lnfb'] = ln_bwd(dxf, cache['c_lnf'])
    # MLP branch
    dmlp = dx
    dh = GPU.matmul(dmlp.reshape(-1, D), p['W2'].T).reshape(Bsz, Ts, HID)
    dhpre = gelu_bwd(dh, cache['hpre'])
    g['W1'] = GPU.matmul(cache['x2'].reshape(-1, D).T, dhpre.reshape(-1, HID))
    g['b1'] = dhpre.reshape(-1, HID).sum(0)
    g['W2'] = GPU.matmul(cache['hact'].reshape(-1, HID).T, dmlp.reshape(-1, D))
    g['b2'] = dmlp.reshape(-1, D).sum(0)
    dx2 = GPU.matmul(dhpre.reshape(-1, HID), p['W1'].T).reshape(Bsz, Ts, D)
    dxln2, g['ln2g'], g['ln2b'] = ln_bwd(dx2, cache['c_ln2'])
    dx = dx + dxln2
    # attention branch
    dproj = dx
    g['Wo'] = GPU.matmul(cache['att_cat'].reshape(-1, D).T, dproj.reshape(-1, D))
    g['bo'] = dproj.reshape(-1, D).sum(0)
    datt = GPU.matmul(dproj.reshape(-1, D), p['Wo'].T).reshape(Bsz, Ts, H, DH).transpose(0, 2, 1, 3)
    dq = np.zeros_like(cache['qh']); dk = np.zeros_like(cache['kh']); dv = np.zeros_like(cache['vh'])
    ai = 0
    for b in range(Bsz):
        for h in range(H):
            a = cache['attns'][ai]; ai += 1
            do = datt[b, h]
            dv[b, h] = GPU.matmul(a.T, do)
            da = GPU.matmul(do, cache['vh'][b, h].T)
            ds = a * (da - (da * a).sum(-1, keepdims=True))
            ds = np.tril(ds)  # zero the masked (future, upper-triangle) positions
            dq[b, h] = GPU.matmul(ds, cache['kh'][b, h]) / math.sqrt(DH)
            dk[b, h] = GPU.matmul(ds.T, cache['qh'][b, h]) / math.sqrt(DH)
    dqkv = np.concatenate([
        dq.transpose(0, 2, 1, 3).reshape(Bsz, Ts, D),
        dk.transpose(0, 2, 1, 3).reshape(Bsz, Ts, D),
        dv.transpose(0, 2, 1, 3).reshape(Bsz, Ts, D)], axis=-1)
    g['Wqkv'] = GPU.matmul(cache['x1'].reshape(-1, D).T, dqkv.reshape(-1, 3 * D))
    g['bqkv'] = dqkv.reshape(-1, 3 * D).sum(0)
    dx1 = GPU.matmul(dqkv.reshape(-1, 3 * D), p['Wqkv'].T).reshape(Bsz, Ts, D)
    dxln1, g['ln1g'], g['ln1b'] = ln_bwd(dx1, cache['c_ln1'])
    dx = dx + dxln1
    np.add.at(g['E'], cache['idx'], dx)
    g['P'][:Ts] += dx.sum(0)
    return g

# ----------------------------------------------------------------------
def get_batch():
    ix = rng.integers(0, len(DATA) - T - 1, size=BATCH)
    xb = np.stack([DATA[i:i + T] for i in ix])
    yb = np.stack([DATA[i + 1:i + T + 1] for i in ix])
    return xb, yb

def generate(p, prompt, n=300, temp=0.8):
    idx = np.array([[stoi[c] for c in prompt]], dtype=np.int64)
    out = prompt
    for _ in range(n):
        ctx = idx[:, -T:]
        logits, _ = forward(p, ctx, train=False)
        probs = softmax(logits[0, -1] / temp)
        nxt = int(rng.choice(V, p=probs))
        out += itos[nxt]
        idx = np.concatenate([idx, [[nxt]]], axis=1)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=450)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--log-every', type=int, default=50)
    args = ap.parse_args()

    p = init_params()
    nparam = sum(vv.size for vv in p.values())
    print(f"corpus: {len(TEXT)} chars, vocab {V}, params {nparam:,}")
    m = {kk: np.zeros_like(vv) for kk, vv in p.items()}
    vv_ = {kk: np.zeros_like(vv) for kk, vv in p.items()}
    log_lines = [f"corpus_chars={len(TEXT)} vocab={V} params={nparam} "
                 f"d_model={D} heads={H} seq={T} batch={BATCH} steps={args.steps}"]
    t0 = time.time()
    running = None
    for step in range(1, args.steps + 1):
        xb, yb = get_batch()
        logits, cache = forward(p, xb)
        probs = softmax(logits)
        loss = -np.log(probs[np.arange(BATCH)[:, None], np.arange(T), yb] + 1e-12).mean()
        dlogits = probs.copy()
        dlogits[np.arange(BATCH)[:, None], np.arange(T), yb] -= 1.0
        dlogits /= (BATCH * T)
        grads = backward(p, cache, dlogits)
        # clip + Adam
        gn = math.sqrt(sum((gg ** 2).sum() for gg in grads.values()))
        if gn > 1.0:
            grads = {kk: gg / gn for kk, gg in grads.items()}
        lr_t = args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
        for kk in p:
            m[kk] = 0.9 * m[kk] + 0.1 * grads[kk]
            vv_[kk] = 0.999 * vv_[kk] + 0.001 * grads[kk] ** 2
            mh = m[kk] / (1 - 0.9 ** step); vh = vv_[kk] / (1 - 0.999 ** step)
            p[kk] -= lr_t * mh / (np.sqrt(vh) + 1e-8)
        running = loss if running is None else 0.9 * running + 0.1 * loss
        if step == 1 or step % args.log_every == 0:
            line = f"step {step:4d}  loss {loss:.4f}  running {running:.4f}  grad_norm {gn:.2f}"
            print(line, flush=True); log_lines.append(line)
    dt = time.time() - t0
    rep = GPU.report()
    log_lines.append(f"train_seconds={dt:.1f}")
    log_lines.append(rep)
    print(rep); print(f"train time {dt:.1f}s")
    sample = generate(p, "the machine ", 250, temp=0.8)
    sample2 = generate(p, "mira walked ", 150, temp=0.7)
    print("\n--- SAMPLE 1 ---\n" + sample)
    print("\n--- SAMPLE 2 ---\n" + sample2)
    with open('training_log.txt', 'w') as f:
        f.write("\n".join(log_lines) + "\n")
    with open('sample_output.txt', 'w') as f:
        f.write("PROMPT: 'the machine '\n" + sample + "\n\nPROMPT: 'mira walked '\n" + sample2 + "\n")
    np.savez('model.npz', **p)

if __name__ == '__main__':
    main()
