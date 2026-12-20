"""Reference models for the reliability-aware fusion accelerator.

Three models of the same network (train_model.py's quality-weighted EEG/ECG/PPG fusion CNN):

  float_forward()  numpy float64 copy of the PyTorch model in eval mode (BatchNorm with running
                   statistics, exact erf GELU, dropout off). Used for calibration and as the
                   accuracy reference.
  quantise()       BatchNorm folding, int8 per-output-channel weights, int8 activations, per-channel
                   requantisation (multiplier + shift), GELU look-up tables, int16 embeddings,
                   fusion power table. Produces the memory images the RTL runs from.
  int_forward()    bit-exact integer model of the RTL. Every rounding, clamp and shift matches the
                   hardware, so its logits must equal the RTL's logits exactly.

  sqi_hw()         bit-exact model of the hardware signal-quality estimator (IIR band-energy ratio).

Only numpy and scipy are needed (no PyTorch).
"""

import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import signal
from scipy.special import erf

MODS = ["eeg", "ecg", "ppg"]

# Batches of windows are split into chunks of CHUNK windows that run on THREADS threads (numpy
# releases the GIL in BLAS and the ufuncs). Small chunks also bound the im2col memory. The scripts
# pin BLAS to one thread before importing numpy, so the threads do not oversubscribe the cores.
THREADS = int(os.environ.get("ACC_THREADS", "0")) or os.cpu_count() or 1
CHUNK = int(os.environ.get("ACC_CHUNK", "32"))


def pmap_batches(fn, B):
    """fn(slice) over chunks of a batch of B windows, in order, on THREADS threads."""
    sl = [slice(i, min(i + CHUNK, B)) for i in range(0, B, CHUNK)]
    if len(sl) <= 1 or THREADS <= 1:
        return [fn(x) for x in sl]
    with ThreadPoolExecutor(min(THREADS, len(sl))) as ex:
        return list(ex.map(fn, sl))
FS_DEFAULT = {"eeg": 125, "ecg": 128, "ppg": 64}
SQI_BANDS = {  # (band lo, band hi, all lo, all hi), from train_model.sqi_window
    "eeg": (1, 40, 0.5, 60),
    "ecg": (5, 25, 0.5, 60),
    "ppg": (0.5, 4, 0.3, 15),
}
LANES = 8  # MAC lanes = int8 weights per weight-memory word
POOL_SH = 24  # mean pooling: mean = (sum * round(2^24 / L) + 2^23) >> 24
SQI_CF = 29  # IIR coefficients are signed Q2.29 in 32 bits
SQI_SF = 8  # IIR signals carry 8 fractional bits (int16 sample << 8)
BN_EPS = 1e-5


# ------------------------------------------------------------------ architecture
def arch_from_weights(W, cfg=None, window_s=10.0):
    """Read the network shape from the state_dict tensors (and config.json when present)."""
    cfg = cfg or {}
    fs = cfg.get("fs", FS_DEFAULT)
    window_s = cfg.get("window_s", window_s)
    mods = [m for m in MODS if f"enc.{m}.proj.weight" in W]
    if "eeg" not in mods:
        raise ValueError("weights.npz has no enc.eeg.* tensors: is this a train_model.py output?")
    a = dict(mods=mods, layers={}, lin={}, emb=W["head.weight"].shape[1],
             ncls=W["head.weight"].shape[0], fs={m: fs[m] for m in mods},
             window_s=window_s, labels=cfg.get("labels"))
    for m in mods:
        L = int(window_s * fs[m])
        a["lin"][m] = L
        ls = []
        for b in range(4):
            w = W[f"enc.{m}.net.{b}.0.weight"]
            co, ci, k = w.shape
            lout = (L + 2 * (k // 2) - k) // 2 + 1
            ls.append(dict(cin=ci, cout=co, k=k, stride=2, pad=k // 2, lin=L, lout=lout))
            L = lout
        a["layers"][m] = ls
    a["cin"] = {m: a["layers"][m][0]["cin"] for m in mods}
    a["c4"] = a["layers"]["eeg"][3]["cout"]
    return a


# ------------------------------------------------------------------ float reference
def gelu(x):
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


def conv1d(x, w, b, stride, pad):
    """x (B, Cin, L), w (Cout, Cin, K) -> (B, Cout, Lout). Same as torch.nn.functional.conv1d."""
    B, ci, L = x.shape
    co, _, k = w.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad)))
    lout = (L + 2 * pad - k) // stride + 1
    idx = np.arange(lout)[:, None] * stride + np.arange(k)[None, :]  # (Lout, K)
    cols = xp[:, :, idx]  # (B, Cin, Lout, K)
    y = np.einsum("bclk,ock->bol", cols, w, optimize=True)
    if b is not None:
        y = y + b[None, :, None]
    return y


def fold_bn(W, m, blk):
    w = W[f"enc.{m}.net.{blk}.0.weight"].astype(np.float64)
    p = f"enc.{m}.net.{blk}.1."
    g = W[p + "weight"].astype(np.float64)
    beta = W[p + "bias"].astype(np.float64)
    mu = W[p + "running_mean"].astype(np.float64)
    var = W[p + "running_var"].astype(np.float64)
    s = g / np.sqrt(var + BN_EPS)
    return w * s[:, None, None], beta - mu * s


def float_encoder(W, m, x, trace=None):
    """x (B, Cin, L) float -> embedding (B, emb)."""
    h = x.astype(np.float64)
    for blk in range(4):
        w, b = fold_bn(W, m, blk)
        k = w.shape[2]
        a = conv1d(h, w, b, 2, k // 2)
        h = gelu(a)
        if trace is not None:
            trace.setdefault(f"{m}.pre{blk}", []).append(a)
            trace.setdefault(f"{m}.act{blk}", []).append(h)
    p = np.concatenate([h.mean(-1), h.max(-1)], 1)
    e = p @ W[f"enc.{m}.proj.weight"].T.astype(np.float64) + W[f"enc.{m}.proj.bias"]
    if trace is not None:
        trace.setdefault(f"{m}.emb", []).append(e)
    return e


def fusion_weights(q, gamma_exp, mods):
    """q: dict m -> (B,) quality in [0, 1]. Same as Fusion.forward."""
    w = np.stack([np.clip(q[m], 0, None) for m in mods], 1) ** gamma_exp
    return w / np.maximum(w.sum(1, keepdims=True), 1e-6)


def float_forward(W, arch, xs, qs, trace=None):
    """xs: dict m -> (B, C, L) float input windows; qs: dict m -> (B,) SQI. -> logits (B, ncls).
    Runs in chunks of windows on THREADS threads; trace gets one array per chunk."""
    B = len(qs[arch["mods"][0]])

    def run(sl):
        t = {} if trace is not None else None
        lg = _float_forward(W, arch, {m: xs[m][sl] for m in arch["mods"]},
                            {m: qs[m][sl] for m in arch["mods"]}, t)
        return lg, t

    res = pmap_batches(run, B)
    if trace is not None:
        for _, t in res:
            for k, v in t.items():
                trace.setdefault(k, []).extend(v)
    return np.concatenate([lg for lg, _ in res])


def _float_forward(W, arch, xs, qs, trace=None):
    mods = arch["mods"]
    g = math.exp(float(W["log_gamma"]))
    w = fusion_weights(qs, g, mods)
    z = 0
    for i, m in enumerate(mods):
        z = z + w[:, i : i + 1] * float_encoder(W, m, xs[m], trace)
    if trace is not None:
        trace.setdefault("z", []).append(z)
    return z @ W["head.weight"].T.astype(np.float64) + W["head.bias"]


# ------------------------------------------------------------------ quantisation helpers
def real_to_mult(r):
    """Positive real multiplier -> (M, sh) with M in [2^15, 2^16) and r ~= M * 2^-sh."""
    if r <= 0 or not np.isfinite(r):
        return 0, 1
    sh = 0
    while r * (1 << sh) < 32768 and sh < 63:
        sh += 1
    M = int(round(r * (1 << sh)))
    if M >= 65536:
        M //= 2
        sh -= 1
    if sh < 0:
        raise ValueError(f"requantisation multiplier {r} is too large (>= 2^16)")
    return M, sh


def requant(acc, M, sh):
    """Hardware requantisation: (acc * M + 2^(sh-1)) >>> sh, on int64 numpy arrays."""
    acc = np.asarray(acc, np.int64)
    M = np.asarray(M, np.int64)
    sh = np.asarray(sh, np.int64)
    rnd = np.where(sh > 0, np.left_shift(np.int64(1), np.maximum(sh - 1, 0)), 0)
    return np.right_shift(acc * M + rnd, sh)


def amax(arrs, pct):
    v = np.concatenate([np.abs(a).ravel() for a in arrs])
    return float(max(np.percentile(v, pct), 1e-6))


def quant_weights_per_channel(w):
    """w (Cout, ...) float -> (int8 weights, per-channel scale)."""
    flat = np.abs(w.reshape(w.shape[0], -1)).max(1)
    s = np.where(flat > 0, flat / 127.0, 1.0)
    wq = np.clip(np.round(w / s.reshape((-1,) + (1,) * (w.ndim - 1))), -127, 127).astype(np.int64)
    return wq, s


# ------------------------------------------------------------------ quantisation
def quantise(W, arch, calib_xs, calib_qs, pct=99.99, in_pct=99.9):
    """Calibrate activation ranges on calib windows and build every integer table.

    Returns a dict Q with per-op tables used by int_forward(), the memory images and the
    firmware header.
    """
    mods = arch["mods"]
    trace = {}
    float_forward(W, arch, calib_xs, calib_qs, trace)
    Q = dict(arch=arch, ops={}, scales={})
    # common embedding scale (all modalities are summed in the fusion unit, so they share it)
    emb_amax = max(amax(trace[f"{m}.emb"], pct) for m in mods)
    s_e = emb_amax / 32767.0
    Q["scales"]["emb"] = s_e
    for m in mods:
        s_x = amax([calib_xs[m]], in_pct) / 127.0
        Q["scales"][f"{m}.in"] = s_x
        for blk in range(4):
            w, b = fold_bn(W, m, blk)
            wq, s_w = quant_weights_per_channel(w)
            s_a = amax(trace[f"{m}.pre{blk}"], pct) / 127.0
            s_y = amax(trace[f"{m}.act{blk}"], pct) / 127.0
            bias = np.clip(np.round(b / (s_x * s_w)), -(2**31), 2**31 - 1).astype(np.int64)
            ms = [real_to_mult(s_x * sw / s_a) for sw in s_w]
            idx = np.arange(-128, 128)
            lut = np.clip(np.round(gelu(idx * s_a) / s_y), -128, 127).astype(np.int64)
            Q["ops"][f"{m}.conv{blk}"] = dict(
                w=wq, bias=bias, M=np.array([a for a, _ in ms]), sh=np.array([c for _, c in ms]),
                lut=lut, s_in=s_x, s_pre=s_a, s_out=s_y, **arch["layers"][m][blk])
            s_x = s_y
        # projection: input is [mean, max] of the last layer at scale s_x
        w = W[f"enc.{m}.proj.weight"].astype(np.float64)
        b = W[f"enc.{m}.proj.bias"].astype(np.float64)
        wq, s_w = quant_weights_per_channel(w)
        bias = np.clip(np.round(b / (s_x * s_w)), -(2**31), 2**31 - 1).astype(np.int64)
        ms = [real_to_mult(s_x * sw / s_e) for sw in s_w]
        Q["ops"][f"{m}.proj"] = dict(w=wq[:, :, None], bias=bias, M=np.array([a for a, _ in ms]),
                                     sh=np.array([c for _, c in ms]), cin=w.shape[1],
                                     cout=w.shape[0], k=1, stride=1, pad=0, lin=1, lout=1)
    # fusion power table: p = round(65535 * (i/255)^gamma)
    g = math.exp(float(W["log_gamma"]))
    i = np.arange(256)
    plut = np.where(i > 0, np.round(65535.0 * (i / 255.0) ** g), 0).astype(np.int64)
    Q["plut"] = plut
    Q["gamma"] = g
    # fused embedding z (int16 at s_e) -> int8 head input at s_z
    s_z = amax(trace["z"], pct) / 127.0
    zM, zsh = real_to_mult(s_e / s_z)
    Q["zM"], Q["zsh"] = zM, zsh
    Q["scales"]["z"] = s_z
    # head: logits on a common scale (per-channel weight scales folded into M)
    w = W["head.weight"].astype(np.float64)
    b = W["head.bias"].astype(np.float64)
    wq, s_w = quant_weights_per_channel(w)
    s_l = s_z * s_w.max() / 256.0
    bias = np.clip(np.round(b / (s_z * s_w)), -(2**31), 2**31 - 1).astype(np.int64)
    ms = [real_to_mult(s_z * sw / s_l) for sw in s_w]
    Q["ops"]["head"] = dict(w=wq[:, :, None], bias=bias, M=np.array([a for a, _ in ms]),
                            sh=np.array([c for _, c in ms]), cin=w.shape[1], cout=w.shape[0],
                            k=1, stride=1, pad=0, lin=1, lout=1)
    Q["scales"]["logit"] = s_l
    return Q


def quantise_input(Q, m, x):
    """float window (..., C, L) -> int8 as the firmware writes it into the input buffer."""
    return np.clip(np.round(x / Q["scales"][f"{m}.in"]), -128, 127).astype(np.int64)


def quality_to_q8(q):
    return np.clip(np.round(np.asarray(q, np.float64) * 255.0), 0, 255).astype(np.int64)


# ------------------------------------------------------------------ bit-exact integer model
def int_conv(xq, op):
    """xq (B, Cin, L) int -> (B, Cout, Lout) int64 accumulator + bias (36-bit in hardware).
    The sums of products go through float64 BLAS when every partial sum is an integer below 2^53
    (exact, so bit-identical to int64; always true for int8 x int8), else through int64."""
    w = op["w"]
    bound = (int(np.abs(xq).max(initial=0)) * int(np.abs(w).max(initial=0))
             * w.shape[1] * w.shape[2])
    if bound < 1 << 53:
        acc = conv1d(xq.astype(np.float64), w.astype(np.float64), None, op["stride"], op["pad"])
        acc = np.rint(acc).astype(np.int64)
    else:
        acc = conv1d(xq.astype(np.int64), w.astype(np.int64), None, op["stride"], op["pad"])
    return acc + op["bias"][None, :, None]


def int_encoder(Q, m, xq, dump=None):
    h = xq.astype(np.int64)
    for blk in range(4):
        op = Q["ops"][f"{m}.conv{blk}"]
        acc = int_conv(h, op)
        a = np.clip(requant(acc, op["M"][None, :, None], op["sh"][None, :, None]), -128, 127)
        h = op["lut"][a + 128]
        if dump is not None:
            dump[f"{m}.act{blk}"] = h
    L = h.shape[-1]
    R = int(round((1 << POOL_SH) / L))
    s = h.sum(-1)
    mean = np.clip(np.right_shift(s * R + (1 << (POOL_SH - 1)), POOL_SH), -128, 127)
    p = np.concatenate([mean, h.max(-1)], 1)[:, :, None]
    if dump is not None:
        dump[f"{m}.pool"] = p[:, :, 0]
    op = Q["ops"][f"{m}.proj"]
    e = np.clip(requant(int_conv(p, op)[:, :, 0], op["M"][None], op["sh"][None]), -32768, 32767)
    return e


def int_fusion_weights(Q, q8, thresh=0):
    """q8: dict m -> (B,) int 0..255. -> (w (B, nmod) Q16, p, bypass mask)."""
    mods = Q["arch"]["mods"]
    q = np.stack([np.asarray(q8[m], np.int64) for m in mods], 1)
    q = np.where(q >= max(thresh, 1), q, 0)
    p = Q["plut"][q]
    S = p.sum(1, keepdims=True)
    w = np.where(S > 0, np.left_shift(p, 16) // np.maximum(S, 1), 0)
    return w, p, p == 0


def int_forward(Q, xq, q8, thresh=0, dump=None):
    """xq: dict m -> (B, C, L) int8 windows, q8: dict m -> (B,) 0..255.
    -> (logits int (B, ncls), class (B,), fusion weights (B, nmod)).
    Runs in chunks of windows on THREADS threads (in one piece when dump is given)."""
    mods = Q["arch"]["mods"]
    if dump is not None:
        return _int_forward(Q, xq, q8, thresh, dump)
    B = len(np.asarray(q8[mods[0]]))
    res = pmap_batches(lambda sl: _int_forward(
        Q, {m: xq[m][sl] for m in mods}, {m: np.asarray(q8[m])[sl] for m in mods}, thresh), B)
    return tuple(np.concatenate([r[i] for r in res]) for i in range(3))


def _int_forward(Q, xq, q8, thresh=0, dump=None):
    mods = Q["arch"]["mods"]
    w, p, byp = int_fusion_weights(Q, q8, thresh)
    B = w.shape[0]
    z = np.zeros((B, Q["arch"]["emb"]), np.int64)
    for i, m in enumerate(mods):
        e = int_encoder(Q, m, xq[m], dump)
        if dump is not None:
            dump[f"{m}.emb"] = e
        z = z + w[:, i : i + 1] * np.where(byp[:, i : i + 1], 0, e)
    z16 = np.right_shift(z + (1 << 15), 16)
    z8 = np.clip(requant(z16, Q["zM"], Q["zsh"]), -128, 127)
    if dump is not None:
        dump["z8"] = z8
    op = Q["ops"]["head"]
    lg = requant(int_conv(z8[:, :, None], op)[:, :, 0], op["M"][None], op["sh"][None])
    return lg, lg.argmax(1), w


# ------------------------------------------------------------------ hardware SQI estimator
def sqi_coeffs(fs):
    """-> dict m -> int array (2 filters [band, all], 2 sections, 5 coeffs b0 b1 b2 a1 a2) Q2.29."""
    out = {}
    for m, f in fs.items():
        lo, hi, alo, ahi = SQI_BANDS[m]
        c = []
        for a, b in ((lo, hi), (alo, ahi)):
            sos = signal.butter(2, [a, min(b, 0.49 * f)], btype="band", fs=f, output="sos")
            c.append([[sec[0], sec[1], sec[2], sec[4], sec[5]] for sec in sos])
        out[m] = np.round(np.array(c) * (1 << SQI_CF)).astype(np.int64)
    return out


def _sat(v, bits):
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    return lo if v < lo else hi if v > hi else v


def sqi_channel_energy(coef, samples, state=None):
    """Bit-exact: stream int16 samples through the band and wide filters of one channel.
    coef (2, 2, 5) ints. -> (E_band, E_all, state). Python ints, exactly like the RTL."""
    st = state or [[0] * 6 for _ in range(2)]  # per filter: x1 x2 s1y1 s1y2 s2y1 s2y2
    E = [0, 0]
    rnd = 1 << (SQI_CF - 1)
    emax = (1 << 64) - 1
    for s in samples:
        x0 = int(s) << SQI_SF
        for f in range(2):
            x1, x2, a1, a2, b1, b2 = st[f]
            c0, c1 = coef[f]
            acc = int(c0[0]) * x0 + int(c0[1]) * x1 + int(c0[2]) * x2 - int(c0[3]) * a1 - int(c0[4]) * a2
            y1 = _sat((acc + rnd) >> SQI_CF, 32)
            acc = int(c1[0]) * y1 + int(c1[1]) * a1 + int(c1[2]) * a2 - int(c1[3]) * b1 - int(c1[4]) * b2
            y2 = _sat((acc + rnd) >> SQI_CF, 32)
            st[f] = [x0, x1, y1, a1, y2, b1]
            e = y2 >> SQI_SF
            E[f] = min(E[f] + e * e, emax)
    return E[0], E[1], st


def sqi_ratio16(Eb, Ea):
    if Ea == 0:
        return 0
    if Eb >= Ea:
        return 65535
    return (Eb << 16) // Ea


def sqi_recip(n):
    return 0 if n == 0 else int(round(65536 / n))


def sqi_hw(coefs, raw, eeg_mask=0x7F):
    """raw: dict m -> int16 array (C, L) of samples (EEG 7 slots). -> dict m -> q8."""
    q8 = {}
    for m, x in raw.items():
        x = np.asarray(x)
        if x.ndim == 1:
            x = x[None]
        r = []
        for c in range(x.shape[0]):
            if m == "eeg" and not (eeg_mask >> c) & 1:
                continue
            Eb, Ea, _ = sqi_channel_energy(coefs[m], x[c])
            r.append(sqi_ratio16(Eb, Ea))
        n = len(r)
        q16 = min(65535, (sum(r) * sqi_recip(n) + (1 << 15)) >> 16) if n else 0
        q8[m] = (q16 * 255 + (1 << 15)) >> 16
    return q8
