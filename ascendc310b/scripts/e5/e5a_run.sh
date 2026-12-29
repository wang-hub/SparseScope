#!/bin/bash
# E5-a：真实文本 -> Qwen2.5-1.5B Q/K/V 导出（纯 numpy + tokenizers，无 torch）
# 自后台化：日志 /root/e5a_run.log，产物 /root/e5a_out/
set +u
if [ "${1:-}" != "--detached" ]; then
  nohup setsid bash "$0" --detached > /root/e5a_run.log 2>&1 &
  echo "launched pid=$!  log=/root/e5a_run.log"
  exit 0
fi

LIB=/root/e5_lib
export PYTHONPATH="$LIB:${PYTHONPATH:-}"
echo "START $(date +%F_%T)"

python3 - <<'PY'
import os, json, struct, glob, time
import numpy as np
from tokenizers import Tokenizer

M   = "/root/.cache/modelscope/hub/models/Qwen/Qwen2___5-1___5B-Instruct"
ST  = os.path.join(M, "model.safetensors")
OUT = "/root/e5a_out"
os.makedirs(OUT, exist_ok=True)
HID, HQ, HKV, D, EPS = 1536, 12, 2, 128, 1e-6
LAYERS = (0, 13, 27)
LS = (2048, 4096)

t0 = time.time()
# ---------- safetensors 头 ----------
with open(ST, "rb") as f:
    hn = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(hn).decode("utf-8"))
BASE = 8 + hn

def load_bf16(key, shape):
    off0 = hdr[key]["data_offsets"][0]
    mm = np.memmap(ST, dtype=np.uint16, mode="r", offset=BASE + off0, shape=shape)
    return mm

def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)

# ---------- 真实文本 tokenize ----------
tk = Tokenizer.from_file(os.path.join(M, "tokenizer.json"))
roots = ["/usr/local/Ascend80", "/usr/local/Ascend", M, "/root"]
ids, nfile = [], 0
for r in roots:
    if not os.path.isdir(r):
        continue
    for p in sorted(glob.glob(os.path.join(r, "**", "*.md"), recursive=True)):
        nfile += 1
        if nfile > 300:
            break
        try:
            t = open(p, encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        if len(t) >= 200:
            ids.extend(tk.encode(t).ids)
        if len(ids) >= max(LS) + 64:
            break
    if len(ids) >= max(LS) + 64:
        break
print("md_files_scanned", nfile, "tokens", len(ids), flush=True)
if len(ids) < max(LS):
    raise SystemExit("real text too short: %d < %d" % (len(ids), max(LS)))

meta = {"model": "Qwen2.5-1.5B-Instruct", "hidden": HID, "hq": HQ, "hkv": HKV,
        "head_dim": D, "layers": list(LAYERS), "L": list(LS),
        "md_files": nfile, "pool_tokens": len(ids)}

for L in LS:
    tok = np.array(ids[:L], dtype=np.int32)
    np.save(os.path.join(OUT, "tokens_L%d.npy" % L), tok)

# ---------- embed 只取需要行 ----------
emb_bits = load_bf16("model.embed_tokens.weight", (151936, HID))

for layer in LAYERS:
    ln_w = bf16_to_f32(np.array(load_bf16("model.layers.%d.input_layernorm.weight" % layer, (HID,))))
    Wq = bf16_to_f32(np.array(load_bf16("model.layers.%d.self_attn.q_proj.weight" % layer, (HID, HID))))
    Wk = bf16_to_f32(np.array(load_bf16("model.layers.%d.self_attn.k_proj.weight" % layer, (HKV*D, HID))))
    Wv = bf16_to_f32(np.array(load_bf16("model.layers.%d.self_attn.v_proj.weight" % layer, (HKV*D, HID))))
    for L in LS:
        tok = np.array(ids[:L], dtype=np.int32)
        emb = bf16_to_f32(np.asarray(emb_bits[tok]))          # (L,HID) fp32
        ms = (emb * emb).mean(-1, keepdims=True)
        x = emb / np.sqrt(ms + EPS) * ln_w                    # RMSNorm
        q = x @ Wq.T                                          # (L,1536)
        k = x @ Wk.T                                          # (L,256)
        v = x @ Wv.T                                          # (L,256)
        Q = q.reshape(L, HQ, D).transpose(1, 0, 2)            # (12,L,128)
        K = k.reshape(L, HKV, D).transpose(1, 0, 2)           # (2,L,128)
        V = v.reshape(L, HKV, D).transpose(1, 0, 2)
        def clip(a):
            return float((np.abs(a) > 65504.0).mean())
        stat = {t: {"maxabs": float(np.abs(a).max()), "clip_ratio": clip(a)}
                for t, a in (("q", Q), ("k", K), ("v", V))}
        np.save(os.path.join(OUT, "q_l%d_L%d.npy" % (layer, L)), Q.astype(np.float16))
        np.save(os.path.join(OUT, "k_l%d_L%d.npy" % (layer, L)), K.astype(np.float16))
        np.save(os.path.join(OUT, "v_l%d_L%d.npy" % (layer, L)), V.astype(np.float16))
        meta["l%d_L%d" % (layer, L)] = stat
        print("done layer", layer, "L", L, "Q", Q.shape, stat, flush=True)

meta["elapsed_s"] = round(time.time() - t0, 1)
json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), indent=1, ensure_ascii=False)
print("WROTE", OUT, flush=True)
PY
echo "DONE $(date +%F_%T)"
