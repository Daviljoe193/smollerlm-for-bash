import sys
import os
import math
import binascii
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "mehmetkeremturkcan/SmollerLM2-10M-sftb"
OUT_DIR = "bash_model"
SCALE = 65536.0 # Q16.16 Fixed Point Math
MAX_SEQ = 256

os.makedirs(OUT_DIR, exist_ok=True)

prompt_text = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "Tell me what a SQLite database is."
system_prompt = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"
full_text = f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{prompt_text}<|im_end|>\n<|im_start|>assistant\n"

print(f"Loading {MODEL_ID}...")
model = AutoModelForCausalLM.from_pretrained(MODEL_ID).eval()
sd = model.state_dict()
tok = AutoTokenizer.from_pretrained(MODEL_ID)

print("Tokenizing prompt...")
tokens = tok.encode(full_text, add_special_tokens=False)
with open(os.path.join(OUT_DIR, "prompt.txt"), "w") as f:
    f.write(" ".join(map(str, tokens)))

DIM = model.config.hidden_size
HIDDEN_DIM = model.config.intermediate_size
N_LAYERS = model.config.num_hidden_layers
N_HEADS = model.config.num_attention_heads
N_KV_HEADS = model.config.num_key_value_heads
VOCAB_SIZE = model.config.vocab_size

if hasattr(model.config, 'head_dim'):
    HEAD_SIZE = model.config.head_dim
else:
    HEAD_SIZE = DIM // N_HEADS

ATTN_DIM = N_HEADS * HEAD_SIZE
KV_DIM = N_KV_HEADS * HEAD_SIZE

ROPE_THETA = getattr(model.config, 'rope_theta', 100000.0)
RMS_EPS = getattr(model.config, 'rms_norm_eps', 1e-5)
EPS_Q32 = int(RMS_EPS * (2**32))

print("Writing dynamic config.sh for Bash...")
ATTN_SCALER = int((1.0 / math.sqrt(HEAD_SIZE)) * SCALE)
with open(os.path.join(OUT_DIR, "config.sh"), "w") as f:
    f.write(f"DIM={DIM}\nHIDDEN_DIM={HIDDEN_DIM}\nN_LAYERS={N_LAYERS}\n")
    f.write(f"N_HEADS={N_HEADS}\nN_KV_HEADS={N_KV_HEADS}\nHEAD_SIZE={HEAD_SIZE}\n")
    f.write(f"ATTN_DIM={ATTN_DIM}\nKV_DIM={KV_DIM}\n")
    f.write(f"VOCAB_SIZE={VOCAB_SIZE}\nMAX_SEQ={MAX_SEQ}\nATTN_SCALER={ATTN_SCALER}\n")
    f.write(f"EPS_Q32={EPS_Q32}\n")

def q16_dump_1d(tensor, filename):
    t = (tensor.float() * SCALE).round().long().flatten()
    with open(os.path.join(OUT_DIR, filename), "w") as f:
        f.write(" ".join(map(str, t.tolist())))

def q16_dump_2d(tensor, filename):
    t = (tensor.float() * SCALE).round().long()
    with open(os.path.join(OUT_DIR, filename), "w") as f:
        for row in t:
            f.write(" ".join(map(str, row.tolist())) + "\n")

def permute_reverse(w, n_heads, dim1, dim2):
    return w.view(n_heads, 2, dim1 // n_heads // 2, dim2).transpose(1, 2).reshape(dim1, dim2)

print("Casting massive embeddings to 2D disk-streaming files...")
q16_dump_2d(sd["model.embed_tokens.weight"], "w_emb.txt")
q16_dump_2d(sd["lm_head.weight"], "w_cls.txt")
q16_dump_1d(sd["model.norm.weight"], "w_norm_final.txt")

print("Casting layer weights...")
for i in range(N_LAYERS):
    prefix = f"model.layers.{i}."
    w_q = permute_reverse(sd[prefix+"self_attn.q_proj.weight"], N_HEADS, ATTN_DIM, DIM)
    w_k = permute_reverse(sd[prefix+"self_attn.k_proj.weight"], N_KV_HEADS, KV_DIM, DIM)
    w_v = sd[prefix+"self_attn.v_proj.weight"]
    w_o = sd[prefix+"self_attn.o_proj.weight"]
    
    q16_dump_1d(sd[prefix+"input_layernorm.weight"], f"w_rms_att_{i}.txt")
    q16_dump_1d(sd[prefix+"post_attention_layernorm.weight"], f"w_rms_ffn_{i}.txt")
    q16_dump_1d(w_q, f"w_q_{i}.txt")
    q16_dump_1d(w_k, f"w_k_{i}.txt")
    q16_dump_1d(w_v, f"w_v_{i}.txt")
    q16_dump_1d(w_o, f"w_o_{i}.txt")
    q16_dump_1d(sd[prefix+"mlp.gate_proj.weight"], f"w_w1_{i}.txt")
    q16_dump_1d(sd[prefix+"mlp.down_proj.weight"], f"w_w2_{i}.txt")
    q16_dump_1d(sd[prefix+"mlp.up_proj.weight"], f"w_w3_{i}.txt")

print("Precomputing Integer RoPE...")
rope_cos, rope_sin = [], []
for pos in range(MAX_SEQ):
    for i in range(0, HEAD_SIZE, 2):
        freq = 1.0 / (ROPE_THETA ** (i / HEAD_SIZE))
        val = pos * freq
        rope_cos.append(int(math.cos(val) * SCALE))
        rope_sin.append(int(math.sin(val) * SCALE))

with open(os.path.join(OUT_DIR, "rope_cos.txt"), "w") as f: f.write(" ".join(map(str, rope_cos)))
with open(os.path.join(OUT_DIR, "rope_sin.txt"), "w") as f: f.write(" ".join(map(str, rope_sin)))

print("Forging hex tokenizer...")
with open(os.path.join(OUT_DIR, "vocab.txt"), "w") as f:
    vocab_dict = {v: k for k, v in tok.get_vocab().items()}
    for i in range(VOCAB_SIZE):
        s = vocab_dict[i].replace('Ġ', ' ').replace('Ċ', '\n') if i in vocab_dict else ""
        hx = binascii.hexlify(s.encode('utf-8', errors='ignore')).decode('ascii')
        f.write(f"{hx}\n")

print("Export Finished! You can now execute the Bash script.")
