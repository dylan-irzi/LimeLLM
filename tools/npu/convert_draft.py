"""Convierte google/gemma-4-E2B-it-assistant a GGUF sin torch ni transformers.

python -I convert_draft.py LLAMA/gguf-py CARPETA_HF SALIDA.gguf [bf16|q8_0|q4_0] [tipo del vocabulario]

El GGUF no lleva vocabulario: los identificadores son los del modelo grande.
Metadatos equivalentes a Gemma4AssistantModel en conversion/gemma.py de llama.cpp.
"""
import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import gguf
import numpy as np

src, out = Path(sys.argv[2]), sys.argv[3]
kind = gguf.GGMLQuantizationType[(sys.argv[4] if len(sys.argv) > 4 else "q8_0").upper()]
words = gguf.GGMLQuantizationType[sys.argv[5].upper()] if len(sys.argv) > 5 else kind
cfg = json.loads((src / "config.json").read_text())
t = cfg["text_config"]
full, swa = t["rope_parameters"]["full_attention"], t["rope_parameters"]["sliding_attention"]
assert cfg["model_type"] == "gemma4_assistant" and full["rope_type"] == "proportional"
layers = t["num_hidden_layers"]

w = gguf.GGUFWriter(out, "gemma4-assistant")
w.add_type(gguf.GGUFType.MODEL)
w.add_name("Gemma 4 E2B it assistant")
w.add_license("apache-2.0")
w.add_file_type(gguf.LlamaFileType["MOSTLY_" + kind.name])
w.add_context_length(t["max_position_embeddings"])
w.add_embedding_length(t["hidden_size"])
w.add_embedding_length_out(cfg["backbone_hidden_size"])
w.add_embedding_length_per_layer_input(0)
w.add_block_count(layers)
w.add_nextn_predict_layers(layers)
w.add_feed_forward_length(t["intermediate_size"])
w.add_head_count(t["num_attention_heads"])
w.add_head_count_kv(t["num_key_value_heads"])
w.add_layer_norm_rms_eps(t["rms_norm_eps"])
w.add_key_length(t["global_head_dim"])
w.add_value_length(t["global_head_dim"])
w.add_key_length_swa(t["head_dim"])
w.add_value_length_swa(t["head_dim"])
w.add_rope_dimension_count(t["global_head_dim"])
w.add_rope_dimension_count_swa(t["head_dim"])
w.add_rope_freq_base(full["rope_theta"])
w.add_rope_freq_base_swa(swa["rope_theta"])
w.add_sliding_window(t["sliding_window"])
w.add_sliding_window_pattern([x == "sliding_attention" for x in t["layer_types"]])
w.add_shared_kv_layers(t["num_kv_shared_layers"])
w.add_vocab_size(t["vocab_size"])
w.add_tokenizer_model("no_vocab")

fixed = {
    "model.embed_tokens.weight": "token_embd.weight",
    "model.norm.weight": "output_norm.weight",
    "pre_projection.weight": "nextn.pre_projection.weight",
    "post_projection.weight": "nextn.post_projection.weight",
}
block = {
    "input_layernorm.weight": "attn_norm.weight",
    "layer_scalar": "layer_output_scale.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "post_attention_layernorm.weight": "post_attention_norm.weight",
    "pre_feedforward_layernorm.weight": "ffn_norm.weight",
    "post_feedforward_layernorm.weight": "post_ffw_norm.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.q_proj.weight": "attn_q.weight",
}
# Solo giran las primeras parejas; 1e30 deja fijas las demás.
half = t["global_head_dim"] // 2
turn = int(half * full["partial_rotary_factor"])
w.add_tensor("rope_freqs.weight", np.array([1.0] * turn + [1e30] * (half - turn), np.float32))

path = src / "model.safetensors"
with path.open("rb") as f:
    size = struct.unpack("<Q", f.read(8))[0]
    head = json.loads(f.read(size))
raw = np.memmap(path, np.uint8, "r", 8 + size)
for name, info in head.items():
    if name == "__metadata__":
        continue
    a, b = info["data_offsets"]
    # Cabeza por grupos (draft_head.hpp). Van como metadatos porque llama.cpp a1798ca
    # reconoce los tensores masked_embd_* pero falla al cargarlos.
    if name == "masked_embedding.token_ordering":
        w.add_array("edgecore.draft.order", raw[a:b].view(np.int64).tolist())
        continue
    assert info["dtype"] == "BF16", name
    data = (raw[a:b].view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(info["shape"])
    if name == "masked_embedding.centroids.weight":
        w.add_array("edgecore.draft.centroids", data.ravel().tolist())
        continue
    if name in fixed:
        new = fixed[name]
    else:
        n, rest = name.removeprefix("model.layers.").split(".", 1)
        new = f"blk.{n}.{block[rest]}"
    if data.ndim == 2:
        q = words if new == "token_embd.weight" else kind
        w.add_tensor(new, gguf.quants.quantize(data, q), raw_dtype=q)
    else:
        w.add_tensor(new, data)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
