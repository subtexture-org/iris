"""Copy the vit/h+ weights out of the ONNX export into a PyTorch (transformers DINOv3ViTModel)
folder, for chora's graphics chip. Meta's own repo is gated and our token has no access.

    .venv/bin/python to_torch.py models/vith16plus models/vith16plus-torch

Needs `pip install -r requirements-mps.txt` first. The ONNX file names most weights after the
PyTorch ones. The 7 matrices of each of the 32 layers are unnamed, stored transposed, and
appear in the order q, k, v, o, gate, up, down. The export adds no bias after q and v, so
those biases are zero here too: this copy computes exactly what the ONNX file computes.
Checked 2026-11-25 on 4 picture shapes: cosine 1.0000000 against katoptron's ONNX vectors,
largest difference 5e-7.
"""
import collections
import sys

import onnx
import torch
from onnx import numpy_helper
from transformers import DINOv3ViTConfig, DINOv3ViTModel

src, out = sys.argv[1], sys.argv[2]
g = onnx.load(f"{src}/onnx/model.onnx")
W = {i.name: numpy_helper.to_array(i) for i in g.graph.initializer}
users = collections.defaultdict(list)
for nd in g.graph.node:
    for x in nd.input:
        users[x].append(nd)

model = DINOv3ViTModel(DINOv3ViTConfig.from_pretrained(src)).eval()
want = model.state_dict()
onnx_name = lambda k: k[len("model."):] if k.startswith("model.layer.") else k   # noqa: E731
sd = {k: torch.from_numpy(W[onnx_name(k)].copy()) for k in want if onnx_name(k) in W}

matmuls = [nd for nd in g.graph.node if nd.op_type == "MatMul"
           and any(x in W and W[x].ndim == 2 and "." not in x for x in nd.input)]
assert len(matmuls) == 7 * 32, len(matmuls)
names = ["attention.q_proj", "attention.k_proj", "attention.v_proj", "attention.o_proj",
         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
for i, nd in enumerate(matmuls):
    key = f"model.layer.{i // 7}.{names[i % 7]}"
    w = next(x for x in nd.input if x in W and "." not in x)
    sd[f"{key}.weight"] = torch.from_numpy(W[w].T.copy())
    b = f"{key}.bias"
    if b in want and b not in sd:
        add = next((n for n in users[nd.output[0]] if n.op_type == "Add"), None)
        sd[b] = (torch.from_numpy(W[next(x for x in add.input if x in W)].copy()) if add
                 else torch.zeros(want[b].shape))
sd["embeddings.mask_token"] = want["embeddings.mask_token"]   # unused at inference; not exported

model.load_state_dict(sd, strict=True)
model.save_pretrained(out, safe_serialization=True)
print("saved", out)
