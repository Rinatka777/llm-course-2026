"""Size of each part of a safetensors weight file, read from its header only.

    python3 scripts/weights_by_part.py PATH/model.safetensors > results/batch/weights-by-part.txt

The "model.language_model" row is the transformer layers; the token
embeddings are their own row.
"""
import collections
import json
import struct
import sys

f = open(sys.argv[1], "rb")
n = struct.unpack("<Q", f.read(8))[0]
header = json.loads(f.read(n))
size = collections.Counter()
for name, t in header.items():
    if name == "__metadata__":
        continue
    a, b = t["data_offsets"]
    parts = name.split(".")
    key = ".".join(parts[:3]) if "layers" not in parts else ".".join(parts[:parts.index("layers")])
    size[key] += b - a
print("Qwen/Qwen3.5-2B@15852e8c, bytes per tensor group, from the safetensors header")
for k, v in sorted(size.items(), key=lambda x: -x[1]):
    print(f"{v/1e9:7.3f} GB  {k}")
print(f"{sum(size.values())/1e9:7.3f} GB  total")
