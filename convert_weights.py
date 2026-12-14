import os, re
import numpy as np
import torch
import timm

def _read_varint(buf, index):
    shift, value = 0, 0
    while True:
        byte = buf[index]
        index += 1
        value |= (byte & 0x7F) << shift
        if byte < 128:
            return value, index
        shift += 7

def _parse_tensor(chunk):
    index, dims, dtype, raw = 0, [], None, None
    while index < len(chunk):
        key, index = _read_varint(chunk, index)
        field, wire = key >> 3, key & 7
        if wire == 0:
            val, index = _read_varint(chunk, index)
            if field == 1: dims.append(int(val))
        elif wire == 2:
            length, index = _read_varint(chunk, index)
            blob = chunk[index : index + length]
            index += length
            if field == 2: dtype = blob.decode()
            elif field == 3: raw = blob
    return tuple(dims), dtype, raw

def _parse_parameter(message):
    index, name, dims, dtype, raw = 0, None, None, None, None
    while index < len(message):
        key, index = _read_varint(message, index)
        field, wire = key >> 3, key & 7
        if wire == 0:
            _, index = _read_varint(message, index)
            continue
        length, index = _read_varint(message, index)
        chunk = message[index : index + length]
        index += length
        if field == 1 and name is None: name = chunk.decode()
        elif field == 2: dims, dtype, raw = _parse_tensor(chunk)
    return name, dims, dtype, raw

def load_mindspore_ckpt(path):
    data = open(path, "rb").read()
    index, tensors = 0, []
    while index < len(data):
        key, index = _read_varint(data, index)
        length, index = _read_varint(data, index)
        tensors.append(_parse_parameter(data[index : index + length]))
        index += length
    return tensors

def mindspore_convnext_to_timm(name):
    name = name.replace(".beta", ".bias")
    name = re.sub(r"\.gamma$", ".weight", name)
    name = name.replace(".gamma_", ".gamma")
    if name.startswith("norm."): return "head." + name
    if name.startswith("classifier."): return name.replace("classifier.", "head.fc.")
    if name.startswith("feature.0."): return name.replace("feature.0.", "stem.")
    m = re.match(r"^feature\.([1357])\.(\d+)\.(.+)$", name)
    if m: rest = m.group(3).replace("dwconv.", "conv_dw.").replace("pwconv1.", "mlp.fc1.").replace("pwconv2.", "mlp.fc2."); return f"stages.{int(m.group(1)) // 2}.blocks.{m.group(2)}.{rest}"
    m = re.match(r"^feature\.([246])\.(.+)$", name)
    if m: return f"stages.{int(m.group(1)) // 2}.downsample.{m.group(2)}"
    raise KeyError(f"Unmapped: {name}")

def convert_ckpt(src, dst):
    np_map = {"Float32": np.float32, "Int32": np.int32, "Float16": np.float16}
    mapped = {}
    for name, dims, dtype, raw in load_mindspore_ckpt(src):
        if not dims or dims == (0,) or name.startswith(("moments.", "moment1.", "moment2.", "adam_", "global_step", "learning_rate", "beta1_power", "beta2_power")): continue
        arr = np.frombuffer(raw, dtype=np_map[dtype]).reshape(dims).copy()
        mapped[mindspore_convnext_to_timm(name)] = torch.from_numpy(arr)

    model = timm.create_model("convnext_tiny_384_in22ft1k", pretrained=False, num_classes=1)
    ms_dict = model.state_dict()
    loadable = {k: v.to(dtype=ms_dict[k].dtype) for k, v in mapped.items() if k in ms_dict}
    model.load_state_dict(loadable, strict=True)
    torch.save(model.state_dict(), dst)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(1, 3, 384, 384))
    print(f"[OK] {src} -> {dst} ({len(loadable)} tensors, out={float(out):.4f})")

if __name__ == "__main__":
    for s, d in [
        ("./weights/convnext_22k_ft1k_from_torch.ckpt", "./weights/convnext_22k_ft1k_pytorch.pth"),
        ("./weights/model1_3000.ckpt", "./weights/model1_3000_pytorch.pth"),
        ("./weights/model2_5500.ckpt", "./weights/model2_5500_pytorch.pth"),
    ]:
        if os.path.exists(s): convert_ckpt(s, d)
