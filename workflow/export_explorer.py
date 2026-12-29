"""Build the offline handbook's bounded reference slices. Never runs RunQ.

From an installed research checkout, run python3 workflow/export_explorer.py.
Only the files referenced by the four frozen configurations are read. Existing
checksums are mandatory; paths on the build machine never enter the export.
"""
import argparse
import base64
import csv
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/data"
BLOCK = 1024 * 1024
MODEL = "model/llama3_2_3b_instruct_q8.bin"
IDS = ("static_kv8", "static_kv10", "direct24_kv8", "direct24_kv10")


def read(path):
    return json.loads((ROOT / path).read_bytes())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def b64(data):
    return base64.b64encode(data).decode("ascii")


def emit(name, payload):
    raw = json.dumps(payload, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    (OUT / (name + ".js")).write_text(
        '/* Built with Llama. See Notice.txt and notices/ in the source tree. */\n'
        'window.RunQAssets[' + json.dumps(name) + ']=' + raw + ';\n', encoding="utf-8")


def examine(path, reference):
    complete = hashlib.sha256()
    pieces = []
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(BLOCK), b""):
            complete.update(chunk)
            pieces.append(hashlib.sha256(chunk).hexdigest())
    require(complete.hexdigest() == reference, "Input differs from manifest: " + path.name)
    return pieces


def sample(f, start, count):
    f.seek(start)
    data = f.read(count)
    require(len(data) == count, "Incomplete reference slice")
    return b64(data)


def weight_samples(checkpoint, layout):
    result = {}
    with checkpoint.open("rb") as f:
        for key, spec in layout["entries"].items():
            n = spec["columns"]
            if "layer_stride" not in spec:
                # RMS gains have a single float vector at each site, not a Q8 plane.
                result[key] = [sample(f, spec["offset"] + i*n*4, n*4) for i in range(spec["rows"])]
            else:
                result[key] = [
                    [sample(f, spec["offset"] + i*spec["layer_stride"], n),
                     sample(f, spec["scale_offset"] + i*spec["layer_stride"], n//64*4)]
                    for i in range(spec["layers"])]
    return result


def coefficient_samples(path):
    # Preserve the bytes for *every* field or plane of row zero. The client
    # chooses the deployed field using the same selector as the C edition.
    header, layers, rows, groups, width, planes = {
        "wo.bin": (8, 28, 3072, 48, 16, 1),
        "w2.bin": (4, 28, 3072, 128, 4, 3),
        "embedding.bin": (16, 1, 128256, 48, 8, 1),
        "classifier.bin": (16, 1, 128256, 48, 4, 3),
    }[path.name]
    stride = width*groups
    require(header + layers*rows*stride*planes == path.stat().st_size, "Bad plane count")
    with path.open("rb") as f:
        return [[sample(f, header + (p*layers + l)*rows*stride, stride)
                 for l in range(layers)] for p in range(planes)]


def small_table(path, data):
    text = data.decode("utf-8")
    if path.endswith(".txt") and not path.endswith("final_norm.txt"):
        return [line.split() for line in text.splitlines() if line.strip()]
    return list(csv.reader(io.StringIO(text)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT, help="installed model and coefficient root")
    parser.add_argument("--checkpoint", type=Path, help="override the Q8 file location")
    args = parser.parse_args()
    required = read("assets/required.json")
    hashes = read("decoder/bindings.json")["sha256"]
    layout = read("rtl/checkpoint_layout.json")
    checkpoint = args.checkpoint or args.inputs / MODEL
    names = set()
    for key in IDS:
        cfg = read("decoder/configs/" + key + ".json")
        require(cfg["checkpoint"] == MODEL, "Unexpected checkpoint")
        for value in {**cfg["arguments"], **cfg["environment"]}.values():
            if value.startswith("decoder/params/"):
                names.add(value)
    require({x for x in required if x.startswith("decoder/")} <= names, "Unbound coefficient file")
    chunks = {MODEL: examine(checkpoint, required[MODEL]["sha256"])}
    coeff, text, banks = {}, {}, {}
    for name in sorted(names):
        if name in required:
            p = args.inputs / name
            chunks[name] = examine(p, required[name]["sha256"])
            coeff[name] = coefficient_samples(p)
        else:
            data = (ROOT / name).read_bytes()
            require(hashlib.sha256(data).hexdigest() == hashes[name], "Modified parameter: " + name)
            if name.endswith(".bin"):
                banks[name] = b64(data)
            else:
                text[name] = small_table(name, data)
    OUT.mkdir(parents=True, exist_ok=True)
    emit("weights", {"layout": layout["entries"], "slices": weight_samples(checkpoint, layout),
                     "coeff": coeff, "block": BLOCK, "chunks": chunks})
    emit("tables", text)
    for name, payload in banks.items():
        key = Path(name).stem
        if key == "silu":
            key += "-" + Path(name).parent.name
        emit(key, payload)
    print(len(names), "parameter files,", len(chunks), "block indexes,", len(banks), "lookup banks")


if __name__ == "__main__":
    main()
