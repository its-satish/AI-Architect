"""Exact prompt draft from PyTorch code via torch.fx (M2 "From code").

The user's code is executed in a separate, isolated Python process
(`python -I -m archdiag.fxdraft`, JSON on stdin/stdout, with a timeout) so a
broken or slow model never takes the server down. In that process:

  1. the code is exec'd; the model is `model = ...` if the code defines one,
     otherwise the root nn.Module class (one no other class refers to) built
     with no arguments;
  2. `torch.fx.symbolic_trace` gives the exact call graph; standard torch.nn
     layers are leaves; function calls (+, torch.cat, *, @, F.relu ...) carry
     their module path in `nn_module_stack`;
  3. top-level children become MODULEs (runs of loose top-level layers are
     grouped as stem / stage / head); identical repeated blocks in a
     ModuleList/Sequential collapse to the first one + `repeat: N`;
  4. view/reshape/getattr/... are transparent: the graph is contracted over
     them, so flows connect only drawn elements; for `+` / `cat` the earlier
     input is drawn as a skip arrow (`-->`);
  5. with an example input shape, ShapeProp adds `[dims=...]`.

The result is a prompt in the normal template format; it is linted by the
caller like any other prompt.
"""
from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from collections import OrderedDict

OPS = {"add": "add", "iadd": "add", "cat": "concat", "concat": "concat", "mul": "mul", "imul": "mul",
       "matmul": "matmul", "bmm": "matmul", "softmax": "softmax", "sigmoid": "sigmoid", "tanh": "tanh"}
BINARY = {"add", "mul", "matmul", "concat"}
FUNC_LAYERS = {"relu": "ReLU", "relu_": "ReLU", "gelu": "GELU", "silu": "SiLU", "leaky_relu": "LeakyReLU",
               "elu": "ELU", "dropout": "Dropout", "layer_norm": "LayerNorm", "batch_norm": "BatchNorm",
               "max_pool2d": "MaxPool", "avg_pool2d": "AvgPool", "adaptive_avg_pool2d": "Global Average Pool",
               "interpolate": "Upsample", "linear": "Linear", "conv2d": "Conv2D", "embedding": "Embedding",
               "log_softmax": "LogSoftmax", "normalize": "L2 Normalize", "scaled_dot_product_attention":
               "Scaled Dot-Product Attention"}


# ------------------------------------------------------------ helpers --

KEEP = ["ResNet", "DenseNet", "MobileNet", "EfficientNet", "UNet", "ViT", "DeiT", "Swin", "BERT", "GPT",
        "LSTM", "BiLSTM", "GRU", "MLP", "CNN", "RNN", "GAN", "VAE", "GNN", "GCN", "FPN", "SE", "CBAM", "ASPP",
        "YOLO", "DETR", "LayerNorm", "BatchNorm", "GroupNorm", "ReLU", "GELU", "SiLU", "QKV", "FFN"]


def _camel(name: str) -> str:
    """BasicBlock -> Basic Block, TinyViT -> Tiny ViT, SmallResNet -> Small ResNet."""
    keep = {}
    for i, k in enumerate(sorted(KEEP, key=len, reverse=True)):
        if k in name:
            ph = f"<{i}>"
            name = name.replace(k, ph)
            keep[ph] = k
    s = re.sub(r"(?<=[a-z>])(?=[A-Z<])|(?<=[A-Z])(?=[A-Z][a-z])", " ", name)
    for ph, k in keep.items():
        s = s.replace(ph, k)
    return " ".join(s.replace("_", " ").split()) or name


def _ident(s: str, fallback: str = "m") -> str:
    s = re.sub(r"[^A-Za-z0-9_]", "_", s).strip("_")
    if not s or not s[0].isalpha():
        s = f"{fallback}{s}"
    return s


def _k(v):
    if isinstance(v, (tuple, list)):
        return str(v[0]) if len(set(v)) == 1 else "x".join(map(str, v))
    return str(v)


def describe(m) -> str:
    """Prompt text for a torch.nn leaf: type + parameters (the parser splits them)."""
    import torch.nn as nn
    n = type(m).__name__
    if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
        d = n[-2]
        g = f" g{m.groups}" if m.groups > 1 else ""
        return f"Conv{d}D {m.in_channels}->{m.out_channels} k{_k(m.kernel_size)} s{_k(m.stride)}{g}"
    if isinstance(m, (nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)):
        return f"ConvTranspose{n[-2]}D {m.in_channels}->{m.out_channels} k{_k(m.kernel_size)} s{_k(m.stride)}"
    if isinstance(m, nn.Linear):
        return f"Linear {m.in_features}->{m.out_features}"
    if isinstance(m, (nn.LSTM, nn.GRU, nn.RNN)):
        base = {"LSTM": "LSTM", "GRU": "GRU", "RNN": "RNN"}[n]
        layers = f" x{m.num_layers}" if m.num_layers > 1 else ""
        return f"{'Bi' if m.bidirectional else ''}{base} {m.input_size}->{m.hidden_size}{layers}"
    if isinstance(m, nn.MultiheadAttention):
        return f"Multi-Head Attention h={m.num_heads}"
    if isinstance(m, nn.Embedding):
        return f"Embedding {m.num_embeddings}->{m.embedding_dim}"
    if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
        return "BatchNorm"
    if isinstance(m, (nn.Dropout, nn.Dropout2d)):
        return f"Dropout p={m.p:g}"
    if isinstance(m, (nn.MaxPool1d, nn.MaxPool2d, nn.MaxPool3d)):
        return f"MaxPool k{_k(m.kernel_size)}"
    if isinstance(m, (nn.AvgPool1d, nn.AvgPool2d)):
        return f"AvgPool k{_k(m.kernel_size)}"
    if isinstance(m, (nn.AdaptiveAvgPool1d, nn.AdaptiveAvgPool2d)):
        return "Global Average Pool" if m.output_size in (1, (1, 1)) else f"Adaptive Avg Pool {_k(m.output_size)}"
    if isinstance(m, (nn.AdaptiveMaxPool1d, nn.AdaptiveMaxPool2d)):
        return "Global Max Pool" if m.output_size in (1, (1, 1)) else f"Adaptive Max Pool {_k(m.output_size)}"
    if isinstance(m, nn.Upsample):
        return f"Upsample x{m.scale_factor:g}" if isinstance(m.scale_factor, (int, float)) else "Upsample"
    if isinstance(m, nn.TransformerEncoder):
        return f"Transformer Encoder x{m.num_layers}"
    if isinstance(m, nn.TransformerDecoder):
        return f"Transformer Decoder x{m.num_layers}"
    if isinstance(m, nn.TransformerEncoderLayer):
        return "Transformer Encoder Layer"
    if isinstance(m, nn.TransformerDecoderLayer):
        return "Transformer Decoder Layer"
    if isinstance(m, nn.PixelShuffle):
        return f"PixelShuffle x{m.upscale_factor}"
    if type(m).__module__.startswith("torch.nn"):
        return n                                  # LayerNorm, GELU, Identity ... as PyTorch names them
    return _camel(n)


def _dims(meta) -> str:
    tm = meta.get("tensor_meta")
    shape = getattr(tm, "shape", None)
    if shape is None:
        return ""
    s = list(shape)[1:]  # drop batch
    if len(s) == 3:      # C,H,W -> HxWxC
        s = [s[1], s[2], s[0]]
    return "x".join(str(int(v)) for v in s) if s else ""


def _root_class(code: str, classes: dict) -> str | None:
    """The nn.Module class no other module class mentions (last one if several)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    defs = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in classes]
    used = set()
    for d in defs:
        for n in ast.walk(d):
            if isinstance(n, ast.Name) and n.id in classes and n.id != d.name:
                used.add(n.id)
    roots = [d.name for d in defs if d.name not in used]
    return roots[-1] if roots else (defs[-1].name if defs else None)


# ---------------------------------------------------------- the trace --

def trace(code: str, input_shape: str = "") -> dict:
    import torch
    import torch.fx
    import torch.nn as nn

    ns: dict = {"__name__": "__draft__"}
    exec(compile(code, "<your code>", "exec"), ns)  # noqa: S102 - the user's own code, isolated process
    model = ns.get("model")
    if not isinstance(model, nn.Module):
        classes = {k: v for k, v in ns.items() if isinstance(v, type) and issubclass(v, nn.Module)
                   and getattr(v, "__module__", "") == "__draft__"}
        name = _root_class(code, classes)
        if not name:
            raise ValueError("no nn.Module class found in the code")
        try:
            model = classes[name]()
        except TypeError as e:
            raise ValueError(f"`{name}()` needs arguments ({e}); add a line like `model = {name}(...)` "
                             "at the end of the code") from None
    model.eval()
    gm = torch.fx.symbolic_trace(model)
    graph = list(gm.graph.nodes)

    shape_note = ""
    if input_shape.strip():
        try:
            dims = [int(x) for x in re.split(r"[x×, ]+", input_shape.strip()) if x]
            from torch.fx.passes.shape_prop import ShapeProp
            ShapeProp(gm).propagate(torch.zeros(*dims))
        except Exception as e:  # shapes are optional
            shape_note = f"shape propagation failed: {e}"

    def sub(path):
        try:
            return model.get_submodule(path) if path else model
        except AttributeError:
            return None

    # --- repeated blocks: ModuleList/Sequential of >=2 identical composite modules
    def repeat_info(path: str):
        """-> (container path, index, count) for the outermost collapsible repeat in `path`."""
        parts = path.split(".") if path else []
        for i in range(1, len(parts)):
            if parts[i].isdigit():
                cont = sub(".".join(parts[:i]))
                if isinstance(cont, (nn.ModuleList, nn.Sequential)) and len(cont) >= 2:
                    kids = list(cont.children())
                    if len({type(k) for k in kids}) == 1 and any(True for _ in kids[0].children()):
                        return ".".join(parts[:i]), int(parts[i]), len(kids)
        return None

    def mpath(n) -> str:
        if n.op == "call_module":
            return n.target
        st = n.meta.get("nn_module_stack") or {}
        return list(st.keys())[-1] if st else ""

    # --- classify nodes
    info = {}
    for n in graph:
        path = mpath(n)
        kind, label = "skip", ""
        if n.op == "placeholder":
            kind, label = "input", _camel(n.name)
        elif n.op == "output":
            kind, label = "output", "Output"
        elif n.op == "call_module":
            kind, label = "comp", describe(sub(n.target))
        elif n.op in ("call_function", "call_method"):
            fname = n.target if isinstance(n.target, str) else getattr(n.target, "__name__", "")
            fname = fname.strip("_") if fname.startswith("__") else fname
            if fname in OPS:
                node_in = [a for a in n.all_input_nodes]
                if OPS[fname] not in BINARY or len(node_in) >= 2:
                    kind, label = "op", OPS[fname]
            elif fname in FUNC_LAYERS:
                kind, label = "comp", FUNC_LAYERS[fname]
        rep = repeat_info(path) if path else None
        if rep and rep[1] > 0 and kind in ("comp", "op"):
            kind = "skip"                       # later copies of a repeated block are folded into the first
        info[n] = {"kind": kind, "label": label, "path": path, "rep": rep}

    # --- module assignment
    top_children = dict(model.named_children())

    def is_leaf(m):
        return not any(True for _ in m.children())

    kept = [n for n in graph if info[n]["kind"] in ("comp", "op")]
    order = {n: i for i, n in enumerate(graph)}
    group_of: dict = {}
    loose_runs: list[list] = []
    prev_loose = False
    for n in kept:
        top = info[n]["path"].split(".")[0] if info[n]["path"] else ""
        composite = top in top_children and not is_leaf(top_children[top])
        if len(top_children) == 0 or not any(not is_leaf(m) for m in top_children.values()):
            composite = False
        if composite:
            group_of[n] = top
            prev_loose = False
        else:
            if not prev_loose:
                loose_runs.append([])
            loose_runs[-1].append(n)
            prev_loose = True

    composite_tops = [t for t, m in top_children.items() if not is_leaf(m)]
    seen_tops: list[str] = []
    for n in kept:
        g = group_of.get(n)
        if g and g not in seen_tops:
            seen_tops.append(g)
    loose_names = {}
    for i, run in enumerate(loose_runs):
        first = order[run[0]]
        before = [t for t in seen_tops if any(order[k] < first for k in kept if group_of.get(k) == t)]
        after = [t for t in seen_tops if any(order[k] > first for k in kept if group_of.get(k) == t)]
        if not composite_tops:
            gid, gname = _ident(type(model).__name__.lower(), "net"), _camel(type(model).__name__)
        elif not before:
            gid, gname = "stem", "Stem"
        elif not after:
            gid, gname = "head", "Head"
        else:
            gid, gname = f"stage{i + 1}", f"Stage {i + 1}"
        while gid in top_children and gid not in loose_names.values():
            gid += "_"
        loose_names[i] = gid
        for n in run:
            group_of[n] = gid
        loose_names[f"name:{gid}"] = gname

    # module order = first appearance
    modules: "OrderedDict[str, dict]" = OrderedDict()
    for n in kept:
        g = group_of[n]
        if g not in modules:
            if g in top_children and not is_leaf(top_children[g]):
                m = top_children[g]
                name = _camel(type(m).__name__)
                if isinstance(m, (nn.ModuleList, nn.Sequential)) and len(m):
                    name = _camel(type(next(iter(m.children()))).__name__)
            else:
                name = loose_names.get(f"name:{g}", _camel(g))
            modules[g] = {"id": _ident(g, "m"), "name": name, "comps": OrderedDict(), "ops": {},
                          "edges": [], "repeat": 1}

    # repeat badge: the whole module is one collapsed container, or all its components sit in one
    for g, mod in modules.items():
        reps = {info[n]["rep"][0]: info[n]["rep"][2] for n in kept if group_of[n] == g and info[n]["rep"]}
        members = [n for n in kept if group_of[n] == g]
        if len(reps) == 1:
            cont, count = next(iter(reps.items()))
            if all(info[n]["rep"] and info[n]["rep"][0] == cont for n in members):
                mod["repeat"] = count

    # element ids inside each module
    elem: dict = {}
    for n in kept:
        mod = modules[group_of[n]]
        if info[n]["kind"] == "op":
            oid = f"op:{info[n]['label']}#{_ident(n.name, 'o')}"
            mod["ops"][oid] = n
            elem[n] = oid
            continue
        path = info[n]["path"]
        rel = path
        g = group_of[n]
        if n.op == "call_module":
            if rel.startswith(g + "."):
                rel = rel[len(g) + 1:]
            rep = info[n]["rep"]
            if rep:                                   # drop the "0." of the folded repeat
                cpath = rep[0][len(g) + 1:] if rep[0].startswith(g + ".") else ""
                rel = rel.replace(f"{cpath}.0." if cpath else "0.", "", 1) if rel else rel
            cid = _ident(rel.split(".")[-1] if rel.count(".") == 0 else rel.replace(".", "_"), "c")
        else:
            cid = _ident(n.name, "f")
        cid = cid.lower() if cid.isupper() else cid
        base, k = cid, 2
        while cid in mod["comps"] or cid in ("in", "out"):
            cid, k = f"{base}{k}", k + 1
        mod["comps"][cid] = (n, info[n]["label"], _dims(n.meta))
        elem[n] = cid

    # --- contracted edges between kept nodes / io
    memo: dict = {}

    def sources(n):
        """Kept (or io) nodes feeding n, looking through transparent nodes."""
        out = []
        for a in n.all_input_nodes:
            if info[a]["kind"] in ("comp", "op", "input"):
                out.append(a)
            else:
                if a not in memo:
                    memo[a] = sources(a)
                out.extend(memo[a])
        return list(dict.fromkeys(out))

    inputs = [n for n in graph if n.op == "placeholder"]
    outputs = [n for n in graph if n.op == "output"]
    connections: list[tuple[str, str]] = []
    for n in kept + outputs:
        srcs = sources(n)
        srcs.sort(key=lambda a: order[a])
        latest = srcs[-1] if srcs else None
        for a in srcs:
            skip = info[n]["kind"] == "op" and info[n]["label"] in ("add", "concat") and a is not latest
            arrow = "-->" if skip else "->"
            ga = group_of.get(a)
            gb = group_of.get(n)
            if ga is not None and ga == gb:
                if a is not n:
                    modules[ga]["edges"].append(f"{elem[a]} {arrow} {elem[n]}")
                continue
            if gb is not None:
                modules[gb]["edges"].append(f"in {arrow} {elem[n]}")
            if ga is not None:
                modules[ga]["edges"].append(f"{elem[a]} -> out")
            src = _ident(a.name, "x") if a.op == "placeholder" else f"{modules[ga]['id']}.out"
            dst = "out" if n.op == "output" else f"{modules[gb]['id']}.in"
            if src.endswith(".out") and dst.endswith(".in") and src[:-4] == dst[:-3]:
                continue
            connections.append((src, dst))

    # --- write the prompt
    title = _camel(type(model).__name__)
    lines = ["## DIAGRAM", f"title: {title}", "kind: neural-network", "direction: LR", "",
             "## INPUTS"]
    for n in inputs:
        d = _dims(n.meta)
        label = "Input" if n.name in ("x", "inp", "input", "inputs") else _camel(n.name).title()
        lines.append(f"- {_ident(n.name, 'x')}: {label}" + (f" [dims={d}]" if d else ""))
    lines.append("")
    for g, mod in modules.items():
        lines.append(f"## MODULE {mod['id']}: {mod['name']}")
        if mod["repeat"] > 1:
            lines.append(f"repeat: {mod['repeat']}")
        lines.append("components:")
        for cid, (n, label, d) in mod["comps"].items():
            lines.append(f"  - {cid}: {label}" + (f" [dims={d}]" if d else ""))
        if not mod["comps"]:
            lines.pop()
        lines.append("flow:")
        for e in dict.fromkeys(mod["edges"]):
            lines.append(f"  {e}")
        lines.append("")
    lines.append("## CONNECTIONS")
    for a, b in dict.fromkeys(connections):
        lines.append(f"- {a} -> {'y' if b == 'out' else b}")
    lines += ["", "## OUTPUTS"]
    out_dims = _dims(outputs[0].meta) if outputs else ""
    if not out_dims and outputs:
        srcs = sources(outputs[0])
        out_dims = _dims(srcs[-1].meta) if srcs else ""
    lines.append("- y: Output" + (f" [dims={out_dims}]" if out_dims else ""))
    stats = {"modules": len(modules), "components": sum(len(m["comps"]) for m in modules.values()),
             "ops": sum(len(m["ops"]) for m in modules.values()), "model": type(model).__name__,
             "parameters": sum(p.numel() for p in model.parameters())}
    return {"ok": True, "prompt": "\n".join(lines) + "\n", "stats": stats, "note": shape_note}


# -------------------------------------------------------- subprocess --

def draft_exact(code: str, input_shape: str = "", timeout: float = 120) -> dict:
    """Run `trace` in an isolated subprocess. Never raises; returns {ok, prompt|error}."""
    try:
        import importlib.util
        if importlib.util.find_spec("torch") is None:
            return {"ok": False, "error": "PyTorch is not installed (run setup.bat again)"}
    except Exception:
        pass
    from pathlib import Path
    root = str(Path(__file__).resolve().parent.parent)
    try:
        r = subprocess.run([sys.executable, "-I", "-c",
                            f"import sys; sys.path.insert(0, {root!r}); from archdiag.fxdraft import _main; _main()"],
                           input=json.dumps({"code": code, "input_shape": input_shape}), capture_output=True,
                           text=True, encoding="utf-8", timeout=timeout,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"tracing took longer than {timeout:.0f} s"}
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return {"ok": False, "error": (r.stderr or r.stdout or "tracing failed").strip()[-600:]}


def _main():
    req = json.loads(sys.stdin.read())
    try:
        res = trace(req["code"], req.get("input_shape", ""))
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        if "symbolically traced variables cannot be used as inputs to control flow" in str(e):
            msg = ("torch.fx cannot trace data-dependent if/for in forward(); the LLM draft is used instead. "
                   f"({msg})")
        res = {"ok": False, "error": msg[:800]}
    sys.stdout.write("\n" + json.dumps(res) + "\n")


if __name__ == "__main__":
    _main()
