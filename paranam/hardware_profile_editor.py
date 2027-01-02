"""Portable, typed editor for the exact native choices recorded by the benchmark."""
import copy
import re
import shlex
import shutil
import uuid
from pathlib import Path

from . import hardware_optimization as opt

BOOL = ((0, "Off"), (1, "On"))
WG = tuple((n, str(n)) for n in (32, 64, 128, 256))
FFT_WG = WG[1:]
def numbers(*values):
    return tuple((n, str(n)) for n in values)

ACOUSTIC = (
    ("Split weight gradient by tap", BOOL),
    ("Tile weight-gradient channels", BOOL),
    ("Samples per gradient thread", ((0,"16 (fixed)"),(1,"Adaptive per layer"),(32,"32"),(64,"64"))),
    ("Transposed weight layout", BOOL),
    ("Shared-memory gradient reduction", BOOL),
    ("Hierarchical gradient reduction", BOOL),
    ("Forward workgroup size", WG),
    ("Vectorized weight reads", BOOL),
    ("Input-gradient workgroup size", WG),
    ("Preactivation-gradient workgroup size", WG),
    ("Tree gradient reduction", BOOL),
    ("Weight-gradient tile rows", numbers(2,4,8)),
    ("Taps per tile group", numbers(1,2)),
    ("Region-specific forward barriers", BOOL),
    ("Cooperative matrix direct weights", BOOL),
    ("Cooperative matrix gradient weight cache", BOOL),
    ("Uniform-buffer weight reads", BOOL),
    ("Vectorized activation reads", BOOL),
    ("Vectorized gradient reads", BOOL),
)
SCHEMAS = {
    "acoustic-v6": ACOUSTIC,
    "acoustic-v5": ACOUSTIC[:16],
    "arithmetic-v3": (("GPU arithmetic", ((0,"FP32"),(1,"Packed FP16"),(2,"Packed FP16 / FP32 accumulation"),(3,"Cooperative Matrix"))),),
    "mrstft-v2": (("FFT 1024 workgroup",FFT_WG),("FFT 2048 workgroup",FFT_WG),("FFT 512 workgroup",FFT_WG),
                   ("Fused overlap-add",BOOL),("Overlap-add workgroup",FFT_WG)),
    "resident-gather": (("Fused audio window extraction",BOOL),("Deferred GPU timing",BOOL)),
    "ir": (("Impulse response convolution",((0,"Direct"),(1,"FFT"))),),
    "dense-v1": (("Dense input cache",BOOL),),
}

def _label(kind,key):
    parts=key.split("|")
    device=parts[0]
    v=parts[-1].split(":")
    try:
        if kind.startswith("acoustic"):
            c,n,b,h,packed,acc,ft,_,_,coop,_,idx=v[3:15]
            arithmetic="Cooperative Matrix" if coop=="1" else ("Packed FP16 / FP32 accumulation" if packed=="1" and acc=="1" else "Packed FP16" if packed=="1" else "FP32")
            return f"{device} · {c}ch, NY {n}, batch {b} · {'16-bit' if h=='1' else '32-bit'} storage · {arithmetic} · GPU {idx} · Acoustic kernels"
        if kind=="arithmetic-v3":
            return f"{device} · {v[2]}ch, NY {v[3]}, batch {v[4]} · GPU {v[8]} · Arithmetic"
        if kind=="mrstft-v2":
            return f"{device} · NY {v[4]}, batch {v[3]} · GPU {v[7]} · MRSTFT ({':'.join(v[8:]) or 'spectral'})"
        if kind=="resident-gather":
            return f"{device} · {v[3]}ch, NY {v[4]}, batch {v[5]} · GPU {v[2]} · Resident audio"
        if kind=="dense-v1":
            return f"{device} · {v[0]} → {v[1]} · Dense"
        if kind=="ir":
            return f"{device} · {v[2]}ch, NY {v[3]}, batch {v[4]}, {v[5]} IR taps · Impulse response"
    except (IndexError,ValueError):
        pass
    return f"{device} · {kind} · {parts[-1]}"

def _filename(kind,key):
    h=14695981039346656037
    for byte in (kind+"|stable-v3|"+key).encode("utf-8"):
        h=((h^byte)*1099511628211)&((1<<64)-1)
    return f"{kind}-{h}.tune"

def _native_records(profile):
    records={}
    folder=opt.root()/profile["generation"]
    for path in sorted(folder.glob("*.tune")):
        match=re.fullmatch(r"(.+)-[0-9]+\.tune",path.name)
        if not match or match[1] not in SCHEMAS:
            continue
        kind=match[1]
        try:
            tokens=shlex.split(path.read_text(encoding="utf-8"))
            key=tokens[0]
            vals=[int(v) for v in tokens[1:]]
            if len(vals)!=len(SCHEMAS[kind]):
                continue
            if kind=="acoustic-v5":
                kind="acoustic-v6"
                vals+= [0,0,0]
            # If a migrated record and current record coexist, prefer the latter.
            ident=(kind,key)
            priority=2 if path.name==_filename(kind,key) else int(match[1]==kind)
            record=dict(kind=kind,key=key,values=vals,label=_label(kind,key),priority=priority)
            if ident not in records or priority>records[ident]["priority"]:
                records[ident]=record
        except (OSError,ValueError,IndexError):
            continue
    return sorted(records.values(),key=lambda r:(r["label"],r["key"]))

def fields(record):
    kind=record["kind"]
    if kind=="cpugrad-cpu":
        schema = (("CPU workers", numbers(*range(1, min(32, record["batch"]) + 1))),)
        if record.get("cpu_isas"):
            schema += (("CPU instruction set", tuple((isa, isa.upper()) for isa in record["cpu_isas"])),)
        if record.get("cpu_amx"):
            schema += (("CPU AMX", BOOL),)
        if record.get("packed"):
            schema += (("CPU activation reuse", BOOL), ("CPU host prefetch", BOOL))
        return schema
    if kind=="cpugrad-gpu":
        options = tuple((opt.CPUGRAD_GPU_OPTIONS[key], ((None, "Default"), (0, "FP32"), (1, "FP16")) if key == "resident_audio_half"
                         else ((None, "Default"), *BOOL))
                        for key in record.get("options", ()))
        modes = record.get("arithmetic_modes", ())
        if modes:
            labels = {"conventional": "Conventional", "packed16": "Packed FP16",
                      "packed_acc32": "Packed FP16 / FP32 accumulation",
                      "cooperative_matrix": "Cooperative matrix"}
            options += (("GPU arithmetic", tuple((mode, labels[mode]) for mode in modes)),)
        if record.get("packed"):
            options += (("GPU host workers", numbers(*range(1, min(32, record["batch"]) + 1))),)
        return (("Uniform weights", BOOL), ("Weight-gradient limit",
                ((0, "Device default"), (32, "32"), (64, "64"), (128, "128"))), *options)
    if kind=="cpu-isa":
        from .fast_cpu_model import _isa_path
        choices=(("baseline","Baseline (AVX2 / NEON)"),("avx512","AVX-512"),("sve","ARM SVE"),("sve2","ARM SVE2"))
        return (("CPU instruction set",tuple(p for p in choices if p[0]=="baseline" or _isa_path(p[0]) is not None)),)
    if kind=="cpu-case":
        return (("Training workers",numbers(*range(1,min(32,record["batch"])+1))),
                ("MRSTFT backend",(("native-audiofft","Native AudioFFT (FP64)"),("native-pffft","Native PFFFT (FP32)"),("numpy","NumPy"))))
    schema=SCHEMAS[kind]
    if kind=="arithmetic-v3":
        v=record["key"].split("|")[-1].split(":")
        if len(v)>=9:
            c=int(v[2])
            allowed={0}|({1} if c==8 else set())|({2} if c in (3,8) else set())|({3} if c>=8 and v[6]=="1" else set())
            return ((schema[0][0],tuple(pair for pair in schema[0][1] if pair[0] in allowed)),)
    return schema

def records(backend,profile):
    if profile.get("engine")=="cpugrad":
        out=[]
        for i,r in enumerate(profile.get("results",[])):
            workload = opt.CPUGRAD_WORKLOAD_LABELS.get(r.get("workload", "static"), "Static")
            label = f"{workload} \u00b7 {r['channels']}ch, NY {r['frames']}, batch {r['batch']}"
            if r.get("packed"):
                label = {"static":"Static", "hyper":"HyperA2", "film":"FiLM"}[r["workload"]]
                label = ("CPU " if backend == "cpu" else "GPU ") + label
            if backend=="cpu":
                isas = [isa for isa in ("baseline", "avx512", "sve", "sve2")
                        if isa in (r.get("cpu_isas") or r.get("cpu_isa_ms") or {})]
                amx = (r.get("cpu_amx_benchmark") or {}).get("status") in ("measured","eligible","below_margin","unstable","not_tested")
                out.append(dict(kind="cpugrad-cpu", key=str(i), batch=r["batch"],
                                label=label, cpu_isas=isas, cpu_amx=amx, packed=r.get("packed",False),
                                values=[r["threads"], *([r.get("cpu_isa", "baseline")] if isas else []),
                                        *([int(r.get("cpu_amx", False))] if amx else []),
                                        *([int(r.get("cpu_options",{}).get("reuse",True)),
                                           int(r.get("cpu_options",{}).get("prefetch",False))] if r.get("packed") else [])]))
            elif r.get("gpu_status") in ("measured","reference"):
                choices = r.get("step_options") or {}
                trials = r.get("option_benchmarks") or {}
                options = [key for key in opt.CPUGRAD_GPU_OPTIONS
                           if (key == "resident_audio_half" or key in choices or (trials.get(key) or {}).get("status") in
                               ("measured", "eligible", "below_margin", "unstable", "confirmation_rejected"))
                           and (key not in ("hyper", "film") or key == r.get("workload"))
                           and (key not in ("adam", "async_adam") or r.get("workload") in ("hyper", "film"))]
                arithmetic = r.get("arithmetic_benchmarks") or {}
                modes = [name for name in opt.GPU_ARITHMETIC_MODES
                         if name != "conventional" and name in arithmetic and arithmetic[name].get("status") != "unavailable"]
                if modes:
                    modes.insert(0, "conventional")
                out.append(dict(kind="cpugrad-gpu", key=str(i), label=label+
                                f" \u00b7 {r.get('device')} \u00b7 {'16' if r.get('half') else '32'} bit",
                                options=options, arithmetic_modes=modes, packed=r.get("packed",False), batch=r["batch"],
                                values=[int(r["uniform"]), r["max_sums"], *(choices.get(key) for key in options),
                                        *([r.get("arithmetic", "conventional")] if modes else []),
                                        *([r.get("host_threads",min(8,r["batch"]))] if r.get("packed") else [])]))
        return out
    if backend=="vulkan":
        return _native_records(profile)
    rows=profile.get("results",[])
    if not rows:
        return []
    out=[dict(kind="cpu-isa",key="isa",label="Fast CPU · CPU instruction set",values=[rows[0].get("isa","baseline") or "baseline"])]
    for i,r in enumerate(rows):
        if type(r.get("workers")) is not int or type(r.get("batch")) is not int or not r.get("fft"):
            continue
        out.append(dict(kind="cpu-case",key=str(i),batch=r["batch"],values=[r["workers"],r["fft"]],
                        label=f"Fast CPU · {r.get('channels')}ch, NY {r.get('frames')}, batch {r['batch']}"))
    return out

def validate(record,values):
    schema=fields(record)
    if len(values)!=len(schema) or any(v not in [p[0] for p in choices] for v,(_,choices) in zip(values,schema)):
        raise ValueError("Invalid choice for "+record["label"])
    if record["kind"]=="acoustic-v6":
        v=record["key"].split("|")[-1].split(":")
        c=int(v[3]); subgroup=int(v[11])
        split,tile=values[:2]; rows,taps=values[11:13]
        if (c==16 and not tile) or (c==3 and tile) or (tile and not split):
            raise ValueError("Channel tiling requires split gradients, and is mandatory for 16 channels / unavailable for 3 channels.")
        if (not tile and (rows!=4 or taps!=1)) or (tile and c%rows):
            raise ValueError("Use 4 tile rows and 1 tap when tiling is off; tiled rows must divide the channel count.")
        if subgroup<32 and not values[4]:
            raise ValueError("Shared-memory gradient reduction is required on this GPU.")

def save(backend,profile,edits):
    """Clone a generation and atomically publish it. Never alter a running job's files."""
    current=opt.load(backend)
    if current is None and profile.get("generation") is None:
        current = profile  # unsaved reference defaults, opened before benchmarking
    elif current is None or current["generation"]!=profile["generation"]:
        raise ValueError("The tuning profile changed. Reopen the editor.")
    available={(r["kind"],r["key"]):r for r in records(backend,current)}
    changes=[]
    for ident,values in edits.items():
        if ident not in available:
            raise ValueError("Unknown configuration")
        r=available[ident]
        if list(values)!=r["values"]:
            validate(r,values)
            changes.append((r,list(values)))
    if not changes:
        return False
    data=copy.deepcopy(current)
    if "benchmark_results" not in data:
        data["benchmark_results"]=copy.deepcopy(data["results"])
    data["manual"]=True
    data["generation"]=uuid.uuid4().hex
    if data.get("engine")=="cpugrad":
        if backend=="vulkan":
            if current.get("generation") is None:
                (opt.root()/data["generation"]).mkdir(parents=True)
            else:
                shutil.copytree(opt.root()/current["generation"],opt.root()/data["generation"])
        for r,vals in changes:
            row=data["results"][int(r["key"])]
            if r["kind"]=="cpugrad-cpu":
                row["threads"] = vals[0]
                if r.get("cpu_isas"):
                    row["cpu_isa"] = vals[1]
                if r.get("cpu_amx"):
                    row["cpu_amx"] = bool(vals[1 + bool(r.get("cpu_isas"))])
                if r.get("packed"):
                    row["cpu_options"] = dict(reuse=bool(vals[-2]), prefetch=bool(vals[-1]))
            else:
                row.update(uniform=bool(vals[0]), max_sums=vals[1])
                if r.get("arithmetic_modes"):
                    row["arithmetic"] = vals[2 + len(r.get("options", ()))]
                if r.get("packed"):
                    row["host_threads"] = vals[-1]
                choices = row.setdefault("step_options", {})
                for key, value in zip(r.get("options", ()), vals[2:]):
                    if value is None:
                        choices.pop(key, None)
                    else:
                        choices[key] = bool(value)
        opt.write_profile(backend,data)
        return True
    if backend=="vulkan":
        folder=opt.root()/data["generation"]
        shutil.copytree(opt.root()/current["generation"],folder)
        for r,vals in changes:
            kind,key=r["kind"],r["key"]
            # The stable name takes precedence over any legacy record.
            quoted='"'+key.replace("\\","\\\\").replace('"','\\"')+'"'
            (folder/_filename(kind,key)).write_text(quoted+" "+" ".join(map(str,vals)),encoding="utf-8")
        saved={r["label"]:r for r in data.get("manual_choices",[])}
        saved.update({r["label"]:dict(label=r["label"],values=vals) for r,vals in changes})
        data["manual_choices"]=list(saved.values())
    else:
        for r,vals in changes:
            if r["kind"]=="cpu-isa":
                for row in data["results"]:
                    row["isa"]=vals[0]
            else:
                data["results"][int(r["key"])].update(workers=vals[0],fft=vals[1])
    opt.write_profile(backend,data)
    return True


def dialog(parent):
    from PySide6.QtWidgets import (QDialog,QDialogButtonBox,QVBoxLayout,QLabel,QComboBox,
                                   QScrollArea,QWidget,QFormLayout,QMessageBox)
    d=QDialog(parent)
    d.setWindowTitle("Edit hardware optimization")
    d.resize(800,600)
    layout=QVBoxLayout(d)
    note=QLabel("Edit tuning choices for local jobs. Manual changes are not performance- or accuracy-benchmarked. "
                "Unsupported native choices fall back to defaults. Run tuning to select choices, Run benchmark to measure speed, or Reset optimization to restore upstream defaults.")
    note.setWordWrap(True); layout.addWidget(note)
    selector=QComboBox()
    cases=[]
    profiles={}
    for backend in ("vulkan","cpu"):
        p=opt.load(backend) or opt.reference_profile(backend)
        if p:
            profiles[backend]=p
            for r in records(backend,p):
                cases.append((backend,r))
                selector.addItem(r["label"])
    if not cases:
        QMessageBox.information(parent,"Hardware optimization","No compatible native hardware configuration is available.")
        return False
    layout.addWidget(selector)
    scroll=QScrollArea();scroll.setWidgetResizable(True);layout.addWidget(scroll)
    edits={b:{} for b in profiles}
    def show(index):
        if index<0: return
        backend,r=cases[index]
        ident=(r["kind"],r["key"])
        values=edits[backend].setdefault(ident,list(r["values"]))
        panel=QWidget();form=QFormLayout(panel)
        for pos,(label,choices) in enumerate(fields(r)):
            combo=QComboBox()
            for value,name in choices: combo.addItem(name,value)
            at=combo.findData(values[pos])
            if at<0:
                combo.addItem(str(values[pos])+" (saved)",values[pos]);at=combo.count()-1
            combo.setCurrentIndex(at)
            combo.currentIndexChanged.connect(lambda _,c=combo,p=pos,v=values:v.__setitem__(p,c.currentData()))
            form.addRow(label,combo)
        scroll.setWidget(panel)
    selector.currentIndexChanged.connect(show)
    show(0)
    buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Save|QDialogButtonBox.StandardButton.Cancel)
    layout.addWidget(buttons)
    saved=[False]
    def apply():
        try:
            # Validate every edited case before publishing either backend.
            for backend,r in cases:
                ident=(r["kind"],r["key"])
                if ident in edits[backend] and edits[backend][ident]!=r["values"]:
                    validate(r,edits[backend][ident])
            for backend,p in profiles.items():
                saved[0]=save(backend,p,edits[backend]) or saved[0]
            d.accept()
        except (OSError,ValueError) as exc:
            QMessageBox.warning(d,"Invalid configuration",str(exc))
    buttons.accepted.connect(apply);buttons.rejected.connect(d.reject)
    d.exec()
    return saved[0]
