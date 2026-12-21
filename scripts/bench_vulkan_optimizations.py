"""Isolated A2 and MRSTFT ablations; JSON results include numerical error.
Run from the root after building native Vulkan. No training captures needed."""
import argparse
import gc
import json
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np

from bench_vulkan_wgrad import weights

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paranam.vulkan_model import VulkanA2, VulkanSpectral, RECEPTIVE_FIELD


def relative(a, b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b), 1e-30))


def measure(fn, repeats):
    ref = fn()
    elapsed = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        elapsed.append(1000*(time.perf_counter()-start))
    return ref, statistics.median(elapsed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--frames", type=int, default=2048)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--channels", type=int, nargs="+", default=[3,8,16])
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rng = np.random.default_rng(42)
    prefix = "PARANAM_VULKAN_"
    results = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def report(**row):
        results.append(row)
        args.output.write_text(json.dumps(results, indent=2)+"\n")
        print(json.dumps(row), flush=True)
    def env(**options):
        for key in ("FP16","PACKED","COOP","AUTOTUNE","DEFER_WGRAD","WGRAD_TILE",
                    "WGRAD_SPLIT","WGRAD_ADAPTIVE","WEIGHT_LAYOUT","WEIGHT_VEC4","WGRAD_S","PROFILE","MRSTFT_RESIDUAL","FUSED_OLA","DX_WG","DPRE_WG","WGRAD_TREE","WGRAD_SHARED","WGRAD_TILE_ROWS","WGRAD_TAP_GROUP","SCOPED_FORWARD","COOP_DIRECT","COOP_DX_CACHE","OLA_WG"):
            os.environ.pop(prefix+key,None)
        os.environ.update({prefix+k:str(v) for k,v in options.items()})
    x = rng.normal(0,.1,(args.batch,args.frames+RECEPTIVE_FIELD)).astype(np.float32)
    y = rng.normal(0,.1,(args.batch,args.frames)).astype(np.float32)
    err = y * .001
    for c in args.channels:
        refs = {}
        for label, opts, base, flag, tolerance in (
            ("fp32", {}, None,0,0),
            ("deferred-off", {"DEFER_WGRAD":0},"fp32",0,1e-4),
            ("split-off", {"WGRAD_SPLIT":0},"fp32",0,1e-4),
            ("tiled", {"WGRAD_TILE":1},"fp32",0,1e-4),
            ("adaptive-chunks", {"WGRAD_ADAPTIVE":1},"fp32",0,1e-4),
            ("chunk-64", {"WGRAD_ADAPTIVE":64},"fp32",0,1e-4),
            ("weight-layout", {"WEIGHT_LAYOUT":1},"fp32",0,1e-4),
            ("readonly-vec4", {"WEIGHT_VEC4":1,"WEIGHT_LAYOUT":1},"fp32",0,1e-4),
            ("adaptive-layout", {"WGRAD_ADAPTIVE":1,"WEIGHT_LAYOUT":1},"fp32",0,1e-4),
            ("backward-workgroups", {"DX_WG":128,"DPRE_WG":32},"fp32",0,1e-4),
            ("parallel-wgrad-tree", {"WGRAD_SHARED":1,"WGRAD_TREE":1},"fp32",0,1e-4),
            ("tile2-tap2", {"WGRAD_TILE":1,"WGRAD_TILE_ROWS":2,"WGRAD_TAP_GROUP":2},"fp32",0,1e-4),
            ("scoped-forward-barriers", {"SCOPED_FORWARD":1},"fp32",0,1e-4),
            ("autotune", {"AUTOTUNE":2},"fp32",0,1e-4),
            ("storage16", {"FP16":1},"fp32",4,.1),
            ("packed", {"FP16":1,"PACKED":2},"storage16",8,.001),
            ("packed32", {"FP16":1,"PACKED":3},"storage16",32,.001),
            ("cooperative", {"FP16":1,"COOP":1},"storage16",16,.001),
            ("cooperative-direct", {"FP16":1,"COOP":1,"COOP_DIRECT":1},"cooperative",16,1e-4),
            ("cooperative-dx-cache", {"FP16":1,"COOP":1,"COOP_DX_CACHE":1},"cooperative",16,1e-4),
        ):
            if (label=="tile2-tap2" and c==3) or (label=="tiled" and c!=8) or (label=="split-off" and c==16) or (label in ("packed","packed32","cooperative","cooperative-direct","cooperative-dx-cache") and c==3) or (label=="packed" and c==16):
                continue
            env(**dict({"FP16":0,"PACKED":0,"COOP":0,"AUTOTUNE":0},**opts))
            if base and base not in refs:
                report(case=label, channels=c, status="unsupported", reason="reference unavailable")
                continue
            try:
                engine=VulkanA2(c,args.frames,args.batch,.01,args.device,activation="Fasttanh")
            except RuntimeError as exc:
                if flag and "16-bit storage" in str(exc):
                    report(case=label, channels=c,status="unsupported",reason=str(exc))
                    continue
                raise
            if flag and not engine.precision_flags & flag:
                report(case=label, channels=c,status="unsupported",precision_flags=engine.precision_flags)
                del engine
                gc.collect()
                continue
            w=weights(engine.count,c,args.batch)
            start=time.perf_counter()
            pred,fwd=measure(lambda:engine.forward(w,x),args.repeats)
            grad,bwd=measure(lambda:engine.backward(err),args.repeats)
            if not (np.isfinite(grad).all() and np.isfinite(pred).all()):
                raise RuntimeError(f"Nonfinite {label} C={c}")
            refs[label]=(pred,grad,fwd+bwd)
            row=dict(case=label,channels=c,device=engine.device,driver=engine.driver,
                     precision_flags=engine.precision_flags,kernel_config=engine.kernel_config(),forward_ms=fwd,backward_ms=bwd)
            if base:
                a,b,t=refs[base]
                row.update(reference=base,forward_error=relative(pred,a),gradient_error=relative(grad,b),speedup=t/(fwd+bwd))
                row["status"]="pass" if max(row["forward_error"],row["gradient_error"])<=tolerance else "regression"
            else:
                row["status"]="reference"
            report(**row)
            del engine
            gc.collect()
        env(FP16=0,AUTOTUNE=0)
        for taps, active in ((0,args.batch),(0,max(1,args.batch-1)),(17,max(1,args.batch-1))):
            tail=max(0,taps-1)
            engine=VulkanA2(c,args.frames+tail,args.batch,.01,args.device,ir_taps=taps)
            xx=np.pad(x,((0,0),(tail,0)))
            xx[active:]=xx[active-1]
            w=weights(engine.count,c,1)[0]
            ww=np.repeat(w[None],args.batch,axis=0)
            h=rng.normal(0,.02,tail).astype(np.float32)
            factor=2/(args.frames*active)
            from paranam.trainable_ir import forward, backward
            def reference():
                raw=engine.forward(ww,xx)
                pred=np.stack([forward(r,h) for r in raw]) if taps else raw
                e=(pred-y)*factor
                e[active:]=0
                if taps:
                    parts=[backward(r,h,g) for r,g in zip(raw,e)]
                    return np.concatenate((engine.backward_sum(np.stack([v[0] for v in parts])),
                                           np.sum([v[1] for v in parts],axis=0)))
                return engine.backward_sum(e)
            ref,old=measure(reference,args.repeats)
            g,new=measure(lambda:engine.mse(np.concatenate((w,h)),xx,y,factor,active),args.repeats)
            error=relative(g,ref)
            report(case="fused-mse",channels=c,taps=taps,active=active,reference_ms=old,ms=new,
                   speedup=old/new,gradient_error=error,status="pass" if error<1e-4 else "regression")
            del engine
            gc.collect()
    if args.frames>1024:
        refs={}
        for label,residual,fused,wg in (("spectral-baseline",0,0,256),("fused-ola",0,1,256),("ola-wg64",0,1,64),("residual-fft",1,1,256)):
            env(MRSTFT_RESIDUAL=residual,FUSED_OLA=fused,OLA_WG=wg)
            spectral=VulkanSpectral(args.frames,args.batch,device=args.device)
            g,ms=measure(lambda:spectral.gradient(y,err),args.repeats)
            refs[label]=(g,ms)
            ref,old=refs["fused-ola" if label=="residual-fft" else "spectral-baseline"]
            error=relative(g,ref)
            report(case=label,ms=ms,speedup=old/ms,gradient_error=error,
                   status="pass" if error<(1e-4 if label in ("ola-wg64","fused-ola") else .01) else "regression")
            del spectral
    # FiLM shares one conditioner and acoustic base across widths. Exercise
    # both the weight modulation and the combined backward/parameter transfer.
    from paranam.fast_cpu_model import Conditioner, FilmBranch
    from paranam.vulkan_hyper import VulkanFilm
    layout = []
    for layer,k in enumerate([6]*14+[15,15]+[6]*7):
        layout += [(f"a._layers.{layer}._conv.weight",(8,8,k)),
                   (f"a._layers.{layer}._input_mixer.weight",(8,1,1)),
                   (f"a._layers.{layer}._conv.bias",(8,))]
    shapes = [(32,3),(32,),(368,32),(368,)]
    n=sum(int(np.prod(shape)) for shape in shapes)
    net=Conditioner(rng.normal(0,.1,n+368).astype(np.float32),shapes)
    branch=FilmBranch(rng.normal(0,.1,sum(int(np.prod(shape)) for _,shape in layout)).astype(np.float32),net,layout)
    gpu=VulkanFilm(branch,args.device)
    ctl=rng.normal(0,.1,3).astype(np.float32)
    grad=[rng.normal(0,.1,v.shape).astype(np.float32) for v in branch.forward(ctl)]
    def film_step(model):
        w=model.forward(ctl)
        g=model.backward(*grad)
        return w,g
    (w0,g0),old=measure(lambda:film_step(branch),args.repeats)
    (w1,g1),new=measure(lambda:film_step(gpu),args.repeats)
    error=max(relative(a,b) for a,b in zip([*w1,*g1],[*w0,*g0]))
    report(case="film-conditioner",reference_ms=old,ms=new,speedup=old/new,gradient_error=error,
           status="pass" if error<1e-4 else "regression")
    if any(row["status"]=="regression" for row in results):
        raise SystemExit("Numerical regression; inspect JSON report")


if __name__=="__main__":
    main()
