"""Multi-view YOLO detection and angular benchmarking on equirectangular panoramas.

New independent experimental pipeline; does not modify the existing cotton workflow.
Angles are camera-relative (yaw 0 = panorama center, positive clockwise/right;
pitch positive up). Results are directions, not GPS positions or metric distances.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SCHEMES = ("raw", "4pov", "12pov")


@dataclass(frozen=True)
class View:
    name: str
    yaw: float = 0
    pitch: float = 0
    fov: float = 90


@dataclass(frozen=True)
class Box:
    cls: str
    confidence: float
    xyxy: tuple[float, float, float, float]


@dataclass(frozen=True)
class Observation:
    cls: str
    confidence: float
    yaw: float
    pitch: float
    view: str
    xyxy: tuple[float, float, float, float]


def views(scheme: str, fov: float = 90) -> list[View]:
    if scheme == "raw":
        return [View("raw")]
    if scheme not in SCHEMES:
        raise ValueError(f"unknown scheme: {scheme}")
    if not 0 < fov < 180:
        raise ValueError("FOV must be between 0 and 180 degrees")
    pitches = (0,) if scheme == "4pov" else (-30, 0, 30)
    return [View(f"{name}_{pitch:+d}", yaw, pitch, fov)
            for name, yaw in (("front", 0), ("right", 90), ("back", 180), ("left", -90))
            for pitch in pitches]


def _rays(view: View, x, y, w: int, h: int):
    """Camera pixel coordinates (continuous image edges) to world rays."""
    yaw, pitch = np.radians([view.yaw, view.pitch])
    f = (w / 2) / math.tan(math.radians(view.fov) / 2)
    right = np.array([np.cos(yaw), 0, -np.sin(yaw)])
    up = np.array([-np.sin(yaw)*np.sin(pitch), np.cos(pitch), -np.cos(yaw)*np.sin(pitch)])
    forward = np.array([np.sin(yaw)*np.cos(pitch), np.sin(pitch), np.cos(yaw)*np.cos(pitch)])
    return (np.asarray((x-w/2)/f)[...,None] * right
            + np.asarray((h/2-y)/f)[...,None] * up + forward)


def _angles(rays):
    yaw = np.arctan2(rays[...,0], rays[...,2])
    pitch = np.arctan2(rays[...,1], np.hypot(rays[...,0], rays[...,2]))
    return yaw, pitch


def project(pano: np.ndarray, view: View, size: int) -> np.ndarray:
    """Perspective extraction with horizontal seam interpolation, clamped poles."""
    import cv2
    if size < 1:
        raise ValueError("size must be positive")
    h, w = pano.shape[:2]
    x, y = np.meshgrid(np.arange(size)+0.5, np.arange(size)+0.5)
    yaw, pitch = _angles(_rays(view,x,y,size,size))
    u = (yaw/(2*np.pi)+0.5)*w-0.5
    v = np.clip((0.5-pitch/np.pi)*h-0.5, 0, h-1)
    # Pad only the horizontal axis, so the two poles never interpolate together.
    padded = np.concatenate((pano[:,-1:],pano,pano[:,:1]),axis=1)
    return cv2.remap(padded, (u+1).astype(np.float32), v.astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def direction(view: View, x: float, y: float, w: int, h: int) -> tuple[float,float]:
    """Inverse projection: map detection center to camera-relative yaw/pitch."""
    if not (math.isfinite(x) and math.isfinite(y) and 0 <= x <= w and 0 <= y <= h):
        raise ValueError("center outside image")
    if view.name == "raw":
        yaw, pitch = (x/w-0.5)*360, (0.5-y/h)*180
    else:
        yaw, pitch = np.degrees(_angles(_rays(view,x,y,w,h)))
    return float((yaw+180)%360-180), float(pitch)


def visible_in_view(view: View, yaw: float, pitch: float) -> bool:
    """Whether an angular truth CENTER projects inside a square POV."""
    if view.name == "raw":
        return True
    ay,ap,vy,vp=map(math.radians,(yaw,pitch,view.yaw,view.pitch))
    ray=np.array([math.sin(ay)*math.cos(ap),math.sin(ap),math.cos(ay)*math.cos(ap)])
    forward=np.array([math.sin(vy)*math.cos(vp),math.sin(vp),math.cos(vy)*math.cos(vp)])
    right=np.array([math.cos(vy),0,-math.sin(vy)])
    up=np.array([-math.sin(vy)*math.sin(vp),math.cos(vp),-math.cos(vy)*math.sin(vp)])
    z=float(ray@forward)
    limit=math.tan(math.radians(view.fov)/2)
    return z>0 and abs(float(ray@right))<=z*limit+1e-10 and abs(float(ray@up))<=z*limit+1e-10


def angular_distance(a, b):
    """Great-circle angle in degrees, including wraparound at ±180°."""
    ay, ap, by, bp = map(math.radians, (*a,*b))
    # Haversine is stable near coincident points.
    v = math.sin((bp-ap)/2)**2 + math.cos(ap)*math.cos(bp)*math.sin((by-ay)/2)**2
    return math.degrees(2*math.asin(math.sqrt(min(1,max(0,v)))))


def fuse(observations: Iterable[Observation], threshold: float = 3.0):
    """Class-aware greedy grouping across DIFFERENT views.

    Require all members to be within threshold, preventing transitive chains;
    never merge two detections from one view. Keep strongest observation and
    provenance, without treating multiple detections as extra plants.
    """
    if not 0 < threshold <= 180:
        raise ValueError("angular threshold must be in (0,180]")
    clusters: list[list[Observation]] = []
    for obs in sorted(observations,key=lambda d:-d.confidence):
        candidates = []
        for i, group in enumerate(clusters):
            if group[0].cls != obs.cls or any(o.view==obs.view for o in group):
                continue
            distances = [angular_distance((o.yaw,o.pitch),(obs.yaw,obs.pitch)) for o in group]
            if max(distances) <= threshold:
                candidates.append((max(distances),i))
        if candidates:
            clusters[min(candidates)[1]].append(obs)
        else:
            clusters.append([obs])
    return [{"cls":g[0].cls,"confidence":g[0].confidence,"yaw":g[0].yaw,
             "pitch":g[0].pitch,"members":[asdict(o) for o in g]} for g in clusters]


def evaluate(predictions, truth, threshold: float):
    """One-to-one, class-aware angular-center matching, not box IoU or mAP."""
    if not 0 < threshold <= 180:
        raise ValueError("match threshold must be in (0,180]")
    unmatched = set(range(len(truth)))
    tp=0
    for p in sorted(predictions,key=lambda d:-d["confidence"]):
        choices = [(angular_distance((p["yaw"],p["pitch"]),(truth[i]["yaw"],truth[i]["pitch"])),i)
                   for i in unmatched if p["cls"]==truth[i]["cls"]]
        if choices:
            d,i = min(choices)
            if d <= threshold:
                unmatched.remove(i);tp+=1
    return {"tp":tp,"fp":len(predictions)-tp,"fn":len(unmatched)}


def rates(counts):
    tp,fp,fn=(counts[k] for k in ("tp","fp","fn"))
    return {**counts,"precision":tp/(tp+fp) if tp+fp else None,
            "recall":tp/(tp+fn) if tp+fn else None,
            "f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None}


def run_image(pano: np.ndarray, predictor: Callable[[np.ndarray], Iterable[Box]],
              scheme: str, size: int=640, fov: float=90, merge_deg: float=3):
    """Run one mode through a pluggable detector (BGR image -> boxes)."""
    h,w=pano.shape[:2]
    if abs(w/h-2)>0.05:
        raise ValueError(f"expected approximately 2:1 panorama; got {w}x{h}")
    observations=[]
    per_view=[]
    projection_s=inference_s=0.0
    vv=views(scheme,fov)
    for view in vv:
        start=time.perf_counter()
        im=pano if scheme=="raw" else project(pano,view,size)
        projection_elapsed=time.perf_counter()-start
        projection_s+=projection_elapsed
        start=time.perf_counter()
        boxes=list(predictor(im))
        inference_elapsed=time.perf_counter()-start
        inference_s+=inference_elapsed
        ih,iw=im.shape[:2]
        view_obs=[]
        for box in boxes:
            x1,y1,x2,y2=box.xyxy
            if not (all(math.isfinite(x) for x in (*box.xyxy,box.confidence))
                    and 0<=box.confidence<=1 and 0<=x1<x2<=iw and 0<=y1<y2<=ih):
                raise ValueError(f"invalid detector box: {box}")
            yaw,pitch=direction(view,(x1+x2)/2,(y1+y2)/2,iw,ih)
            view_obs.append(Observation(box.cls,box.confidence,yaw,pitch,view.name,box.xyxy))
        observations.extend(view_obs)
        per_view.append({"view":asdict(view),"boxes":len(view_obs),
                         "projection_s":projection_elapsed,"inference_s":inference_elapsed,
                         "observations":[asdict(o) for o in view_obs]})
    detections=fuse(observations,merge_deg)
    return {"scheme":scheme,"views":len(vv),"raw_boxes":len(observations),
            "unique_detections":len(detections),"projection_s":projection_s,
            "inference_s":inference_s,"detections":detections,"per_view":per_view}


def yolo_predictor(weights: Path, imgsz: int, conf: float, device: str):
    if not weights.is_file():
        raise FileNotFoundError("provide a local trained YOLO .pt file; no automatic model download")
    from ultralytics import YOLO
    model=YOLO(str(weights))
    def predict(im):
        result=model.predict(im,imgsz=imgsz,conf=conf,device=device,verbose=False)[0]
        if result.boxes is None:
            raise ValueError("weights must be an object-detection model with bounding-box output")
        for coords,score,cls in zip(result.boxes.xyxy.cpu().tolist(),
                                     result.boxes.conf.cpu().tolist(),result.boxes.cls.cpu().tolist()):
            yield Box(str(result.names[int(cls)]),float(score),tuple(coords))
    return predict


def load_truth(path: Path | None):
    if path is None:
        return {}
    data=json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data,dict):
        raise ValueError("truth must map relative image paths to lists of objects")
    for name, objects in data.items():
        if not isinstance(objects,list):
            raise ValueError(f"truth for {name} must be a list")
        for obj in objects:
            if (not isinstance(obj,dict) or not isinstance(obj.get("cls"),str)
                    or not all(type(obj.get(k)) in (int,float) and math.isfinite(obj[k]) for k in ("yaw","pitch"))
                    or not -90<=obj["pitch"]<=90 or not -180<=obj["yaw"]<=180):
                raise ValueError(f"invalid angular truth for {name}: {obj}")
    return data


def benchmark_folder(src: Path, output: Path, predictor, schemes=SCHEMES, size=640,
                     fov=90, merge_deg=3, match_deg=5, truth=None):
    import cv2
    if not src.is_dir() and not src.is_file():
        raise FileNotFoundError(src)
    if src.is_dir() and output.resolve().is_relative_to(src.resolve()):
        raise ValueError("output must be outside input folder to avoid recursive inputs")
    paths=sorted(p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS) if src.is_dir() else [src]
    if not paths:
        raise ValueError("no images found")
    truth=truth or {}
    names={p.relative_to(src).as_posix() if src.is_dir() else p.name for p in paths}
    if set(truth)-names:
        raise ValueError(f"unknown truth image names: {sorted(set(truth)-names)}")
    if not schemes or any(s not in SCHEMES for s in schemes) or len(set(schemes))!=len(schemes):
        raise ValueError("schemes must be unique supported modes")
    output.mkdir(parents=True,exist_ok=True)
    rows=[]
    view_totals={}
    totals={s:{"images":0,"views":0,"raw_boxes":0,"unique_detections":0,"projection_s":0.0,
               "inference_s":0.0,"annotated_images":0,"tp":0,"fp":0,"fn":0} for s in schemes}
    for path in paths:
        name=path.relative_to(src).as_posix() if src.is_dir() else path.name
        im=cv2.imdecode(np.fromfile(str(path),np.uint8),cv2.IMREAD_COLOR)
        if im is None:
            raise ValueError(f"cannot read image {path}")
        for scheme in schemes:
            result=run_image(im,predictor,scheme,size,fov,merge_deg)
            record={"image":name,**result}
            total=totals[scheme]
            total["images"]+=1
            for k in ("views","raw_boxes","unique_detections","projection_s","inference_s"):
                total[k]+=result[k]
            if name in truth:
                scores=evaluate(result["detections"],truth[name],match_deg)
                record["angular_metrics"]=rates(scores)
                total["annotated_images"]+=1
                for k,v in scores.items():total[k]+=v
            for v in result["per_view"]:
                view=View(**v["view"])
                key=(scheme,view.name)
                vt=view_totals.setdefault(key,{"scheme":scheme,"view":view.name,"yaw_deg":view.yaw,
                    "pitch_deg":view.pitch,"images":0,"boxes":0,"projection_s":0.0,
                    "inference_s":0.0,"annotated_images":0,"tp":0,"fp":0,"fn":0})
                vt["images"]+=1
                for k in ("boxes","projection_s","inference_s"):vt[k]+=v[k]
                if name in truth:
                    visible=[o for o in truth[name] if visible_in_view(view,o["yaw"],o["pitch"])]
                    scores=evaluate(v["observations"],visible,match_deg)
                    v["angular_metrics"]=rates(scores)
                    vt["annotated_images"]+=1
                    for k,n in scores.items():vt[k]+=n
            rows.append(record)
    summary=[]
    for scheme,t in totals.items():
        counts={k:t.pop(k) for k in ("tp","fp","fn")}
        summary.append({"scheme":scheme,**t,**(rates(counts) if t["annotated_images"] else
                        {k:None for k in ("tp","fp","fn","precision","recall","f1")})})
    view_summary=[]
    for record in view_totals.values():
        counts={k:record.pop(k) for k in ("tp","fp","fn")}
        view_summary.append({**record,**(rates(counts) if record["annotated_images"] else
                            {k:None for k in ("tp","fp","fn","precision","recall","f1")})})
    payload={"coordinate_frame":"camera_relative_degrees","metric":"angular center matching (not mAP)",
             "parameters":{"view_size":size,"fov_deg":fov,"merge_deg":merge_deg,"match_deg":match_deg},
             "summary":summary,"view_summary":view_summary,"images":rows}
    (output/"detections.json").write_text(json.dumps(payload,indent=2,allow_nan=False),encoding="utf-8")
    with (output/"benchmark.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    with (output/"view_metrics.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(view_summary[0]));writer.writeheader();writer.writerows(view_summary)
    return payload


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--weights",type=Path,required=True)
    ap.add_argument("--schemes",nargs="+",choices=SCHEMES,default=list(SCHEMES))
    ap.add_argument("--size",type=int,default=640,help="square perspective resolution")
    ap.add_argument("--imgsz",type=int,default=640,help="YOLO inference resolution")
    ap.add_argument("--fov",type=float,default=90)
    ap.add_argument("--device",default="cpu")
    ap.add_argument("--conf",type=float,default=0.25)
    ap.add_argument("--merge-deg",type=float,default=3)
    ap.add_argument("--match-deg",type=float,default=5)
    ap.add_argument("--truth",type=Path,help="optional JSON angular centers, keyed by relative panorama filename")
    args=ap.parse_args()
    if args.size<1 or args.imgsz<1 or not 0<=args.conf<=1:
        ap.error("size/imgsz must be positive and conf in [0,1]")
    if not 0<args.fov<180 or not 0<args.merge_deg<=180 or not 0<args.match_deg<=180:
        ap.error("invalid angle parameters")
    predictor=yolo_predictor(args.weights,args.imgsz,args.conf,args.device)
    report=benchmark_folder(args.input,args.output,predictor,args.schemes,args.size,args.fov,
                            args.merge_deg,args.match_deg,load_truth(args.truth))
    print(json.dumps(report["summary"],indent=2))


if __name__=="__main__":
    main()
