"""Synthetic end-to-end benchmark; a color-blob detector replaces YOLO."""
from pathlib import Path
import argparse
import json
import tempfile

import cv2
import numpy as np

from multi_pov import Box, benchmark_folder

TRUTH = [{"cls":"plant","yaw":15,"pitch":18},
         {"cls":"plant","yaw":-105,"pitch":-18}]


def synthetic_panorama(width=720,height=360):
    y,x=np.mgrid[:height,:width]
    yaw=(x+0.5)/width*360-180
    pitch=90-(y+0.5)/height*180
    im=np.zeros((height,width,3),dtype=np.uint8)
    for obj in TRUTH:
        dyaw=(yaw-obj["yaw"]+180)%360-180
        mask=(dyaw*np.cos(np.radians(obj["pitch"])))**2+(pitch-obj["pitch"])**2 <= 4**2
        im[mask]=(0,0,255)
    return im


def color_detector(image):
    mask=(image[:,:,2]>180).astype(np.uint8)
    count,_,stats,_=cv2.connectedComponentsWithStats(mask)
    for x,y,w,h,a in stats[1:count]:
        if a>=4:
            yield Box("plant",0.9,(float(x),float(y),float(x+w),float(y+h)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("agrieye_output/multi_pov_demo"))
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        src=Path(folder)/"synthetic.png"
        cv2.imwrite(str(src),synthetic_panorama())
        report=benchmark_folder(src,args.output,color_detector,size=320,
                                merge_deg=4,match_deg=4,truth={src.name:TRUTH})
    print("SYNTHETIC COLOR-BLOB TEST — NOT YOLO OR FIELD PERFORMANCE")
    print(json.dumps(report["summary"],indent=2))


if __name__=="__main__":
    main()
