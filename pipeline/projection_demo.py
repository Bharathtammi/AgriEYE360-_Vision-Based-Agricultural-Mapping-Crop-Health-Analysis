"""Generate a synthetic color panorama and four projections, without AI weights."""
from pathlib import Path
import argparse
import numpy as np
from PIL import Image
from agrieye import equirect_to_perspective


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("agrieye_output/projection_demo"))
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    panorama = np.zeros((256,512,3),dtype=np.uint8)
    panorama[:,:,0] = np.linspace(0,255,512,dtype=np.uint8)
    panorama[:,:,1] = np.linspace(0,255,256,dtype=np.uint8)[:,None]
    panorama[:,:,2] = 100
    Image.fromarray(panorama).save(args.output/"synthetic_panorama.png")
    for direction, yaw in {"N":0,"E":90,"S":180,"W":270}.items():
        view=equirect_to_perspective(panorama,90,yaw,0,256)
        Image.fromarray(view).save(args.output/f"{direction}.png")
    print(f"Four synthetic direction views saved in {args.output}")


if __name__ == "__main__":
    main()
