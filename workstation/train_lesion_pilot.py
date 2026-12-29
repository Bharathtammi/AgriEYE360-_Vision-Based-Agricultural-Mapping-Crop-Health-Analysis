from pathlib import Path
import yaml,shutil
from ultralytics import YOLO
if __name__=='__main__':
    cfg=yaml.safe_load(Path('lesion_seg_pilot.yaml').read_text())
    root=Path(cfg['project'])
    src=root/'lesion_pilot/accepted_03'
    data=root/'lesion_pilot_snapshot03'
    data.mkdir(exist_ok=False)
    for part in ('train','val'):
        imgs=list((src/'images'/part).glob('*.png'))
        labels=[(src/'labels'/part/(p.stem+'.txt')).read_text().splitlines() for p in imgs]
        assert (len(imgs),sum(map(len,labels)))=={'train':(21,49),'val':(25,34)}[part]
        for folder in ('images','labels'):
            shutil.copytree(src/folder/part,data/folder/part)
    spec=data/'data.yaml'
    spec.write_text((src/'data.yaml').read_text().replace(src.as_posix(),data.as_posix()))
    cfg.pop('mode'); cfg.pop('task')
    model=YOLO(cfg.pop('model'))
    model.train(data=str(spec),**cfg)
