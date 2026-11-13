#!/usr/bin/env python3
"""Extract only manifest-referenced camera images from mounted nuScenes archives.

The tracked infos pickle is trusted repository metadata. Source archives remain
read-only. No full blob archive is copied or expanded to disk.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import pickle
import tarfile
import zipfile


def relative(name):
    parts = Path(name).parts
    for prefix in ('samples','sweeps','maps','v1.0-trainval'):
        if prefix in parts:
            i=parts.index(prefix)
            out=Path(*parts[i:])
            if '..' not in out.parts:
                return out.as_posix()
    return None


def extract_blob(job):
    archive, wanted, destination = job
    found=[]
    with tarfile.open(archive,mode='r|gz') as tf:
        for member in tf:
            key=relative(member.name)
            if not member.isfile() or key not in wanted:
                continue
            output=Path(destination)/key
            if not output.exists():
                output.parent.mkdir(parents=True,exist_ok=True)
                tmp=output.with_suffix(output.suffix+'.tmp')
                with tf.extractfile(member) as src, tmp.open('wb') as dst:
                    import shutil
                    shutil.copyfileobj(src,dst)
                tmp.replace(output)
            found.append(key)
    print(Path(archive).name+': '+str(len(found))+' required images',flush=True)
    return found


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',default='/root/autodl-pub/nuScenes')
    ap.add_argument('--dest',default='data/nuscenes')
    ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args()
    source=Path(args.source);dest=Path(args.dest)
    dest.mkdir(parents=True,exist_ok=True)
    with open('dataset/nuscenes_infos_temporal_val_maptr_asymmetric.pkl','rb') as f:
        infos=pickle.load(f)['infos']
    expected=set(Path('dataset/sample_tokens_asymmetric.txt').read_text().split())
    if set(i['token'] for i in infos)!=expected or len(infos)!=100:
        raise ValueError('Infos are not exactly the official 100-token panel')
    wanted=set()
    for info in infos:
        for cam in info['cams'].values():
            key=relative(cam['data_path'])
            if key is None:
                raise ValueError('Unrecognized image path: '+cam['data_path'])
            wanted.add(key)
            if Path(cam['data_path']).is_absolute():
                raise ValueError('Absolute infos image paths need an explicit path mapping')
    archives=sorted((source/'Fulldatasetv1.0/Trainval').glob('*blobs.tgz'))
    missing={key for key in wanted if not (dest/key).exists()}
    if missing:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(extract_blob,[(str(p),missing,str(dest)) for p in archives]))
    missing=sorted(key for key in wanted if not (dest/key).is_file())
    report=dict(samples=len(infos),required_images=len(wanted),missing=missing)
    Path('dataset/shared_gp_data_inventory.json').write_text(json.dumps(report,indent=2))
    if missing:
        raise RuntimeError(str(len(missing))+' images missing; see inventory')
    meta=source/'Fulldatasetv1.0/Trainval/v1.0-trainval_meta.tgz'
    with tarfile.open(str(meta),mode='r|gz') as tf:
        for member in tf:
            key=relative(member.name)
            if not key or not member.isfile() or not key.startswith(('maps/','v1.0-trainval/')):
                continue
            output=dest/key
            if output.exists():
                continue
            output.parent.mkdir(parents=True,exist_ok=True)
            with tf.extractfile(member) as src, output.open('wb') as dst:
                import shutil
                shutil.copyfileobj(src,dst)
    with zipfile.ZipFile(source/'Mapexpansion/nuScenes-map-expansion-v1.3.zip') as z:
        for name in z.namelist():
            if name.endswith('.json') and Path(name).name in (
                'boston-seaport.json','singapore-hollandvillage.json',
                'singapore-onenorth.json','singapore-queenstown.json'):
                output=dest/'maps/expansion'/Path(name).name
                output.parent.mkdir(parents=True,exist_ok=True)
                output.write_bytes(z.read(name))
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
