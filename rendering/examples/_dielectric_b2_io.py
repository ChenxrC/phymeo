"""Compact B2 evidence storage and strict RGB/guide readback pairing."""
from dataclasses import asdict
import hashlib
from io import BytesIO
import json
from pathlib import Path
import shutil


MIB = 1024*1024


class EvidenceStorageError(RuntimeError):
    pass


class CompactStore:
    """Compress in memory before writing; never auto-delete existing evidence."""
    def __init__(self,root,*,maximum_bytes=150*MIB,reserve_bytes=100*MIB,gzip_jsonl=False):
        if type(gzip_jsonl) is not bool:
            raise TypeError("gzip_jsonl must be bool")
        self.gzip_jsonl = gzip_jsonl
        self.root = Path(root)
        self.maximum_bytes = maximum_bytes
        self.reserve_bytes = reserve_bytes
        self.root.mkdir(parents=True,exist_ok=True)
        self.check()

    def check(self,additional_bytes=0):
        used = sum(p.stat().st_size for p in self.root.rglob('*') if p.is_file())
        free = shutil.disk_usage(self.root).free
        if used+additional_bytes > self.maximum_bytes:
            raise EvidenceStorageError(f'evidence budget exceeded: {used}+{additional_bytes}>{self.maximum_bytes}; stop without deletion')
        if free-additional_bytes < self.reserve_bytes:
            raise EvidenceStorageError(f'free space {free} minus pending {additional_bytes} below reserve {self.reserve_bytes}; stop and report')
        return dict(evidence_bytes=used,free_bytes=free,maximum_bytes=self.maximum_bytes,reserve_bytes=self.reserve_bytes)

    def write(self,name,data):
        self.check(len(data))
        target = self.root/name
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as output:
            output.write(data)
        return dict(path=str(target),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())

    def json(self,name,value):
        return self.write(name,json.dumps(value,indent=2).encode('utf-8'))

    def npz(self,name,**arrays):
        import numpy as np
        stream = BytesIO()
        np.savez_compressed(stream,**arrays)
        return self.write(name,stream.getvalue())

    def append(self,name,value):
        # Store the complete original serialization directly as independent
        # gzip members. Never create/delete a plain intermediate ledger.
        data = (json.dumps(value,separators=(',',':'))+'\n').encode('utf-8')
        target = self.root/name
        if self.gzip_jsonl:
            if not str(name).endswith('.jsonl'):
                raise ValueError('gzip JSONL append requires a .jsonl logical name')
            if target.exists():
                raise EvidenceStorageError('plain/compressed ledger would be ambiguous; preserve existing evidence')
            import gzip
            data = gzip.compress(data,compresslevel=6,mtime=0)
            target = self.root/(str(name)+'.gz')
        elif str(name).endswith('.jsonl') and (self.root/(str(name)+'.gz')).exists():
            raise EvidenceStorageError('plain/compressed ledger would be ambiguous; preserve existing evidence')
        self.check(len(data))
        with target.open('ab') as output:
            output.write(data)


def state_digest(frame,camera):
    return hashlib.sha256(json.dumps(dict(frame=asdict(frame),camera=asdict(camera)),
        sort_keys=True,separators=(',',':')).encode('utf-8')).hexdigest()


def without_data(frame):
    return {key:value for key,value in frame.items() if key!='data'}


def paired_readback(rgb,guides,frame,camera,*,history_batches,accumulated):
    """Reject missing/stale/mismatched public metadata before denoising.

    A raw image contains one batch even when its corresponding history is n.
    Neither first-boundary sensor IDs nor a different capture's AOV is accepted.
    """
    import numpy as np
    for name,item in (('RGB',rgb),('guides',guides)):
        if (item.get('width'),item.get('height')) != (camera.width,camera.height):
            raise ValueError(f'{name} extent does not match camera')
        if item.get('frame_key') != asdict(frame.key) or item.get('time_s') != frame.time_s:
            raise ValueError(f'{name} frame/time does not match current physical exposure')
        if item.get('batch_index') != history_batches-1:
            raise ValueError(f'{name} batch index does not match RGB history')
    if rgb.get('format') != 'RGBA32F_LE' or rgb.get('space') != 'scene-linear-before-exposure':
        raise ValueError('RGB must be native exposure-before RGBA32F_LE')
    if guides.get('format') != 'DIELECTRIC_GUIDES48F32_LE' or guides.get('record_stride') != 48 or guides.get('row_stride') != camera.width*48:
        raise ValueError('unsupported native guide packing')
    for key,value in dict(albedo_offset=0,coverage_offset=12,normal_offset=16,path_distance_offset=28,outcomes_offset=32).items():
        if guides.get(key) != value:
            raise ValueError('guide channel offsets differ from48-byte ABI')
    if guides.get('rgb_history_batches') != history_batches or guides.get('accumulated') is not accumulated or guides.get('batches') != (history_batches if accumulated else 1):
        raise ValueError('guide history/count does not match requested raw/mean RGB')
    if accumulated and rgb.get('batches') != history_batches:
        raise ValueError('RGB mean count does not match guide count')
    if guides.get('clean_aux') is not False or guides.get('noisy') is not True:
        raise ValueError('stochastic terminal guides must be explicitly labelled noisy')
    rgba = np.frombuffer(rgb['data'],'<f4')
    packed = np.frombuffer(guides['data'],'<f4')
    if rgba.size != camera.width*camera.height*4 or packed.size != camera.width*camera.height*12:
        raise ValueError('readback byte size does not match extent/ABI')
    rgba = rgba.reshape(camera.height,camera.width,4)
    packed = packed.reshape(camera.height,camera.width,12)
    if not np.isfinite(rgba).all() or (rgba[...,:3] < 0).any() or not np.isfinite(packed).all():
        raise ValueError('invalid native HDR/guide floating-point values')
    if (packed[...,:4] < 0).any() or (packed[...,:4] > 1.00001).any() or (abs(packed[...,4:7]) > 1.00001).any() or (packed[...,7:] < 0).any():
        raise ValueError('guide ranges differ from terminal-average contract')
    if np.max(abs(packed[...,3]+packed[...,8:12].sum(axis=2)-1.)) > 2e-4:
        raise ValueError('guide surface/outcome coverage does not partition all samples')
    expected_paths = guides['camera_samples_per_batch']*guides['fresnel_samples_per_camera']*(history_batches if accumulated else 1)
    if guides.get('nominal_fresnel_paths_per_pixel') != expected_paths:
        raise ValueError('guide nominal sampling budget is inconsistent')
    if not accumulated and (rgb.get('camera_samples_per_pixel') != guides['camera_samples_per_batch'] or rgb.get('fresnel_samples_per_camera') != guides['fresnel_samples_per_camera']):
        raise ValueError('raw RGB/guide camera/Fresnel budgets differ')
    if accumulated and rgb.get('nominal_fresnel_path_budget_per_pixel') != expected_paths:
        raise ValueError('mean RGB/guide camera/Fresnel budgets differ')
    return rgba,packed
