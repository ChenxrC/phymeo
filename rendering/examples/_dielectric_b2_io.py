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
    """In-memory compression, immutable outputs, optional shared whole-NPZ objects."""
    _pending_footers={}  # Process-local reservations; explicit close releases them.

    def __init__(self,root,*,maximum_bytes=150*MIB,reserve_bytes=100*MIB,gzip_jsonl=False,
                 npz_compression='deflate',npz_layout='C',object_root=None,budget_root=None,gzip_stream=False):
        if type(gzip_jsonl) is not bool:raise TypeError('gzip_jsonl must be bool')
        if npz_compression not in ('deflate','lzma'):raise ValueError('npz_compression must be deflate/lzma')
        if npz_layout not in ('C','F'):raise ValueError('npz_layout must be C/F')
        if type(gzip_stream) is not bool:raise TypeError('gzip_stream must be bool')
        if gzip_stream and not gzip_jsonl:raise ValueError('gzip_stream requires gzip_jsonl=True')
        self.gzip_stream=gzip_stream;self._streams={};self._close_error=None
        self.gzip_jsonl=gzip_jsonl
        self.npz_compression=npz_compression;self.npz_layout=npz_layout
        self.root=Path(root)
        self.budget_root=Path(budget_root).resolve() if budget_root is not None else self.root.resolve()
        self.object_root=Path(object_root).resolve() if object_root is not None else None
        if not self.root.resolve().is_relative_to(self.budget_root):
            raise EvidenceStorageError('phase output must be inside budget_root')
        if self.object_root is not None and not self.object_root.is_relative_to(self.budget_root):
            raise EvidenceStorageError('shared object_root must be inside budget_root')
        self.maximum_bytes=maximum_bytes;self.reserve_bytes=reserve_bytes
        self._logical_names=set();self._closed=False
        self.root.mkdir(parents=True,exist_ok=True)
        self.check()

    def check(self,additional_bytes=0):
        if type(additional_bytes) is not int or additional_bytes<0:
            raise ValueError('pending byte count must be a nonnegative integer')
        used=sum(p.stat().st_size for p in self.budget_root.rglob('*') if p.is_file())
        reserved=sum(size for path,size in self._pending_footers.items() if Path(path).is_relative_to(self.budget_root))
        additional_bytes+=reserved
        free=shutil.disk_usage(self.budget_root).free
        if used+additional_bytes>self.maximum_bytes:
            raise EvidenceStorageError(f'evidence budget exceeded: {used}+{additional_bytes}>{self.maximum_bytes}; stop without deletion')
        if free-additional_bytes<self.reserve_bytes:
            raise EvidenceStorageError(f'free space {free} minus pending {additional_bytes} below reserve {self.reserve_bytes}; stop and report')
        result=dict(evidence_bytes=used,free_bytes=free,maximum_bytes=self.maximum_bytes,reserve_bytes=self.reserve_bytes)
        if reserved or self.gzip_stream:result['reserved_footer_bytes']=reserved
        return result

    def _ensure_open(self):
        if self._closed:raise EvidenceStorageError('evidence store is explicitly closed')

    def _target(self,name):
        target=self.root/name
        if not target.resolve().is_relative_to(self.root.resolve()):
            raise EvidenceStorageError('logical evidence path escapes phase root')
        return target

    def _claimable(self,name):
        self._ensure_open();target=self._target(name);key=str(target.resolve())
        if key in self._logical_names or target.exists():raise FileExistsError(str(target))
        return target,key

    def write(self,name,data):
        target,key=self._claimable(name);self.check(len(data))
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as output:output.write(data)
        self._logical_names.add(key)
        return dict(path=str(target),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())

    def json(self,name,value):
        return self.write(name,json.dumps(value,indent=2).encode('utf-8'))

    def _npz_bytes(self,arrays):
        import numpy as np
        stream=BytesIO()
        # Preserve the exact original writer/default behavior, even for a
        # legacy caller supplying an already-Fortran or strided input array.
        if self.npz_compression=='deflate' and self.npz_layout=='C':
            np.savez_compressed(stream,**arrays)
        else:
            import zipfile
            codec=zipfile.ZIP_LZMA if self.npz_compression=='lzma' else zipfile.ZIP_DEFLATED
            with zipfile.ZipFile(stream,'w',compression=codec,allowZip64=True) as archive:
                for name,value in arrays.items():
                    array=np.array(value,copy=True,order=self.npz_layout,subok=False)
                    with archive.open(name+'.npy','w',force_zip64=True) as member:
                        np.lib.format.write_array(member,array,allow_pickle=False)
        return stream.getvalue()

    def npz(self,name,**arrays):
        self._ensure_open();data=self._npz_bytes(arrays)
        if self.object_root is None:return self.write(name,data)
        logical,key=self._claimable(name)
        digest=hashlib.sha256(data).hexdigest()
        target=self.object_root/digest[:2]/(digest+'.npz')
        if not target.resolve().is_relative_to(self.budget_root):
            raise EvidenceStorageError('object path escapes budget root')
        reused=target.exists()
        if not reused:
            self.check(len(data));target.parent.mkdir(parents=True,exist_ok=True)
            try:
                with target.open('xb') as output:output.write(data)
            except FileExistsError:reused=True
        if reused:
            # Never trust a digest-shaped filename or size alone; do not
            # overwrite a corrupted/partial/preexisting object.
            self.check();existing=target.read_bytes()
            if len(existing)!=len(data) or hashlib.sha256(existing).hexdigest()!=digest or existing!=data:
                raise EvidenceStorageError('existing shared object bytes do not match; preserve and reject')
        self._logical_names.add(key)
        return dict(path=str(target),bytes=len(data),sha256=digest,logical_name=str(name),object_reused=reused)

    def append(self,name,value):
        self._ensure_open()
        data=(json.dumps(value,separators=(',',':'))+'\n').encode('utf-8')
        target=self._target(name)
        if self.gzip_jsonl:
            if not str(name).endswith('.jsonl'):raise ValueError('gzip JSONL append requires a .jsonl logical name')
            if target.exists():raise EvidenceStorageError('plain/compressed ledger would be ambiguous; preserve existing evidence')
            if self.gzip_stream:
                self._append_stream(name,data);return
            import gzip
            data=gzip.compress(data,compresslevel=6,mtime=0)
            target=self._target(str(name)+'.gz')
        elif str(name).endswith('.jsonl') and self._target(str(name)+'.gz').exists():
            raise EvidenceStorageError('plain/compressed ledger would be ambiguous; preserve existing evidence')
        self.check(len(data))
        with target.open('ab') as output:output.write(data)

    def _append_stream(self,name,data):
        import struct,zlib
        target=self._target(str(name)+'.gz');key=str(target.resolve())
        state=self._streams.get(key)
        if state is None:
            if target.exists():raise EvidenceStorageError('cannot resume an existing gzip stream; preserve and reject')
            compressor=zlib.compressobj(level=6,wbits=-zlib.MAX_WBITS)
            old_crc=old_size=old_reserved=0
        else:
            if state['failed']:raise EvidenceStorageError('stream has an earlier I/O failure')
            if target.stat().st_size!=state['written']:raise EvidenceStorageError('stream changed outside its single writer')
            compressor=state['compressor'];old_crc=state['crc'];old_size=state['size']
            old_reserved=self._pending_footers[key]
        # Trial copies leave the accepted state unchanged if the budget fails.
        trial=compressor.copy();piece=trial.compress(data)+trial.flush(zlib.Z_SYNC_FLUSH)
        crc=zlib.crc32(data,old_crc)&0xffffffff;size=old_size+len(data)
        footer=trial.copy().flush(zlib.Z_FINISH)+struct.pack('<II',crc,size&0xffffffff)
        prefix=b'\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xff' if state is None else b''
        self.check(len(prefix)+len(piece)+len(footer)-old_reserved)
        if state is None:
            target.parent.mkdir(parents=True,exist_ok=True)
            state=dict(file=target.open('xb',buffering=0),compressor=compressor,crc=0,size=0,written=0,failed=False)
            self._streams[key]=state
        try:self._append_bytes(state['file'],prefix+piece)
        except BaseException:
            state['failed']=True;raise
        state.update(compressor=trial,crc=crc,size=size,written=state['written']+len(prefix)+len(piece))
        self._pending_footers[key]=len(footer)

    @staticmethod
    def _append_bytes(output,data):
        view=memoryview(data)
        while view:
            count=output.write(view)
            if not count:raise OSError('incomplete evidence append')
            view=view[count:]

    def close(self):
        import struct,zlib
        if self._closed:
            if self._close_error is not None:raise self._close_error
            return self.check()
        self._closed=True;errors=[]
        for key,state in self._streams.items():
            try:
                if state['failed']:raise EvidenceStorageError('earlier partial I/O failure; bytes retained, stream cannot be published')
                if Path(key).stat().st_size!=state['written']:raise EvidenceStorageError('stream changed before explicit close')
                footer=state['compressor'].copy().flush(zlib.Z_FINISH)+struct.pack('<II',state['crc'],state['size']&0xffffffff)
                if len(footer)!=self._pending_footers.get(key):raise EvidenceStorageError('reserved footer length differs')
                # These bytes were reserved before every accepted append. Do
                # not allocate a new budget or discard accepted lines here.
                self._append_bytes(state['file'],footer);state['file'].flush()
            except BaseException as error:errors.append(key+': '+repr(error))
            finally:
                try:state['file'].close()
                except BaseException as error:errors.append(key+': '+repr(error))
                self._pending_footers.pop(key,None)
        if errors:
            self._close_error=EvidenceStorageError('explicit gzip close failed: '+'; '.join(errors))
            raise self._close_error
        return self.check()

    def __enter__(self):
        self._ensure_open();return self

    def __exit__(self,*error):
        self.close();return False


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
