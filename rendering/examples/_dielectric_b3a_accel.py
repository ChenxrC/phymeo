"""Explicit, audited optional CPU reference engine. Never a native renderer.

Default B3A acquisition continues to use the inspectable Python oracle. This
adapter does not monkeypatch it and never silently falls back after an explicit
accelerator request. All three source/wrapper/library bytes and the independent
Python comparison audit are checked before loading the optional CPU library.
"""
import hashlib
import importlib.util
import json
from pathlib import Path


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_accelerator(library,audit_path,*,protocol_sha256):
    library=Path(library).resolve();audit_path=Path(audit_path).resolve()
    audit=json.loads(audit_path.read_text(encoding='utf-8'))
    if audit.get('schema')!='phymeo-b3a-cpu-reference-accelerator-audit-v1' or audit.get('passed') is not True:
        raise ValueError('CPU accelerator requires a successful independent comparison audit')
    if audit.get('protocol_sha256')!=protocol_sha256:raise ValueError('CPU accelerator audit protocol differs')
    identity=audit['identity']
    if Path(identity['library']).resolve()!=library:raise ValueError('CPU accelerator library path differs from audit')
    paths={'library_sha256':library,'wrapper_sha256':library.with_name('reference_accel.py'),
           'source_sha256':library.with_name('reference_accel.cpp')}
    for key,path in paths.items():
        if sha(path)!=identity[key]:raise ValueError('CPU accelerator audited bytes changed: '+str(path))
    inputs=audit.get('input_source_sha256')
    if not inputs:raise ValueError('CPU accelerator audit must pin independent Python oracle inputs')
    for path,expected in inputs.items():
        if sha(path)!=expected:raise ValueError('independent Python oracle changed since accelerator comparison: '+path)
    files=[dict(path=str(path),sha256=identity[key]) for key,path in paths.items()]
    files.extend(dict(path=str(library.with_name(name)),sha256=sha(library.with_name(name))) for name in ('build_reference_accel.cmd','build.log'))
    return dict(kind='explicit audited CPU reference accelerator',audit_path=str(audit_path),audit_sha256=sha(audit_path),
        identity=identity,files=files,input_source_sha256=inputs)


def load_accelerator(library,audit_path,*,protocol_sha256):
    verified=verify_accelerator(library,audit_path,protocol_sha256=protocol_sha256)
    wrapper=Path(library).resolve().with_name('reference_accel.py')
    spec=importlib.util.spec_from_file_location('phymeo_explicit_b3a_reference_'+sha(wrapper)[:16],wrapper)
    if spec is None or spec.loader is None:raise RuntimeError('cannot load explicit CPU accelerator wrapper')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    accelerator=module.ReferenceAccelerator(library)
    for key in ('library_sha256','wrapper_sha256','source_sha256'):
        if accelerator.identity[key]!=verified['identity'][key]:raise RuntimeError('CPU accelerator identity changed while loading')
    return accelerator,verified
