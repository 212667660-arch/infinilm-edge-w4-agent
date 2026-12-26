"""Link the existing smoke build into a projection checker, without a GPU."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess

if __package__:
    from .metax_probe import ROOT, sha
else:
    from metax_probe import ROOT, sha


def build(sdk, smoke, output, include):
    record = json.loads((smoke / 'result.json').read_bytes())
    for key, path in [('patch', ROOT.parent / 'metax_awq.patch'), ('provider', ROOT / 'provider.maca'),
                      ('smoke', ROOT / 'w4_smoke.cpp'), ('executable', smoke / 'w4_smoke')]:
        if record[key] != sha(path):
            raise ValueError('Changed smoke build: ' + key)
    if record['stage'] != 'link_only' or record['device_run'] is not False:
        raise ValueError('Expected link-only build')
    objects = sorted(p for p in smoke.glob('*.o') if p.name != 'w4_smoke.o')
    objects.extend(smoke / 'provider' / name for name in ('provider.o', 'tensor_view.o'))
    lm, ops = sdk / 'InfiniLM', smoke / 'ops'
    maca = Path(os.environ.get('MACA_PATH', '/opt/maca'))
    headers = [include] if include else [lm/'third_party/json/single_include', lm/'third_party/spdlog/include']
    headers += [lm/'csrc', smoke/'include', sdk/'InfiniRT/include', smoke/'provider/include',
                ops/'include', ops/'generated/include', ops/'src', maca/'include']
    output.mkdir()
    exports = output / 'exports.map'
    exports.write_text('{ global: infinilm_awq; local: *; };\n')
    lib = output / 'w4_bridge.so'
    src = ROOT / 'w4_bridge.cpp'
    subprocess.run(['g++', '-std=c++17', '-O1', '-fPIC', '-pthread', '-shared', '-DWITH_METAX=1',
                    '-DINFINILM_METAX_AWQ=1', '-DUSE_INFINIRT_GRAPH', '-D_GLIBCXX_USE_CXX11_ABI='+str(record['abi']),
                    *['-I'+str(p) for p in headers], src, *objects, '-Wl,--gc-sections', '-Wl,-z,defs',
                    '-Wl,--version-script='+str(exports), f'-L{maca}/lib', f'-L{maca}/lib64',
                    '-lmcblas', '-lmcruntime', '-lmccompiler', f'-Wl,-rpath,{maca}/lib:{maca}/lib64',
                    '-o', lib], check=True, timeout=180)
    symbols = subprocess.check_output(['nm', '-C', lib], text=True)
    if 'W4Execution::forward(' not in symbols or ' project_awq_words' not in symbols or 'W4Marlin' in symbols:
        raise ValueError('Unexpected projection path')
    fn = bind(lib)
    error = ctypes.create_string_buffer(512)
    if fn(*([None]*5), 1, 128, 64, error, len(error)) != 1 or b'Expected BF16' not in error.value:
        raise RuntimeError('Invalid buffers accepted')
    result = dict(stage='bridge_link_only', device_run=False, source=sha(src), library=sha(lib),
                  smoke=record, objects={p.name: sha(p) for p in objects})
    (output/'result.json').write_text(json.dumps(result, indent=2))
    print('LINK_ONLY', result['library'], len(objects), 'objects; invalid buffers rejected')


def bind(lib):
    fn = ctypes.CDLL(str(lib.resolve())).infinilm_awq
    fn.argtypes = [ctypes.c_void_p]*5 + [ctypes.c_int]*3 + [ctypes.c_char_p, ctypes.c_size_t]
    fn.restype = ctypes.c_int
    return fn


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('sdk', 'smoke', 'output', '--include'):
        parser.add_argument(arg, type=Path)
    build(**vars(parser.parse_args()))
