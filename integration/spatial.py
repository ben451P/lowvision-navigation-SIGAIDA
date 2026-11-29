"""ctypes adapter to the spatial team's C++ projection and SQLite implementation."""
import ctypes as c
from functools import lru_cache
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]

@lru_cache(maxsize=1)
def library():
    suffix = '.dylib' if sys.platform == 'darwin' else '.so'
    path = ROOT / 'spatial/build' / ('libspatial_companion' + suffix)
    if not path.is_file():
        raise RuntimeError('Build the spatial adapter first: cmake -S spatial -B spatial/build && cmake --build spatial/build')
    lib = c.CDLL(str(path))
    doubles = c.POINTER(c.c_double)
    signatures = {
        'spatial_error': ([], c.c_char_p),
        'spatial_open': ([c.c_char_p, c.c_char_p], c.c_void_p),
        'spatial_close': ([c.c_void_p], None),
        'spatial_project': ([c.c_double]*3 + [doubles]*3, c.c_int),
        'spatial_seen': ([c.c_void_p, c.c_char_p, c.c_char_p, doubles], c.c_int),
        'spatial_remember': ([c.c_void_p] + [c.c_char_p]*4 + [doubles, c.c_double, c.c_double], c.c_int),
    }
    for name, (args, result) in signatures.items():
        function = getattr(lib, name)
        function.argtypes, function.restype = args, result
    return lib

def checked(lib, result):
    if result < 0:
        raise ValueError(lib.spatial_error().decode())
    return result

def vector(values, size):
    if len(values) != size:
        raise ValueError(f'Expected {size} spatial values')
    return (c.c_double * size)(*values)

def project(u, v, depth, intrinsics, transform):
    lib = library()
    output = (c.c_double * 3)()
    checked(lib, lib.spatial_project(u, v, depth, vector(intrinsics, 9), vector(transform, 16), output))
    return list(output)

class SpatialStore:
    def __init__(self, path=':memory:'):
        self.lib = library()
        self.handle = self.lib.spatial_open(str(path).encode(), (ROOT/'spatial/schema.sql').read_bytes())
        if not self.handle:
            raise ValueError(self.lib.spatial_error().decode())

    def close(self):
        if self.handle:
            self.lib.spatial_close(self.handle)
            self.handle = None

    def _open(self):
        if not self.handle:
            raise ValueError('Spatial store is closed')

    def remember(self, session, identity, category, personal, point, confidence, stamp):
        self._open()
        checked(self.lib, self.lib.spatial_remember(self.handle, session.encode(), identity.encode(),
                category.encode(), (personal or '').encode(), vector(point, 3), confidence, stamp))

    def seen(self, session, identity):
        self._open()
        stamp = c.c_double()
        result = checked(self.lib, self.lib.spatial_seen(self.handle, session.encode(), identity.encode(), c.byref(stamp)))
        return stamp.value if result else None
