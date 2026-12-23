"""Compare the shipped cached-map sampler with PyCOLMAP's undistorted bitmap."""
import ctypes
from pathlib import Path
import sys

try:
    import numpy as np
    import pycolmap
except ImportError:
    raise SystemExit(77)

library = ctypes.CDLL(str(Path(sys.argv[1]).resolve()))
warp = library.blitz_colmap_warp
rgb = np.ctypeslib.ndpointer(dtype=np.uint8, ndim=3, flags="C_CONTIGUOUS")
coordinates = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS")
warp.argtypes = [rgb, coordinates, rgb, ctypes.c_int, ctypes.c_int]
warp.restype = None

rng = np.random.default_rng(409)
width, height = 96, 64
options = pycolmap.UndistortCameraOptions(min_scale=1., max_scale=1.)
ys, xs = np.indices((height, width))
centers = np.column_stack((xs.ravel()+.5, ys.ravel()+.5))
for lens in ([0.]*8, [.15,-.04,.005,-.007,.01,0.,0.,0.]):
    camera = pycolmap.Camera(model="FULL_OPENCV", width=width, height=height,
                             params=[77,73,47.2,31.3,*lens])
    target = pycolmap.undistort_camera(options,camera)
    assert (target.width,target.height) == (width,height)
    rays = target.cam_from_img(centers)
    projected = np.ascontiguousarray(camera.img_from_cam(np.column_stack((rays,np.ones(len(rays))))))
    for _ in range(2):
        image = rng.integers(0,256,(height,width,3),dtype=np.uint8)
        expected, _ = pycolmap.undistort_image(options,pycolmap.Bitmap.from_array(image),camera)
        result = np.empty_like(image)
        warp(image,projected,result,width,height)
        np.testing.assert_array_equal(result,expected.to_array())
