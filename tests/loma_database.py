"""Exercise the learned pose worker's database handoff without model weights."""
import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

if any(importlib.util.find_spec(name) is None for name in ("cv2","numpy","pycolmap")):
    sys.exit(77)

import cv2
import numpy as np
import pycolmap


def main(binary):
    sys.path.insert(0,str(binary.parent.resolve()))
    from loma_pose import Features,build_database,pairs

    class SyntheticMatcher:
        def __init__(self, lens):
            self.lens = np.asarray(lens)
            rng = np.random.default_rng(241)
            self.world = rng.uniform([-1,-1,3],[1,1,7],(100,3))
            ids = np.arange(len(self.world),dtype=np.uint32)
            self.index_matches = np.column_stack((ids,ids))

        def extract(self, path):
            n = int(path.stem[-1])
            local = self.world + [n*.3,0,n*.025]
            pixels = (local[:,:2]/local[:,2:]*self.lens[:2]+self.lens[2:]).astype(np.float32)
            return Features(pixels,None,None,800,600)

        def match(self, first, second):
            return self.index_matches

    assert list(pairs(4,"exhaustive")) == list(pairs(4,"sequential"))
    assert (0,10) in pairs(12,"sequential") and (0,11) not in pairs(12,"sequential")
    with TemporaryDirectory(prefix="blitz-loma-database-") as scratch:
        run = Path(scratch)
        for i,prefix in enumerate(("camera_", "camera ")):
            images = run/f"input-{i}"
            images.mkdir()
            for n in range(3):
                cv2.imwrite(str(images/f"{prefix}{n}.png"),np.zeros((600,800,3),np.uint8))
            database = run/f"output-{i}.db"
            lens_params = [866,892,401,298] if i else [960,960,400,300]
            intrinsics = {f"{prefix}{n}.png": lens_params for n in range(3)} if i else None
            build_database(images,database,SyntheticMatcher(lens_params),"PINHOLE","exhaustive",intrinsics)
            db = pycolmap.Database.open(database)
            try:
                assert db.num_images() == 3
                assert db.num_verified_image_pairs() == 3
                if intrinsics is not None:
                    lens = db.read_camera(1)
                    assert lens.has_prior_focal_length
                    np.testing.assert_array_equal(lens.params,lens_params)
                for left,right in pairs(3,"exhaustive"):
                    assert db.read_matches(left+1,right+1).shape == (100,2)
                    assert db.read_two_view_geometry(left+1,right+1).inlier_matches.shape == (100,2)
            finally:
                db.close()
        assert not list(run.glob(".loma-*"))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
