"""CPU regressions for focal metadata, fallback, and COLMAP camera priors."""
import importlib.util
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

if any(importlib.util.find_spec(name) is None for name in ("cv2", "numpy", "pycolmap", "PIL")):
    sys.exit(77)
sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
from camera_metadata import focal_from_tags, infer_focal, load_sources, number
from loma_pose import camera
import pycolmap
from PIL import Image

assert focal_from_tags({'FocalLength35efl':95.0,'FocalLength':18},1920,1080)[0] is None
assert number('25/1') == 25 and number('25 mm') == 25
assert number('nan') is None and number('0/0') is None
assert focal_from_tags({'FocalLength':25},1920,1080)[0] is None
assert focal_from_tags({'FocalLength':25,'ActiveSensorWidthMm':22.3},1920,1080)[0] == 25*1920/22.3
focal,_ = focal_from_tags({'focal_length_in_35mm_format':'50'},1920,1080)
assert math.isclose(focal,50*math.hypot(1920,1080)/math.hypot(36,24))
for model in ('SIMPLE_RADIAL','PINHOLE','OPENCV'):
    prior = camera(pycolmap,model,800,600,1200)
    assert prior.has_prior_focal_length and prior.params[0] == 1200
    fallback = camera(pycolmap,model,800,600)
    assert not fallback.has_prior_focal_length and fallback.params[0] == 960
with TemporaryDirectory() as tmp:
    root = Path(tmp)
    path = root/'photo.jpg'
    Image.new('RGB',(800,600)).save(path)
    assert infer_focal(pycolmap,path,800,600)[0] is None
    # Actual encoded EXIF read through COLMAP, not a mocked focal estimate.
    exif = Image.Exif()
    exif[34665] = {41989:50}
    Image.new('RGB',(800,600)).save(path,exif=exif)
    focal, audit = infer_focal(pycolmap,path,800,600)
    assert focal and audit['reason'] == 'COLMAP EXIF focal prior'
    source = root/'source.mov'
    source.touch()
    mapping = root/'sources.json'
    mapping.write_text(json.dumps({'photo.jpg':'source.mov'}))
    sources = load_sources(mapping,['photo.jpg'])
    assert sources['photo.jpg'] == source
    with patch('camera_metadata.read_video_tags',return_value=({'FocalLengthIn35mmFormat':50},[])) as read:
        cache = {}
        a,_ = infer_focal(pycolmap,path,800,600,source,cache)
        b,_ = infer_focal(pycolmap,path,1600,1200,source,cache)
        assert b == 2*a and read.call_count == 1
    try:
        load_sources(mapping,['other.jpg'])
        raise AssertionError('Unknown source mapping accepted')
    except ValueError:
        pass
print('Metadata calibration regressions passed')
