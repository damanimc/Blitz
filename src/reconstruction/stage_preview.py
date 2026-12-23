"""Temporary, source-independent point projections for reconstruction diagnostics."""

from pathlib import Path
import shlex

import cv2
import numpy as np
from PIL import Image, ImageDraw


class StagePreview:
    def __init__(self, manifest, folder, cameras=("0000", "0007")):
        from dense_archive import load_dataset_header

        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.views = {name: [] for name in cameras}
        doc, _, _ = load_dataset_header(manifest, include_records=False)
        for v in doc.get("views", []):
            name = v["image"]
            camera_name = Path(name).stem.split("_")[0]
            if camera_name in self.views:
                cal = [*v["intrinsics"], *v["world_to_camera"]]
                self.views[camera_name].append((Path(manifest).parent / name, float(v["time"]),
                                                np.asarray(cal, dtype=np.float32)))
        if any(not self.views[name] for name in cameras):
            raise ValueError("Stage preview cameras are absent from the manifest")
        self.cameras = cameras
        for name in cameras:
            self.views[name].sort(key=lambda row: row[1])
        self.frame_count = min(len(self.views[name]) for name in cameras)
        self.width, self.height = 768, 408

    def _project(self, xyz, rgb, velocity, stamps, duration, camera):
        path, time, calibration = camera
        fx,fy,cx,cy = calibration[:4]
        pose = calibration[4:].reshape(3,4)
        with Image.open(path) as source:
            source_width,source_height = source.size
        width,height = self.width,self.height
        depth = np.full(width*height,np.inf,np.float32)
        colors = np.zeros((width*height,3),np.uint8)
        for start in range(0,len(xyz),250000):
            end = min(start+250000,len(xyz))
            delta = time-stamps[start:end]
            active = (np.abs(delta) <= 3.329043*duration[start:end]
                      if duration is not None else np.ones(end-start,bool))
            if not active.any():
                continue
            point = xyz[start:end][active]+velocity[start:end][active]*delta[active,None]
            projected = point@pose[:,:3].T+pose[:,3]
            z = projected[:,2]
            u = (projected[:,0]/np.maximum(z,1e-8)*fx+cx)*width/source_width
            v = (projected[:,1]/np.maximum(z,1e-8)*fy+cy)*height/source_height
            valid = np.isfinite(u)&np.isfinite(v)&np.isfinite(z)&(z>0)
            valid &= (u>=0)&(u<width)&(v>=0)&(v<height)
            if not valid.any():
                continue
            x = np.rint(u[valid]).astype(np.intp).clip(0,width-1)
            y = np.rint(v[valid]).astype(np.intp).clip(0,height-1)
            key = y*width+x
            closest = z[valid]
            np.minimum.at(depth,key,closest)
            near = closest <= depth[key]+1e-5
            tint = rgb[start:end][active][valid][near]
            colors[key[near]] = np.rint(np.clip(tint,0,1)*255).astype(np.uint8)
        image = colors.reshape(height,width,3)
        image = cv2.dilate(image,np.ones((5,5),np.uint8))
        return Image.fromarray(image)

    def capture(self, index, title, points, *, moving=None, frame_number=None):
        xyz,rgb,velocity = (getattr(points,name) for name in ("xyz","rgb","velocity"))
        stamp,duration = points.time,getattr(points,"duration",None)
        if np.ndim(stamp) == 0:
            stamp = np.full(len(xyz),stamp,np.float32)
        if duration is not None and np.ndim(duration) == 0:
            duration = np.full(len(xyz),duration,np.float32)
        if moving is not None:
            xyz,rgb,velocity,stamp = (value[moving] for value in (xyz,rgb,velocity,stamp))
            if duration is not None:
                duration = duration[moving]
        canvas = Image.new("RGB",(len(self.cameras)*self.width,2*(self.height+24)))
        label = ImageDraw.Draw(canvas)
        for column,name in enumerate(self.cameras):
            camera = self.views[name][0 if frame_number is None else frame_number]
            with Image.open(camera[0]) as source:
                reference = source.convert("RGB").resize((self.width,self.height),Image.Resampling.LANCZOS)
            cloud = self._project(xyz,rgb,velocity,stamp,duration,camera)
            left = column*self.width
            canvas.paste(reference,(left,24))
            canvas.paste(cloud,(left,self.height+48))
            label.text((left+8,6),f"Source | camera {name} | frame {0 if frame_number is None else frame_number+1}/{self.frame_count}",fill="white")
            label.text((left+8,self.height+30),
                       f"{title} | {len(xyz):,} points | 5px markers",fill="white")
        output = (self.folder/f"{index:02d}.png" if frame_number is None else
                  self.folder/f"{index:02d}"/f"{frame_number:03d}.png")
        output.parent.mkdir(parents=True,exist_ok=True)
        canvas.save(output)
        print(f"Stage preview {index}: {title}, {len(xyz)} points",flush=True)
        return output

    def capture_all(self, index, title, points):
        for frame_number in range(self.frame_count):
            self.capture(index,title,points,frame_number=frame_number)
