"""Build cross-camera depth support from reciprocal learned matches."""

import cv2
import numpy as np

from depth_seeds import DepthView


def spread(length, budget):
    return np.arange(min(length,budget),dtype=np.int64)*length//max(1,min(length,budget))


class FrameDepth:
    def __init__(self, images, calibrations, resolution):
        dims = np.asarray(images[0].size,dtype=np.float32)
        width,height = np.maximum(1,np.rint(dims*min(1.,resolution/max(dims)))).astype(int)
        self.size = np.asarray((width,height),dtype=np.float32)
        self.views = {}
        for image in images:
            camera = np.asarray(calibrations[image.index],dtype=np.float32)
            pose = camera[4:].reshape(3,4)
            scale = np.asarray(image.size,dtype=np.float32)/self.size
            self.views[image.index] = DepthView(
                image.index,np.full((height,width),np.inf,dtype=np.float32),np.zeros((height,width),bool),
                camera[:2]/scale,camera[2:4]/scale-.5,pose[:,:3],pose[:,3],scale,scale*.5,
            )

    def add_pair(self, source, partner, uv, xy):
        if not len(uv):
            return
        a,b = self.views[source],self.views[partner]
        uv,xy = uv*self.size-.5,xy*self.size-.5
        # Closest point between the two calibrated rays, with the same
        # conditioning and two-view reprojection checks as native seeding.
        ca = -a.translation @ a.rotation
        cb = -b.translation @ b.rotation
        da = a.unproject(uv,np.ones(len(uv),np.float32))-ca
        db = b.unproject(xy,np.ones(len(xy),np.float32))-cb
        u = np.einsum("ij,ij->i",da,da)
        v = np.einsum("ij,ij->i",db,db)
        cross = np.einsum("ij,ij->i",da,db)
        det = u*v-cross*cross
        good = det >= .0003*u*v
        da,db,u,v,cross,det,uv,xy = (x[good] for x in (da,db,u,v,cross,det,uv,xy))
        p,q = da @ (cb-ca),db @ (cb-ca)
        ta,tb = (p*v-q*cross)/det,(p*cross-q*u)/det
        points = .5*(ca+cb+da*ta[:,None]+db*tb[:,None])
        pa,za = a.project(points)
        pb,zb = b.project(points)
        valid = ((ta > 0) & (tb > 0) & (za > .001) & (zb > .001) &
                 (np.linalg.norm(pa-uv,axis=1) <= 1.) & (np.linalg.norm(pb-xy,axis=1) <= 1.))
        for view,pixels,z in ((a,pa,za),(b,pb,zb)):
            pixels = np.rint(pixels[valid])
            inside = ((pixels >= 0) & (pixels < self.size)).all(axis=1)
            x,y = pixels[inside].astype(np.int32).T
            np.minimum.at(view.depth,(y,x),z[valid][inside])

    def select(self, verifier, budget, normals=None):
        for view in self.views.values():
            np.isfinite(view.depth,out=view.valid)
            view.valid[:] &= view.depth > .001
            view.depth[~view.valid] = 0.
        return verifier.select(list(self.views.values()),1,budget,normals)

    def uncovered_matches(self, seeds, matches):
        coverage = {i: np.zeros(view.depth.shape,np.uint8) for i,view in self.views.items()}
        for camera,pixels in ((seeds["source"],seeds["uv"]),(seeds["partner"],seeds["xy"])):
            for index in np.unique(camera):
                view = self.views[index]
                x,y = self.grid_indices(pixels[camera==index]/view.image_scale/self.size)
                coverage[index][y,x] = 1
        kernel = np.ones((3,3),np.uint8)
        coverage = {index:cv2.dilate(mask,kernel) for index,mask in coverage.items()}
        for first,second,uv,xy in matches:
            x,y = self.grid_indices(uv)
            u,v = self.grid_indices(xy)
            uncovered = (coverage[first.index][y,x] == 0) | (coverage[second.index][v,u] == 0)
            if uncovered.any():
                yield first,second,uv[uncovered],xy[uncovered]

    def grid_indices(self, normalized):
        return np.clip(np.rint(normalized*self.size-.5),0,self.size-1).astype(np.int32).T
