from pathlib import Path
import sys

try:
    import numpy as np
    import torch
except ImportError:
    raise SystemExit(77)
if not torch.cuda.is_available():
    raise SystemExit(77)
sys.path.insert(0, str(Path(sys.argv[1]).resolve().parent))
from subframe import SubframeSolver

n, h, w = 4, 64, 64
f, z = 60., 5.
centers = np.array([[0,0,0], [.7,.1,0], [-.2,.6,0], [.35,-.7,0]], np.float64)
poses = np.repeat(np.eye(4, dtype=np.float64)[None,:3], n, axis=0)
poses[:,:,3] = -centers
k = np.repeat(np.array([[f,0,w/2],[0,f,h/2],[0,0,1.]])[None],n,axis=0)
images = torch.full((n,h,w,3),111,device='cuda',dtype=torch.uint8)
yy,xx = np.meshgrid(np.arange(h)+.5,np.arange(w)+.5,indexing='ij')
offsets = np.array([-.011,.013,-.002,.006])
s = SubframeSolver()
for speed in (0, 25):
    shifts = (-centers[:,:2] + offsets[:,None]*[speed,0])*f/z
    maps = np.ones((n,n,h,w,3), np.float32)
    for i in range(n):
        for j in range(n):
            maps[i,j,:,:,0] = xx + shifts[j,0] - shifts[i,0]
            maps[i,j,:,:,1] = yy + shifts[j,1] - shifts[i,1]
    maps = torch.from_numpy(maps).cuda()
    current = s.solve(maps,images,poses,k,offsets)
    assert len(current.xyz) > 100
    assert abs(float(current.xyz[:,2].median())-z) < .10
    moving = torch.count_nonzero(current.velocity.norm(dim=1) > 1.).item()
    static = s.solve(maps,images,poses,k,offsets,fit_motion=False)
    assert not torch.count_nonzero(static.velocity).item()
    if speed == 0:
        torch.testing.assert_close(static.xyz,current.xyz,rtol=0,atol=0)
        # A calibrated pair is enough even when 6DoF is enabled for the run.
        pair = s.solve(maps[:2,:2],images[:2],poses[:2],k[:2],offsets[:2])
        assert len(pair.xyz) > 100
        assert bool((pair.observations == 2).all())
        assert not torch.count_nonzero(pair.velocity).item()
        torch.testing.assert_close(pair.xyz[:,2],torch.full_like(pair.xyz[:,2],z),rtol=0,atol=.001)
    else:
        assert len(static.xyz) < len(current.xyz)
    if speed == 0:
        assert moving == 0
    else:
        assert moving > len(current.xyz)*.9
        # Damping biases the recovered motion slightly toward zero.
        assert abs(float(current.velocity[:,0].median())-speed) < 1.5
    print('velocity',speed,'tracks',len(current.xyz),'dynamic',moving,'z median',float(current.xyz[:,2].median()),flush=True)


# Distant static surfaces need multi-camera validation, not a fixed parallax cutoff.
for far_z in (100., 500.):
    shifts = -centers[:,:2]*f/far_z
    far_maps = np.ones((n,n,h,w,3),np.float32)
    for i in range(n):
        for j in range(n):
            far_maps[i,j,:,:,0] = xx + shifts[j,0] - shifts[i,0]
            far_maps[i,j,:,:,1] = yy + shifts[j,1] - shifts[i,1]
    far_maps = torch.from_numpy(far_maps).cuda()
    far = s.solve(far_maps,images,poses,k,np.zeros(n),fit_motion=False)
    assert len(far.xyz) > 100
    assert abs(float(far.xyz[:,2].median())/far_z - 1.) < .005
    assert bool((far.observations >= 3).all())
    pair = s.solve(far_maps[:2,:2],images[:2],poses[:2],k[:2],np.zeros(2),fit_motion=False)
    assert len(pair.xyz) == 0, "Weak-parallax pairs require third-camera support"


from trajectory_init import OwnerFrame, Trajectories, apply_knn_after, infer_temporal_velocity, merge, frontmost_owners, raster_pixels

from subframe_seeds import first_in_voxel

# This keeps the earliest batch on equal coordinates. Wide and nonfinite
# grids use the same ordering as the structured sort.
cells = np.array([[3,-2,0],[-3,4,0],[3,-2,0],[3,-2,-1],[-3,4,0],[-3,5,1]],dtype=np.float32)
for grid in (cells,cells[:0],cells*float(2**25),cells*float(2**66),
             np.concatenate((cells,np.full((1,3),np.nan,dtype=np.float32)))):
    np.testing.assert_array_equal(first_in_voxel(grid),np.unique(grid,axis=0,return_index=True)[1])

keys = np.array([2,0,2,2,1,0])
depth = np.array([4.,2.,1.,1.,8.,2.])
for pixels in (3,128):
    np.testing.assert_array_equal(frontmost_owners(keys,depth,pixels),[1,4,2])
assert not frontmost_owners(keys[:0],depth[:0],3).size
pixels = np.array([[-.1,.5],[-0.,0.],[.999,1.999],[2.999,.5],[3.,0.],[.5,2.],
                   [np.nan,0.],[1.,np.inf]],dtype=np.float32)
np.testing.assert_array_equal(raster_pixels(pixels,3,2),[[1,2,3],[0,0,2],[0,1,0]])

# The rear track projects to the same pixel. Only the front observation
# contributes color and a supported velocity into reconstruction.
pose = np.eye(4,dtype=np.float32)[None,:3]
xyz = np.array([[0,0,2],[0,0,3],[0,0,2]],dtype=np.float32)
uv = np.array([[[.5,.5]],[[.5,.5]],[[1.5,.5]]],dtype=np.float32)
image = np.array([[[180,40,40],[30,90,30]]],dtype=np.uint8)
owner = OwnerFrame.from_tracks(0.,xyz,uv,np.zeros_like(xyz),[image],pose,[0.],
                              [np.array([[True,False]])])
assert len(owner.xyz) == 1
np.testing.assert_array_equal(owner.xyz[0],xyz[0])
np.testing.assert_allclose(owner.rgb[0],image[0,0]/255)

# Reprojection adds an unmeasured camera owner without borrowing its image color.
# The later exposure moves the front track into the next pixel.
owner_xyz = np.array([[1.,1.,2.],[1.,1.,4.]],dtype=np.float32)
owner_uv = np.full((2,2,2),np.nan,dtype=np.float32)
owner_uv[0,0] = [.5,.5]
owner_vel = np.array([[4.,0.,0.],[0.,0.,0.]],dtype=np.float32)
source_rgb = np.array([[180,40,40],[100,90,80]],dtype=np.uint8)
later = np.full_like(image,240)
projected_owner = OwnerFrame.from_tracks(0.,owner_xyz,owner_uv,owner_vel,[image,later],
    np.repeat(pose,2,axis=0),[0.,.5],[None,None],intrinsics=np.repeat(np.eye(3)[None],2,axis=0),
    track_rgb=source_rgb)
assert (projected_owner.owned_pixels, projected_owner.raster_pixels) == (3,4)
assert projected_owner.single_view_candidates == 1
np.testing.assert_allclose(projected_owner.rgb,source_rgb / 255.)

# Budget selection keeps a point in each interval of the spatially ordered cloud.
positions_for_budget = np.c_[np.arange(6),np.zeros(6),np.ones(6)].astype(np.float32)
pixels = np.zeros((6,2,2),dtype=np.float32)
pixels[:,:,0] = (np.arange(6)+.5)[:,None]
pixels[:,:,1] = .5
pixels[[0,3,5],1] = np.nan
frames_for_budget = [np.full((1,6,3),100,dtype=np.uint8)]*2
measured_pixels = {}
def record_depth(camera, width, height, x, y, z):
    assert (width,height) == (6,1)
    measured_pixels[camera] = x.copy()
    np.testing.assert_array_equal(y,np.zeros(len(x)))
    np.testing.assert_array_equal(z,np.ones(len(x)))

estimated = OwnerFrame.from_tracks(0.,positions_for_budget,pixels,np.zeros_like(positions_for_budget),
                                   frames_for_budget,np.repeat(pose,2,axis=0),[0.,0.],[None,None],
                                   budget=2,error=np.array([.1,1.,.5,.1,2.,.1]),on_depth=record_depth)
np.testing.assert_array_equal(measured_pixels[0],np.arange(6))
np.testing.assert_array_equal(measured_pixels[1],[1,2,4])
np.testing.assert_array_equal(estimated.xyz,positions_for_budget[[2,4]])
assert (estimated.visible_candidates,estimated.single_view_candidates,estimated.single_view_retained) == (6,3,0)

depth_step = np.array([[0,0,2],[0,0,3],[0,0,2]],dtype=np.float32)
projected = np.array([[[.5,.5]],[[1.5,.5]],[[3.5,.5]]],dtype=np.float32)
colors = [np.full((1,4,3),100,dtype=np.uint8)]
smooth = OwnerFrame.from_tracks(0.,depth_step,projected,np.zeros_like(depth_step),colors,pose,[0.],
                                [None],depth_edge_relative=.04)
np.testing.assert_array_equal(smooth.xyz,depth_step[2:])
assert smooth.depth_edge_observations_rejected == 2

# A point in front of a smooth measured wall is rejected with two
# independent votes. Occluded points and a single contradiction stay valid.
def check_cross_view_filter():
    view_size = 7
    view_center = 3.5
    wall_pixels = np.array([(x+.5,y+.5) for y in range(2,5) for x in range(2,5)],np.float32)
    wall = np.column_stack(((wall_pixels-view_center)*6,np.full(len(wall_pixels),6.)))
    xyz = np.vstack(([0,0,3],wall,[0,0,9])).astype(np.float32)
    observations = np.full((len(xyz),3,2),np.nan,dtype=np.float32)
    observations[1:-1,1:] = wall_pixels[:,None]
    observations[0,0] = view_center
    observations[-1,0] = [1.5,1.5]
    images = [np.full((view_size,view_size,3),value,np.uint8) for value in (100,141,182)]
    fallback = np.full(xyz.shape,220,dtype=np.uint8)
    poses = np.repeat(pose,3,axis=0)
    intrinsics = np.repeat(np.array([[[1,0,view_center],[0,1,view_center],[0,0,1.]]]),3,axis=0)
    phase = np.array([0.,1.,1.])
    velocity = np.zeros_like(xyz)
    from trajectory_init import cross_view_votes

    def owners_cross(masks, projected=None):
        votes = s.cross_view_mask(torch.from_numpy(xyz).cuda(),torch.from_numpy(velocity).cuda(),
                                  torch.from_numpy(observations).cuda(),poses,intrinsics,phase,masks,
                                  view_size,view_size,(view_size,view_size))
        cpu,_ = cross_view_votes(xyz,observations,velocity,images,poses,phase,masks,intrinsics,None)
        np.testing.assert_array_equal(((votes[None,:] >> np.arange(3)[:,None]) & 1) != 0,cpu)
        reference = OwnerFrame.from_tracks(
            0.,xyz,observations,velocity,images,poses,phase,masks,True,
            intrinsics=projected,track_rgb=fallback,cross_view_mask=votes)
        if projected is not None:
            total,color,color_count,exposure,dropped = s.projected_owners(
                torch.from_numpy(xyz).cuda(),torch.from_numpy(velocity).cuda(),
                torch.from_numpy(observations).cuda(),poses,intrinsics,phase,masks,
                torch.from_numpy(np.stack(images)).cuda(),torch.from_numpy(votes).cuda(),True)
            actual = OwnerFrame.from_counts(0.,xyz,velocity,total,color,color_count,exposure,
                                            reference.raster_pixels,fallback,None,None,cross_rejected=dropped)
            np.testing.assert_array_equal(actual.xyz,reference.xyz)
            np.testing.assert_array_equal(actual.exposure_times,reference.exposure_times)
            np.testing.assert_allclose(actual.rgb,reference.rgb,atol=1e-7)
            assert actual.cross_view_observations_rejected == reference.cross_view_observations_rejected
            assert actual.owned_pixels == reference.owned_pixels
        return reference

    for mode in (None,intrinsics):
        filtered = owners_cross([None]*3,mode)
        assert not np.any(np.all(filtered.xyz == xyz[0],axis=1))
    assert np.any(np.all(owners_cross([None]*3).xyz == xyz[-1],axis=1))
    masked = np.zeros((view_size,view_size),dtype=bool)
    assert np.any(np.all(owners_cross([None,None,masked]).xyz == xyz[0],axis=1))
    owners_cross([None,None,masked],intrinsics)
    velocity[0,2] = 3.
    assert np.any(np.all(owners_cross([None]*3,intrinsics).xyz == xyz[0],axis=1))

check_cross_view_filter()

def check_depth_color_verification():
    size = 7
    amounts = np.array([[0,0,4],[0,0,2]],np.float32)
    points = torch.from_numpy(amounts).cuda()
    motion = torch.zeros_like(points)
    phase = np.zeros(3)
    poses = np.repeat(pose,3,axis=0)
    intrinsics = np.repeat(np.array([[[1,0,3.5],[0,1,3.5],[0,0,1.]]]),3,axis=0)
    images = torch.tensor([100,110,250],dtype=torch.uint8,device="cuda")[:,None,None,None].expand(3,size,size,3).contiguous()
    uv = torch.full((2,3,2),float("nan"),device="cuda")
    uv[0,:,:] = 3.5

    def verify():
        return s.verify_track_views(points,motion,uv,poses,intrinsics,phase,[None]*3,images,(size,size))

    evidence,rgb = verify()
    # The third view has agreeing depth but inconsistent color.
    assert evidence[0].item() == 256+3
    np.testing.assert_array_equal(rgb[0].cpu().numpy(),[105,105,105])
    assert evidence[1].item() == 0
    # A nearer observed surface invalidates the second depth confirmation.
    uv[1,1] = 3.5
    evidence,_ = verify()
    assert evidence[0].item() == 256
    assert evidence[1].item() == 0
    # With no agreeing pair in depth, neither the color nor geometry may seed.
    uv[0,2] = float("nan")
    evidence,_ = verify()
    assert evidence[0].item() == 0

check_depth_color_verification()

def check_depth_gap_recovery():
    size = 15
    points = torch.tensor([[0.,0,8.],[0.,0,4.]],device="cuda")
    motion = torch.zeros_like(points)
    cameras = np.repeat(pose,2,axis=0)
    cameras[1,0,3] = -1.25
    intrinsics = np.repeat(np.array([[[8,0,7.5],[0,8,7.5],[0,0,1.]]]),2,axis=0)
    uv = torch.full((2,2,2),float("nan"),device="cuda")
    uv[0] = torch.tensor([[6.5,7.5],[6.25,7.5]],device="cuda")
    texture = torch.arange(size,device="cuda",dtype=torch.uint8).mul(10)
    images = texture[None,None,:,None].expand(2,size,size,3).contiguous()

    def verify(rgb, recover):
        evidence,_ = s.verify_track_views(points,motion,uv,cameras,intrinsics,np.zeros(2),[None]*2,rgb,
                                           (size,size),recover_gaps=recover)
        return evidence[0].item()

    assert verify(images,False) == 0
    assert verify(images,True) == 512+256+3
    assert verify(torch.full_like(images,60),True) == 256
    uv[1,0] = torch.tensor([7.5,7.5],device="cuda")
    assert verify(images,True) == 0

check_depth_gap_recovery()

def check_camera_gain_fit():
    levels = np.tile(np.arange(36,150,dtype=np.uint8),12)
    base = np.repeat(levels[:,None],3,axis=1)
    corrected_input = np.rint(base*1.18).astype(np.uint8)
    pairs = np.tile([0,1],(len(base),1))
    gains,tables,audit = s.fit_camera_colors(3,pairs,np.column_stack((base,corrected_input)))
    np.testing.assert_array_equal(gains[[0,2]],np.ones((2,3),np.float32))
    assert (gains[1] < 1).all() and (audit[5:] < audit[2:5]).all()
    restored = tables[1][np.arange(3),corrected_input]
    assert np.abs(restored.astype(int)-base).mean() < np.abs(corrected_input.astype(int)-base).mean()
    np.testing.assert_array_equal(tables,s.camera_color_tables(gains))
    held = np.zeros(len(base),dtype=np.uint8)
    held[::5] = 1
    explicit,_,audit = s.fit_camera_colors(3,pairs,np.column_stack((base,corrected_input)),held)
    assert audit[0] == len(base)-held.sum() and audit[1] == held.sum()
    assert (explicit[1] < 1).all()
    # A camera brightens between exposure groups: the fit group alone wants a
    # gain above one, but it must not be applied to the reserved group.
    train = np.column_stack((base,np.rint(base*.8).astype(np.uint8)))
    reserved = np.column_stack((base,np.rint(base*1.2).astype(np.uint8)))
    split_pairs = np.tile([0,1],(2*len(base),1))
    split_rgb = np.concatenate((train,reserved),axis=0)
    split_flags = np.r_[np.zeros(len(base),np.uint8),np.ones(len(base),np.uint8)]
    rejected,_,audit = s.fit_camera_colors(2,split_pairs,split_rgb,split_flags)
    np.testing.assert_array_equal(rejected,np.ones((2,3),np.float32))
    np.testing.assert_array_equal(audit[2:5],audit[5:])

check_camera_gain_fit()

# Depth export uses the same threshold as timed seed ownership.
from depth_output import DepthOutput
from io import StringIO
from tempfile import TemporaryDirectory

with TemporaryDirectory() as temporary:
    root = Path(temporary)
    for threshold, expected in ((.04, [0,0,0,2]), (.75, [2,3,0,2]), (0., [2,3,0,2])):
        export = DepthOutput(root / "output.blitzdata", {})
        export.owners(0,4,1,np.array([0,1,3]),np.zeros(3,dtype=np.intp),depth_step[:,2])
        records = StringIO()
        export.records(records,threshold)
        assert records.getvalue() == 'depth 0 "output.depth/000000.pfm"\n'
        np.testing.assert_array_equal(export.mapped(0),[expected])
        export.discard()

# A conflict goes to the closest observation, with input order breaking
# equal distances. A losing observation can still take an unused next rank.
from trajectory_init import assign

previous_xyz = np.array([[0.,0,0],[1.5,0,0]],dtype=np.float32)
observed_xyz = np.array([[.5,0,0],[.25,0,0],[.25,0,0],[10.,0,0]],dtype=np.float32)
previous_rgb = np.zeros_like(previous_xyz)
observed = OwnerFrame(.5,observed_xyz,np.zeros_like(observed_xyz),np.zeros_like(observed_xyz))
np.testing.assert_array_equal(
    assign(previous_xyz,previous_rgb,np.zeros_like(previous_xyz),observed,.5,2.,1.),
    [1,0,-1,-1])

# One moving and one static track both merge. A nearer observation with
# inconsistent color must not become the correction's next-frame owner.
vector = lambda rows: np.array(rows,dtype=np.float32)
positions = [(0,0,0),(6,0,0)]
color = [(1,0,0),(0,0,1)]
velocity = [(1,0,0),(0,0,0)]
frames = [
    OwnerFrame(0.,vector(positions),vector(color),vector(velocity)),
    OwnerFrame(.5,vector([(.65,0,0),positions[1],(.51,0,0)]),
               vector([*color,(0,1,0)]),vector([*velocity,(0,0,0)])),
]
voxel = .651134
cloud = merge(frames,voxel,.5)
assert len(cloud.xyz) == 3
assert np.count_nonzero(cloud.duration > 0) == 3
corrected, attached = apply_knn_after(cloud,frames,voxel)
assert (corrected,attached) == (1,1)
colors = cloud.rgb.argmax(axis=1)
np.testing.assert_allclose(cloud.velocity[colors == 0], [[1.3,0,0]], atol=1e-6)
np.testing.assert_array_equal(cloud.velocity[colors == 2], [[0,0,0]])
static_only = Trajectories(vector([[0.,0.,0.]]),vector([color[0]]),
                           vector([[0.,0.,0.]]),vector([0.]),vector([.1]))
static_frames = [OwnerFrame(0.,vector([[0.,0.,0.]]),vector([color[0]]),vector([[1.,0.,0.]])),
                 OwnerFrame(.5,vector([[.65,0.,0.]]),vector([color[0]]),vector([[1.,0.,0.]]))]
_, static_attached = apply_knn_after(static_only,static_frames,voxel)
assert static_attached == 0 and not np.any(static_only.velocity)

zero_motion = [OwnerFrame(f.time,f.xyz,f.rgb,np.zeros_like(f.velocity)) for f in frames]
assert infer_temporal_velocity(zero_motion,voxel) == 2
for frame in zero_motion:
    np.testing.assert_allclose(frame.velocity[0],[1.3,0,0],atol=1e-6)
    assert not np.count_nonzero(frame.velocity[1:])


timed = [OwnerFrame(f.time,f.xyz.copy(),f.rgb,np.zeros_like(f.velocity),np.full(len(f.xyz),stamp))
         for f,stamp in zip(frames,(.1,.5))]
assert infer_temporal_velocity(timed,voxel) == 2
np.testing.assert_allclose(timed[0].velocity[0],[1.625,0,0],atol=1e-6)
np.testing.assert_allclose(timed[0].xyz[0],[-.1625,0,0],atol=1e-6)

from subframe_seeds import camera_batches, voxel_winners

# Packed keys preserve the old ordering and tie-breaking; huge scenes retain the tuple fallback.
voxels = torch.tensor([[1,2,3],[-1,0,0],[1,2,3],[1,2,3],[1,2,3],[-1,0,0]],device="cuda")
support = torch.tensor([2,4,4,4,4,2],device="cuda",dtype=torch.int16)
residual = torch.tensor([0.,.5,.5,.2,.2,.1],device="cuda")
for scale in (1,2**30):
    winners = voxel_winners(voxels*scale,support,residual)
    assert winners.tolist() == [1,3]

wide_rig = np.column_stack([np.arange(24), np.zeros((24,2))])
batches = list(camera_batches(wide_rig))
assert set(index for batch in batches for index in batch) == set(range(24))
assert all(4 <= len(batch) <= 8 and len(set(batch)) == len(batch) for batch in batches)

from pair_graph import camera_pairs

triples = camera_pairs(wide_rig,3)
assert len(triples) < len(camera_pairs(wide_rig,0))
assert all(sum(index in pair for pair in triples) >= 3 for index in range(24))


from types import SimpleNamespace
from subframe import Tracks
from subframe_seeds import SubframeSeeds


class FakeMatcher:
    size = (8,8)
    centers = torch.zeros((8,8,2))
    calls = 0

    def prepare(self, rgb):
        return SimpleNamespace(pixels=torch.from_numpy(rgb))

    def directed_device(self, source, target):
        self.calls += 1
        direction = int(source.pixels[0,0,0])*16+int(target.pixels[0,0,0])
        return torch.full((8,8,2),float(direction)),torch.ones((8,8))


class BatchedMatcher(FakeMatcher):
    def iter_pairs_device(self, prepared, pairs):
        for first, second in pairs:
            yield (self.directed_device(prepared[first], prepared[second]),
                   self.directed_device(prepared[second], prepared[first]))


class RecordingSolver:
    def __init__(self):
        self.maps = []

    def solve(self, maps, images, poses, intrinsics, offsets, **options):
        self.maps.append(maps.clone())
        return Tracks(torch.empty((0,3)),torch.empty((0,3)),torch.empty((0,len(images),2)),
                      torch.empty((0,)),torch.empty((0,)),torch.empty((0,3),dtype=torch.uint8))


indices = list(range(9))
rig = np.column_stack([np.arange(9),np.zeros((9,2))])
views = [(index,index) for index in indices]
calibration = {
    i: [8,8,4,4,*np.column_stack((np.eye(3),-center)).ravel()]
    for i,center in enumerate(rig)
}
times = dict.fromkeys(indices,.5)

def fake_image(index):
    return np.full((8,8,3),index,dtype=np.uint8)


shared = SubframeSeeds(25.,.5,2,.05,3)
shared.solver = RecordingSolver()
cached = BatchedMatcher()
shared.frame(views,calibration,times,fake_image,cached,100,{})

reference = SubframeSeeds(25.,.5,2,.05,3)
reference.solver = RecordingSolver()
uncached = FakeMatcher()
from subframe_seeds import camera_batches_for_pairs
global_pairs = reference.pairs(rig, np.full(len(rig), .5))
for batch, local_pairs in camera_batches_for_pairs(rig, global_pairs):
    reference.solve_batch([views[i] for i in batch],calibration,times,
                          fake_image,uncached,100,{},pairs=local_pairs)
assert shared.matched_pairs == len(global_pairs)
assert cached.calls == 2*len(global_pairs)
assert cached.calls + 2*shared.reused_pairs == uncached.calls
for actual,expected in zip(shared.solver.maps,reference.solver.maps):
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)


from tempfile import TemporaryDirectory
from dense import manifest_capture_fps, synchronized_views
from trajectory_init import Trajectories, limit_trajectories
from trajectory_store import OwnerFrames, merge_spooled

# Temporal KNN stores individual exposure times and normalizes owner positions before merging.
with TemporaryDirectory(prefix="blitz-spooled-exposures-") as folder:
    owners = OwnerFrames(Path(folder),0)
    clocked = []
    for start,exposure in ((0.,.03),(.4,.36),(.93,.96)):
        frame = OwnerFrame(start,vector([[1.5*exposure,0,0],positions[1]]),vector(color),
                           np.zeros((2,3),dtype=np.float32),np.array([exposure,start]))
        clocked.append(frame)
        owners.append(frame)
    try:
        assert infer_temporal_velocity(owners,voxel,owners.write) == 3
        assert infer_temporal_velocity(clocked,voxel) == 3
        for disk,memory in zip(owners,clocked,strict=True):
            np.testing.assert_array_equal(disk.exposure_times,memory.exposure_times)
            np.testing.assert_array_equal(disk.xyz,memory.xyz)
            np.testing.assert_array_equal(disk.velocity,memory.velocity)
            np.testing.assert_allclose(disk.velocity[0],[1.5,0,0],atol=1e-6)
    finally:
        owners.close()

# Force a spill, preserving the global order, time quotas and KNN results.
with TemporaryDirectory(prefix="blitz-spooled-tracks-") as folder:
    test_frames = [*frames, OwnerFrame(.9,vector([[1.15,0,0],positions[1]]),vector(color),vector(velocity))]
    first = test_frames[0]
    owners = OwnerFrames(Path(folder),first.xyz.nbytes+first.rgb.nbytes+first.velocity.nbytes)
    owners.append(first)
    assert owners.directory is None
    for frame in test_frames[1:]:
        owners.append(frame)
    assert owners.directory.is_dir()
    try:
        for apply_knn in (False,True):
            memory = merge(test_frames,voxel,.5)
            expected_counts = apply_knn_after(memory,test_frames,voxel) if apply_knn else (0,0)
            for cap in (1,2,20):
                expected = limit_trajectories(memory,cap)
                actual,retired,moving,corrected,attached,*_ = merge_spooled(owners,voxel,.5,cap,apply_knn)
                assert retired == len(memory.xyz) and moving == np.any(memory.velocity != 0,axis=1).sum()
                assert (corrected,attached) == expected_counts
                for field in Trajectories.__dataclass_fields__:
                    np.testing.assert_array_equal(getattr(actual,field),getattr(expected,field),err_msg=field)
                for path in owners.directory.glob("tracks-*.bin"):
                    path.unlink()
    finally:
        owners.close()
    assert not list(Path(folder).iterdir())


with TemporaryDirectory(prefix="blitz-subframe-clock-") as folder:
    manifest = Path(folder)/"dataset.blitzdata"
    views = ["BLITZ_DATASET 1", "# capture_fps 40", "frame_interval .5"]
    for camera in (0,1):
        for index,stamp in enumerate((0,0,.5,1)):
            views.append(f'view "camera{camera}_{index}.png" {stamp} 0 8 8 4 4 '
                         f'1 0 0 {camera} 0 1 0 0 0 0 1 0')
    manifest.write_text("\n".join(views)+"\n",encoding="ascii")
    groups,interval,_,_ = synchronized_views(manifest,distinct_exposures=True)
    assert manifest_capture_fps(manifest) == 40 and interval == .5
    assert [len(group) for group in groups] == [2,2,2]
    assert [[index for index,_ in group] for group in groups] == [[0,4],[2,6],[3,7]]

# A binding output cap still preserves velocity-bearing points and chronological coverage.
stamps = np.array([.8, .2, .6, .1, .9, .3, .7, .4, .5, 0.])
positions = np.zeros((len(stamps),3))
velocity = positions.copy()
velocity[0,0] = 1.
cloud = Trajectories(positions,positions,velocity,stamps,np.ones_like(stamps))
limited = limit_trajectories(cloud,4)
assert len(limited.xyz) == 4 and np.count_nonzero(limited.velocity) == 1
assert set(limited.time) == {0.,.3,.6,.8}
assert limit_trajectories(cloud,10) is cloud

# 3-tier conservation with motion_step: moving conserved ahead of short-lived static, keeping clip-long static floor.
tier_times = np.linspace(0., 1., 12, dtype=np.float32)
tier_xyz = np.zeros((12, 3), np.float32)
tier_vel = np.zeros((12, 3), np.float32)
tier_vel[:4, 0] = 1.0  # 4 moving
tier_dur = np.array([0.2]*4 + [3.0]*4 + [0.4]*4, np.float32)  # 4 moving, 4 clip-static, 4 short-lived static
tier_cloud = Trajectories(tier_xyz, tier_xyz, tier_vel, tier_times, tier_dur)
tier_limited = limit_trajectories(tier_cloud, 6, motion_step=0.1, voxel=0.1)
assert len(tier_limited.xyz) == 6
assert np.count_nonzero(tier_limited.velocity[:, 0]) == 4
assert np.sum(tier_limited.duration >= 2.5) >= 1
