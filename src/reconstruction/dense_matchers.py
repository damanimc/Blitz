"""Dense inference providers with bounded per-image feature reuse."""
from collections import OrderedDict
import os
from typing import NamedTuple

import cv2
import numpy as np


def grid(height, width):
    y,x = np.mgrid[:height,:width].astype(np.float32)
    return np.stack((x+.5,y+.5),axis=-1)


def resize_ufm(image, size):
    return cv2.resize(image,size,interpolation=cv2.INTER_AREA)


def feature_allocations(value):
    if hasattr(value, "untyped_storage"):
        storage = value.untyped_storage()
        size = storage.nbytes()
        if size:
            yield (storage.device, storage.data_ptr(), size)
    elif isinstance(value, (dict, list, tuple)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from feature_allocations(item)


class FeatureCache:
    def __init__(self, budget):
        self.budget = budget
        self.bytes = 0
        self.values = OrderedDict()
        self.references = {}

    def get(self, key):
        if key in self.values:
            self.values.move_to_end(key)
            return self.values[key][0]
        return None

    def remove(self, key):
        _, allocations = self.values.pop(key)
        for allocation in allocations:
            self.references[allocation] -= 1
            if not self.references[allocation]:
                del self.references[allocation]
                self.bytes -= allocation[2]

    def put(self, key, value):
        # Paired encoder results contain views of the same allocation.
        allocations = set(feature_allocations(value))
        if sum(allocation[2] for allocation in allocations) > self.budget:
            return
        if key in self.values:
            self.remove(key)
        for allocation in allocations:
            refs = self.references.get(allocation, 0)
            self.references[allocation] = refs + 1
            self.bytes += allocation[2] if refs == 0 else 0
        self.values[key] = value, allocations
        while self.bytes > self.budget:
            self.remove(next(iter(self.values)))


class PreparedImage(NamedTuple):
    id: int
    pixels: object


class Ufm:
    def __init__(self, preset, weights, cache_mib, native_refine=False):
        import torch
        from uniflowmatch.models.ufm import UniFlowMatchClassificationRefinement
        from ufm_weights import load_ufm

        if cache_mib and hasattr(UniFlowMatchClassificationRefinement,"_encode_image_pairs"):
            class CachedEncoder(UniFlowMatchClassificationRefinement):
                pair_keys = None
                unet_input_keys = {}

                def forward(self, view1, view2):
                    # The refinement model applies its U-Net to the normalized
                    # inputs independently of the other camera in the pair.
                    self.unet_input_keys = {}
                    if self.pair_keys is not None:
                        first,second = view1["img"],view2["img"]
                        if first.shape == second.shape and first.shape[0] == 1:
                            self.unet_input_keys = {
                                id(image): ("unet",key) for image,key in zip((first,second),self.pair_keys)
                            }
                    try:
                        return super().forward(view1,view2)
                    finally:
                        self.unet_input_keys.clear()

                def _encode_image_pairs(self, img1, img2, data_norm_type):
                    if self.pair_keys is None or img1.shape != img2.shape or img1.shape[0] != 1:
                        return super()._encode_image_pairs(img1,img2,data_norm_type)
                    key_a,key_b = self.pair_keys
                    a = self.feature_cache.get(key_a)
                    b = self.feature_cache.get(key_b)
                    if a is None and b is None:
                        a,b = super()._encode_image_pairs(img1,img2,data_norm_type)
                        self.feature_cache.put(key_a,a)
                        self.feature_cache.put(key_b,b)
                    elif a is None:
                        a,_ = super()._encode_image_pairs(img1,img1,data_norm_type)
                        self.feature_cache.put(key_a,a)
                    elif b is None:
                        _,b = super()._encode_image_pairs(img2,img2,data_norm_type)
                        self.feature_cache.put(key_b,b)
                    return a,b

            model_type = CachedEncoder
        else:
            model_type = UniFlowMatchClassificationRefinement
        self.torch = torch
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        self.size = (560,420) if preset == "560" else (980,644)
        model_id = "infinity1096/UFM-Refine"+("-980" if preset == "980" else "")
        self.model = load_ufm(model_type,weights or model_id).cuda()
        self.identity_scaler = False
        if native_refine:
            from ufm_refine import UfmRefiner
            self.model.classification_refinement = UfmRefiner(self.model)
            # Direct inference preserves the reference unmapping only for a full ROI.
            width,height = self.size
            probe = torch.zeros((1,height,width,3))
            first,second,*regions = self.model.image_scaler(probe,probe)
            self.identity_scaler = (first.shape == second.shape == probe.shape and
                                    all(tuple(region.tolist()) == (0,height,0,width) for region in regions))
        self.cached = model_type is not UniFlowMatchClassificationRefinement
        _, total_vram = torch.cuda.mem_get_info() if torch.cuda.is_available() else (0, 0)
        self._low_vram = total_vram > 0 and total_vram <= 10 * 1024**3
        self._unet_raw_forward = None
        if self.cached:
            free,_ = torch.cuda.mem_get_info()
            self.model.feature_cache = FeatureCache(min(cache_mib*1024**2, 160*1024**2, free//4))
            unet = getattr(self.model,"unet_feature",None)
            if unet is not None and os.getenv("BLITZ_UFM_UNET_REUSE","1") != "0":
                forward = unet.forward
                self._unet_raw_forward = forward

                def cached_unet(image):
                    key = self.model.unet_input_keys.get(id(image))
                    if key is None:
                        return forward(image)
                    cached = self.model.feature_cache.get(key)
                    if cached is None:
                        cached = forward(image)
                        self.model.feature_cache.put(key,cached)
                    return cached

                unet.forward = cached_unet
        self.centers = grid(*self.size[::-1])
        if self.identity_scaler:
            from uniception.models.encoders.image_normalizations import IMAGE_NORMALIZATION_DICT

            normalization = IMAGE_NORMALIZATION_DICT[self.model.encoder.data_norm_type]
            self.mean = normalization.mean.view(1,3,1,1).cuda()
            self.std = normalization.std.view(1,3,1,1).cuda()
            self.device_centers = torch.from_numpy(self.centers).cuda()
        self.next_id = 0

    def prepare(self, image):
        pixels = resize_ufm(image,self.size)
        result = PreparedImage(self.next_id,self.torch.from_numpy(pixels).cuda())
        self.next_id += 1
        return result

    def prepare_batch_device(self, gpu_images):
        """Prepare already-uploaded uint8 HWC CUDA tensors with batched GPU area resize."""
        out = []
        target_hw = self.size[::-1]
        chunk = 8
        with self.torch.inference_mode():
            for start in range(0, len(gpu_images), chunk):
                group = gpu_images[start:start + chunk]
                if all(img.shape == group[0].shape for img in group):
                    batch = self.torch.stack(group, dim=0).permute(0, 3, 1, 2).float()
                    resized = self.torch.nn.functional.interpolate(batch, size=target_hw, mode="area")
                    resized = resized.round().clamp_(0, 255).to(self.torch.uint8).permute(0, 2, 3, 1).contiguous()
                    for i in range(len(group)):
                        out.append(PreparedImage(self.next_id, resized[i]))
                        self.next_id += 1
                else:
                    for img in group:
                        resized = self.torch.nn.functional.interpolate(
                            img.permute(2, 0, 1)[None].float(), size=target_hw, mode="area"
                        ).round().clamp_(0, 255).to(self.torch.uint8)[0].permute(1, 2, 0).contiguous()
                        out.append(PreparedImage(self.next_id, resized))
                        self.next_id += 1
        return out

    def _can_batch_pairs(self):
        model = self.model
        return (
            self.identity_scaler
            and getattr(model, "classification_head_type", None) == "patch_mlp"
            and hasattr(model, "uncertainty_head")
            and hasattr(model, "info_sharing")
            and hasattr(model, "_downstream_head")
            and hasattr(model, "classification_refinement")
        )

    def iter_pairs_device(self, prepared, pairs):
        pair_list = list(pairs)
        if not pair_list:
            return
        if not self._can_batch_pairs():
            for first, second in pair_list:
                yield (self.directed_device(prepared[first], prepared[second]),
                       self.directed_device(prepared[second], prepared[first]))
            return

        torch = self.torch
        F = torch.nn.functional
        from uniception.models.encoders.base import ViTEncoderInput
        from uniception.models.info_sharing.base import MultiViewTransformerInput
        from uniception.models.prediction_heads.base import PredictionHeadInput

        model = self.model
        cameras = list(dict.fromkeys(index for pair in pair_list for index in pair))
        img_shape = self.size[::-1]
        data_norm_type = model.encoder.data_norm_type
        use_unet = bool(getattr(model, "use_unet_feature", False))
        unet_fn = self._unet_raw_forward if self._unet_raw_forward is not None else getattr(model, "unet_feature", None)
        use_native_refiner = hasattr(model.classification_refinement, "refine_pair")
        is_large = max(self.size) >= 900
        enc_batch = 1 if (is_large and self._low_vram) else (2 if is_large else 4)
        edge_batch = 1 if is_large else (2 if self._low_vram else 3)

        with torch.inference_mode():
            # Hold frame-local features so wide rigs never thrash the bounded LRU cache mid-frame.
            enc_feats = {}
            unet_feats = {}
            missing_enc = []
            missing_unet = []
            for c in cameras:
                cid = prepared[c].id
                cached_enc = model.feature_cache.get(cid) if self.cached else None
                if cached_enc is not None:
                    enc_feats[c] = (cached_enc[0], cached_enc[-1])
                else:
                    missing_enc.append(c)
                if use_unet:
                    cached_uf = model.feature_cache.get(("unet", cid)) if self.cached else None
                    if cached_uf is not None:
                        unet_feats[c] = cached_uf
                    else:
                        missing_unet.append(c)

            need_norm = list(dict.fromkeys(missing_enc + missing_unet))
            normed = {}
            for start in range(0, len(need_norm), 8):
                sub = need_norm[start:start + 8]
                batch = torch.stack([prepared[c].pixels for c in sub], dim=0).permute(0, 3, 1, 2).float()
                batch.mul_(1.0 / 255.0).sub_(self.mean).div_(self.std)
                for i, c in enumerate(sub):
                    normed[c] = batch[i:i + 1]

            if missing_enc:
                with torch.autocast("cuda", torch.bfloat16):
                    for start in range(0, len(missing_enc), enc_batch):
                        sub = missing_enc[start:start + enc_batch]
                        batch_img = torch.cat([normed[c] for c in sub], dim=0)
                        enc_out = model.encoder(ViTEncoderInput(image=batch_img, data_norm_type=data_norm_type))
                        f0_b = enc_out[0].features.to(torch.float16)
                        fl_b = enc_out[-1].features.to(torch.float16)
                        for i, c in enumerate(sub):
                            pair_feat = [f0_b[i:i + 1].contiguous(), fl_b[i:i + 1].contiguous()]
                            enc_feats[c] = (pair_feat[0], pair_feat[1])
                            if self.cached:
                                model.feature_cache.put(prepared[c].id, pair_feat)
                        del batch_img, enc_out, f0_b, fl_b

            if use_unet and missing_unet:
                with torch.autocast("cuda", torch.float16):
                    for start in range(0, len(missing_unet), enc_batch):
                        sub = missing_unet[start:start + enc_batch]
                        batch_img = torch.cat([normed[c] for c in sub], dim=0)
                        uf_b = unet_fn(batch_img).to(torch.float16)
                        for i, c in enumerate(sub):
                            uf_c = uf_b[i:i + 1].contiguous()
                            unet_feats[c] = uf_c
                            if self.cached:
                                model.feature_cache.put(("unet", prepared[c].id), uf_c)
                        del batch_img, uf_b
            del normed

            for start in range(0, len(pair_list), edge_batch):
                chunk = pair_list[start:start + edge_batch]
                n_pairs = len(chunk)
                directed = 2 * n_pairs
                cam_order = [c for pair in chunk for c in pair]
                rev = torch.arange(directed, device="cuda") ^ 1

                f0 = torch.cat([enc_feats[c][0] for c in cam_order], dim=0)
                fl = torch.cat([enc_feats[c][1] for c in cam_order], dim=0)
                fl_in = fl.float()
                fl_rev_in = fl_in.index_select(0, rev)

                with torch.autocast("cuda", torch.bfloat16):
                    final_mv, inter_mv = model.info_sharing(
                        MultiViewTransformerInput(features=[fl_in, fl_rev_in])
                    )
                del fl_in, fl_rev_in

                info_out_1 = [
                    fl.to(torch.float16).contiguous(),
                    inter_mv[0].features[0].to(torch.float16).contiguous(),
                    inter_mv[1].features[0].to(torch.float16).contiguous(),
                    final_mv.features[0].to(torch.float16).contiguous(),
                ]
                info_out_2_last = final_mv.features[1].to(torch.float16).contiguous()
                del fl, final_mv, inter_mv
                info_dict = {"1": info_out_1}

                with torch.autocast("cuda", torch.float16):
                    head_out1 = model._downstream_head(1, info_dict, img_shape)
                    flow_pred = head_out1["flow"].value
                    del head_out1
                    head_unc = model._downstream_head("uncertainty", info_dict, img_shape)
                    cov_mask = head_unc["non_occluded_mask"].mask
                    del head_unc

                    f0_cast = f0.to(torch.float16).contiguous()
                    del f0
                    f0_rev_cast = f0_cast.index_select(0, rev)
                    cls_f1 = torch.cat([f0_cast, info_out_1[-1]], dim=1)
                    cls_f2 = torch.cat([f0_rev_cast, info_out_2_last], dim=1)
                    del f0_cast, f0_rev_cast, info_out_1, info_out_2_last, info_dict
                    cls_in = PredictionHeadInput(torch.cat([cls_f1, cls_f2], dim=0))
                    del cls_f1, cls_f2
                    cls_feats = model.classification_head(cls_in).decoded_channels
                    del cls_in

                    if use_unet:
                        uf = torch.cat([unet_feats[c] for c in cam_order], dim=0)
                        uf_rev = uf.index_select(0, rev)
                        uf_both = torch.cat([uf, uf_rev], dim=0).to(cls_feats.dtype)
                        del uf, uf_rev
                        if model.feature_combine_method == "conv":
                            comb = torch.cat([cls_feats, uf_both], dim=1)
                            del cls_feats, uf_both
                            comb = F.relu(model.conv1(comb))
                            cls_feats = model.conv2(comb)
                            del comb
                        elif model.feature_combine_method == "modulate":
                            cls_feats = model.conv2(cls_feats * torch.tanh(uf_both))
                            del uf_both

                    if use_native_refiner:
                        cls_a, cls_b = cls_feats.chunk(2, dim=0)
                        del cls_feats
                        flow_pred = model.classification_refinement.refine_pair(flow_pred, cls_a, cls_b)
                        del cls_a, cls_b
                    else:
                        residual, _ = model.classification_refinement(flow_pred, cls_feats)
                        del cls_feats
                        flow_pred = flow_pred + residual
                        del residual

                # Preserve the upstream unmap's pixel-coordinate rounding at unity scale.
                xy = flow_pred.permute(0, 2, 3, 1)
                remapped = (xy.float() + self.device_centers) - self.device_centers
                flow_hw2 = remapped.to(xy.dtype).float()
                cov_hw = cov_mask[:, 0].float() if cov_mask.ndim == 4 else cov_mask.float()
                del flow_pred, cov_mask, xy, remapped
                for i in range(n_pairs):
                    yield (
                        (flow_hw2[2 * i], cov_hw[2 * i]),
                        (flow_hw2[2 * i + 1], cov_hw[2 * i + 1]),
                    )

    def directed_device(self, source, target, normalized=None):
        if self.cached:
            self.model.pair_keys = source.id,target.id
        try:
            with self.torch.inference_mode():
                if normalized is not None:
                    view = dict(symmetrized=False,data_norm_type=self.model.encoder.data_norm_type)
                    with self.torch.autocast("cuda",self.torch.bfloat16):
                        result = self.model(dict(view,img=normalized[0]),dict(view,img=normalized[1]))
                    flow = result.flow.flow_output
                    confidence = result.covisibility.mask
                    if flow.shape == (1,2,*self.size[::-1]) and confidence.shape == (1,1,*self.size[::-1]):
                        # Preserve the upstream unmap's pixel-coordinate rounding at unity scale.
                        xy = flow[0].permute(1,2,0)
                        remapped = (xy.float()+self.device_centers)-self.device_centers
                        return remapped.to(xy.dtype).float(),confidence[0,0].float()
                result = self.model.predict_correspondences_batched(source.pixels,target.pixels)
        finally:
            if self.cached:
                self.model.pair_keys = None
        return result.flow.flow_output[0].permute(1,2,0).float(), result.covisibility.mask[0].float()

    def directed(self, source, target):
        flow, confidence = self.directed_device(source,target)
        return self.centers+flow.cpu().numpy(), confidence.cpu().numpy()

    def pair(self, source, target):
        return self.directed(source,target),self.directed(target,source)


def _ensure_roma_model_path(name: str = "romav2.pt"):
    from pathlib import Path

    candidates = []
    for env_key in ("BLITZ_ROMA_WEIGHTS", "BLITZ_MODELS_DIR"):
        val = os.environ.get(env_key)
        if val:
            p = Path(val)
            candidates.append(p if p.is_file() else p / name)
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        candidates.append(Path(local_app) / "Blitz" / "models" / name)
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidates.append(parent / "models" / name)
    home = Path.home()
    candidates.append(home / ".cache" / "torch" / "hub" / "checkpoints" / name)
    for c in candidates:
        if c.is_file():
            os.environ.setdefault("BLITZ_ROMA_WEIGHTS", str(c))
            return str(c)
    raise FileNotFoundError(
        f"RoMa v2 weights '{name}' not found. "
        "Source: https://github.com/Parskatt/RoMaV2\n"
        "License: MIT (RoMaV2 code); optional DINOv3 backbone has a custom Meta license\n"
        "Download command: python tools/download_models.py romav2\n"
        "Or set BLITZ_ROMA_WEIGHTS / BLITZ_MODELS_DIR."
    )


def _cat_roma_features(values):
    first = values[0]
    if first is None:
        return None
    if hasattr(first, "shape"):
        import torch
        return torch.cat(values, dim=0)
    if isinstance(first, dict):
        return {k: _cat_roma_features([v[k] for v in values]) for k in first}
    if isinstance(first, (list, tuple)):
        return type(first)(_cat_roma_features([v[i] for v in values]) for i in range(len(first)))
    return first


def _slice_roma_features(value, index):
    if value is None:
        return None
    if hasattr(value, "shape"):
        return value[index:index + 1]
    if isinstance(value, dict):
        return {k: _slice_roma_features(v, index) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_slice_roma_features(v, index) for v in value)
    return value


class Roma:
    def __init__(self, cache_mib, timed=False, setting="precise"):
        import torch
        _ensure_roma_model_path()
        from romav2 import RoMaV2

        self.torch = torch
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.benchmark = True
        self.setting = setting
        _, total_vram = torch.cuda.mem_get_info() if torch.cuda.is_available() else (0, 0)
        self._low_vram = total_vram > 0 and total_vram <= 10 * 1024**3
        self.model = RoMaV2(RoMaV2.Cfg(setting=setting,compile=False))
        self.model.bidirectional = True
        roma_trt_mode = os.environ.get("BLITZ_ROMA_TRT", "auto")
        if roma_trt_mode != "0" and torch.cuda.is_available():
            try:
                from roma_trt import install as install_roma_trt
                if install_roma_trt(self.model, mode=roma_trt_mode):
                    print(f"Blitz RoMa v2 ({setting}): TensorRT FP16/BF16 auto-caching enabled", flush=True)
            except Exception as err:
                print(f"Blitz RoMa v2 TensorRT unavailable ({err}); using PyTorch", flush=True)
        self.timed = timed
        if timed:
            self.model.to(memory_format=torch.channels_last)
            self.size = (self.model.W_hr or self.model.W_lr,self.model.H_hr or self.model.H_lr)
            self.centers = grid(*self.size[::-1])
            self.device_centers = torch.as_tensor(self.centers,device="cuda")
            self.half_grid = torch.tensor(self.size,device="cuda",dtype=torch.float32)*.5
        self.cache = None
        self.next_id = 0
        prepared_api = ("_load_image","f","refiner_features","match_prepared")
        if cache_mib and torch.cuda.is_available() and all(callable(getattr(self.model,name,None))
                                                         for name in prepared_api):
            free,_ = torch.cuda.mem_get_info()
            cap = 160 * 1024**2 if self._low_vram else cache_mib * 1024**2
            self.cache = FeatureCache(min(cache_mib*1024**2, cap, free//4))

    def prepare(self, image):
        pixels = self.torch.from_numpy(image).permute(2,0,1)[None].cuda() if self.timed else image
        result = PreparedImage(self.next_id,pixels)
        self.next_id += 1
        return result

    def prepare_batch_device(self, gpu_images):
        out = []
        for img in gpu_images:
            pixels = img.permute(2,0,1)[None] if self.timed else img.cpu().numpy()
            out.append(PreparedImage(self.next_id, pixels))
            self.next_id += 1
        return out

    def features(self, image):
        cached = self.cache.get(image.id)
        if cached is None:
            # Match the raw feature path used by match(). Some prepared APIs
            # also project refinement features and change their precision.
            with self.torch.inference_mode():
                if self.timed and callable(getattr(self.model,"prepare_image",None)):
                    cached = self.model.prepare_image(image.pixels)
                    self.cache.put(image.id,cached)
                    return cached
                raw = self.model._load_image(image.pixels)
                low = self.resize(raw,self.model.H_lr,self.model.W_lr)
                high = self.resize(raw,self.model.H_hr,self.model.W_hr)
                cached = {"low":low,"high":high,"features":self.model.f(low),
                          "refiner_features":[self.model.refiner_features(low),
                                              self.model.refiner_features(high) if high is not None else None]}
            self.cache.put(image.id,cached)
        return cached

    def resize(self, image, height, width):
        if height is None or width is None:
            return None
        return self.torch.nn.functional.interpolate(image,size=(height,width),mode="bicubic",
                                                    align_corners=False,antialias=True)

    def predict(self, source, target):
        if self.cache is None:
            return self.model.match(source.pixels,target.pixels)
        forward = getattr(self.model,"match_compact",None) if self.timed else None
        if forward is None:
            forward = self.model.match_prepared
        return forward(self.features(source),self.features(target))

    def iter_pairs_device(self, prepared, pairs):
        pair_list = list(pairs)
        if not pair_list:
            return
        use_batched = (
            self.timed and self.cache is not None
            and callable(getattr(self.model, "match_compact", None))
            and len(pair_list) > 1
        )
        if not use_batched:
            for first,second in pair_list:
                prediction = self.predict(prepared[first],prepared[second])
                directions = []
                for direction in ("AB","BA"):
                    warp = prediction["warp_"+direction][0].float()
                    confidence = prediction["overlap_"+direction][0].reshape(warp.shape[:2]).float()
                    directions.append(((warp+1)*self.half_grid-self.device_centers,confidence))
                yield directions
            return

        cameras = list(dict.fromkeys(index for pair in pair_list for index in pair))
        feats = {}
        missing = []
        for idx in cameras:
            cached = self.cache.get(prepared[idx].id)
            if cached is not None:
                feats[idx] = cached
            else:
                missing.append(idx)
        if missing:
            prep_batch_size = (1 if self._low_vram else 2) if self.setting == "precise" else 4
            if self.timed and callable(getattr(self.model, "prepare_image", None)) and len(missing) > 1 and prep_batch_size > 1:
                by_shape = {}
                for idx in missing:
                    by_shape.setdefault(tuple(prepared[idx].pixels.shape), []).append(idx)
                with self.torch.inference_mode():
                    for group in by_shape.values():
                        for start in range(0, len(group), prep_batch_size):
                            sub = group[start:start + prep_batch_size]
                            if len(sub) == 1:
                                feats[sub[0]] = self.features(prepared[sub[0]])
                                continue
                            batched_pixels = self.torch.cat([prepared[idx].pixels for idx in sub], dim=0)
                            batched_out = self.model.prepare_image(batched_pixels)
                            for i, idx in enumerate(sub):
                                sliced = _slice_roma_features(batched_out, i)
                                self.cache.put(prepared[idx].id, sliced)
                                feats[idx] = sliced
            else:
                for idx in missing:
                    feats[idx] = self.features(prepared[idx])
        batch_size = (1 if self._low_vram else 2) if self.setting == "precise" else 3
        with self.torch.inference_mode():
            for start in range(0, len(pair_list), batch_size):
                chunk = pair_list[start:start + batch_size]
                a = _cat_roma_features([feats[first] for first, _ in chunk])
                b = _cat_roma_features([feats[second] for _, second in chunk])
                prediction = self.model.match_compact(a, b)
                for i in range(len(chunk)):
                    directions = []
                    for direction in ("AB", "BA"):
                        warp = prediction["warp_" + direction][i].float()
                        confidence = prediction["overlap_" + direction][i].reshape(warp.shape[:2]).float()
                        directions.append(((warp + 1) * self.half_grid - self.device_centers, confidence))
                    yield directions

    def pair(self, source, target):
        result = self.predict(source,target)
        maps = []
        for direction,reverse in (("AB","BA"),("BA","AB")):
            warp = result["warp_"+direction][0].float().cpu().numpy()
            height,width = result["warp_"+reverse].shape[1:3]
            target_pixels = (warp+1)*np.array([width/2,height/2],np.float32)
            score = result["overlap_"+direction][0].float().cpu().numpy()
            maps.append((target_pixels,score.reshape(warp.shape[:2])))
        return maps


class _HybridPrepared:
    __slots__ = ("id", "pixels", "base", "roma")

    def __init__(self, base, roma):
        self.id = base.id
        self.pixels = base.pixels
        self.base = base
        self.roma = roma


class UfmRomaRefiner:
    """Hybrid matcher: UFM global correspondence refined by RoMa v2 ConvNet refiners (p4->p2->p1)."""

    def __init__(self, base, cache_mib=512):
        import torch
        _ensure_roma_model_path()
        from romav2 import RoMaV2

        self.torch = torch
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.benchmark = True
        self.base = base
        self.size = base.size
        self.centers = base.centers
        self.resize = getattr(base, "resize", None)
        w, h = self.size
        self.roma = RoMaV2(RoMaV2.Cfg(setting="fast", compile=False)).eval()
        self.roma.H_lr, self.roma.W_lr = h, w
        self.roma.H_hr, self.roma.W_hr = None, None
        self.roma.bidirectional = True
        # Drop unused DINOv3 backbone and global matcher from GPU and host RAM.
        if hasattr(self.roma, "f"):
            delattr(self.roma, "f")
        if hasattr(self.roma, "matcher"):
            delattr(self.roma, "matcher")
        self.roma.to(memory_format=torch.channels_last)
        torch.cuda.empty_cache()

        self.device_centers = torch.as_tensor(self.centers, device="cuda", dtype=torch.float32)
        self.half_grid = torch.tensor(self.size, device="cuda", dtype=torch.float32) * 0.5
        free, _ = torch.cuda.mem_get_info()
        self.roma_cache = FeatureCache(min(max(64, cache_mib) * 1024 ** 2, 160 * 1024 ** 2, free // 4))
        self._next_id = 0
        print(f"Hybrid UFM + RoMa v2 ConvNet refiner active ({w}x{h})", flush=True)

    def prepare(self, image):
        base_prep = self.base.prepare(image)
        rgb = self.torch.from_numpy(image).permute(2, 0, 1)[None].cuda()
        item = _HybridPrepared(base_prep, PreparedImage(self._next_id, rgb))
        self._next_id += 1
        return item

    def prepare_batch_device(self, gpu_images):
        base_preps = (
            self.base.prepare_batch_device(gpu_images)
            if hasattr(self.base, "prepare_batch_device")
            else [self.base.prepare(im.cpu().numpy()) for im in gpu_images]
        )
        out = []
        for bp, img in zip(base_preps, gpu_images):
            out.append(_HybridPrepared(bp, PreparedImage(self._next_id, img.permute(2, 0, 1)[None])))
            self._next_id += 1
        return out

    def _roma_features(self, roma_preps, camera_indices):
        feats = {}
        missing = []
        for idx in camera_indices:
            cached = self.roma_cache.get(roma_preps[idx].id)
            if cached is not None:
                feats[idx] = cached
            else:
                missing.append(idx)
        if missing:
            prep_bs = 2 if max(self.size) >= 900 else 4
            by_shape = {}
            for idx in missing:
                by_shape.setdefault(tuple(roma_preps[idx].pixels.shape), []).append(idx)
            with self.torch.inference_mode():
                for group in by_shape.values():
                    for start in range(0, len(group), prep_bs):
                        sub = group[start:start + prep_bs]
                        batched_px = self.torch.cat([roma_preps[idx].pixels for idx in sub], dim=0)
                        batched_out = self.roma.prepare_image(batched_px, skip_descriptor=True)
                        for i, idx in enumerate(sub):
                            sliced = _slice_roma_features(batched_out, i)
                            self.roma_cache.put(roma_preps[idx].id, sliced)
                            feats[idx] = sliced
        return feats

    def iter_pairs_device(self, prepared, pairs):
        pair_list = list(pairs)
        if not pair_list:
            return
        base_preps = [p.base for p in prepared]
        roma_preps = [p.roma for p in prepared]
        cameras = list(dict.fromkeys(index for pair in pair_list for index in pair))
        roma_feats = self._roma_features(roma_preps, cameras)

        ufm_iter = (
            self.base.iter_pairs_device(base_preps, pair_list)
            if hasattr(self.base, "iter_pairs_device")
            else (
                (self.base.directed_device(base_preps[a], base_preps[b]),
                 self.base.directed_device(base_preps[b], base_preps[a]))
                for a, b in pair_list
            )
        )
        batch_size = 1 if max(self.size) >= 900 else 3
        with self.torch.inference_mode():
            zeros = None
            chunk_pairs = []
            chunk_ufm = []
            def flush():
                nonlocal zeros
                warps_ab, confs_ab, warps_ba, confs_ba = [], [], [], []
                for (f_ab, c_ab), (f_ba, c_ba) in chunk_ufm:
                    w_ab = (self.device_centers + f_ab) / self.half_grid - 1.0
                    w_ba = (self.device_centers + f_ba) / self.half_grid - 1.0
                    l_ab = self.torch.logit(c_ab.clamp(1e-4, 1.0 - 1e-4))
                    l_ba = self.torch.logit(c_ba.clamp(1e-4, 1.0 - 1e-4))
                    if zeros is None or zeros.shape[:2] != l_ab.shape:
                        zeros = self.torch.zeros((*l_ab.shape, 3), device=l_ab.device, dtype=self.torch.float32)
                    warps_ab.append(w_ab)
                    confs_ab.append(self.torch.cat((l_ab.unsqueeze(-1), zeros), dim=-1))
                    warps_ba.append(w_ba)
                    confs_ba.append(self.torch.cat((l_ba.unsqueeze(-1), zeros), dim=-1))
                init_out = {
                    "warp_AB": self.torch.stack(warps_ab, dim=0),
                    "confidence_AB": self.torch.stack(confs_ab, dim=0),
                    "warp_BA": self.torch.stack(warps_ba, dim=0),
                    "confidence_BA": self.torch.stack(confs_ba, dim=0),
                }
                a = _cat_roma_features([roma_feats[first] for first, _ in chunk_pairs])
                b = _cat_roma_features([roma_feats[second] for _, second in chunk_pairs])
                prediction = self.roma.match_compact(a, b, init_matcher_output=init_out, start_stage=0)
                out = []
                for i in range(len(chunk_pairs)):
                    directions = []
                    for direction in ("AB", "BA"):
                        warp = prediction["warp_" + direction][i].float()
                        confidence = prediction["overlap_" + direction][i].reshape(warp.shape[:2]).float()
                        directions.append(((warp + 1.0) * self.half_grid - self.device_centers, confidence))
                    out.append(directions)
                chunk_pairs.clear()
                chunk_ufm.clear()
                return out

            for pair, ufm_res in zip(pair_list, ufm_iter):
                chunk_pairs.append(pair)
                chunk_ufm.append(ufm_res)
                if len(chunk_pairs) == batch_size:
                    yield from flush()
            if chunk_pairs:
                yield from flush()
