"""Batched UFM inference using existing TensorRT engines and CUDA graphs."""
import copy
import os
from pathlib import Path
import tempfile

import torch
from torch.nn import functional as F
from uniception.models.encoders.image_normalizations import IMAGE_NORMALIZATION_DICT
from uniflowmatch.models.ufm import UniFlowMatchClassificationRefinement

from dense_matchers import FeatureCache, PreparedImage, grid, resize_ufm
from ufm_graph import _CudaGraphCaller, _InfoSharingTraceWrapper
from ufm_refine import UfmRefiner
from ufm_weights import load_ufm
from trt_engine import TensorRt, engine_signature


class _PureBf16InfoWrapper(_InfoSharingTraceWrapper):
    """Run BF16 info_sharing natively without FP32 autocast LayerNorm promotion and emit FP16 head inputs."""

    def forward(self, fl_a: torch.Tensor, fl_b: torch.Tensor):
        ta = self.proj_embed(fl_a.flatten(2).transpose(1, 2))
        tb = self.proj_embed(fl_b.flatten(2).transpose(1, 2))
        if self.ref_pe is not None:
            ta = ta + self.ref_pe
        if self.non_ref_pe is not None:
            tb = tb + self.non_ref_pe
        x = torch.cat([ta, tb], dim=1)
        inter0 = None
        inter1 = None
        for idx, blk in enumerate(self.blocks):
            x = blk(x, x)
            if idx == self.inter_indices[0]:
                inter0 = self._split_view0(x, self.norm_intermediate)
            elif len(self.inter_indices) > 1 and idx == self.inter_indices[1]:
                inter1 = self._split_view0(x, self.norm_intermediate)
        fin_a, fin_b = self._split_both(x)
        return inter0.half(), inter1.half(), fin_a.half(), fin_b.half()


def _export_and_build_trt(trt_helper, module, examples, input_names, output_names,
                          engine_path: Path, *, use_bf16=False, use_fp16=True,
                          input_dtype=None, output_dtype=None, workspace_mib=1024):
    """Export a PyTorch module to ONNX and build a cached TensorRT engine atomically."""
    trt = trt_helper.trt
    if not (hasattr(trt, "Builder") and hasattr(trt, "OnnxParser")):
        return False
    try:
        import onnx  # noqa: F401
    except ImportError:
        return False

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Building cached TensorRT engine ({engine_path.name})...", flush=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        onnx_path = Path(tmpdir) / "model.onnx"
        with torch.no_grad():
            torch.onnx.export(
                module,
                examples,
                str(onnx_path),
                input_names=list(input_names),
                output_names=list(output_names),
                opset_version=17,
                do_constant_folding=True,
                dynamo=False,
            )
        builder = trt.Builder(trt_helper.logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, trt_helper.logger)
        if not parser.parse_from_file(str(onnx_path)):
            return False
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mib * 1024 * 1024)
        if use_bf16 and hasattr(trt.BuilderFlag, "BF16"):
            config.set_flag(trt.BuilderFlag.BF16)
        if use_fp16 and hasattr(trt.BuilderFlag, "FP16"):
            config.set_flag(trt.BuilderFlag.FP16)
        if input_dtype is not None:
            for i in range(network.num_inputs):
                network.get_input(i).dtype = input_dtype
        if output_dtype is not None:
            for i in range(network.num_outputs):
                network.get_output(i).dtype = output_dtype
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            return False
        tmp_engine = engine_path.with_suffix(".engine.tmp")
        tmp_engine.write_bytes(bytes(serialized))
        os.replace(tmp_engine, engine_path)
    return True


def _build_encoder_trt_engine(trt_helper, encoder, batch, h, w, engine_path: Path):
    """Export DINOv2 encoder returning (f0, fl) to a cached BF16 TRT engine."""
    class _EncWrap(torch.nn.Module):
        def __init__(self, enc):
            super().__init__()
            self.enc = enc

        def forward(self, img_norm):
            feats = self.enc({"img": img_norm, "data_norm_type": [self.enc.data_norm_type]})
            return feats[0], feats[-1]

    enc_copy = copy.deepcopy(encoder).cpu().float().eval()
    wrapper = _EncWrap(enc_copy).eval()
    ex = torch.zeros((batch, 3, h, w), dtype=torch.float32)
    trt = trt_helper.trt
    return _export_and_build_trt(
        trt_helper, wrapper, (ex,), ("img_norm",), ("f0", "fl"), engine_path,
        use_bf16=True, use_fp16=True, input_dtype=trt.bfloat16, output_dtype=trt.bfloat16,
    )


def _build_unet_trt_engine(trt_helper, unet, batch, h, w, engine_path: Path):
    """Export UFM U-Net feature extractor to a cached FP16 TRT engine."""
    unet_copy = copy.deepcopy(unet).cpu().float().eval()
    ex = torch.zeros((batch, 3, h, w), dtype=torch.float32)
    trt = trt_helper.trt
    return _export_and_build_trt(
        trt_helper, unet_copy, (ex,), ("img",), ("unet_feat",), engine_path,
        use_bf16=False, use_fp16=True, input_dtype=trt.float16, output_dtype=trt.float16,
    )


def _build_heads_trt_engine(trt_helper, model, directed, h, w, engine_path: Path):
    """Export UFM regression/uncertainty/classification heads to a cached FP16 TRT engine."""
    class _HeadsWrap(torch.nn.Module):
        def __init__(self, src):
            super().__init__()
            self.head1 = copy.deepcopy(src.head1).cpu().float().eval()
            self.uncertainty_head = copy.deepcopy(src.uncertainty_head).cpu().float().eval()
            self.classification_head = copy.deepcopy(src.classification_head).cpu().float().eval()
            self.conv1 = copy.deepcopy(src.conv1).cpu().float().eval()
            self.conv2 = copy.deepcopy(src.conv2).cpu().float().eval()
            self.feature_combine_method = src.feature_combine_method
            self.h, self.w = h, w

        def forward(self, f0_a, f0_b, uf_a, uf_b, fl_a, i0_a, i1_a, fin_a, fin_b):
            from uniception.models.prediction_heads.base import PredictionHeadInput
            seq = [fl_a, i0_a, i1_a, fin_a]
            out1 = self.head1(PredictionHeadInput(seq, img_shape=(self.h, self.w)))
            flow_init = out1["flow"].value
            out_u = self.uncertainty_head(PredictionHeadInput(seq, img_shape=(self.h, self.w)))
            cov_mask = out_u["non_occluded_mask"].mask
            cls_a_in = torch.cat([f0_a, fin_a], dim=1)
            cls_b_in = torch.cat([f0_b, fin_b], dim=1)
            cls_feats = self.classification_head(
                PredictionHeadInput(torch.cat([cls_a_in, cls_b_in], dim=0))
            ).decoded_channels
            uf = torch.cat([uf_a, uf_b], dim=0)
            if self.feature_combine_method == "conv":
                combined = self.conv2(F.relu(self.conv1(torch.cat([cls_feats, uf], dim=1))))
            else:
                combined = self.conv2(cls_feats * torch.tanh(uf))
            cls_a, cls_b = combined.chunk(2, dim=0)
            return flow_init, cov_mask, cls_a, cls_b

    h_p, w_p = h // 14, w // 14
    wrapper = _HeadsWrap(model).eval()
    examples = (
        torch.zeros((directed, 1024, h_p, w_p), dtype=torch.float32),
        torch.zeros((directed, 1024, h_p, w_p), dtype=torch.float32),
        torch.zeros((directed, 16, h, w), dtype=torch.float32),
        torch.zeros((directed, 16, h, w), dtype=torch.float32),
        torch.zeros((directed, 1024, h_p, w_p), dtype=torch.float32),
        torch.zeros((directed, 768, h_p, w_p), dtype=torch.float32),
        torch.zeros((directed, 768, h_p, w_p), dtype=torch.float32),
        torch.zeros((directed, 768, h_p, w_p), dtype=torch.float32),
        torch.zeros((directed, 768, h_p, w_p), dtype=torch.float32),
    )
    trt = trt_helper.trt
    return _export_and_build_trt(
        trt_helper, wrapper, examples,
        ("f0_a", "f0_b", "uf_a", "uf_b", "fl_a", "i0_a", "i1_a", "fin_a", "fin_b"),
        ("flow_init", "cov_mask", "cls_a", "cls_b"),
        engine_path,
        use_bf16=False, use_fp16=True, input_dtype=trt.float16, output_dtype=trt.float16,
        workspace_mib=1536,
    )


def _build_info_trt_engine(trt_helper, info_sharing, directed, h_p, w_p, engine_path: Path):
    """Export info_sharing to ONNX with TRT-FMHA-friendly attention and build a cached BF16 TRT engine."""
    info_copy = copy.deepcopy(info_sharing).cpu().float().eval()
    wrapper = _PureBf16InfoWrapper(info_copy, h_p, w_p).eval()
    for blk in wrapper.blocks:
        attn = blk.attn
        def _make_fmha_fwd(m):
            def _fwd(x, xpos=None):
                B, N, C = x.shape
                qkv = m.qkv(x).reshape(B, N, 3, m.num_heads, m.head_dim).permute(2, 0, 3, 1, 4)
                q, k, v = qkv[0], qkv[1], qkv[2]
                scores = torch.matmul(q, k.transpose(-2, -1)) * m.scale
                probs = F.softmax(scores, dim=-1)
                out = torch.matmul(probs, v).transpose(1, 2).reshape(B, N, C)
                return m.proj(out)
            return _fwd
        attn.forward = _make_fmha_fwd(attn)

    ex_a = torch.zeros((directed, 1024, h_p, w_p), dtype=torch.float32)
    ex_b = torch.zeros((directed, 1024, h_p, w_p), dtype=torch.float32)
    trt = trt_helper.trt
    return _export_and_build_trt(
        trt_helper, wrapper, (ex_a, ex_b),
        ("fl_a", "fl_b"), ("i0_a", "i1_a", "fin_a", "fin_b"),
        engine_path,
        use_bf16=True, use_fp16=True, input_dtype=trt.bfloat16, output_dtype=trt.float16,
    )


class UfmTensorRt:
    @torch.inference_mode()
    def __init__(self, preset, weights, cache_dir, cache_mib, resize="antialias"):
        self.trt = TensorRt()
        self.resize = resize
        self.size = (560,420) if preset == "560" else (980,644)
        self.encoder_batch, self.edge_batch = (4,3) if preset == "560" else (1,1)
        camera_tag = "nc4-b4" if preset == "560" else "cb1-b1"
        directed = 2*self.edge_batch
        self.reciprocal = torch.arange(directed,device="cuda") ^ 1
        h, w = self.size[::-1]
        cache_path = Path(cache_dir)
        auto_build = os.environ.get("BLITZ_UFM_TRT_AUTO_BUILD", "1") != "0"
        model = load_ufm(UniFlowMatchClassificationRefinement,weights,local_files_only=True)
        self.centers = grid(h, w)
        def engine(label, batch, precision, params, inputs, outputs, fp16=False, builder=None):
            signature = engine_signature(params,fp16)
            filename = f"{label}-{h}x{w}-{batch}-{precision}-{self.trt.tag}-{signature}.engine"
            path = cache_path / filename
            if not path.is_file() and auto_build and builder is not None:
                cache_path.mkdir(parents=True, exist_ok=True)
                try:
                    builder(path)
                except Exception as err:
                    raise RuntimeError(f"Failed to build cached TensorRT engine {path.name}: {err}") from err
            if not path.is_file():
                raise FileNotFoundError(f"No matching cached TensorRT engine: {path}")
            return self.trt.engine(path,inputs,outputs)

        self.encoder = engine("ufm-enc-dinov2l", camera_tag, "bf16", model.encoder.model.parameters(),
                              ("img_norm",), ("f0","fl"),
                              builder=lambda p: _build_encoder_trt_engine(self.trt, model.encoder, self.encoder_batch, h, w, p))
        self.unet = engine("ufm-unet", camera_tag, "fp16", model.unet_feature.parameters(),
                           ("img",), ("unet_feat",), fp16=True,
                           builder=lambda p: _build_unet_trt_engine(self.trt, model.unet_feature, self.encoder_batch, h, w, p))
        head = (p for name in ("head1","uncertainty_head","classification_head","conv1","conv2")
                for p in getattr(model,name).parameters())
        self.head = engine("ufm-heads2", f"b{directed}-b{directed}", "fp16", head,
                           ("f0_a","f0_b","uf_a","uf_b","fl_a","i0_a","i1_a","fin_a","fin_b"),
                           ("flow_init","cov_mask","cls_a","cls_b"), fp16=True,
                           builder=lambda p: _build_heads_trt_engine(self.trt, model, directed, h, w, p))
        info_sig = engine_signature(model.info_sharing.parameters(), fp16=True)
        # Split B=6 info-sharing into two B=3 TRT calls so workspace (~984 MiB) fits inside
        # head's existing 1441 MiB shared workspace with zero extra VRAM on 8 GB GPUs.
        self.info_batch = directed // 2 if (directed >= 6 and directed % 2 == 0) else directed
        info_path = Path(cache_dir) / f"ufm-info-{h}x{w}-b{self.info_batch}-bf16-{self.trt.tag}-{info_sig}.engine"
        if not info_path.is_file() and os.environ.get("BLITZ_UFM_TRT_BUILD_INFO", "1") != "0":
            try:
                _build_info_trt_engine(self.trt, model.info_sharing, self.info_batch, h // 14, w // 14, info_path)
            except Exception as err:
                print(f"Skipping TRT info-sharing build ({err}); using BF16 CUDA graph", flush=True)
        if info_path.is_file():
            self.info_engine = self.trt.engine(info_path, ("fl_a", "fl_b"), ("i0_a", "i1_a", "fin_a", "fin_b"))
            engines = (self.encoder, self.unet, self.head, self.info_engine)
        else:
            self.info_engine = None
            engines = (self.encoder, self.unet, self.head)
        self.workspace = torch.empty(max(1,*(e.workspace_bytes for e in engines)), dtype=torch.uint8,device="cuda")
        for component in engines:
            component.set_workspace(self.workspace)
        normalization = IMAGE_NORMALIZATION_DICT[model.encoder.data_norm_type]
        self.mean = normalization.mean.view(1,3,1,1).cuda()
        self.std = normalization.std.view(1,3,1,1).cuda()
        if self.info_engine is not None:
            self.info = self.info_engine
        else:
            info = model.info_sharing.to(device="cuda",dtype=torch.bfloat16).eval()
            example = torch.zeros((directed,1024,h//14,w//14),dtype=torch.bfloat16,device="cuda")
            wrapper = _PureBf16InfoWrapper(info,h//14,w//14)
            try:
                from torch.nn.attention import SDPBackend, sdpa_kernel
                with sdpa_kernel([
                    SDPBackend.CUDNN_ATTENTION,
                    SDPBackend.FLASH_ATTENTION,
                    SDPBackend.EFFICIENT_ATTENTION,
                    SDPBackend.MATH,
                ]):
                    self.info = _CudaGraphCaller(wrapper,(example,example))
            except Exception:
                self.info = _CudaGraphCaller(wrapper,(example,example))
        self._trt_engines = engines
        self.refiner = UfmRefiner(model)
        self.refiner.bias = self.refiner.bias.cuda()
        # The host model no longer participates in the matched TensorRT pipeline.
        self.refiner.original = None
        free,_ = torch.cuda.mem_get_info()
        # Keep only ~2 frames of features in VRAM so stale frames never accumulate and
        # squeeze the CUDA caching allocator on 8 GB GPUs.
        self.cache = FeatureCache(min(cache_mib*1024**2, 160*1024**2, free//4))
        self.next_id = 0
        info_desc = "TRT info-sharing" if self.info_engine is not None else "BF16 CUDA graph"
        print(f"Blitz UFM-{preset}: TRT encoder, U-Net, {info_desc} and heads; fused CUDA refinement",flush=True)

    def prepare(self, image):
        pixels = resize_ufm(image,self.size) if self.resize == "area" else image
        rgb = torch.from_numpy(pixels).cuda().permute(2,0,1)[None].float().div_(255.)
        if self.resize == "antialias":
            rgb = F.interpolate(rgb,size=self.size[::-1],mode="bilinear",align_corners=False,antialias=True)
        prepared = PreparedImage(self.next_id,(rgb-self.mean)/self.std)
        self.next_id += 1
        return prepared

    def prepare_batch_device(self, gpu_images):
        """Prepare already-uploaded uint8 HWC CUDA tensors with batched GPU resize."""
        out = []
        target_hw = self.size[::-1]
        chunk = 8
        with torch.inference_mode():
            for start in range(0, len(gpu_images), chunk):
                group = gpu_images[start:start + chunk]
                same_shape = all(img.shape == group[0].shape for img in group)
                if same_shape:
                    batch = torch.stack(group, dim=0).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
                    if self.resize == "antialias":
                        batch = F.interpolate(batch, size=target_hw, mode="bilinear", align_corners=False, antialias=True)
                    elif self.resize == "area":
                        batch = F.interpolate(batch, size=target_hw, mode="area")
                    normed = (batch - self.mean) / self.std
                    for i in range(len(group)):
                        out.append(PreparedImage(self.next_id, normed[i:i + 1]))
                        self.next_id += 1
                else:
                    for img in group:
                        rgb = img.permute(2, 0, 1)[None].float().mul_(1.0 / 255.0)
                        if self.resize == "antialias":
                            rgb = F.interpolate(rgb, size=target_hw, mode="bilinear", align_corners=False, antialias=True)
                        elif self.resize == "area":
                            rgb = F.interpolate(rgb, size=target_hw, mode="area")
                        out.append(PreparedImage(self.next_id, (rgb - self.mean) / self.std))
                        self.next_id += 1
        return out

    def features(self, images):
        features = {}
        for image in images:
            value = self.cache.get(image.id)
            if value is not None:
                features[image.id] = value
        missing = [image for image in images if image.id not in features]
        with torch.inference_mode():
            for start in range(0,len(missing),self.encoder_batch):
                batch = missing[start:start+self.encoder_batch]
                pixels = [image.pixels for image in batch]
                pixels.extend([pixels[-1]]*(self.encoder_batch-len(pixels)))
                data = torch.cat(pixels) if len(pixels) > 1 else pixels[0]
                f0, fl = self.encoder(data, reuse_outputs=True)
                uf, = self.unet(data, reuse_outputs=True)
                for index,image in enumerate(batch):
                    row = slice(index,index+1)
                    # Clone per-camera slices so reused TRT buffers can be overwritten safely
                    # and FeatureCache tracks exact per-camera allocations.
                    value = (
                        f0[row].to(torch.float16).contiguous().clone(),
                        fl[row].to(torch.bfloat16).contiguous().clone(),
                        uf[row].to(torch.float16).contiguous().clone(),
                    )
                    features[image.id] = value
                    self.cache.put(image.id,value)
        return features

    def iter_pairs_device(self, prepared, pairs):
        # Keep this solver batch's features alive even when its older LRU entries are evicted.
        cameras = dict.fromkeys(index for pair in pairs for index in pair)
        features = self.features([prepared[index] for index in cameras])
        directed = 2 * self.edge_batch
        info_cat = None
        try:
            with torch.inference_mode():
                for start in range(0,len(pairs),self.edge_batch):
                    active = pairs[start:start+self.edge_batch]
                    batch = [*active,*([active[-1]]*(self.edge_batch-len(active)))]
                    f0, fl, uf = (torch.cat(stream) for stream in zip(*(
                        features[prepared[index].id] for pair in batch for index in pair)))
                    reverse = self.reciprocal
                    if self.info_engine is not None:
                        fl_rev = fl.index_select(0, reverse)
                        if self.info_batch == directed:
                            outputs = self.info_engine(fl, fl_rev, reuse_outputs=True)
                        else:
                            for s in range(0, directed, self.info_batch):
                                e = s + self.info_batch
                                part = self.info_engine(fl[s:e], fl_rev[s:e], reuse_outputs=True)
                                if info_cat is None:
                                    info_cat = tuple(
                                        torch.empty((directed, *t.shape[1:]), dtype=t.dtype, device=t.device)
                                        for t in part
                                    )
                                for dst, src in zip(info_cat, part):
                                    dst[s:e].copy_(src)
                            outputs = info_cat
                    else:
                        outputs = self.info(fl, fl.index_select(0, reverse))
                    flow,cov,cls_a,cls_b = self.head(
                        f0,f0.index_select(0,reverse),uf,uf.index_select(0,reverse),
                        fl.half(),*outputs, reuse_outputs=True)
                    refined = self.refiner.refine_pair(flow,cls_a,cls_b).permute(0,2,3,1)
                    cov = cov.squeeze(1) if cov.ndim == 4 and cov.shape[1] == 1 else cov
                    cov = cov.float()
                    for index in range(0,2*len(active),2):
                        yield ((refined[index],cov[index]),(refined[index+1],cov[index+1]))
        finally:
            info_cat = None
            for engine in self._trt_engines:
                engine.release_buffers()
