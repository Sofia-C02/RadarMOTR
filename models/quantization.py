from __future__ import annotations
import os

import torch
import torch.nn.functional as F
from torch import nn

from collections.abc import Iterable, Iterator
import logging

_log = logging.getLogger(__name__)

# Submodules kept in higher precision
_ALWAYS_SKIP_PREFIXES = (
    'input_proj.',
)
_ATTN_OUT_PROJ_SUFFIXES = (
    'self_attn.out_proj',
    'update_attn.out_proj',
    'temporal_attn.out_proj',
)
_FFN_LINEAR_SUFFIXES = ('.linear1', '.linear2')

# Quantization and hardware alignment
INT8_QMAX = 127
MAX_CALIBRATION_SAMPLES = 100_000
EPS = 1e-8
INT8_ALIGN = 8
MIN_INT_MM_ROWS = 32

DEFAULT_CALIBRATION_FRAMES = 64
DEFAULT_CALIBRATION_PERCENTILE = 0.999

BYTES_PER_MB = 1024.0 ** 2


def _quantize_symmetric_per_channel(
    weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # Cast to FP32 and flatten (out_channels, weights_per_channel)
    w_flat = weight.detach().float().reshape(weight.shape[0], -1)
    # Find largest magnitude per channel
    max_val = w_flat.abs().amax(dim=1).clamp(min=EPS)
    scale = max_val / float(INT8_QMAX)
    # Quantize
    q_flat = torch.round(w_flat / scale.unsqueeze(1)).clamp(-INT8_QMAX, INT8_QMAX).to(torch.int8)
    # Restore original shape
    q_weight = q_flat.reshape(weight.shape)
    
    return q_weight, scale

class ActivationScaleObserver:
    def __init__(self, percentile: float = 0.999):
        self.percentile = percentile
        self.max_abs = 0.0
        self.num_batches = 0

    @torch.no_grad()
    def update(self, tensor: torch.Tensor) -> None:
        # Skip empty tensors
        if tensor.numel() == 0:
            return
        # Flatten for per-tensor calibration
        flat = tensor.detach().float().abs().flatten()

        # Subsample
        if flat.numel() > MAX_CALIBRATION_SAMPLES:
            flat = flat[:: flat.numel() // MAX_CALIBRATION_SAMPLES]

        # Track the highest percentile threshold seen across batches
        effective_batch_max = torch.quantile(flat, self.percentile).item()
        self.max_abs = max(self.max_abs, effective_batch_max)
        self.num_batches += 1

    def get_scale(self) -> float:
        return max(self.max_abs, EPS) / float(INT8_QMAX)

class CalibratedInt8Linear(nn.Module):
    '''Hardware-accelerated W8A8 symmetric quantized Linear layer.'''

    def __init__(self, linear: nn.Linear, act_scale: float):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features

        # Quantize weights
        q_weight, w_scale = _quantize_symmetric_per_channel(linear.weight)
        
        self.register_buffer('q_weight_t', q_weight.t().contiguous())
        self.register_buffer('w_scale', w_scale.to(torch.float32))
        self.register_buffer('act_scale', torch.tensor(float(act_scale), dtype=torch.float32))

        if linear.bias is not None:
            self.register_buffer('bias', linear.bias.detach().float().clone())
        else:
            self.bias = None

    @property
    def weight(self) -> torch.Tensor:
        # Reconstruct approximate float weights
        return self.q_weight_t.t().float() * self.w_scale.unsqueeze(1)

    @staticmethod
    def _align_up(value: int) -> int:
        # Round up to the nearest multiple of 8
        return ((value + INT8_ALIGN - 1) // INT8_ALIGN) * INT8_ALIGN

    def _pad_for_int_mm(self, q_act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Pad quantized activations and transposed weights (K, N) for torch._int_mm.
        target_rows = max(MIN_INT_MM_ROWS, self._align_up(q_act.shape[0]))
        target_in = self._align_up(self.in_features)
        target_out = self._align_up(self.out_features)

        row_pad = target_rows - q_act.shape[0]
        in_pad = target_in - self.in_features
        out_pad = target_out - self.out_features

        # Zero-pad bottom and right of quantized activations
        if row_pad > 0 or in_pad > 0:
            q_act = F.pad(q_act, (0, in_pad, 0, row_pad))

        # Zero-pad bottom and right of quantized weight
        q_weight_t = self.q_weight_t
        if in_pad > 0 or out_pad > 0:
            q_weight_t = F.pad(q_weight_t, (0, out_pad, 0, in_pad))

        return q_act, q_weight_t

    def _quantize_activations(self, x: torch.Tensor) -> torch.Tensor:
        # Quantize to INT8
        act_2d = x.reshape(-1, self.in_features)
        return torch.round(act_2d.float() / self.act_scale).clamp(-INT8_QMAX, INT8_QMAX).to(torch.int8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        orig_shape = x.shape

        # Flatten and quantize activations to 2D int8
        q_act = self._quantize_activations(x)
        orig_rows = q_act.shape[0]

        # Run INT8 Tensor Core matmul on CUDA (float fallback on CPU)
        if q_act.is_cuda and hasattr(torch, "_int_mm"):
            q_act_padded, q_weight_t_padded = self._pad_for_int_mm(q_act)
            raw_int32_out = torch._int_mm(q_act_padded, q_weight_t_padded)
            out = raw_int32_out[:orig_rows, : self.out_features].float()
        else:
            out = torch.matmul(q_act.float(), self.q_weight_t.float())

        # Rescale integer products back to floating-point and add bias
        combined_scale = (self.act_scale * self.w_scale).unsqueeze(0)
        out = out * combined_scale
        if self.bias is not None:
            out = out + self.bias.unsqueeze(0)

        # Restore original tensor shape and dtype
        return out.reshape(*orig_shape[:-1], self.out_features).to(orig_dtype)


class CalibratedInt8Conv2d(nn.Module):
    '''W8A8 calibrated symmetric quantized Conv2d layer.'''

    def __init__(self, conv: nn.Conv2d, act_scale: float):
        super().__init__()
        self.in_channels = conv.in_channels
        self.out_channels = conv.out_channels
        self.kernel_size = conv.kernel_size
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups
        self.padding_mode = conv.padding_mode

        # Quantize weights
        q_weight, w_scale = _quantize_symmetric_per_channel(conv.weight)

        self.register_buffer('q_weight', q_weight)
        self.register_buffer('w_scale', w_scale.reshape(-1, 1, 1, 1).to(torch.float32))
        self.register_buffer('act_scale', torch.tensor(float(act_scale), dtype=torch.float32))

        if conv.bias is not None:
            self.register_buffer('bias', conv.bias.detach().float().clone())
        else:
            self.bias = None

    @property
    def weight(self) -> torch.Tensor:
        # Reconstruct approximate float weights
        return self.q_weight.float() * self.w_scale

    def _quantize_and_dequantize_activations(self, x: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        # Fake-quantize to INT8
        q_act = torch.round(x.float() / self.act_scale).clamp(-INT8_QMAX, INT8_QMAX)
        return (q_act * self.act_scale).to(target_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype

        # Fake-quantize activations and reconstruct weights in the input dtype
        dq_act = self._quantize_and_dequantize_activations(x, orig_dtype)
        dq_weight = self.weight.to(orig_dtype)
        bias = self.bias.to(orig_dtype) if self.bias is not None else None

        # Apply explicit padding when padding_mode is non-zero
        if self.padding_mode != 'zeros':
            pad_tuple = (self.padding[1], self.padding[1], self.padding[0], self.padding[0])
            dq_act = F.pad(dq_act, pad_tuple, mode=self.padding_mode)
            return F.conv2d(dq_act, dq_weight, bias, self.stride, 0, self.dilation, self.groups)

        return F.conv2d(dq_act, dq_weight, bias, self.stride, self.padding, self.dilation, self.groups)

def _is_target_module(name: str, module: nn.Module, mode: str) -> bool:
    '''Return True if a module should be quantized to INT8 under 'int8_ptq' or 'mixed'.'''
    if not isinstance(module, (nn.Linear, nn.Conv2d)):
        return False

    # nn.MultiheadAttention reads out_proj.weight directly inside C++ F.multi_head_attention_forward
    if name.endswith(_ATTN_OUT_PROJ_SUFFIXES):
        return False
    # Keep sensitive input projections and prediction heads in higher precision
    if name.startswith(_ALWAYS_SKIP_PREFIXES):
        return False
    
    if mode == 'int8_ptq':
        return True
    
    if mode == 'mixed':
        is_backbone_conv = name.startswith('backbone.') and isinstance(module, nn.Conv2d)
        is_transformer_ffn = name.startswith('transformer.') and name.endswith(_FFN_LINEAR_SUFFIXES)
        return is_backbone_conv or is_transformer_ffn

    raise ValueError(f'Unsupported quantization mode "{mode}".')

def _attach_activation_observers(
    model: nn.Module, percentile: float
) -> tuple[dict[str, ActivationScaleObserver], list[torch.utils.hooks.RemovableHandle]]:
    '''Attach forward pre-hooks to record input activation scales for Linear and Conv2d layers.'''
    observers = {}
    hooks = []

    def _make_pre_hook(observer: ActivationScaleObserver):
        def _pre_hook(_module: nn.Module, inputs: tuple) -> None:
            if inputs and torch.is_tensor(inputs[0]):
                observer.update(inputs[0])

        return _pre_hook

    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            observer = ActivationScaleObserver(percentile=percentile)
            observers[name] = observer
            hooks.append(module.register_forward_pre_hook(_make_pre_hook(observer)))

    return observers, hooks

@torch.no_grad()
def calibrate_activation_scales(
    model: nn.Module,
    calibration_loader: Iterable,
    device: torch.device,
    max_frames: int = DEFAULT_CALIBRATION_FRAMES,
    percentile: float = DEFAULT_CALIBRATION_PERCENTILE,
) -> dict[str, float]:
    '''Run sample frames through the model to record per-layer activation scales.'''
    from datasets.data_prefetcher import data_dict_to_device

    observers, hooks = _attach_activation_observers(model, percentile)
    model.eval()
    frames_seen = 0

    try:
        for sequence_loader in calibration_loader:
            model.reset()
            tracks = None

            for image, targets in sequence_loader:
                batch = data_dict_to_device(
                    {'image': image, 'targets': targets.copy()}, device, non_blocking=True
                )
                batch_targets = batch['targets']
                orig_size = tuple(batch_targets['orig_size'].tolist())

                prediction = model.predict(
                    batch['image'], orig_size, tracks, batch_targets['proposals']
                )
                tracks = prediction['track_instances']
                frames_seen += 1

                if frames_seen >= max_frames:
                    break

            if frames_seen >= max_frames:
                break
    finally:
        # Detach hooks and reset tracking state
        for hook in hooks:
            hook.remove()
        model.reset()

    scales = {
        name: observer.get_scale()
        for name, observer in observers.items()
        if observer.num_batches > 0
    }
    _log.info(f'Calibrated INT8 activation scales across {frames_seen} frames ({len(scales)} layers).')
    return scales

def _set_submodule(root: nn.Module, target_name: str, new_module: nn.Module) -> None:
    '''Replace a nested submodule by dotted path (for PyTorch < 2.5).'''
    parts = target_name.split('.')
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)

def quantize_radarmotr(
    model: nn.Module,
    mode: str,
    calibration_scales: dict[str, float],
) -> nn.Module:
    '''Replace target nn.Linear and nn.Conv2d layers with calibrated INT8 modules in-place.'''
    # Snapshot target modules before mutating the model tree in-place
    target_modules = [
        (name, module)
        for name, module in model.named_modules()
        if _is_target_module(name, module, mode)
    ]

    # Default scale in case a layer isn't executed during
    # calibration
    default_act_scale = 1.0 / float(INT8_QMAX)
    num_linear = 0
    num_conv = 0

    for name, module in target_modules:
        act_scale = calibration_scales.get(name, default_act_scale)

        if isinstance(module, nn.Linear):
            quantized_module: nn.Module = CalibratedInt8Linear(module, act_scale)
            num_linear += 1
        elif isinstance(module, nn.Conv2d):
            quantized_module = CalibratedInt8Conv2d(module, act_scale)
            num_conv += 1
        else:
            continue

        quantized_module = quantized_module.to(module.weight.device)
        _set_submodule(model, name, quantized_module)

    _log.info(
        f"Quantized RadarMOTR ({mode}): {num_conv} Conv2d + {num_linear} Linear layers converted to INT8."
    )
    return model

def _build_sequence_loaders(args) -> Iterator:
    '''Lazily yield sequential batch-size-1 DataLoaders for calibration sequences.'''
    from torch.utils.data import DataLoader
    from datasets.radartrack import build_transforms, get_sequence_paths
    from eval import RadarDataset

    calibration_split = args.calibration_split
    sequence_paths = get_sequence_paths(args.data_path, args.dataset, calibration_split)
    transforms = build_transforms(args.dataset, calibration_split, args)

    for _, seq_path in sequence_paths:
        dataset = RadarDataset(seq_path, transforms)
        yield DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            collate_fn=dataset.collate,
        )

def get_or_create_calibration_scales(
    model: nn.Module,
    args,
    device: torch.device,
    cache_path: str,
) -> dict[str, float]:
    '''Load cached INT8 calibration scales if available, or calibrate on the configured split.'''
    if cache_path and os.path.isfile(cache_path):
        _log.info(f'Loading cached INT8 calibration scales from "{cache_path}".')
        return torch.load(cache_path, map_location="cpu")

    sequence_loaders = _build_sequence_loaders(args)
    scales = calibrate_activation_scales(
        model,
        sequence_loaders,
        device=device,
        max_frames=args.calibration_frames,
    )

    if cache_path:
        cache_dir = os.path.dirname(cache_path)
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
        torch.save(scales, cache_path)
        _log.info(f'Saved INT8 calibration scales to "{cache_path}".')

    return scales

def get_model_weight_memory_mb(model: nn.Module) -> float:
    '''Calculate total parameter and buffer memory footprint in megabytes.'''
    param_bytes = sum(param.numel() * param.element_size() for param in model.parameters())
    buffer_bytes = sum(buffer.numel() * buffer.element_size() for buffer in model.buffers())
    return (param_bytes + buffer_bytes) / BYTES_PER_MB
