"""Layerwise representations, excluding the decoder and retaining both CLS borders."""

import numpy as np
import torch
from torch.nn import functional


@torch.inference_mode()
def layers(imputer, context):
    expert = imputer._model
    model = expert.model
    special = model.feature_encoder.num_cls
    mean = np.nanmean(context.astype(float), axis=0)
    scale = np.nanstd(context.astype(float), axis=0)
    scale = np.where(scale == 0, 1., scale)
    normalized = (context - mean) / (scale + 1e-16)
    values = torch.tensor(normalized, dtype=torch.float32, device=expert.device).unsqueeze(0)
    with torch.autocast(expert.device.type, dtype=torch.bfloat16, enabled=expert.precision == 'amp_bfloat16'):
        hidden = model.feature_encoder(values)
        yield 0, hidden[0].float().cpu(), scale
        for layer, block in enumerate(model.transformer_blocks, 1):
            batch, rows, columns, width = hidden.shape
            normalized = block.norm1(hidden).reshape(batch * rows, columns, width)
            attended = block.self_attention_between_features(normalized, rope_start_index=special).reshape_as(hidden)
            hidden = hidden + block.feature_residual_scale * attended
            normalized = block.norm2(hidden).transpose(1, 2).reshape(batch * columns, rows, width)
            attended = block.self_attention_between_datapoints(normalized, rope_start_index=special)
            hidden = hidden + block.datapoint_residual_scale * attended.reshape(batch, columns, rows, width).transpose(1, 2)
            normalized = block.norm3(hidden)
            projected = block.ff_out(functional.silu(block.ff_gate(normalized)) * block.ff_value(normalized))
            hidden = hidden + block.ffn_residual_scale * projected
            yield layer, hidden[0].float().cpu(), scale
