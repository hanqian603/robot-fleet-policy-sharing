"""Offline synthetic smoke check; no hardware, real data, or deployment outputs."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import torch
from transformers import AutoTokenizer
from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

root = Path(os.environ['RESEARCH_ROOT'])
base = root / 'models/smolvla_base'
out = root / 'outputs' / ('synthetic-dual-camera-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
out.mkdir(parents=True, exist_ok=False)
assert torch.cuda.is_available(), 'CUDA unavailable'
torch.manual_seed(42)
cfg = PreTrainedConfig.from_pretrained(str(base))
cfg.vlm_model_name = str(root / 'models/vlm')
cfg.load_vlm_weights = False
cfg.device = 'cuda'
assert cfg.input_features['observation.state'].shape == (6,)
assert cfg.output_features['action'].shape == (6,)
cfg.input_features = {
    'observation.state': cfg.input_features['observation.state'],
    'observation.images.front': PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
    'observation.images.wrist': PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
}
policy = SmolVLAPolicy.from_pretrained(str(base), config=cfg, strict=True, local_files_only=True).to('cuda')
tokenizer = AutoTokenizer.from_pretrained(cfg.vlm_model_name, local_files_only=True)
tokens = tokenizer('Pick up the block and place it in the box.\n', return_tensors='pt',
                   padding='max_length', max_length=cfg.tokenizer_max_length, truncation=True)
batch = {key: torch.zeros((1, *feature.shape), device='cuda') for key, feature in cfg.input_features.items()}
batch[OBS_LANGUAGE_TOKENS] = tokens['input_ids'].to('cuda')
batch[OBS_LANGUAGE_ATTENTION_MASK] = tokens['attention_mask'].to('cuda').bool()
noise = torch.randn((1, cfg.chunk_size, cfg.max_action_dim), device='cuda')
policy.eval()
with torch.inference_mode():
    before = policy.predict_action_chunk(dict(batch), noise=noise).clone()
assert tuple(before.shape) == (1, cfg.chunk_size, 6)
assert torch.isfinite(before).all().item()
print('PASS: dual-camera synthetic inference', tuple(before.shape), flush=True)

policy.train()
trainable = [p for p in policy.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(trainable, lr=1e-5, weight_decay=0)
train_batch = dict(batch)
train_batch['action'] = torch.zeros((1, cfg.chunk_size, 6), device='cuda')
optimizer.zero_grad(set_to_none=True)
loss, _ = policy(train_batch)
assert loss.ndim == 0 and torch.isfinite(loss).item() and loss.requires_grad
loss_value = float(loss.detach())
loss.backward()
norm = torch.nn.utils.clip_grad_norm_(trainable, 10.0, error_if_nonfinite=True)
chosen = next((name, p) for name, p in policy.named_parameters()
              if p.requires_grad and p.dtype == torch.float32 and p.grad is not None
              and p.grad.abs().max().item() > 0)
name, parameter = chosen
previous = parameter.detach().clone()
optimizer.step()
change = (parameter.detach() - previous).abs().max().item()
assert change > 0, 'No observable update in selected parameter'
print('PASS: backward and parameter update', float(loss.detach()), name, change, flush=True)

policy.eval()
with torch.inference_mode():
    reference = policy.predict_action_chunk(dict(batch), noise=noise).clone()
assert torch.isfinite(reference).all().item()
checkpoint = out / 'synthetic_checkpoint'
policy.save_pretrained(checkpoint)
del optimizer, trainable, chosen, parameter, previous, policy, loss
import gc
gc.collect()
torch.cuda.empty_cache()
reloaded = SmolVLAPolicy.from_pretrained(str(checkpoint), strict=True, local_files_only=True).to('cuda').eval()
with torch.inference_mode():
    restored = reloaded.predict_action_chunk(dict(batch), noise=noise)
assert torch.isfinite(restored).all().item()
error = (reference - restored).abs().max().item()
torch.testing.assert_close(restored, reference, rtol=1e-4, atol=1e-5)
report = {
    'status': 'passed_synthetic_dual_camera_training_chain',
    'input_keys': list(cfg.input_features), 'output_shape': list(restored.shape),
    'synthetic_loss': loss_value,
    'updated_parameter': name, 'max_parameter_update': change,
    'reload_max_abs_error': error, 'reload_rtol': 1e-4, 'reload_atol': 1e-5,
    'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
    'data': 'synthetic_zero_images_state_and_actions',
    'normalization': 'no real-data processors or statistics fitted',
    'reload_scope': 'same process; fresh-process verification still required',
    'hardware_accessed': False, 'deployable_expert': False,
}
(out / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps(report, indent=2), flush=True)
print('Artifacts:', out, flush=True)
