"""Compare a saved synthetic checkpoint across two independent Python processes."""
import argparse
import json
import os
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import torch
from transformers import AutoTokenizer
from lerobot.configs import PreTrainedConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK

parser = argparse.ArgumentParser()
parser.add_argument('checkpoint', type=Path)
parser.add_argument('mode', choices=['reference', 'verify'])
args = parser.parse_args()
checkpoint = args.checkpoint.resolve()
folder = checkpoint.parent
original = json.loads((folder / 'report.json').read_text())
assert original['status'] == 'passed_synthetic_dual_camera_training_chain'
reference_path = folder / 'fresh_process_reference.pt'
if args.mode == 'reference' and reference_path.exists():
    raise FileExistsError(reference_path)
if args.mode == 'verify' and not reference_path.exists():
    raise FileNotFoundError(reference_path)
cfg = PreTrainedConfig.from_pretrained(str(checkpoint))
assert set(cfg.input_features) == {'observation.state', 'observation.images.front', 'observation.images.wrist'}
policy = SmolVLAPolicy.from_pretrained(str(checkpoint), config=cfg, strict=True, local_files_only=True).to('cuda').eval()
tokenizer = AutoTokenizer.from_pretrained(cfg.vlm_model_name, local_files_only=True)
tokens = tokenizer('Pick up the block and place it in the box.\n', return_tensors='pt', padding='max_length',
                   max_length=cfg.tokenizer_max_length, truncation=True)
batch = {key: torch.zeros((1, *feature.shape), device='cuda') for key, feature in cfg.input_features.items()}
batch[OBS_LANGUAGE_TOKENS] = tokens['input_ids'].to('cuda')
batch[OBS_LANGUAGE_ATTENTION_MASK] = tokens['attention_mask'].to('cuda').bool()
# Seed after model initialization so the test noise is independent of initialization RNG consumption.
generator = torch.Generator(device='cuda').manual_seed(1234)
noise = torch.randn((1, cfg.chunk_size, cfg.max_action_dim), device='cuda', generator=generator)
with torch.inference_mode():
    actions = policy.predict_action_chunk(batch, noise=noise)
assert tuple(actions.shape) == (1, 50, 6)
assert torch.isfinite(actions).all().item()
result = {'mode': args.mode, 'pid': os.getpid(), 'checkpoint': str(checkpoint),
          'shape': list(actions.shape), 'hardware_accessed': False}
if args.mode == 'reference':
    torch.save({'actions': actions.cpu(), 'noise': noise.cpu(), 'pid': os.getpid()}, reference_path)
    result['status'] = 'fresh_process_reference_written'
else:
    expected = torch.load(reference_path, map_location='cpu', weights_only=True)
    assert expected['pid'] != os.getpid(), 'Expected a separate process'
    torch.testing.assert_close(noise.cpu(), expected['noise'], rtol=0, atol=0)
    torch.testing.assert_close(actions.cpu(), expected['actions'], rtol=1e-4, atol=1e-5)
    result.update(status='passed_fresh_process_reload', reference_pid=expected['pid'],
                  max_abs_error=(actions.cpu() - expected['actions']).abs().max().item(),
                  rtol=1e-4, atol=1e-5)
    (folder / 'fresh-process-report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps(result, indent=2), flush=True)
