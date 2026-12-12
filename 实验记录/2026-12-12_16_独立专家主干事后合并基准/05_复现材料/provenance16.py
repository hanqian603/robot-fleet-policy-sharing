"""Collect versions and code hashes, excluding machine and account identifiers."""
import sys,json
from pathlib import Path
from importlib.metadata import version
from merge16 import root,prev,experts,sha

ws=root.parent.parent
repo=ws/"MergeVLA"
src=[*sorted(prev.glob("scripts/exp14_*.py")),prev/"results/exp14_a_selected_views.json",
     *[root.parent/"cross-station-generalization-20261201"/f for f in ("stations.py","qualify_experts.py")],
     *[repo/p for p in ("experiments/robot/openvla_utils.py","experiments/robot/robot_utils.py",
     "experiments/robot/libero/run_libero_eval.py","model_merging/mergy.py","prismatic/extern/hf/modeling_prismatic.py")]]
mods=("torch","numpy","peft","mujoco","safetensors","transformers","robosuite")
metadata=dict(python=sys.version.split()[0],packages={p:version(p) for p in mods},
              dependencies={str(p.relative_to(ws)):sha(p) for p in src},
              scripts={p.name:sha(p) for p in root.iterdir() if p.suffix in (".py",".sh",".txt")})
metadata["adapters"]={}
for d in experts:
    a=json.loads((d/"selected-adapter/adapter_config.json").read_text())
    metadata["adapters"][d.name]={k:a[k] for k in ("peft_type","r","lora_alpha","target_modules")}
    assert a["r"]==8 and a["lora_alpha"]==16
(root/"results/environment.json").write_text(json.dumps(metadata,indent=2))
print("PASS",len(src),len(experts),len(metadata["scripts"]))
