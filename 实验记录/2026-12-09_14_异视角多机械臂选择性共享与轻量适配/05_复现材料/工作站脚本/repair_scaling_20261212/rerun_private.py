"""Rerun only the private-vision scaling workers from the archived Exp 14-C."""
from pathlib import Path
import copy
import json
import sys
from types import MethodType

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "scripts"))
import exp14_c_multiview_serving as experiment


def intermediate_features(self, *args, **kwargs):
    # Match PrismaticVisionBackbone._create_featurizer. The original closure
    # binds the CPU prototype even after deepcopy and .to("cuda:0").
    result = self.get_intermediate_layers(*args, n={len(self.blocks) - 2}, **kwargs)
    return result[0] if isinstance(result, tuple) else result


def clone(module):
    replica = copy.deepcopy(module)
    if hasattr(replica, "featurizer") and hasattr(replica, "get_num_patches"):
        for name in ("featurizer", "fused_featurizer"):
            encoder = getattr(replica, name, None)
            if encoder is not None:
                encoder.forward = MethodType(intermediate_features, encoder)
                assert encoder.forward.__self__ is encoder
    return replica


if __name__ == "__main__":
    from types import SimpleNamespace
    # Override only this module's copy binding in the one-shot process.
    experiment.copy = SimpleNamespace(deepcopy=clone)
    k = int(sys.argv[1])
    assert k in experiment.K_VALUES
    variant = json.loads((experiment.EXP / "results/exp14_b2_holdout_summary.json").read_text())["best_light_variant"]
    experiment.scaling_worker("fullft_view_selective", k, variant)

