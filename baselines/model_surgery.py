"""Load a checkpoint into a model whose observation space has grown.

Dec 1: the "events" observation grew from 1,400 to 2,560 bits (every event flag,
always). A plain PPO.load refuses a checkpoint with a different observation
space, and baseline_fast_v2.py would then start from scratch. Instead:

* every layer whose shape didn't change is copied as is;
* the first layer after the feature extractor (in the policy and value nets)
  takes the concatenated features, so its input columns are remapped key by key;
* event columns the old policy actually learned from are copied (old bits that
  were always 0 never trained, so they are zeroed like the new ones), and all
  new event columns start at zero.

So the new model behaves exactly like the old one on day one, and learns to use
the new event bits from there. The optimizer's state starts fresh.
"""
import numpy as np
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.preprocessing import get_flattened_obs_dim

# Bits of the old "events" observation that were ever non-zero: before Dec 1 the
# env filled only 0xD747-0xD760 (26 bytes) until 4 badges, and no run reached 4.
OLD_ACTIVE_EVENT_BITS = 26 * 8


def _feature_layout(model):
    """[(key, start, size)] in the order the CombinedExtractor concatenates them."""
    ext = model.policy.features_extractor
    layout, pos = [], 0
    for key, sub in ext.extractors.items():
        size = getattr(sub, "features_dim", None) or get_flattened_obs_dim(model.observation_space[key])
        layout.append((key, pos, size))
        pos += size
    return layout, pos


def _column_map(old, new):
    """Pairs (old_column, new_column) to copy."""
    old_layout, _ = _feature_layout(old)
    new_layout = {k: (s, n) for k, s, n in _feature_layout(new)[0]}
    pairs = []
    for key, o_start, o_size in old_layout:
        n_start, n_size = new_layout[key]
        keep = min(o_size, n_size)
        if key == "events":
            keep = min(keep, OLD_ACTIVE_EVENT_BITS)
        elif o_size != n_size:
            raise ValueError(f"observation '{key}' changed size ({o_size} -> {n_size}); can't map it")
        pairs += [(o_start + i, n_start + i) for i in range(keep)]
    return np.array(pairs)


def load_with_grown_obs(checkpoint, env, device="cuda", **ppo_kwargs):
    old = PPO.load(str(checkpoint), device=device)   # loads with its own (old) spaces
    new = PPO("MultiInputPolicy", env, device=device, **ppo_kwargs)
    _, old_dim = _feature_layout(old)
    _, new_dim = _feature_layout(new)
    pairs = _column_map(old, new)
    old_sd, new_sd = old.policy.state_dict(), new.policy.state_dict()
    copied, remapped = 0, []
    with th.no_grad():
        for name, w_new in new_sd.items():
            w_old = old_sd.get(name)
            if w_old is None:
                continue
            if w_old.shape == w_new.shape:
                w_new.copy_(w_old)
                copied += 1
            elif w_old.dim() == 2 and w_old.shape[1] == old_dim and w_new.shape[1] == new_dim \
                    and w_old.shape[0] == w_new.shape[0]:
                w_new.zero_()
                w_new[:, pairs[:, 1]] = w_old[:, pairs[:, 0]]
                remapped.append(name)
            else:
                raise ValueError(f"can't carry over {name}: {tuple(w_old.shape)} -> {tuple(w_new.shape)}")
    new.policy.load_state_dict(new_sd)
    new.num_timesteps = old.num_timesteps
    print(f"[surgery] carried the policy over to the new observation space: {copied} layers copied, "
          f"{len(remapped)} remapped ({', '.join(remapped)}), features {old_dim} -> {new_dim}")
    return new
