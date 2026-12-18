"""As lora-sonata-2x2-s-sem8.py, with adapters also on the block MLPs (fc1, fc2), which hold about two thirds of the
encoder's weights."""

_base_ = ["./lora-sonata-2x2-s-sem8.py"]

save_path = "exp/dune2x2/supervised/lora-s-sem8-mlp"
model = dict(lora_target_modules=["qkv", "proj", "fc1", "fc2"])
