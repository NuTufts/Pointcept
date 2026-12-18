import os
import torch
from collections import OrderedDict
from pointcept.engines.hooks.builder import HOOKS
from pointcept.engines.hooks.default import HookBase
import pointcept.utils.comm as comm


@HOOKS.register_module()
class LoRASonataCheckpointLoader(HookBase):
    """
    Checkpoint loader for SonataLoRASegmentor.
    Identical key remapping to SonataCheckpointLoader:
    prepends 'backbone.' to all keys from the SONATA pretraining checkpoint.
    LoRA A/B and seg_head keys will be missing (expected) and reported.
    """
    def __init__(self, pretrained_path=None, strict=False):
        self.pretrained_path = pretrained_path
        self.strict = strict

    def before_train(self):
        self.trainer.logger.info("=> Loading SONATA checkpoint for LoRA fine-tuning ...")
        # On resume the run's own checkpoint (cfg.weight) must win: it holds the trained LoRA matrices and head.
        # (Before, pretrained_path always won, so a resumed run silently restarted from the pretrained backbone
        # with a restored optimizer.)
        if self.trainer.cfg.resume and self.trainer.cfg.weight:
            path = self.trainer.cfg.weight
        else:
            path = self.pretrained_path or self.trainer.cfg.weight
        if path and os.path.isfile(path):
            self.trainer.logger.info(f"Loading weight at: {path}")
            checkpoint = torch.load(
                path,
                map_location=lambda storage, loc: storage.cuda(),
                weights_only=False,
            )
            # A checkpoint saved by this training already has the model's key layout ('backbone.…', 'seg_head.…');
            # only a Sonata pretraining checkpoint needs 'backbone.' prepended (else: 'backbone.backbone.…' and,
            # with strict=False, nothing loads).
            sample = next(iter(checkpoint["state_dict"].keys()), "")
            sample = sample[7:] if sample.startswith("module.") else sample
            already_remapped = sample.startswith(("backbone.", "seg_head.", "deghost_head."))
            self.trainer.logger.info(
                "Checkpoint already in model layout, no key remap" if already_remapped
                else "Remapping SONATA checkpoint keys (prepending 'backbone.')")
            weight = OrderedDict()
            for key, value in checkpoint["state_dict"].items():
                # Strip DDP prefix if present
                if key.startswith("module."):
                    key = key[7:]
                # Prepend backbone. for SonataLoRASegmentor
                new_key = key if already_remapped else "backbone." + key
                # Re-add module. prefix if running DDP
                if comm.get_world_size() > 1:
                    new_key = "module." + new_key
                weight[new_key] = value
            load_state_info = self.trainer.model.load_state_dict(
                weight, strict=self.strict
            )
            missing  = load_state_info[0]
            unexpected = load_state_info[1]
            lora_missing = [k for k in missing if "lora_" in k]
            head_missing = [k for k in missing if "seg_head" in k or "deghost_head" in k]
            other_missing = [k for k in missing
                             if k not in lora_missing and k not in head_missing]
            # If the deghost segmentor stripped its student subtree, the
            # checkpoint's backbone.student.* keys land in 'unexpected'.
            # That's intentional — split them out so the warning logs are
            # actually about real surprises.
            student_unexpected = [k for k in unexpected if ".student." in k]
            other_unexpected   = [k for k in unexpected if ".student." not in k]
            self.trainer.logger.info(
                f"LoRA adapter keys (new, expected missing): {len(lora_missing)}")
            self.trainer.logger.info(
                f"deghost_head keys (new, expected missing): {len(head_missing)}")
            if other_missing:
                self.trainer.logger.warning(
                    f"Other missing keys ({len(other_missing)}): {other_missing[:10]}")
            if student_unexpected:
                self.trainer.logger.info(
                    f"Student-subtree keys ignored (stripped by deghost model): "
                    f"{len(student_unexpected)}")
            if other_unexpected:
                self.trainer.logger.warning(
                    f"Other unexpected keys ({len(other_unexpected)}): "
                    f"{other_unexpected[:10]}")
            if self.trainer.cfg.resume:
                self.trainer.logger.info(
                    f"Resuming train at eval epoch: {checkpoint['epoch']}"
                )
                self.trainer.start_epoch = checkpoint["epoch"]
                self.trainer.best_metric_value = checkpoint["best_metric_value"]
                self.trainer.optimizer.load_state_dict(checkpoint["optimizer"])
                self.trainer.scheduler.load_state_dict(checkpoint["scheduler"])
                if self.trainer.cfg.enable_amp:
                    self.trainer.scaler.load_state_dict(checkpoint["scaler"])
        else:
            self.trainer.logger.info(f"No weight found at: {path}")
