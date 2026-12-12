"""Log the decomposition  pretext loss = H(q) + KL(q || p)  during training (PI 2026-11-27).

For each active Sonata term (mask / roll_mask / unmask) in assignment mode the loss is the cross-entropy of the
student prediction p against the teacher's Sinkhorn target q, so
    H(q)  = mean per-point entropy of the target (the objective's floor at this teacher temperature), and
    KL    = term loss - H(q) = what the student can still remove.
The hook wraps the model's sinkhorn_knopp on the instance (the model file is untouched) and, every log_frequency
steps on the main process, records H(q) of each call; after the step it reads the term losses of the same forward
from comm_info["model_output_dict"].

Caveats: training-batch read (student drop-path on, this rank's batch only), and H(q) is a per-POINT mean while
the logged term loss is a mean over clouds of per-cloud means, so KL here is approximate. The held-out numbers
(probe_orchestration/pretext_loss_by_class.py, eval mode, point-weighted) remain the reference; use this for the
trend along a run. Only target_mode="assignment" (softmap / mixed targets are skipped).

Scalars: <prefix>/H_q_<term>, <prefix>/KL_<term>, and the loss-weighted <prefix>/H_q, <prefix>/KL.
Config:  dict(type="TargetEntropyKLLogger", log_frequency=50)
"""
import torch

from pointcept.utils.comm import is_main_process
from .default import HookBase
from .builder import HOOKS


@HOOKS.register_module()
class TargetEntropyKLLogger(HookBase):
    TERMS = ("mask", "roll_mask", "unmask")

    def __init__(self, log_frequency=50, prefix="pretext"):
        self.log_frequency = int(log_frequency)
        self.prefix = prefix
        self._armed = False
        self._H = []
        self._sonata = None

    def before_train(self):
        if not is_main_process():
            return
        model = self.trainer.model.module if hasattr(self.trainer.model, "module") else self.trainer.model
        if not hasattr(model, "sinkhorn_knopp") or getattr(model, "target_mode", "assignment") != "assignment":
            self.trainer.logger.warning("[TargetEntropyKLLogger] needs a Sonata model in assignment mode; disabled")
            return
        orig, hook = model.sinkhorn_knopp, self

        def sinkhorn_knopp(feat, temp, *args, **kwargs):
            q = orig(feat, temp, *args, **kwargs)
            if hook._armed and model.training:
                with torch.no_grad():
                    qf = q.detach().float()
                    hook._H.append(float(-(qf * qf.clamp_min(1e-12).log()).sum(-1).mean()))
            return q

        model.sinkhorn_knopp = sinkhorn_knopp     # instance attribute shadows the staticmethod
        self._sonata = model
        self.trainer.logger.info(f"[TargetEntropyKLLogger] logging H(q) / KL per term every {self.log_frequency} steps")

    def _step(self):
        return self.trainer.epoch * len(self.trainer.train_loader) + self.trainer.comm_info.get("iter", 0)

    def before_step(self):
        self._H = []
        self._armed = self._sonata is not None and self._step() % self.log_frequency == 0

    def after_step(self):
        if not self._armed:
            return
        self._armed = False
        m = self._sonata
        weights = dict(mask=m.mask_loss_weight, roll_mask=m.roll_mask_loss_weight, unmask=m.unmask_loss_weight)
        terms = [t for t in self.TERMS if weights[t] > 0]
        out = self.trainer.comm_info.get("model_output_dict", {})
        if len(self._H) != len(terms) or any(f"{t}_loss" not in out for t in terms):
            return   # unexpected number of Sinkhorn calls for this configuration: log nothing rather than mislabel
        metrics, wsum = {}, sum(weights[t] for t in terms)
        hq = kl = 0.0
        for t, h in zip(terms, self._H):
            k = float(out[f"{t}_loss"]) - h
            metrics[f"{self.prefix}/H_q_{t}"], metrics[f"{self.prefix}/KL_{t}"] = h, k
            hq += weights[t] * h / wsum
            kl += weights[t] * k / wsum
        metrics[f"{self.prefix}/H_q"], metrics[f"{self.prefix}/KL"] = hq, kl
        step = self._step()
        if getattr(self.trainer, "writer", None) is not None:
            for name, v in metrics.items():
                self.trainer.writer.add_scalar(name, v, step)
        if getattr(self.trainer.cfg, "enable_wandb", False):
            import wandb
            if wandb.run is not None:
                wandb.log(metrics, step=wandb.run.step)
