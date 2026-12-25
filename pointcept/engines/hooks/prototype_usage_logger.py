import torch

from .default import HookBase
from .builder import HOOKS

@HOOKS.register_module()
class PrototypeUsageLogger(HookBase):
    """
    Hook to monitor prototype utilization in clustering/tokenization models like Sonata.
    
    This hook tracks:
    1. How many prototypes are actually being used (by looking at argmax assignments)
    2. What percentage of prototypes are unused
    3. How many tokens are assigned to each active prototype on average
    
    Args:
        log_frequency (int): How often to log prototype usage (default: 10)
        prefix (str): Prefix for logging keys (default: "prototypes")
    """
    
    def __init__(
        self,
        log_frequency=10,
        prefix="prototypes"
    ):
        self.log_frequency = log_frequency
        self.prefix = prefix
        self.hook_handles = []
        self._step_counters = {}
    
    def before_train(self):
        """Register hooks on Sonata heads to capture prototype usage."""
        self.trainer.logger.info(f"Monitoring prototype usage with prefix '{self.prefix}'")
        
        # Access the model (unwrap DDP if needed)
        if hasattr(self.trainer.model, 'module'):
            model = self.trainer.model.module
        else:
            model = self.trainer.model
            
        # Register hooks on the model
        self._register_hooks(model)
    
    def _register_hooks(self, model):
        """Register hooks on Sonata heads to capture prototype usage."""
        # Clear previous hooks
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles = []

        # Debug: print model class name
        self.trainer.logger.info(f"[PrototypeUsageLogger] Model class: {model.__class__.__name__}")

        # Find Sonata module
        sonata_module = None
        if hasattr(model, 'sonata'):
            sonata_module = model.sonata
            self.trainer.logger.info("[PrototypeUsageLogger] Found sonata via model.sonata")
        elif isinstance(model, torch.nn.ModuleDict) and 'sonata' in model:
            sonata_module = model['sonata']
            self.trainer.logger.info("[PrototypeUsageLogger] Found sonata in ModuleDict")
        elif hasattr(model, '__class__') and 'Sonata' in model.__class__.__name__:
            sonata_module = model
            self.trainer.logger.info("[PrototypeUsageLogger] Model is Sonata class directly")

        if not sonata_module:
            self.trainer.logger.warning("[PrototypeUsageLogger] Could not find Sonata module for prototype monitoring")
            return

        # Debug: print what attributes are available
        self.trainer.logger.info(f"[PrototypeUsageLogger] Sonata has teacher: {hasattr(sonata_module, 'teacher')}")
        self.trainer.logger.info(f"[PrototypeUsageLogger] Sonata has student: {hasattr(sonata_module, 'student')}")

        self._sonata = sonata_module  # temperatures for the per-point / soft-marginal statistics (2026-11-20)

        # Register hooks on teacher heads
        if hasattr(sonata_module, 'teacher') and isinstance(sonata_module.teacher, torch.nn.ModuleDict):
            self.trainer.logger.info(f"[PrototypeUsageLogger] Teacher keys: {list(sonata_module.teacher.keys())}")
            for head_name, head in sonata_module.teacher.items():
                if 'head' in head_name.lower():
                    self.trainer.logger.info(f"[PrototypeUsageLogger] Registering prototype monitor on teacher/{head_name}")
                    hook = head.register_forward_hook(self._prototype_stats_hook(f"teacher/{head_name}"))
                    self.hook_handles.append(hook)

        # CAPI-style decoupled clustering head (2026-11-25): logged under teacher/ (its logits are the student targets)
        cluster_head = getattr(sonata_module, 'cluster_head', None)
        if cluster_head is not None:
            self.trainer.logger.info("[PrototypeUsageLogger] Registering prototype monitor on teacher/cluster_head")
            self.hook_handles.append(cluster_head.register_forward_hook(self._prototype_stats_hook("teacher/cluster_head")))

        # Register hooks on student heads
        if hasattr(sonata_module, 'student') and isinstance(sonata_module.student, torch.nn.ModuleDict):
            self.trainer.logger.info(f"[PrototypeUsageLogger] Student keys: {list(sonata_module.student.keys())}")
            for head_name, head in sonata_module.student.items():
                if 'head' in head_name.lower():
                    self.trainer.logger.info(f"[PrototypeUsageLogger] Registering prototype monitor on student/{head_name}")
                    hook = head.register_forward_hook(self._prototype_stats_hook(f"student/{head_name}"))
                    self.hook_handles.append(hook)

        self.trainer.logger.info(f"[PrototypeUsageLogger] Total hooks registered: {len(self.hook_handles)}")
    
    def _prototype_stats_hook(self, name):
        """Create a forward hook that calculates prototype statistics."""
        def hook_fn(module, input, output):
            # Skip if no output
            if output is None:
                return
                
            # Initialize counter for this module if it doesn't exist
            if name not in self._step_counters:
                self._step_counters[name] = 0
                
            # Increment counter
            self._step_counters[name] += 1
            
            # Only process on certain steps
            if self._step_counters[name] % self.log_frequency != 0:
                return
            
            # Calculate statistics
            temp = getattr(self._sonata, "teacher_temp" if name.startswith("teacher") else "student_temp", None) if hasattr(self, "_sonata") else None
            if isinstance(output, tuple):
                stats = {}
                for i, o in enumerate(output):
                    stats[f"output_{i}"] = self._get_stats(o, temp)
            else:
                stats = self._get_stats(output, temp)

            # Log to console (brief summary)
            if isinstance(stats, dict) and 'used_count' in stats:
                self.trainer.logger.info(
                    f"[{self.prefix}/{name}] used={stats['used_count']} "
                    f"unused={stats['unused_percent']:.1f}% "
                    f"tokens/proto={stats['tokens_per_prototype']:.1f} "
                    f"entropy={stats['assignment_entropy']:.2f} "
                    f"effP={stats['effective_prototypes']:.0f} effP_soft={stats['effective_prototypes_soft']:.0f} "
                    f"H_point={stats['point_entropy']:.2f}"
                )

            # Log to tensorboard if available
            if hasattr(self.trainer, 'writer') and self.trainer.writer is not None:
                # global optimizer-step index (2026-11-20: comm_info["iter"] is the iteration WITHIN the epoch, so the
                # tensorboard curves of all epochs used to overlap on 0..iters_per_epoch)
                global_step = self.trainer.epoch * len(self.trainer.train_loader) + self.trainer.comm_info.get("iter", 0)

                # Log metrics to tensorboard
                for stat_name, stat_value in stats.items():
                    if isinstance(stat_value, dict):
                        for k, v in stat_value.items():
                            self.trainer.writer.add_scalar(
                                f"{self.prefix}/{name}/{stat_name}/{k}",
                                v,
                                global_step
                            )
                    else:
                        self.trainer.writer.add_scalar(
                            f"{self.prefix}/{name}/{stat_name}",
                            stat_value,
                            global_step
                        )

            # Log to wandb if enabled
            if getattr(self.trainer.cfg, 'enable_wandb', False):
                import wandb
                if wandb.run is not None:
                    wandb_metrics = {}
                    for stat_name, stat_value in stats.items():
                        if isinstance(stat_value, dict):
                            for k, v in stat_value.items():
                                wandb_metrics[f"{self.prefix}/{name}/{stat_name}/{k}"] = v
                        else:
                            wandb_metrics[f"{self.prefix}/{name}/{stat_name}"] = stat_value
                    wandb.log(wandb_metrics, step=wandb.run.step)

        return hook_fn

    def _get_stats(self, output, temp=None):
        """Calculate statistics from output with proper distributed synchronization.

        2026-11-20 additions (the DOS C-run collapse was visible here only as a falling assignment_entropy):
          effective_prototypes       exp(entropy of the batch's ARGMAX marginal) = the ladder's effP(argmax); the
                                     hubness collapse reads 2,800 -> 800 on the DOS C run while used_count stays high
          effective_prototypes_soft  exp(entropy of the batch's mean softmax(logits / temp)) = the soft marginal
                                     (uniform by construction of the Sinkhorn / soft-map targets; stays ~4,000)
          point_entropy              mean per-point entropy of softmax(logits / temp), nats (ln 4096 = 8.32); the
                                     per-point target breadth: ~3.7 on the uniform objective, ~5.5 on soft-map
        temp = the module's current teacher_temp (student heads: student_temp); the softmax is computed in chunks."""
        import torch.distributed as dist
        from pointcept.utils.comm import get_world_size
        
        with torch.no_grad():
            # Get assignments by taking argmax of logits
            assignments = output.argmax(dim=-1)  # (tokens,)
            if temp is None:
                temp = 0.07
            soft_sum = torch.zeros(output.shape[-1], dtype=torch.float64, device=output.device)
            ent_sum = torch.zeros((), dtype=torch.float64, device=output.device)
            # rows per chunk scale inversely with the prototype count (65,536 rows at K = 4,096, as before), so the
            # chunk softmax stays ~1 GB at any K (2026-12-04: K = 32,768 cell)
            chunk = max(1024, 65536 * 4096 // max(int(output.shape[-1]), 1)) if output.shape[-1] > 4096 else 65536
            for i in range(0, output.shape[0], chunk):
                p = torch.softmax(output[i:i + chunk].float() / float(temp), dim=-1)
                soft_sum += p.sum(0).double()
                ent_sum += -(p * torch.log(p.clamp(min=1e-30))).sum().double()
            n_local = torch.tensor(float(output.shape[0]), dtype=torch.float64, device=output.device)
            if get_world_size() > 1:
                dist.all_reduce(soft_sum, op=dist.ReduceOp.SUM); dist.all_reduce(ent_sum, op=dist.ReduceOp.SUM); dist.all_reduce(n_local, op=dist.ReduceOp.SUM)
            soft_p = soft_sum / soft_sum.sum().clamp(min=1e-30)
            soft_entropy = -(soft_p * torch.log(soft_p.clamp(min=1e-30))).sum()
            point_entropy = ent_sum / n_local.clamp(min=1)
            
            # Total number of prototypes
            total_prototypes = output.shape[-1]
            
            # Count tokens per prototype locally
            local_counts = torch.bincount(assignments, minlength=total_prototypes).float()
            
            # Synchronize counts across all GPUs
            if get_world_size() > 1:
                dist.all_reduce(local_counts, op=dist.ReduceOp.SUM)
            
            global_counts = local_counts
            total_tokens = global_counts.sum().item()
            
            # Calculate global usage metrics
            used_mask = global_counts > 0
            used_count = used_mask.sum().item()
            unused_count = total_prototypes - used_count
            unused_percent = (unused_count / total_prototypes) * 100
            
            # Calculate tokens per prototype (global average)
            tokens_per_prototype = total_tokens / used_count if used_count > 0 else 0
            
            # Calculate entropy of assignment distribution (global)
            probs = global_counts / total_tokens if total_tokens > 0 else global_counts
            entropy = -torch.sum(probs * torch.log(probs + 1e-10))
            
            # Create stats dictionary
            stats = {
                "used_count": used_count,
                "unused_percent": unused_percent,
                "tokens_per_prototype": tokens_per_prototype,
                "assignment_entropy": entropy.item(),
                "effective_prototypes": float(torch.exp(entropy).item()),
                "effective_prototypes_soft": float(torch.exp(soft_entropy).item()),
                "point_entropy": float(point_entropy.item()),
            }
        return stats
    
    def after_train(self):
        """Clean up hooks when training is done."""
        for handle in self.hook_handles:
            handle.remove()
    
    def __repr__(self):
        return f"{self.__class__.__name__}(log_frequency={self.log_frequency}, prefix='{self.prefix}')"
