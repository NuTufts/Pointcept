"""
Sonata v1m1 Base

Author: Xiaoyang Wu (xiaoyang.wu.cs@gmail.com)
Please cite our work if the code is helpful to you.
"""

from itertools import chain
from packaging import version
import copy
from functools import partial
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torch_scatter
from timm.layers import trunc_normal_

import pointops
from pointcept.models.utils.structure import Point
from pointcept.models.builder import MODELS, build_model
from pointcept.models.modules import PointModel
from pointcept.models.utils import offset2batch, offset2bincount, batch2offset
from pointcept.utils.comm import get_world_size, all_gather
from pointcept.utils.scheduler import CosineScheduler


class OnlineCluster(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels=4096,
        embed_channels=512,
        num_prototypes=4096,
        mup_enabled=False,
        use_mlp=True,
    ):
        super().__init__()
        self.mup_enabled = mup_enabled
        if use_mlp:
            self.mlp = nn.Sequential(
                nn.Linear(in_channels, hidden_channels),
                nn.GELU(),
                nn.Linear(hidden_channels, embed_channels),
            )
        else:
            # CAPI-style LINEAR clustering head (2026-11-25): the L2-normalised input goes straight to the
            # unit-norm prototypes (CAPI Eq. 1, l_i = C x_i / ||x_i||); embed_channels must equal in_channels.
            assert embed_channels == in_channels, (embed_channels, in_channels)
            self.mlp = nn.Identity()
        self.apply(self._make_init_weights(mup_enabled))
        if version.parse(torch.__version__) >= version.parse("2.1.0"):
            self.prototype = torch.nn.utils.parametrizations.weight_norm(
                nn.Linear(embed_channels, num_prototypes, bias=False)
            )
            self.prototype.parametrizations.weight.original0.data.fill_(1)
            self.prototype.parametrizations.weight.original0.requires_grad = False

        else:
            self.prototype = torch.nn.utils.weight_norm(
                nn.Linear(embed_channels, num_prototypes, bias=False)
            )
            self.prototype.weight_g.data.fill_(1)
            self.prototype.weight_g.requires_grad = False

        # muP: initialize prototype direction vector small (output/readout layer)
        # Note: cannot use zeros because weight_norm computes v/||v||, which is NaN when v=0.
        # Instead use a small std proportional to 1/fan_in (muP output scaling).
        if mup_enabled:
            with torch.no_grad():
                small_std = 1.0 / (embed_channels * num_prototypes)
                if version.parse(torch.__version__) >= version.parse("2.1.0"):
                    trunc_normal_(self.prototype.parametrizations.weight.original1, std=small_std)
                else:
                    trunc_normal_(self.prototype.weight_v, std=small_std)

    @staticmethod
    def _make_init_weights(mup_enabled=False):
        """Return an init function, optionally with muP fan-in scaling."""
        def _init_weights(m):
            if isinstance(m, nn.Linear):
                if mup_enabled:
                    fan_in = m.in_features
                    std = 1.0 / math.sqrt(fan_in)
                else:
                    std = 0.02
                trunc_normal_(m.weight, std=std)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        return _init_weights

    def forward(self, feat):
        feat = self.mlp(feat)
        eps = 1e-6 if feat.dtype == torch.float16 else 1e-12
        feat = nn.functional.normalize(feat, dim=-1, p=2, eps=eps)
        similarity = self.prototype(feat)
        return similarity


@MODELS.register_module("Sonata-v1m1")
class Sonata(PointModel):
    def __init__(
        self,
        backbone,
        head_in_channels,
        head_hidden_channels=4096,
        head_embed_channels=512,
        head_num_prototypes=4096,
        teacher_custom=None,
        num_global_view=2,
        num_local_view=4,
        mask_size_start=0.1,
        mask_size_base=0.4,
        mask_size_warmup_ratio=0.05,
        mask_ratio_start=0.3,
        mask_ratio_base=0.7,
        mask_ratio_warmup_ratio=0.05,
        mask_jitter=None,
        teacher_temp_start=0.04,
        teacher_temp_base=0.07,
        teacher_temp_warmup_ratio=0.05,
        student_temp=0.1,
        student_temp_start=None,
        student_temp_warmup_ratio=None,
        schedule_warmup_iters=None,
        momentum_cooldown_iters=None,
        momentum_cooldown_start=None,
        freeze_prototypes_iters=0,
        mask_loss_weight=2 / 8,
        roll_mask_loss_weight=2 / 8,
        unmask_loss_weight=4 / 8,
        momentum_base=0.996,
        momentum_final=1,
        match_max_k=8,
        match_max_r=0.08,
        up_cast_level=2,
        mup_enabled=False,
        mup_base_width=None,
        mup_rel=None,
        sinkhorn_prior="uniform",
        zipf_alpha=1.3,
        student_input="masked_tokens",
        target_mode="assignment",
        softmap_num_iter=3,
        gram_loss_weight=0.0,
        gram_teacher_refresh_iters=None,
        gram_start_iter=0,
        gram_teacher_weight=None,
        koleo_loss_weight=0.0,
        koleo_num_points=512,
        koleo_exclude_radius=0.0,
        koleo_eps=1e-8,
        koleo_scope="cloud",
        assignment_mix_weight=0.0,
        assignment_mix_prior="uniform",
        prototype_repulsion_weight=0.0,
        prototype_repulsion="koleo",
        prototype_repulsion_margin=0.9,
        prototype_repulsion_eps=1e-8,
        prototype_repulsion_num_points=16384,
        prototype_repulsion_detach_features=False,
        prototype_repulsion_corr_margin=0.0,
        prototype_repulsion_heads="mask",
        mask_mode="grid",
        island_size_start=None,
        island_size_base=None,
        island_size_final=None,
        island_gap_start=None,
        island_gap_base=None,
        island_gap_final=None,
        island_warmup_ratio=None,
        island_warmup_iters=None,
        target_head="ema",
        cluster_head_mlp=False,
        cluster_target_temp=0.06,
        cluster_pred_temp=0.12,
        cluster_loss_weight=1.0,
        cluster_head_lr_scale=0.5,
    ):
        super(Sonata, self).__init__()
        # DOS ablation flags (2026-10-31, PI; arXiv 2512.11465). Defaults reproduce Sonata.
        #   student_input: "masked_tokens" = masked points stay in the student input as mask
        #     tokens with jittered coordinates (Sonata); "visible" = masked points are removed
        #     from the student input, so supervision covers observable points only.
        #   target_mode: "assignment" = Sinkhorn over prototypes per point + cross-entropy over
        #     prototypes (Sonata); "softmap" = DOS: per prototype a distribution over the points
        #     of each cloud (softmax over points at teacher_temp, Zipf-Sinkhorn on that matrix),
        #     per-prototype cross-entropy over points, averaged over prototypes and clouds.
        assert student_input in ("masked_tokens", "visible"), student_input
        assert target_mode in ("assignment", "softmap"), target_mode
        self.student_input = student_input
        self.target_mode = target_mode
        self.softmap_num_iter = softmap_num_iter
        # Gram anchoring (2026-11-20, PI; DINOv3 arXiv 2508.10104 Sec. 4, Eq. 2). Default 0 = off,
        # code path and checkpoint keys unchanged. gram_loss_weight > 0 adds, on the global views of
        # the mask branch, the squared Frobenius distance between the within-cloud Gram matrices of
        # the student's and a "Gram teacher's" L2-normalised pre-head point features (the up-cast
        # backbone features that the heads and the linear probe read), divided by the number of
        # point pairs of the cloud and averaged over clouds (see gram_anchor_loss). The Gram
        # teacher is a copy of the EMA teacher backbone taken when the term first runs (optimizer
        # step >= gram_start_iter; a branch resumed from a checkpoint copies the loaded teacher)
        # and, if gram_teacher_refresh_iters is set, replaced by the current EMA teacher every that
        # many optimizer steps (DINOv3: every 10k of 1M); None = frozen anchor. The copy is NOT a
        # registered submodule (held in a list), so state_dict/DDP are untouched and a run resumed
        # mid-branch re-copies the current teacher. Training only: eval-mode forwards (held-out
        # loss scripts) never add the term, so held-out losses stay comparable.
        assert gram_loss_weight >= 0, gram_loss_weight
        if gram_loss_weight > 0:
            assert mask_loss_weight > 0, "Gram anchoring rides on the mask branch (mask_loss_weight > 0)"
        self.gram_loss_weight = float(gram_loss_weight)
        self.gram_teacher_refresh_iters = (
            int(gram_teacher_refresh_iters) if gram_teacher_refresh_iters else None
        )
        self.gram_start_iter = int(gram_start_iter)
        # gram_teacher_weight (2026-11-20, PI): path of a checkpoint whose EMA teacher backbone becomes the
        # Gram teacher instead of the teacher loaded with the branch -- the DINOv3 refinement recipe (Sec. 4.2:
        # resume a LATE, degraded model and anchor its features to an EARLY teacher's Gram structure).
        # None (default) = copy of the teacher at the first anchored step, as above.
        self.gram_teacher_weight = gram_teacher_weight
        # KoLeo regulariser (2026-11-20, PI; DINOv2 Sec. 4, Sablayrolles et al. 2019): koleo_loss_weight > 0 adds, on the
        # student's pre-head up-cast features of the (masked) global views, -mean_i log(min_{j != i} ||x_i - x_j|| + eps)
        # over a random sample of koleo_num_points points per cloud (x L2-normalised), i.e. the Kozachenko-Leonenko
        # differential-entropy estimate of the feature distribution on the sphere, which pushes each feature away from
        # its nearest feature neighbour. koleo_exclude_radius > 0 (coord units, as mask_size) excludes spatial neighbours
        # within that radius from the search, so the term spreads features of DISTINCT regions and never fights the
        # local smoothness of the up-cast (points of one ~1 cm up-cast cell share a feature: use a radius > cell size).
        # Default 0 = byte-identical Sonata path; no checkpoint keys.
        assert koleo_loss_weight >= 0, koleo_loss_weight
        self.koleo_loss_weight = float(koleo_loss_weight)
        self.koleo_num_points = int(koleo_num_points)
        self.koleo_exclude_radius = float(koleo_exclude_radius)
        self.koleo_eps = float(koleo_eps)
        # koleo_scope: "cloud" = nearest neighbour searched within each cloud's sample (within-event spreading);
        # "batch" = the per-cloud samples are pooled and the nearest neighbour is searched over the whole (local) batch,
        # as DINOv2 does over the images of a batch (dataset-level spreading: features of different events must not
        # share directions). The spatial exclusion applies within a cloud in both scopes.
        assert koleo_scope in ("cloud", "batch"), koleo_scope
        self.koleo_scope = koleo_scope
        # Mixed target (2026-11-20, PI): in softmap mode, add assignment_mix_weight x the per-POINT assignment loss
        # (uniform-prior Sinkhorn target over prototypes at teacher_temp, CE against the student's per-point softmax at
        # student_temp, mean per cloud, mean over clouds = the "assignment" target_mode's loss) to every term's soft-map
        # loss. Motivation: the soft-map target normalises each prototype over points and leaves the per-point
        # distribution unconstrained (H(q) ~5.5 nats, argmax hubness, dead prototypes along the DOS C run), while the
        # per-point Sinkhorn target keeps the per-point codes sharp (H(q) 3.7 nats, effP(argmax) ~3,700 stable). Default 0
        # = byte-identical soft-map path; no effect in assignment mode; no checkpoint keys. Logged per term as
        # <term>_softmap_loss / <term>_assign_loss (the <term>_loss entry stays the total that enters the objective).
        assert assignment_mix_weight >= 0, assignment_mix_weight
        self.assignment_mix_weight = float(assignment_mix_weight)
        # assignment_mix_prior (2026-11-21, PI): the prototype marginal of the mixed-in assignment term's Sinkhorn target.
        # "uniform" = 1/K per prototype (the 2026-11-20 branches: capacity moved to muon/ghost, led halved); "zipf" = the
        # model's Zipf prototype_prior (requires sinkhorn_prior="zipf"), so a few heavy prototypes can absorb the dominant
        # point types and the tail keeps prototypes for the rare ones. Default "uniform" = unchanged behaviour.
        assert assignment_mix_prior in ("uniform", "zipf"), assignment_mix_prior
        self.assignment_mix_prior = assignment_mix_prior
        # Prototype repulsion (2026-11-21, PI): a term that keeps the STUDENT prototype directions apart. Diagnosis: along
        # the DOS C run the prototype vectors duplicate (distinct directions at cos > 0.99: 4,096 -> 932 at epoch 15 ->
        # 246 at epoch 36; prototype_merge_scan.py) while teacher/student stay aligned by index (cos 0.9995). The soft-map
        # target S~(i,k) is a diagonal rescaling of exp(cos/tau) column-normalised, so two identical prototypes have
        # identical targets and nothing in the objective separates them (the uniform-marginal assignment loss does, by
        # equipartition). "koleo": -mean_k log(min_{j!=k} ||q_k - q_j|| + eps) on the unit prototype rows (DINOv2's KoLeo
        # applied to the prototype matrix instead of features); "hinge": mean_k sum_{j!=k} relu(cos(q_k, q_j) - margin)^2
        # (acts on near-duplicates only). Applied to every student head (mask / unmask), averaged, weight x loss added to
        # the objective, logged as proto_repulsion_loss; the teacher follows by EMA. Default 0 = byte-identical path.
        assert prototype_repulsion_weight >= 0, prototype_repulsion_weight
        # "decorr" (2026-11-21, PI: Barlow-Twins-type): the K columns of the STUDENT mask-head similarity (n points x K) are
        # z-scored over a random subsample of the batch's points, C = Z^T Z / n (K x K correlation), loss = mean_k sum_{j!=k}
        # C_kj^2. Two prototypes pay for firing on the same points (usage-side duplication, the degeneracy the checkpoints
        # show), a prototype that fires on nothing earns nothing. KoLeo on the prototype vectors (pk13w01) spread the
        # directions but moved them off the feature manifold (effP fell). prototype_repulsion_detach_features=True
        # recomputes the similarity from detached up-cast features (head MLP under no_grad) so only the prototype
        # matrix is pushed (head-only intervention); False = gradient to features and prototypes (Barlow Twins proper).
        assert prototype_repulsion in ("koleo", "hinge", "decorr"), prototype_repulsion
        self.prototype_repulsion_num_points = int(prototype_repulsion_num_points)
        self.prototype_repulsion_detach_features = bool(prototype_repulsion_detach_features)
        # prototype_repulsion_corr_margin (2026-11-21): 0 = plain Barlow-Twins sum of squared correlations, which on the
        # checkpoints is dominated by the low effective rank of the features (usage rank 9-34 for 4,096 prototypes gives a
        # floor of K/rank - 1 = 180-450 per prototype that no head-only rotation can remove); m > 0 = hinge
        # mean_k sum_{j!=k} relu(|C_kj| - m)^2, which penalises only the near-duplicate pairs (|C| > 0.99 siblings:
        # 12 % of prototypes at DOS epoch 5, 84 % at epoch 13, 98 % at epoch 36; uniform head 24-39 %).
        assert 0.0 <= prototype_repulsion_corr_margin < 1.0, prototype_repulsion_corr_margin
        self.prototype_repulsion_corr_margin = float(prototype_repulsion_corr_margin)
        # prototype_repulsion_heads (2026-11-23, PI): which student heads the "decorr" term acts on. "mask" (default, the
        # 2026-11-21/22 cells) = the mask head only, from its similarities on the masked global views; "both" = also the
        # unmask head, from its similarities on the student's local views (unmask block), each head weighted by
        # prototype_repulsion_weight (summed). Found on the combined C run: the hinged mask head kept 4,096/4,096 distinct
        # prototype directions to epoch 16 while the untouched unmask head merged to 1,264. koleo/hinge always use both heads.
        assert prototype_repulsion_heads in ("mask", "both"), prototype_repulsion_heads
        self.prototype_repulsion_heads = prototype_repulsion_heads
        # Seeded-island mask (2026-11-25, PI: whole-event views with 5 cm islands 10-15 cm apart). mask_mode="island"
        # replaces the cube tiling of generate_mask: the VISIBLE set is the union of spherical islands of diameter
        # island_size around seeds, where the seeds are a Poisson-disk sample of the view's own points with minimum
        # centre separation island_size + island_gap (greedy maximal independent set over one random candidate per
        # cube of a grid of that side, random per-view shift), so the gap between neighbouring islands along the data
        # is >= island_gap (mean along a track ~1.3-1.5x; measured by physics_probes/island_geometry.py). Everything
        # outside an island is masked; mask_size / mask_ratio are not used (the visible fraction is emergent and
        # logged as params/island_visible_frac). island_size and island_gap (coord units, like mask_size) follow the
        # mask_size schedule form: linear from *_start (default = *_base) to *_base over the warm-up (island_warmup_iters
        # steps; else island_warmup_ratio of the run; else the mask_size warm-up), then cosine from *_base to *_final
        # (default = *_base, i.e. constant); a gap *_final above *_base makes the task harder as training progresses.
        # Default "grid" = byte-identical.
        assert mask_mode in ("grid", "island"), mask_mode
        self.mask_mode = mask_mode
        if mask_mode == "island":
            assert island_size_base is not None and island_gap_base is not None, "island mode needs island_size_base and island_gap_base"
            assert island_size_base > 0 and island_gap_base >= 0, (island_size_base, island_gap_base)
        self.island_size_base = island_size_base
        self.island_size_start = island_size_base if island_size_start is None else island_size_start
        self.island_size_final = island_size_base if island_size_final is None else island_size_final
        self.island_gap_base = island_gap_base
        self.island_gap_start = island_gap_base if island_gap_start is None else island_gap_start
        self.island_gap_final = island_gap_base if island_gap_final is None else island_gap_final
        self.island_warmup_ratio = mask_size_warmup_ratio if island_warmup_ratio is None else island_warmup_ratio
        self.island_warmup_iters = island_warmup_iters
        self.island_size = self.island_size_start
        self.island_gap = self.island_gap_start
        self.island_size_scheduler = None
        self.island_gap_scheduler = None
        self.island_stats = None   # (visible fraction, seeds per view) of the last generate_island_mask call (rank-local)
        # CAPI-style DECOUPLED clustering head (2026-11-25, PI; Darcet et al. 2025, arXiv 2502.08769 Sec. 3.1).
        # target_head="ema" (default, byte-identical, same checkpoint keys): the student targets come from the EMA teacher
        # heads (teacher.mask_head / teacher.unmask_head). "cluster": a top-level module self.cluster_head (not under
        # student/teacher, so the EMA update never touches it) maps the DETACHED teacher up-cast features (L2-normalised,
        # then unit-norm prototypes; a linear head unless cluster_head_mlp) to logits l. It is trained once per forward by
        # its own loss on ALL teacher up-cast points of the global views (CAPI Eqs. 2-5):
        #   q = SK(l, cluster_target_temp) (uniform prior, no grad; CAPI tau' = 0.06)
        #   L_cluster = mean_i -sum_k q_ik log softmax(l_i / cluster_pred_temp)_k   (CAPI tau = 0.12; the paper sums over
        #   tokens, here a mean so cluster_loss_weight 1.0 is on the scale of the student terms)
        # and added to the loss (training mode only, so the held-out / analysis losses stay the student terms) with
        # cluster_loss_weight. The student targets of every term (mask, roll_mask, unmask) are then the existing
        # sinkhorn_knopp(l[match], teacher_temp, prior) on the DETACHED cluster logits instead of the teacher-head
        # similarities; the student heads are unchanged (pure predictors), the teacher heads are unused but kept in the
        # state dict. The head's gradient never reaches the backbone (features detached; the teacher is an EMA anyway)
        # and the student terms never reach the head (detached logits). cluster_head_lr_scale is a per-parameter lr
        # multiplier (p.mup_lr_mult, split into its own optimizer group by build_optimizer; CAPI trains the clustering at
        # half the backbone rate). Differences from CAPI noted in the plan log: unit-norm prototype rows (Sonata's head
        # convention; CAPI states only input normalisation), per-term SK of the student targets at teacher_temp
        # (CAPI reuses the SK assignments of the clustering loss), no positional SK (no fixed token positions), and one
        # AdamW with a param group instead of a second optimizer. target_mode="softmap" is not implemented here.
        assert target_head in ("ema", "cluster"), target_head
        if target_head == "cluster" and target_mode == "softmap":
            raise NotImplementedError("target_head='cluster' with target_mode='softmap'")
        self.target_head = target_head
        self.cluster_head_mlp = bool(cluster_head_mlp)
        self.cluster_target_temp = float(cluster_target_temp)
        self.cluster_pred_temp = float(cluster_pred_temp)
        self.cluster_loss_weight = float(cluster_loss_weight)
        self.cluster_head_lr_scale = float(cluster_head_lr_scale)
        self._cluster_stats = {}   # per-term target statistics of the last forward (rank-local), logged in before_step
        self.prototype_repulsion_weight = float(prototype_repulsion_weight)
        self.prototype_repulsion = prototype_repulsion
        self.prototype_repulsion_margin = float(prototype_repulsion_margin)
        self.prototype_repulsion_eps = float(prototype_repulsion_eps)
        self._gram_teacher_holder = []
        # Prototype marginal of the Sinkhorn-Knopp target (2026-10-31, PI: DOS /
        # Zipf-Sinkhorn test, arXiv 2512.11465). "uniform" = Sonata's equipartition
        # (every prototype gets 1/K of the batch; code path unchanged). "zipf" =
        # prototype k gets pi_k ~ 1/(k+1)^alpha (fixed by index, normalised to 1),
        # so a few heavy prototypes may absorb the dominant point types. Buffer is
        # non-persistent: checkpoints keep the same keys in both modes.
        assert sinkhorn_prior in ("uniform", "zipf"), sinkhorn_prior
        self.sinkhorn_prior = sinkhorn_prior
        self.zipf_alpha = zipf_alpha
        if sinkhorn_prior == "zipf":
            w = torch.arange(1, head_num_prototypes + 1, dtype=torch.float64).pow(-zipf_alpha)
            self.register_buffer("prototype_prior", (w / w.sum()).float().view(-1, 1), persistent=False)
        else:
            self.prototype_prior = None
        self.mup_enabled = mup_enabled
        self.mup_base_width = mup_base_width
        # Relative muP (2026-10-12, P5E muP check): dict(base_enc_channels=...,
        # base_enc_num_head=..., base_std=0.02). The base model is the SP model
        # at those widths (the P5E S cells), so hyperparameters tuned there
        # transfer: hidden/output matrices get lr x 1/m_in and init std x
        # 1/sqrt(m_in) (hidden) or 1/m_in (output), vectors and input layers
        # are unchanged, attention uses backbone.mup_base_head_dim. At the
        # base width every multiplier is 1 and the model is the SP model.
        self.mup_rel = mup_rel
        self.mask_loss_weight = mask_loss_weight
        self.roll_mask_loss_weight = roll_mask_loss_weight
        self.unmask_loss_weight = unmask_loss_weight

        self.num_global_view = num_global_view
        self.num_local_view = num_local_view

        # masking and scheduler
        self.mask_size = mask_size_start
        self.mask_size_start = mask_size_start
        self.mask_size_base = mask_size_base
        self.mask_size_warmup_ratio = mask_size_warmup_ratio
        self.mask_size_scheduler = None

        self.mask_ratio = mask_ratio_start
        self.mask_ratio_start = mask_ratio_start
        self.mask_ratio_base = mask_ratio_base
        self.mask_ratio_warmup_ratio = mask_ratio_warmup_ratio
        self.mask_ratio_scheduler = None

        self.mask_jitter = mask_jitter

        # temperature and scheduler
        self.teacher_temp = teacher_temp_start
        self.teacher_temp_start = teacher_temp_start
        self.teacher_temp_base = teacher_temp_base
        self.teacher_temp_warmup_ratio = teacher_temp_warmup_ratio
        self.teacher_temp_scheduler = None
        self.student_temp = student_temp
        # Early-training stabilisers for sharp temperature pairs (2026-11-08, PI). Defaults = original code path.
        #   student_temp_start: if set, the student temperature warms up linearly from this value to
        #     student_temp over student_temp_warmup_ratio (default: teacher_temp_warmup_ratio) of the run, so a
        #     sharp student does not start 'confidently wrong' (step-1 loss = ln K + (0.058 / temp)^2 / 2 at a
        #     random init) and de-peak into the uniform fixed point. With both temperatures ramped linearly
        #     over the same window the teacher/student ratio is constant.
        #   freeze_prototypes_iters: zero the gradient of the student heads' prototype direction vectors for
        #     the first N steps (SwAV freeze_prototypes_niters): the random prototype matrix keeps its full
        #     spectrum, so the student cannot park a common feature in a null direction and must learn.
        self.student_temp_base = student_temp
        self.student_temp_start = student_temp_start
        self.student_temp_warmup_ratio = student_temp_warmup_ratio
        # WSD schedule support (2026-11-10, default None = unchanged behaviour):
        #   schedule_warmup_iters: absolute warm-up length in steps for mask_size / mask_ratio /
        #     teacher_temp / student_temp (overrides the *_warmup_ratio fractions of the run);
        #   momentum_cooldown_iters: teacher momentum stays at momentum_base until
        #     total_steps - momentum_cooldown_iters, then cosine to momentum_final.
        self.schedule_warmup_iters = schedule_warmup_iters
        self.momentum_cooldown_iters = momentum_cooldown_iters
        #   momentum_cooldown_start (2026-11-15, WSD cooldown branches): absolute step at which the
        #     momentum cooldown starts; default None = total_steps - momentum_cooldown_iters
        #     (byte-identical). The cosine then ends at start + cooldown_iters (momentum_final after).
        self.momentum_cooldown_start = momentum_cooldown_start
        self.student_temp_scheduler = None
        self.freeze_prototypes_iters = freeze_prototypes_iters
        self._prototypes_frozen = False
        if student_temp_start is not None:
            self.student_temp = student_temp_start

        # momentum and scheduler
        self.momentum = momentum_base
        self.momentum_base = momentum_base
        self.momentum_final = momentum_final
        self.momentum_scheduler = None

        # dynamic matching
        self.match_max_k = match_max_k
        self.match_max_r = match_max_r

        # up cast level
        self.up_cast_level = up_cast_level

        # one of unmask, mask, roll mask loss enable
        assert unmask_loss_weight + mask_loss_weight + roll_mask_loss_weight > 0
        # roll mask loss need more than one global view
        assert num_global_view > 1 or roll_mask_loss_weight == 0
        # current roll mask only support two global views
        assert num_global_view == 1 or num_global_view == 2

        student_model_dict = dict()
        teacher_model_dict = dict()
        if teacher_custom is None:
            teacher_custom = {}
        backbone_cfg_orig = copy.deepcopy(backbone)
        student_backbone = build_model(backbone)
        # turn off parameters like drop path for teacher model
        backbone.update(teacher_custom)

        teacher_backbone = build_model(backbone)
        student_model_dict["backbone"] = student_backbone
        teacher_model_dict["backbone"] = teacher_backbone

        head = partial(
            OnlineCluster,
            in_channels=head_in_channels,
            hidden_channels=head_hidden_channels,
            embed_channels=head_embed_channels,
            num_prototypes=head_num_prototypes,
            mup_enabled=mup_enabled,
        )
        if self.mask_loss_weight > 0 or self.roll_mask_loss_weight > 0:
            student_model_dict["mask_head"] = head()
            teacher_model_dict["mask_head"] = head()
        if self.unmask_loss_weight > 0:
            student_model_dict["unmask_head"] = head()
            teacher_model_dict["unmask_head"] = head()

        self.student = nn.ModuleDict(student_model_dict)
        self.teacher = nn.ModuleDict(teacher_model_dict)
        if mup_rel is not None:
            # Base shapes from the SP base-width student (built on CPU and
            # discarded); applied BEFORE the teacher copies the student.
            from pointcept.utils.mup import apply_relative_mup, base_shapes_of
            base_backbone = copy.deepcopy(backbone_cfg_orig)
            base_backbone["enc_channels"] = tuple(mup_rel["base_enc_channels"])
            base_backbone["enc_num_head"] = tuple(mup_rel["base_enc_num_head"])
            base_student = dict(backbone=build_model(base_backbone))
            base_head = partial(
                OnlineCluster,
                in_channels=sum(mup_rel["base_enc_channels"][up_cast_level:]),
                hidden_channels=head_hidden_channels,
                embed_channels=head_embed_channels,
                num_prototypes=head_num_prototypes,
                mup_enabled=mup_enabled,
            )
            for k in self.student.keys():
                if k != "backbone":
                    base_student[k] = base_head()
            base_shapes = base_shapes_of(nn.ModuleDict(base_student))
            del base_student
            self.mup_summary = apply_relative_mup(
                self.student, base_shapes, base_std=mup_rel.get("base_std", 0.02))
        for k, v in self.student.items():
            self.teacher[k].load_state_dict(self.student[k].state_dict())
        for p in self.teacher.parameters():
            p.requires_grad = False
        if self.target_head == "cluster":
            self.cluster_head = OnlineCluster(
                in_channels=head_in_channels,
                hidden_channels=head_hidden_channels,
                embed_channels=head_embed_channels if self.cluster_head_mlp else head_in_channels,
                num_prototypes=head_num_prototypes,
                mup_enabled=mup_enabled,
                use_mlp=self.cluster_head_mlp,
            )
            if self.cluster_head_lr_scale != 1.0:
                for p in self.cluster_head.parameters():
                    p.mup_lr_mult = self.cluster_head_lr_scale

    def _warmup_iters(self, total_steps, ratio):
        if self.schedule_warmup_iters is not None:
            return int(self.schedule_warmup_iters)
        return int(total_steps * ratio)

    def before_train(self):
        # make ModelHook after CheckPointLoader
        total_steps = self.trainer.cfg.scheduler.total_steps
        # Mid-epoch resume: CheckpointLoader sets trainer.start_iter to the
        # next iter to run within start_epoch. Without this, the four model
        # schedulers (mask_size, mask_ratio, teacher_temp, momentum) rewind
        # to the previous epoch boundary on resume, producing a visible loss
        # discontinuity if the resume happens during warmup.
        curr_step = (
            self.trainer.start_epoch * len(self.trainer.train_loader)
            + getattr(self.trainer, "start_iter", 0)
        )
        # Gradient accumulation (2026-11-13, steps-vs-images study): the four model schedulers
        # and the EMA teacher update tick once per OPTIMIZER step (= gradient_accumulation_steps
        # micro-batches; total_steps above is already in optimizer steps), so start_iter, which
        # counts micro-batches, is converted here. IterCheckpointSaver only saves at accumulation
        # boundaries, so the division is exact on resume. Default 1 -> byte-identical.
        curr_step //= self._grad_accum_steps()
        # mask size scheduler
        self.mask_size_scheduler = CosineScheduler(
            start_value=self.mask_size_start,
            base_value=self.mask_size_base,
            final_value=self.mask_size_base,
            warmup_iters=self._warmup_iters(total_steps, self.mask_size_warmup_ratio),
            total_iters=total_steps,
        )
        self.mask_size_scheduler.iter = curr_step

        # mask ratio scheduler
        self.mask_ratio_scheduler = CosineScheduler(
            start_value=self.mask_ratio_start,
            base_value=self.mask_ratio_base,
            final_value=self.mask_ratio_base,
            warmup_iters=self._warmup_iters(total_steps, self.mask_ratio_warmup_ratio),
            total_iters=total_steps,
        )
        self.mask_ratio_scheduler.iter = curr_step

        # island size / gap schedulers (mask_mode="island" only; see __init__)
        if self.mask_mode == "island":
            island_warmup = (int(self.island_warmup_iters) if self.island_warmup_iters is not None
                             else self._warmup_iters(total_steps, self.island_warmup_ratio))
            self.island_size_scheduler = CosineScheduler(
                start_value=self.island_size_start,
                base_value=self.island_size_base,
                final_value=self.island_size_final,
                warmup_iters=island_warmup,
                total_iters=total_steps,
            )
            self.island_size_scheduler.iter = curr_step
            self.island_gap_scheduler = CosineScheduler(
                start_value=self.island_gap_start,
                base_value=self.island_gap_base,
                final_value=self.island_gap_final,
                warmup_iters=island_warmup,
                total_iters=total_steps,
            )
            self.island_gap_scheduler.iter = curr_step

        # teacher temperature scheduler
        self.teacher_temp_scheduler = CosineScheduler(
            start_value=self.teacher_temp_start,
            base_value=self.teacher_temp_base,
            final_value=self.teacher_temp_base,
            warmup_iters=self._warmup_iters(total_steps, self.teacher_temp_warmup_ratio),
            total_iters=total_steps,
        )
        self.teacher_temp_scheduler.iter = curr_step

        # student temperature scheduler (only when a warm-up start is configured)
        if self.student_temp_start is not None:
            ratio = self.student_temp_warmup_ratio
            if ratio is None:
                ratio = self.teacher_temp_warmup_ratio
            self.student_temp_scheduler = CosineScheduler(
                start_value=self.student_temp_start,
                base_value=self.student_temp_base,
                final_value=self.student_temp_base,
                warmup_iters=self._warmup_iters(total_steps, ratio),
                total_iters=total_steps,
            )
            self.student_temp_scheduler.iter = curr_step

        # prototype freeze: gradient hooks on the student heads' prototype direction vectors
        if self.freeze_prototypes_iters > 0:
            self._prototypes_frozen = curr_step < self.freeze_prototypes_iters
            for head in (getattr(self.student, "mask_head", None), getattr(self.student, "unmask_head", None)):
                if head is None:
                    continue
                proto = head.prototype
                if hasattr(proto, "parametrizations"):
                    v = proto.parametrizations.weight.original1
                else:
                    v = proto.weight_v
                v.register_hook(self._prototype_grad_hook)

        # momentum scheduler
        if self.momentum_cooldown_iters is None:
            self.momentum_scheduler = CosineScheduler(
                base_value=self.momentum_base,
                final_value=self.momentum_final,
                total_iters=total_steps,
            )
        else:
            # constant momentum_base (a linspace base->base) for total - cooldown steps, then cosine to final
            if self.momentum_cooldown_start is None:
                mom_start, mom_total = total_steps - int(self.momentum_cooldown_iters), total_steps
            else:
                mom_start = int(self.momentum_cooldown_start)
                mom_total = mom_start + int(self.momentum_cooldown_iters)
            self.momentum_scheduler = CosineScheduler(
                base_value=self.momentum_base,
                final_value=self.momentum_final,
                total_iters=mom_total,
                start_value=self.momentum_base,
                warmup_iters=mom_start,
            )
        self.momentum_scheduler.iter = curr_step

    def _grad_accum_steps(self):
        return int(getattr(self.trainer.cfg, "gradient_accumulation_steps", 1) or 1)

    def _at_accumulation_boundary(self):
        """True when the trainer is between optimizer steps: in before_step this is the first
        micro-batch of an accumulation window, in after_step the window has just closed (the
        trainer resets the counter after optimizer.step(), and after a NaN-skipped batch).
        With gradient_accumulation_steps=1 the counter is always 0 -> every call passes."""
        return getattr(self.trainer, "_gradient_accumulation_counter", 0) == 0

    def before_step(self):
        # Schedulers advance once per optimizer step, not per micro-batch (see _grad_accum_steps).
        if not self._at_accumulation_boundary():
            return
        # update parameters from schedulers
        self.mask_size = self.mask_size_scheduler.step()
        self.mask_ratio = self.mask_ratio_scheduler.step()
        if self.mask_mode == "island":
            self.island_size = self.island_size_scheduler.step()
            self.island_gap = self.island_gap_scheduler.step()
        self.teacher_temp = self.teacher_temp_scheduler.step()
        if self.student_temp_scheduler is not None:
            self.student_temp = self.student_temp_scheduler.step()
        if self.freeze_prototypes_iters > 0:
            # scheduler.iter is the index of the NEXT step after step(); the current step is iter - 1
            self._prototypes_frozen = (self.teacher_temp_scheduler.iter - 1) < self.freeze_prototypes_iters
        self.momentum = self.momentum_scheduler.step()

        if self.trainer.writer is not None:
            self.trainer.writer.add_scalar(
                "params/mask_size",
                self.mask_size,
                self.mask_size_scheduler.iter,
            )
            self.trainer.writer.add_scalar(
                "params/mask_ratio",
                self.mask_ratio,
                self.mask_ratio_scheduler.iter,
            )
            self.trainer.writer.add_scalar(
                "params/teacher_temp",
                self.teacher_temp,
                self.teacher_temp_scheduler.iter,
            )
            if self.mask_mode == "island":
                it = self.island_gap_scheduler.iter
                self.trainer.writer.add_scalar("params/island_size", self.island_size, it)
                self.trainer.writer.add_scalar("params/island_gap", self.island_gap, it)
                if self.island_stats is not None:
                    vis, nseed = self.island_stats
                    self.trainer.writer.add_scalar("params/island_visible_frac", float(vis), it)
                    self.trainer.writer.add_scalar("params/island_seeds_per_view", float(nseed), it)
            if self.target_head == "cluster" and self._cluster_stats:
                # student-target statistics of the last forward (H(q), effective prototypes, argmax agreement) per term
                it = self.teacher_temp_scheduler.iter
                for term, st in self._cluster_stats.items():
                    for k, v in st.items():
                        self.trainer.writer.add_scalar(f"cluster/{term}_{k}", float(v), it)
            self.trainer.writer.add_scalar(
                "params/momentum",
                self.momentum,
                self.momentum_scheduler.iter,
            )
            if self.student_temp_scheduler is not None:
                self.trainer.writer.add_scalar(
                    "params/student_temp",
                    self.student_temp,
                    self.student_temp_scheduler.iter,
                )
            if self.freeze_prototypes_iters > 0:
                self.trainer.writer.add_scalar(
                    "params/prototypes_frozen",
                    float(self._prototypes_frozen),
                    self.teacher_temp_scheduler.iter,
                )

    def _prototype_grad_hook(self, grad):
        # zero the prototype-direction gradient while frozen (AdamW: zero grad + zero moments = no update;
        # weight decay only rescales the direction vector, which weight_norm ignores)
        if self._prototypes_frozen:
            return torch.zeros_like(grad)
        return grad

    def after_step(self):
        # EMA update once per optimizer step: between micro-batches the student is unchanged, so
        # updating here would silently raise the effective momentum to m**gradient_accumulation_steps.
        if not self._at_accumulation_boundary():
            return
        # EMA update teacher
        with torch.no_grad():
            m = self.momentum
            student_param_list = list(self.student.parameters())
            teacher_param_list = list(self.teacher.parameters())
            torch._foreach_mul_(teacher_param_list, m)
            torch._foreach_add_(teacher_param_list, student_param_list, alpha=1 - m)
        self._gram_teacher_maybe_refresh()

    # ---- Gram anchoring (2026-11-20) ----
    def _gram_active(self):
        if self.gram_loss_weight <= 0 or not self.training:
            return False
        sched = getattr(self, "momentum_scheduler", None)
        if sched is None:  # before_train not run (analysis scripts): never anchor
            return False
        return (sched.iter - 1) >= self.gram_start_iter

    @staticmethod
    def gram_teacher_state_dict(path):
        # the EMA teacher backbone of a Sonata checkpoint (keys 'module.teacher.backbone.*' or 'teacher.backbone.*')
        ck = torch.load(path, map_location="cpu", weights_only=False)
        sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
        prefix = "teacher.backbone."
        out = {}
        for k, v in sd.items():
            if k.startswith("module."):
                k = k[len("module."):]
            if k.startswith(prefix):
                out[k[len(prefix):]] = v
        if not out:
            raise RuntimeError(f"no '{prefix}*' keys in {path}")
        return out

    def _gram_teacher(self):
        if not self._gram_teacher_holder:
            gt = copy.deepcopy(self.teacher.backbone)
            if self.gram_teacher_weight:
                gt.load_state_dict(self.gram_teacher_state_dict(self.gram_teacher_weight), strict=True)
            for p in gt.parameters():
                p.requires_grad_(False)
            self._gram_teacher_holder.append(gt)
        return self._gram_teacher_holder[0]

    def _gram_teacher_maybe_refresh(self):
        # called in after_step (optimizer-step boundary) AFTER the EMA update: replace the anchor by the
        # current EMA teacher every gram_teacher_refresh_iters steps counted from gram_start_iter.
        if self.gram_loss_weight <= 0 or self.gram_teacher_refresh_iters is None:
            return
        if not self._gram_teacher_holder:
            return
        step = self.momentum_scheduler.iter - 1  # the optimizer step just taken
        since = step - self.gram_start_iter
        if since > 0 and since % self.gram_teacher_refresh_iters == 0:
            with torch.no_grad():
                self._gram_teacher_holder[0].load_state_dict(self.teacher.backbone.state_dict())

    @staticmethod
    def gram_anchor_loss(feat_s, feat_g, seg):
        """DINOv3 Gram anchoring (Eq. 2) per cloud: || X_S X_Sᵀ - X_G X_Gᵀ ||²_F / n², X = (n, d)
        L2-normalised point features of the student (S) and the Gram teacher (G) at matched points,
        averaged over clouds. Uses the d x d identity
            ||X Xᵀ - Y Yᵀ||²_F = ||XᵀX||²_F + ||YᵀY||²_F - 2 ||XᵀY||²_F
        so no n x n matrix is formed (linear in n, quadratic in d). feat_s, feat_g: (n, d) rows
        matched 1:1; seg: (n,) sorted cloud index. Computed in fp32 (norms in fp64) outside autocast."""
        with torch.autocast(device_type="cuda", enabled=False):
            xs = F.normalize(feat_s.float(), dim=-1)
            xg = F.normalize(feat_g.float(), dim=-1)
            counts = torch.bincount(seg).tolist()
            losses = []
            for a, b in zip(xs.split(counts), xg.split(counts)):
                n = a.shape[0]
                if n == 0:
                    continue
                aa = a.t() @ a
                bb = b.t() @ b
                ab = a.t() @ b
                losses.append(
                    (aa.double().pow(2).sum() + bb.double().pow(2).sum() - 2.0 * ab.double().pow(2).sum())
                    / float(n * n)
                )
            return torch.stack(losses).mean().float()

    @staticmethod
    def zipf_sinkhorn_softmap(sim, seg, temp, prior=None, num_iter=3):
        """DOS observable softmap target (arXiv 2512.11465, Alg. 1). sim: (n, K) teacher
        prototype similarities of matched points; seg: (n,) sorted cloud (view) index.
        Per prototype k, a distribution over the points of each cloud: softmax over points
        at `temp`, then num_iter rounds of row normalisation (per point, over prototypes)
        and column rescaling to the prototype prior (uniform 1/K or Zipf) within each cloud,
        and a final column normalisation. Columns of the result sum to 1 per cloud."""
        f = torch_scatter.scatter_softmax(sim.float() / temp, seg, dim=0)
        k = f.shape[1]
        w = prior.view(1, -1).to(f.dtype) if prior is not None else f.new_full((1, k), 1.0 / k)
        n_seg = int(seg.max()) + 1
        for _ in range(num_iter):
            f = f / f.sum(dim=1, keepdim=True).clamp_min(1e-12)
            col = torch_scatter.scatter_sum(f, seg, dim=0, dim_size=n_seg)
            f = f * (w / col.clamp_min(1e-12))[seg]
        col = torch_scatter.scatter_sum(f, seg, dim=0, dim_size=n_seg)
        return f / col.clamp_min(1e-12)[seg]

    def softmap_loss(self, pred_sim, teacher_sim, seg):
        """DOS loss for one term: -(1/K) sum_k sum_i S_T(i,k) log S_S(i,k) per cloud, mean
        over clouds; the student softmap is a log-softmax over the points of each cloud at
        student_temp. Kept as a per-point vector before the cloud reduction (analysis hooks)."""
        with torch.no_grad():
            target = self.zipf_sinkhorn_softmap(
                teacher_sim, seg, self.teacher_temp, self.prototype_prior, self.softmap_num_iter
            )
        log_pred = torch_scatter.scatter_log_softmax(
            pred_sim.float() / self.student_temp, seg, dim=0
        ).clamp(min=-100)
        point_loss = -torch.sum(target * log_pred, dim=-1) / pred_sim.shape[-1]
        return torch_scatter.segment_coo(point_loss, index=seg, reduce="sum").mean()

    @staticmethod
    def prototype_repulsion_loss(weight, mode="koleo", margin=0.9, eps=1e-8):
        """weight: (K, d) prototype matrix (the weight-normed Linear's effective weight, so gradients reach its direction
        parameter). Rows are L2-normalised; K x K cosine matrix in fp32 (4,096^2 = 64 MB)."""
        with torch.autocast(device_type="cuda", enabled=False):
            q = F.normalize(weight.float(), dim=1)
            c = q @ q.t()
            eye = torch.eye(c.shape[0], dtype=torch.bool, device=c.device)
            if mode == "koleo":
                d = torch.sqrt((2.0 - 2.0 * c).clamp(min=1e-12))
                dmin = d.masked_fill(eye, float("inf")).min(dim=1).values
                return -torch.log(dmin + eps).mean()
            pen = F.relu(c.masked_fill(eye, -1.0) - margin) ** 2
            return pen.sum(dim=1).mean()

    @staticmethod
    def prototype_decorrelation_loss(pred_sim, num_points=16384, eps=1e-6, return_corr=False, margin=0.0):
        """Barlow-Twins-type decorrelation along the prototype axis. pred_sim: (n, K) student prototype similarities of
        the points of a batch; up to num_points random rows; each column z-scored over those points; C = Z^T Z / n;
        loss = mean over k of sum_{j != k} C_kj^2 (the finite-sample floor is ~(K-1)/n). fp32 outside autocast."""
        with torch.autocast(device_type="cuda", enabled=False):
            x = pred_sim.float()
            n = x.shape[0]
            if n > num_points:
                x = x[torch.randperm(n, device=x.device)[:num_points]]
            z = (x - x.mean(dim=0, keepdim=True)) / (x.std(dim=0, unbiased=False, keepdim=True) + eps)
            c = z.t() @ z / z.shape[0]
            off = c - torch.diag_embed(torch.diagonal(c))
            if margin > 0:
                off = F.relu(off.abs() - margin)   # hinge: only near-duplicate pairs (|C| > margin) are penalised
            loss = (off ** 2).sum() / c.shape[0]
            return (loss, c) if return_corr else loss

    def assignment_loss(self, pred_sim, teacher_sim, seg):
        """Per-point assignment loss of the "assignment" target_mode with a UNIFORM prototype marginal: Sinkhorn target
        over prototypes (teacher_temp) vs the student's per-point log-softmax (student_temp), mean per cloud, mean over
        clouds. pred_sim / teacher_sim: (n, K) matched rows; seg: (n,) cloud index."""
        with torch.no_grad():
            prior = None
            if getattr(self, "assignment_mix_prior", "uniform") == "zipf":
                assert self.prototype_prior is not None, "assignment_mix_prior='zipf' needs sinkhorn_prior='zipf'"
                prior = self.prototype_prior
            target = self.sinkhorn_knopp(teacher_sim, self.teacher_temp, prior=prior)
        point_loss = -torch.sum(
            target * F.log_softmax(pred_sim.float() / self.student_temp, dim=-1).clamp(min=-100), dim=-1
        )
        return torch_scatter.segment_coo(point_loss, index=seg, reduce="mean").mean()

    def mixed_target_loss(self, pred_sim, teacher_sim, seg):
        """Soft-map loss of a term, plus assignment_mix_weight x the per-point assignment loss when that weight is > 0.
        Returns (total, softmap, assign); assign is None when the mix is off (then total is the plain soft-map loss)."""
        softmap = self.softmap_loss(pred_sim, teacher_sim, seg)
        if self.assignment_mix_weight <= 0:
            return softmap, softmap, None
        assign = self.assignment_loss(pred_sim, teacher_sim, seg)
        return softmap + self.assignment_mix_weight * assign, softmap, assign

    @staticmethod
    @torch.no_grad()
    def _target_stats(q, pred_sim):
        """Target statistics of one student term (cluster mode logging): mean per-point entropy H(q), effective
        prototypes exp H(mean_i q_i) of the target marginal, fraction of points whose student argmax = target argmax."""
        q = q.float()
        h_q = -(q * q.clamp_min(1e-12).log()).sum(-1).mean()
        m = q.mean(0)
        eff_p = torch.exp(-(m * m.clamp_min(1e-12).log()).sum())
        agree = (pred_sim.argmax(-1) == q.argmax(-1)).float().mean()
        return dict(H_q=h_q, effP=eff_p, agree=agree)

    @staticmethod
    def sinkhorn_knopp(feat, temp, num_iter=3, prior=None):
        """prior: None = uniform marginal (1/k per prototype, original code path);
        else a (k, 1) tensor of prototype weights summing to 1 (Zipf-Sinkhorn, DOS Alg. 1)."""
        feat = feat.float()
        q = torch.exp(feat / temp).t()
        n = sum(all_gather(q.shape[1]))  # number of samples to assign
        k = q.shape[0]  # number of prototypes

        # make the matrix sums to 1
        sum_q = q.sum()
        if get_world_size() > 1:
            dist.all_reduce(sum_q)
        q = q / sum_q

        for i in range(num_iter):
            # normalize each row: total weight per prototype must be 1/k
            q_row_sum = q.sum(dim=1, keepdim=True)
            if get_world_size() > 1:
                dist.all_reduce(q_row_sum)
            if prior is None:
                q = q / q_row_sum / k
            else:
                q = q / q_row_sum * prior.to(q.dtype)

            # normalize each column: total weight per sample must be 1/n
            q = q / q.sum(dim=0, keepdim=True) / n

        q *= n  # the columns must sum to 1 so that Q is an assignment
        return q.t()

    @staticmethod
    def koleo_loss(feat, coord, seg, num_points=512, exclude_radius=0.0, eps=1e-8, scope="cloud"):
        """KoLeo regulariser per cloud (DINOv2 Sec. 4; Sablayrolles et al. 2019, Kozachenko-Leonenko entropy
        estimator): sample up to num_points points of the cloud, L2-normalise their features x_i, find each point's
        nearest FEATURE neighbour j != i (if exclude_radius > 0, also excluding points within that spatial radius),
        loss = -mean_i log(||x_i - x_j|| + eps). Averaged over clouds. feat: (n, d); coord: (n, 3), same units as
        mask_size; seg: (n,) sorted cloud index. fp32 outside autocast; forms an m x m matrix, m <= num_points per
        cloud (scope "cloud") or m <= num_points x clouds for the pooled search (scope "batch", neighbours in any cloud;
        the spatial exclusion still applies within a cloud only)."""
        with torch.autocast(device_type="cuda", enabled=False):
            counts = torch.bincount(seg).tolist()
            if scope == "batch":
                fs, cs, ss = [], [], []
                for b, (f, c) in enumerate(zip(feat.split(counts), coord.split(counts))):
                    n = f.shape[0]
                    if n == 0:
                        continue
                    if n > num_points:
                        idx = torch.randperm(n, device=f.device)[:num_points]
                        f, c = f[idx], c[idx]
                    fs.append(f); cs.append(c); ss.append(torch.full((f.shape[0],), b, dtype=torch.long, device=f.device))
                if not fs or sum(x.shape[0] for x in fs) < 2:
                    return feat.float().sum() * 0.0
                x = F.normalize(torch.cat(fs).float(), dim=-1); c = torch.cat(cs).float(); sb = torch.cat(ss)
                d = torch.sqrt((2.0 - 2.0 * (x @ x.t())).clamp(min=1e-12))
                excl = torch.eye(x.shape[0], dtype=torch.bool, device=x.device)
                if exclude_radius > 0:
                    excl |= (sb[:, None] == sb[None, :]) & (torch.cdist(c, c) < exclude_radius)
                dmin = d.masked_fill(excl, float("inf")).min(dim=1).values
                ok = torch.isfinite(dmin)
                return -torch.log(dmin[ok] + eps).mean() if ok.any() else feat.float().sum() * 0.0
            losses = []
            for f, c in zip(feat.split(counts), coord.split(counts)):
                n = f.shape[0]
                if n < 2:
                    continue
                if n > num_points:
                    idx = torch.randperm(n, device=f.device)[:num_points]
                    f, c = f[idx], c[idx]
                x = F.normalize(f.float(), dim=-1)
                d = torch.sqrt((2.0 - 2.0 * (x @ x.t())).clamp(min=1e-12))  # chord distance on the sphere
                excl = torch.eye(x.shape[0], dtype=torch.bool, device=x.device)
                if exclude_radius > 0:
                    excl |= torch.cdist(c.float(), c.float()) < exclude_radius
                d = d.masked_fill(excl, float("inf"))
                dmin = d.min(dim=1).values
                ok = torch.isfinite(dmin)
                if ok.any():
                    losses.append(-torch.log(dmin[ok] + eps).mean())
            if not losses:
                return feat.float().sum() * 0.0
            return torch.stack(losses).mean()

    def generate_mask(self, coord, offset):
        if self.mask_mode == "island":
            return self.generate_island_mask(coord, offset)
        batch = offset2batch(offset)
        mask_size = self.mask_size
        mask_ratio = self.mask_ratio

        # Grouping points with grid patch
        min_coord = torch_scatter.segment_coo(coord, batch, reduce="min")
        grid_coord = ((coord - min_coord[batch]) // mask_size).int()
        grid_coord = torch.cat([batch.unsqueeze(-1), grid_coord], dim=-1)
        unique, point_cluster, counts = torch.unique(
            grid_coord, dim=0, sorted=True, return_inverse=True, return_counts=True
        )
        patch_num = unique.shape[0]
        mask_patch_num = int(patch_num * mask_ratio)
        patch_index = torch.randperm(patch_num, device=coord.device)
        mask_patch_index = patch_index[:mask_patch_num]
        point_mask = torch.isin(point_cluster, mask_patch_index)
        return point_mask, point_cluster

    @torch.no_grad()
    def generate_island_mask(self, coord, offset):
        """mask_mode="island" (see __init__). Visible = points within island_size / 2 of their nearest seed; seeds =
        Poisson-disk sample of the view's points with minimum separation s = island_size + island_gap: one random
        candidate per occupied cube of a grid of side s (random per-view shift), then a greedy maximal independent set
        of the candidates closer than s (Luby rounds on random priorities; conflicts live in the 27-cube neighbourhood).
        Returns (point_mask, island id per point) like generate_mask; every view keeps >= 1 seed."""
        d = float(self.island_size)
        s = d + float(self.island_gap)
        n_view = int(offset.shape[0])
        batch = offset2batch(offset)
        dev = coord.device
        min_coord = torch_scatter.segment_coo(coord, batch, reduce="min")
        shift = torch.rand(n_view, 3, device=dev, dtype=coord.dtype) * s
        g = ((coord - min_coord[batch] + shift[batch]) // s).long() + 1   # +1: neighbour cubes at -1 keep keys >= 0
        assert int(g.max()) < (1 << 15) - 1, "island grid too fine for the 15-bit cube key"
        key = (batch.long() << 45) | (g[:, 0] << 30) | (g[:, 1] << 15) | g[:, 2]
        uniq, cube = torch.unique(key, sorted=True, return_inverse=True)   # cubes sorted by (view, cube)
        m = int(uniq.shape[0])
        pri = torch.rand(coord.shape[0], device=dev)
        _, cand = torch_scatter.scatter_max(pri, cube, dim=0, dim_size=m)   # one random point per occupied cube
        cand_coord = coord[cand]
        cand_batch = batch[cand]
        cand_pri = pri[cand]
        # candidate pairs closer than s: search the 26 neighbouring cube keys
        nb = torch.tensor([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)],
                          device=dev, dtype=torch.long)                                                        # (26, 3)
        gn = g[cand].unsqueeze(1) + nb.unsqueeze(0)                                                               # (m, 26, 3)
        nkey = ((cand_batch.long().unsqueeze(1) << 45) | (gn[..., 0] << 30) | (gn[..., 1] << 15) | gn[..., 2]).reshape(-1)
        pos = torch.searchsorted(uniq, nkey).clamp_(max=m - 1)
        found = uniq[pos] == nkey
        src = torch.arange(m, device=dev).repeat_interleave(26)[found]
        dst = pos[found]
        close = (cand_coord[src] - cand_coord[dst]).norm(dim=-1) < s
        src, dst = src[close], dst[close]                      # directed conflict pairs (both directions present)
        undecided = torch.ones(m, dtype=torch.bool, device=dev)
        accepted = torch.zeros(m, dtype=torch.bool, device=dev)
        for _ in range(64):                                     # Luby: expected O(log m) rounds
            if not bool(undecided.any()):
                break
            blocked = torch.full((m,), -1.0, device=dev)       # max priority among undecided conflicting neighbours
            act = undecided[dst] & undecided[src]
            blocked.scatter_reduce_(0, src[act], cand_pri[dst[act]], reduce="amax")
            new = undecided & (cand_pri > blocked)
            accepted |= new
            undecided &= ~new
            rej = torch.zeros(m, dtype=torch.bool, device=dev)
            rej[src[new[dst]]] = True
            undecided &= ~rej
        # every view keeps at least one seed (its highest-priority candidate) should the round cap ever be hit
        n_seed_view = torch.bincount(cand_batch[accepted], minlength=n_view)
        if bool((n_seed_view == 0).any()):
            fill_pri = torch.where(torch.isin(cand_batch, torch.nonzero(n_seed_view == 0).squeeze(-1)), cand_pri, torch.full_like(cand_pri, -1.0))
            _, fill = torch_scatter.scatter_max(fill_pri, cand_batch, dim=0, dim_size=n_view)
            accepted[fill[n_seed_view == 0]] = True
        seed = cand[accepted]                                   # point indices, ordered by view (cube keys are view-major)
        seed_coord = coord[seed].float().contiguous()
        seed_offset = torch.cumsum(torch.bincount(batch[seed], minlength=n_view), 0).int()
        idx, dist = pointops.knn_query(1, seed_coord, seed_offset, coord.float().contiguous(), offset.int())
        visible = dist.squeeze(-1) <= d / 2
        self.island_stats = (visible.float().mean(), seed.shape[0] / max(n_view, 1))
        return ~visible, idx.squeeze(-1).long()

    @torch.no_grad()
    def match_neighbour(
        self,
        view1_coord,
        view1_offset,
        view2_coord,
        view2_offset,
    ):
        index2, distance = pointops.knn_query(
            1,
            view2_coord.float(),
            view2_offset.int(),
            view1_coord.float(),
            view1_offset.int(),
        )
        index1 = torch.arange(
            index2.shape[0], device=index2.device, dtype=torch.long
        ).unsqueeze(-1)
        index = torch.cat([index1, index2], dim=-1)[
            distance.squeeze(-1) < self.match_max_r
        ]
        return index

    @torch.no_grad()
    def roll_point(self, point):
        n = self.num_global_view
        # [pc1, pc1', pc2, pc2'] -> [pc1', pc1, pc2', pc2], only support num_global_view == 2
        bs = len(point.offset) // self.num_global_view
        data_dict = {}
        for key in point.keys():
            if key in ["feat", "coord", "origin_coord", "batch"]:
                value = point[key].split(offset2bincount(point.offset).tolist())
                value = chain(*[value[n * b : n * (b + 1)][::-1] for b in range(bs)])
                if key == "batch":
                    value = [torch.ones_like(v) * i for i, v in enumerate(value)]
                data_dict[key] = torch.cat(list(value), dim=0)
        return Point(data_dict)

    def up_cast(self, point):
        for _ in range(self.up_cast_level):
            assert "pooling_parent" in point.keys()
            assert "pooling_inverse" in point.keys()
            parent = point.pop("pooling_parent")
            inverse = point.pop("pooling_inverse")
            parent.feat = torch.cat([parent.feat, point.feat[inverse]], dim=-1)
            point = parent
        return point

    def forward(self, data_dict, return_point=False):
        if return_point:
            point = self.teacher.backbone(data_dict)
            for _ in range(self.up_cast_level):
                assert "pooling_parent" in point.keys()
                assert "pooling_inverse" in point.keys()
                parent = point.pop("pooling_parent")
                inverse = point.pop("pooling_inverse")
                parent.feat = torch.cat([parent.feat, point.feat[inverse]], dim=-1)
                point = parent
            return dict(point=point)

        # prepare global_point, mask_global_point, local_point
        with torch.no_grad():
            # global_point & masking
            global_point = Point(
                feat=data_dict["global_feat"],
                coord=data_dict["global_coord"],
                origin_coord=data_dict["global_origin_coord"],
                offset=data_dict["global_offset"],
                grid_size=data_dict["grid_size"][0],
            )
            global_mask, global_cluster = self.generate_mask(
                global_point.coord, global_point.offset
            )
            mask_global_coord = global_point.coord.clone().detach()
            if self.mask_jitter is not None:
                mask_global_coord[global_mask] += torch.clip(
                    torch.randn_like(mask_global_coord[global_mask]).mul(
                        self.mask_jitter
                    ),
                    max=self.mask_jitter * 2,
                )

            mask_global_point = Point(
                feat=data_dict["global_feat"],
                coord=mask_global_coord,
                origin_coord=data_dict["global_origin_coord"],
                mask=global_mask,
                offset=data_dict["global_offset"],
                grid_size=data_dict["grid_size"][0],
            )
            if self.student_input == "visible":
                # DOS observable input: drop the masked points instead of tokenising them.
                # Every view keeps at least its first point so the view count is unchanged.
                keep = ~global_mask
                b_all = offset2batch(data_dict["global_offset"])
                cnt = torch.bincount(b_all[keep], minlength=len(data_dict["global_offset"]))
                if bool((cnt == 0).any()):
                    starts = torch.cat([data_dict["global_offset"].new_zeros(1), data_dict["global_offset"][:-1]])
                    keep[starts[cnt == 0]] = True
                # all-False mask: the backbone's mask token stays in the autograd graph with
                # zero gradient (DDP otherwise reports it as an unused parameter) and the
                # checkpoint keys are unchanged.
                mask_global_point = Point(
                    feat=data_dict["global_feat"][keep],
                    coord=global_point.coord[keep],
                    origin_coord=data_dict["global_origin_coord"][keep],
                    mask=torch.zeros(int(keep.sum()), dtype=torch.bool, device=keep.device),
                    offset=batch2offset(b_all[keep]),
                    grid_size=data_dict["grid_size"][0],
                )

            # local point & matching
            local_point = Point(
                feat=data_dict["local_feat"],
                coord=data_dict["local_coord"],
                origin_coord=data_dict["local_origin_coord"],
                offset=data_dict["local_offset"],
                grid_size=data_dict["grid_size"][0],
            )

            # create result dictionary for return
            result_dict = dict(loss=[])
            # teacher backbone forward (shared with mask and unmask)
            global_point_ = self.teacher.backbone(global_point)
            global_point_ = self.up_cast(global_point_)
            global_feat = global_point_.feat

        cluster_logits = None
        if self.target_head == "cluster":
            # CAPI-style decoupled head (see __init__): logits with grad to the head only; its loss in training mode
            cluster_logits = self.cluster_head(global_feat.detach())
            if self.training:
                with torch.no_grad():
                    q_c = Sonata.sinkhorn_knopp(cluster_logits.detach(), self.cluster_target_temp)
                cluster_loss = -(q_c * torch.log_softmax(cluster_logits.float() / self.cluster_pred_temp, dim=-1)
                                 .clamp(min=-100)).sum(dim=-1).mean()
                result_dict["cluster_loss"] = cluster_loss
                result_dict["loss"].append(cluster_loss * self.cluster_loss_weight)
            cluster_logits = cluster_logits.detach()

        rep_terms = []   # decorr terms per head when prototype_repulsion_heads == "both" (combined after the unmask block)
        if self.mask_loss_weight > 0 or self.roll_mask_loss_weight > 0:
            # teacher head forward
            with torch.no_grad():
                global_point_.feat = cluster_logits if cluster_logits is not None else self.teacher.mask_head(global_feat)
            # student forward
            mask_global_point_ = self.student.backbone(mask_global_point)
            mask_global_point_ = self.up_cast(mask_global_point_)
            mask_pred_sim = self.student.mask_head(mask_global_point_.feat)

            if self.mask_loss_weight > 0:
                with torch.no_grad():
                    match_index = self.match_neighbour(
                        mask_global_point_.origin_coord,
                        mask_global_point_.offset,
                        global_point_.origin_coord,
                        global_point_.offset,
                    )
                    # teacher forward
                    if self.target_mode == "assignment":
                        mask_target_sim = self.sinkhorn_knopp(
                            global_point_.feat[match_index[:, 1]],
                            self.teacher_temp,
                            prior=self.prototype_prior,
                        )
                        if self.target_head == "cluster":
                            self._cluster_stats["mask"] = self._target_stats(mask_target_sim, mask_pred_sim[match_index[:, 0]])

                if self.target_mode == "assignment":
                    # loss (clamp log_softmax to prevent -inf from log(0))
                    mask_loss = -torch.sum(
                        mask_target_sim
                        * F.log_softmax(
                            mask_pred_sim[match_index[:, 0]] / self.student_temp, dim=-1
                        ).clamp(min=-100),
                        dim=-1,
                    )
                    mask_loss = torch_scatter.segment_coo(
                        mask_loss,
                        index=mask_global_point_.batch[match_index[:, 0]],
                        reduce="mean",
                    ).mean()
                else:
                    mask_loss, _sm, _as = self.mixed_target_loss(
                        mask_pred_sim[match_index[:, 0]],
                        global_point_.feat[match_index[:, 1]],
                        mask_global_point_.batch[match_index[:, 0]],
                    )
                    if _as is not None:
                        result_dict["mask_softmap_loss"], result_dict["mask_assign_loss"] = _sm, _as
                result_dict["mask_loss"] = mask_loss
                result_dict["loss"].append(mask_loss * self.mask_loss_weight)

                if self._gram_active():
                    # Gram teacher on a fresh copy of the global views (the teacher's Point was consumed);
                    # student points matched 1:1 to the Gram teacher's up-cast points by coordinate.
                    with torch.no_grad():
                        gram_point_ = self._gram_teacher()(
                            Point(
                                feat=data_dict["global_feat"],
                                coord=data_dict["global_coord"],
                                origin_coord=data_dict["global_origin_coord"],
                                offset=data_dict["global_offset"],
                                grid_size=data_dict["grid_size"][0],
                            )
                        )
                        gram_point_ = self.up_cast(gram_point_)
                        gram_index = self.match_neighbour(
                            mask_global_point_.origin_coord,
                            mask_global_point_.offset,
                            gram_point_.origin_coord,
                            gram_point_.offset,
                        )
                    gram_loss = self.gram_anchor_loss(
                        mask_global_point_.feat[gram_index[:, 0]],
                        gram_point_.feat[gram_index[:, 1]],
                        mask_global_point_.batch[gram_index[:, 0]],
                    )
                    result_dict["gram_loss"] = gram_loss
                    result_dict["loss"].append(gram_loss * self.gram_loss_weight)

            if self.koleo_loss_weight > 0 and self.training:
                # KoLeo on the student's pre-head up-cast features of the (masked) global views (see __init__)
                koleo_loss = self.koleo_loss(
                    mask_global_point_.feat,
                    mask_global_point_.coord,
                    mask_global_point_.batch,
                    self.koleo_num_points,
                    self.koleo_exclude_radius,
                    self.koleo_eps,
                    self.koleo_scope,
                )
                result_dict["koleo_loss"] = koleo_loss
                result_dict["loss"].append(koleo_loss * self.koleo_loss_weight)

            if self.prototype_repulsion_weight > 0 and self.training:
                # prototype repulsion (see __init__): koleo/hinge on both student heads' prototype matrices; decorr on the
                # mask head here and, with prototype_repulsion_heads="both", on the unmask head in the unmask block below
                if self.prototype_repulsion == "decorr":
                    sim = mask_pred_sim
                    if self.prototype_repulsion_detach_features:
                        h = self.student.mask_head
                        with torch.no_grad():
                            emb = h.mlp(mask_global_point_.feat)
                            emb = nn.functional.normalize(emb, dim=-1, p=2, eps=1e-6 if emb.dtype == torch.float16 else 1e-12)
                        sim = h.prototype(emb)
                    rep_loss = self.prototype_decorrelation_loss(sim, self.prototype_repulsion_num_points, 1e-6,
                                                                 margin=self.prototype_repulsion_corr_margin)
                else:
                    heads = [self.student[k] for k in ("mask_head", "unmask_head") if k in self.student]
                    rep_loss = torch.stack([
                        self.prototype_repulsion_loss(h.prototype.weight, self.prototype_repulsion,
                                                      self.prototype_repulsion_margin, self.prototype_repulsion_eps)
                        for h in heads
                    ]).mean()
                if self.prototype_repulsion == "decorr" and self.prototype_repulsion_heads == "both":
                    result_dict["proto_repulsion_mask_loss"] = rep_loss
                    rep_terms.append(rep_loss)
                else:
                    result_dict["proto_repulsion_loss"] = rep_loss
                    result_dict["loss"].append(rep_loss * self.prototype_repulsion_weight)

            if self.roll_mask_loss_weight > 0:
                roll_global_point_ = self.roll_point(global_point_)
                with torch.no_grad():
                    # match index for pred and roll target
                    match_index = self.match_neighbour(
                        mask_global_point_.origin_coord,
                        mask_global_point_.offset,
                        roll_global_point_.origin_coord,
                        roll_global_point_.offset,
                    )
                    # teacher forward
                    if self.target_mode == "assignment":
                        roll_mask_target_sim = self.sinkhorn_knopp(
                            roll_global_point_.feat[match_index[:, 1]],
                            self.teacher_temp,
                            prior=self.prototype_prior,
                        )

                if self.target_mode == "assignment":
                    roll_mask_loss = -torch.sum(
                        roll_mask_target_sim
                        * F.log_softmax(
                            mask_pred_sim[match_index[:, 0]] / self.student_temp, dim=-1
                        ).clamp(min=-100),
                        dim=-1,
                    )
                    roll_mask_loss = torch_scatter.segment_coo(
                        roll_mask_loss,
                        index=mask_global_point_.batch[match_index[:, 0]],
                        reduce="mean",
                    ).mean()
                else:
                    roll_mask_loss, _sm, _as = self.mixed_target_loss(
                        mask_pred_sim[match_index[:, 0]],
                        roll_global_point_.feat[match_index[:, 1]],
                        mask_global_point_.batch[match_index[:, 0]],
                    )
                    if _as is not None:
                        result_dict["roll_mask_softmap_loss"], result_dict["roll_mask_assign_loss"] = _sm, _as
                result_dict["roll_mask_loss"] = roll_mask_loss
                result_dict["loss"].append(roll_mask_loss * self.roll_mask_loss_weight)
        if self.unmask_loss_weight > 0:
            # teacher head forward
            with torch.no_grad():
                global_point_.feat = cluster_logits if cluster_logits is not None else self.teacher.unmask_head(global_feat)
            # student forward
            local_point_ = self.student.backbone(local_point)
            local_point_ = self.up_cast(local_point_)
            unmask_pred_sim = self.student.unmask_head(local_point_.feat)
            if (self.prototype_repulsion_weight > 0 and self.training and self.prototype_repulsion == "decorr"
                    and self.prototype_repulsion_heads == "both"):
                # decorr hinge on the unmask head (2026-11-23): the mask-head recipe above applied to the unmask head's
                # similarities of the student's local views (head-only when prototype_repulsion_detach_features)
                sim_u = unmask_pred_sim
                if self.prototype_repulsion_detach_features:
                    h = self.student.unmask_head
                    with torch.no_grad():
                        emb = h.mlp(local_point_.feat)
                        emb = nn.functional.normalize(emb, dim=-1, p=2, eps=1e-6 if emb.dtype == torch.float16 else 1e-12)
                    sim_u = h.prototype(emb)
                rep_u = self.prototype_decorrelation_loss(sim_u, self.prototype_repulsion_num_points, 1e-6,
                                                          margin=self.prototype_repulsion_corr_margin)
                result_dict["proto_repulsion_unmask_loss"] = rep_u
                rep_terms.append(rep_u)
            with torch.no_grad():
                principal_view_mask = global_point_.batch % self.num_global_view == 0
                principal_view_batch = (
                    global_point_.batch[principal_view_mask] // self.num_global_view
                )
                match_index = self.match_neighbour(
                    local_point_.origin_coord,
                    local_point_.offset[self.num_local_view - 1 :: self.num_local_view],
                    global_point_.origin_coord[principal_view_mask],
                    batch2offset(principal_view_batch),
                )
                # teacher forward
                if self.target_mode == "assignment":
                    unmask_target_sim = self.sinkhorn_knopp(
                        global_point_.feat[principal_view_mask][match_index[:, 1]],
                        self.teacher_temp,
                        prior=self.prototype_prior,
                    )
                    if self.target_head == "cluster":
                        self._cluster_stats["unmask"] = self._target_stats(unmask_target_sim, unmask_pred_sim[match_index[:, 0]])
            if self.target_mode == "assignment":
                # loss
                unmask_loss = -torch.sum(
                    unmask_target_sim
                    * F.log_softmax(
                        unmask_pred_sim[match_index[:, 0]] / self.student_temp, dim=-1
                    ).clamp(min=-100),
                    dim=-1,
                )
                unmask_loss = torch_scatter.segment_coo(
                    unmask_loss,
                    index=local_point_.batch[match_index[:, 0]],
                    reduce="mean",
                ).mean()
            else:
                unmask_loss, _sm, _as = self.mixed_target_loss(
                    unmask_pred_sim[match_index[:, 0]],
                    global_point_.feat[principal_view_mask][match_index[:, 1]],
                    local_point_.batch[match_index[:, 0]],
                )
                if _as is not None:
                    result_dict["unmask_softmap_loss"], result_dict["unmask_assign_loss"] = _sm, _as
            result_dict["unmask_loss"] = unmask_loss
            result_dict["loss"].append(unmask_loss * self.unmask_loss_weight)
        if rep_terms:
            # prototype_repulsion_heads == "both": each head's decorr term carries the full prototype_repulsion_weight
            rep_loss = torch.stack(rep_terms).sum()
            result_dict["proto_repulsion_loss"] = rep_loss
            result_dict["loss"].append(rep_loss * self.prototype_repulsion_weight)
        result_dict["loss"] = sum(result_dict["loss"])

        if get_world_size() > 1:
            for loss in result_dict.values():
                dist.all_reduce(loss, op=dist.ReduceOp.AVG)
        return result_dict
