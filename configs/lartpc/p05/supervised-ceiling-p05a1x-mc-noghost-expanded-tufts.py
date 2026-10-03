"""
P05A.1x — SUPERVISED CEILING under the EXPANDED-LABEL protocol (Tufts,
2026-10-03). Identical recipe to P05A.1 (SonataSegmentor end-to-end,
ghost-dropped MC, detsym augmentations, drop_cosmics=0.9, 12 epochs at
batch 48, lr 2e-4) except LArTPCDataset.label_version="expanded":
A2 label completion (radius 0.5 cm, |drow|<=2, |dwire|<=2 on all planes)
applied on every file (on the fly where the shared tree is not already
expanded), adopted points given their track's majority ssnet class. This
anchors the fraction-of-ceiling for probes run under the same protocol
(launch_probe_sweep.py --label-version expanded). It is NOT comparable to
P05A.1 (0.8576): the ghost/real boundary and the input point set differ
(STATUS_AND_HANDOFF.md 3c-bis; docs/label_expansion_handoff_for_semseg_probe.md).
"""

_base_ = ["./supervised-ceiling-p05a1-mc-noghost.py"]

save_path = "sonata/p05/P05A.1x-mc_noghost_expanded-s0"

TRAIN_FILE_LIST = "/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept/lartpc/filelists/h5list_v3_mc_only_train_tufts.txt"
VAL_FILE_LIST = "/cluster/tufts/wongjiradlabnu/twongj01/pointcept_env/isambard_pointcept/lartpc/filelists/h5list_v3_mc_only_val_tufts.txt"

data = dict(
    train=dict(
        data_list_file=TRAIN_FILE_LIST,
        label_version="expanded",
    ),
    val=dict(
        data_list_file=VAL_FILE_LIST,
        label_version="expanded",
    ),
)
