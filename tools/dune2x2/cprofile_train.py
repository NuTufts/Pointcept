import cProfile, pstats, sys, os, io
sys.path.insert(0, os.getcwd())
from pointcept.engines.defaults import default_argument_parser, default_config_parser, default_setup
from pointcept.engines.train import TRAINERS
args = default_argument_parser().parse_args()
cfg = default_config_parser(args.config_file, args.options)
cfg.hooks = [h for h in cfg.hooks if h["type"] in ("IterationTimer", "InformationWriter")] + [dict(type="StopAtIter", stop_iter=25, save_rng_state=False)]
cfg = default_setup(cfg)
tr = TRAINERS.build(dict(type=cfg.train.type, cfg=cfg))
pr = cProfile.Profile(); pr.enable()
try:
    tr.train()
except BaseException as e:
    print("stopped:", type(e).__name__, e)
pr.disable()
for key in ("cumulative", "tottime"):
    s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats(key).print_stats(45); print(s.getvalue()[:9000])
