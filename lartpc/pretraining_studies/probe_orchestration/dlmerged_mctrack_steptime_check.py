import sys, ROOT, numpy as np
from larlite import larlite
io = larlite.storage_manager(larlite.storage_manager.kREAD); io.add_in_filename(sys.argv[1]); io.open()
io.go_to(0)
ev = io.get_data(larlite.data.kMCTrack, "mcreco")
print("ntracks", ev.size())
shown = 0
for i in range(ev.size()):
    t = ev.at(i)
    if t.size() < 20: continue
    # in-TPC steps
    pts = [(s.X(), s.Y(), s.Z(), s.T(), s.E()) for s in t]
    inside = [p for p in pts if 0 < p[0] < 256 and -116 < p[1] < 116 and 0 < p[2] < 1036]
    if len(inside) < 20: continue
    a = np.array(inside); d = np.linalg.norm(np.diff(a[:, :3], axis=0), axis=1)
    print(f"track pdg={t.PdgCode()} origin={t.Origin()} nsteps={t.size()} inTPC={len(inside)} len={d.sum():.1f} cm "
          f"T first/last={a[0,3]:.2f}/{a[-1,3]:.2f} ns  E first/last={a[0,4]:.1f}/{a[-1,4]:.1f} MeV  "
          f"dEdx len={t.dEdx().size()} dEdx first/last={t.dEdx()[0] if t.dEdx().size() else -1:.2f}/{t.dEdx()[t.dEdx().size()-1] if t.dEdx().size() else -1:.2f} "
          f"median step={np.median(d):.2f} cm")
    shown += 1
    if shown >= 4: break
evs = io.get_data(larlite.data.kMCShower, "mcreco")
print("nshowers", evs.size())
for i in range(min(evs.size(), 3)):
    s = evs.at(i)
    dp = s.DetProfile()
    print(f"shower pdg={s.PdgCode()} origin={s.Origin()} start=({s.Start().X():.1f},{s.Start().Y():.1f},{s.Start().Z():.1f}) T={s.Start().T():.1f} "
          f"detprofile=({dp.X():.1f},{dp.Y():.1f},{dp.Z():.1f}) T={dp.T():.1f} E={dp.E():.1f} dEdx={s.dEdx():.2f} ndaughters={s.DaughterTrackID().size()}")
