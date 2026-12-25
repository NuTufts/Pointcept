"""The vectorised PTv3 (v3m2) get_padding_and_inverse must equal the original loop."""
import torch
from pointcept.models.point_transformer_v3.point_transformer_v3m2_sonata import SerializedAttention
from pointcept.models.utils.structure import Point


def _attn(K):
    a = SerializedAttention.__new__(SerializedAttention)
    torch.nn.Module.__init__(a)
    a.patch_size = K
    return a


def test_padding_matches_loop():
    g = torch.Generator().manual_seed(0)
    for K in (16, 128, 256):
        for trial in range(20):
            n = torch.randint(1, 40, (1,), generator=g).item()
            counts = torch.randint(1, 3 * K, (n,), generator=g)
            if trial % 4 == 0:
                counts[::3] = K  # exact multiples
            offset = torch.cumsum(counts, 0)
            a = _attn(K)
            p1, u1, c1 = a.get_padding_and_inverse(Point(offset=offset))
            p2, u2, c2 = a._get_padding_and_inverse_loop(Point(offset=offset))
            assert torch.equal(p1, p2), (K, trial)
            assert torch.equal(u1, u2), (K, trial)
            assert torch.equal(c1.long(), c2.long()), (K, trial)
            assert c1.dtype == c2.dtype


if __name__ == "__main__":
    test_padding_matches_loop()
    print("ok")
