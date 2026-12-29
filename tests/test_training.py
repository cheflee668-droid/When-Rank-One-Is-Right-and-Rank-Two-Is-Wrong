"""Optional tests use synthetic embeddings and leave no checkpoints."""

import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from ranktwo import train


@unittest.skipIf(torch is None, "Install torch to run adapter tests")
class AdapterTests(unittest.TestCase):
    def test_sampling_matches_archived_schedules(self):
        hashes = (
            "f9c2408905bfb172832077ff964b6a9b4802b08830c2efea81aacfd964686b86",
            "eb90b820a61f13b9dc00e6072cbddd25520f5dcbb73702bef41aedc3ba1c4df8",
            "e6526af187f735dd006ede8d0459a8cb0b0997423689fc0c40928fcd031c9222",
        )
        for seed, expected in zip(train.SEEDS, hashes):
            self.assertEqual(train.fingerprint(train.schedule(seed)), expected)

    def test_objective_and_training(self):
        g = torch.Generator().manual_seed(6)

        def unit(*dims):
            return torch.nn.functional.normalize(torch.randn(*dims, 8, generator=g), dim=-1)

        ids = torch.arange(8).view(4, 2)
        x, y, t = unit(8), unit(8, 5), unit(4, 2, 4)
        plan = train.schedule(69011, 8, 4, steps=2, batch=4, pairs_per_step=2)
        d = (x, y, x[ids], t[:, :, :2])
        for head in ("lin", "mlp"):
            init = train.initialize(8, head, 69011, "cpu")
            torch.testing.assert_close(train.adapt(x, init[0]), x)
            for arm in ("B", "R12", "P8", "P12"):
                w = train.fit((x, y, ids, t), head, arm, 69011, train.RATES[1], plan)
                self.assertTrue(torch.isfinite(w).all())
                self.assertFalse(torch.equal(w, init))
                self.assertTrue(all(0 <= v <= 100 for v in train.measure(w, d)))

    def test_missing_constraint(self):
        image = torch.eye(2).unsqueeze(0)
        captions = torch.tensor([[[[.9, .3], [.5, .1]], [[.8, .95], [.2, .6]]]])
        self.assertTrue((train.margins(image, captions, 8) > 0).all())
        self.assertFalse((train.margins(image, captions, 12) > 0).all())


if __name__ == "__main__":
    unittest.main()
