import numpy as np

import neuroboros as nb
from neuroboros import spaces


class TestSmooth:
    def test_zero_smooth(self):
        lh = np.random.standard_normal((10, 10242))
        rh = np.random.standard_normal((10, 10242))
        dm = np.concatenate([lh, rh], axis=1)
        for keep_sum in [True, False]:
            lh_smooth = nb.smooth(
                "l", 0, space="onavg-ico32", mask=None, keep_sum=keep_sum
            )
            rh_smooth = nb.smooth(
                "r", 0, space="onavg-ico32", mask=None, keep_sum=keep_sum
            )
            smoothed = np.concatenate([lh @ lh_smooth, rh @ rh_smooth], axis=1)
            np.testing.assert_array_equal(smoothed, dm)
        for keep_sum in [True, False]:
            smooth = nb.smooth(
                "lr", 0, space="onavg-ico32", mask=None, keep_sum=keep_sum
            )
            smoothed = dm @ smooth
            np.testing.assert_array_equal(smoothed, dm)

    def test_smooth_lr(self):
        lh = np.random.standard_normal((10, 10242))
        rh = np.random.standard_normal((10, 10242))
        dm = np.concatenate([lh, rh], axis=1)
        for keep_sum in [True, False]:
            smooth = nb.smooth(
                "lr", 10, space="onavg-ico32", mask=None, keep_sum=keep_sum
            )
            smoothed_lh = lh @ nb.smooth(
                "l", 10, space="onavg-ico32", mask=None, keep_sum=keep_sum
            )
            smoothed_rh = rh @ nb.smooth(
                "r", 10, space="onavg-ico32", mask=None, keep_sum=keep_sum
            )
            smoothed = dm @ smooth
            np.testing.assert_array_equal(
                smoothed, np.concatenate([smoothed_lh, smoothed_rh], axis=1)
            )
            if keep_sum:
                np.testing.assert_allclose(np.sum(smoothed, axis=1), np.sum(dm, axis=1))

    def test_sigma_lr(self, monkeypatch):
        # Small stand-in distance matrices keep this test fast and light; the
        # real ico32 smoothing matrices take gigabytes when dense.
        rng = np.random.default_rng(0)
        dists = {}
        for hemi, nv in [("l", 7), ("r", 5)]:
            d = rng.uniform(1.0, 10.0, (nv, nv))
            d = (d + d.T) / 2
            np.fill_diagonal(d, 0.0)
            dists[hemi] = d
        monkeypatch.setattr(
            spaces, "get_distances", lambda lr, *args, **kwargs: dists[lr]
        )

        sigma = 4.0
        fwhm = sigma * np.sqrt(8 * np.log(2))
        for keep_sum in [True, False]:
            both = nb.smooth("lr", sigma=sigma, keep_sum=keep_sum).toarray()
            lh = nb.smooth("l", sigma=sigma, keep_sum=keep_sum).toarray()
            rh = nb.smooth("r", sigma=sigma, keep_sum=keep_sum).toarray()
            assert both.shape == (12, 12)
            np.testing.assert_array_equal(both[:7, :7], lh)
            np.testing.assert_array_equal(both[7:, 7:], rh)
            assert not both[:7, 7:].any()
            assert not both[7:, :7].any()
            np.testing.assert_allclose(
                both, nb.smooth("lr", fwhm=fwhm, keep_sum=keep_sum).toarray()
            )
