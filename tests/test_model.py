"""smrt_foundation/model.py: the encoder's layer read-out and the two classifier classes the tree
builds. The classifier of every fine-tuning run is DirectClassifierSmallRF (training.build_classifier);
a pretraining checkpoint's encoder must load into it key for key."""
import pytest
import torch

from smrt_foundation import model
from smrt_foundation.model import (
    DirectClassifier, DirectClassifierSmallRF, SmrtAutoencoderSmallRF, SmrtEncoder, SmrtEncoderSmallRF,
    centre_latent,
)

D_MODEL = 32
N_LAYERS = 4
N_HEAD = 2
CONTEXT = 32
BATCH = 4


@pytest.fixture
def sample_input():
    x = torch.zeros(BATCH, CONTEXT, 4)
    x[..., 0] = torch.randint(0, 5, (BATCH, CONTEXT)).float()
    x[..., 1] = torch.randn(BATCH, CONTEXT)
    x[..., 2] = torch.randn(BATCH, CONTEXT)
    return x


class TestForwardToLayer:
    """SmrtEncoder.forward_to_layer, which forward() calls with the last block."""

    def test_returns_correct_shape(self, sample_input):
        enc = SmrtEncoder(D_MODEL, N_LAYERS, N_HEAD, CONTEXT).eval()
        with torch.no_grad():
            for li in range(N_LAYERS):
                c = enc.forward_to_layer(sample_input, li)
            # Final output shape is [B, T/4, d] (4x downsample)
            assert c.shape == (BATCH, CONTEXT // 4, D_MODEL)

    def test_final_layer_matches_forward(self, sample_input):
        enc = SmrtEncoder(D_MODEL, N_LAYERS, N_HEAD, CONTEXT).eval()
        with torch.no_grad():
            via_forward = enc(sample_input)
            via_to_layer = enc.forward_to_layer(sample_input, N_LAYERS - 1)
            via_neg1 = enc.forward_to_layer(sample_input, -1)
        assert torch.allclose(via_forward, via_to_layer, atol=1e-6)
        assert torch.allclose(via_forward, via_neg1, atol=1e-6)

    def test_middle_layer_differs_from_final(self, sample_input):
        enc = SmrtEncoder(D_MODEL, N_LAYERS, N_HEAD, CONTEXT).eval()
        with torch.no_grad():
            mid = enc.forward_to_layer(sample_input, 0)
            final = enc.forward_to_layer(sample_input, N_LAYERS - 1)
        assert not torch.allclose(mid, final, atol=1e-3)

    def test_smallrf_inherits(self, sample_input):
        enc = SmrtEncoderSmallRF(D_MODEL, N_LAYERS, N_HEAD, CONTEXT).eval()
        with torch.no_grad():
            c = enc.forward_to_layer(sample_input, 0)
        assert c.shape == (BATCH, CONTEXT // 4, D_MODEL)


@pytest.mark.parametrize('cls', [DirectClassifier, DirectClassifierSmallRF])
class TestClassifiers:
    """One logit per window, read from the centre latent through the shared shallow head."""

    def test_forward_shape(self, cls, sample_input):
        clf = cls(D_MODEL, N_LAYERS, N_HEAD, CONTEXT).eval()
        with torch.no_grad():
            assert clf(sample_input).shape == (BATCH, 1)

    def test_reads_the_centre_latent(self, cls, sample_input):
        clf = cls(D_MODEL, N_LAYERS, N_HEAD, CONTEXT).eval()
        with torch.no_grad():
            c = clf.encoder(sample_input)
            assert torch.equal(clf(sample_input), clf.head(centre_latent(c)))
            assert torch.equal(centre_latent(c), c[:, CONTEXT // 4 // 2, :])

    def test_head_is_the_shallow_readout(self, cls):
        head = cls(D_MODEL, N_LAYERS, N_HEAD, CONTEXT).head
        shapes = {k: tuple(v.shape) for k, v in head.state_dict().items()}
        assert shapes == {'0.weight': (D_MODEL // 2, D_MODEL), '0.bias': (D_MODEL // 2,),
                          '2.weight': (1, D_MODEL // 2), '2.bias': (1,)}


class TestSmallRFClassifier:
    """The class every fine-tuning run builds."""

    def test_stem_has_four_blocks(self):
        clf = DirectClassifierSmallRF(D_MODEL, N_LAYERS, N_HEAD, CONTEXT)
        assert len(clf.encoder.cnn.extractor) == 4 and isinstance(clf.encoder, SmrtEncoderSmallRF)

    def test_pretraining_encoder_loads_key_for_key(self, sample_input):
        pretrained = SmrtAutoencoderSmallRF(D_MODEL, N_LAYERS, N_HEAD, CONTEXT).eval()
        clf = DirectClassifierSmallRF(D_MODEL, N_LAYERS, N_HEAD, CONTEXT).eval()
        assert set(pretrained.encoder.state_dict()) == set(clf.encoder.state_dict())
        clf.encoder.load_state_dict(pretrained.encoder.state_dict(), strict=True)
        with torch.no_grad():
            assert torch.equal(clf.encoder(sample_input), pretrained.encoder(sample_input))

    def test_default_stem_does_not_load(self):
        default = DirectClassifier(D_MODEL, N_LAYERS, N_HEAD, CONTEXT)
        clf = DirectClassifierSmallRF(D_MODEL, N_LAYERS, N_HEAD, CONTEXT)
        with pytest.raises(RuntimeError):
            clf.encoder.load_state_dict(default.encoder.state_dict(), strict=True)


def test_retired_readout_variants_are_gone():
    for name in ('DirectClassifierMidLayer', 'DirectClassifierWithDecoder', 'DirectClassifierBigHead'):
        assert not hasattr(model, name), name
