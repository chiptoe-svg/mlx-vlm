"""Regression tests for Gemma 4 variable soft-token budgets.

Gemma 4 encodes each image to a soft-token *budget* (native tiers
70/140/280/560/1120, default 280) while preserving aspect ratio. Two things must
hold for a non-default budget to work end to end:

  1. The image processor scales its per-image soft-token count with the budget
     (aspect-preserving CEILING: at most `max_soft_tokens`, fewer for small images).
  2. The mlx vision tower sizes its OUTPUT from the actual (budget-resized) image,
     so the encoder output length equals the placeholder count the processor
     produced. Before the fix the tower was hardcoded to `default_output_length`
     (280) and any budget > 280 raised a broadcast/shape-mismatch error.

These tests are pure geometry — no model weights — so they run fast and catch a
regression of the hardcoded-280 cap.
"""

import unittest

import numpy as np

from mlx_vlm.models.gemma4.config import VisionConfig
from mlx_vlm.models.gemma4.processing_gemma4 import (
    Gemma4ImageProcessor,
    Gemma4Processor,
)
from mlx_vlm.models.gemma4.vision import VisionModel

BUDGETS = (280, 560, 1120)
# 4:3 slide, portrait page, small image — all at the shapes our render pipeline emits.
SHAPES = [(1125, 1500), (1650, 1275), (480, 640)]


def _image(h, w):
    return (np.random.rand(h, w, 3) * 255).astype(np.uint8)


def _tiny_vision_model():
    # Real geometry knobs (patch_size=16, pooling_kernel_size=3,
    # default_output_length=280); tiny hidden/layers so there are no real weights
    # to load. Output *length* is independent of hidden size.
    cfg = VisionConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=32,
    )
    model = VisionModel(cfg)
    model.eval()
    return model


class TestGemma4SoftTokens(unittest.TestCase):
    def test_image_processor_scales_with_budget(self):
        """num_soft_tokens grows with the budget and never exceeds it (ceiling)."""
        ip = Gemma4ImageProcessor()
        for h, w in SHAPES:
            img = _image(h, w)
            counts = []
            for budget in BUDGETS:
                _, nst = ip(img, max_soft_tokens=budget)
                n = nst[0]
                self.assertLessEqual(n, budget, f"{n} exceeds budget {budget}")
                counts.append(n)
            # Strictly increasing across the three tiers for these (non-tiny) shapes.
            self.assertTrue(
                counts[0] < counts[1] < counts[2],
                f"soft-token counts did not scale with budget: {counts}",
            )

    def test_default_budget_is_280_tier(self):
        ip = Gemma4ImageProcessor()
        _, nst = ip(_image(1125, 1500))  # no max_soft_tokens → default
        self.assertLessEqual(nst[0], 280)

    def test_tower_output_matches_processor_across_budgets(self):
        """The regression: encoder output length == processor placeholder count.

        Pre-fix this raised a broadcast error for any budget > 280.
        """
        import mlx.core as mx

        ip = Gemma4ImageProcessor()
        tower = _tiny_vision_model()
        for h, w in SHAPES:
            img = _image(h, w)
            for budget in BUDGETS:
                data, nst = ip(img, max_soft_tokens=budget)
                out = tower(mx.array(data["pixel_values"]))
                mx.eval(out)
                self.assertEqual(
                    out.shape[1],
                    nst[0],
                    f"tower={out.shape[1]} != processor={nst[0]} "
                    f"(shape={h}x{w}, budget={budget})",
                )

    def test_processor_threads_budget_from_kwargs(self):
        """Gemma4Processor forwards max_soft_tokens to the image processor and does
        not leak it into the tokenizer call; the image-placeholder count scales."""
        image_token, image_token_id = "<image>", 100

        class _Tok:
            def __call__(self, text=None, **kwargs):
                # If any image-side kwarg leaked into the tokenizer, fail loudly.
                assert "max_soft_tokens" not in kwargs, "budget leaked into tokenizer"
                return {
                    "input_ids": [[image_token_id] * t.count(image_token) for t in text]
                }

        # Bypass ProcessorMixin.__init__ tokenizer validation (same pattern the
        # existing gemma4 processor tests use) and wire attributes directly.
        proc = Gemma4Processor.__new__(Gemma4Processor)
        proc.tokenizer = _Tok()
        proc.image_processor = Gemma4ImageProcessor()
        proc.video_processor = None
        proc.feature_extractor = None
        proc.image_token = image_token
        proc.image_token_id = image_token_id
        proc.boi_token = "<boi>"
        proc.eoi_token = "<eoi>"
        proc.image_seq_length = 280
        proc.audio_token = ""
        proc.boa_token = ""
        proc.eoa_token = ""
        proc.audio_token_id = None
        proc.full_image_sequence = "<boi>" + image_token * 280 + "<eoi>"
        proc.full_audio_sequence = None

        img = _image(1125, 1500)
        counts = []
        for budget in BUDGETS:
            out = proc(
                images=[img],
                text=[f"{image_token} describe"],
                max_soft_tokens=budget,
                return_mm_token_type_ids=False,
            )
            ids = np.array(out["input_ids"][0])
            counts.append(int((ids == image_token_id).sum()))
        self.assertTrue(
            counts[0] < counts[1] < counts[2],
            f"placeholder counts did not scale with budget: {counts}",
        )


if __name__ == "__main__":
    unittest.main()
