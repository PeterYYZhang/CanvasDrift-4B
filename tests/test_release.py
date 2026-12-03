import json

import pytest
import torch

from canvasdrift import MODEL_NAME, load_config, make_pipeline
from canvasdrift.cli import main
from offline_flux import OfflineDenoiser


def test_release_recipe(capsys):
    main(["--print-config"])
    cfg = json.loads(capsys.readouterr().out)
    assert cfg["model_name"] == MODEL_NAME
    assert cfg["output_size"] == 4096
    assert [cfg["lr_steps"], cfg["progressive"]["mid_steps"], cfg["hr_steps"]] == [1, 1, 2]
    assert cfg["progressive"]["mid_size"] == 2048
    assert cfg["coarse_rejection"]["min_cosine_by_step"] == [0.97, 0.95, 0.90]
    assert cfg["coarse_rejection"]["centered_min_cosine_by_step"] == [0.40, 0.25, 0.20]
    assert cfg["coarse_rejection"]["enabled_by_step"] == [True, True, True]
    assert cfg["multiscale_prediction"]["coarse_weights"] == [[0.05], [0.05, 0.05], [0.05, 0.05]]
    assert not cfg["local"]["enabled"]
    assert not cfg["global"]["enabled"]
    with pytest.raises(ValueError, match="requires flux.2-klein-4b"):
        load_config(model_name="flux.2-klein-9b")


def test_progressive_path_with_no_weights(tmp_path):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        cfg = load_config(**{
            "output_size": 256,
            "progressive.mid_size": 128,
            "base_overrides.base_res": 64,
            "base_overrides.cell": 32,
            "base_overrides.dtype": "fp32",
            "base_overrides.features.grid": 2,
            "base_overrides.features.block": 0,
            "clear.backend": "dense",
            "clear.radii": [2],
            "clear.ntk_by_size": {64: 1.0, 128: 1.0, 256: 2.0},
            "proposal_input.seed_radius": 2,
            "proposal_input.max_radius": 2,
            "multiscale_prediction.drift_space": "packed_box",
            "logging.out_dir": str(tmp_path),
        })
        pipe = make_pipeline(cfg, "cpu", denoiser=OfflineDenoiser(cfg.base_cfg))
        image = pipe.run("A detailed flower market", seed=42)
        assert image.shape == (3, 256, 256)
        assert torch.isfinite(image).all()
        assert [row["size"] for row in pipe.log["resolution_steps"]] == [128, 256, 256]
        assert pipe.log["native_schedule"][-1] == 0
        assert pipe.log["lr_velocity_evals"] == 1
        assert pipe.log["hr_view_predictions"] == 8
        assert pipe.log["decode_calls"] == 1
        assert pipe.log["vae_encode_calls"] == 0
        assert pipe.log["global_backwards"] == 0
        assert all(row["model_t"] == pytest.approx(row["outer_t"]) for row in pipe.log["clear_proposals"])
    finally:
        torch.set_num_threads(previous_threads)
