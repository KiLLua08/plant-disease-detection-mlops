"""Sanity checks for the model and training configuration."""

from src.utils.config import load_config

SUPPORTED_ARCHITECTURES = {"baseline_cnn", "resnet50", "efficientnet_b0"}


def test_model_architecture_is_supported() -> None:
    config = load_config("model")
    assert config["architecture"] in SUPPORTED_ARCHITECTURES


def test_num_classes_consistent_with_dataset_config() -> None:
    assert load_config("model")["num_classes"] == load_config("data")["dataset"]["num_classes"]


def test_export_opset_is_supported() -> None:
    export = load_config("model")["export"]
    assert export["format"] == "onnx"
    assert export["opset"] >= 11


def test_training_batch_size_fits_4gb_vram() -> None:
    training = load_config("training")
    assert 0 < training["batch_size"] <= 16
    assert 0 < training["eval_batch_size"] <= 32
