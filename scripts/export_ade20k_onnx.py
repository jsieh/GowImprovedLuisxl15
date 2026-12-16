#!/usr/bin/env python3
"""Export the checked-in SegFormer ADE20K safetensors checkpoint to fixed-shape ONNX."""

import json
from pathlib import Path

import onnx
import torch
from transformers import SegformerConfig, SegformerForSemanticSegmentation


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path("source/GOD-OF-WAR-HD-COLLECTION-ANDROID-PORT-main/build/dll/model.onnx")
INPUT_SIZE = 512


class LogitsOnly(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        return self.model(pixel_values=pixel_values).logits


def main():
    model_config = json.loads((ROOT / "config.json").read_text())
    processor_config = json.loads((ROOT / "preprocessor_config.json").read_text())
    if model_config.get("model_type") != "segformer":
        raise SystemExit("expected a SegFormer checkpoint")
    if model_config.get("id2label", {}).get("3") != "floor":
        raise SystemExit("ADE20K label 3 must be floor")
    if processor_config.get("size") != INPUT_SIZE:
        raise SystemExit("model preprocessing config must specify 512px input")

    torch.set_num_threads(2)
    config = SegformerConfig.from_json_file(str(ROOT / "config.json"))
    model = SegformerForSemanticSegmentation.from_pretrained(
        str(ROOT),
        config=config,
        local_files_only=True,
        use_safetensors=True,
    )
    model.eval()
    wrapper = LogitsOnly(model)
    sample = torch.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=torch.float32)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (sample,),
        str(OUTPUT),
        input_names=["pixel_values"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(OUTPUT)))


if __name__ == "__main__":
    main()
