# Copyright 2026-present the HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import warnings

import pytest
import torch
from safetensors.torch import load_file
from torch import nn

from peft import PeftModel, TinyLoraConfig, get_peft_model


@pytest.mark.parametrize("adapter_name", ["default", "0", "1", "2"])
@pytest.mark.parametrize("load_as_other_name", [False, True])
@pytest.mark.parametrize("safe_serialization", [False, True])
@pytest.mark.parametrize("save_projection", [False, True])
def test_numeric_adapter_name_round_trip(
    tmp_path, adapter_name, load_as_other_name, safe_serialization, save_projection
):
    # Regression for #4282: removing the adapter name twice drops a numeric vector index.
    def base_model():
        torch.manual_seed(0)
        return nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 16))

    model = get_peft_model(
        base_model(),
        TinyLoraConfig(target_modules=["0", "2"], u=4, save_projection=save_projection),
        adapter_name=adapter_name,
    ).eval()
    with torch.no_grad():
        for index, vector in enumerate(model.base_model.tinylora_v[adapter_name].values()):
            vector.fill_(index + 1.0)
    inputs = torch.ones(1, 16)
    with torch.no_grad():
        expected_output = model(inputs)
    expected_vectors = {
        key: vector.detach().clone() for key, vector in model.base_model.tinylora_v[adapter_name].items()
    }
    model.save_pretrained(tmp_path, safe_serialization=safe_serialization)
    adapter_path = tmp_path if adapter_name == "default" else tmp_path / adapter_name
    if safe_serialization:
        saved = load_file(adapter_path / "adapter_model.safetensors")
    else:
        saved = torch.load(adapter_path / "adapter_model.bin", weights_only=True)
    assert {key for key in saved if "tinylora_v" in key} == {
        "base_model.tinylora_v.0",
        "base_model.tinylora_v.1",
    }

    load_name = "renamed" if load_as_other_name else adapter_name
    with warnings.catch_warnings(record=True) as caught:
        loaded = PeftModel.from_pretrained(base_model(), adapter_path, adapter_name=load_name).eval()
    assert not any("unexpected adapter keys" in str(warning.message) for warning in caught)
    for key, expected in expected_vectors.items():
        torch.testing.assert_close(loaded.base_model.tinylora_v[load_name][key], expected, rtol=0, atol=0)
    with torch.no_grad():
        torch.testing.assert_close(loaded(inputs), expected_output, rtol=0, atol=0)
