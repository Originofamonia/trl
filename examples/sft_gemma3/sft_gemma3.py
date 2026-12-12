# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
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

# /// script
# dependencies = [
#     "trl",
# ]
# ///

"""
Run a single-GPU training smoke test with Gemma 3 1B on the Codeforces COTS dataset.

python examples/sft_gemma3/sft_gemma3.py
"""

from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from trl import SFTConfig, SFTTrainer


def main():
    # Load dataset
    train_dataset = load_dataset("open-r1/codeforces-cots", split="train[:32]")
    train_dataset = train_dataset.remove_columns("prompt")

    model_id = "google/gemma-3-1b-it"
    training_args = SFTConfig(
        output_dir=f"{model_id}-codeforces-SFT",
        bf16=False,
        max_length=512,
        per_device_train_batch_size=1,
        max_steps=1,
    )

    # Load model and tokenizer
    model = AutoModelForCausalLM.from_pretrained(model_id, attn_implementation="eager")
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    # Train model
    trainer = SFTTrainer(
        args=training_args,
        model=model,
        train_dataset=train_dataset,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.end()


if __name__ == "__main__":
    main()
