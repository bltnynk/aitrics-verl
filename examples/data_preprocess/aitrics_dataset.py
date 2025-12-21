# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""
Preprocess the MATH-lighteval dataset to parquet format
"""

import argparse
import os

import datasets

from verl.utils.hdfs_io import copy, makedirs
from verl.utils.reward_score.math_reward import last_boxed_only_string, remove_boxed
from huggingface_hub import login
import sys

def extract_solution(solution_str):
    return remove_boxed(last_boxed_only_string(solution_str))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default="datasets/aitrics")
    parser.add_argument("--hdfs_dir", default=None)
    parser.add_argument("--seed", type=int, default=42, help="Random seed for shuffling the dataset")
    parser.add_argument("--hf_key", required=True, help="Hugging Face authentication token")


    args = parser.parse_args()
    
    try:
        # Do not print the token
        login(token=args.hf_key)
        print("Authenticated to Hugging Face hub.", flush=True)
    except Exception as e:
        print(f"Failed to authenticate to Hugging Face: {e}", file=sys.stderr)
        sys.exit(1)

    # 'lighteval/MATH' is no longer available on huggingface.
    # Use mirror repo: DigitalLearningGmbH/MATH-lighteval
    data_source = "ChuGyouk/1218-aitrics-verl"
    print(f"Loading the {data_source} dataset from huggingface...", flush=True)
    dataset = datasets.load_dataset(data_source, trust_remote_code=True)

    train_dataset = dataset["train"]
    # val_dataset = dataset["val"]
    test_dataset = dataset["test"]

    instruction_following = "Let's think step by step and output the final answer within \\boxed{}."
        
    # add a row to each data item that represents a unique id
    # def make_map_fn(split, source):
    #     def process_fn(example, idx):
    #         messages = example.pop("messages")
    #         prompt = messages[:-1]
    #         solution = int(messages[-1]["content"][-1])
    #         assert solution in [0, 1]
    #         data = {
    #             "data_source": source,
    #             "prompt": prompt,
    #             "ability": "medical",
    #             "reward_model": {"style": "rule", "ground_truth": solution},
    #             "extra_info": {"split": split, "index": idx},
    #         }
    #         return data

    #     return process_fn

    # train_dataset = train_dataset.map(function=make_map_fn("train", "aitrics-mimic3"), with_indices=True)
    # val_dataset = val_dataset.map(function=make_map_fn("val", "aitrics-mimic3"), with_indices=True)
    # test_dataset = test_dataset.map(function=make_map_fn("test", "aitrics-mimic3"), with_indices=True)

    local_dir = args.local_dir
    hdfs_dir = args.hdfs_dir
    
    # Shuffle the dataset with a fixed seed
    train_dataset = train_dataset.shuffle(seed=args.seed)
    # val_dataset = val_dataset.shuffle(seed=args.seed)
    test_dataset = test_dataset.shuffle(seed=args.seed)
    # train_subset_1k = train_dataset.select(range(min(10, len(train_dataset))))

    train_dataset.to_parquet(os.path.join(local_dir, "train.parquet"))
    # test_dataset.to_parquet(os.path.join(local_dir, "val.parquet"))
    test_dataset.to_parquet(os.path.join(local_dir, "test.parquet"))

    if hdfs_dir is not None:
        makedirs(hdfs_dir)

        copy(src=local_dir, dst=hdfs_dir)
