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


def extract_solution(solution_str):
    return remove_boxed(last_boxed_only_string(solution_str))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default="datasets/math")
    parser.add_argument("--hdfs_dir", default=None)
    parser.add_argument("--seed", type=int, default=42, help="Random seed for shuffling the dataset")

    args = parser.parse_args()

    # 'lighteval/MATH' is no longer available on huggingface.
    # Use mirror repo: DigitalLearningGmbH/MATH-lighteval
    data_source = "DigitalLearningGmbH/MATH-lighteval"
    print(f"Loading the {data_source} dataset from huggingface...", flush=True)
    dataset = datasets.load_dataset(data_source, trust_remote_code=True)
    
    # Use MATH-500 as test dataset instead of the test split of MATH-lighteval which is too big (5000 examples).
    test_source = "HuggingFaceH4/MATH-500"
    print(f"Loading the {test_source} dataset from huggingface...", flush=True)
    test_dataset = datasets.load_dataset(test_source, trust_remote_code=True)

    train_dataset = dataset["train"]
    test_dataset = test_dataset["test"]

    instruction_following = "Let's think step by step and output the final answer within \\boxed{}."
        
    # add a row to each data item that represents a unique id
    def make_map_fn(split, source):
        def process_fn(example, idx):
            question = example.pop("problem")
            question = question + " " + instruction_following
            answer = example.pop("solution")
            solution = extract_solution(answer)
            data = {
                "data_source": source,
                "prompt": [{"role": "user", "content": question}],
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": solution},
                "extra_info": {"split": split, "index": idx},
            }
            return data

        return process_fn

    train_dataset = train_dataset.map(function=make_map_fn("train", data_source), with_indices=True)
    test_dataset = test_dataset.map(function=make_map_fn("test", test_source), with_indices=True)

    local_dir = args.local_dir
    hdfs_dir = args.hdfs_dir
    
    # Shuffle the dataset with a fixed seed
    train_dataset = train_dataset.shuffle(seed=args.seed)
    test_dataset = test_dataset.shuffle(seed=args.seed)
    # train_subset_1k = train_dataset.select(range(min(10, len(train_dataset))))

    train_dataset.to_parquet(os.path.join(local_dir, "train.parquet"))
    test_dataset.to_parquet(os.path.join(local_dir, "test.parquet"))
    # train_subset_1k.to_parquet(os.path.join(local_dir, "train_subset_10.parquet"))

    if hdfs_dir is not None:
        makedirs(hdfs_dir)

        copy(src=local_dir, dst=hdfs_dir)
