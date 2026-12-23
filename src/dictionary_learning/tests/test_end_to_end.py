from dictionary_learning.training import trainSAE
from dictionary_learning.dl_trainers.standard import StandardTrainer
from dictionary_learning.dl_trainers.top_k import TopKTrainer, AutoEncoderTopK
from dictionary_learning.utils import (
    hf_dataset_to_generator,
    get_nested_folders,
    load_dictionary,
)
from dictionary_learning.buffer import ActivationBuffer
from dictionary_learning.dictionary import (
    AutoEncoder,
    GatedAutoEncoder,
    AutoEncoderNew,
    JumpReluAutoEncoder,
)
from dictionary_learning.evaluation import evaluate

from buffer import make_subsampling_load_buffer

from itertools import product
import os
import json
import random

import torch as t
from nnsight import LanguageModel

EXPECTED_RESULTS = {
    "AutoEncoderTopK": {
        "l2_loss": 4.362327718734742,
        "l1_loss": 50.94957427978515,
        "l0": 40.0,
        "frac_variance_explained": 0.9578053653240204,
        "cossim": 0.9478691875934601,
        "l2_ratio": 0.9478908002376556,
        "relative_reconstruction_bias": 0.999762898683548,
        "loss_original": 3.3361297130584715,
        "loss_reconstructed": 3.8404462814331053,
        "loss_zero": 13.251659297943116,
        "frac_recovered": 0.948982036113739,
        "frac_alive": 0.99951171875,
    },
    "AutoEncoder": {
        "l2_loss": 6.822444677352905,
        "l1_loss": 19.382131576538086,
        "l0": 37.45087890625,
        "frac_variance_explained": 0.8993501663208008,
        "cossim": 0.8791120409965515,
        "l2_ratio": 0.74552041888237,
        "relative_reconstruction_bias": 0.9595054805278778,
        "loss_original": 3.3361297130584715,
        "loss_reconstructed": 5.208198881149292,
        "loss_zero": 13.251659297943116,
        "frac_recovered": 0.8106247961521149,
        "frac_alive": 0.99658203125,
    },
}

DEVICE = "cuda:0"
SAVE_DIR = "./test_data"
MODEL_NAME = "EleutherAI/pythia-70m-deduped"
RANDOM_SEED = 42
LAYER = 3
DATASET_NAME = "monology/pile-uncopyrighted"

EVAL_TOLERANCE = 0.01


def test_sae_training():
    """End to end test for training an SAE. Takes ~2 minutes on an RTX 3090.
    This isn't a nice suite of unit tests, but it's better than nothing.
    I have observed that results can slightly vary with library versions. For full determinism,
    use pytorch 2.5.1 and nnsight 0.3.7."""

    random.seed(RANDOM_SEED)
    t.manual_seed(RANDOM_SEED)

    # model = LanguageModel(MODEL_NAME, dispatch=True, device_map=DEVICE)

    context_length = 128
    llm_batch_size = 512  # Fits on a 24GB GPU
    sae_batch_size = 8192
    num_contexts_per_sae_batch = sae_batch_size // context_length

    num_inputs_in_buffer = num_contexts_per_sae_batch * 20

    num_tokens = 10_000_000

    # sae training parameters
    k = 40
    expansion_factor = 8

    steps = int(num_tokens / sae_batch_size)  # Total number of batches to train
    save_steps = None
    warmup_steps = 1000  # Warmup period at start of training and after each resample
    resample_steps = None

    # standard sae training parameters
    learning_rate = 3e-4

    # topk sae training parameters
    decay_start = None
    auxk_alpha = 1 / 32

    activation_dim = 512  # model.config.hidden_size

    # create the list of configs
    trainer_configs = []
    trainer_configs.extend(
        [
            {
                "trainer": TopKTrainer,
                "dict_class": AutoEncoderTopK,
                "lr": None,
                "activation_dim": activation_dim,
                "dict_size": expansion_factor * activation_dim,
                "k": k,
                "auxk_alpha": auxk_alpha,  # see Appendix A.2
                "warmup_steps": 0,
                "decay_start": decay_start,  # when does the lr decay start
                "steps": steps,  # when when does training end
                "seed": RANDOM_SEED,
                # "wandb_name": f"TopKTrainer-{MODEL_NAME}-{submodule_name}",
                "device": DEVICE,
                "layer": LAYER,
                "lm_name": MODEL_NAME,
                # "submodule_name": submodule_name,
            },
        ]
    )
    # trainer_configs.extend(
    #     [
    #         {
    #             "trainer": StandardTrainer,
    #             "dict_class": AutoEncoder,
    #             "activation_dim": activation_dim,
    #             "dict_size": expansion_factor * activation_dim,
    #             "lr": learning_rate,
    #             "l1_penalty": sparsity_penalty,
    #             "warmup_steps": warmup_steps,
    #             "sparsity_warmup_steps": None,
    #             "decay_start": decay_start,
    #             "steps": steps,
    #             "resample_steps": resample_steps,
    #             "seed": RANDOM_SEED,
    #             "wandb_name": f"StandardTrainer-{MODEL_NAME}-{submodule_name}",
    #             "layer": LAYER,
    #             "lm_name": MODEL_NAME,
    #             "device": DEVICE,
    #             "submodule_name": submodule_name,
    #         },
    #     ]
    # )

    print(f"len trainer configs: {len(trainer_configs)}")
    output_dir = f"{SAVE_DIR}/testing"

    activation_buffer = make_subsampling_load_buffer(device="cuda:0")

    trainSAE(
        data=activation_buffer,
        trainer_configs=trainer_configs,
        steps=steps,
        save_steps=save_steps,
        save_dir=output_dir,
    )

    folders = get_nested_folders(output_dir)

    assert len(folders) == 1

    for folder in folders:
        dictionary, config = load_dictionary(folder, DEVICE)

        assert dictionary is not None
        assert config is not None


def test_evaluation():
    random.seed(RANDOM_SEED)
    t.manual_seed(RANDOM_SEED)

    # model = LanguageModel(MODEL_NAME, dispatch=True, device_map=DEVICE)
    ae_paths = get_nested_folders(SAVE_DIR)

    context_length = 128
    llm_batch_size = 100
    sae_batch_size = 4096
    n_batches = 10
    buffer_size = 256
    io = "out"

    # generator = hf_dataset_to_generator(DATASET_NAME)
    # submodule = model.gpt_neox.layers[LAYER]

    # input_strings = []
    # for i, example in enumerate(generator):
    #     input_strings.append(example)
    #     if i > buffer_size * n_batches:
    #         break

    for ae_path in ae_paths:

        dictionary, config = load_dictionary(ae_path, DEVICE)
        # dictionary = dictionary.to(dtype="cuda:0")

        activation_dim = config["trainer"]["activation_dim"]
        context_length = 128

        activation_buffer = make_subsampling_load_buffer(device="cuda:0")

        eval_results = evaluate(
            dictionary,
            activation_buffer,
            context_length,
            llm_batch_size,
            io=io,
            device=DEVICE,
            n_batches=n_batches,
        )

        print(eval_results)

        # dict_class = config["trainer"]["dict_class"]
        # expected_results = EXPECTED_RESULTS[dict_class]

        # max_diff = 0
        # max_diff_percent = 0
        # for key, value in expected_results.items():
        #     diff = abs(eval_results[key] - value)
        #     max_diff = max(max_diff, diff)
        #     max_diff_percent = max(max_diff_percent, diff / value)

        # print(f"Max diff: {max_diff}, max diff %: {max_diff_percent}")
        # assert max_diff < EVAL_TOLERANCE


def test_hyperparameters():
    random.seed(RANDOM_SEED)
    t.manual_seed(RANDOM_SEED)

    sae_batch_size = 8192

    num_tokens = 100_000_000
    steps = num_tokens // sae_batch_size  # Total number of batches to train
    save_steps = None

    # ~16K, ~32K, ~64K, ~128K
    all_expansion_factor = [32, 64, 128, 256]
    all_k = [10, 20, 40, 80, 160]
    all_learning_rate = [None, 1e-4, 3e-4, 7e-4, 1e-5, 3e-5, 7e-5]
    all_warmup_steps = [0, 1000]
    param_iter = product(
        all_learning_rate, all_warmup_steps, all_k, all_expansion_factor
    )

    # topk sae training parameters
    auxk_alpha = 1 / 32

    activation_dim = 512  # model.config.hidden_size

    # create the list of configs
    trainer_configs = []

    for params in param_iter:
        learning_rate, warmup_steps, k, expansion_factor = params
        trainer_configs.extend(
            [
                {
                    "trainer": TopKTrainer,
                    "dict_class": AutoEncoderTopK,
                    "lr": learning_rate,
                    "activation_dim": activation_dim,
                    "dict_size": expansion_factor * activation_dim,
                    "k": k,
                    "auxk_alpha": auxk_alpha,  # see Appendix A.2
                    "warmup_steps": warmup_steps,
                    "decay_start": None,  # when does the lr decay start
                    "steps": steps,  # when when does training end
                    "seed": None,
                    "device": DEVICE,
                    "layer": LAYER,
                    "lm_name": MODEL_NAME,
                },
            ]
        )

    config_batch_size = 16
    config_batches = []
    batch_i = 0
    while batch_i < len(trainer_configs):
        next_batch_i = batch_i + config_batch_size
        batch = trainer_configs[batch_i:next_batch_i]
        config_batches.append(batch)
        batch_i = next_batch_i

    print()
    print(f"len trainer configs: {len(trainer_configs)}")
    print(f"number of batches: {len(config_batches)}")
    print()

    for b_i, config_batch in enumerate(config_batches):

        output_dir = f"{SAVE_DIR}/hyper_sweep_{b_i}"

        # if training stoped part way, make sure to delete the partial folder for the failed run
        if output_dir is not None:
            if os.path.isdir(output_dir):
                print(f"batch already complted. dir exits: {output_dir}")
                continue

        activation_buffer = make_subsampling_load_buffer(device="cuda:0")

        trainSAE(
            data=activation_buffer,
            trainer_configs=config_batch,
            steps=steps,
            save_steps=save_steps,
            save_dir=output_dir,
        )

    # folders = get_nested_folders(output_dir)

    # assert len(folders) == len(trainer_configs)

    # for folder in folders:
    #     dictionary, config = load_dictionary(folder, DEVICE)

    #     assert dictionary is not None
    #     assert config is not None
