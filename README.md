# RWKV Infinite Context trainer

> If you are new to RWKV, it would be better to find out more about us via our wiki first here: https://wiki.rwkv.com/

RWKV trainer with
- no training context limit (via BPTT)
- deepspeed 3
- HF dataset integration

## Branch guide

This repository now has multiple workflow branches for different RWKV world vocab setups.

If you are reading this on branch `rwkv-vocab-v20250609`, this branch is the RWKV-v6 ChatML / SFT workflow built around the `rwkv_vocab_v20250609` special-token design, but using a compatibility vocab file that preserves the old text-format trie tokenizer file layout.

The main practical branches are:

- `rwkv-vocab-v20230424`
  - Uses `rwkv_vocab_v20230424.txt`
  - Uses the legacy world-vocab convention where `EOD/PAD = 0`
  - Best if you want to stay fully aligned with older RWKV world-vocab training setups
- `rwkv-vocab-v20250609`
  - Uses `rwkv_vocab_v20250609_compat.txt`
  - Uses ChatML-style special tokens:
    - `<|im_start|>` = `65530`
    - `<|im_end|>` = `65531`
    - `<|endoftext|>` = `65532`
  - Uses `EOD = PAD = 65532`
  - Intended for ChatML-style SFT data construction and packing

Important: this branch does not use the raw bytes-format `rwkv_vocab_v20250609.txt` directly. Instead it uses:

- [RWKV-v6/src/dataflow/rwkv_vocab_v20250609_compat.txt](/D:/fsdownload/RWKV-infctx-trainer-dev/RWKV-v6/src/dataflow/rwkv_vocab_v20250609_compat.txt)

That file was created by copying the old `rwkv_vocab_v20230424.txt` text format and appending the 3 new ChatML tokens, so it remains compatible with the existing trie tokenizer loader while still recognizing the new special tokens correctly.

## This branch changes

Compared with the old-vocab branch and the earlier default behavior, this branch changes the following:

- Default world vocab for the new workflow is `./rwkv_vocab_v20250609_compat.txt`
- Default world `endoftext` token id for this workflow is `65532`
- `SimpleRWKV` decode/inference path for `vocab_size == 65536` now uses the compat vocab file
- `preload_datapath.py` was wrapped in `main()` and guarded with `if __name__ == "__main__": freeze_support(); main()`
  - This fixes Windows local preload failure caused by `datasets` multiprocessing under spawn mode
  - This does not change Linux behavior in a harmful way
- Dataset packing now inserts `<|endoftext|>` between packed samples only when needed
  - If a sample already ends with `<|endoftext|>`, it will not insert a duplicate separator
- Dataloader padding now uses the configured pad token id instead of hardcoded token `0`
  - On this branch that means padding is also `65532`
- Added regression tests for tokenizer compatibility, ChatML formatting, packing, padding, dataloader wiring, and preload entrypoint behavior

## Data format on this branch

This branch is designed for ChatML-like SFT data such as:

```text
<|im_start|>System: You are a helpful assistant.<|im_end|>
<|im_start|>User: hello<|im_end|>
<|im_start|>Assistant: hi<|im_end|>
<|endoftext|>
```

The current intended behavior is:

- `system` and `user` content are masked out from loss by default
- `assistant` content is learned
- role prefixes such as `<|im_start|>User: ` are kept in the sequence
- each turn suffix is usually `<|im_end|>\n`
- each sample ends with `<|endoftext|>`
- when multiple samples are packed together, sample boundaries are separated by a single `<|endoftext|>`

In other words, the branch assumes:

- stop / boundary token: `<|endoftext|>`
- pack separator: `<|endoftext|>`
- pad token: `<|endoftext|>`

## Recommended files on this branch

Use these files as the branch reference:

- Example config: [config-rwkv-v20250609-chatml-example.yaml](/D:/fsdownload/RWKV-infctx-trainer-dev/config-rwkv-v20250609-chatml-example.yaml)
- Compat vocab: [RWKV-v6/src/dataflow/rwkv_vocab_v20250609_compat.txt](/D:/fsdownload/RWKV-infctx-trainer-dev/RWKV-v6/src/dataflow/rwkv_vocab_v20250609_compat.txt)
- Data pipeline: [RWKV-v6/src/data.py](/D:/fsdownload/RWKV-infctx-trainer-dev/RWKV-v6/src/data.py)
- World tokenizer: [RWKV-v6/src/dataflow/trie_tokenizer.py](/D:/fsdownload/RWKV-infctx-trainer-dev/RWKV-v6/src/dataflow/trie_tokenizer.py)
- Preload entrypoint: [RWKV-v6/preload_datapath.py](/D:/fsdownload/RWKV-infctx-trainer-dev/RWKV-v6/preload_datapath.py)

## Recommended workflow for this branch

Use the `RWKV-v6` directory for this branch workflow.

### 1. Prepare config

Start from:

- [config-rwkv-v20250609-chatml-example.yaml](/D:/fsdownload/RWKV-infctx-trainer-dev/config-rwkv-v20250609-chatml-example.yaml)

Key settings on this branch are:

- `tokenizer: world`
- `world_vocab_file: "./rwkv_vocab_v20250609_compat.txt"`
- `world_add_endoftext_token: true`
- `world_endoftext_token_id: 65532`
- `conversation_format: 'sender'`
- `conversation_input_key_map: {'content': "<|im_start|>{sender}: "}`
- `conversation_sender_suffix: {'system': "<|im_end|>\n", 'user': "<|im_end|>\n", 'assistant': "<|im_end|>\n"}`
- `conversation_end_of_conversation: "<|endoftext|>"`
- `packing_enable: True`

### 2. Preload dataset

From `RWKV-v6`:

```sh
python3 preload_datapath.py ../config-rwkv-v20250609-chatml-example.yaml
```

Linux is still the recommended training environment.

Windows note:

- full DeepSpeed training is still not the target environment
- but local `preload_datapath.py` testing now works after the `freeze_support()` fix

### 3. Train

From `RWKV-v6`:

```sh
python3 lightning_trainer.py fit -c ../config-rwkv-v20250609-chatml-example.yaml
```

### 4. Validate the branch test coverage

From repository root:

```sh
python -m pytest tests
```

Useful coverage command:

```sh
python -m pytest tests --cov=src.data --cov=src.dataflow.trie_tokenizer --cov=preload_datapath --cov=src.model --cov-report=term-missing
```

Current status for this branch work:

- full test result: `14 passed`
- changed-line coverage for the branch modifications: `100%`
- overall file coverage is intentionally lower because `src.model.py` and `src.data.py` contain large amounts of legacy code outside this branch's modified surface area

## Which branch should I use?

Use `rwkv-vocab-v20230424` if:

- you want the older RWKV world vocab behavior
- you want `EOD/PAD = 0`
- your existing datasets and checkpoints already assume the old world vocab setup

Use `rwkv-vocab-v20250609` if:

- you want ChatML-style SFT formatting
- you want `<|im_start|> / <|im_end|> / <|endoftext|>` as real special tokens
- you want packing and padding to respect the new `<|endoftext|> = 65532` boundary convention
- you want the compatibility-vocab approach without relying on the raw bytes-format vocab file

With this implementation you can train on arbitrarily long context within (near) constant VRAM consumption; this increasing should be, about 2MB per 1024/2048 tokens (depending on your chosen `ctx_len`, with RWKV 7B as an example) in the training sample, which will enable training on sequences over 1M tokens.

The training code is by the way tremendously refactored into using PyTorch 2.0, Lightning 2.0 and DeepSpeed 2.0, and the starting script now relies on LightningCLI so you will see the [config-example.yaml](RWKV-v4neo/config-example.yaml) containing all the switches, mostly standard ones that Lightning processes by itself. And new ones for RWKV and the dataset parser.

To use this repo, go into `RWKV-v4neo` directory and do

```sh
python3 lightning_trainer.py fit -c {your_config}.yaml
```

Remember to modify the configuration for your own need. 

See [RWKV-v4neo/config-example.yaml](./RWKV-v4neo/config-example.yaml) for documentation on the various options

> NOTE: Due to current incomplete implementation, without state gradient, bptt_truncate is forced to be true

## Environment setup

> Note: There is a known issue with CUDA 12.0 and multi-gpu at this point of writing. Upgrade to CUDA 12.1 or 12.2 atleast Or downgrade to 11.8

The following venv setup using conda, modify for your use case respectively

```shell
# ninja-build is required for the new trainer
sudo apt-get install ninja-build

# Update conda & its package listings
conda update conda

# Virtual env, with python 3.10
# python 3.11 have issues with torch.compile / h100s
# and if you want to use 3.11, you will need to do a nightly build install
conda create -n rwkv-infctx python=3.11 pip
conda activate rwkv-infctx

# Install pytorch (>=2.1.2)
conda install -y pytorch==2.1.2 torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia
python -m pip install lightning==2.1.3 deepspeed==0.12.6

# Currently for torch.compile + 3.11 to work, for some platform, you will need the nightly build
# if so you may need to try the following instead - this is considered highly "unstable"
# ---
# conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch-nightly -c nvidia
# python -m pip install lightning==2.0.5 deepspeed==0.10.0

# Verify your pytorch version 
python -c "import torch; print(torch.__version__)"

# Install all the other various dependencies
# PS: We use python -m pip, instead of pip directly, as it resolve issues with venv not loading the right pip
python -m pip install datasets transformers 
python -m pip install ninja numexpr jsonargparse 'jsonargparse[signatures]'
python -m pip install lm-dataformat ftfy sentencepiece tokenizers wandb

# Optional dependencies, useful for running notebooks, etc
python -m pip install papermill
```

Alternatively you could use the requirements.txt (this may not install pytorch-cuda properly, and is found to be **not compatible** with conda environments)

```shell
python3 -m pip install -r requirements.txt
```

> Due to issues with [deepspeed on windows](https://github.com/microsoft/DeepSpeed/issues/2427). Only linux environments are supported. WSl2 with windows is not recommended, due to heavy performance penalities in the process (cannot use deepspeed offload, ~50% slower)

## Overall training process

- Either init a new model, or download an existing model
    - To initialize a new model use `python3 ./init_model.py --n_layer {number-of-layers} --n_embd {embedding-size} --vocab_size {vocab-size/neox/world} --skip-if-exists ../model/file/path.pth`
- Setup the [config.yaml](./RWKV-v4neo/config-example.yaml) file, customized for your foundation model / finetune use case
- Preload the dataset using the `python3 preload_datapath.py {you-config}.yaml`
- Start the training process `python3 lightning_trainer.py fit -c {your_config}.yaml`
- Export the checkpoint after training is complete with `python3 export_checkpoint.py ../path/to/checkpoint/last.ckpt/ ../path/to/export/model.pth`
- optional, run the dragon prompt as a quick sanity check `python3 dragon_test.py ../path/to/export/model.pth`

In summary with code, from the trainer directory (eg. RWKV-v4neo)

```shell
# Initialize the blank model (or download a pretrained model)
python3 init_model.py --n_layer {number-of-layers} --n_embd {embedding-size} --vocab_size {vocab-size/neox/world} --skip-if-exists ../model/file/path.pth

# Preload your dataset
python3 preload_datapath.py {you-config}.yaml

# Run the training process
python3 lightning_trainer.py fit -c {your_config}.yaml

# Export the checkpoint to model code
python3 export_checkpoint.py ../path/to/checkpoint/last.ckpt/ ../path/to/export/model.pth

# Quick test the model with the dragon prompt
python3 dragon_test.py ../path/to/export/model.pth

# @TODO, convert the model to bf16 format (instead of the huge fp32 format now)
#        for now you will have to use the RWKV pip package to do this with python code: 
#        https://pypi.org/project/rwkv/
```

## Examples of configuration files

You can find the following notebook/examples at the following ...
- fully annotation of various configs at [./RWKV-v4neo/config-example.py](./RWKV-v4neo/config-example.py)
- minimal config example at [./RWKV-v4neo/config-example.py](./RWKV-v4neo/config-example.py)
- [configuration / notebooks for various dataset usecases here](./notebook/dataset-config/)
- @TODO: training scenerios specific examples

For configuration issues, please review through the examples listed above first, before asking questions on discord.

You can find the training channel on our discord here: https://discord.com/channels/992359628979568762/992362252269256815

## Important notes on infctx lightning trainer

- Ensure your host is not running cuda 12.0 (use either 11.8, or >=12.1), as this is known to have freeze issues
- When resuming from checkpoint, the estimated time is inaccurate. See: https://github.com/Lightning-AI/lightning/issues/18220
- Note that some terms are confusing, so this is a quick glossary
   - a `step` in the progress bar below, means 1 data sample PER GPU. 
   - a classic transformer batch is a `trainer/global_step` in wandb
   - a `substep` in wandb means a single data sample. 
   -`(accumulate_gradiant_batch * gpu count) substeps = 1 trainer/global_step`

## Should I use the official RWKV-LM trainer or the infctx trainer?

Generally if your training a foundation model from scratch - with a fixed context size, and you need the absolute highest throughput across multiple nodes (ie. 10 nodes filled with A100 servers), the [official trainer](https://github.com/BlinkDL/RWKV-LM) would perform much better (ie 2x faster depending on the settings)

If you need deepspeed 3 support, or you deal with dynamic datasets, this trainer is much more flexible, for nearly all other use cases. 

Overtime as we optimize the infctx trainer, the gap to the official trainer should shrink, however this is not the highest priority (infctx working > absolute speed)

## Some long term architecture goals

- CUDA should be optional
    - Moving forward, this allows us to potentially train (even if its at a perf cost) on other architectures like AMD ROCM, TPU, or Apple M1 architecture.
- No dependency on the official RWKV pip package
    - This is an intentional choice, to help facilitate easy iteration on model architecture in `#rwkv-x` development. So that the entire train-test-validation of design changes can be done in this repository.

## Existing limitations

The following features are not yet supported (that may exist in [blinks original repo](https://github.com/BlinkDL/RWKV-LM))
- numpy file dataset
- model resize weights (init from smaller to bigger model)
- helper script to add new tokens to existing model
- torch compile is NOT supported, as this has been unstable on nightly build
- LoRA is not yet supported, use [https://github.com/blealtan/RWKV-LM-LoRA](https://github.com/blealtan/RWKV-LM-LoRA) instead for now

## Designated maintainer

[@picocreator](https://github.com/PicoCreator) - is the current maintainer of the project, you can ping him on the RWKV discord if you have any questions on this project

## Credits (for v4neo and v5 code)

- The bulk of the first infctx trainer was originally rewritten by [@Blealtan](https://github.com/Blealtan/) at : [https://github.com/Blealtan/RWKV-LM-LoRA/tree/dev-infctx](https://github.com/Blealtan/RWKV-LM-LoRA/tree/dev-infctx)
- RWKV-LM and the original trainer code is credited to [@BlinkDL](https://github.com/BlinkDL) at : [https://github.com/BlinkDL/RWKV-LM](https://github.com/BlinkDL/RWKV-LM)
- Special credit to @Yuzaboto and @bananaman via our RWKV discord, whose assistance was crucial to help debug and fix the repo to work with RWKVv4 and RWKVv5 code respectively.
- [@picocreator](https://github.com/PicoCreator) for getting the project feature complete for RWKV mainline release

## Special thanks
- PyTorch Lightning team @lantiga and @Adrian via Pytorch LIghtning AI discord - who assisted in clarifying questions on pytorch lightning

> This project was intentionally a hard fork, as it has too many conflicting changes to the official RWKV-LM repo
