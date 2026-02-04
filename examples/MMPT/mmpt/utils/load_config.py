# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import os
import omegaconf
from omegaconf import OmegaConf


def load_config(args=None, config_file=None, overwrite_fairseq=False):
    """TODO (huxu): move fairseq overwrite to another function."""
    if args is not None:
        config_file = args.taskconfig
    
    # Load config và ép tắt chế độ strict ngay lập tức
    config = recursive_config(config_file)
    OmegaConf.set_struct(config, False)

    # Sử dụng .get() để tránh lỗi Missing key
    dataset_config = config.get("dataset", {})
    subsampling = dataset_config.get("subsampling")

    if subsampling is not None:
        # Truy cập an toàn vào fairseq.dataset.batch_size
        fairseq_config = config.get("fairseq", {})
        fs_dataset = fairseq_config.get("dataset", {})
        batch_size = fs_dataset.get("batch_size", 128) // subsampling
        
        print(
            "adjusting batch_size to {} due to subsampling {}.".format(
                batch_size, subsampling
            )
        )
        if "fairseq" in config and "dataset" in config.fairseq:
            config.fairseq.dataset.batch_size = batch_size

    # Logic kiểm tra chế độ test an toàn
    train_for_test = dataset_config.get("train_for_test", False)
    split = dataset_config.get("split")
    is_test = train_for_test or (split is not None and split == "test")

    if not is_test:
        checkpoint_config = config.get("fairseq", {}).get("checkpoint", {})
        if (
            checkpoint_config is None
            or checkpoint_config.get("save_dir") is None
        ):
            raise ValueError("fairseq save_dir or save_path must be specified.")

        save_dir = checkpoint_config.save_dir
        os.makedirs(save_dir, exist_ok=True)
        
        common_config = config.get("fairseq", {}).get("common", {})
        if common_config.get("tensorboard_logdir") is not None:
            tb_run_dir = suffix_rundir(
                save_dir, common_config.tensorboard_logdir
            )
            config.fairseq.common.tensorboard_logdir = tb_run_dir
            print(
                "update tensorboard_logdir as", config.fairseq.common.tensorboard_logdir
            )
        os.makedirs(save_dir, exist_ok=True)
        OmegaConf.save(config=config, f=os.path.join(save_dir, "config.yaml"))

    if overwrite_fairseq and config.get("fairseq") is not None and args is not None:
        # flatten fields.
        for group in config.fairseq:
            for field in config.fairseq[group]:
                # print("overwrite args." + field, "as", config.fairseq[group][field])
                # Sử dụng getattr/setattr an toàn
                if hasattr(args, field):
                    setattr(args, field, config.fairseq[group][field])
    
    # CHỐT CHẶN CUỐI CÙNG: Tắt struct mode lần nữa trước khi trả về
    OmegaConf.set_struct(config, False)
    return config


def recursive_config(config_path):
    """allows for stacking of configs in any depth."""
    config = OmegaConf.load(config_path)
    # Tắt struct mode ngay khi load
    OmegaConf.set_struct(config, False)
    
    # Dùng .get() thay vì truy cập trực tiếp
    if config.get("includes") is not None:
        includes = config.includes
        config.pop("includes")
        base_config = recursive_config(includes)
        config = OmegaConf.merge(base_config, config)
        # Sau khi merge, thuộc tính struct có thể bị reset, cần set lại
        OmegaConf.set_struct(config, False)
        
    return config


def suffix_rundir(save_dir, run_dir):
    max_id = -1
    # Kiểm tra xem thư mục có tồn tại không trước khi listdir
    if os.path.exists(save_dir):
        for search_dir in os.listdir(save_dir):
            if search_dir.startswith(run_dir):
                splits = search_dir.split("_")
                cur_id = int(splits[1]) if len(splits) > 1 else 0
                max_id = max(max_id, cur_id)
    return os.path.join(save_dir, run_dir + "_" + str(max_id + 1))


def overwrite_dir(config, replace, basedir):
    for key in config:
        if isinstance(config[key], str) and config[key].startswith(basedir):
            config[key] = config[key].replace(basedir, replace)
        if isinstance(config[key], omegaconf.dictconfig.DictConfig):
            overwrite_dir(config[key], replace, basedir)