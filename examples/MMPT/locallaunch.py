import argparse
import os
import sys
import warnings
from omegaconf import OmegaConf
from mmpt.utils import recursive_config, overwrite_dir
from mmpt_cli.localjob import LocalJob

# Tắt cảnh báo rác
warnings.filterwarnings("ignore")
os.environ["PF_INFO_LOGGING"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

class JobLauncher(object):
    JOB_CONFIG = { "local": LocalJob }

    def __init__(self, yaml_file):
        self.yaml_file = yaml_file
        job_key = "local"
        if yaml_file.endswith(".yaml"):
            config = recursive_config(yaml_file)
            if config.get("task_type") is not None:
                job_key = config.task_type.split("_")[0]
        else:
            raise ValueError("unknown extension:", yaml_file)
        self.job_key = job_key

    def __call__(self, job_type=None, dryrun=False):
        if job_type is not None:
            self.job_key = job_type.split("_")[0]
        print(f"🚀 [Launcher] Processing: {os.path.basename(self.yaml_file)}")
        job = JobLauncher.JOB_CONFIG[self.job_key](self.yaml_file, job_type=job_type, dryrun=dryrun)
        return job.submit()

class Pipeline(object):
    def __init__(self, fn):
        self.run_yamls = [] 
        
        if fn.endswith(".py"):
            self.backend = "python"; self.run_yamls = [fn]; return

        job_config = recursive_config(fn)
        
        # --- [SAFETY FIX v3] Ép kiểu base_dir thành chuỗi ngay lập tức ---
        # Dù YAML không có key, hay là null, nó đều thành "" (chuỗi rỗng)
        raw_base_dir = job_config.get("base_dir")
        safe_base_dir = raw_base_dir if raw_base_dir is not None else ""
        # -----------------------------------------------------------------

        # LOGIC 1: Nếu là Job Train đơn lẻ (không có base_dir) -> Chạy ngay
        # (Kiểm tra: nếu safe_base_dir là chuỗi rỗng thì return luôn)
        if not safe_base_dir: 
            self.run_yamls = [fn]
            return

        # LOGIC 2: Xử lý Job phức tạp (Predict/Multi-task)
        
        # Lấy project_dir an toàn
        raw_p_dir = job_config.get("project_dir")
        safe_p_dir = raw_p_dir if raw_p_dir is not None else ""
        
        self.project_dir = os.path.join("projects", safe_p_dir)
        self.run_dir = os.path.join("runs", safe_p_dir)

        # Xử lý danh sách task (run_task)
        if job_config.get("run_task") is not None:
            run_yamls = []
            for stage in job_config.run_task:
                if OmegaConf.is_list(stage):
                    stage_yamls = [os.path.join(self.project_dir, t) for t in stage]
                    run_yamls.append(stage_yamls)
                else:
                    run_yamls.append(os.path.join(self.project_dir, stage))
            self.run_yamls = run_yamls
            
        # Xử lý override config (task_group)
        configs_to_save = self._overwrite_task(job_config, safe_base_dir)
        self._save_configs(configs_to_save)

        # Fallback: Nếu không sinh ra task nào -> Chạy chính file config đó
        if not self.run_yamls:
            self.run_yamls = [fn]

    def __getitem__(self, idx):
        yaml_files = self.run_yamls[idx]
        return [JobLauncher(f) for f in (yaml_files if isinstance(yaml_files, list) else [yaml_files])]

    def __len__(self): return len(self.run_yamls)

    def _save_configs(self, configs):
        os.makedirs(self.project_dir, exist_ok=True)
        for f, cfg in configs.items(): OmegaConf.save(config=cfg, f=f)

    # [FIX] Truyền safe_base_dir từ __init__ vào để không phải get lại
    def _overwrite_task(self, job_config, safe_base_dir):
        configs = {}
        # Dùng luôn safe_base_dir đã xử lý ở trên
        base_p = os.path.join("projects", safe_base_dir)
        base_r = os.path.join("runs", safe_base_dir)
        
        if job_config.get("task_group"):
            for grp in job_config.task_group:
                ovr = job_config.task_group[grp]
                tasks = ovr.pop("task_list", None)
                if tasks:
                    for f in tasks:
                        cfg = recursive_config(os.path.join(base_p, f))
                        if ovr: cfg = OmegaConf.merge(ovr, cfg)
                        overwrite_dir(cfg, self.run_dir, basedir=base_r)
                        configs[os.path.join(self.project_dir, f)] = cfg
        return configs

def main(args):
    job_type = args.jobtype if args.jobtype else None
    pipelines = [Pipeline(fn) for fn in args.yamls.split(",")]
    for p in pipelines:
        if hasattr(p, "run_yamls") and len(p) > 0:
            items = p[0] if isinstance(p[0], list) else p
            if not isinstance(items, list): items = [items]
            for item in items:
                if isinstance(item, list):
                    for j in item: j(job_type=job_type, dryrun=args.dryrun)
                else:
                    item(job_type=job_type, dryrun=args.dryrun)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("yamls", type=str)
    parser.add_argument("--dryrun", action="store_true")
    parser.add_argument("--jobtype", type=str, default="")
    main(parser.parse_args())