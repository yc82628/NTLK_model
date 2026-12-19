"""
hardware.py — Detect the machine and pick settings that fit its memory.

    python hardware.py            # show what was detected and which profile fits

main.py calls `configure()` before any heavy work. Two independent choices:

1. MEMORY PROFILE (system RAM), from a RAM budget: half the total RAM, or 75%
   of what is free right now if that is less (browsers and the OS need the
   rest).
       full      budget >= 7 GB   (16 GB+ machines)     everything as before
       standard  budget >= 4 GB   (~12 GB machines)     BERTopic fitted on a
                                                        subsample, lean UMAP
       low       budget <  4 GB   (8 GB machines)       2 workers, coarser LDA
                                                        K sweep (time), smaller
                                                        BERTopic fit
   The sample, cleaning and DistilBERT training are the SAME in every profile,
   so sentiment results are comparable across machines. Only the topic-model
   steps are approximated in standard/low (see README).

2. COMPUTE DEVICE: an NVIDIA GPU (cuda), an Apple-silicon GPU (mps) or the CPU.
   Small GPUs get smaller batches with gradient accumulation, so training sees
   the same effective batch of 16. On CPU, fine-tuning DistilBERT on 40,000
   reviews would take hours, so it trains on a capped subset with shorter
   inputs; or pass --model to reuse a model trained on a GPU machine.
"""

import os
import warnings
from contextlib import contextmanager

import config

try:
    import psutil
except ImportError:
    psutil = None


# Settings each memory profile changes (all other config values stay as set).
PROFILES = {
    "full": {
        "N_JOBS": 4,
        "LDA_K_STEP": 1,
        "BERTOPIC_FIT_SIZE": None,       # fit on every review
        "BERTOPIC_N_RUNS": 3,
        "BERTOPIC_RUN_SIZE": 10_000,
        "UMAP_LOW_MEMORY": False,
        "EMBED_BATCH_SIZE": 64,
    },
    "standard": {
        "N_JOBS": 4,
        "LDA_K_STEP": 1,
        "BERTOPIC_FIT_SIZE": 25_000,     # fit on 25k, assign the rest
        "BERTOPIC_N_RUNS": 3,
        "BERTOPIC_RUN_SIZE": 10_000,
        "UMAP_LOW_MEMORY": True,
        "EMBED_BATCH_SIZE": 32,
    },
    "low": {
        "N_JOBS": 2,
        "LDA_K_STEP": 3,                 # K = 5, 8, 11, 14, 17, 20
        "BERTOPIC_FIT_SIZE": 15_000,
        "BERTOPIC_N_RUNS": 2,
        "BERTOPIC_RUN_SIZE": 8_000,
        "UMAP_LOW_MEMORY": True,
        "EMBED_BATCH_SIZE": 16,
    },
}

# RAM budget (GB) needed for each profile, checked from the top.
PROFILE_MIN_BUDGET = [("full", 7.0), ("standard", 4.0), ("low", 0.0)]


def detect(gpu: bool = True) -> dict:
    """RAM, CPU cores and (gpu=True) the best available compute device."""
    info = {"ram_total_gb": None, "ram_free_gb": None,
            "cpu_cores": os.cpu_count() or 1,
            "device": "cpu", "gpu_name": None, "vram_gb": None}
    if psutil is not None:
        vm = psutil.virtual_memory()
        info["ram_total_gb"] = vm.total / 2**30
        info["ram_free_gb"] = vm.available / 2**30
        info["cpu_cores"] = psutil.cpu_count(logical=False) or info["cpu_cores"]

    if not gpu:
        return info
    import torch
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(device="cuda", gpu_name=props.name,
                    vram_gb=props.total_memory / 2**30)
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        info.update(device="mps", gpu_name="Apple GPU (shares system RAM)")
    return info


def ram_budget(info: dict, max_ram_gb: float = None) -> float:
    if max_ram_gb:
        return float(max_ram_gb)
    if info["ram_total_gb"] is None:
        return 4.0                      # psutil missing: assume a modest machine
    return min(info["ram_total_gb"] * 0.5, info["ram_free_gb"] * 0.75)


def choose_profile(info: dict, requested: str = "auto",
                   max_ram_gb: float = None) -> str:
    if requested != "auto":
        return requested
    budget = ram_budget(info, max_ram_gb)
    for name, need in PROFILE_MIN_BUDGET:
        if budget >= need:
            return name
    return "low"


def _device_settings(device: str, vram_gb: float = None) -> dict:
    """Batch and input-length settings for the compute device."""
    if device == "cuda":
        if vram_gb is not None and vram_gb < 4:
            return {"BATCH_SIZE": 4, "GRAD_ACCUM": 4, "PREDICT_MAX_TOKENS": 2048}
        if vram_gb is not None and vram_gb < 6:
            return {"BATCH_SIZE": 8, "GRAD_ACCUM": 2, "PREDICT_MAX_TOKENS": 4096}
        return {"BATCH_SIZE": 16, "GRAD_ACCUM": 1, "PREDICT_MAX_TOKENS": 8192}
    if device == "mps":
        return {"BATCH_SIZE": 8, "GRAD_ACCUM": 2, "PREDICT_MAX_TOKENS": 4096}
    cpu = {"BATCH_SIZE": 16, "GRAD_ACCUM": 1, "PREDICT_MAX_TOKENS": 4096}
    if config.PRETRAINED_MODEL_DIR:
        return cpu            # score-only: keep the model's own 256-token input
    # CPU training: same effective batch, but a capped, shorter run
    cpu.update(TRAIN_MAX_REVIEWS=config.CPU_TRAIN_MAX_REVIEWS,
               EVAL_MAX_REVIEWS=config.CPU_EVAL_MAX_REVIEWS,
               EPOCHS=config.CPU_EPOCHS,
               MAX_SEQ_LEN=config.CPU_MAX_SEQ_LEN)
    return cpu


def configure(profile: str = "auto", device: str = "auto",
              max_ram_gb: float = None) -> dict:
    """Detect the machine, apply profile + device settings to config, report."""
    info = detect()
    if device == "auto":
        device = info["device"]
    elif device == "cuda" and info["device"] != "cuda":
        raise SystemExit("--device cuda: no NVIDIA GPU visible to PyTorch "
                         "(run check_gpu.py).")
    elif device == "mps" and info["device"] != "mps":
        raise SystemExit("--device mps: no Apple-silicon GPU available.")

    chosen = choose_profile(info, profile, max_ram_gb)
    settings = dict(PROFILES[chosen])
    settings.update(_device_settings(device, info["vram_gb"]))
    settings["DEVICE"] = device
    settings["PROFILE"] = chosen
    if device == "cpu":
        settings["CPU_THREADS"] = info["cpu_cores"]
    for key, value in settings.items():
        setattr(config, key, value)

    if device == "cpu":
        import torch
        torch.set_num_threads(info["cpu_cores"])

    ram = (f"{info['ram_total_gb']:.0f} GB RAM ({info['ram_free_gb']:.1f} GB free)"
           if info["ram_total_gb"] else "RAM unknown (pip install psutil)")
    gpu = (f"{info['gpu_name']}" + (f", {info['vram_gb']:.0f} GB VRAM"
                                     if info["vram_gb"] else "")
           if info["gpu_name"] else "no GPU")
    why = ("chosen with --profile" if profile != "auto" else
           f"RAM budget {ram_budget(info, max_ram_gb):.1f} GB"
           + (" (--max-ram)" if max_ram_gb else ""))
    print(f"[HW] {ram} | {info['cpu_cores']} CPU cores | {gpu}")
    print(f"[HW] Memory profile: {chosen} ({why}) | device: {device}")
    if chosen != "full":
        print(f"[HW]   {settings['N_JOBS']} worker processes, LDA K step "
              f"{settings['LDA_K_STEP']}, BERTopic fitted on "
              f"{settings['BERTOPIC_FIT_SIZE']:,} reviews")
    if device == "cpu" and not config.PRETRAINED_MODEL_DIR:
        print(f"[HW]   CPU training: {settings['TRAIN_MAX_REVIEWS']:,} reviews, "
              f"{settings['EPOCHS']} epoch, {settings['MAX_SEQ_LEN']} tokens. "
              f"For full accuracy, train on a GPU machine once and reuse the "
              f"model here with --model.")
    return info


@contextmanager
def lean_workers():
    """
    Run joblib-parallel sklearn code (LDA, IsolationForest) with only Python's
    built-in warning filters.

    sklearn sends the parent's warning filters to every worker process. Once
    torch is loaded, one of them uses a torch warning class, so every worker
    had to import torch (and sympy) just to read it: 0.64 GB per worker
    instead of 0.15 GB. Filters for library warning classes only matter in the
    main process, so they are left out while the workers run.
    """
    with warnings.catch_warnings():
        warnings.filters[:] = [f for f in warnings.filters
                               if f[2].__module__ == "builtins"]
        yield


def release_workers():
    """
    Stop joblib's idle worker processes. They stay alive after LDA and
    IsolationForest finish and each holds a few hundred MB.
    """
    try:
        from joblib.externals.loky import get_reusable_executor
        get_reusable_executor().shutdown(wait=True)
    except Exception:
        pass


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    hw = detect()
    budget = ram_budget(hw)
    print(f"RAM:      {hw['ram_total_gb']:.1f} GB total, {hw['ram_free_gb']:.1f} GB free"
          if hw["ram_total_gb"] else "RAM:      unknown (pip install psutil)")
    print(f"CPU:      {hw['cpu_cores']} physical cores")
    print(f"Device:   {hw['device']}" + (f" ({hw['gpu_name']}"
          + (f", {hw['vram_gb']:.1f} GB VRAM)" if hw["vram_gb"] else ")")
          if hw["gpu_name"] else ""))
    print(f"Budget:   {budget:.1f} GB  ->  profile '{choose_profile(hw)}'")
    print("Override: python main.py --profile low|standard|full  or  --max-ram 3")
