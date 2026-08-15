"""Modal app: run the vote-vs-ICM pipeline on a serverless GPU.

Stages (checkpoints live on the `icm-uopsd-data` volume, so re-runs resume):

  modal run modal_app.py --stage data              # build problems.jsonl on the volume
  modal run modal_app.py --stage smoke             # --limit 10 end-to-end + cost projection
  modal run modal_app.py --stage full              # full run (guardrailed by projection)
  modal run modal_app.py --stage report --run-name full

Retrieve artifacts:
  modal volume get icm-uopsd-data runs/full/report.md report.md
  modal volume get icm-uopsd-data runs/full/rollouts.jsonl rollouts.jsonl
"""
from __future__ import annotations

import json

import modal

APP_NAME = "icm-uopsd"
MODEL_ID = "Qwen/Qwen3-4B"
N_FULL = 300
SMOKE_LIMIT = 10
SMOKE_RUN, FULL_RUN = "smoke10", "full"
GPU_RATES = {"L40S": 1.95, "A10G": 1.10}  # $/hr, on-demand
BUDGET_HARD_STOP = 15.0  # $; above this cut to 200 problems, then abort

app = modal.App(APP_NAME)
vol = modal.Volume.from_name("icm-uopsd-data", create_if_missing=True)


def _download_model():
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL_ID)


gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements("requirements-gpu.txt")
    .env({"HF_HOME": "/model-cache", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .run_function(_download_model)  # bake Qwen3-4B weights into the image
    .add_local_python_source("icm_uopsd")
)

cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("sympy", "datasets")
    .add_local_python_source("icm_uopsd")
)


@app.cls(
    image=gpu_image,
    gpu=["L40S", "A10G"],  # prefer L40S, fall back to A10G
    volumes={"/data": vol},
    scaledown_window=60,
    timeout=2 * 60 * 60,
)
class Engine:
    @modal.enter()
    def start(self):
        import torch

        from icm_uopsd.backends import VLLMBackend

        self.backend = VLLMBackend(MODEL_ID)
        self.gpu_name = torch.cuda.get_device_name(0)

    @modal.method()
    def run_stage(self, stage: str, run_name: str, limit: int = 0, seed: int = 0) -> dict:
        import os

        from icm_uopsd import pipeline

        vol.reload()
        out_dir = f"/data/runs/{run_name}"

        if stage == "rollout":
            problems = pipeline.load_problems("/data/problems.jsonl", limit or None)
            if not problems:
                raise RuntimeError("no problems on volume; run --stage data first")
            pipeline.stage_rollout(
                self.backend, problems, out_dir, on_checkpoint=vol.commit
            )
        elif stage == "label":
            pipeline.stage_label(self.backend, out_dir, seed=seed, on_checkpoint=vol.commit)
        else:
            raise ValueError(stage)

        stats_path = os.path.join(out_dir, f"stats_{stage}.json")
        with open(stats_path) as f:
            stats = json.load(f)
        stats["gpu"] = self.gpu_name
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)
        vol.commit()
        return stats


@app.function(image=cpu_image, volumes={"/data": vol}, timeout=30 * 60)
def prepare_data_remote(n: int = N_FULL) -> int:
    from icm_uopsd.dataprep import prepare

    vol.reload()
    recs = prepare(n, "/data/problems.jsonl")
    vol.commit()
    return len(recs)


@app.function(image=cpu_image, volumes={"/data": vol}, timeout=10 * 60)
def report_remote(run_name: str) -> dict:
    import os

    from icm_uopsd import pipeline

    vol.reload()
    out_dir = f"/data/runs/{run_name}"
    pipeline.stage_report(out_dir)
    vol.commit()
    files = {}
    for name in ("report.md", "stats_rollout.json", "stats_label.json"):
        p = os.path.join(out_dir, name)
        if os.path.exists(p):
            with open(p) as f:
                files[name] = f.read()
    return files


@app.function(image=cpu_image, volumes={"/data": vol})
def read_stats(run_name: str) -> dict:
    import os

    vol.reload()
    out = {}
    for stage in ("rollout", "label"):
        p = f"/data/runs/{run_name}/stats_{stage}.json"
        if os.path.exists(p):
            with open(p) as f:
                out[stage] = json.load(f)
    return out


def _rate(stats: dict) -> float:
    gpu = (stats or {}).get("gpu", "")
    for key, rate in GPU_RATES.items():
        if key in gpu:
            return rate
    return GPU_RATES["L40S"]


def _projection(smoke: dict, n_full: int) -> dict:
    """Project full-run cost from smoke stats. Rollouts scale per problem,
    labeling per claim; add cold-start overhead per stage."""
    r, l = smoke["rollout"], smoke["label"]
    n_smoke = r.get("n_problems") or SMOKE_LIMIT
    overhead_s = 120.0
    rollout_s = r["wall_clock_s"] / n_smoke * n_full + overhead_s
    label_s = l["wall_clock_s"] / n_smoke * n_full + overhead_s
    rate = _rate(r)
    return {
        "gpu": r.get("gpu", "?"),
        "rate_per_hr": rate,
        "rollout_s": rollout_s,
        "label_s": label_s,
        "rollout_cost": rollout_s / 3600 * rate,
        "label_cost": label_s / 3600 * rate,
        "total_cost": (rollout_s + label_s) / 3600 * rate,
    }


def _print_projection(proj: dict, n_full: int):
    print(
        f"\n=== Projected full-run cost ({n_full} problems, {proj['gpu']} @ "
        f"${proj['rate_per_hr']:.2f}/hr) ===\n"
        f"  rollouts: ~{proj['rollout_s']/60:.1f} min -> ${proj['rollout_cost']:.2f}\n"
        f"  labeling: ~{proj['label_s']/60:.1f} min -> ${proj['label_cost']:.2f}\n"
        f"  total:    ${proj['total_cost']:.2f}\n"
    )


@app.local_entrypoint()
def main(stage: str = "smoke", run_name: str = "", limit: int = 0, seed: int = 0):
    if stage == "data":
        n = prepare_data_remote.remote(N_FULL)
        print(f"prepared {n} problems on volume {vol.object_id}")
        return

    if stage == "smoke":
        engine = Engine()
        print(engine.run_stage.remote("rollout", SMOKE_RUN, limit=limit or SMOKE_LIMIT, seed=seed))
        print(engine.run_stage.remote("label", SMOKE_RUN, seed=seed))
        files = report_remote.remote(SMOKE_RUN)
        print(files.get("report.md", "<no report>"))
        smoke = read_stats.remote(SMOKE_RUN)
        if "rollout" in smoke and "label" in smoke:
            _print_projection(_projection(smoke, N_FULL), N_FULL)
        return

    if stage == "full":
        smoke = read_stats.remote(SMOKE_RUN)
        if "rollout" not in smoke or "label" not in smoke:
            raise SystemExit("run --stage smoke first: projection guardrail needs its stats")
        n_full = limit or N_FULL
        proj = _projection(smoke, n_full)
        _print_projection(proj, n_full)
        if proj["total_cost"] > BUDGET_HARD_STOP:
            n_full = 200
            proj = _projection(smoke, n_full)
            print(f"projection exceeded ${BUDGET_HARD_STOP}: cutting to {n_full} problems")
            _print_projection(proj, n_full)
            if proj["total_cost"] > BUDGET_HARD_STOP:
                raise SystemExit(
                    "projection still exceeds the hard stop at 200 problems; "
                    "aborting — ask the experiment owner"
                )
        engine = Engine()
        print(engine.run_stage.remote("rollout", FULL_RUN, limit=n_full, seed=seed))
        print(engine.run_stage.remote("label", FULL_RUN, seed=seed))
        files = report_remote.remote(FULL_RUN)
        print(files.get("report.md", "<no report>"))
        return

    # individual stages against an explicit run
    name = run_name or FULL_RUN
    if stage in ("rollout", "label"):
        engine = Engine()
        print(engine.run_stage.remote(stage, name, limit=limit, seed=seed))
    elif stage == "report":
        print(report_remote.remote(name).get("report.md", "<no report>"))
    else:
        raise SystemExit(f"unknown stage {stage}")
