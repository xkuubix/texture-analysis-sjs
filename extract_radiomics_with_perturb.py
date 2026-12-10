# %%
import csv
import logging
import argparse
import hashlib
import json
from pathlib import Path
import yaml
import numpy as np

from RadiomicsExtractor import RadiomicsExtractor
from data_utils import SEG_PREFIXES, PatientDataset
from cli_args import parse_args
logger_radiomics = logging.getLogger("radiomics")
logger_radiomics.setLevel(logging.ERROR)


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__} to checkpoint JSON")


def _run_signature(config_path: Path, parameter_files, settings) -> str:
    digest = hashlib.sha256()
    for path in [config_path, *parameter_files]:
        if path is None or not path.exists():
            continue
        digest.update(str(path.resolve()).encode("utf-8"))
        digest.update(path.read_bytes())
    digest.update(json.dumps(settings, sort_keys=True, default=_json_default).encode("utf-8"))
    return digest.hexdigest()


def _parse_perturbation_args(config_path: Path):
    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    perturbation = config.get("perturbation", {})

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--perturbation-radii-mm", type=float, nargs="+",
        default=perturbation.get("radii_mm", [1.0, 2.0]),
        help="Physical radii for erosion and dilation (default: 1 2 mm)",
    )
    parser.add_argument(
        "--random-repetitions", type=int,
        default=perturbation.get("random_repetitions", 10),
        help="Number of random-boundary masks per base job (default: 10)",
    )
    parser.add_argument(
        "--random-radius-mm", type=float,
        default=perturbation.get("random_radius_mm", 1.0),
        help="Random boundary displacement scale in mm (default: 1 mm)",
    )
    parser.add_argument(
        "--random-seed", type=int,
        default=perturbation.get("random_seed", 42),
        help="Base seed for reproducible random masks (default: 42)",
    )
    args, _ = parser.parse_known_args()
    if any(radius <= 0 for radius in args.perturbation_radii_mm):
        parser.error("--perturbation-radii-mm values must be > 0")
    if args.random_repetitions < 0:
        parser.error("--random-repetitions must be >= 0")
    if args.random_repetitions and args.random_radius_mm <= 0:
        parser.error("--random-radius-mm must be > 0 when random perturbations are enabled")
    return args


def _make_perturbation_jobs(
    jobs,
    radii_mm=(1.0, 2.0),
    random_repetitions=10,
    random_radius_mm=1.0,
    random_seed=42,
):
    """Expand base extraction jobs into baseline and perturbed-mask jobs."""
    variants = []
    variants_per_job = 1 + 2 * len(radii_mm) + random_repetitions

    for job_index, job in enumerate(jobs):
        variants.append({
            **job,
            "perturbation_id": "original",
            "mask_perturbation": "none",
            "perturbation_radius_mm": 0.0,
        })

        for operation in ("erode", "dilate"):
            for radius_mm in radii_mm:
                variants.append({
                    **job,
                    "perturbation_id": f"{operation}_{radius_mm:g}mm",
                    "mask_perturbation": operation,
                    "perturbation_radius_mm": radius_mm,
                })

        for repetition in range(random_repetitions):
            variants.append({
                **job,
                "perturbation_id": f"random_{repetition + 1:02d}",
                "mask_perturbation": "random",
                "perturbation_radius_mm": random_radius_mm,
                "perturbation_seed": random_seed + job_index * random_repetitions + repetition,
            })

    expected_count = len(jobs) * variants_per_job
    if len(variants) != expected_count:
        raise RuntimeError(f"Expected {expected_count} variant jobs, got {len(variants)}")

    for job in variants:
        identity = {key: value for key, value in job.items() if key != "job_id"}
        serialized = json.dumps(identity, sort_keys=True, default=_json_default)
        job["job_id"] = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    return variants


def _load_checkpoint(checkpoint_path: Path, expected_run_signature=None):
    """Return completed job IDs and discard an incomplete trailing record."""
    completed = set()
    if not checkpoint_path.exists():
        return completed

    with checkpoint_path.open("r+b") as file:
        valid_end = 0
        while True:
            line = file.readline()
            if not line:
                break
            try:
                result = json.loads(line)
                job_id = result["job_id"]
            except (json.JSONDecodeError, KeyError, TypeError):
                file.seek(valid_end)
                file.truncate()
                print("Discarded an incomplete or invalid trailing checkpoint record.")
                break
            if (expected_run_signature is not None
                    and result.get("run_signature") != expected_run_signature):
                raise ValueError(
                    f"Checkpoint {checkpoint_path} belongs to a different extraction configuration. "
                    "Use a new output directory or move the old checkpoint before resuming."
                )
            if not line.endswith(b"\n"):
                file.seek(valid_end)
                file.truncate()
                print("Discarded an incomplete trailing checkpoint record.")
                break
            completed.add(job_id)
            valid_end = file.tell()
    return completed


def _write_checkpoint_csv(checkpoint_path: Path, output_path: Path):
    """Build the final wide CSV from checkpoint rows without loading all rows."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    first_columns = [
        "patient_id", "region", "sequence", "mode", "label",
        "slice_index", "slice_axis", "perturbation_id", "mask_perturbation",
        "perturbation_radius_mm", "perturbation_seed", "job_id", "error",
    ]
    fields = set(first_columns)
    row_count = 0
    error_count = 0

    with checkpoint_path.open(encoding="utf-8") as checkpoint:
        for line in checkpoint:
            result = json.loads(line)
            fields.update(result)
            row_count += 1
            error_count += bool(result.get("error"))

    fieldnames = first_columns + sorted(fields - set(first_columns))

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        with checkpoint_path.open(encoding="utf-8") as checkpoint:
            for line in checkpoint:
                writer.writerow(json.loads(line))

    return row_count, error_count


def main():
    args = parse_args()
    perturbation_args = _parse_perturbation_args(args.config)
    print(f"Using configuration file: {args.config}")
    print(f"Data root: {args.data_root}")
    print(f"Output directory: {args.output_dir}")
    print(f"Mode: {args.mode}")
    print(f"Regions: {args.regions}")
    print(f"Label: {args.label}")
    print(f"Slice selection: {args.slice_selection}")
    print(f"Parameter file 3D: {args.param_file_3d}")
    print(f"Parameter file 2D: {args.param_file_2d}")
    print(f"Parameter file ADC: {args.param_file_adc}")
    print(f"Use N4: {args.use_n4}\n")
    print(f"Mask perturbation radii (mm): {perturbation_args.perturbation_radii_mm}")
    print(f"Random perturbation repetitions: {perturbation_args.random_repetitions}")
    print(f"Random perturbation radius (mm): {perturbation_args.random_radius_mm}")
    print(f"Random seed: {perturbation_args.random_seed}\n")
    
    logging.basicConfig(level=logging.ERROR, format="%(levelname)s %(message)s")
    dataset = PatientDataset(args.data_root, args.use_n4)

    if args.correct:
        # for patient in dataset.patients:
        #     patient.correct()
        for patient in dataset.patients:
            patient.info()

    regions = args.regions
    label_regions = regions or list(SEG_PREFIXES)
    base_jobs = dataset.to_radiomics_jobs(
        regions=regions,
        mode=args.mode,
        labels={region: args.label for region in label_regions},
        slice_selection=args.slice_selection,
    )
    if not base_jobs:
        raise RuntimeError(f"No usable image/segmentation pairs found under {args.data_root}")

    param_file_3d = args.param_file_3d if args.param_file_3d.exists() else None
    param_file_2d = args.param_file_2d if args.param_file_2d.exists() else None
    param_file_adc = args.param_file_adc if args.param_file_adc.exists() else None
    run_signature = _run_signature(
        args.config,
        [param_file_3d, param_file_2d, param_file_adc],
        {
            "mode": args.mode,
            "regions": args.regions,
            "label": args.label,
            "slice_selection": args.slice_selection,
            "use_n4": args.use_n4,
            "perturbation": vars(perturbation_args),
        },
    )
    for job in base_jobs:
        job["run_signature"] = run_signature

    jobs = _make_perturbation_jobs(
        base_jobs,
        radii_mm=perturbation_args.perturbation_radii_mm,
        random_repetitions=perturbation_args.random_repetitions,
        random_radius_mm=perturbation_args.random_radius_mm,
        random_seed=perturbation_args.random_seed,
    )
    print(f"Base extraction jobs: {len(base_jobs)}")
    print(f"Expanded perturbation jobs: {len(jobs)}\n")

    extractor = RadiomicsExtractor(
        param_file_3d=str(param_file_3d) if param_file_3d else None,
        param_file_2d=str(param_file_2d) if param_file_2d else None,
        param_file_overrides={
            "ADC": str(param_file_adc) # for ADC sequences have prio over 2D and 3D param files
        } if param_file_adc else None,
        default_mode=args.mode or "3D",
    )
    # get setting/binCount from yml
    bin_count = None
    if param_file_3d:
        with open(param_file_3d, "r") as f:
            config = yaml.safe_load(f)
            
            if config and "setting" in config:
                bin_count = config["setting"].get("binCount", None)
            
    print(f"Using bin count: {bin_count}")

    label_str = (
        "_".join(map(str, args.label))
        if isinstance(args.label, (list, tuple))
        else str(args.label)
    )
    output_path = (
        args.output_dir
        / f"v6_n4-fixed-bc{bin_count}_radiomics_robustness_label_{label_str}.csv"
    )
    checkpoint_path = output_path.with_suffix(".checkpoint.jsonl")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    completed_ids = _load_checkpoint(checkpoint_path, run_signature)
    pending_jobs = [job for job in jobs if job["job_id"] not in completed_ids]
    print(f"Previously completed: {len(completed_ids)}")
    print(f"Jobs remaining: {len(pending_jobs)}")

    with checkpoint_path.open("a", encoding="utf-8") as checkpoint:
        for index, job in enumerate(pending_jobs, start=1):
            result = extractor.extract_radiomics(job)
            checkpoint.write(json.dumps(result, default=_json_default) + "\n")
            checkpoint.flush()
            if index % 10 == 0 or index == len(pending_jobs):
                print(f"Checkpointed {len(completed_ids) + index}/{len(jobs)} jobs")

    row_count, error_count = _write_checkpoint_csv(checkpoint_path, output_path)
    print(f"Wrote {row_count} results to {output_path}")
    print(f"Rows with errors: {error_count}")
    print(f"Resume checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
#
# %%