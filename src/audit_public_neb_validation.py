"""Audit public NEB geometries and score a separate PBEsol external cohort."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

from ase.io import read
import numpy as np
from pymatgen.core import Structure

from audit_phase_h2_evaluation import build_comparisons, digest, fit_pair, framework, rows
from audit_public_neb_reuse import FP_HASH, checked
from phase_b1_inference import compare, load_calculators, predict
from phase_h1_shortlist import anonymous_formula, write


def join_source(source, labels, results):
    ledger = results / "phase_h3_public_cost_expansion" / source
    bands = {row["band_id"]: row for row in rows(ledger / "path_timing.csv")}
    manifest = results / "phase_h3_public_cost_followup" / (
        "cambridge_labels_manifest.json" if source == "cambridge" else "saimat_variable_labels_manifest.json"
    )
    label_rows = json.loads(manifest.read_bytes())
    records, geometries = [], {}
    for item in label_rows:
        key = item["path_id"]
        band = bands[key]
        if (item["outcome"], band["band_group_verified"], band["all_interior_report_relaxation_stop"]) != (
            "verified", "True", "True"
        ):
            raise ValueError(f"Nonqualified source record: {key}")
        asset = labels / item["output"]
        if digest(asset) != item["sha256"] or key in geometries:
            raise ValueError(f"Wrong or duplicate public band: {key}")
        images = read(asset, ":")
        if (len(images) != item["images"] or len(images) != int(band["expected_internal_images"]) + 2
                or any(not (np.array_equal(img.numbers, images[0].numbers) and img.pbc.all()
                            and np.isfinite(img.positions).all() and np.isfinite(img.get_forces()).all())
                       for img in images)
                or [img.info["image_index"] for img in images] != list(range(len(images)))
                or any(img.info["path_id"] != key for img in images)):
            raise ValueError(f"Inconsistent public band: {key}")
        energy = np.array([img.get_potential_energy() for img in images])
        fixed = all(np.allclose(img.cell.array, images[0].cell.array, rtol=0, atol=1e-5) for img in images)
        barrier = float(max(energy) - energy[0])
        reverse = float(max(energy) - energy[-1])
        if source == "cambridge" and (not fixed or band["incar_gga"] != "PS"
                                      or images[0].get_chemical_symbols().count("Li") != 1):
            raise ValueError(f"Unexpected Cambridge label protocol: {key}")
        if item.get("fixed_cell", fixed) != fixed or not np.isfinite(energy).all():
            raise ValueError(f"Cell or energy mismatch: {key}")
        np.testing.assert_allclose(
            [barrier, reverse], [float(band["forward_sigma0_barrier_eV"]), float(band["reverse_sigma0_barrier_eV"])],
            rtol=0, atol=1e-6,
        )
        geometries[key] = images
        records.append(dict(
            source=source, path_id=key, formula=key.split("/")[1],
            functional="PBEsol" if source == "cambridge" else band["incar_metagga"] or band["incar_gga"] or "GGA_unresolved_from_incar",
            n_images=len(images), atoms=len(images[0]), fixed_cell=fixed,
            forward_barrier_eV=barrier, reverse_barrier_eV=reverse,
            archived_band_core_hours=float(band["estimated_band_core_hours"]),
            archived_stages_core_hours=band["observed_stages_estimated_core_hours"],
            label_sha256=item["sha256"], source_url=band["source_url"],
        ))
    return records, geometries


def screen(args, geometries):
    hosts = {key: framework(Structure(images[0].cell.array, images[0].get_chemical_symbols(),
                                      images[0].positions, coords_are_cartesian=True))
             for key, images in geometries.items()}
    work, scope = build_comparisons(args, hosts)
    reference = json.loads(gzip.decompress(checked(args.fp_reference, FP_HASH)))["pathways"]
    for row in rows(args.results / "public_neb_panel/panel_paths.csv"):
        key = row["path_id"]
        if row["use_for_external_scoring"] != "True":
            continue
        fp_host = framework(Structure.from_dict(reference[key]["full_fp_neb_input"]["source_start_endpoint_structure"]))
        work.extend(("FP_DeErr", path, key, host, fp_host) for path, host in hosts.items()
                    if anonymous_formula(host) == anonymous_formula(fp_host))
    scope["FP_DeErr_reference_sha256"] = FP_HASH
    scope["preselected_pairs"] = dict(Counter(task[0] for task in work))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        hits = [hit for hit in pool.map(fit_pair, work, chunksize=4) if hit["anonymous_framework_fit"]]
    return hits, scope


def score(records, geometries, model, threads):
    import torch

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float64)
    calculator = load_calculators({17: (model, None)}, torch)[17]
    scores, image_scores = [], []
    for key, images in geometries.items():
        energies, force_mse = [], []
        for i, image in enumerate(images):
            prediction = predict(calculator, image)
            if not scores and i == 0:
                if max(compare(prediction, predict(calculator, image)).values()) > 1e-9:
                    raise ValueError("Repeated first image prediction differs")
            energies.append(prediction[0])
            force_mse.append(float(np.mean((prediction[2] - image.get_forces()) ** 2)))
            image_scores.append(dict(path_id=key, image=i, predicted_energy_eV=prediction[0],
                                     DFT_energy_eV=image.get_potential_energy(), force_component_mse_eV2_A2=force_mse[-1]))
        observed = records[key]["forward_barrier_eV"]
        predicted = max(energies) - energies[0]
        scores.append(dict(path_id=key, compound=records[key]["formula"], images=len(images),
                           DFT_forward_eV=observed, predicted_forward_eV=predicted,
                           signed_error_meV=1000 * (predicted - observed),
                           absolute_error_meV=1000 * abs(predicted - observed),
                           force_component_rmse_eV_A=float(np.sqrt(np.mean(force_mse)))))
        if len(scores) == 1 or len(scores) % 5 == 0:
            print(f"Scored {len(scores)}/{len(geometries)} Cambridge paths", flush=True)
    return scores, image_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("results", "cambridge", "saimat", "history", "parent_geometry", "d0_geometry",
                 "d0_bundle", "fp_reference", "checkpoint", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    started = perf_counter()
    args.output.mkdir(parents=True)
    cambridge, geometries = join_source("cambridge", args.cambridge, args.results)
    saimat, _ = join_source("saimat", args.saimat, args.results)
    hits, scope = screen(args, geometries)
    blocked = {hit["public_id"] for hit in hits if hit["cohort"] != "public_internal"}
    for row in cambridge:
        row["assigned_use"] = "framework_overlap" if row["path_id"] in blocked else "PBEsol_external_fixed_geometry"
    for row in saimat:
        row["assigned_use"] = "protocol_audit"
    write(args.output / "public_label_cost.csv", cambridge + saimat)
    write(args.output / "framework_hits.csv", hits, (
        "cohort", "public_id", "reference_key", "same_framework_elements",
        "exact_framework_fit", "anonymous_framework_fit",
    ))
    expected = json.loads((args.results / "phase_b5_r/manifest.json").read_bytes())["checkpoint_sha256"]
    model = checked(args.checkpoint, expected)
    available = {key: images for key, images in geometries.items() if key not in blocked}
    if not available:
        raise ValueError("All Cambridge geometries are blocked")
    records = {row["path_id"]: row for row in cambridge}
    print(f"Verified {len(cambridge)} Cambridge and {len(saimat)} SAI-MAT label-cost joins", flush=True)
    scores, images = score(records, available, model, args.threads)
    write(args.output / "d0_path_scores.csv", scores)
    write(args.output / "d0_image_scores.csv", images)
    compounds = sorted({row["compound"] for row in scores})
    compound_summary = {
        key: dict(paths=len(group), forward_MAE_meV=float(np.mean([row["absolute_error_meV"] for row in group])))
        for key in compounds if (group := [row for row in scores if row["compound"] == key])
    }
    summary = dict(
        cambridge_paths=len(cambridge), saimat_configurations=len(saimat),
        saimat_fixed_cell=sum(row["fixed_cell"] for row in saimat),
        cambridge_paths_excluded_by_framework=len(blocked), cambridge_paths_scored=len(scores),
        cambridge_images_scored=len(images), structural_families=1,
        scope=scope, compound_summary=compound_summary,
        path_weighted_forward_MAE_meV=float(np.mean([row["absolute_error_meV"] for row in scores])),
        compound_macro_forward_MAE_meV=float(np.mean([row["forward_MAE_meV"] for row in compound_summary.values()])),
        also_reported_families_note="Two compounds, both in the niobium-tungsten oxide shear-structure class",
        checkpoint_sha256=expected, scoring_seed=17, dtype="float64", device="cpu", threads=args.threads,
        software={name: version(name) for name in ("ase", "pymatgen", "torch", "mace-torch")},
        duration_seconds=round(perf_counter()-started, 3), sealed_labels_read=0,
    )
    with (args.output / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
