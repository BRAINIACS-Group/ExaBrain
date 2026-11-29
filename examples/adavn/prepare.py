#!/usr/bin/env python3
"""Extract a periodic wall input and common-geometry mesh from the MOX v3 runs."""

import argparse
import csv
import hashlib
import json
import re
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import meshio
import numpy as np

from annulus import write_annulus


NORMAL = "normal_pressure"
SEVERE = "severe_hypertension"
MODEL = "adavn_full"
REVISION = "9e013df07eeaa585bd140bbd629bfbf4d9a5bee4"
RELEASE = "https://github.com/dealii-X/dealii-X/releases/tag/mox-calibration-v3-2026-11-02"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verified(path, expected):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == expected,
            f"SHA-256 mismatch for {path.name}")
    return path


def selection(parameters):
    entries = {}
    scope = []
    for line in parameters.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line.startswith("subsection "):
            scope.append(line.removeprefix("subsection ").strip())
        elif line == "end":
            scope.pop()
        elif scope == ["ADAVN"] and line.startswith("set "):
            key, value = map(str.strip, line.removeprefix("set ").split("=", 1))
            require(key not in entries, f"Duplicate ADAVN entry {key}")
            entries[key] = value
    require(not scope and entries.get("Enabled") == "true", "Enable the ADAVN subsection")
    case, vessel = entries["Case"], int(entries["Vessel ID"])
    start, end, thickness = (float(entries[key]) for key in
                             ("Arclength start m", "Arclength end m", "Wall thickness mm"))
    cells = tuple(int(entries[f"{axis} cells"])
                  for axis in ("Radial", "Circumferential", "Axial"))
    forcing, mesh = entries["Forcing file"], entries["Mesh file"]
    require(case in (NORMAL, SEVERE) and vessel >= 0, "Invalid ADAVN case or vessel ID")
    require(np.isfinite([start, end, thickness]).all() and 0 < start < end and thickness > 0,
            "Require 0 < start < end and a positive finite wall thickness")
    require(cells[0] >= 1 and cells[1] >= 4 and cells[2] >= 1, "Invalid mesh cell counts")
    require(re.fullmatch(r"[A-Za-z0-9_.-]+\.csv", forcing)
            and re.fullmatch(r"[A-Za-z0-9_.-]+\.inp", mesh)
            and forcing not in ("reference_radius.csv",),
            "Use distinct forcing CSV and mesh INP basenames")
    return case, vessel, start, end, thickness, *cells, mesh, forcing


def lines(mesh):
    require(mesh.cells and all(block.type == "line" for block in mesh.cells),
            "Expected linear ADAVN VTK cells")
    return np.concatenate([block.data for block in mesh.cells])


def cell_values(mesh, name):
    return np.concatenate(mesh.cell_data[name]).ravel()


def source_segment(run, receipt, vessel):
    mesh_name, mapping_name = "network/adavn_full.vtk", "network/mapping.json"
    source = meshio.read(verified(run / mesh_name, receipt["inputs_sha256"][mesh_name]))
    mapping = json.loads(verified(run / mapping_name,
                                  receipt["inputs_sha256"][mapping_name]).read_text())
    indices = np.flatnonzero(cell_values(source, "vessel_id") == vessel)
    require(len(indices) == 1, f"Vessel ID {vessel} must identify one prepared source cell")
    index = indices[0]
    require(cell_values(source, "source_vessel_type")[index] == 1,
            f"Vessel ID {vessel} is not an artery")
    row = int(cell_values(source, "source_row")[index])
    matches = [entry for entry in mapping if entry["source_row"] == row
               and entry["vessel_type"] == 1]
    require(len(matches) == 1, f"Missing or ambiguous anatomy for vessel ID {vessel}")
    return source.points[lines(source)[index]].astype(float), matches[0]


def vtu_profile(pvtu, run, hashes, ranks, vessel, segment):
    parts = [pvtu.parent / node.attrib["Source"]
             for node in ET.parse(pvtu).findall(".//Piece")]
    require(len(parts) == ranks and len(set(parts)) == ranks, "Invalid PVTU rank-piece list")
    origin, end = segment
    length = np.linalg.norm(end - origin)
    direction = (end - origin) / length
    intervals = []
    for part in parts:
        verified(part, hashes[str(part.relative_to(run))])
        piece = ET.parse(part).find(".//Piece")
        if int(piece.attrib["NumberOfCells"]) == 0:
            continue
        mesh = meshio.read(part)
        edges = lines(mesh)
        ids = mesh.point_data["vessel_id"].ravel()[edges]
        touches = np.any(ids == vessel, axis=1)
        require(np.all(ids[touches] == vessel), "Saved line crosses vessel IDs")
        if not touches.any():
            continue
        ghosts = mesh.cell_data.get("vtkGhostType")
        require(ghosts is None or not np.any(np.concatenate(ghosts)[touches]),
                "Selected vessel includes ghost cells")
        points = mesh.points[edges[touches]].astype(float) - origin
        arclength = points @ direction
        tolerance = 16 * np.finfo(mesh.points.dtype).eps * max(np.abs(segment).max(), length)
        require(np.all(np.linalg.norm(points - arclength[..., None] * direction, axis=-1)
                       <= tolerance), "Saved line is off the prepared source segment")
        area = mesh.point_data["area"].ravel()[edges[touches]].astype(float)
        require(np.isfinite(area).all() and np.all(area > 0), "Invalid saved lumen area")
        for s, a in zip(arclength, area):
            first, last = np.argsort(s)
            require(s[last] > s[first], "Zero-length saved line")
            intervals.append((s[first], s[last], a[first], a[last], tolerance))
    require(intervals, f"Vessel ID {vessel} is absent from saved output")
    intervals.sort()
    require(abs(intervals[0][0]) <= intervals[0][4]
            and abs(intervals[-1][1] - length) <= intervals[-1][4],
            "Saved lines do not cover the source segment")
    positions, values = [0.0], [intervals[0][2]]
    for index, (first, last, start_area, end_area, _) in enumerate(intervals):
        if index:
            require(abs(first - positions[-1]) <= 1e-13,
                    "Gap, overlap or duplicate saved cells in selected vessel")
            require(np.isclose(start_area, values[-1], rtol=1e-6, atol=0),
                    "Conflicting area traces at a shared saved vertex")
        positions.append(last if index + 1 < len(intervals) else length)
        values.append(end_area)
    require(np.all(np.diff(positions) > 0), "Invalid saved axial grid")
    return np.array(positions), np.array(values)


def load_beat(database, comparison, case, vessel, start, end):
    run = database / case / MODEL
    receipt = json.loads((run / "provenance.json").read_text())
    published = comparison[case]
    report = published["models"][MODEL]
    require(receipt["case"] == case and receipt["model"] == MODEL
            and receipt["source_revision"] == report["source_revision"] == REVISION
            and receipt["sha256"] == published["source_sha256"]
            and receipt["parameters_sha256"] == report["parameters_sha256"]
            and report["input_mesh_sha256"]["network/adavn_full.vtk"]
            == receipt["inputs_sha256"]["network/adavn_full.vtk"],
            "Run receipt differs from the v3 arterial comparison")
    prm = verified(run / "parameters.prm", receipt["parameters_sha256"]).read_text()
    inputs = receipt["inputs_sha256"]
    calibration = json.loads(verified(run / "calibration.json",
                                      inputs["calibration.json"]).read_text())
    verified(run / "inflow.csv", inputs["inflow.csv"])
    verified(run / "circulatory_parameters.csv", inputs["circulatory_parameters.csv"])
    require(calibration["case"] == case and calibration["model"] == MODEL,
            "Calibration input does not identify the selected full ADAVN case")
    final_time = float(re.search(r"^\s*set Final time\s*=\s*(\S+)", prm, re.M)[1])
    segment, anatomy = source_segment(run, receipt, vessel)
    require(end < np.linalg.norm(segment[1] - segment[0]),
            "Section endpoints must be strictly interior to the prepared vessel")
    pvd_name = f"output/{MODEL}.pvd"
    hashes = report["native_files_sha256"]
    pvd = verified(run / pvd_name, hashes[pvd_name])
    records = ET.parse(pvd).findall(".//DataSet")
    times = np.array([float(record.attrib["timestep"]) for record in records])
    cadence = receipt["ida_output_interval_s"]
    require(len(times) >= 2 and np.isfinite(times).all() and times[0] == 0
            and times[-1] == final_time and np.all(np.diff(times) > 0)
            and np.max(np.diff(times)) <= cadence + 1e-12,
            "Missing or unordered native ADAVN output times")
    period = receipt["cardiac_period_s"]
    require(np.isfinite(period) and period > cadence
            and period == receipt["analysis_cycle"]["period_s"], "Invalid cardiac period")
    beat_count = int(np.floor((times[-1] + 1e-12) / period))
    require(beat_count >= 1, "No fully covered ADAVN beat")
    beat_start, beat_end = (beat_count - 1) * period, beat_count * period
    # Ignore roundoff at covered endpoints, without extending actual coverage.
    if abs(beat_end - times[-1]) < 1e-12:
        beat_end = times[-1]
    start_index = np.searchsorted(times, beat_start, side="right") - 1
    end_index = np.searchsorted(times, beat_end)
    profiles = []
    axial = None
    for record in records[start_index:end_index + 1]:
        pvtu = pvd.parent / record.attrib["file"]
        verified(pvtu, hashes[str(pvtu.relative_to(run))])
        positions, values = vtu_profile(pvtu, run, hashes, receipt["ranks"], vessel, segment)
        if axial is None:
            axial = positions
        require(np.array_equal(positions, axial), "Saved axial grid changed during the beat")
        profiles.append(values)
    section = np.r_[start, axial[(axial > start) & (axial < end)], end]
    sampled_times = times[start_index:end_index + 1]
    beat_times = np.r_[beat_start, sampled_times[(sampled_times > beat_start)
                                                & (sampled_times < beat_end)], beat_end]
    areas = np.array([np.interp(section, axial, values) for values in profiles])
    areas = np.stack([np.interp(beat_times, sampled_times, column) for column in areas.T],
                     axis=1)
    seam = np.abs(areas[-1] - areas[0])
    excursion = np.ptp(areas, axis=0)
    require(np.all(seam <= 0.005 * areas[0])
            and np.all(seam <= 0.05 * excursion), "Material ADAVN periodic seam mismatch")
    radius_seam = abs(np.sqrt(areas[-1] / np.pi) - np.sqrt(areas[0] / np.pi))
    areas[-1] = areas[0]
    phase = beat_times - beat_start
    phase[-1] = period
    radii = np.sqrt(areas / np.pi)
    left, right = radii[:-1], radii[1:]
    interval_means = left + (right - left) * (left + 2 * right) / (3 * (left + right))
    mean = np.diff(phase) @ interval_means / period
    metadata = {
        "case": case, "model": MODEL, "source_revision": REVISION,
        "source_SHA256": receipt["sha256"],
        "parameters_SHA256": receipt["parameters_sha256"],
        "network_SHA256": inputs["network/adavn_full.vtk"],
        "pvd_SHA256": hashes[pvd_name],
        "atlas_name": anatomy["name"], "atlas_source_row": anatomy["source_row"],
        "atlas_paper_vessel_index": anatomy["paper_vessel_index"],
        "vessel_id": vessel, "vessel_length_m": float(np.linalg.norm(segment[1] - segment[0])),
        "saved_axial_grid_m": axial.tolist(), "section_arclength_m": [start, end],
        "native_cadence_s": cadence, "native_final_time_s": float(times[-1]),
        "beat_number": beat_count, "beat_bounds_s": [beat_start, beat_end], "period_s": period,
        "seam_treatment": "replace final area with initial area at each station",
        "max_seam_area_m2": float(seam.max()),
        "max_seam_fraction_of_initial_area": float(np.max(seam / areas[0])),
        "max_seam_radius_m": float(radius_seam.max()),
        "max_pulsatile_radius_range_m": float(np.ptp(radii, axis=0).max()),
        "mean_radius_m": mean.tolist(),
    }
    return phase, section - start, areas, mean, segment, metadata


def write_csv(path, header, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def prepare(parameters, database, output):
    case, vessel, start, end, thickness, nr, nt, nz, mesh, forcing = selection(parameters)
    report = database / "comparisons/arterial_compartment/arterial_pressure_comparison.json"
    comparison = json.loads(report.read_text())["cases"]
    chosen = load_beat(database, comparison, case, vessel, start, end)
    normal = chosen if case == NORMAL else load_beat(database, comparison, NORMAL, vessel, start, end)
    time, axial, areas, _, segment, metadata = chosen
    _, ref_axial, _, reference, ref_segment, ref_metadata = normal
    require(np.array_equal(axial, ref_axial) and np.array_equal(segment, ref_segment),
            "ADAVN cases do not share the selected reference segment and axial grid")
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        tmp = Path(tmp)
        reference_name = "reference_radius.csv"
        provenance_name = "adavn_provenance.json"
        marker = forcing + ".selection"
        write_csv(tmp / forcing, ("time_s", "axial_position_m", "area_m2"),
                  ((t, z, a) for t, row in zip(time, areas) for z, a in zip(axial, row)))
        write_csv(tmp / reference_name, ("axial_position_m", "radius_m"), zip(axial, reference))
        write_annulus(tmp / mesh, axial, reference, thickness, nr, nt, nz)
        provenance = {
            "release": RELEASE, "selection": metadata, "reference_geometry": ref_metadata,
            "wall_thickness_mm": thickness, "mesh_cells_radial_circumferential_axial": [nr, nt, nz],
            "files": {name: hashlib.sha256((tmp / name).read_bytes()).hexdigest()
                      for name in (forcing, reference_name, mesh)},
        }
        (tmp / provenance_name).write_text(json.dumps(provenance, indent=2) + "\n")
        (tmp / marker).write_text(" ".join(map(str, (case, vessel, start, end, thickness,
                                                    nr, nt, nz, mesh))) + "\n")
        (output / marker).unlink(missing_ok=True)
        for name in (forcing, reference_name, mesh, provenance_name, marker):
            (tmp / name).replace(output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parameters", type=Path)
    parser.add_argument("--database", type=Path, required=True, help="MOX v3 campaign runs directory")
    parser.add_argument("--output", type=Path, required=True, help="ExaBrain input directory")
    args = parser.parse_args()
    try:
        prepare(args.parameters, args.database, args.output)
    except (KeyError, IndexError, OSError, ValueError, ET.ParseError) as error:
        parser.exit(1, f"ADAVN preparation failed: {error}\n")


if __name__ == "__main__":
    main()
