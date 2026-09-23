"""Load CA1 bat linear-track maps from MATLAB files.

The three files named ``CA1_bats_{130,180,200}m_linear.mat`` are expected under
``data/``. Layouts vary (v7 vs HDF5 v7.3, struct arrays vs stacked maps), so this
module inspects the file, prints a structure summary, and extracts 1-D rate maps
with a set of conservative heuristics.

Usage:
    python -m code.data_analsys.load_data
    python code/data_analsys/load_data.py --path "data/CA1_bats_200m_linear.mat"
"""

from __future__ import annotations

import argparse
import os
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

import numpy as np

RATE_NAME_HINTS = (
    "ratemap",
    "rate_map",
    "rate map",
    "firing_rate",
    "firingrate",
    "smooth_fr",
    "lin_fr",
    "tuning",
    "psth",
    "fr_map",
    "frmap",
    "maps",
    "pfmap",
)
POS_NAME_HINTS = (
    "pos_bin",
    "bin_center",
    "bincenter",
    "x_bin",
    "position",
    "pos",
    "xaxis",
    "x_axis",
    "track",
    "bins",
)
SKIP_NAME_HINTS = (
    "shuffle",
    "occupancy",
    "time_spent",
    "timespent",
    "spike_count",
    "spikecount",
    "count_map",
    "raster",
    "timestamp",
    "video",
    "accel",
)
DIR_NAME_HINTS = ("dir", "direction", "flight")

TUNNEL_FILES = {
    130: "CA1_bats_130m_linear.mat",
    180: "CA1_bats_180m_linear.mat",
    200: "CA1_bats_200m_linear.mat",
}

DEFAULT_BIN_M = 0.20  # Maimon et al. 2026: 20 cm bins on the long tunnels


def project_root() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(here, "..", ".."))


def data_dir(root: Optional[str] = None) -> str:
    return os.path.join(root or project_root(), "data")


def _as_str(x: Any) -> str:
    if isinstance(x, bytes):
        return x.decode("utf-8", errors="replace")
    return str(x)


def _norm_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def _name_matches(name: str, hints: Iterable[str]) -> bool:
    compact = _norm_name(name)
    return any(_norm_name(h) in compact for h in hints)


def _is_numeric_array(x: Any) -> bool:
    if not isinstance(x, np.ndarray):
        return False
    if x.dtype == object:
        return False
    return np.issubdtype(x.dtype, np.number)


def _as_mapping(obj: Any) -> Optional[dict[str, Any]]:
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "_fieldnames"):
        return {k: getattr(obj, k) for k in obj._fieldnames}
    names = getattr(getattr(obj, "dtype", None), "names", None)
    if names:
        return {k: obj[k] for k in names}
    if hasattr(obj, "__dict__"):
        return {k: v for k, v in vars(obj).items() if not k.startswith("_")}
    return None


def _squeeze_numeric(x: np.ndarray) -> np.ndarray:
    y = np.asarray(x, dtype=float)
    y = np.squeeze(y)
    if y.ndim == 0:
        return y.reshape(1)
    return y


# ---------------------------------------------------------------------------
# MATLAB readers
# ---------------------------------------------------------------------------

def _load_scipy(path: str) -> dict[str, Any]:
    from scipy.io import loadmat

    return loadmat(path, squeeze_me=True, struct_as_record=False)


def _h5_matlab_class(node: Any) -> str:
    cls = node.attrs.get("MATLAB_class", "")
    return _as_str(cls).lower()


def _decode_h5_char(arr: np.ndarray) -> str:
    data = np.asarray(arr)
    if data.dtype.kind in "SU":
        if data.ndim == 0:
            return _as_str(data.item())
        return "".join(_as_str(x) for x in data.ravel(order="F"))
    chars = []
    for code in data.ravel(order="F"):
        try:
            chars.append(chr(int(code)))
        except (TypeError, ValueError, OverflowError):
            continue
    return "".join(chars).replace("\x00", "")


def _decode_h5_node(f, node, cache: dict, depth: int = 0):
    import h5py

    if depth > 12:
        return None
    if isinstance(node, h5py.Reference):
        key = str(node)
        if key in cache:
            return cache[key]
        cache[key] = None
        decoded = _decode_h5_node(f, f[node], cache, depth + 1)
        cache[key] = decoded
        return decoded

    if isinstance(node, h5py.Dataset):
        cls = _h5_matlab_class(node)
        if cls == "char":
            return _decode_h5_char(node[()])
        raw = node[()]
        if isinstance(raw, h5py.Reference) or (
            isinstance(raw, np.ndarray) and raw.dtype == object
        ):
            refs = np.atleast_1d(raw)
            out = []
            for ref in refs.ravel(order="F"):
                if isinstance(ref, h5py.Reference) and bool(ref):
                    out.append(_decode_h5_node(f, ref, cache, depth + 1))
                else:
                    out.append(ref)
            arr = np.empty(refs.size, dtype=object)
            arr[:] = out
            return arr.reshape(refs.shape, order="F")
        arr = np.array(raw)
        if arr.ndim >= 2:
            arr = np.transpose(arr)
        return arr

    if isinstance(node, h5py.Group):
        fields = [
            k for k in node.keys()
            if not str(k).startswith("#") and k not in ("#refs#", "#subsystem#")
        ]
        decoded = {k: _decode_h5_node(f, node[k], cache, depth + 1) for k in fields}
        n_elem = None
        for v in decoded.values():
            if isinstance(v, np.ndarray) and v.dtype == object:
                n_elem = v.size
                break
            if _is_numeric_array(v) and v.ndim >= 1 and v.shape[0] > 1:
                n_elem = v.shape[0]
                break
        if n_elem and n_elem > 1:
            records = []
            for i in range(n_elem):
                rec = {}
                for k, v in decoded.items():
                    if isinstance(v, np.ndarray) and v.shape[:1] == (n_elem,):
                        rec[k] = v[i]
                    else:
                        rec[k] = v
                records.append(rec)
            return records
        return decoded

    return node


def _load_h5(path: str) -> dict[str, Any]:
    import h5py

    out: dict[str, Any] = {}
    with h5py.File(path, "r") as f:
        cache: dict = {}
        for key in f.keys():
            if str(key).startswith("#"):
                continue
            out[key] = _decode_h5_node(f, f[key], cache)
    return out


def load_mat(path: str) -> dict[str, Any]:
    """Load a .mat file (v7 scipy first, then HDF5 v7.3)."""
    try:
        data = _load_scipy(path)
        data = {k: v for k, v in data.items() if not k.startswith("__")}
        if data:
            return data
    except Exception as exc:
        scipy_err = exc
    else:
        scipy_err = None
    try:
        return _load_h5(path)
    except Exception as exc:
        parts = []
        if scipy_err is not None:
            parts.append(f"scipy: {scipy_err}")
        parts.append(f"h5py: {exc}")
        raise RuntimeError(f"Could not read {path} ({'; '.join(parts)})") from exc


# ---------------------------------------------------------------------------
# Structure dump
# ---------------------------------------------------------------------------

def _brief(value: Any, max_len: int = 90) -> str:
    if value is None:
        return "None"
    if isinstance(value, (str, bytes)):
        text = _as_str(value)
        return repr(text if len(text) <= max_len else text[:max_len] + "...")
    if isinstance(value, (int, float, np.integer, np.floating)):
        return str(value)
    if isinstance(value, dict):
        keys = list(value.keys())
        return f"dict keys={keys[:12]}{'...' if len(keys) > 12 else ''}"
    if isinstance(value, list):
        if not value:
            return "list[]"
        return f"list[{len(value)}] first={type(value[0]).__name__}"
    if isinstance(value, np.ndarray):
        if value.dtype == object:
            return f"object ndarray shape={value.shape}"
        return f"ndarray shape={value.shape} dtype={value.dtype}"
    if hasattr(value, "__dict__"):
        keys = [k for k in vars(value) if not k.startswith("_")]
        return f"{type(value).__name__} fields={keys[:12]}"
    return type(value).__name__


def summarize_mat(obj: Any, prefix: str = "", depth: int = 0, max_depth: int = 4) -> list[str]:
    lines: list[str] = []
    if depth > max_depth:
        lines.append(f"{prefix}...")
        return lines
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).startswith("__"):
                continue
            lines.append(f"{prefix}{k}: {_brief(v)}")
            if isinstance(v, (dict, list, np.ndarray)) or hasattr(v, "__dict__"):
                lines.extend(summarize_mat(v, prefix + "  ", depth + 1, max_depth))
        return lines
    if isinstance(obj, list) and obj:
        lines.append(f"{prefix}[0]: {_brief(obj[0])}")
        lines.extend(summarize_mat(obj[0], prefix + "  ", depth + 1, max_depth))
        return lines
    if isinstance(obj, np.ndarray) and obj.dtype == object and obj.size:
        first = obj.ravel()[0]
        lines.append(f"{prefix}[0]: {_brief(first)}")
        lines.extend(summarize_mat(first, prefix + "  ", depth + 1, max_depth))
        return lines
    if hasattr(obj, "__dict__"):
        for k, v in vars(obj).items():
            if k.startswith("_"):
                continue
            lines.append(f"{prefix}{k}: {_brief(v)}")
            if isinstance(v, (dict, list, np.ndarray)) or hasattr(v, "__dict__"):
                lines.extend(summarize_mat(v, prefix + "  ", depth + 1, max_depth))
    return lines


def print_mat_summary(path: str) -> dict[str, Any]:
    print("=" * 72)
    print(path)
    print("=" * 72)
    data = load_mat(path)
    for line in summarize_mat(data):
        print(line)
    return data


# ---------------------------------------------------------------------------
# Rate-map extraction
# ---------------------------------------------------------------------------

@dataclass
class RateMaps:
    """One tunnel's linearized CA1 maps.

    ``rates`` is (n_maps, n_bins). Each row is one cell × flight direction.
    ``cell_id`` / ``direction`` align to rows so the two directions of the same
    neuron can be plotted together (Fig. 2e analog).
    """

    length_m: float
    path: str
    x: np.ndarray
    rates: np.ndarray
    cell_id: np.ndarray
    direction: np.ndarray
    source_name: str = ""
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def n_maps(self) -> int:
        return int(self.rates.shape[0])

    @property
    def n_bins(self) -> int:
        return int(self.rates.shape[1])

    @property
    def bin_m(self) -> float:
        if self.x.size >= 2:
            return float(np.median(np.diff(self.x)))
        return DEFAULT_BIN_M

    def by_cell(self) -> dict[Any, dict[int, np.ndarray]]:
        grouped: dict[Any, dict[int, np.ndarray]] = {}
        for i in range(self.n_maps):
            grouped.setdefault(self.cell_id[i], {})[int(self.direction[i])] = self.rates[i]
        return grouped


def _iter_named_arrays(obj: Any, prefix: str = "", depth: int = 0):
    if depth > 6:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            name = f"{prefix}.{k}" if prefix else str(k)
            yield from _iter_named_arrays(v, name, depth + 1)
        return
    if isinstance(obj, list):
        yield prefix, obj
        if obj:
            yield from _iter_named_arrays(obj[0], prefix + "[0]", depth + 1)
        return
    if isinstance(obj, np.ndarray):
        yield prefix, obj
        if obj.dtype == object and obj.size:
            yield from _iter_named_arrays(obj.ravel()[0], prefix + "[0]", depth + 1)
        return
    mapping = _as_mapping(obj)
    if mapping is not None and mapping is not obj:
        yield from _iter_named_arrays(mapping, prefix, depth)
        return


def _stack_object_vectors(arr: np.ndarray) -> Optional[np.ndarray]:
    items = [x for x in np.ravel(arr) if x is not None]
    vecs = []
    for item in items:
        if _is_numeric_array(item):
            y = _squeeze_numeric(item)
            if y.ndim == 1 and y.size >= 20:
                vecs.append(y)
    if len(vecs) < 5:
        return None
    n = int(np.median([v.size for v in vecs]))
    vecs = [v for v in vecs if v.size == n]
    if len(vecs) < 5:
        return None
    stacked = np.vstack(vecs)
    stacked[~np.isfinite(stacked)] = np.nan
    stacked[stacked < 0] = np.nan
    return stacked


def _as_rate_matrix(arr: np.ndarray) -> Optional[np.ndarray]:
    if arr.dtype == object:
        return _stack_object_vectors(arr)
    if not _is_numeric_array(arr):
        return None
    y = np.array(arr, dtype=float)
    y = np.squeeze(y)
    if y.ndim == 1 and y.size >= 50:
        return y[None, :]
    if y.ndim == 2:
        n0, n1 = y.shape
        if min(n0, n1) < 4 or max(n0, n1) < 30:
            return None
        # Prefer cells × bins, with bins matching ~0.2 m sampling of 100–200 m.
        if n1 >= 30 and n0 < n1 * 4:
            rates = y
        elif n0 >= 30 and n1 < n0 * 4:
            rates = y.T
        else:
            rates = y if n0 <= n1 else y.T
        rates = rates.astype(float)
        rates[~np.isfinite(rates)] = np.nan
        return rates
    if y.ndim == 3:
        bin_axis = int(np.argmax(y.shape))
        remaining = [ax for ax in range(3) if ax != bin_axis]
        dir_axis = remaining[0] if y.shape[remaining[0]] <= y.shape[remaining[1]] else remaining[1]
        if y.shape[dir_axis] > 8:
            dir_axis = remaining[1]
        cell_axis = [ax for ax in remaining if ax != dir_axis][0]
        y2 = np.moveaxis(y, [cell_axis, bin_axis, dir_axis], [0, 1, 2])
        n_cells, n_bins, n_dir = y2.shape
        if n_bins < 30 or n_cells < 4:
            return None
        rates = np.concatenate([y2[:, :, d] for d in range(n_dir)], axis=0).astype(float)
        rates[~np.isfinite(rates)] = np.nan
        cell_id = np.concatenate([np.arange(n_cells) for _ in range(n_dir)])
        direction = np.concatenate([np.full(n_cells, d, dtype=int) for d in range(n_dir)])
        return {"rates": rates, "cell_id": cell_id, "direction": direction}
    return None


def _score_candidate(name: str, rates: np.ndarray) -> float:
    if _name_matches(name, SKIP_NAME_HINTS):
        return -100.0
    score = 0.0
    if _name_matches(name, RATE_NAME_HINTS):
        score += 12.0
    if "ca1" in _norm_name(name):
        score += 2.0
    n_maps, n_bins = rates.shape
    if n_maps < 5 or n_bins < 30:
        return -50.0
    finite = rates[np.isfinite(rates)]
    if finite.size < 50:
        return -50.0
    frac_pos = float(np.mean(finite > 0))
    score += 3.0 * frac_pos
    # Rate maps are sparse-ish and nonnegative; occupancy is smoother.
    score += min(n_maps, 400) / 80.0
    score += min(n_bins, 2000) / 400.0
    return score


def _extract_position(named_arrays: list[tuple[str, Any]], n_bins: int, length_m: float) -> np.ndarray:
    best = None
    best_score = -1e9
    for name, arr in named_arrays:
        if not _is_numeric_array(arr):
            continue
        y = _squeeze_numeric(arr)
        if y.ndim != 1 or y.size != n_bins:
            continue
        score = 5.0 if _name_matches(name, POS_NAME_HINTS) else 0.0
        span = float(np.nanmax(y) - np.nanmin(y)) if np.isfinite(y).any() else 0.0
        if 0.5 * length_m <= span <= 1.5 * length_m:
            score += 8.0
        if score > best_score:
            best_score = score
            best = y
    if best is not None and best_score >= 5:
        return np.asarray(best, dtype=float)
    return np.arange(n_bins, dtype=float) * DEFAULT_BIN_M


def _maps_from_record_list(records: list[Any]) -> Optional[dict[str, np.ndarray]]:
    if len(records) < 5:
        return None
    rate_rows = []
    cell_ids = []
    directions = []
    for i, rec in enumerate(records):
        rec = _as_mapping(rec)
        if rec is None:
            continue
        rate_items = []
        for k, v in rec.items():
            if _name_matches(k, SKIP_NAME_HINTS):
                continue
            if not (_name_matches(k, RATE_NAME_HINTS) or _norm_name(k) in {"fr", "r", "map"}):
                if not (_is_numeric_array(v) and np.squeeze(np.asarray(v)).ndim == 1
                        and np.squeeze(np.asarray(v)).size >= 30):
                    continue
            stacked = _as_rate_matrix(np.asarray(v)) if not isinstance(v, dict) else None
            if isinstance(stacked, dict):
                for j, row in enumerate(stacked["rates"]):
                    rate_items.append((k, row, int(stacked["direction"][j])))
            elif isinstance(stacked, np.ndarray):
                for j, row in enumerate(np.atleast_2d(stacked)):
                    dir_guess = 0
                    if _name_matches(k, DIR_NAME_HINTS):
                        nums = re.findall(r"\d+", k)
                        if nums:
                            dir_guess = int(nums[-1]) % 4
                    elif stacked.shape[0] > 1:
                        dir_guess = j
                    rate_items.append((k, row, dir_guess))
        if not rate_items:
            # maybe the record itself is a vector
            continue
        for j, (k, row, d) in enumerate(rate_items):
            rate_rows.append(np.asarray(row, dtype=float))
            cell_ids.append(i)
            directions.append(d)
    if len(rate_rows) < 5:
        return None
    n = int(np.median([r.size for r in rate_rows]))
    keep = [r for r in rate_rows if r.size == n]
    if len(keep) < 5:
        return None
    idx = [i for i, r in enumerate(rate_rows) if r.size == n]
    rates = np.vstack(keep)
    rates[~np.isfinite(rates)] = np.nan
    return {
        "rates": rates,
        "cell_id": np.asarray(cell_ids)[idx],
        "direction": np.asarray(directions)[idx],
    }


def _extract_ulanovsky_cells(data: dict[str, Any], length_m: float, path: str) -> Optional[RateMaps]:
    """Layout used by the Maimon/Eliav CA1_bats_*m_linear.mat files."""
    cells = data.get("cells")
    if cells is None:
        return None
    cells = np.atleast_1d(cells).ravel()
    if cells.size < 3:
        return None
    first = _as_mapping(cells[0])
    if first is None or "FR_map_final" not in first:
        return None

    rates = []
    cell_ids = []
    directions = []
    x = None
    bin_m = DEFAULT_BIN_M
    n_skip = 0
    for i, cell in enumerate(cells):
        rec = _as_mapping(cell)
        if rec is None:
            n_skip += 1
            continue
        details = _as_mapping(rec.get("details")) or {}
        remove = details.get("remove", 0)
        try:
            if remove is not None and float(remove) != 0:
                n_skip += 1
                continue
        except (TypeError, ValueError):
            pass
        cid = details.get("cell_ID", i)
        if isinstance(cid, np.ndarray):
            cid = "".join(map(str, np.ravel(cid)))
        if cid in (None, "", "nan"):
            cid = i
        fr = _as_mapping(rec.get("FR_map_final"))
        if fr is None:
            n_skip += 1
            continue
        dir_names = [k for k in fr.keys() if _norm_name(k).startswith("dir")]
        if not dir_names:
            dir_names = list(fr.keys())
        for d, dname in enumerate(sorted(dir_names)):
            dmap = _as_mapping(fr[dname]) or {}
            psth = dmap.get("PSTH", fr[dname] if _is_numeric_array(fr[dname]) else None)
            if psth is None:
                continue
            y = _squeeze_numeric(np.asarray(psth, dtype=float))
            if y.ndim != 1 or y.size < 30:
                continue
            if x is None:
                centers = dmap.get("bin_centers")
                if _is_numeric_array(np.asarray(centers) if centers is not None else np.array([])):
                    x = _squeeze_numeric(np.asarray(centers, dtype=float))
                    if x.size != y.size:
                        x = None
                bs = dmap.get("bin_size")
                if bs is not None:
                    try:
                        bin_m = float(np.asarray(bs).squeeze())
                    except (TypeError, ValueError):
                        pass
            y = y.copy()
            # Keep the raw PSTH. map01 is a binary field mask, not occupancy;
            # remaining NaNs are low-occupancy bins (paper discards <0.75 s/m).
            y[~np.isfinite(y)] = np.nan
            rates.append(y)
            cell_ids.append(cid)
            directions.append(d)
    if len(rates) < 5:
        return None
    n = int(np.median([r.size for r in rates]))
    keep_i = [i for i, r in enumerate(rates) if r.size == n]
    stacked = np.vstack([rates[i] for i in keep_i])
    if x is None or np.asarray(x).size != n:
        x = (np.arange(n) + 0.5) * bin_m
    print(
        f"  extracted {stacked.shape[0]} maps × {stacked.shape[1]} bins "
        f"from 'cells.FR_map_final' ({n_skip} cells skipped)"
    )
    return RateMaps(
        length_m=float(length_m),
        path=path,
        x=np.asarray(x, dtype=float),
        rates=stacked,
        cell_id=np.asarray(cell_ids)[keep_i],
        direction=np.asarray(directions, dtype=int)[keep_i],
        source_name="cells.FR_map_final",
    )


def extract_rate_maps(data: dict[str, Any], length_m: float, path: str = "") -> RateMaps:
    specialized = _extract_ulanovsky_cells(data, length_m, path)
    if specialized is not None:
        return specialized
    named = list(_iter_named_arrays(data))
    candidates = []
    for name, arr in named:
        if isinstance(arr, list) and arr and _as_mapping(arr[0]) is not None:
            packed = _maps_from_record_list(arr)
            if packed is not None:
                candidates.append((name, packed, 9.0))
            continue
        if isinstance(arr, np.ndarray) and (arr.dtype == object or arr.dtype.names):
            packed = _maps_from_record_list(list(np.ravel(arr)))
            if packed is not None:
                candidates.append((name, packed, 8.0))
        stacked = _as_rate_matrix(arr) if isinstance(arr, np.ndarray) else None
        if isinstance(stacked, dict):
            score = _score_candidate(name, stacked["rates"])
            candidates.append((name, stacked, score))
        elif isinstance(stacked, np.ndarray):
            score = _score_candidate(name, stacked)
            packed = {
                "rates": stacked,
                "cell_id": np.arange(stacked.shape[0]),
                "direction": np.zeros(stacked.shape[0], dtype=int),
            }
            candidates.append((name, packed, score))

    if not candidates:
        raise RuntimeError(
            f"No rate-map array found in {path or 'mat file'}. "
            "Re-run with --inspect and map the keys by hand."
        )
    candidates.sort(key=lambda c: c[2], reverse=True)
    name, packed, score = candidates[0]
    if score < 0:
        raise RuntimeError(
            f"Best rate-map candidate '{name}' scored {score:.1f} in {path}."
        )
    rates = packed["rates"]
    x = _extract_position(named, rates.shape[1], length_m)
    print(
        f"  extracted {rates.shape[0]} maps × {rates.shape[1]} bins "
        f"from '{name}' (score={score:.1f})"
    )
    return RateMaps(
        length_m=float(length_m),
        path=path,
        x=np.asarray(x, dtype=float),
        rates=rates,
        cell_id=np.asarray(packed["cell_id"]),
        direction=np.asarray(packed["direction"], dtype=int),
        source_name=name,
    )


def length_from_filename(path: str) -> Optional[float]:
    m = re.search(r"(\d+)\s*m", os.path.basename(path), flags=re.I)
    if m:
        return float(m.group(1))
    return None


def discover_tunnel_files(root: Optional[str] = None) -> dict[int, str]:
    folder = data_dir(root)
    search_roots = [folder]
    for sub in ("data_nature", "data_science"):
        search_roots.append(os.path.join(folder, sub))
    found: dict[int, str] = {}
    for length, name in TUNNEL_FILES.items():
        for base in search_roots:
            path = os.path.join(base, name)
            if os.path.isfile(path):
                found[length] = path
                break
        if length in found:
            continue
        for base in search_roots:
            if not os.path.isdir(base):
                continue
            for fn in os.listdir(base):
                if fn.lower().endswith(".mat") and f"{length}m" in fn.lower() and "ca1" in fn.lower():
                    found[length] = os.path.join(base, fn)
                    break
            if length in found:
                break
    return found


def load_all_tunnels(root: Optional[str] = None, inspect: bool = False) -> dict[int, RateMaps]:
    files = discover_tunnel_files(root)
    if not files:
        folder = data_dir(root)
        listing = []
        if os.path.isdir(folder):
            listing = sorted(os.listdir(folder))
        raise FileNotFoundError(
            f"No CA1_bats_*m_linear.mat files found in {folder}. "
            f"Directory contents: {listing[:40] if listing else '(missing or empty)'}. "
            "If they are Dropbox online-only, make them available locally first."
        )
    out: dict[int, RateMaps] = {}
    for length, path in sorted(files.items()):
        print(f"\nLoading {length} m: {path}")
        data = print_mat_summary(path) if inspect else load_mat(path)
        if inspect:
            print()
        out[length] = extract_rate_maps(data, length_m=float(length), path=path)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect / load CA1 bat .mat files")
    parser.add_argument("--path", type=str, default="", help="Single .mat file")
    parser.add_argument("--data-dir", type=str, default="", help="Folder containing the three tunnels")
    args = parser.parse_args()
    if args.path:
        print_mat_summary(args.path)
        length = length_from_filename(args.path) or 200.0
        maps = extract_rate_maps(load_mat(args.path), length_m=length, path=args.path)
        print(f"maps={maps.n_maps}, bins={maps.n_bins}, bin={maps.bin_m:.3f} m")
        return
    root = None
    if args.data_dir:
        root = os.path.abspath(os.path.join(args.data_dir, ".."))
    load_all_tunnels(root=root, inspect=True)


if __name__ == "__main__":
    main()
