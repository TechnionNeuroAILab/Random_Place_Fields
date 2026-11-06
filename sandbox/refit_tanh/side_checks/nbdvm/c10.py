root = project_root()
data = {
    "rich2014": {int(L): m for L, m in maps_by_track_length(load_all_sessions(root=root, download=False)).items()},
    "ca1_bats": {int(L): m for L, m in load_all_tunnels(root=root).items()},
}
for ds, tracks in data.items():
    for L, maps in sorted(tracks.items()):
        silent = int(np.sum(~(np.nan_to_num(maps.rates) > 0).any(axis=1)))
        print(f"{CHOSEN[ds]['label']}  {L:3d} m: {maps.n_maps:4d} maps of {len(np.unique(maps.cell_id)):3d} cells "
              f"({silent:3d} silent maps), {maps.n_bins:4d} bins (bin = {maps.bin_m:.3f} m)")
