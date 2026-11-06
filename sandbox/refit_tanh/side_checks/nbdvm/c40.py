reevaluated = {(x["dataset"], int(x["row"]["layer"]), float(x["row"]["gain"]), float(x["row"]["eta"]),
                float(x["row"]["scale"])): (x["loss"], x["sem"])
               for x in pickle.load(open(os.path.join(SCORES_DIR, "tanh_reevaluated_top20.pkl"), "rb"))}
for ds, cfg in CHOSEN.items():
    targets = pickle.load(open(targets_path(ds), "rb"))
    losses = []
    for L, t in sorted(targets["lengths"].items()):
        m = model_stats[ds][L]
        model = {"delta_m": m["lag_m"], "rho": m["rho"], "half_width_m": np.array([m["half_width_m"]]),
                 "n_fields": m["n_fields"], "widths": m["widths"], "coverage": m["coverage"]}
        losses.append(combine_losses(score_against_length(model, t)))
    key = (ds, cfg["layer"], cfg["gain"], cfg["eta"], cfg["input_scale_m"])
    print(f"{cfg['label']}: loss {np.mean(losses):.3f}, at selection {reevaluated[key][0]:.3f} +- {reevaluated[key][1]:.3f}")
