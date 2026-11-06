Noise-matched model rate maps (exploratory side study; nothing here is used by the paper build)

Question: does the model-to-data comparison of Fig. 3 change when the model maps are "recorded" like
the data (rates in Hz, Poisson spike counts with the data's dwell time, data bin size, data smoothing,
data NaN masks) instead of being compared as noise-free deterministic maps?

Files
  common.py           shared code: network simulation (as in fig3_data_vs_model.ipynb), the recording
                      pipeline (TrackSetup.record), field statistics with inclusion criteria; field and
                      loss definitions are imported read-only from code/ca1_analysis (analysis.py,
                      match_params.py).
  data_processing.py  task 1: infers bin size, smoothing kernel, speed filter, dwell time and passes
                      from resSave.mat (rats) and the bat rate maps; writes cache/processing.pkl and
                      out/processing_summary.txt
  evaluate.py         task 3: selected configurations, 8 networks x 2000 units per track, noise-free
                      (paper procedure, 160 bins) vs data-binned vs noise-matched (+ variants)
                      -> out/eval_<tag>.pkl ; --newfit uses the best tanh rows of
                      code/ca1_analysis/match_out/*_scores_tanh.csv (tag newfit)
  refit.py            task 4: coarse tanh grid with the noise-free and noise-matched pipelines on the
                      same networks (3 networks x 500 units) -> out/refit_<dataset>.csv
  report.py           -> out/summary.txt (tables of everything above)
  figure.py           -> out/noise_model_diagnostic.png (longest track of each dataset)

Rerun (about 10 min on 40 cores; needs data/ as described in code/README.md)
  cd sandbox/noise_model
  python data_processing.py
  python evaluate.py --n-nets 8 --workers 40 --tag selected
  python evaluate.py --n-nets 8 --workers 40 --newfit --tag newfit      # optional
  python refit.py --dataset both --workers 40
  python report.py --tags selected newfit
  python figure.py --tag selected
OMP/OPENBLAS threads are set to 1 in common.py.
  (.gitignore here keeps cache/ (copies of the recordings) and out/*.pkl (~85 MB each) out of git.)
