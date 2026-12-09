## End-to-end Private Posterior Sampling

First download the [Price Paid Data](https://www.gov.uk/government/statistical-data-sets/price-paid-data-downloads) from 2018 and 2017. Then, download the [postcode lookup table](https://geoportal.statistics.gov.uk/datasets/6fff67d204fd4f339591ed667a6e3642/about). If the property sales data is `pp-2017.csv` and the postcode lookup table is in the file `NSPL.csv`. This can be downloaded by running
```
chmod +x download_price_paid_and_postcodes.sh
./download_price_paid_and_postcodes.sh
```
(Optional) To fit the GP hyperparameters run:
```
python fit_transactions_gp_excursion_london_private_nll.py \
  --ppd pp-2017.csv \
  --postcode-lookup NSPL.csv \
  --threshold 13.0 \
  --gridsize 100 \
  --mincnt 1 \
  --epsilon0 9 \
  --M-Y 1.0 \
  --L 1 \
  --out-summary london_gp_summary.json \
  --no-show --gp-backend mps --centre --norm-aux-bound 2
```
Use --gp-backend cuda for faster calculation on GPU or --gp-backend mps for faster calculation on Apple Metal chip.

Saved parameters are already provided. Apply those hyperparameters to find the excursion set for 2018 data as follows:
```
python fit_transactions_gp_excursion_london_private_nll_json.py \
  --ppd pp-2018.csv \
  --postcode-lookup NSPL.csv \
  --hyperparams-json london_gp_summary.json \
  --n-sample-paths 2 \
  --path-grid-size 100 \
  --path-seed 0 \
  --gp-backend mps \
  --no-show \
  --centre --norm-aux-bound 2 --out-figure london.pdf
```

To reproduce the public-grid baseline, run
```
python plot_london_dp_transaction_sums.py \
  --transactions london_transactions_gp_transactions_from_json.csv \
  --public-summary london_transactions_gp_summary.json \
  --epsilon 9 \
  --grid-size 132 \
  --smooth-sigma 1 \
  --out-figure london_dp_transaction_sums.pdf \
  --out-csv london_dp_transaction_sums.csv \
  --out-summary london_dp_transaction_sums_summary.json \
  --no-show
```

