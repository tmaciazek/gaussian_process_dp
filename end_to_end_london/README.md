## End-to-end Private Posterior Sampling

First download the [Price Paid Data](https://www.gov.uk/government/statistical-data-sets/price-paid-data-downloads) from 2018 and 2017. Then, download the [postcode lookup table](https://geoportal.statistics.gov.uk/datasets/6fff67d204fd4f339591ed667a6e3642/about). If the property sales data is `pp-2017.csv` and the postcode lookup table is in the file `NSPL.csv`. This can be downloaded by running
```
chmod +x download_price_paid_and_postcodes.sh
./download_price_paid_and_postcodes.sh
```
To publicly calibrate the covariate bounds using public 2017 data run:
```
python public_calibration_london.py --ppd pp-2017.csv --postcode-lookup NSPL.csv
```
To fit the non-private GP baseline hyperparameters run:
```
python london_gp_minibatch_sgd.py \
    --ppd pp-2018.csv \
    --postcode-lookup NSPL.csv \
    --epochs 2 \
    --batch-size 256 \
    --learning-rate 0.1 \
    --ell 0.2 \
    --sigma 0.5 \
    --r 1.0 --device mps --no-progress --clip-norm 10 --print-step-loss --noise-sd 0.
```
Use --gp-backend cuda for faster calculation on GPU or --gp-backend mps for faster calculation on Apple Metal chip.

To privately tune the hyperparameters on the private 2018 data run:
```
python london_gp_minibatch_dp_sgd.py \
  --ppd pp-2018.csv --postcode-lookup NSPL.csv \
  --public-calibration-json public_calibration_data.json \
  --epsilon0 9 --region-margin 1. \
  --steps 55 --batch-size 256 --grad-clip 1  --grad-noise-sd 1.12 \
  --M-aux 2 --epsilon-1 0.01 \
  --min-ell 0.05 --max-ell 0.5 --min-r 3 --max-r 10 \
  --min-sigma 0.1 --max-sigma 1 \
  --ell 0.2 --r 8 --sigma 0.5 --out london_dp_sgd.json --learning-rate 0.1 --threshold 13.12 --report-every 1 --all-train
```
To plot the resulting maps run:
```
python plot_london_excursion.py \
    --ppd pp-2018.csv \
    --postcode-lookup NSPL.csv \
    --gp-backend mps \
    --n-sample-paths 2 --seed 2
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

