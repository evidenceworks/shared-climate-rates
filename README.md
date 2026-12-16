# Shared climate rates and the reach of biodiversity payments

This repository provides the European land-use coefficients, code and results for the analysis of shared climate rates and biodiversity payments in 23 EU countries.

[Open in Google Colab](https://colab.research.google.com/github/evidenceworks/shared-climate-rates/blob/main/notebooks/reproduce.ipynb)

Run all cells on a CPU runtime. **Core**, selected by default, recomputes the analysis; **Quick** checks the supplied results and certificates. The notebook downloads the files, prepares Python 3.12.16 and returns `ERE_Core_Results.zip` or `ERE_Quick_Results.zip`, including timings and verification results.

For local execution, install the pinned packages in Python 3.12. Core requires Linux x86-64 with NumPy `longdouble.nmant == 63`.

```sh
python -m pip install -r requirements.txt
python code/reproduce.py --full --output runs
```

Omit `--full` for Quick. [Results and optional figures](docs/results.md) · [Data definitions](docs/data.md) · [File index](docs/files.csv)

[Source coefficients](https://doi.org/10.5061/dryad.b2rbnzsvt) are CC0. Code is MIT-licensed; original documentation and outputs are CC BY 4.0. See [licenses and attribution](LICENSES/README.md).
