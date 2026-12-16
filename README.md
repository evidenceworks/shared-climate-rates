# Shared climate rates and the reach of biodiversity payments

This repository provides the European land-use coefficients, code and results for the analysis of shared climate rates and biodiversity payments in 23 EU countries.

[Open in Google Colab](https://colab.research.google.com/github/evidenceworks/shared-climate-rates/blob/main/notebooks/reproduce.ipynb)

Select **Core** to recompute the analysis or **Quick** to check the supplied results and certificates, then run all cells. The notebook downloads the files, prepares an isolated Python 3.12 environment and returns a results ZIP with a timing record. Use a CPU runtime. Allow about fifteen minutes for Core and one minute for Quick, including setup; times vary with the hardware and connection.

For local execution, install the pinned packages in Python 3.12. Core requires Linux x86-64 with NumPy `longdouble.nmant == 63`.

```sh
python -m pip install -r requirements.txt
python code/reproduce.py --full --output runs
```

Omit `--full` for Quick. [Results and optional figures](docs/results.md) · [Data definitions](docs/data.md) · [File index](docs/files.csv)

[Source coefficients](https://doi.org/10.5061/dryad.b2rbnzsvt) are CC0. Code is MIT-licensed; original documentation and outputs are CC BY 4.0. See [licenses and attribution](LICENSES/README.md).
