# Quietly Exposed

Team 04, CISC7204 Data Science. Gao Peng contributed to data preparation and integration.

## Research question

How do multiple jobholding, usual part-time work, and involuntary part-time work vary across occupational AI-exposure groups among employed U.S. adults from January 2022 through September 2026?

## Data sources and usage

- [IPUMS CPS](https://cps.ipums.org/cps/) supplied Basic Monthly survey microdata. Obtain your own extract under the provider's [terms of use](https://cps.ipums.org/cps/terms.shtml). This repository contains grouped rates only.
- [GPTs are GPTs](https://github.com/openai/GPTs-are-GPTs) supplied occupation-level exposure scores. Consult the source repository for its license and attribution requirements.
- The pipeline uses an IPUMS OCC–OCCSOC crosswalk and a BLS SOC 2010-to-2018 crosswalk. Obtain crosswalk inputs from their providers and follow their respective usage terms.

## Methods

The team aligned occupation codes with exposure scores, formed weighted exposure terciles using the human-rated beta measure, and estimated outcome rates with CPS final person weights (WTFINL). The official involuntary part-time measure uses WKSTAT codes 21 and 22. Python and pandas supported data processing, and Matplotlib was used for the figures.

## Findings and limitation

Usual part-time work was 18.58% in the low-exposure group and 12.57% in the high-exposure group, a 6.01 percentage-point difference. Official involuntary part-time work was also less prevalent in the high-exposure group (1.78% versus 4.73%). Multiple jobholding peaked in the middle group (6.32%). Occupational exposure scores describe potential task exposure, so these comparisons are descriptive associations. October 2025 is missing, and 2026 coverage is partial.

![Weighted job-quality indicators by exposure group](images/fig1_main_rates.png)

![Official involuntary part-time rates and exploratory proxy](images/fig2_official_vs_proxy.png)

## Run the analysis

Run these commands from the repository root after activating a Python virtual environment.

```bash
python -m pip install -r requirements.txt
python summarize.py
```

The included aggregate CSV lets you reproduce the headline comparisons without a CPS account. For the full preparation pipeline, acquire the source files specified in [the script](src/build_analysis_table_v2.py), place them under the paths defined at its top, and run:

```bash
python src/build_analysis_table_v2.py
```

The original extract and exact source versions are needed to reproduce the original microdata run.
