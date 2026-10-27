# Charged Particle Dynamics

[my-website]: https://AJG91.github.io "my-website"

This repository showcases how one would numerically calculate the dynamics of a charged particle in an electromagnetic field.

## Getting Started

* This project relies on `python=3.12`. It was not tested with different versions
* Clone the repository to your local machine
* Once you have, `cd` into this repo and create the virtual environment (assuming you have `conda` installed) via
```bash
conda env create -f environment.yml
```
* Enter the virtual environment with `conda activate charged-particle-dynamics-env`
* Install the packages in the repo root directory using `pip install -e .` (you only need the `-e` option if you intend to edit the source code in `charged_particle_dynamics/`)

## Example

See [my website][my-website] for results and examples on how to use this code.

## Citation

If you use this project, please use the citation information provided by GitHub via the **“Cite this repository”** button or cite it as follows:

```bibtex
@software{Garcia2026CPD,
  author = {Alberto J. Garcia},
  title = {The Dynamics of a Charged Particle in an Electromagnetic Field},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/AJG91/charged-particle-dynamics},
  license = {MIT}
}
```