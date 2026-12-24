# NSGACME-III: minimal optimization materials

Python 3.10+ is required. The optimization package uses the Python standard library.
Run commands from this directory.

    python -m nsgacme.cli validate --scenario data/FSA_03
    python -m nsgacme.cli run --scenario data/FSA_03 --config configs/formal.json --mode proposed --seed 21 --output results/example.json
    python run_round2_serial.py

The serial runner covers the additional elite-only, sensitivity and convergence runs.
It writes results/round2_serial_20261218 and resumes completed runs.
The formal configuration uses the tuned stage decay and elite quota.

The main validation uses FSA_03 through FSA_10 and seeds 21–23.
The 8-, 10- and 12-state input sets contain the selected distance and geometric
visibility matrices, default links and node metadata. Distances are in metres.
Orbital positions were generated with TudatPy; geometric visibility and distances
were computed from those positions. Raw ephemerides are outside this minimal
optimization package. The summaries retain the measured results used in the paper.
Wall-clock timings depend on the execution environment.

The baseline methods are independent adaptations of the published descriptions.
The supplied serial runner covers the additional runs, not every experiment in the paper.
