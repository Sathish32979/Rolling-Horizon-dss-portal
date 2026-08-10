# Rolling-Horizon Nurse Rostering Decision Support System

A web-based decision support portal for hospital nurse rostering that generates feasible schedules, repairs them when disruptions occur, and minimizes unnecessary changes. The system combines optimization techniques with demand-scenario and absence-aware policies to improve robustness, fairness, and operational efficiency.

## Features

- **Rolling-Horizon Optimization**: Generates nurse duty rosters across a configurable planning horizon
- **Fairness Auditing**: Gini coefficient, workload equity, and over/under-work detection
- **Demand Uncertainty**: Stochastic patient demand with configurable fuzziness and scenario analysis
- **Repairable Schedules**: Automatic repairs when updated demand or absences are revealed
- **Manual Overrides**: Interactive schedule editing with explainable repair decisions
- **Performance Metrics**: Feasibility, fairness disparity, disruption cost, repair latency, and scenario feasibility

## Project Structure

```
rolling-horizon-dss-portal/
├── src/
│   ├── app.py                      # Inner-product engine demo
│   └── nurse_rostering_dss.py      # Main DSS portal
├── tests/
│   └── test_engine.py              # Unit tests for optimization engine
├── docs/
│   └── architecture.md             # System architecture documentation
├── requirements.txt                # Python dependencies
├── .gitignore                      # Git ignore rules
└── README.md                       # Project documentation
```

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/Sathish32979/Rolling-Horizon-dss-portal.git
   cd Rolling-Horizon-dss-portal
   ```

2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the main DSS portal:
```bash
streamlit run src/nurse_rostering_dss.py
```

Run the inner-product engine demo:
```bash
streamlit run src/app.py
```

## Configuration

The system supports the following configurable parameters via the sidebar UI:

- Number of nurses (5-50)
- Planning horizon in days (7-30)
- Demand uncertainty level (0.0-1.0)
- Absence rate (0.0-0.3)
- Optimization objective (balanced, fairness, skill_priority)
- Nurse composition (full-time, part-time, casual percentages)

## Metrics

The system evaluates performance using:

- **Feasibility**: Percentage of staffing requirements met
- **Fairness Disparity**: Standard deviation of workload across nurses
- **Disruption Cost**: Cost incurred from schedule repairs
- **Repair Latency**: Time taken to execute repairs
- **Scenario Feasibility**: Robustness under hidden demand scenarios

## Technology Stack

- Python 3.9+
- Streamlit (Web UI)
- NumPy (Numerical computing)
- Pandas (Data manipulation)
- Matplotlib (Visualization)

## License

MIT License
