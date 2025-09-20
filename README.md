# ------ Statistical Arbitrage Dashboard ------ #

An interactive Streamlit dashboard for exploring **pairs trading** strategies.  
Implements rolling regression, z-score signals, trade segmentation, parameter sweep heatmaps, and after-cost P&L visualization.

# ------ Screenshot ------ #

![Dashboard Screenshot](screenshots/dashboardweb.png)

# ------ Features ------ #

 - hedge ratio estimation via beta/alpha
 - z-score and signals for trades
 - trade table with Profit/Loss and Sharpe
 - paramater heatmap
 - after-cost Profit/Loss

# ------ Quick Start ------ #

Clone the repo and set up the environment:

```bash
git clone https://github.com/<your-username>/StarArb2025.git
cd StarArb2025

# create & activate virtual environment
python -m venv .venv
# Windows
.\.venv\Scripts\activate
# Mac/Linux
source .venv/bin/activate

# install dependencies
pip install -r requirements.txt

# run the dashboard
python -m streamlit run StreamLitApp.py