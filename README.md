# Fuel Price Optimization

## Business Context

A retail petrol company operates in a competitive market, setting its own retail price once per day. The goal is to maximize daily profit by selecting the optimal price, considering both cost and competitor prices.

## Objective

Develop a system that recommends the optimum daily retail price to maximize total profit, using historical data and current market conditions.

## Data

- `oil_retail_history.csv`: ~2 years of daily data with columns:
  - `date`, `price`, `cost`, `comp1_price`, `comp2_price`, `comp3_price`, `volume`
- `today_example.json`: Example of known data at the start of a new day.

## Approach

1. **Data Exploration**: Analyzed demand dynamics, seasonality, and price relationships.
2. **Modeling**: Built a predictive model to estimate demand as a function of price, cost, and competitor prices.
3. **Optimization**: Designed an algorithm to recommend the price that maximizes expected profit, subject to business guardrails (e.g., limiting daily price changes, ensuring competitiveness).
4. **Validation**: Validated the approach using historical data and reported effectiveness.
5. **Deployment**: Provided a script to output a recommended price for any given input (e.g., `today_example.json`).

## Files

- `fuel_price_optimizer.py`: Main script for data processing, modeling, and price recommendation.
- `oil_retail_history.csv`: Historical data.
- `today_example.json`: Example input for prediction.
- `Fuel_Price_Optimization_Report.pdf`: Detailed report on methodology, validation, and results.
- `requirements.txt`: Python dependencies.

## Usage

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Run the optimizer:
   ```
   python fuel_price_optimizer.py --input today_example.json
   ```
   The script will output the recommended price for the day.

## Results

- The system demonstrates effective price recommendations, validated on historical data.
- Example output for `today_example.json` is included in `output.txt`.

## Recommendations & Extensions

- Incorporate more advanced machine learning models for demand prediction.
- Integrate real-time data feeds for dynamic pricing.
- Explore reinforcement learning for continuous improvement.
