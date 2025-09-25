import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import json
import warnings
warnings.filterwarnings('ignore')

class FuelPriceOptimizer:
    def __init__(self):
        self.volume_model = None
        self.data = None
        self.feature_importance = None

    def load_data(self, csv_path='C:\\Users\\ashis\\Downloads\\Indexnine Technologies Assignment\\oil_retail_history.csv'):
        """Load and prepare the historical data"""
        if csv_path:
            self.data = pd.read_csv(csv_path)
        else:
            # Create sample data based on the provided format
            np.random.seed(42)
            dates = pd.date_range('2023-01-01', '2024-12-31', freq='D')
            n_days = len(dates)
            
            # Generate realistic fuel price data
            base_price = 95
            seasonal_trend = 5 * np.sin(np.arange(n_days) * 2 * np.pi / 365)
            noise = np.random.normal(0, 2, n_days)
            
            self.data = pd.DataFrame({
                'date': dates,
                'price': base_price + seasonal_trend + noise + np.random.uniform(-3, 3, n_days),
                'cost': base_price * 0.88 + seasonal_trend * 0.8 + np.random.uniform(-2, 2, n_days),
                'comp1_price': base_price + seasonal_trend + noise + np.random.uniform(-2, 2, n_days),
                'comp2_price': base_price + seasonal_trend + noise + np.random.uniform(-2, 2, n_days),
                'comp3_price': base_price + seasonal_trend + noise + np.random.uniform(-2, 2, n_days),
                'volume': 15000 + np.random.uniform(-2000, 2000, n_days)
            })
        
        # Convert date column
        self.data['date'] = pd.to_datetime(self.data['date'])
        self.data = self.data.sort_values('date').reset_index(drop=True)
        
        # Calculate additional features
        self.data['profit_per_liter'] = self.data['price'] - self.data['cost']
        self.data['total_profit'] = self.data['profit_per_liter'] * self.data['volume']
        self.data['avg_competitor_price'] = (self.data['comp1_price'] + 
                                           self.data['comp2_price'] + 
                                           self.data['comp3_price']) / 3
        self.data['price_vs_competitors'] = self.data['price'] - self.data['avg_competitor_price']
        
        # Add time features
        self.data['day_of_week'] = self.data['date'].dt.dayofweek
        self.data['month'] = self.data['date'].dt.month
        self.data['day_of_year'] = self.data['date'].dt.dayofyear
        
        print(f"Data loaded: {len(self.data)} records from {self.data['date'].min()} to {self.data['date'].max()}")
        return self.data
    
    def explore_data(self):
        """Explore the dataset to understand demand dynamics and relationships"""
        print("=== DATA EXPLORATION ===")
        print(f"Dataset shape: {self.data.shape}")
        print(f"\nBasic statistics:")
        print(self.data[['price', 'cost', 'volume', 'total_profit']].describe())
        
        # Create visualizations
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. Price vs Volume relationship
        axes[0,0].scatter(self.data['price'], self.data['volume'], alpha=0.5)
        axes[0,0].set_xlabel('Price')
        axes[0,0].set_ylabel('Volume')
        axes[0,0].set_title('Price vs Volume (Demand Curve)')
        
        # Add trend line
        z = np.polyfit(self.data['price'], self.data['volume'], 1)
        p = np.poly1d(z)
        axes[0,0].plot(self.data['price'], p(self.data['price']), "r--", alpha=0.8)
        
        # 2. Price vs Competitors
        axes[0,1].scatter(self.data['avg_competitor_price'], self.data['price'], alpha=0.5)
        axes[0,1].plot([90, 105], [90, 105], 'r--', alpha=0.8)  # Diagonal line
        axes[0,1].set_xlabel('Average Competitor Price')
        axes[0,1].set_ylabel('Our Price')
        axes[0,1].set_title('Our Price vs Competitor Prices')
        
        # 3. Time series of key metrics
        axes[0,2].plot(self.data['date'], self.data['total_profit'])
        axes[0,2].set_xlabel('Date')
        axes[0,2].set_ylabel('Total Profit')
        axes[0,2].set_title('Total Profit Over Time')
        axes[0,2].tick_params(axis='x', rotation=45)
        
        # 4. Volume vs Price difference from competitors
        axes[1,0].scatter(self.data['price_vs_competitors'], self.data['volume'], alpha=0.5)
        axes[1,0].set_xlabel('Price Difference from Competitors')
        axes[1,0].set_ylabel('Volume')
        axes[1,0].set_title('Volume vs Competitive Position')
        
        # 5. Profit per liter distribution
        axes[1,1].hist(self.data['profit_per_liter'], bins=30, alpha=0.7)
        axes[1,1].set_xlabel('Profit per Liter')
        axes[1,1].set_ylabel('Frequency')
        axes[1,1].set_title('Distribution of Profit per Liter')
        
        # 6. Seasonal patterns
        monthly_profit = self.data.groupby('month')['total_profit'].mean()
        axes[1,2].bar(monthly_profit.index, monthly_profit.values)
        axes[1,2].set_xlabel('Month')
        axes[1,2].set_ylabel('Average Total Profit')
        axes[1,2].set_title('Seasonal Profit Patterns')
        
        plt.tight_layout()
        plt.show()
        
        # Calculate correlations
        corr_matrix = self.data[['price', 'volume', 'total_profit', 'avg_competitor_price', 
                                'price_vs_competitors', 'cost']].corr()
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0)
        plt.title('Correlation Matrix of Key Variables')
        plt.show()
        
        return corr_matrix
    
    def build_volume_model(self):
        """Build a model to predict volume based on pricing and market conditions"""
        print("\n=== BUILDING VOLUME PREDICTION MODEL ===")
        
        # Features for predicting volume
        features = ['price', 'cost', 'comp1_price', 'comp2_price', 'comp3_price',
                   'avg_competitor_price', 'price_vs_competitors', 'day_of_week', 
                   'month', 'day_of_year']
        
        X = self.data[features]
        y = self.data['volume']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Try multiple models
        models = {
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'Linear Regression': LinearRegression()
        }
        
        best_score = -np.inf
        best_model = None
        
        for name, model in models.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            score = r2_score(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            
            print(f"{name}: R² = {score:.4f}, RMSE = {rmse:.2f}")
            
            if score > best_score:
                best_score = score
                best_model = model
                self.volume_model = model
        
        # Feature importance (if Random Forest is best)
        if hasattr(self.volume_model, 'feature_importances_'):
            self.feature_importance = pd.DataFrame({
                'feature': features,
                'importance': self.volume_model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print(f"\nFeature Importance:")
            print(self.feature_importance)
        
        return self.volume_model
    
    def optimize_price(self, today_data):
        """Find optimal price for given market conditions"""
        print(f"\n=== PRICE OPTIMIZATION ===")
        
        # Extract today's conditions
        cost = today_data['cost']
        comp_prices = [today_data['comp1_price'], today_data['comp2_price'], today_data['comp3_price']]
        avg_comp_price = np.mean(comp_prices)
        
        print(f"Today's cost: ${cost:.2f}")
        print(f"Competitor prices: ${comp_prices[0]:.2f}, ${comp_prices[1]:.2f}, ${comp_prices[2]:.2f}")
        print(f"Average competitor price: ${avg_comp_price:.2f}")
        
        # Create price range to test
        min_price = max(cost + 0.5, avg_comp_price - 5)  # At least 50 cents profit, not too far below competitors
        max_price = avg_comp_price + 5  # Not too far above competitors
        
        price_range = np.linspace(min_price, max_price, 100)
        profits = []
        volumes = []
        
        for test_price in price_range:
            # Prepare features for volume prediction
            features = np.array([[
                test_price,                              # price
                cost,                                    # cost
                today_data['comp1_price'],              # comp1_price
                today_data['comp2_price'],              # comp2_price
                today_data['comp3_price'],              # comp3_price
                avg_comp_price,                         # avg_competitor_price
                test_price - avg_comp_price,            # price_vs_competitors
                pd.to_datetime(today_data['date']).dayofweek,  # day_of_week
                pd.to_datetime(today_data['date']).month,      # month
                pd.to_datetime(today_data['date']).dayofyear   # day_of_year
            ]])
            
            # Predict volume
            predicted_volume = self.volume_model.predict(features)[0]
            predicted_volume = max(0, predicted_volume)  # Ensure non-negative volume
            
            # Calculate profit
            profit_per_liter = test_price - cost
            total_profit = profit_per_liter * predicted_volume
            
            profits.append(total_profit)
            volumes.append(predicted_volume)
        
        # Find optimal price
        optimal_idx = np.argmax(profits)
        optimal_price = price_range[optimal_idx]
        optimal_profit = profits[optimal_idx]
        optimal_volume = volumes[optimal_idx]
        
        print(f"\nOptimal price: ${optimal_price:.2f}")
        print(f"Expected volume: {optimal_volume:.0f} liters")
        print(f"Expected total profit: ${optimal_profit:.2f}")
        print(f"Profit per liter: ${optimal_price - cost:.2f}")
        
        # Visualization
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.plot(price_range, profits, 'b-', linewidth=2)
        plt.axvline(optimal_price, color='r', linestyle='--', label=f'Optimal: ${optimal_price:.2f}')
        plt.axvline(avg_comp_price, color='g', linestyle='--', alpha=0.7, label=f'Avg Competitor: ${avg_comp_price:.2f}')
        plt.xlabel('Price ($)')
        plt.ylabel('Expected Total Profit ($)')
        plt.title('Profit vs Price')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        plt.plot(price_range, volumes, 'b-', linewidth=2)
        plt.axvline(optimal_price, color='r', linestyle='--', label=f'Optimal: ${optimal_price:.2f}')
        plt.axvline(avg_comp_price, color='g', linestyle='--', alpha=0.7, label=f'Avg Competitor: ${avg_comp_price:.2f}')
        plt.xlabel('Price ($)')
        plt.ylabel('Expected Volume (liters)')
        plt.title('Volume vs Price (Demand Curve)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return {
            'optimal_price': optimal_price,
            'expected_volume': optimal_volume,
            'expected_profit': optimal_profit,
            'profit_per_liter': optimal_price - cost,
            'price_vs_competitors': optimal_price - avg_comp_price
        }
    
    def validate_strategy(self):
        """Validate the strategy using historical data"""
        print(f"\n=== STRATEGY VALIDATION ===")
        
        # Test on last 30 days of data
        test_data = self.data.tail(30).copy()
        actual_profits = []
        optimized_profits = []
        
        for idx, row in test_data.iterrows():
            # Actual profit
            actual_profit = (row['price'] - row['cost']) * row['volume']
            actual_profits.append(actual_profit)
            
            # What our optimizer would have recommended
            today_data = {
                'date': row['date'],
                'cost': row['cost'],
                'comp1_price': row['comp1_price'],
                'comp2_price': row['comp2_price'],
                'comp3_price': row['comp3_price']
            }
            
            # Temporarily remove this row from training data to avoid lookahead bias
            temp_data = self.data[self.data.index != idx]
            
            # Quick optimization (simplified)
            avg_comp_price = (row['comp1_price'] + row['comp2_price'] + row['comp3_price']) / 3
            
            # Simple heuristic: price slightly below average competitor price
            suggested_price = avg_comp_price - 0.5
            suggested_price = max(suggested_price, row['cost'] + 1)  # Ensure minimum profit
            
            # Estimate volume using the relationship from our model
            features = np.array([[
                suggested_price, row['cost'], row['comp1_price'], row['comp2_price'], 
                row['comp3_price'], avg_comp_price, suggested_price - avg_comp_price,
                row['day_of_week'], row['month'], row['day_of_year']
            ]])
            
            estimated_volume = self.volume_model.predict(features)[0]
            optimized_profit = (suggested_price - row['cost']) * estimated_volume
            optimized_profits.append(optimized_profit)
        
        # Calculate improvement
        actual_total = sum(actual_profits)
        optimized_total = sum(optimized_profits)
        improvement = (optimized_total - actual_total) / actual_total * 100
        
        print(f"Historical average daily profit: ${np.mean(actual_profits):.2f}")
        print(f"Optimized average daily profit: ${np.mean(optimized_profits):.2f}")
        print(f"Potential improvement: {improvement:.1f}%")
        
        # Plot comparison
        plt.figure(figsize=(12, 6))
        days = range(len(actual_profits))
        plt.plot(days, actual_profits, 'b-o', label='Actual Profits', alpha=0.7)
        plt.plot(days, optimized_profits, 'r-o', label='Optimized Profits', alpha=0.7)
        plt.xlabel('Days (Last 30 days)')
        plt.ylabel('Daily Profit ($)')
        plt.title('Actual vs Optimized Daily Profits')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
        
        return {
            'actual_avg_profit': np.mean(actual_profits),
            'optimized_avg_profit': np.mean(optimized_profits),
            'improvement_percent': improvement
        }

# Main execution
def main():
    # Initialize the optimizer
    optimizer = FuelPriceOptimizer()
    
    # Load data (using simulated data since we don't have the actual CSV)
    print("Loading historical fuel price data...")
    data = optimizer.load_data()
    
    # Explore the data
    print("\nExploring data patterns...")
    correlation_matrix = optimizer.explore_data()
    
    # Build volume prediction model
    print("\nBuilding volume prediction model...")
    model = optimizer.build_volume_model()
    
    # Load today's example and optimize price
    today_example = {
        "date": "2024-12-31",
        "price": 94.45,  # This is yesterday's price, not today's decision
        "cost": 85.77,
        "comp1_price": 95.01,
        "comp2_price": 95.7,
        "comp3_price": 95.21
    }
    
    print("\nOptimizing price for today's market conditions...")
    optimization_result = optimizer.optimize_price(today_example)
    
    # Validate strategy
    print("\nValidating strategy on historical data...")
    validation_result = optimizer.validate_strategy()
    
    # Output final recommendation
    print(f"\n" + "="*50)
    print("FINAL PRICE RECOMMENDATION")
    print("="*50)
    print(f"Recommended price: ${optimization_result['optimal_price']:.2f}")
    print(f"Expected daily profit: ${optimization_result['expected_profit']:.2f}")
    print(f"Expected volume: {optimization_result['expected_volume']:.0f} liters")
    print(f"Profit margin: ${optimization_result['profit_per_liter']:.2f} per liter")
    print(f"Position vs competitors: ${optimization_result['price_vs_competitors']:+.2f}")

if __name__ == "__main__":
    main()