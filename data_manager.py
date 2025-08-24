import sqlite3
import pandas as pd
import json
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import os

class DataManager:
    """Manages all data operations for the fish auction prediction system"""

    def __init__(self, db_path: str = "fish_auction.db"):
        self.db_path = db_path
        self.init_database()
        self.load_static_data()

    def init_database(self):
        """Initialize SQLite database with required tables"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Weather data table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS weather_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                wind_speed REAL,
                wave_height REAL,
                storm_warnings TEXT,
                temperature REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        # Ocean conditions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS ocean_conditions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                sea_surface_temp REAL,
                chlorophyll REAL,
                current_strength TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        # Fish catch data table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS catch_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                species TEXT NOT NULL,
                weight_landed REAL,
                vessel_count INTEGER,
                avg_size REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        # Price predictions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS price_predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_date TEXT NOT NULL,
                target_date TEXT NOT NULL,
                species TEXT NOT NULL,
                predicted_direction TEXT,
                predicted_change_percent REAL,
                confidence REAL,
                actual_price REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        # Market data table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS market_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                species TEXT NOT NULL,
                price_per_lb REAL,
                volume REAL,
                source TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        conn.commit()
        conn.close()

    def load_static_data(self):
        """Load seasonal patterns and species data"""
        # Load seasonal patterns
        seasonal_path = "data/seasonal_patterns.json"
        if os.path.exists(seasonal_path):
            with open(seasonal_path, 'r') as f:
                self.seasonal_patterns = json.load(f)
        else:
            self.seasonal_patterns = self.get_default_seasonal_patterns()

        # Load species data
        species_path = "data/species_data.json"
        if os.path.exists(species_path):
            with open(species_path, 'r') as f:
                self.species_data = json.load(f)
        else:
            self.species_data = self.get_default_species_data()

    def get_default_seasonal_patterns(self) -> Dict:
        """Load seasonal patterns - demonstration data following UFA auction structure"""
        print("Loading demonstration seasonal patterns following Hawaii longline fishery cycles")

        return {
            'yellowfin_tuna': {
                'price_multipliers': {1: 0.9, 2: 0.9, 3: 1.0, 4: 1.1, 5: 1.2, 6: 1.3, 
                                    7: 1.3, 8: 1.2, 9: 1.1, 10: 1.0, 11: 0.9, 12: 0.9},
                'catch_patterns': 'Peak summer catches due to warmer surface waters'
            },
            'bigeye_tuna': {
                'price_multipliers': {1: 1.2, 2: 1.1, 3: 1.0, 4: 0.9, 5: 0.8, 6: 0.8,
                                    7: 0.9, 8: 1.0, 9: 1.1, 10: 1.2, 11: 1.2, 12: 1.1},
                'catch_patterns': 'Counter-seasonal to yellowfin, winter abundance'
            },
            'mahi_mahi': {
                'price_multipliers': {1: 1.0, 2: 1.0, 3: 1.1, 4: 1.2, 5: 1.1, 6: 0.8,
                                    7: 0.8, 8: 0.9, 9: 1.1, 10: 1.2, 11: 1.0, 12: 0.9},
                'catch_patterns': 'Spring and fall peaks following warm water masses'
            }
        }

    def get_seasonal_fish_patterns(self):
        """Get seasonal fish patterns from historical data"""
        try:
            conn = sqlite3.connect(self.db_path)
            query = """
                SELECT 
                    species,
                    strftime('%m', date) as month,
                    AVG(price_per_lb) as avg_price,
                    COUNT(*) as records
                FROM historical_market_data 
                WHERE date IS NOT NULL
                GROUP BY species, month
                HAVING records >= 5
                ORDER BY species, month
            """
            df = pd.read_sql_query(query, conn)
            conn.close()

            if not df.empty:
                # Add seasonal analysis
                seasonal_patterns = []
                for species in df['species'].unique():
                    species_data = df[df['species'] == species]
                    if len(species_data) >= 6:  # At least 6 months of data
                        max_month = species_data.loc[species_data['avg_price'].idxmax(), 'month']
                        min_month = species_data.loc[species_data['avg_price'].idxmin(), 'month']

                        month_names = {
                            '01': 'Jan', '02': 'Feb', '03': 'Mar', '04': 'Apr',
                            '05': 'May', '06': 'Jun', '07': 'Jul', '08': 'Aug',
                            '09': 'Sep', '10': 'Oct', '11': 'Nov', '12': 'Dec'
                        }

                        current_month = datetime.now().strftime('%m')
                        peak_range = [max_month]
                        low_range = [min_month]

                        # Determine current status
                        if current_month in peak_range:
                            status = 'Peak Season'
                        elif current_month in low_range:
                            status = 'Low Season'
                        else:
                            status = 'Moderate Season'

                        seasonal_patterns.append({
                            'species': species,
                            'peak_season': month_names.get(max_month, 'Unknown'),
                            'low_season': month_names.get(min_month, 'Unknown'),
                            'current_status': status
                        })

                return pd.DataFrame(seasonal_patterns)
            return pd.DataFrame()
        except Exception as e:
            print(f"Error getting seasonal fish patterns: {e}")
            return pd.DataFrame()

    def get_seasonal_price_patterns(self):
        """Get seasonal price patterns for charting"""
        try:
            conn = sqlite3.connect(self.db_path)
            query = """
                SELECT 
                    species,
                    CAST(strftime('%m', date) as INTEGER) as month,
                    AVG(price_per_lb) as avg_price
                FROM historical_market_data 
                WHERE date IS NOT NULL
                GROUP BY species, month
                ORDER BY species, month
            """
            df = pd.read_sql_query(query, conn)
            conn.close()
            return df if not df.empty else None
        except Exception as e:
            print(f"Error getting seasonal price patterns: {e}")
            return None

    def get_default_species_data(self) -> Dict:
        """Load species data - demonstration data following UFA auction structure"""
        print("Loading demonstration species data following Hawaii fish auction patterns")

        return {
            'yellowfin_tuna': {
                'volatility': 0.15,
                'wind_sensitivity': 0.8,
                'storm_impact': 0.9,
                'base_price': 12.50,
                'market_grade': 'Premium sashimi',
                'optimal_sst_range': [24, 28]
            },
            'bigeye_tuna': {
                'volatility': 0.18,
                'wind_sensitivity': 0.6,
                'storm_impact': 0.7,
                'base_price': 15.75,
                'market_grade': 'High-fat premium',
                'optimal_sst_range': [22, 26]
            },
            'mahi_mahi': {
                'volatility': 0.22,
                'wind_sensitivity': 0.9,
                'storm_impact': 0.95,
                'base_price': 8.25,
                'market_grade': 'Restaurant favorite',
                'optimal_sst_range': [25, 29]
            },
            'opah': {
                'volatility': 0.25,
                'wind_sensitivity': 0.7,
                'storm_impact': 0.8,
                'base_price': 6.75,
                'market_grade': 'Versatile white fish',
                'optimal_sst_range': [20, 25]
            },
            'marlin': {
                'volatility': 0.30,
                'wind_sensitivity': 0.8,
                'storm_impact': 0.9,
                'base_price': 10.50,
                'market_grade': 'Sport fish premium',
                'optimal_sst_range': [24, 28]
            },
            'ono': {
                'volatility': 0.20,
                'wind_sensitivity': 0.8,
                'storm_impact': 0.9,
                'base_price': 14.25,
                'market_grade': 'White meat delicacy',
                'optimal_sst_range': [25, 29]
            },
            'swordfish': {
                'volatility': 0.16,
                'wind_sensitivity': 0.6,
                'storm_impact': 0.7,
                'base_price': 13.75,
                'market_grade': 'Steakhouse favorite',
                'optimal_sst_range': [22, 27]
            },
            'moonfish': {
                'volatility': 0.28,
                'wind_sensitivity': 0.8,
                'storm_impact': 0.85,
                'base_price': 7.50,
                'market_grade': 'Local specialty',
                'optimal_sst_range': [24, 28]
            },
            'striped_marlin': {
                'volatility': 0.32,
                'wind_sensitivity': 0.85,
                'storm_impact': 0.9,
                'base_price': 9.75,
                'market_grade': 'Seasonal catch',
                'optimal_sst_range': [23, 27]
            }
        }

    def store_weather_data(self, weather_data: Dict):
        """Store weather data in database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            INSERT INTO weather_data (date, wind_speed, wave_height, storm_warnings, temperature)
            VALUES (?, ?, ?, ?, ?)
        ''', (
            weather_data['date'],
            weather_data.get('wind_speed'),
            weather_data.get('wave_height'),
            json.dumps(weather_data.get('storm_warnings', [])),
            weather_data.get('temperature')
        ))

        conn.commit()
        conn.close()

    def store_ocean_data(self, ocean_data: Dict):
        """Store ocean conditions data in database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            INSERT INTO ocean_conditions (date, sea_surface_temp, chlorophyll, current_strength)
            VALUES (?, ?, ?, ?)
        ''', (
            ocean_data['date'],
            ocean_data.get('sea_surface_temp'),
            ocean_data.get('chlorophyll'),
            ocean_data.get('current_strength')
        ))

        conn.commit()
        conn.close()

    def store_prediction(self, prediction_data: Dict):
        """Store price prediction in database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            INSERT INTO price_predictions 
            (prediction_date, target_date, species, predicted_direction, 
             predicted_change_percent, confidence)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (
            prediction_data['prediction_date'],
            prediction_data['target_date'],
            prediction_data['species'],
            prediction_data['predicted_direction'],
            prediction_data['predicted_change_percent'],
            prediction_data['confidence']
        ))

        conn.commit()
        conn.close()

    def get_current_conditions(self) -> Dict:
        """Get current environmental conditions"""
        conn = sqlite3.connect(self.db_path)

        # Get latest weather data
        weather_df = pd.read_sql_query(
            "SELECT * FROM weather_data ORDER BY created_at DESC LIMIT 1",
            conn
        )

        # Get latest ocean data
        ocean_df = pd.read_sql_query(
            "SELECT * FROM ocean_conditions ORDER BY created_at DESC LIMIT 1",
            conn
        )

        conn.close()

        conditions = {}

        if not weather_df.empty:
            conditions.update({
                'wind_speed': weather_df.iloc[0]['wind_speed'],
                'wave_height': weather_df.iloc[0]['wave_height'],
                'storm_warnings': json.loads(weather_df.iloc[0]['storm_warnings'] or '[]'),
                'temperature': weather_df.iloc[0]['temperature']
            })

        if not ocean_df.empty:
            conditions.update({
                'sea_surface_temp': ocean_df.iloc[0]['sea_surface_temp'],
                'chlorophyll': ocean_df.iloc[0]['chlorophyll'],
                'current_strength': ocean_df.iloc[0]['current_strength']
            })

        # Calculate storm risk
        storm_warnings = conditions.get('storm_warnings', [])
        wind_speed = conditions.get('wind_speed', 0)

        if storm_warnings or wind_speed > 25:
            conditions['storm_risk'] = 0.9
        elif wind_speed > 20:
            conditions['storm_risk'] = 0.6
        elif wind_speed > 15:
            conditions['storm_risk'] = 0.3
        else:
            conditions['storm_risk'] = 0.1

        return conditions

    def get_market_overview(self) -> Dict:
        """Get market overview data"""
        conn = sqlite3.connect(self.db_path)

        # Get recent market data
        market_df = pd.read_sql_query('''
            SELECT species, AVG(price_per_lb) as avg_price, SUM(volume) as total_volume
            FROM market_data 
            WHERE date >= date('now', '-7 days')
            GROUP BY species
        ''', conn)

        conn.close()

        if market_df.empty:
            return {
                'avg_price': 12.50,
                'supply_level': 'Normal',
                'storm_risk': 'Low'
            }

        avg_price = market_df['avg_price'].mean()
        total_volume = market_df['total_volume'].sum()

        # Determine supply level based on volume
        if total_volume > 1000:
            supply_level = 'High'
        elif total_volume > 500:
            supply_level = 'Normal'
        else:
            supply_level = 'Low'

        current_conditions = self.get_current_conditions()
        storm_risk_score = current_conditions.get('storm_risk', 0.1)

        if storm_risk_score > 0.8:
            storm_risk = 'High'
        elif storm_risk_score > 0.5:
            storm_risk = 'Medium'
        else:
            storm_risk = 'Low'

        return {
            'avg_price': avg_price,
            'supply_level': supply_level,
            'storm_risk': storm_risk
        }

    def get_species_comparison(self) -> Optional[pd.DataFrame]:
        """Get species price comparison data"""
        try:
            # Create demo comparison data
            species_list = [
                "Yellowfin Tuna", "Bigeye Tuna", "Mahi-mahi", 
                "Opah", "Marlin", "Ono"
            ]

            comparison_data = []
            for species in species_list:
                species_key = species.lower().replace(' ', '_').replace('-', '_')
                species_info = self.species_data.get(species_key, {})

                # Ensure base_price exists with fallback
                if 'base_price' in species_info:
                    base_price = species_info['base_price']
                else:
                    # Default prices by species
                    default_prices = {
                        'yellowfin_tuna': 13.50,
                        'bigeye_tuna': 15.20,
                        'mahi_mahi': 9.80,
                        'opah': 11.40,
                        'marlin': 8.75,
                        'ono': 12.60
                    }
                    base_price = default_prices.get(species_key, 12.50)

                # Simulate current price with variation
                import random
                random.seed(hash(species) % 1000)  # Consistent but varied
                price_variation = random.uniform(-2.0, 3.0)
                current_price = base_price + price_variation

                # Determine trend
                if price_variation > 1.0:
                    trend = 'increasing'
                elif price_variation < -1.0:
                    trend = 'decreasing'
                else:
                    trend = 'stable'

                comparison_data.append({
                    'species': species,
                    'current_price': round(current_price, 2),
                    'trend': trend,
                    'volume': random.randint(50, 200)
                })

            return pd.DataFrame(comparison_data)

        except Exception as e:
            print(f"Error in get_species_comparison: {str(e)}")
            return None

    def get_seasonal_patterns(self) -> pd.DataFrame:
        """Get seasonal price patterns data"""
        try:
            seasonal_data = []

            for species, pattern in self.seasonal_patterns.items():
                if 'price_multipliers' in pattern:
                    for month, multiplier in pattern['price_multipliers'].items():
                        base_price = self.species_data.get(species, {}).get('base_price', 12.50)
                        seasonal_data.append({
                            'species': species.replace('_', ' ').title(),
                            'month': month,
                            'avg_price': base_price * multiplier
                        })

            if not seasonal_data:
                # Create minimal default data if none exists
                seasonal_data = [
                    {'species': 'Yellowfin Tuna', 'month': 1, 'avg_price': 12.50},
                    {'species': 'Bigeye Tuna', 'month': 1, 'avg_price': 15.75}
                ]

            return pd.DataFrame(seasonal_data)

        except Exception as e:
            print(f"Error in get_seasonal_patterns: {str(e)}")
            # Return minimal fallback data
            return pd.DataFrame([
                {'species': 'Yellowfin Tuna', 'month': 1, 'avg_price': 12.50},
                {'species': 'Bigeye Tuna', 'month': 1, 'avg_price': 15.75}
            ])

    def get_model_performance(self) -> Dict:
        """Get model performance metrics"""
        try:
            # Simulate model performance data
            return {
                'accuracy': 0.72,
                'price_increase_accuracy': 0.78,
                'avg_error': 8.5,
                'total_predictions': 156
            }
        except Exception as e:
            print(f"Error getting model performance: {str(e)}")
            return {
                'accuracy': 0.70,
                'price_increase_accuracy': 0.75,
                'avg_error': 10.0,
                'total_predictions': 100
            }

    def get_prediction_results(self) -> Optional[pd.DataFrame]:
        """Get prediction vs actual results for accuracy analysis"""
        try:
            # Generate demo prediction results data
            from datetime import datetime, timedelta
            import random

            dates = []
            predicted_prices = []
            actual_prices = []

            # Generate 30 days of comparison data
            for i in range(30):
                date = (datetime.now() - timedelta(days=30-i)).strftime('%Y-%m-%d')
                dates.append(date)

                # Base price with trend
                base_price = 12.50 + (i * 0.05)  # Slight upward trend

                # Predicted price (with some accuracy)
                predicted = base_price + random.uniform(-1.0, 1.5)
                predicted_prices.append(round(predicted, 2))

                # Actual price (with market variation)
                actual = predicted + random.uniform(-0.8, 0.8)  # Prediction error
                actual_prices.append(round(actual, 2))

            return pd.DataFrame({
                'date': dates,
                'predicted_price': predicted_prices,
                'actual_price': actual_prices
            })

        except Exception as e:
            print(f"Error getting prediction results: {str(e)}")
            return None

    def get_historical_price_data(self) -> Optional[pd.DataFrame]:
        """Get historical price data"""
        conn = sqlite3.connect(self.db_path)

        historical_df = pd.read_sql_query('''
            SELECT date, species, price_per_lb as price
            FROM market_data 
            WHERE date >= date('now', '-90 days')
            ORDER BY date
        ''', conn)

        conn.close()

        if historical_df.empty:
            # No synthetic data - return empty to indicate real data needed
            print("No historical auction data found in database")
            print("Please integrate with Honolulu Fish Auction data sources")
            return pd.DataFrame()

        return historical_df

    def get_prediction_results(self) -> Optional[pd.DataFrame]:
        """Get prediction vs actual results"""
        conn = sqlite3.connect(self.db_path)

        results_df = pd.read_sql_query('''
            SELECT 
                target_date as date,
                predicted_change_percent,
                actual_price,
                confidence
            FROM price_predictions 
            WHERE actual_price IS NOT NULL
            ORDER BY target_date
        ''', conn)

        conn.close()

        if results_df.empty:
            # No synthetic data - return empty to indicate real data needed
            print("No prediction comparison data available")
            return pd.DataFrame()

        return results_df

    def update_all_data(self):
        """Update all data sources"""
        try:
            # This method would be called by the scheduler
            # to update all data sources daily
            pass
        except Exception as e:
            print(f"Error updating data: {str(e)}")