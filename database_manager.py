"""
Advanced PostgreSQL Database Manager for Hawaii Fish Auction System
Real-time data tracking and storage with full audit capabilities
"""

import os
import logging
import psycopg2
import pandas as pd
from sqlalchemy import create_engine, text
from datetime import datetime, timezone
import json
from typing import Dict, List, Optional, Any

logger = logging.getLogger(__name__)

class DatabaseManager:
    """
    Professional-grade database manager for real auction data
    """
    
    def __init__(self):
        self.database_url = os.getenv('DATABASE_URL')
        if not self.database_url:
            raise ValueError("DATABASE_URL environment variable not set")
        self.engine = create_engine(self.database_url)
        self.init_tables()
        
    def init_tables(self):
        """Initialize all required tables for real data tracking"""
        
        # Real-time fish auction data table
        auction_data_table = """
        CREATE TABLE IF NOT EXISTS auction_data (
            id SERIAL PRIMARY KEY,
            timestamp TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
            species VARCHAR(100) NOT NULL,
            weight_lbs DECIMAL(10,2),
            price_per_lb DECIMAL(10,2),
            total_value DECIMAL(12,2),
            vessel_name VARCHAR(100),
            catch_location VARCHAR(200),
            quality_grade VARCHAR(50),
            auction_house VARCHAR(100),
            buyer_id VARCHAR(100),
            weather_conditions JSONB,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
        );
        """
        
        # Live weather data table
        weather_data_table = """
        CREATE TABLE IF NOT EXISTS live_weather_data (
            id SERIAL PRIMARY KEY,
            timestamp TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
            location VARCHAR(100),
            temperature_f DECIMAL(5,2),
            humidity_percent DECIMAL(5,2),
            wind_speed_mph DECIMAL(5,2),
            wind_direction VARCHAR(10),
            wave_height_ft DECIMAL(5,2),
            barometric_pressure DECIMAL(6,2),
            visibility_miles DECIMAL(5,2),
            weather_conditions TEXT,
            storm_warnings JSONB,
            api_source VARCHAR(50),
            created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
        );
        """
        
        # Ocean conditions data table
        ocean_data_table = """
        CREATE TABLE IF NOT EXISTS ocean_conditions (
            id SERIAL PRIMARY KEY,
            timestamp TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
            location VARCHAR(100),
            sea_surface_temp_f DECIMAL(5,2),
            chlorophyll_mg_m3 DECIMAL(8,4),
            current_speed_knots DECIMAL(5,2),
            current_direction VARCHAR(10),
            salinity_ppt DECIMAL(5,2),
            dissolved_oxygen_mg_l DECIMAL(5,2),
            ph_level DECIMAL(4,2),
            satellite_source VARCHAR(50),
            created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
        );
        """
        
        # Price predictions table
        predictions_table = """
        CREATE TABLE IF NOT EXISTS price_predictions (
            id SERIAL PRIMARY KEY,
            timestamp TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
            species VARCHAR(100) NOT NULL,
            current_price DECIMAL(10,2),
            predicted_price DECIMAL(10,2),
            confidence_score DECIMAL(5,4),
            prediction_horizon_days INTEGER,
            model_version VARCHAR(50),
            input_features JSONB,
            actual_outcome DECIMAL(10,2),
            accuracy_score DECIMAL(5,4),
            created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
        );
        """
        
        # Data sources tracking table
        data_sources_table = """
        CREATE TABLE IF NOT EXISTS data_sources (
            id SERIAL PRIMARY KEY,
            source_name VARCHAR(100) UNIQUE NOT NULL,
            source_type VARCHAR(50),
            api_endpoint VARCHAR(500),
            last_update TIMESTAMP WITH TIME ZONE,
            status VARCHAR(50),
            total_records INTEGER DEFAULT 0,
            quality_score DECIMAL(5,4),
            reliability_score DECIMAL(5,4),
            cost_per_request DECIMAL(10,6),
            rate_limit_per_hour INTEGER,
            metadata JSONB,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
        );
        """
        
        # System performance monitoring
        system_metrics_table = """
        CREATE TABLE IF NOT EXISTS system_metrics (
            id SERIAL PRIMARY KEY,
            timestamp TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
            metric_name VARCHAR(100),
            metric_value DECIMAL(15,6),
            metric_unit VARCHAR(50),
            system_component VARCHAR(100),
            environment VARCHAR(50),
            metadata JSONB,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
        );
        """
        
        tables = [
            auction_data_table,
            weather_data_table, 
            ocean_data_table,
            predictions_table,
            data_sources_table,
            system_metrics_table
        ]
        
        try:
            with self.engine.connect() as conn:
                for table_sql in tables:
                    conn.execute(text(table_sql))
                conn.commit()
            logger.info("Database tables initialized successfully")
        except Exception as e:
            logger.error(f"Error initializing database tables: {e}")
            
    def log_auction_data(self, species: str, weight: float, price_per_lb: float, 
                        vessel_name: str = None, catch_location: str = None,
                        quality_grade: str = None, auction_house: str = None,
                        buyer_id: str = None, weather_conditions: dict = None) -> bool:
        """Log real auction data to database"""
        
        try:
            total_value = weight * price_per_lb
            
            insert_sql = """
            INSERT INTO auction_data 
            (species, weight_lbs, price_per_lb, total_value, vessel_name, 
             catch_location, quality_grade, auction_house, buyer_id, weather_conditions)
            VALUES (:species, :weight, :price_per_lb, :total_value, :vessel_name,
                   :catch_location, :quality_grade, :auction_house, :buyer_id, :weather_conditions)
            """
            
            with self.engine.connect() as conn:
                conn.execute(text(insert_sql), {
                    'species': species,
                    'weight': weight,
                    'price_per_lb': price_per_lb,
                    'total_value': total_value,
                    'vessel_name': vessel_name or '',
                    'catch_location': catch_location or '',
                    'quality_grade': quality_grade or '',
                    'auction_house': auction_house or '',
                    'buyer_id': buyer_id or '',
                    'weather_conditions': json.dumps(weather_conditions) if weather_conditions else '[]'
                })
                conn.commit()
                
            logger.info(f"Auction data logged: {species} - ${price_per_lb}/lb")
            return True
            
        except Exception as e:
            logger.error(f"Error logging auction data: {e}")
            return False
            
    def log_weather_data(self, location: str, temperature: float, humidity: float,
                        wind_speed: float, wind_direction: str, wave_height: float,
                        barometric_pressure: float, visibility: float,
                        weather_conditions: str, storm_warnings: list = None,
                        api_source: str = "NOAA") -> bool:
        """Log real weather data to database"""
        
        try:
            insert_sql = """
            INSERT INTO live_weather_data 
            (location, temperature_f, humidity_percent, wind_speed_mph, wind_direction,
             wave_height_ft, barometric_pressure, visibility_miles, weather_conditions,
             storm_warnings, api_source)
            VALUES (:location, :temperature, :humidity, :wind_speed, :wind_direction,
                   :wave_height, :barometric_pressure, :visibility, :weather_conditions,
                   :storm_warnings, :api_source)
            """
            
            with self.engine.connect() as conn:
                conn.execute(text(insert_sql), {
                    'location': location,
                    'temperature': temperature,
                    'humidity': humidity,
                    'wind_speed': wind_speed,
                    'wind_direction': wind_direction,
                    'wave_height': wave_height,
                    'barometric_pressure': barometric_pressure,
                    'visibility': visibility,
                    'weather_conditions': weather_conditions,
                    'storm_warnings': json.dumps(storm_warnings) if storm_warnings else '[]',
                    'api_source': api_source
                })
                conn.commit()
                
            logger.info(f"Weather data logged for {location}")
            return True
            
        except Exception as e:
            logger.error(f"Error logging weather data: {e}")
            return False
            
    def log_ocean_conditions(self, location: str, sea_surface_temp: float,
                           chlorophyll: float, current_speed: float,
                           current_direction: str, salinity: float = None,
                           dissolved_oxygen: float = None, ph_level: float = None,
                           satellite_source: str = "NOAA_CoastWatch") -> bool:
        """Log real ocean conditions data"""
        
        try:
            insert_sql = """
            INSERT INTO ocean_conditions 
            (location, sea_surface_temp_f, chlorophyll_mg_m3, current_speed_knots,
             current_direction, salinity_ppt, dissolved_oxygen_mg_l, ph_level, satellite_source)
            VALUES (:location, :sea_surface_temp, :chlorophyll, :current_speed,
                   :current_direction, :salinity, :dissolved_oxygen, :ph_level, :satellite_source)
            """
            
            with self.engine.connect() as conn:
                conn.execute(text(insert_sql), {
                    'location': location,
                    'sea_surface_temp': sea_surface_temp,
                    'chlorophyll': chlorophyll,
                    'current_speed': current_speed,
                    'current_direction': current_direction,
                    'salinity': salinity or 0.0,
                    'dissolved_oxygen': dissolved_oxygen or 0.0,
                    'ph_level': ph_level or 0.0,
                    'satellite_source': satellite_source
                })
                conn.commit()
                
            logger.info(f"Ocean conditions logged for {location}")
            return True
            
        except Exception as e:
            logger.error(f"Error logging ocean conditions: {e}")
            return False
            
    def log_prediction(self, species: str, current_price: float, predicted_price: float,
                      confidence_score: float, prediction_horizon_days: int,
                      model_version: str, input_features: dict) -> int:
        """Log price prediction for accuracy tracking"""
        
        try:
            insert_sql = """
            INSERT INTO price_predictions 
            (species, current_price, predicted_price, confidence_score,
             prediction_horizon_days, model_version, input_features)
            VALUES (:species, :current_price, :predicted_price, :confidence_score,
                   :prediction_horizon_days, :model_version, :input_features)
            RETURNING id
            """
            
            with self.engine.connect() as conn:
                result = conn.execute(text(insert_sql), {
                    'species': species,
                    'current_price': current_price,
                    'predicted_price': predicted_price,
                    'confidence_score': confidence_score,
                    'prediction_horizon_days': prediction_horizon_days,
                    'model_version': model_version,
                    'input_features': json.dumps(input_features)
                })
                conn.commit()
                row = result.fetchone()
                prediction_id = row[0] if row else None
                
            logger.info(f"Prediction logged: {species} - ID {prediction_id}")
            return prediction_id
            
        except Exception as e:
            logger.error(f"Error logging prediction: {e}")
            return 0
            
    def get_recent_auction_data(self, species: str = None, hours: int = 24) -> pd.DataFrame:
        """Get recent auction data from database"""
        
        try:
            where_clause = ""
            params = {'hours': hours}
            
            if species:
                where_clause = "AND species = :species"
                params['species'] = species
                
            query = f"""
            SELECT * FROM auction_data 
            WHERE timestamp >= NOW() - INTERVAL '{hours} hours' {where_clause}
            ORDER BY timestamp DESC
            """
            
            return pd.read_sql(query, self.engine, params=params)
            
        except Exception as e:
            logger.error(f"Error getting auction data: {e}")
            return pd.DataFrame()
            
    def get_data_source_status(self) -> pd.DataFrame:
        """Get status of all data sources"""
        
        try:
            query = """
            SELECT source_name, source_type, last_update, status, 
                   total_records, quality_score, reliability_score
            FROM data_sources 
            ORDER BY last_update DESC
            """
            
            return pd.read_sql(query, self.engine)
            
        except Exception as e:
            logger.error(f"Error getting data source status: {e}")
            return pd.DataFrame()
            
    def get_system_health_metrics(self, hours: int = 24) -> pd.DataFrame:
        """Get recent system performance metrics"""
        
        try:
            query = """
            SELECT metric_name, metric_value, metric_unit, system_component,
                   timestamp, metadata
            FROM system_metrics 
            WHERE timestamp >= NOW() - INTERVAL '%s hours'
            ORDER BY timestamp DESC
            """
            
            return pd.read_sql(query % hours, self.engine)
            
        except Exception as e:
            logger.error(f"Error getting system metrics: {e}")
            return pd.DataFrame()
            
    def update_data_source_status(self, source_name: str, status: str, 
                                 total_records: int = None, quality_score: float = None):
        """Update data source status and metrics"""
        
        try:
            update_sql = """
            INSERT INTO data_sources (source_name, last_update, status, total_records, quality_score)
            VALUES (:source_name, NOW(), :status, :total_records, :quality_score)
            ON CONFLICT (source_name) 
            DO UPDATE SET 
                last_update = NOW(),
                status = :status,
                total_records = COALESCE(CAST(:total_records AS INTEGER), data_sources.total_records),
                quality_score = COALESCE(CAST(:quality_score AS DECIMAL), data_sources.quality_score)
            """
            
            with self.engine.connect() as conn:
                conn.execute(text(update_sql), {
                    'source_name': source_name,
                    'status': status,
                    'total_records': total_records,
                    'quality_score': quality_score
                })
                conn.commit()
                
            logger.info(f"Data source status updated: {source_name} - {status}")
            
        except Exception as e:
            logger.error(f"Error updating data source status: {e}")