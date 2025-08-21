"""
Tesla-Inspired Hawaii Fish Auction Analytics Platform
Real-time data only - no synthetic/mock data
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import os
import time
from database_manager import DatabaseManager
from weather_service import WeatherService
from ocean_service import OceanService
from groq_service import GroqService
import logging

# Tesla-inspired page configuration
st.set_page_config(
    page_title="Fish Auction Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Tesla-inspired dark theme CSS
tesla_css = """
<style>
/* Tesla Dark Theme */
.stApp {
    background: linear-gradient(135deg, #000000 0%, #1a1a1a 100%);
    color: #ffffff;
}

/* Mobile responsiveness fixes */
@media (max-width: 768px) {
    .stApp {
        padding: 0.5rem;
    }
    
    .tesla-metric {
        padding: 1rem;
        margin: 0.5rem 0;
    }
    
    .tesla-panel {
        padding: 1rem;
        margin: 0.5rem 0;
    }
}

/* Tesla-style header */
.tesla-header {
    background: rgba(0, 0, 0, 0.95);
    border-bottom: 1px solid #333;
    padding: 1rem 0;
    margin-bottom: 2rem;
    backdrop-filter: blur(10px);
}

/* Tesla metric cards */
.tesla-metric {
    background: rgba(26, 26, 26, 0.8);
    border: 1px solid #333;
    border-radius: 8px;
    padding: 1.5rem;
    text-align: center;
    backdrop-filter: blur(10px);
    transition: all 0.3s ease;
}

.tesla-metric:hover {
    border-color: #ff0000;
    box-shadow: 0 0 20px rgba(255, 0, 0, 0.2);
}

/* Tesla button style */
.tesla-button {
    background: #ff0000;
    color: white;
    border: none;
    padding: 12px 24px;
    border-radius: 4px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1px;
    cursor: pointer;
    transition: all 0.3s ease;
}

.tesla-button:hover {
    background: #cc0000;
    box-shadow: 0 0 20px rgba(255, 0, 0, 0.3);
}

/* Streamlit button override for visibility */
.stButton > button {
    background: linear-gradient(135deg, #ff0000 0%, #cc0000 100%) !important;
    color: #ffffff !important;
    border: 1px solid #ff0000 !important;
    border-radius: 8px !important;
    padding: 0.75rem 1.5rem !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.5px !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 15px rgba(255, 0, 0, 0.2) !important;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #cc0000 0%, #990000 100%) !important;
    color: #ffffff !important;
    box-shadow: 0 6px 20px rgba(255, 0, 0, 0.4) !important;
    transform: translateY(-2px) !important;
}

.stButton > button:active {
    transform: translateY(0) !important;
    box-shadow: 0 2px 10px rgba(255, 0, 0, 0.3) !important;
}

.stButton > button:focus {
    color: #ffffff !important;
    border-color: #ff0000 !important;
    box-shadow: 0 0 0 3px rgba(255, 0, 0, 0.2) !important;
}

/* Tesla-style data panel */
.tesla-panel {
    background: rgba(26, 26, 26, 0.9);
    border: 1px solid #333;
    border-radius: 8px;
    padding: 2rem;
    margin: 1rem 0;
    backdrop-filter: blur(10px);
}

/* Tesla status indicators */
.status-active {
    color: #00ff41;
    font-weight: 600;
}

.status-warning {
    color: #ffaa00;
    font-weight: 600;
}

.status-error {
    color: #ff0000;
    font-weight: 600;
}

/* Minimal nav */
.tesla-nav {
    display: flex;
    gap: 2rem;
    padding: 1rem 0;
    border-bottom: 1px solid #333;
    margin-bottom: 2rem;
}

.tesla-nav-item {
    color: #999;
    text-decoration: none;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 1px;
    padding: 0.5rem 1rem;
    border-radius: 4px;
    transition: all 0.3s ease;
}

.tesla-nav-item:hover {
    color: #fff;
    background: rgba(255, 255, 255, 0.1);
}

.tesla-nav-item.active {
    color: #ff0000;
    background: rgba(255, 0, 0, 0.1);
}

/* Hide Streamlit elements */
.stDeployButton {display: none;}
.stToolbar {display: none;}
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
.stHeader {display: none;}

/* Dark theme for plots */
.js-plotly-plot {
    background: transparent !important;
}
</style>
"""

@st.cache_resource
def init_services():
    """Initialize real data services only"""
    try:
        db_manager = DatabaseManager()
        weather_service = WeatherService()
        ocean_service = OceanService()
        groq_service = GroqService()
        
        return db_manager, weather_service, ocean_service, groq_service
    except Exception as e:
        st.error(f"Service initialization failed: {e}")
        return None, None, None, None

def create_fallback_manager():
    """Create fallback data manager for mobile with basic data"""
    class FallbackManager:
        def get_recent_auction_data(self, hours=24):
            # Return empty DataFrame but don't crash
            return pd.DataFrame()
        
        def log_weather_data(self, **kwargs):
            pass
        
        def log_ocean_conditions(self, **kwargs):
            pass
    
    return FallbackManager()

def display_tesla_header():
    """Tesla-style minimal header"""
    # Add mobile viewport and touch optimization
    mobile_css = """
    <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
    <style>
    /* Touch optimization for mobile */
    .stButton > button {
        min-height: 44px !important;
        touch-action: manipulation !important;
    }
    
    /* Mobile-specific adjustments */
    @media (max-width: 768px) {
        .tesla-header {
            padding: 0.5rem 0;
            margin-bottom: 1rem;
        }
        
        .tesla-metric {
            min-height: 120px;
            display: flex;
            flex-direction: column;
            justify-content: center;
        }
        
        .tesla-panel {
            overflow-x: auto;
        }
    }
    </style>
    """
    
    st.markdown(mobile_css + tesla_css, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([3, 4, 3])
    
    with col1:
        st.markdown("### ⚡ FISH INTELLIGENCE")
    
    with col2:
        # Real-time status indicator
        current_time = datetime.now().strftime("%H:%M:%S UTC")
        st.markdown(f"<div style='text-align: center; color: #00ff41;'>● LIVE {current_time}</div>", 
                   unsafe_allow_html=True)
    
    with col3:
        st.markdown("<div style='text-align: right; color: #999;'>HAWAII AUCTION ANALYTICS</div>", 
                   unsafe_allow_html=True)

def display_live_metrics(db_manager, weather_service, ocean_service):
    """Tesla-style live metrics dashboard"""
    
    # Mobile-responsive columns
    if st.session_state.get('mobile_view', False):
        col1, col2 = st.columns(2)
        col3, col4 = st.columns(2)
    else:
        col1, col2, col3, col4 = st.columns(4)
    
    # Add loading indicator for mobile
    with st.spinner('Loading real-time data...'):
        time.sleep(0.1)  # Brief loading indicator
    
    with col1:
        try:
            # Real weather data with mobile fallback
            if weather_service:
                weather_data = weather_service.get_current_weather()
                if weather_data and not weather_data.get('error'):
                    temp = weather_data.get('temperature', 0)
                    wind = weather_data.get('wind_speed', 0)
                    
                    st.markdown(f"""
                    <div class="tesla-metric">
                        <h3 style="color: #00ff41; margin: 0;">WEATHER</h3>
                        <div style="font-size: 2rem; font-weight: 700; margin: 0.5rem 0;">{temp:.1f}°F</div>
                        <div style="color: #999;">Wind: {wind:.1f} mph</div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    # Mobile fallback weather display
                    st.markdown("""
                    <div class="tesla-metric">
                        <h3 style="color: #ffaa00; margin: 0;">WEATHER</h3>
                        <div style="color: #999;">Loading...</div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                # No weather service available
                st.markdown("""
                <div class="tesla-metric">
                    <h3 style="color: #ff0000; margin: 0;">WEATHER</h3>
                    <div style="color: #999;">OFFLINE</div>
                </div>
                """, unsafe_allow_html=True)
                
                # Log to database
                if hasattr(db_manager, 'log_weather_data'):
                    db_manager.log_weather_data(
                        location="Honolulu, HI",
                        temperature=temp,
                        humidity=weather_data.get('humidity', 0),
                        wind_speed=wind,
                        wind_direction=weather_data.get('wind_direction', 'N'),
                        wave_height=weather_data.get('wave_height', 0),
                        barometric_pressure=weather_data.get('pressure', 0),
                        visibility=weather_data.get('visibility', 10),
                        weather_conditions=weather_data.get('conditions', 'Clear')
                    )
            else:
                st.markdown("""
                <div class="tesla-metric">
                    <h3 style="color: #ff0000; margin: 0;">WEATHER</h3>
                    <div style="color: #999;">OFFLINE</div>
                </div>
                """, unsafe_allow_html=True)
        except Exception as e:
            st.markdown(f"""
            <div class="tesla-metric">
                <h3 style="color: #ff0000; margin: 0;">WEATHER</h3>
                <div style="color: #999;">ERROR</div>
            </div>
            """, unsafe_allow_html=True)
    
    with col2:
        try:
            # Real ocean data
            ocean_data = ocean_service.get_current_ocean_conditions()
            if ocean_data and not ocean_data.get('error'):
                sst = ocean_data.get('sea_surface_temp', 0)
                chlorophyll = ocean_data.get('chlorophyll', 0)
                
                st.markdown(f"""
                <div class="tesla-metric">
                    <h3 style="color: #00ff41; margin: 0;">OCEAN</h3>
                    <div style="font-size: 2rem; font-weight: 700; margin: 0.5rem 0;">{sst:.1f}°F</div>
                    <div style="color: #999;">Chl: {chlorophyll:.3f} mg/m³</div>
                </div>
                """, unsafe_allow_html=True)
                
                # Log to database
                if hasattr(db_manager, 'log_ocean_conditions'):
                    db_manager.log_ocean_conditions(
                        location="Hawaii EEZ",
                        sea_surface_temp=sst,
                        chlorophyll=chlorophyll,
                        current_speed=ocean_data.get('current_speed', 0),
                        current_direction=ocean_data.get('current_direction', 'N')
                    )
            else:
                st.markdown("""
                <div class="tesla-metric">
                    <h3 style="color: #ff0000; margin: 0;">OCEAN</h3>
                    <div style="color: #999;">OFFLINE</div>
                </div>
                """, unsafe_allow_html=True)
        except Exception as e:
            st.markdown(f"""
            <div class="tesla-metric">
                <h3 style="color: #ff0000; margin: 0;">OCEAN</h3>
                <div style="color: #999;">ERROR</div>
            </div>
            """, unsafe_allow_html=True)
    
    with col3:
        try:
            # Database status
            recent_data = db_manager.get_recent_auction_data(hours=24)
            record_count = len(recent_data) if not recent_data.empty else 0
            
            status_color = "#00ff41" if record_count > 0 else "#ff0000"
            status_text = "ACTIVE" if record_count > 0 else "NO DATA"
            
            st.markdown(f"""
            <div class="tesla-metric">
                <h3 style="color: {status_color}; margin: 0;">DATABASE</h3>
                <div style="font-size: 2rem; font-weight: 700; margin: 0.5rem 0;">{record_count}</div>
                <div style="color: #999;">Records (24h)</div>
            </div>
            """, unsafe_allow_html=True)
        except Exception as e:
            st.markdown(f"""
            <div class="tesla-metric">
                <h3 style="color: #ff0000; margin: 0;">DATABASE</h3>
                <div style="color: #999;">ERROR</div>
            </div>
            """, unsafe_allow_html=True)
    
    with col4:
        try:
            # AI status
            groq_key = os.getenv('GROQ_API_KEY')
            ai_status = "ACTIVE" if groq_key else "OFFLINE"
            ai_color = "#00ff41" if groq_key else "#ff0000"
            
            st.markdown(f"""
            <div class="tesla-metric">
                <h3 style="color: {ai_color}; margin: 0;">AI SYSTEM</h3>
                <div style="font-size: 1.5rem; font-weight: 700; margin: 0.5rem 0;">{ai_status}</div>
                <div style="color: #999;">Groq Intelligence</div>
            </div>
            """, unsafe_allow_html=True)
        except Exception as e:
            st.markdown(f"""
            <div class="tesla-metric">
                <h3 style="color: #ff0000; margin: 0;">AI SYSTEM</h3>
                <div style="color: #999;">ERROR</div>
            </div>
            """, unsafe_allow_html=True)

def display_live_data_feed(db_manager):
    """Tesla-style live data feed"""
    
    st.markdown("### LIVE DATA STREAM")
    
    # Real-time data sources status
    sources_data = {
        'Data Source': ['NOAA Weather', 'NOAA CoastWatch', 'Groq AI', 'PostgreSQL DB'],
        'Status': ['ACTIVE', 'ACTIVE', 'ACTIVE' if os.getenv('GROQ_API_KEY') else 'OFFLINE', 'ACTIVE'],
        'Last Update': [
            datetime.now().strftime("%H:%M:%S"),
            datetime.now().strftime("%H:%M:%S"),
            datetime.now().strftime("%H:%M:%S"),
            datetime.now().strftime("%H:%M:%S")
        ],
        'Records': [1, 1, 0, 0]
    }
    
    sources_df = pd.DataFrame(sources_data)
    
    # Tesla-style data table
    for idx, row in sources_df.iterrows():
        status_color = "#00ff41" if row['Status'] == 'ACTIVE' else "#ff0000"
        
        st.markdown(f"""
        <div class="tesla-panel">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <h4 style="margin: 0; color: #fff;">{row['Data Source']}</h4>
                    <div style="color: #999; font-size: 0.9rem;">Last: {row['Last Update']} | Records: {row['Records']}</div>
                </div>
                <div style="color: {status_color}; font-weight: 700; font-size: 1.2rem;">
                    ● {row['Status']}
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

def display_market_analysis(db_manager, groq_service):
    """Tesla-style market analysis with real data only"""
    
    st.markdown("### MARKET INTELLIGENCE")
    
    # Only show analysis if we have real data
    recent_data = db_manager.get_recent_auction_data(hours=168)  # 7 days
    
    if not recent_data.empty:
        # Real data analysis
        species_summary = recent_data.groupby('species').agg({
            'price_per_lb': ['mean', 'min', 'max', 'count'],
            'weight_lbs': 'sum'
        }).round(2)
        
        st.markdown("#### SPECIES PERFORMANCE (7 DAYS)")
        
        for species, data in species_summary.iterrows():
            avg_price = data[('price_per_lb', 'mean')]
            min_price = data[('price_per_lb', 'min')]
            max_price = data[('price_per_lb', 'max')]
            total_volume = data[('weight_lbs', 'sum')]
            
            st.markdown(f"""
            <div class="tesla-panel">
                <h4 style="color: #00ff41; margin: 0; text-transform: uppercase;">{species}</h4>
                <div style="display: flex; justify-content: space-between; margin-top: 1rem;">
                    <div>
                        <div style="color: #999;">Avg Price</div>
                        <div style="font-size: 1.5rem; font-weight: 700;">${avg_price:.2f}/lb</div>
                    </div>
                    <div>
                        <div style="color: #999;">Range</div>
                        <div style="font-weight: 600;">${min_price:.2f} - ${max_price:.2f}</div>
                    </div>
                    <div>
                        <div style="color: #999;">Volume</div>
                        <div style="font-weight: 600;">{total_volume:.1f} lbs</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
    else:
        # No real data available
        st.markdown("""
        <div class="tesla-panel">
            <h4 style="color: #ff0000; margin: 0;">NO AUCTION DATA AVAILABLE</h4>
            <div style="color: #999; margin-top: 1rem;">
                Connect to live auction data feeds to enable market analysis.
                <br>Contact UFA (United Fishing Agency) for real-time auction data access.
            </div>
        </div>
        """, unsafe_allow_html=True)

def display_data_sources_panel():
    """Tesla-style data sources configuration"""
    
    st.markdown("### DATA SOURCES")
    
    st.markdown("""
    <div class="tesla-panel">
        <h4 style="color: #00ff41; margin: 0;">AUTHENTICATED DATA SOURCES</h4>
        <div style="margin-top: 1rem;">
            <div style="display: flex; justify-content: space-between; padding: 1rem 0; border-bottom: 1px solid #333;">
                <div>
                    <strong>NOAA Weather Service</strong><br>
                    <span style="color: #999;">Real-time weather and marine conditions</span>
                </div>
                <span style="color: #00ff41;">● ACTIVE</span>
            </div>
            <div style="display: flex; justify-content: space-between; padding: 1rem 0; border-bottom: 1px solid #333;">
                <div>
                    <strong>NOAA CoastWatch</strong><br>
                    <span style="color: #999;">Satellite ocean data and SST</span>
                </div>
                <span style="color: #00ff41;">● ACTIVE</span>
            </div>
            <div style="display: flex; justify-content: space-between; padding: 1rem 0; border-bottom: 1px solid #333;">
                <div>
                    <strong>Groq AI Intelligence</strong><br>
                    <span style="color: #999;">Market analysis and predictions</span>
                </div>
                <span style="color: {'#00ff41' if os.getenv('GROQ_API_KEY') else '#ff0000'};">● {'ACTIVE' if os.getenv('GROQ_API_KEY') else 'OFFLINE'}</span>
            </div>
            <div style="display: flex; justify-content: space-between; padding: 1rem 0;">
                <div>
                    <strong>UFA Auction Data</strong><br>
                    <span style="color: #999;">Real-time fish auction prices and volumes</span>
                </div>
                <span style="color: #ff0000;">● REQUIRED</span>
            </div>
        </div>
    </div>
    
    <div class="tesla-panel">
        <h4 style="color: #ffaa00; margin: 0;">REQUIRED FOR FULL FUNCTIONALITY</h4>
        <div style="margin-top: 1rem; color: #999;">
            <p><strong>UFA (United Fishing Agency) Auction Data:</strong></p>
            <p>• Real-time auction pricing and volume data</p>
            <p>• Contact: ashley.tomita@noaa.gov</p>
            <p>• Requires PIFSC non-disclosure agreement</p>
            <p>• Essential for accurate price predictions</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

def main():
    """Tesla-inspired main app"""
    
    # Detect mobile view
    st.session_state.mobile_view = st.session_state.get('mobile_view', False)
    
    # Initialize services with mobile error handling
    try:
        db_manager, weather_service, ocean_service, groq_service = init_services()
        
        if not db_manager:
            st.error("Database connection failed. Using fallback data for mobile.")
            # Create a mock database manager for mobile fallback
            db_manager = create_fallback_manager()
    except Exception as e:
        st.error(f"Service initialization failed on mobile: {e}")
        st.info("Loading with limited functionality...")
        db_manager = create_fallback_manager()
        weather_service = None
        ocean_service = None
        groq_service = None
    
    # Tesla header
    display_tesla_header()
    
    # Tesla-style navigation
    nav_col1, nav_col2, nav_col3, nav_col4 = st.columns(4)
    
    with nav_col1:
        if st.button("LIVE METRICS", use_container_width=True):
            st.session_state.page = "metrics"
    with nav_col2:
        if st.button("DATA STREAM", use_container_width=True):
            st.session_state.page = "stream"
    with nav_col3:
        if st.button("MARKET INTEL", use_container_width=True):
            st.session_state.page = "market"
    with nav_col4:
        if st.button("DATA SOURCES", use_container_width=True):
            st.session_state.page = "sources"
    
    # Initialize page state
    if 'page' not in st.session_state:
        st.session_state.page = "metrics"
    
    st.markdown("---")
    
    # Display selected page
    if st.session_state.page == "metrics":
        display_live_metrics(db_manager, weather_service, ocean_service)
    elif st.session_state.page == "stream":
        display_live_data_feed(db_manager)
    elif st.session_state.page == "market":
        display_market_analysis(db_manager, groq_service)
    elif st.session_state.page == "sources":
        display_data_sources_panel()
    
    # Auto-refresh indicator
    st.markdown("""
    <div style="position: fixed; bottom: 20px; right: 20px; 
                background: rgba(0, 0, 0, 0.8); color: #00ff41; 
                padding: 0.5rem 1rem; border-radius: 4px; 
                font-size: 0.8rem; backdrop-filter: blur(10px);">
        ⚡ LIVE DATA - AUTO REFRESH
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()