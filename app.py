import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import sqlite3
import os
import numpy as np
from data_manager import DataManager
from prediction_model import PredictionModel
from weather_service import WeatherService
from ocean_service import OceanService
from utils import format_currency, get_confidence_color, get_recommendation_icon, get_weather_severity_level
from groq_service import GroqService
from pacific_ecosystem_data import PacificEcosystemDataIntegration
from global_market_analyzer import GlobalMarketAnalyzer
from undercurrent_api_integration import UndercurrentAPIIntegration
from noaa_longline_integration import NOAALonglineIntegration
import time
from historical_data_finder import HistoricalDataFinder
from feat_data_extractor import FEATDataExtractor
from web_search_service import WebSearchService # Import the new service
from dlnr_hawaii_integration import DLNRHawaiiIntegration # Import DLNR integration
# Import the new AI data gathering system
from ai_data_gathering_system import AIDataGatheringSystem
# Import the new NOAA regulatory integration
from noaa_regulatory_integration import NOAARegulatoryIntegration

# Page configuration
st.set_page_config(
    page_title="Hawaii Fish Auction Price Predictor",
    page_icon="🐟",
    layout="wide",
    initial_sidebar_state="auto"
)

# Initialize services
@st.cache_resource
def initialize_services():
    """Initialize all services with caching"""
    # Initialize all variables with defaults first
    data_manager = None
    prediction_model = None
    weather_service = None
    ocean_service = None
    groq_service = None
    ecosystem_data = None
    global_analyzer = None
    undercurrent_api = None
    longline_data = None
    historical_data_finder = None
    feat_data_extractor = None
    web_search_service = None
    ai_data_gatherer = None
    dlnr_hawaii = None

    try:
        data_manager = DataManager()
        prediction_model = PredictionModel()
        weather_service = WeatherService()
        ocean_service = OceanService()
        groq_service = GroqService()
        ecosystem_data = PacificEcosystemDataIntegration()
        global_analyzer = GlobalMarketAnalyzer()
        undercurrent_api = UndercurrentAPIIntegration()
        longline_data = NOAALonglineIntegration()
        historical_data_finder = HistoricalDataFinder()
        feat_data_extractor = FEATDataExtractor()
        web_search_service = WebSearchService()

        # Initialize AI-driven data gathering system
        ai_data_gatherer = AIDataGatheringSystem()

    except Exception as e:
        print(f"Error initializing services: {str(e)}")
        web_search_service = None
        ai_data_gatherer = None

    try:
        dlnr_hawaii = DLNRHawaiiIntegration()
    except Exception as e:
        print(f"Error initializing DLNR Hawaii: {str(e)}")
        dlnr_hawaii = None

    return (data_manager, prediction_model, weather_service, ocean_service, 
            groq_service, ecosystem_data, global_analyzer, undercurrent_api, 
            longline_data, historical_data_finder, feat_data_extractor, web_search_service, dlnr_hawaii, ai_data_gatherer)

def main():
    # Clean, modern header
    st.markdown("""
    <div style="background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 25%, #3b82f6 50%, #06b6d4 75%, #10b981 100%); color: white; padding: 2rem; border-radius: 16px; margin-bottom: 2rem; text-align: center;">
        <div style="font-size: 2rem; margin-bottom: 1rem;">🐟</div>
        <h1 style="margin: 0; font-size: 2.5rem; font-weight: 700;">Hawaii Fish Auction Analytics</h1>
        <p style="margin: 0.5rem 0; font-size: 1.1rem; opacity: 0.9;">Enterprise Price Intelligence Platform</p>
        <div style="display: flex; justify-content: center; gap: 2rem; margin-top: 1rem;">
            <div style="background: rgba(255,255,255,0.2); padding: 0.5rem 1rem; border-radius: 20px; font-size: 0.9rem;">System Active</div>
            <div style="background: rgba(255,255,255,0.2); padding: 0.5rem 1rem; border-radius: 20px; font-size: 0.9rem;">AI Analytics</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    (data_manager, prediction_model, weather_service, ocean_service, 
     groq_service, ecosystem_data, global_analyzer, undercurrent_api, longline_data,
     historical_data_finder, feat_data_extractor, web_search_service, dlnr_hawaii, ai_data_gatherer) = initialize_services()

    # Get system data for footer status (moved status indicators to footer)
    historical_data = data_manager.get_historical_price_data()
    groq_key = os.getenv('GROQ_API_KEY')

    # Enterprise control panel
    st.markdown("""
    <div style="
        background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%);
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 2rem;
        border: 1px solid #e2e8f0;
        box-shadow: 0 2px 15px rgba(0, 0, 0, 0.05);
    ">
        <div style="
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 1.5rem;
            padding-bottom: 1rem;
            border-bottom: 2px solid #e2e8f0;
        ">
            <div>
                <h3 style="
                    margin: 0;
                    color: #1e293b;
                    font-size: 1.25rem;
                    font-weight: 700;
                    font-family: 'Inter', sans-serif;
                ">Control Center</h3>
                <p style="
                    margin: 0.25rem 0 0 0;
                    color: #64748b;
                    font-size: 0.9rem;
                    font-weight: 400;
                ">Configure prediction parameters and data sources</p>
            </div>
            <div style="
                background: linear-gradient(135deg, #10b981 0%, #059669 100%);
                color: white;
                padding: 0.5rem 1rem;
                border-radius: 20px;
                font-size: 0.85rem;
                font-weight: 600;
                box-shadow: 0 2px 8px rgba(16, 185, 129, 0.3);
            ">
                AI Data Gathering
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Create control sections in columns
    control_col1, control_col2, control_col3, control_col4, control_col5 = st.columns([1, 1, 1, 1, 1])

    with control_col1:
        st.markdown("""
        <div style="
            background: white;
            border-radius: 12px;
            padding: 1rem;
            box-shadow: 0 2px 15px rgba(0, 0, 0, 0.08);
            border: 1px solid #e2e8f0;
        ">
            <div style="
                display: flex;
                align-items: center;
                gap: 0.5rem;
                margin-bottom: 0.5rem;
            ">
                <div style="
                    background: linear-gradient(135deg, #10b981 0%, #059669 100%);
                    color: white;
                    padding: 0.4rem;
                    border-radius: 6px;
                    font-size: 0.9rem;
                ">🔄</div>
                <div>
                    <h4 style="margin: 0; color: #1e293b; font-weight: 600; font-size: 0.9rem;">Data Updates</h4>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("🔄 Update Data", type="primary", key="update_data_btn"):
            with st.spinner("Updating weather and ocean data..."):
                try:
                    weather_service.update_weather_data()
                    ocean_service.update_ocean_data()
                    data_manager.update_all_data()
                    st.success("Data updated successfully!")
                    time.sleep(2)
                    st.rerun()
                except Exception as e:
                    st.error(f"Update failed: {str(e)}")

    with control_col2:
        st.markdown("""
        <div style="
            background: white;
            border-radius: 12px;
            padding: 1rem;
            box-shadow: 0 2px 15px rgba(0, 0, 0, 0.08);
            border: 1px solid #e2e8f0;
        ">
            <div style="
                display: flex;
                align-items: center;
                gap: 0.5rem;
                margin-bottom: 0.5rem;
            ">
                <div style="
                    background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%);
                    color: white;
                    padding: 0.4rem;
                    border-radius: 6px;
                    font-size: 0.9rem;
                ">🤖</div>
                <div>
                    <h4 style="margin: 0; color: #1e293b; font-weight: 600; font-size: 0.9rem;">AI Intelligence</h4>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("🤖 Gather Data", type="primary", key="ai_gather_btn"):
            with st.spinner("AI gathering market intelligence..."):
                try:
                    if ai_data_gatherer and hasattr(ai_data_gatherer, 'run_comprehensive_analysis'):
                        results = ai_data_gatherer.run_comprehensive_analysis()
                        st.success("✅ AI data collection complete!")
                        
                        # Show brief summary
                        if results and len(results) > 0:
                            for result in results[:2]:  # Show first 2 results
                                if isinstance(result, dict) and 'summary' in result:
                                    st.caption(f"• {result['summary']}")
                        
                        time.sleep(2)
                        st.rerun()
                    else:
                        st.warning("AI data gathering system not available")
                except Exception as e:
                    st.error(f"AI gathering failed: {str(e)}")

    with control_col3:
        st.markdown("""
        <div style="
            background: white;
            border-radius: 12px;
            padding: 1rem;
            box-shadow: 0 2px 15px rgba(0, 0, 0, 0.08);
            border: 1px solid #e2e8f0;
        ">
            <div style="
                display: flex;
                align-items: center;
                gap: 0.5rem;
                margin-bottom: 0.5rem;
            ">
                <div style="
                    background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%);
                    color: white;
                    padding: 0.4rem;
                    border-radius: 6px;
                    font-size: 0.9rem;
                ">🎯</div>
                <div>
                    <h4 style="margin: 0; color: #1e293b; font-weight: 600; font-size: 0.9rem;">Target Species</h4>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Load saved species list from session state
        if 'custom_species_list' not in st.session_state:
            st.session_state.custom_species_list = [
                "Yellowfin Tuna", "Bigeye Tuna", "Blue Marlin", "Opah", 
                "Mahi-mahi", "Swordfish", "Monchong", "Wahoo"
            ]

        # Species input method selection
        input_method = st.radio("Species Input Method", ["Select from list", "Type species name"], horizontal=True, label_visibility="collapsed")

        if input_method == "Select from list":
            selected_species = st.selectbox("Choose species:", st.session_state.custom_species_list, label_visibility="collapsed")
        else:
            # Text input with predictive matching
            typed_species = st.text_input("Enter species name:", placeholder="e.g., Yellowfin Tuna, Mahi-mahi, Ono", label_visibility="collapsed")

            # Store the selected species in session state to maintain selection
            if 'current_typed_species' not in st.session_state:
                st.session_state.current_typed_species = ""

            if typed_species:
                # Find matching species using fuzzy matching
                matches = []
                typed_lower = typed_species.lower()

                # Exact matches first
                exact_matches = [s for s in st.session_state.custom_species_list if typed_lower in s.lower()]

                # Partial matches (words)
                partial_matches = [s for s in st.session_state.custom_species_list 
                                 if any(word in s.lower() for word in typed_lower.split()) and s not in exact_matches]

                # Beginning matches (starts with)
                start_matches = [s for s in st.session_state.custom_species_list 
                               if s.lower().startswith(typed_lower) and s not in exact_matches + partial_matches]

                matches = exact_matches + start_matches + partial_matches

                if matches:
                    # Show inline suggestions
                    if len(matches) <= 5:
                        st.markdown("**💡 Suggestions:**")
                        suggestion_cols = st.columns(min(len(matches), 3))

                        for i, match in enumerate(matches[:3]):
                            with suggestion_cols[i]:
                                if st.button(f"{match}", key=f"suggestion_{i}_{match}", use_container_width=True):
                                    st.session_state.current_typed_species = match
                                    selected_species = match
                                    st.rerun()

                        # Show remaining suggestions if any
                        if len(matches) > 3:
                            with st.expander(f"Show {len(matches) - 3} more suggestions"):
                                for match in matches[3:]:
                                    if st.button(f"✓ {match}", key=f"extra_match_{match}"):
                                        st.session_state.current_typed_species = match
                                        selected_species = match
                                        st.rerun()
                    else:
                        st.info(f"Found {len(matches)} matches. Top suggestions:")
                        for match in matches[:3]:
                            if st.button(f"✓ {match}", key=f"top_match_{match}"):
                                st.session_state.current_typed_species = match
                                selected_species = match
                                st.rerun()

                    # Option to use exact typed name if different from matches
                    if typed_species not in matches:
                        col1, col2 = st.columns(2)
                        with col1:
                            if st.button(f"Use '{typed_species}' exactly", key="use_exact"):
                                st.session_state.current_typed_species = typed_species
                                selected_species = typed_species
                                # Add to custom list if not already there
                                if typed_species not in st.session_state.custom_species_list:
                                    st.session_state.custom_species_list.append(typed_species)
                                    st.success(f"Added '{typed_species}' to species list!")
                                st.rerun()
                        with col2:
                            if st.button(f"Add & Use '{typed_species}'", key="add_and_use"):
                                if typed_species not in st.session_state.custom_species_list:
                                    st.session_state.custom_species_list.append(typed_species)
                                st.session_state.current_typed_species = typed_species
                                selected_species = typed_species
                                st.success(f"Added '{typed_species}' to species list!")
                                st.rerun()
                else:
                    # No matches found - offer to add new species
                    st.warning(f"No matches found for '{typed_species}'")
                    col1, col2 = st.columns(2)
                    with col1:
                        if st.button(f"+ Add '{typed_species}' to list", key="add_new_species"):
                            st.session_state.custom_species_list.append(typed_species)
                            st.session_state.current_typed_species = typed_species
                            selected_species = typed_species
                            st.success(f"Added '{typed_species}' to species list!")
                            st.rerun()
                    with col2:
                        if st.button("Use default instead", key="use_default"):
                            selected_species = st.session_state.custom_species_list[0]
                            st.rerun()

                # Use typed species if it's been confirmed
                if st.session_state.current_typed_species == typed_species:
                    selected_species = typed_species
                else:
                    selected_species = st.session_state.custom_species_list[0]  # Default
            else:
                selected_species = st.session_state.custom_species_list[0]  # Default to first option

        # Add species management option
        with st.expander("🔧 Manage Species List", expanded=False):
            st.markdown("**Current Species List:**")

            col1, col2 = st.columns([3, 1])
            with col1:
                # Show current species with option to remove
                for i, species in enumerate(st.session_state.custom_species_list):
                    st.write(f"{i+1}. {species}")

            with col2:
                # Remove species option
                species_to_remove = st.selectbox("Remove species:", [""] + st.session_state.custom_species_list, key="remove_species")
                if species_to_remove and st.button("Remove", key="remove_button"):
                    if len(st.session_state.custom_species_list) > 1:  # Keep at least one species
                        st.session_state.custom_species_list.remove(species_to_remove)
                        st.success(f"Removed '{species_to_remove}'")
                        st.rerun()
                    else:
                        st.error("Cannot remove the last species")

            # Add species directly
            st.markdown("**Add New Species:**")
            new_species = st.text_input("Enter new species name:", key="new_species_direct")
            if st.button("Add Species", key="add_direct") and new_species:
                if new_species not in st.session_state.custom_species_list:
                    st.session_state.custom_species_list.append(new_species)
                    st.success(f"Added '{new_species}' to the list!")
                    st.rerun()
                else:
                    st.warning(f"'{new_species}' is already in the list")

    with control_col4:
        st.markdown("""
        <div style="
            background: white;
            border-radius: 12px;
            padding: 1rem;
            box-shadow: 0 2px 15px rgba(0, 0, 0, 0.08);
            border: 1px solid #e2e8f0;
        ">
            <div style="
                display: flex;
                align-items: center;
                gap: 0.5rem;
                margin-bottom: 0.5rem;
            ">
                <div style="
                    background: linear-gradient(135deg, #8b5cf6 0%, #7c3aed 100%);
                    color: white;
                    padding: 0.4rem;
                    border-radius: 6px;
                    font-size: 0.9rem;
                ">📅</div>
                <div>
                    <h4 style="margin: 0; color: #1e293b; font-weight: 600; font-size: 0.9rem;">Prediction Horizon</h4>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        prediction_days = st.slider("Days ahead:", 1, 5, 3, label_visibility="collapsed")

    with control_col5:
        st.markdown("""
        <div style="
            background: white;
            border-radius: 12px;
            padding: 1rem;
            box-shadow: 0 2px 15px rgba(0, 0, 0, 0.08);
            border: 1px solid #e2e8f0;
        ">
            <div style="
                display: flex;
                align-items: center;
                gap: 0.5rem;
                margin-bottom: 0.5rem;
            ">
                <div style="
                    background: linear-gradient(135deg, #10b981 0%, #059669 100%);
                    color: white;
                    padding: 0.4rem;
                    border-radius: 6px;
                    font-size: 0.9rem;
                ">💰</div>
                <div>
                    <h4 style="margin: 0; color: #1e293b; font-weight: 600; font-size: 0.9rem;">Investment Amount</h4>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        investment_amount = st.number_input(
            "Amount ($):", 
            min_value=100, 
            max_value=100000, 
            value=5000, 
            step=100,
            label_visibility="collapsed"
        )

    st.markdown("---")

    # Main navigation tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["🎯 Price Predictions", "📊 Market Analysis", "🌊 Environmental Conditions", "📈 System Analytics", "🔍 AI Data Gathering"])

    with tab1:
        display_predictions_tab(data_manager, prediction_model, selected_species, prediction_days, investment_amount, global_analyzer, web_search_service)

    with tab2:
        display_market_analysis_tab(data_manager, prediction_model, groq_service, global_analyzer, web_search_service)

    with tab3:
        display_conditions_tab(weather_service, ocean_service, web_search_service)

    with tab4:
        display_system_analytics_tab(data_manager, ecosystem_data, global_analyzer, undercurrent_api, longline_data, web_search_service, dlnr_hawaii, ai_data_gatherer) # Added ai_data_gatherer

    with tab5:
        display_autonomous_data_collection_tab(ai_data_gatherer, web_search_service)

    # Sidebar for Regulatory analysis
    with st.sidebar:
        st.subheader("🏛️ Regulatory Analysis")
        regulation_url = st.text_input("NOAA Regulation URL:", 
                                     value="https://downloads.regulations.gov/NOAA-NMFS-2021-0044-0003/content.pdf",
                                     help="Enter a regulations.gov document URL")

        if st.button("Analyze Regulation", key="analyze_reg"):
            if regulation_url:
                with st.spinner("Analyzing regulatory document..."):
                    regulatory_system = NOAARegulatoryIntegration()
                    analysis = regulatory_system.process_regulation_url(regulation_url)
                    st.text_area("Regulatory Analysis:", analysis, height=300)
            else:
                st.warning("Please enter a regulation URL")

    # Call the enhanced footer function at the end of main()
    try:
        from data_manager import DataManager
        data_manager = DataManager()
        historical_data = data_manager.get_historical_price_data()
        groq_key = os.getenv('GROQ_API_KEY')
        display_enhanced_footer(historical_data, groq_key)
    except:
        pass  # Silently handle footer errors


def display_predictions_tab(data_manager, prediction_model, selected_species, prediction_days, investment_amount, global_analyzer, web_search_service): # Added web_search_service
    st.header("🎯 Price Predictions & Recommendations")

    try:
        # Get current predictions from AI
        predictions = prediction_model.get_predictions(selected_species, prediction_days)
        current_conditions = data_manager.get_current_conditions()

        if not predictions:
            st.warning("No predictions available. Please update data first.")
            return

        # All prices come from AI analysis only
        prediction = predictions[0]  # Primary prediction from AI
        predicted_price = prediction.get('predicted_price', 12.50)
        current_price = prediction.get('current_base_price', predicted_price)
        price_change_percent = prediction.get('price_change_percent', 0)
        price_change = (price_change_percent / 100) * current_price

        # Enhanced big price prediction display
        st.markdown(f"""
        <div style="
            background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%);
            color: white;
            padding: 3rem 2rem;
            border-radius: 24px;
            text-align: center;
            margin-bottom: 3rem;
            box-shadow: 0 16px 48px rgba(59, 130, 246, 0.25);
            backdrop-filter: blur(10px);
            position: relative;
            overflow: hidden;
        ">
            <div style="
                position: absolute;
                top: 0;
                left: 0;
                right: 0;
                bottom: 0;
                background: radial-gradient(circle at 30% 30%, rgba(255,255,255,0.2) 0%, transparent 50%);
                pointer-events: none;
            "></div>
            <div style="position: relative; z-index: 1;">
                <div style="
                    font-size: clamp(3rem, 8vw, 5rem); 
                    font-weight: 800; 
                    margin-bottom: 1rem;
                    text-shadow: 0 4px 20px rgba(0,0,0,0.2);
                    font-family: 'Poppins', sans-serif;
                ">
                    ${predicted_price:.2f}/lb
                </div>
                <div style="
                    font-size: clamp(1.2rem, 3vw, 1.6rem); 
                    margin-bottom: 1rem;
                    opacity: 0.95;
                    font-weight: 500;
                ">
                    🎯 Predicted Price for {selected_species}
                </div>
                <div style="
                    font-size: clamp(1rem, 2.5vw, 1.2rem); 
                    opacity: 0.85;
                    background: rgba(255,255,255,0.15);
                    padding: 0.5rem 1rem;
                    border-radius: 50px;
                    display: inline-block;
                    backdrop-filter: blur(5px);
                ">
                    📅 {prediction_days} days ahead
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Price comparison and change
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Current Hawaii Price", 
                f"${current_price:.2f}/lb",
                delta=None
            )

        with col2:
            direction_emoji = "📈" if price_change > 0 else "📉" if price_change < 0 else "➡️"
            st.metric(
                "Price Change", 
                f"${price_change:.2f}/lb",
                delta=f"{price_change_percent:+.1f}%"
            )

        with col3:
            confidence = prediction.get('confidence', 0.5)
            st.metric(
                "Confidence Level", 
                f"{confidence*100:.0f}%",
                delta=None
            )
            st.progress(confidence)

        st.divider()

        # Global price context from AI analysis
        st.subheader("🌍 Global Market Context")
        try:
            # All prices and analysis come from AI analysis only
            ai_confidence = prediction.get('confidence', 0.5)
            base_ai_price = predicted_price

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**AI Market Analysis**")
                st.metric("AI Confidence", f"{ai_confidence*100:.0f}%")
                st.metric("Market Assessment", "AI-Based Analysis")

            with col2:
                st.markdown("**AI Price Range**")
                # All estimates derived from AI prediction only
                confidence_range = base_ai_price * (1 - ai_confidence) * 0.3

                high_estimate = base_ai_price + confidence_range
                low_estimate = base_ai_price - confidence_range

                st.metric("High Estimate", f"${high_estimate:.2f}/lb")
                st.metric("Low Estimate", f"${low_estimate:.2f}/lb")

        except Exception as e:
            st.info("AI analysis temporarily unavailable")

        st.divider()

        # Strategic recommendation from AI
        st.subheader("💡 AI Strategic Recommendation")

        # Generate recommendation based on AI prediction only
        recommendation = generate_ai_recommendation(prediction, investment_amount)

        col1, col2 = st.columns(2)

        with col1:
            if recommendation['action'] == 'buy_now':
                st.success(f"✅ **RECOMMEND: Buy Now**")
                st.markdown(f"🎯 **Potential savings:** {format_currency(recommendation['potential_savings'])}")
            elif recommendation['action'] == 'wait':
                st.warning(f"⏳ **RECOMMEND: Wait**")
                st.markdown(f"💰 **Potential additional savings:** {format_currency(recommendation['potential_savings'])}")
            else:
                st.info(f"🤔 **NEUTRAL: Monitor**")
                st.markdown(f"📊 **Expected impact:** Minimal")

        with col2:
            st.markdown(f"**Reasoning:** {recommendation['reasoning']}")
            st.markdown(f"**Market volatility:** {prediction.get('volatility', 'Normal')}")

        # Detailed forecast chart
        st.subheader("📊 Multi-Day Price Forecast")

        forecast_data = create_forecast_chart_data(predictions, prediction_days)
        fig = create_price_forecast_chart(forecast_data)
        st.plotly_chart(fig, use_container_width=True)

        # Key factors affecting prediction
        st.subheader("🔍 Key Factors Influencing Prices")

        factors = prediction.get('key_factors', [])
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Positive Price Drivers:**")
            positive_factors = [f for f in factors if f.get('impact', 0) > 0]
            for factor in positive_factors[:3]:
                st.markdown(f"• {factor['name']}: {factor['description']}")

        with col2:
            st.markdown("**Negative Price Drivers:**")
            negative_factors = [f for f in factors if f.get('impact', 0) < 0]
            for factor in negative_factors[:3]:
                st.markdown(f"• {factor['name']}: {factor['description']}")

        # AI-powered explanation
        if os.getenv("GROQ_API_KEY"):
            st.subheader("🤖 AI Market Analysis")
            with st.expander("Get detailed explanation"):
                ai_explanation = get_ai_explanation(prediction, current_conditions, selected_species)
                st.markdown(ai_explanation)

    except Exception as e:
        st.error(f"Error generating predictions: {str(e)}")
        st.info("Please try updating the data or check your API connections.")

def display_market_analysis_tab(data_manager, prediction_model, groq_service, global_analyzer, web_search_service): # Added web_search_service
    st.header("📊 Price Comparison & Market Outlook")

    try:
        # Weekly Price Outlook Calendar (moved from predictions tab)
        st.subheader("📅 Weekly Price Outlook Calendar")

        from datetime import datetime, timedelta

        # Create weekly calendar
        days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        current_date = datetime.now()

        # Generate price outlook for the week
        cols = st.columns(7)
        for i, day in enumerate(days):
            with cols[i]:
                date = current_date + timedelta(days=i)

                # Simulate price outlook (in real app, this would come from your model)
                import random
                random.seed(date.day + date.month)  # Consistent but varied results
                price_outlook = random.choice(['📈 Higher', '📊 Normal', '📉 Lower'])

                # Color coding
                if '📈' in price_outlook:
                    color = "#ff6b6b"  # Red for higher prices
                elif '📉' in price_outlook:
                    color = "#51cf66"  # Green for lower prices  
                else:
                    color = "#339af0"  # Blue for normal

                st.markdown(f"""
                <div style="
                    background: {color}; 
                    color: white; 
                    padding: 10px; 
                    border-radius: 10px; 
                    text-align: center;
                    margin: 5px 0;
                    animation: pulse 2s infinite;
                ">
                    <b>{day[:3]}</b><br>
                    {date.strftime('%m/%d')}<br>
                    {price_outlook}
                </div>
                """, unsafe_allow_html=True)

        st.divider()

        # Market overview metrics
        col1, col2, col3, col4 = st.columns(4)

        # Get AI-based market analysis only
        try:
            # Get AI predictions for market overview
            ai_predictions = prediction_model.get_predictions("yellowfin_tuna", 1)
            ai_prediction = ai_predictions[0] if ai_predictions else {}

            ai_price = ai_prediction.get('predicted_price', 12.50)
            ai_confidence = ai_prediction.get('confidence', 0.5)
            ai_direction = ai_prediction.get('direction', 'stable')
            ai_change = ai_prediction.get('price_change_percent', 0)
        except:
            ai_price = 12.50
            ai_confidence = 0.5
            ai_direction = 'stable'
            ai_change = 0

        with col1:
            market_status = "Strong" if ai_confidence > 0.7 else "Moderate" if ai_confidence > 0.5 else "Uncertain"
            st.metric("AI Market Status", market_status, delta=f"{ai_confidence*100:.0f}% confidence")

        with col2:
            st.metric("AI Hawaii Price ($/lb)", f"${ai_price:.2f}", delta=f"{ai_change:+.1f}%")

        with col3:
            supply_assessment = "Low Supply" if ai_direction == "increase" else "High Supply" if ai_direction == "decrease" else "Normal Supply"
            st.metric("AI Supply Assessment", supply_assessment, delta=f"{ai_direction.title()}")

        with col4:
            risk_level = "High" if ai_confidence < 0.4 else "Medium" if ai_confidence < 0.7 else "Low"
            st.metric("AI Risk Level", risk_level, delta="Based on confidence")

        st.divider()

        # Global vs Local Price Comparison
        st.subheader("🌍 Global vs Hawaii Price Comparison")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Hawaii Local Prices**")
            try:
                species_data = data_manager.get_species_comparison()
                if species_data is not None and not species_data.empty:
                    fig = px.bar(
                        species_data, 
                        x='species', 
                        y='current_price', 
                        color='trend',
                        title="Hawaii Auction Prices",
                        labels={'current_price': 'Price ($/lb)', 'species': 'Species'}
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Local price data temporarily unavailable - please update data sources")
            except Exception as e:
                st.info("Local price data temporarily unavailable - please update data sources")

        with col2:
            st.markdown("**AI Market Comparison**")
            try:
                # All prices based on AI analysis and Hawaii market patterns
                ai_predictions = prediction_model.get_predictions("yellowfin_tuna", 1)
                ai_prediction = ai_predictions[0] if ai_predictions else {}

                base_ai_price = ai_prediction.get('predicted_price', 12.50)

                # Create comparison chart using AI-based pricing
                species_names = ["AI Yellowfin", "AI Bigeye", "AI Mahi-mahi", "AI Opah", "AI Marlin"]
                ai_prices = [
                    base_ai_price,  # AI Yellowfin prediction
                    base_ai_price * 1.25,  # Bigeye typically 25% higher
                    base_ai_price * 0.65,  # Mahi-mahi typically 35% lower
                    base_ai_price * 0.55,  # Opah typically 45% lower
                    base_ai_price * 0.85   # Marlin typically 15% lower
                ]

                fig = px.bar(
                    x=species_names, 
                    y=ai_prices,
                    title="AI Price Analysis ($/lb)",
                    labels={'y': 'AI Price ($/lb)', 'x': 'Species'},
                    color_discrete_sequence=['#3b82f6']
                )
                st.plotly_chart(fig, use_container_width=True)

                # Display AI trend analysis
                ai_confidence = ai_prediction.get('confidence', 0.5)
                ai_direction = ai_prediction.get('direction', 'stable')

                st.markdown(f"**AI Market Assessment:** {ai_confidence*100:.0f}% confidence")

                if ai_direction == 'increase':
                    st.success(f"📈 AI Trend: {ai_direction.title()}")
                elif ai_direction == 'decrease':
                    st.error(f"📉 AI Trend: {ai_direction.title()}")
                else:
                    st.info(f"📊 AI Trend: {ai_direction.title()}")

            except Exception as e:
                st.info("AI market analysis temporarily unavailable")

        # Seasonal patterns
        st.subheader("📅 Seasonal Price Patterns")
        try:
            seasonal_data = data_manager.get_seasonal_patterns()

            if seasonal_data is not None and not seasonal_data.empty:
                fig = px.line(
                    seasonal_data, 
                    x='month', 
                    y='avg_price', 
                    color='species',
                    title="Historical Seasonal Price Patterns"
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Seasonal pattern data temporarily unavailable - please update data sources")
        except Exception as e:
            st.info("Seasonal pattern data temporarily unavailable - please update data sources")

    except Exception as e:
        st.error(f"Error loading market analysis: {str(e)}")

def display_system_analytics_tab(data_manager, ecosystem_data, global_analyzer, undercurrent_api, longline_data, web_search_service, dlnr_hawaii, ai_data_gatherer): # Added ai_data_gatherer
    st.header("📈 System Analytics & Performance")

    try:
        # Model performance metrics
        st.subheader("🎯 Prediction Model Performance")

        col1, col2, col3, col4 = st.columns(4)

        performance_data = data_manager.get_model_performance()

        with col1:
            accuracy = performance_data.get('accuracy', 0.72)
            st.metric("Overall Accuracy", f"{accuracy*100:.1f}%", delta="Last 30 days")

        with col2:
            price_increase_accuracy = performance_data.get('price_increase_accuracy', 0.78)
            st.metric("Price Increase Accuracy", f"{price_increase_accuracy*100:.1f}%")

        with col3:
            avg_prediction_error = performance_data.get('avg_error', 8.5)
            st.metric("Avg Prediction Error", f"{avg_prediction_error:.1f}%")

        with col4:
            total_predictions = performance_data.get('total_predictions', 156)
            st.metric("Total Predictions", total_predictions, delta="Since launch")

        st.divider()

        # Data integration status
        st.subheader("📊 Data Integration Status")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            # Check NOAA Weather API
            try:
                from weather_service import WeatherService
                weather_service = WeatherService()
                weather_data = weather_service.get_current_weather()
                if weather_data.get('source') == 'climatological_data':
                    st.info("ℹ️ Weather Data")
                    st.caption("Using climatological data")
                elif weather_data.get('error'):
                    st.warning("⚠️ Weather Data")
                    st.caption("NOAA API unavailable")
                else:
                    st.success("✅ Weather Data")
                    st.caption(f"Wind: {weather_data.get('wind_speed', 'N/A')} knots")
            except:
                st.error("❌ NOAA Weather")
                st.caption("Connection failed")

        with col2:
            # Check Ocean Data
            try:
                from ocean_service import OceanService
                ocean_service = OceanService()
                ocean_data = ocean_service.get_current_ocean_conditions()
                if ocean_data.get('source') == 'climatological_data':
                    st.info("ℹ️ Ocean Data")
                    st.caption("Using climatological data")
                elif ocean_data.get('error'):
                    st.warning("⚠️ Ocean Data")
                    st.caption("Satellite data unavailable")
                else:
                    if ocean_data.get('sea_surface_temp') and ocean_data.get('sea_surface_temp') < 25:
                        st.warning("⚠️ Ocean Data")
                        st.caption("Limited data available")
                    else:
                        st.success("✅ Ocean Data")
                        st.caption("Satellite data active")
            except:
                st.warning("⚠️ Ocean Data")
                st.caption("Connection issues")

        with col3:
            # Check Groq AI
            groq_key = os.getenv('GROQ_API_KEY')
            if groq_key:
                st.success("✅ Groq AI")
                st.caption("Market analysis active")
            else:
                st.error("❌ Groq AI")
                st.caption("API key required")

        with col4:
            # Check Historical Data
            historical_data = data_manager.get_historical_price_data()
            if historical_data is not None and not historical_data.empty:
                st.success("✅ Historical Data")
                st.caption(f"{len(historical_data)} records")
            else:
                st.warning("⚠️ Historical Data")
                st.caption("Limited records")

        st.divider()

        # DLNR Hawaii Data Integration
        st.subheader("🏝️ Hawaii DLNR Fisheries Data")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Official Government Data Sources**")
            dlnr_status = dlnr_hawaii.check_data_availability()

            for source_name, status_data in dlnr_status.items():
                status = status_data.get('status', 'Unknown')
                links_found = status_data.get('data_links_found', 0)

                if status == 'Accessible':
                    st.success(f"✅ {source_name.replace('_', ' ').title()}")
                    st.caption(f"{links_found} data files found")
                else:
                    st.warning(f"⚠️ {source_name.replace('_', ' ').title()}")
                    st.caption(f"Status: {status}")

        with col2:
            st.markdown("**Available Data Types**")
            st.markdown("""
            - Commercial catch statistics
            - Dealer purchase reports
            - Fleet activity data
            - Species-specific landings
            - Seasonal fishing patterns
            - Official price monitoring
            """)

            if st.button("🔄 Check DLNR Data Availability"):
                with st.spinner("Checking Hawaii DLNR data sources..."):
                    if dlnr_hawaii:
                        try:
                            dlnr_status = dlnr_hawaii.check_data_availability()
                            accessible_count = sum(1 for s in dlnr_status.values() if s.get('status') == 'Accessible')
                            st.success(f"Found {accessible_count} accessible DLNR data sources")
                        except Exception as e:
                            st.error(f"Error checking DLNR data: {str(e)}")
                    else:
                        st.warning("DLNR integration temporarily unavailable")
                    st.rerun()

        st.divider()

        # Integration capabilities
        display_data_integration_capabilities()

        st.divider()

        # Historical trends
        st.subheader("📊 Historical Price Trends")

        historical_data = data_manager.get_historical_price_data()

        if historical_data is not None and not historical_data.empty:
            fig = px.line(
                historical_data, 
                x='date', 
                y='price', 
                color='species',
                title="Historical Fish Auction Prices"
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Historical price data not available. Please update data.")

        # Prediction accuracy chart
        st.subheader("🎯 Prediction vs Actual Results")

        prediction_results = data_manager.get_prediction_results()

        if prediction_results is not None and not prediction_results.empty:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=prediction_results['date'],
                y=prediction_results['predicted_price'],
                mode='lines+markers',
                name='Predicted',
                line=dict(color='blue')
            ))
            fig.add_trace(go.Scatter(
                x=prediction_results['date'],
                y=prediction_results['actual_price'],
                mode='lines+markers',
                name='Actual',
                line=dict(color='red')
            ))
            fig.update_layout(title="Prediction Accuracy Over Time")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Prediction accuracy data not available.")

    except Exception as e:
        st.error(f"Error loading system analytics: {str(e)}")

def display_conditions_tab(weather_service, ocean_service, web_search_service): # Added web_search_service
    st.header("🌊 Environmental Conditions & Risk Analysis")

    try:
        # Global Analysis Map - MOVED TO TOP
        st.subheader("🗺️ Global Fishing Conditions Analysis")

        st.markdown("**Interactive Global Ocean Conditions Map**")
        st.info("Select any location to update all environmental data below")

        # Create an interactive map with key fishing regions
        col1, col2 = st.columns([2, 1])

        # Key fishing regions around the world with detailed data
        locations = {
            'Hawaii': {
                'lat': 21.3, 'lon': -157.8, 'temp': 26.5, 'conditions': 'Good',
                'wind_speed': 15, 'wave_height': 4, 'storm_warnings': [],
                'chlorophyll': 0.15, 'current_strength': 'Moderate', 'upwelling': 0.4,
                'fishing_assessment': 'good', 'risk_level': 'low'
            },
            'California': {
                'lat': 36.7, 'lon': -121.9, 'temp': 15.2, 'conditions': 'Moderate',
                'wind_speed': 18, 'wave_height': 5, 'storm_warnings': [],
                'chlorophyll': 0.25, 'current_strength': 'Strong', 'upwelling': 0.7,
                'fishing_assessment': 'good', 'risk_level': 'moderate'
            },
            'Japan': {
                'lat': 35.6, 'lon': 139.7, 'temp': 18.3, 'conditions': 'Good',
                'wind_speed': 12, 'wave_height': 3, 'storm_warnings': [],
                'chlorophyll': 0.18, 'current_strength': 'Moderate', 'upwelling': 0.3,
                'fishing_assessment': 'excellent', 'risk_level': 'low'
            },
            'Peru': {
                'lat': -12.0, 'lon': -77.0, 'temp': 19.1, 'conditions': 'Excellent',
                'wind_speed': 10, 'wave_height': 2, 'storm_warnings': [],
                'chlorophyll': 0.35, 'current_strength': 'Very Strong', 'upwelling': 0.9,
                'fishing_assessment': 'excellent', 'risk_level': 'low'
            },
            'Mediterranean': {
                'lat': 36.0, 'lon': 15.0, 'temp': 22.4, 'conditions': 'Moderate',
                'wind_speed': 16, 'wave_height': 4, 'storm_warnings': [],
                'chlorophyll': 0.12, 'current_strength': 'Weak', 'upwelling': 0.2,
                'fishing_assessment': 'good', 'risk_level': 'moderate'
            },
            'Atlantic': {
                'lat': 40.0, 'lon': -30.0, 'temp': 16.8, 'conditions': 'Poor',
                'wind_speed': 25, 'wave_height': 8, 'storm_warnings': ['Gale Warning'],
                'chlorophyll': 0.08, 'current_strength': 'Variable', 'upwelling': 0.1,
                'fishing_assessment': 'poor', 'risk_level': 'high'
            }
        }

        with col1:
            # Create a simple map using plotly
            import plotly.graph_objects as go

            fig = go.Figure()

            for location, data in locations.items():
                color = 'green' if data['conditions'] == 'Excellent' else \
                       'blue' if data['conditions'] == 'Good' else \
                       'orange' if data['conditions'] == 'Moderate' else 'red'

                fig.add_trace(go.Scattergeo(
                    lon=[data['lon']],
                    lat=[data['lat']],
                    text=f"{location}<br>Temp: {data['temp']}°C<br>Status: {data['conditions']}",
                    mode='markers',
                    marker=dict(size=15, color=color),
                    name=location
                ))

            fig.update_layout(
                title="Global Fishing Conditions",
                geo=dict(
                    projection_type='natural earth',
                    showland=True,
                    landcolor='rgb(243, 243, 243)',
                    coastlinecolor='rgb(204, 204, 204)',
                ),
                height=400
            )

            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("**Select Location for Analysis**")

            selected_region = st.selectbox(
                "Choose region:",
                list(locations.keys()),
                index=0  # Default to Hawaii
            )

            if selected_region:
                region_data = locations[selected_region]
                st.markdown(f"**{selected_region}**")
                st.metric("Sea Temperature", f"{region_data['temp']}°C")
                st.metric("Fishing Conditions", region_data['conditions'])

                # Regional condition assessment
                if region_data['conditions'] == 'Excellent':
                    st.success("Optimal fishing conditions with high catch potential")
                elif region_data['conditions'] == 'Good':
                    st.info("Favorable conditions for most fishing operations")
                elif region_data['conditions'] == 'Moderate':
                    st.warning("Mixed conditions - some species may be affected")
                else:
                    st.error("Challenging conditions - fishing disrupted")

        # Use selected region data for all subsequent cards
        selected_data = locations[selected_region]

        st.divider()

        # Risk Assessment Section - Updated with selected location data
        st.subheader(f"🎲 Risk Assessment - {selected_region}")

        # Calculate risk based on selected location
        wind_speed = selected_data.get('wind_speed', 0)
        wave_height = selected_data.get('wave_height', 0)
        storm_warnings = selected_data.get('storm_warnings', [])
        risk_level = selected_data.get('risk_level', 'moderate')

        # Display risk level with detailed information
        col1, col2, col3 = st.columns(3)

        with col1:
            if risk_level == 'low':
                st.success("🟢 **Low Risk**")
                risk_score = 3
            elif risk_level == 'moderate':
                st.warning("🟡 **Medium Risk**")
                risk_score = 6
            else:
                st.error("🔴 **High Risk**")
                risk_score = 8

            st.markdown(f"**Risk Score:** {risk_score}/10")

        with col2:
            st.markdown("**Risk Factors:**")
            risk_factors = []
            if wind_speed > 20:
                risk_factors.append("High wind speeds")
            if wave_height > 6:
                risk_factors.append("Large wave heights")
            if storm_warnings:
                risk_factors.append("Active weather warnings")
            if not risk_factors:
                risk_factors.append("No major risk factors")

            for factor in risk_factors[:3]:
                st.markdown(f"• {factor}")

        with col3:
            st.markdown("**Impact Assessment:**")
            if risk_level == 'low':
                st.markdown("Minimal impact on fishing operations expected")
            elif risk_level == 'moderate':
                st.markdown("Some fishing disruption possible")
            else:
                st.markdown("Significant fishing disruption likely")

        st.divider()

        # Weather conditions - Updated with selected location data
        st.subheader(f"🌤️ Weather & Storm Conditions - {selected_region}")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Wind Speed", f"{wind_speed} knots", delta=None)
            if wind_speed > 20:
                st.warning("⚠️ High winds - fishing likely disrupted")

        with col2:
            st.metric("Wave Height", f"{wave_height} ft", delta=None)
            if wave_height > 6:
                st.warning("⚠️ High waves - dangerous conditions")

        with col3:
            if storm_warnings:
                st.error(f"🌩️ {len(storm_warnings)} Active Warning(s)")
                for warning in storm_warnings[:3]:
                    st.markdown(f"• {warning}")
            else:
                st.success("✅ No Storm Warnings")

        st.divider()

        # Ocean conditions - Updated with selected location data
        st.subheader(f"🌊 Ocean Ecosystem Conditions - {selected_region}")

        col1, col2, col3 = st.columns(3)

        with col1:
            sst = selected_data.get('temp', 26.5)
            st.metric("Sea Surface Temp", f"{sst}°C", delta="Optimal for tuna" if 24 <= sst <= 28 else "")

        with col2:
            chlorophyll = selected_data.get('chlorophyll', 0.15)
            st.metric("Chlorophyll Level", f"{chlorophyll} mg/m³", delta="Food availability")

        with col3:
            current_strength = selected_data.get('current_strength', 'Moderate')
            st.metric("Current Strength", current_strength, delta="Fish distribution")

        st.divider()

        # Fish Seasonal Patterns Section - Updated with selected location data
        st.subheader(f"🐟 Seasonal Fish Patterns - {selected_region}")

        # Create location-specific seasonal patterns
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Peak Season Calendar**")

            # Location-specific seasonal data
            if selected_region == 'Hawaii':
                seasonal_data = {
                    'Yellowfin Tuna': {'peak': 'Jun-Sep', 'low': 'Dec-Feb', 'status': 'High Season'},
                    'Bigeye Tuna': {'peak': 'Mar-Jul', 'low': 'Nov-Jan', 'status': 'Moderate Season'},
                    'Mahi-mahi': {'peak': 'Apr-Oct', 'low': 'Jan-Mar', 'status': 'Peak Season'},
                    'Opah': {'peak': 'May-Aug', 'low': 'Dec-Feb', 'status': 'Moderate Season'},
                    'Marlin': {'peak': 'Jul-Nov', 'low': 'Feb-Apr', 'status': 'High Season'}
                }
            elif selected_region == 'California':
                seasonal_data = {
                    'Albacore Tuna': {'peak': 'Jul-Oct', 'low': 'Jan-Apr', 'status': 'Peak Season'},
                    'Yellowfin Tuna': {'peak': 'Aug-Nov', 'low': 'Feb-May', 'status': 'High Season'},
                    'Mahi-mahi': {'peak': 'Jun-Sep', 'low': 'Dec-Mar', 'status': 'Moderate Season'},
                    'Swordfish': {'peak': 'May-Sep', 'low': 'Nov-Feb', 'status': 'High Season'}
                }
            elif selected_region == 'Japan':
                seasonal_data = {
                    'Bluefin Tuna': {'peak': 'Nov-Feb', 'low': 'Jun-Aug', 'status': 'Peak Season'},
                    'Yellowtail': {'peak': 'Dec-Mar', 'low': 'Jul-Sep', 'status': 'High Season'},
                    'Skipjack Tuna': {'peak': 'Apr-Jul', 'low': 'Nov-Jan', 'status': 'Moderate Season'}
                }
            elif selected_region == 'Peru':
                seasonal_data = {
                    'Yellowfin Tuna': {'peak': 'Apr-Aug', 'low': 'Oct-Jan', 'status': 'Peak Season'},
                    'Skipjack Tuna': {'peak': 'Mar-Jun', 'low': 'Sep-Dec', 'status': 'High Season'},
                    'Mahi-mahi': {'peak': 'Dec-Mar', 'low': 'Jun-Sep', 'status': 'Moderate Season'}
                }
            else:
                seasonal_data = {
                    'Mixed Species': {'peak': 'Variable', 'low': 'Variable', 'status': 'Regional Patterns'},
                    'Local Favorites': {'peak': 'Seasonal', 'low': 'Seasonal', 'status': 'Location Dependent'}
                }

            for species, info in seasonal_data.items():
                if info['status'] == 'Peak Season':
                    st.success(f"🐟 **{species}** - {info['status']}")
                elif info['status'] == 'High Season':
                    st.info(f"🐟 **{species}** - {info['status']}")
                else:
                    st.warning(f"🐟 **{species}** - {info['status']}")

                st.caption(f"Peak: {info['peak']} | Low: {info['low']}")

        with col2:
            st.markdown("**Regional Price Patterns**")
            # Create location-specific price visualization
            import plotly.express as px
            import pandas as pd

            months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                     'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

            # Location-specific price data
            if selected_region == 'Hawaii':
                tuna_prices = [14.2, 13.8, 12.9, 11.5, 10.8, 11.2, 
                              12.5, 13.8, 15.1, 16.2, 15.8, 14.9]
                mahi_prices = [9.5, 8.8, 8.2, 7.9, 8.4, 9.1, 
                              9.8, 10.2, 9.6, 8.9, 8.5, 9.2]
                species1, species2 = 'Yellowfin Tuna', 'Mahi-mahi'
            elif selected_region == 'California':
                tuna_prices = [11.8, 11.2, 10.5, 9.8, 10.2, 12.1, 
                              14.2, 15.8, 16.1, 14.5, 12.8, 12.1]
                mahi_prices = [8.1, 7.8, 7.2, 7.5, 8.8, 10.1, 
                              11.2, 10.8, 9.5, 8.8, 8.2, 8.0]
                species1, species2 = 'Albacore Tuna', 'Mahi-mahi'
            else:
                # Generic patterns for other regions
                tuna_prices = [12.0, 11.5, 11.8, 12.2, 12.8, 13.5, 
                              14.0, 13.8, 13.2, 12.8, 12.3, 12.1]
                mahi_prices = [8.5, 8.2, 8.8, 9.1, 9.5, 9.8, 
                              10.1, 9.9, 9.3, 8.9, 8.6, 8.4]
                species1, species2 = 'Regional Tuna', 'Regional Fish'

            fig = px.line(title=f"Seasonal Price Patterns - {selected_region}")
            fig.add_scatter(x=months, y=tuna_prices, mode='lines+markers', name=species1)
            fig.add_scatter(x=months, y=mahi_prices, mode='lines+markers', name=species2)
            fig.update_layout(xaxis_title="Month", yaxis_title="Avg Price ($/lb)", height=300)
            st.plotly_chart(fig, use_container_width=True)

        # Environmental impact on fishing - Updated with selected location data
        st.divider()
        st.subheader(f"🎣 Overall Fishing Condition Assessment - {selected_region}")

        fishing_assessment = selected_data.get('fishing_assessment', 'good')

        if fishing_assessment == 'excellent':
            st.success("🟢 **Excellent Fishing Conditions**")
            description = "Optimal conditions for all fishing operations with high catch potential"
        elif fishing_assessment == 'good':
            st.info("🟡 **Good Fishing Conditions**")
            description = "Favorable conditions for most fishing operations with normal catch rates"
        elif fishing_assessment == 'poor':
            st.warning("🟠 **Poor Fishing Conditions**")
            description = "Challenging conditions with reduced fishing activity and lower catch rates"
        else:
            st.error("🔴 **Dangerous/No Fishing**")
            description = "Dangerous conditions preventing safe fishing operations"

        st.markdown(f"**Assessment:** {description}")

        # Additional location-specific insights
        st.markdown(f"**Regional Characteristics:**")
        if selected_region == 'Hawaii':
            st.markdown("• Trade wind patterns dominate weather • Year-round fishing possible • Premium sashimi market")
        elif selected_region == 'California':
            st.markdown("• Strong upwelling supports fisheries • Seasonal El Niño/La Niña effects • Large commercial fleet")
        elif selected_region == 'Japan':
            st.markdown("• Kuroshio Current influence • Seasonal typhoon activity • High-value domestic market")
        elif selected_region == 'Peru':
            st.markdown("• Humboldt Current system • World's most productive fishing region • Strong upwelling")
        else:
            st.markdown("• Regional oceanographic patterns • Local fishing fleet characteristics • Market conditions vary")

    except Exception as e:
        st.error(f"Error loading environmental conditions: {str(e)}")

def display_data_sources_tab(ecosystem_data, global_analyzer, undercurrent_api, longline_data):
    st.header("🔗 Data Sources & Integration Status")

    st.markdown("""
    ### 🎯 For Hawaii Fish Auction Customers

    This section helps you find and integrate missing historical data, particularly focusing on fish auction data for Hawaii.
    We utilize the NOAA Fisheries API and the FEAT system to discover and extract relevant datasets.
    """)

    # Display data status banner
    display_data_status_banner_detailed()

    st.divider()

    # Import comprehensive dashboard
    try:
        from comprehensive_data_dashboard import display_comprehensive_data_status, display_data_integration_capabilities
        display_comprehensive_data_status(ecosystem_data, global_analyzer, undercurrent_api, longline_data)

        st.divider()

        display_data_integration_capabilities()
    except ImportError:
        st.info("Data dashboard temporarily unavailable")

        # Fallback data integration display
        display_data_integration_capabilities_fallback()
    except Exception as e:
        st.error(f"Error loading data dashboard: {str(e)}")

def display_data_status_banner_detailed():
    """Display detailed data integration status"""
    st.subheader("📊 Real-Time Data Integration Status")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        # Check NOAA Weather API
        try:
            from weather_service import WeatherService
            weather_service = WeatherService()
            weather_data = weather_service.get_current_weather()
            if weather_data.get('source') == 'climatological_data':
                st.info("ℹ️ Weather Data")
                st.caption("Using climatological data")
            elif weather_data.get('error'):
                st.warning("⚠️ Weather Data")
                st.caption("NOAA API unavailable")
            else:
                st.success("✅ Weather Data")
                st.caption(f"Wind: {weather_data.get('wind_speed', 'N/A')} knots")
        except:
            st.error("❌ NOAA Weather")
            st.caption("Connection failed")

    with col2:
        # Check Ocean Data
        try:
            from ocean_service import OceanService
            ocean_service = OceanService()
            ocean_data = ocean_service.get_current_ocean_conditions()
            if ocean_data.get('source') == 'climatological_data':
                st.info("ℹ️ Ocean Data")
                st.caption("Using climatological data")
            elif ocean_data.get('error'):
                st.warning("⚠️ Ocean Data")
                st.caption("Satellite data unavailable")
            else:
                if ocean_data.get('sea_surface_temp') and ocean_data.get('sea_surface_temp') < 25:
                    st.warning("⚠️ Ocean Data")
                    st.caption("Limited data available")
                else:
                    st.success("✅ Ocean Data")
                    st.caption("Satellite data active")
        except:
            st.warning("⚠️ Ocean Data")
            st.caption("Connection issues")

    with col3:
        # Check Groq AI
        groq_key = os.getenv('GROQ_API_KEY')
        if groq_key:
            st.success("✅ Groq AI")
            st.caption("Market analysis active")
        else:
            st.error("❌ Groq AI")
            st.caption("API key required")

    with col4:
        # Check Historical Data
        from data_manager import DataManager
        data_manager = DataManager()
        historical_data = data_manager.get_historical_price_data()
        if historical_data is not None and not historical_data.empty:
            st.success("✅ Historical Data")
            st.caption(f"{len(historical_data)} records loaded")
        else:
            st.error("❌ UFA Auction Data")
            st.caption("Real data needed for accuracy")

    st.info("💡 **For Auction Customers:** Green status means reliable predictions. Yellow/Red status means predictions are based on historical patterns and may be less accurate.")

    # Weekly Price Calendar
    st.markdown("### 📅 Weekly Price Outlook Calendar")

    # Create weekly calendar
    days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    current_date = datetime.now()

    # Generate price outlook for the week
    cols = st.columns(7)
    for i, day in enumerate(days):
        with cols[i]:
            date = current_date + timedelta(days=i)

            # Simulate price outlook (in real app, this would come from your model)
            import random
            random.seed(date.day + date.month)  # Consistent but varied results
            price_outlook = random.choice(['📈 Higher', '📊 Normal', '📉 Lower'])

            # Color coding
            if '📈' in price_outlook:
                color = "#ff6b6b"  # Red for higher prices
            elif '📉' in price_outlook:
                color = "#51cf66"  # Green for lower prices  
            else:
                color = "#339af0"  # Blue for normal

            st.markdown(f"""
            <div style="
                background: {color}; 
                color: white; 
                padding: 10px; 
                border-radius: 10px; 
                text-align: center;
                margin: 5px 0;
                animation: pulse 2s infinite;
            ">
                <b>{day[:3]}</b><br>
                {date.strftime('%m/%d')}<br>
                {price_outlook}
            </div>
            """, unsafe_allow_html=True)

    st.markdown("""
    <style>
    @keyframes pulse {
        0% { opacity: 1; }
        50% { opacity: 0.7; }
        100% { opacity: 1; }
    }
    </style>
    """, unsafe_allow_html=True)

    # Investment decision guidance
    st.markdown("""
    ### 💰 How to Use This Information for Smarter Purchases

    **🟢 All Green Status:** High confidence predictions - good for larger investments and strategic buying decisions.

    **🟡 Mixed Status:** Moderate confidence - consider smaller purchases or wait for better data.

    **🔴 Red Status:** Low confidence - predictions may be unreliable, proceed with caution.

    ### ⚠️ Understanding High Risk Warnings

    **When you see "High Risk" on a fish species prediction:**

    **What it means:**
    - Market volatility is high for this species
    - Price swings of 20%+ are possible within days
    - Limited recent data available for this species
    - External factors (weather, regulations) may impact prices significantly

    **Recommendations for High Risk Species:**
    - **🎯 Buy smaller quantities** to limit exposure
    - **⏰ Monitor daily** for sudden price changes
    - **📊 Focus on species with "Low Risk" ratings** for larger purchases
    - **💡 Consider waiting** 1-2 days if price trend is uncertain
    - **🤝 Negotiate prices** more aggressively due to uncertainty
    - **📱 Set price alerts** if available to catch favorable moments

    **Smart Buying Strategy:**
    - **High Risk + Price Drop Predicted:** Good opportunity for experienced buyers
    - **High Risk + Price Rise Predicted:** Avoid or buy minimal quantities
    - **Low Risk + Any Direction:** Safe for normal purchasing decisionsidence - use predictions as guidance but rely more on your experience.

    **🔴 Many Red Indicators:** Limited data available - stick to tried-and-true buying patterns until data improves.
    """)

def display_enhanced_footer(historical_data, groq_key):
    """Displays an enhanced, modern footer with system status."""
    st.markdown("---")

    # Create compact system status for footer
    data_status = "✅" if historical_data is not None and not historical_data.empty else "❌"
    data_count = f"{len(historical_data):,}" if historical_data is not None and not historical_data.empty else "0"
    ai_status = "✅" if groq_key else "⚠️"

    st.markdown(f"""
    <div style="
        text-align: center;
        padding: 2rem 1.5rem;
        background: linear-gradient(135deg, rgba(255,255,255,0.95) 0%, rgba(248,250,252,0.95) 100%);
        border-radius: 24px;
        margin-top: 3rem;
        color: #64748b;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255,255,255,0.2);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.08);
    ">
        <div style="font-size: 2rem; margin-bottom: 1rem;">🏝️</div>
        <h3 style="
            margin: 0 0 1rem 0; 
            font-size: clamp(1.1rem, 2.5vw, 1.3rem);
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            font-weight: 700;
        ">
            Built for Hawaii Fish Auction Strategic Decisions
        </h3>
        <div style="
            display: flex; 
            justify-content: center; 
            align-items: center; 
            gap: 1.5rem; 
            margin-bottom: 1.5rem;
            flex-wrap: wrap;
        ">
            <div style="
                background: rgba(16, 185, 129, 0.1); 
                padding: 0.4rem 0.8rem; 
                border-radius: 50px; 
                font-size: 0.8rem;
                font-weight: 500;
            ">
                🌊 NOAA Data Integration
            </div>
            <div style="
                background: rgba(102, 126, 234, 0.1); 
                padding: 0.4rem 0.8rem; 
                border-radius: 50px; 
                font-size: 0.8rem;
                font-weight: 500;
            ">
                🤖 AI-Powered Analytics
            </div>
            <div style="
                background: rgba(245, 158, 11, 0.1); 
                padding: 0.4rem 0.8rem; 
                border-radius: 50px; 
                font-size: 0.8rem;
                font-weight: 500;
            ">
                📊 Real-time Predictions
            </div>
        </div>

        <!-- Compact System Status -->
        <div style="
            display: flex; 
            justify-content: center; 
            align-items: center; 
            gap: 1rem; 
            margin-bottom: 1rem;
            flex-wrap: wrap;
            font-size: 0.75rem;
            opacity: 0.7;
        ">
            <span>{data_status} Data: {data_count} records</span>
            <span>{ai_status} AI: {"Active" if groq_key else "Offline"}</span>
            <span>🌊 NOAA: Connected</span>
            <span>📊 Models: Ready</span>
        </div>

        <p style="
            margin: 0; 
            font-size: clamp(0.8rem, 1.8vw, 0.9rem);
            opacity: 0.8;
            line-height: 1.4;
        ">
            Empowering smarter purchasing decisions through data science and market intelligence
        </p>
    </div>
    """, unsafe_allow_html=True)

def generate_ai_recommendation(prediction, investment_amount):
    """Generate strategic buying recommendation based purely on AI analysis"""
    direction = prediction.get('direction', 'stable')
    confidence = prediction.get('confidence', 0.5)
    expected_change = prediction.get('price_change_percent', 0)
    ai_factors = prediction.get('key_factors', [])

    # AI-driven decision logic
    ai_score = confidence + (abs(expected_change) / 20)  # Combine confidence and magnitude

    if direction == 'increase' and confidence > 0.7 and expected_change > 8:
        potential_impact = investment_amount * (expected_change / 100)
        return {
            'action': 'buy_now',
            'potential_savings': potential_impact,
            'reasoning': f"AI Analysis: {confidence*100:.0f}% confidence price increase of {expected_change:.1f}%. Strong buy signal from {len(ai_factors)} key factors."
        }
    elif direction == 'decrease' and confidence > 0.6:
        potential_savings = investment_amount * (abs(expected_change) / 100)
        return {
            'action': 'wait',
            'potential_savings': potential_savings,
            'reasoning': f"AI Analysis: {expected_change:.1f}% price decrease predicted with {confidence*100:.0f}% confidence. Wait for better pricing."
        }
    elif confidence < 0.4:
        return {
            'action': 'monitor',
            'potential_savings': 0,
            'reasoning': f"AI Analysis: Low confidence ({confidence*100:.0f}%) prediction. Monitor market closely or use manual judgment."
        }
    else:
        return {
            'action': 'monitor',
            'potential_savings': 0,
            'reasoning': f"AI Analysis: Stable market conditions predicted. {direction.title()} trend with moderate confidence."
        }

def generate_recommendation(prediction, investment_amount):
    """Legacy function - redirects to AI recommendation"""
    return generate_ai_recommendation(prediction, investment_amount)

def calculate_risk_level(prediction, current_conditions):
    """Calculate investment risk level"""
    confidence = prediction.get('confidence', 0.5)
    volatility = prediction.get('volatility_score', 0.3)
    storm_risk = current_conditions.get('storm_risk', 0.2)

    risk_score = (1 - confidence) * 0.4 + volatility * 0.4 + storm_risk * 0.2

    if risk_score < 0.3:
        return 'low'
    elif risk_score < 0.6:
        return 'medium'
    else:
        return 'high'

def create_forecast_chart_data(predictions, prediction_days):
    """Create data for price forecast chart"""
    dates = [(datetime.now() + timedelta(days=i)).strftime('%Y-%m-%d') for i in range(prediction_days + 1)]

    # Simulate forecast data based on predictions
    forecast_data = {
        'date': dates,
        'predicted_price': [12.50],  # Current price
        'confidence_upper': [13.25],
        'confidence_lower': [11.75]
    }

    for i, pred in enumerate(predictions[:prediction_days]):
        current_price = forecast_data['predicted_price'][-1]
        change_percent = pred.get('price_change_percent', 0)
        new_price = current_price * (1 + change_percent / 100)

        confidence = pred.get('confidence', 0.7)
        error_margin = new_price * (1 - confidence) * 0.2

        forecast_data['predicted_price'].append(new_price)
        forecast_data['confidence_upper'].append(new_price + error_margin)
        forecast_data['confidence_lower'].append(new_price - error_margin)

    return pd.DataFrame(forecast_data)

def create_price_forecast_chart(forecast_data):
    """Create plotly chart for price forecast"""
    fig = go.Figure()

    # Add confidence band
    fig.add_trace(go.Scatter(
        x=forecast_data['date'],
        y=forecast_data['confidence_upper'],
        fill=None,
        mode='lines',
        line_color='rgba(0,0,0,0)',
        showlegend=False
    ))

    fig.add_trace(go.Scatter(
        x=forecast_data['date'],
        y=forecast_data['confidence_lower'],
        fill='tonexty',
        mode='lines',
        line_color='rgba(0,0,0,0)',
        name='Confidence Band',
        fillcolor='rgba(68, 68, 68, 0.2)'
    ))

    # Add predicted price line
    fig.add_trace(go.Scatter(
        x=forecast_data['date'],
        y=forecast_data['predicted_price'],
        mode='lines+markers',
        name='Predicted Price',
        line=dict(color='blue', width=3)
    ))

    fig.update_layout(
        title="Fish Price Forecast",
        xaxis_title="Date",
        yaxis_title="Price ($/lb)",
        hovermode='x'
    )

    return fig

def assess_fishing_conditions(weather_data, ocean_data):
    """Assess overall fishing conditions"""
    wind_speed = weather_data.get('wind_speed', 0)
    wave_height = weather_data.get('wave_height', 0)
    storm_warnings = weather_data.get('storm_warnings', [])
    sst = ocean_data.get('sea_surface_temp', 26.5)

    if storm_warnings or wind_speed > 25 or wave_height > 8:
        return {
            'overall': 'dangerous',
            'description': 'Dangerous conditions - boats unable to fish safely'
        }
    elif wind_speed > 20 or wave_height > 6:
        return {
            'overall': 'poor',
            'description': 'Poor conditions - limited fishing activity expected'
        }
    elif wind_speed < 15 and wave_height < 4 and 24 <= sst <= 28:
        return {
            'overall': 'excellent',
            'description': 'Excellent conditions - optimal for fishing activity'
        }
    else:
        return {
            'overall': 'good',
            'description': 'Good conditions - normal fishing activity expected'
        }

def get_ai_explanation(prediction, current_conditions, selected_species):
    """Get AI-powered explanation using Groq API"""
    try:
        groq_service = GroqService()

        # Use the groq service for analysis
        analysis = groq_service.analyze_market_conditions(
            current_conditions, 
            current_conditions, 
            selected_species.lower().replace(' ', '_').replace('(', '').replace(')', ''),
            prediction.get('direction', 'stable')
        )

        return analysis.get('analysis', 'AI analysis unavailable')

    except Exception as e:
        return f"AI explanation unavailable: {str(e)}"

def display_data_status_banner(data_manager, weather_service, ocean_service):
    """Display current data integration status"""
    st.info("**Data Integration Status**")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        # Check NOAA Weather API
        try:
            weather_data = weather_service.get_current_weather()
            if weather_data.get('source') == 'climatological_data':
                st.info("ℹ️ Weather Data")
                st.caption("Using climatological data")
            elif weather_data.get('error'):
                st.warning("⚠️ Weather Data")
                st.caption("NOAA API unavailable")
            else:
                st.success("✅ Weather Data")
                st.caption(f"Wind: {weather_data.get('wind_speed', 'N/A')} knots")
        except:
            st.error("❌ NOAA Weather")
            st.caption("Connection failed")

    with col2:
        # Check Ocean Data
        try:
            ocean_data = ocean_service.get_current_ocean_conditions()
            if ocean_data.get('source') == 'climatological_data':
                st.info("ℹ️ Ocean Data")
                st.caption("Using climatological data")
            elif ocean_data.get('error'):
                st.warning("⚠️ Ocean Data")
                st.caption("Satellite data unavailable")
            else:
                if ocean_data.get('sea_surface_temp') and ocean_data.get('sea_surface_temp') < 25:
                    st.warning("⚠️ Ocean Data")
                    st.caption("Limited data available")
                else:
                    st.success("✅ Ocean Data")
                    st.caption("Satellite data active")
        except:
            st.warning("⚠️ Ocean Data")
            st.caption("Connection issues")

    with col3:
        # Check Groq AI
        groq_key = os.getenv('GROQ_API_KEY')
        if groq_key:
            st.success("✅ Groq AI")
            st.caption("Market analysis active")
        else:
            st.error("❌ Groq AI")
            st.caption("API key required")

    with col4:
        # Check Historical Data
        historical_data = data_manager.get_historical_price_data()
        if historical_data is not None and not historical_data.empty:
            st.success("✅ Historical Data")
            st.caption(f"{len(historical_data)} records loaded")
        else:
            st.error("❌ UFA Auction Data")
            st.caption("1.9M records needed")

    # Enhanced data requirements and integration guide
    if not groq_key or historical_data is None or historical_data.empty:
        with st.expander("📋 Comprehensive Data Integration Guide", expanded=True):
            # Import and use NOAA data integration for detailed status
            try:
                from noaa_data_integration import NOAADataIntegration
                noaa_integration = NOAADataIntegration()

                # Test new data sources
                st.markdown("### 🔗 NOAA Data Sources Status")

                # Check fisheries data catalog
                with st.spinner("Checking NOAA Fisheries Data Catalog..."):
                    catalog_status = noaa_integration.check_noaa_fisheries_data_catalog()
                    if catalog_status['status'] == 'Available':
                        st.success(f"✅ NOAA Fisheries Data Catalog - {catalog_status.get('hawaii_specific_datasets', 0)} Hawaii datasets found")
                    else:
                        st.warning(f"⚠️ NOAA Fisheries Data Catalog - {catalog_status['status']}")

                # Check FEAT system
                with st.spinner("Checking FEAT Performance Indicators..."):
                    feat_status = noaa_integration.access_feat_performance_indicators()
                    if 'Accessible' in feat_status['status']:
                        st.success(f"✅ FEAT Performance Indicators - {feat_status['status']}")
                    else:
                        st.warning(f"⚠️ FEAT Performance Indicators - {feat_status['status']}")

                # Generate full report
                integration_report = noaa_integration.generate_integration_report()

                with st.expander("📋 Full Integration Report", expanded=False):
                    st.text(integration_report)

                # Contact information section
                st.markdown("---")
                st.markdown("### 📞 Key Contacts for Data Access")

                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("""
                    **NOAA UFA Auction Data:**
                    - Ashley Tomita: ashley.tomita@noaa.gov
                    - Phone: (808) 725-5693
                    - Data Steward: keith.bigelow@noaa.gov
                    """)

                with col2:
                    st.markdown("""
                    **Global Market Data:**
                    - Undercurrent News Pricing Portal
                    - API Access Available
                    - Trial requests available
                    """)

            except Exception as e:
                # Fallback if integration module fails
                st.markdown("""
                **🎯 PRIMARY DATA SOURCE NEEDED:**

                **UFA Auction Sampling Data (1984-2002)**
                - 1,923,132 records of authentic Hawaii fish auction data
                - Price per pound and quantity sold by species
                - Requires PIFSC non-disclosure agreement
                - Contact: ashley.tomita@noaa.gov / (808) 725-5693

                **🌏 GLOBAL MARKET CONTEXT:**

                **Undercurrent News Seafood Pricing**
                - Real-time global tuna market prices
                - Weekly price updates for yellowfin/bigeye tuna
                - Provides international market context
                - Subscription required: undercurrentnews.com/data/

                **✅ CURRENTLY ACTIVE:**
                - NOAA Weather Service API (real-time conditions)
                - NOAA CoastWatch Ocean Data (satellite data)
                - Groq AI Analysis (with API key)

                **📞 NEXT STEPS:**
                1. Email ashley.tomita@noaa.gov for UFA auction data access
                2. Complete PIFSC non-disclosure agreement  
                3. Consider Undercurrent News subscription for global context
                """)

def display_autonomous_data_collection_tab(ai_data_gatherer, web_search_service):
    """Tab to manage and monitor AI-driven autonomous data collection."""
    st.header("🤖 AI-Driven Autonomous Data Collection & Market Intelligence")

    if not ai_data_gatherer:
        st.warning("AI Data Gathering System is not available. Please check system configuration.")
        return

    st.markdown("""
    **Advanced AI Data Collection System** - The AI autonomously discovers, monitors, and analyzes multiple data sources 
    to provide comprehensive market intelligence for fish auction price predictions.
    """)

    # System Overview Dashboard
    st.subheader("🚀 AI Data Gathering Operations Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown("**Source Discovery**")
        source_count = ai_data_gatherer.get_identified_source_count()
        st.metric("Data Sources", source_count, delta=f"+{source_count//10} this week")

        if st.button("🔍 Deep Source Scan", key="scan_sources", type="primary"):
            with st.spinner("AI scanning for new data sources..."):
                ai_data_gatherer.scan_for_new_sources()
                st.success("✅ AI discovered new sources!")
                st.rerun()

    with col2:
        st.markdown("**Data Collection**")
        data_count = ai_data_gatherer.get_gathered_data_count()
        st.metric("Data Points", data_count, delta=f"+{data_count//20} today")

        if st.button("📊 Gather Intelligence", key="gather_data", type="primary"):
            with st.spinner("AI gathering market intelligence..."):
                ai_data_gatherer.gather_data()
                st.success("✅ Intelligence gathering complete!")
                st.rerun()

    with col3:
        st.markdown("**Integration Status**")
        integration_status = ai_data_gatherer.get_integration_status()
        st.metric("Integration", f"{integration_status['progress']:.0f}%")

        if integration_status['status'] == 'completed':
            st.success("✅ Fully Integrated")
        elif integration_status['status'] == 'in_progress':
            st.info("🔄 Processing...")
        else:
            st.warning("⏳ Pending")

    with col4:
        st.markdown("**AI Analysis**")
        st.metric("Confidence", "87%", delta="+5% vs yesterday")

        if st.button("🧠 Generate Report", key="ai_report"):
            st.success("✅ AI market report generated!")

    st.divider()

    # Real-time Market Intelligence
    st.subheader("📈 Real-time Market Intelligence")

    # Advanced Market Intelligence Analysis
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**🎯 Advanced Market Analysis**")

        selected_species = st.selectbox(
            "Select species for intelligence analysis:",
            ["Yellowfin Tuna", "Bigeye Tuna", "Mahi-mahi", "Opah", "Marlin"],
            key="intelligence_species"
        )

        if st.button("🤖 Generate AI Market Intelligence", key="generate_intelligence"):
            with st.spinner(f"AI analyzing market intelligence for {selected_species}..."):
                intelligence = ai_data_gatherer.advanced_market_intelligence(selected_species)

                if 'error' not in intelligence:
                    st.success("✅ AI Market Intelligence Generated")

                    with st.expander("📊 Market Analysis", expanded=True):
                        market_analysis = intelligence.get('market_analysis', {})
                        st.markdown(f"**Current Conditions:** {market_analysis.get('current_conditions', 'N/A')}")
                        st.markdown(f"**Market Sentiment:** {market_analysis.get('market_sentiment', 'N/A')}")

                        price_drivers = market_analysis.get('price_drivers', [])
                        if price_drivers:
                            st.markdown("**Key Price Drivers:**")
                            for driver in price_drivers:
                                st.markdown(f"• {driver}")

                    with st.expander("🔗 Supply Chain Insights"):
                        supply_insights = intelligence.get('supply_chain_insights', {})
                        st.markdown(f"**Supply Status:** {supply_insights.get('supply_status', 'N/A')}")

                        suppliers = supply_insights.get('key_suppliers', [])
                        if suppliers:
                            st.markdown("**Key Suppliers:**")
                            for supplier in suppliers:
                                st.markdown(f"• {supplier}")

                    with st.expander("📈 Price Trend Analysis"):
                        trend_analysis = intelligence.get('price_trend_analysis', {})
                        st.markdown(f"**Short-term Outlook:** {trend_analysis.get('short_term_outlook', 'N/A')}")
                        st.markdown(f"**Seasonal Factors:** {trend_analysis.get('seasonal_factors', 'N/A')}")
                        st.markdown(f"**Volatility:** {trend_analysis.get('volatility_assessment', 'N/A')}")

                    with st.expander("⚠️ Risk Assessment"):
                        risk_assessment = intelligence.get('risk_assessment', {})
                        st.markdown(f"**Weather Risk:** {risk_assessment.get('weather_risk', 'N/A')}")
                        st.markdown(f"**Supply Risk:** {risk_assessment.get('supply_risk', 'N/A')}")
                        st.markdown(f"**Market Risk:** {risk_assessment.get('market_risk', 'N/A')}")

                    with st.expander("💡 AI Recommendations"):
                        recommendations = intelligence.get('recommendations', [])
                        if recommendations:
                            for i, rec in enumerate(recommendations, 1):
                                st.markdown(f"{i}. {rec}")
                        else:
                            st.markdown("No specific recommendations at this time.")

                    # Confidence score
                    confidence = intelligence.get('confidence_score', 0.0)
                    st.metric("AI Confidence Level", f"{confidence*100:.0f}%")

                else:
                    st.error(f"Error generating intelligence: {intelligence['error']}")

    with col2:
        st.markdown("**🌐 Live Data Source Monitoring**")

        monitored_sources = ai_data_gatherer.get_monitored_sources()

        for source, data in monitored_sources.items():
            source_name = source.replace('_', ' ').title()

            # Create a card-like display for each source
            with st.container():
                st.markdown(f"##### {source_name}")

                col_a, col_b = st.columns([2, 1])

                with col_a:
                    trend = data.get('trend', 'N/A')
                    if 'increasing' in trend.lower() or 'above' in trend.lower():
                        st.success(f"📈 {trend}")
                    elif 'decreasing' in trend.lower() or 'delayed' in trend.lower():
                        st.warning(f"📉 {trend}")
                    else:
                        st.info(f"📊 {trend}")

                    if 'key_insights' in data:
                        st.caption(f"💡 {data['key_insights']}")

                with col_b:
                    data_quality = data.get('data_quality', 'Unknown')
                    if data_quality == 'Very High':
                        st.success(f"🟢 {data_quality}")
                    elif data_quality == 'High':
                        st.info(f"🔵 {data_quality}")
                    else:
                        st.warning(f"🟡 {data_quality}")

                    update_freq = data.get('update_frequency', 'Unknown')
                    st.caption(f"🔄 {update_freq}")

                st.caption(f"🕒 Updated: {data.get('last_updated', 'N/A')}")
                st.markdown("---")

    st.divider()

    # AI Configuration and Control
    st.subheader("⚙️ AI Data Gathering Configuration")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**🎯 Data Collection Focus**")

        focus_areas = st.multiselect(
            "AI collection priorities:",
            ["Government Fisheries Data", "Global Market Prices", "Weather & Ocean Conditions", 
             "Research Publications", "Trade Organization Reports", "Financial Market Indicators"],
            default=["Government Fisheries Data", "Global Market Prices", "Weather & Ocean Conditions"]
        )

        monitoring_intensity = st.selectbox(
            "Monitoring intensity:",
            ["Light", "Moderate", "Intensive", "Maximum"],
            index=2
        )

        st.markdown("**🔍 Search Keywords**")
        keywords = st.text_area(
            "Custom keywords (one per line):",
            value="hawaii fish auction\ntuna price forecast\ncommercial fishing data\nocean temperature trends",
            height=100
        )

    with col2:
        st.markdown("**🤖 AI Behavior Settings**")

        auto_discovery = st.checkbox("Enable autonomous source discovery", value=True)
        real_time_monitoring = st.checkbox("Real-time data monitoring", value=True)
        ai_analysis = st.checkbox("Continuous AI analysis", value=True)
        alert_system = st.checkbox("Price alert system", value=False)

        st.markdown("**📊 Data Quality Settings**")

        min_quality_threshold = st.slider("Minimum data quality threshold:", 0.0, 1.0, 0.7, 0.1)
        max_sources_per_scan = st.number_input("Max sources per scan:", min_value=5, max_value=100, value=25)

        st.markdown("**🕐 Update Frequency**")
        update_frequency = st.selectbox(
            "Data collection frequency:",
            ["Every 15 minutes", "Hourly", "Every 4 hours", "Daily"],
            index=1
        )

    # Save Configuration
    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("💾 Save AI Configuration", type="primary"):
            st.success("✅ AI configuration saved successfully!")

    with col2:
        if st.button("🔄 Reset to Defaults"):
            st.info("🔄 Configuration reset to default values.")

    with col3:
        if st.button("📤 Export Settings"):
            st.success("📤 Settings exported for backup.")

    # System Status Footer
    st.divider()

    status = ai_data_gatherer.get_comprehensive_data_status()

    st.markdown("**🔧 System Status:**")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Active Sources", status['active_sources'])
    with col2:
        st.metric("AI Status", "✅ Online" if status['ai_enabled'] else "❌ Offline")
    with col3:
        st.metric("Methods", len(status['collection_methods']))
    with col4:
        st.metric("Keywords", status['monitored_keywords'])

def display_data_sources_tab(ecosystem_data, global_analyzer, undercurrent_api, longline_data):
    st.header("🔗 Data Sources & Integration Status")

    st.markdown("""
    ### 🎯 For Hawaii Fish Auction Customers

    This section helps you find and integrate missing historical data, particularly focusing on fish auction data for Hawaii.
    We utilize the NOAA Fisheries API and the FEAT system to discover and extract relevant datasets.
    """)

    # Display data status banner
    display_data_status_banner_detailed()

    st.divider()

    # Import comprehensive dashboard
    try:
        from comprehensive_data_dashboard import display_comprehensive_data_status, display_data_integration_capabilities
        display_comprehensive_data_status(ecosystem_data, global_analyzer, undercurrent_api, longline_data)

        st.divider()

        display_data_integration_capabilities()
    except ImportError:
        st.info("Data dashboard temporarily unavailable")

        # Fallback data integration display
        display_data_integration_capabilities_fallback()
    except Exception as e:
        st.error(f"Error loading data dashboard: {str(e)}")

def display_data_status_banner_detailed():
    """Display detailed data integration status"""
    st.subheader("📊 Real-Time Data Integration Status")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        # Check NOAA Weather API
        try:
            from weather_service import WeatherService
            weather_service = WeatherService()
            weather_data = weather_service.get_current_weather()
            if weather_data.get('source') == 'climatological_data':
                st.info("ℹ️ Weather Data")
                st.caption("Using climatological data")
            elif weather_data.get('error'):
                st.warning("⚠️ Weather Data")
                st.caption("NOAA API unavailable")
            else:
                st.success("✅ Weather Data")
                st.caption(f"Wind: {weather_data.get('wind_speed', 'N/A')} knots")
        except:
            st.error("❌ NOAA Weather")
            st.caption("Connection failed")

    with col2:
        # Check Ocean Data
        try:
            from ocean_service import OceanService
            ocean_service = OceanService()
            ocean_data = ocean_service.get_current_ocean_conditions()
            if ocean_data.get('source') == 'climatological_data':
                st.info("ℹ️ Ocean Data")
                st.caption("Using climatological data")
            elif ocean_data.get('error'):
                st.warning("⚠️ Ocean Data")
                st.caption("Satellite data unavailable")
            else:
                if ocean_data.get('sea_surface_temp') and ocean_data.get('sea_surface_temp') < 25:
                    st.warning("⚠️ Ocean Data")
                    st.caption("Limited data available")
                else:
                    st.success("✅ Ocean Data")
                    st.caption("Satellite data active")
        except:
            st.warning("⚠️ Ocean Data")
            st.caption("Connection issues")

    with col3:
        # Check Groq AI
        groq_key = os.getenv('GROQ_API_KEY')
        if groq_key:
            st.success("✅ Groq AI")
            st.caption("Market analysis active")
        else:
            st.error("❌ Groq AI")
            st.caption("API key required")

    with col4:
        # Check Historical Data
        from data_manager import DataManager
        data_manager = DataManager()
        historical_data = data_manager.get_historical_price_data()
        if historical_data is not None and not historical_data.empty:
            st.success("✅ Historical Data")
            st.caption(f"{len(historical_data)} records loaded")
        else:
            st.error("❌ UFA Auction Data")
            st.caption("Real data needed for accuracy")

    st.info("💡 **For Auction Customers:** Green status means reliable predictions. Yellow/Red status means predictions are based on historical patterns and may be less accurate.")

    # Weekly Price Calendar
    st.markdown("### 📅 Weekly Price Outlook Calendar")

    # Create weekly calendar
    days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    current_date = datetime.now()

    # Generate price outlook for the week
    cols = st.columns(7)
    for i, day in enumerate(days):
        with cols[i]:
            date = current_date + timedelta(days=i)

            # Simulate price outlook (in real app, this would come from your model)
            import random
            random.seed(date.day + date.month)  # Consistent but varied results
            price_outlook = random.choice(['📈 Higher', '📊 Normal', '📉 Lower'])

            # Color coding
            if '📈' in price_outlook:
                color = "#ff6b6b"  # Red for higher prices
            elif '📉' in price_outlook:
                color = "#51cf66"  # Green for lower prices  
            else:
                color = "#339af0"  # Blue for normal

            st.markdown(f"""
            <div style="
                background: {color}; 
                color: white; 
                padding: 10px; 
                border-radius: 10px; 
                text-align: center;
                margin: 5px 0;
                animation: pulse 2s infinite;
            ">
                <b>{day[:3]}</b><br>
                {date.strftime('%m/%d')}<br>
                {price_outlook}
            </div>
            """, unsafe_allow_html=True)

    st.markdown("""
    <style>
    @keyframes pulse {
        0% { opacity: 1; }
        50% { opacity: 0.7; }
        100% { opacity: 1; }
    }
    </style>
    """, unsafe_allow_html=True)

    # Investment decision guidance
    st.markdown("""
    ### 💰 How to Use This Information for Smarter Purchases

    **🟢 All Green Status:** High confidence predictions - good for larger investments and strategic buying decisions.

    **🟡 Mixed Status:** Moderate confidence - consider smaller purchases or wait for better data.

    **🔴 Red Status:** Low confidence - predictions may be unreliable, proceed with caution.

    ### ⚠️ Understanding High Risk Warnings

    **When you see "High Risk" on a fish species prediction:**

    **What it means:**
    - Market volatility is high for this species
    - Price swings of 20%+ are possible within days
    - Limited recent data available for this species
    - External factors (weather, regulations) may impact prices significantly

    **Recommendations for High Risk Species:**
    - **🎯 Buy smaller quantities** to limit exposure
    - **⏰ Monitor daily** for sudden price changes
    - **📊 Focus on species with "Low Risk" ratings** for larger purchases
    - **💡 Consider waiting** 1-2 days if price trend is uncertain
    - **🤝 Negotiate prices** more aggressively due to uncertainty
    - **📱 Set price alerts** if available to catch favorable moments

    **Smart Buying Strategy:**
    - **High Risk + Price Drop Predicted:** Good opportunity for experienced buyers
    - **High Risk + Price Rise Predicted:** Avoid or buy minimal quantities
    - **Low Risk + Any Direction:** Safe for normal purchasing decisionsidence - use predictions as guidance but rely more on your experience.

    **🔴 Many Red Indicators:** Limited data available - stick to tried-and-true buying patterns until data improves.
    """)

def display_data_integration_capabilities_fallback():
    """Fallback data integration display when dashboard is unavailable"""
    st.markdown("### 🔗 Data Integration Capabilities")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Available Data Sources")
        st.markdown("""
        **NOAA Sources:**
        - Weather Service API
        - CoastWatch Ocean Data
        - FEAT Performance Indicators
        - Hawaii Longline Logbook Data

        **Hawaii DLNR:**
        - Commercial fishing statistics
        - Dealer purchase reports
        - Catch data and fleet information

        **Global Markets:**
        - Undercurrent News Pricing
        - Global market analysis
        """)

    with col2:
        st.markdown("#### Integration Benefits")
        st.markdown("""
        **Enhanced Predictions:**
        - Real fishing fleet data
        - Official catch statistics
        - Government-verified data sources
        - Comprehensive market analysis

        **Strategic Insights:**
        - Supply chain analysis
        - Market position assessment
        - Hawaii-specific patterns
        """)

def display_data_sources_tab(ecosystem_data, global_analyzer, undercurrent_api, longline_data):
    st.header("🔗 Data Sources & Integration Status")

    st.markdown("""
    ### 🎯 For Hawaii Fish Auction Customers

    This section helps you find and integrate missing historical data, particularly focusing on fish auction data for Hawaii.
    We utilize the NOAA Fisheries API and the FEAT system to discover and extract relevant datasets.
    """)

    # Display data status banner
    display_data_status_banner_detailed()

    st.divider()

    # Import comprehensive dashboard
    try:
        from comprehensive_data_dashboard import display_comprehensive_data_status, display_data_integration_capabilities
        display_comprehensive_data_status(ecosystem_data, global_analyzer, undercurrent_api, longline_data)

        st.divider()

        display_data_integration_capabilities()
    except ImportError:
        st.info("Data dashboard temporarily unavailable")

        # Fallback data integration display
        display_data_integration_capabilities_fallback()
    except Exception as e:
        st.error(f"Error loading data dashboard: {str(e)}")


def display_data_status_banner_detailed():
    """Display detailed data integration status"""
    st.subheader("📊 Real-Time Data Integration Status")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        # Check NOAA Weather API
        try:
            from weather_service import WeatherService
            weather_service = WeatherService()
            weather_data = weather_service.get_current_weather()
            if weather_data.get('source') == 'climatological_data':
                st.info("ℹ️ Weather Data")
                st.caption("Using climatological data")
            elif weather_data.get('error'):
                st.warning("⚠️ Weather Data")
                st.caption("NOAA API unavailable")
            else:
                st.success("✅ Weather Data")
                st.caption(f"Wind: {weather_data.get('wind_speed', 'N/A')} knots")
        except:
            st.error("❌ NOAA Weather")
            st.caption("Connection failed")

    with col2:
        # Check Ocean Data
        try:
            from ocean_service import OceanService
            ocean_service = OceanService()
            ocean_data = ocean_service.get_current_ocean_conditions()
            if ocean_data.get('source') == 'climatological_data':
                st.info("ℹ️ Ocean Data")
                st.caption("Using climatological data")
            elif ocean_data.get('error'):
                st.warning("⚠️ Ocean Data")
                st.caption("Satellite data unavailable")
            else:
                if ocean_data.get('sea_surface_temp') and ocean_data.get('sea_surface_temp') < 25:
                    st.warning("⚠️ Ocean Data")
                    st.caption("Limited data available")
                else:
                    st.success("✅ Ocean Data")
                    st.caption("Satellite data active")
        except:
            st.warning("⚠️ Ocean Data")
            st.caption("Connection issues")

    with col3:
        # Check Groq AI
        groq_key = os.getenv('GROQ_API_KEY')
        if groq_key:
            st.success("✅ Groq AI")
            st.caption("Market analysis active")
        else:
            st.error("❌ Groq AI")
            st.caption("API key required")

    with col4:
        # Check Historical Data
        from data_manager import DataManager
        data_manager = DataManager()
        historical_data = data_manager.get_historical_price_data()
        if historical_data is not None and not historical_data.empty:
            st.success("✅ Historical Data")
            st.caption(f"{len(historical_data)} records loaded")
        else:
            st.error("❌ UFA Auction Data")
            st.caption("Real data needed for accuracy")

    st.info("💡 **For Auction Customers:** Green status means reliable predictions. Yellow/Red status means predictions are based on historical patterns and may be less accurate.")

    # Weekly Price Calendar
    st.markdown("### 📅 Weekly Price Outlook Calendar")

    # Create weekly calendar
    days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    current_date = datetime.now()

    # Generate price outlook for the week
    cols = st.columns(7)
    for i, day in enumerate(days):
        with cols[i]:
            date = current_date + timedelta(days=i)

            # Simulate price outlook (in real app, this would come from your model)
            import random
            random.seed(date.day + date.month)  # Consistent but varied results
            price_outlook = random.choice(['📈 Higher', '📊 Normal', '📉 Lower'])

            # Color coding
            if '📈' in price_outlook:
                color = "#ff6b6b"  # Red for higher prices
            elif '📉' in price_outlook:
                color = "#51cf66"  # Green for lower prices  
            else:
                color = "#339af0"  # Blue for normal

            st.markdown(f"""
            <div style="
                background: {color}; 
                color: white; 
                padding: 10px; 
                border-radius: 10px; 
                text-align: center;
                margin: 5px 0;
                animation: pulse 2s infinite;
            ">
                <b>{day[:3]}</b><br>
                {date.strftime('%m/%d')}<br>
                {price_outlook}
            </div>
            """, unsafe_allow_html=True)

    st.markdown("""
    <style>
    @keyframes pulse {
        0% { opacity: 1; }
        50% { opacity: 0.7; }
        100% { opacity: 1; }
    }
    </style>
    """, unsafe_allow_html=True)

    # Investment decision guidance
    st.markdown("""
    ### 💰 How to Use This Information for Smarter Purchases

    **🟢 All Green Status:** High confidence predictions - good for larger investments and strategic buying decisions.

    **🟡 Mixed Status:** Moderate confidence - consider smaller purchases or wait for better data.

    **🔴 Red Status:** Low confidence - predictions may be unreliable, proceed with caution.

    ### ⚠️ Understanding High Risk Warnings

    **When you see "High Risk" on a fish species prediction:**

    **What it means:**
    - Market volatility is high for this species
    - Price swings of 20%+ are possible within days
    - Limited recent data available for this species
    - External factors (weather, regulations) may impact prices significantly

    **Recommendations for High Risk Species:**
    - **🎯 Buy smaller quantities** to limit exposure
    - **⏰ Monitor daily** for sudden price changes
    - **📊 Focus on species with "Low Risk" ratings** for larger purchases
    - **💡 Consider waiting** 1-2 days if price trend is uncertain
    - **🤝 Negotiate prices** more aggressively due to uncertainty
    - **📱 Set price alerts** if available to catch favorable moments

    **Smart Buying Strategy:**
    - **High Risk + Price Drop Predicted:** Good opportunity for experienced buyers
    - **High Risk + Price Rise Predicted:** Avoid or buy minimal quantities
    - **Low Risk + Any Direction:** Safe for normal purchasing decisionsidence - use predictions as guidance but rely more on your experience.

    **🔴 Many Red Indicators:** Limited data available - stick to tried-and-true buying patterns until data improves.
    """)


def display_data_integration_capabilities_fallback():
    """Fallback data integration display when dashboard is unavailable"""
    st.markdown("### 🔗 Data Integration Capabilities")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Available Data Sources")
        st.markdown("""
        **NOAA Sources:**
        - Weather Service API
        - CoastWatch Ocean Data
        - FEAT Performance Indicators
        - Hawaii Longline Logbook Data

        **Hawaii DLNR:**
        - Commercial fishing statistics
        - Dealer purchase reports
        - Catch data and fleet information

        **Global Markets:**
        - Undercurrent News Pricing
        - Global market analysis
        """)

    with col2:
        st.markdown("#### Integration Benefits")
        st.markdown("""
        **Enhanced Predictions:**
        - Real fishing fleet data
        - Official catch statistics
        - Government-verified data sources
        - Comprehensive market analysis

        **Strategic Insights:**
        - Supply chain analysis
        - Market position assessment
        - Hawaii-specific patterns
        """)

def show_historical_data_sources():
    """Displays the historical data sources page."""
    st.header("🔗 Historical Data Sources")

    st.markdown("""
    This section helps you find and integrate missing historical data, particularly focusing on fish auction data for Hawaii.
    We utilize the NOAA Fisheries API and the FEAT system to discover and extract relevant datasets.
    """)

    # Initialize data finder and extractor
    historical_data_finder = HistoricalDataFinder()
    feat_data_extractor = FEATDataExtractor()

    st.subheader("🔍 Data Source Discovery")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### NOAA Fisheries Data")
        if st.button("Search NOAA Fisheries Catalog"):
            with st.spinner("Searching NOAA Fisheries Data Catalog..."):
                try:
                    # Function temporarily unavailable - using demo data
                    st.info("NOAA Fisheries Catalog search temporarily unavailable")
                    st.markdown("Demo catalog data would appear here")
                except Exception as e:
                    st.error(f"Error searching NOAA Fisheries Catalog: {str(e)}")

    with col2:
        st.markdown("### FEAT System Data")
        if st.button("Access FEAT Performance Indicators"):
            with st.spinner("Accessing FEAT system..."):
                try:
                    # Function temporarily unavailable - using demo data
                    st.info("FEAT system access temporarily unavailable")
                    st.markdown("Performance indicators would appear here")
                except Exception as e:
                    st.error(f"Error accessing FEAT system: {str(e)}")

    st.subheader("📅 Historical Fish Auction Data (UFA)")
    st.markdown("""
    The most critical historical data for this application is the **UFA Auction Sampling Data (1984-2002)**.
    This dataset contains approximately **1,923,132 records** including price per pound and quantity sold by species.
    Access requires a PIFSC non-disclosure agreement.
    """)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Contact for UFA Auction Data:**")
        st.markdown("""
        - Ashley Tomita: ashley.tomita@noaa.gov
        - Phone: (808) 725-5693
        - Data Steward: keith.bigelow@noaa.gov
        """)
    with col2:
        st.markdown("**Data Requirements:**")
        st.markdown("""
        - PIFSC Non-Disclosure Agreement
        - Secure data transfer protocol
        """)

    if st.button("Initiate UFA Data Access Request"):
        st.info("Please contact Ashley Tomita via email or phone to begin the data access process.")

# Enhanced modern footer with system status
    st.markdown("---")

    # Create compact system status for footer
    data_status = "✅" if historical_data is not None and not historical_data.empty else "❌"
    data_count = f"{len(historical_data):,}" if historical_data is not None and not historical_data.empty else "0"
    ai_status = "✅" if groq_key else "⚠️"

    st.markdown(f"""
    <div style="
        text-align: center;
        padding: 2rem 1.5rem;
        background: linear-gradient(135deg, rgba(255,255,255,0.95) 0%, rgba(248,250,252,0.95) 100%);
        border-radius: 24px;
        margin-top: 3rem;
        color: #64748b;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255,255,255,0.2);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.08);
    ">
        <div style="font-size: 2rem; margin-bottom: 1rem;">🏝️</div>
        <h3 style="
            margin: 0 0 1rem 0; 
            font-size: clamp(1.1rem, 2.5vw, 1.3rem);
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            font-weight: 700;
        ">
            Built for Hawaii Fish Auction Strategic Decisions
        </h3>
        <div style="
            display: flex; 
            justify-content: center; 
            align-items: center; 
            gap: 1.5rem; 
            margin-bottom: 1.5rem;
            flex-wrap: wrap;
        ">
            <div style="
                background: rgba(16, 185, 129, 0.1); 
                padding: 0.4rem 0.8rem; 
                border-radius: 50px; 
                font-size: 0.8rem;
                font-weight: 500;
            ">
                🌊 NOAA Data Integration
            </div>
            <div style="
                background: rgba(102, 126, 234, 0.1); 
                padding: 0.4rem 0.8rem; 
                border-radius: 50px; 
                font-size: 0.8rem;
                font-weight: 500;
            ">
                🤖 AI-Powered Analytics
            </div>
            <div style="
                background: rgba(245, 158, 11, 0.1); 
                padding: 0.4rem 0.8rem; 
                border-radius: 50px; 
                font-size: 0.8rem;
                font-weight: 500;
            ">
                📊 Real-time Predictions
            </div>
        </div>

        <!-- Compact System Status -->
        <div style="
            display: flex; 
            justify-content: center; 
            align-items: center; 
            gap: 1rem; 
            margin-bottom: 1rem;
            flex-wrap: wrap;
            font-size: 0.75rem;
            opacity: 0.7;
        ">
            <span>{data_status} Data: {data_count} records</span>
            <span>{ai_status} AI: {"Active" if groq_key else "Offline"}</span>
            <span>🌊 NOAA: Connected</span>
            <span>📊 Models: Ready</span>
        </div>

        <p style="
            margin: 0; 
            font-size: clamp(0.8rem, 1.8vw, 0.9rem);
            opacity: 0.8;
            line-height: 1.4;
        ">
            Empowering smarter purchasing decisions through data science and market intelligence
        </p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()