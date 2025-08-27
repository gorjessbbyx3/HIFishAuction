import requests
import json
from datetime import datetime
from typing import Dict, List, Optional
import os

class RealWebSearchService:
    """Real web search service for market intelligence gathering"""

    def __init__(self):
        # Use environment variables for API keys
        self.google_api_key = os.getenv('GOOGLE_SEARCH_API_KEY')
        self.google_search_engine_id = os.getenv('GOOGLE_SEARCH_ENGINE_ID')
        self.enabled = bool(self.google_api_key and self.google_search_engine_id)
        
        if not self.enabled:
            print("Web search service: No API keys found, using manual data sources")
        else:
            print("Web search service: Initialized with Google Custom Search API")

    def search_market_data(self, query: str, species: str = None) -> Dict:
        """Search for real market data using Google Custom Search"""
        if not self.enabled:
            return self._search_manual_sources(query, species)
        
        try:
            # Enhance query with market-specific terms
            enhanced_query = f"{query} fish market price {species or ''} Hawaii auction"
            
            params = {
                'key': self.google_api_key,
                'cx': self.google_search_engine_id,
                'q': enhanced_query,
                'num': 10,
                'dateRestrict': 'm1'  # Last month
            }
            
            response = requests.get(
                'https://www.googleapis.com/customsearch/v1',
                params=params,
                timeout=10
            )
            
            if response.status_code == 200:
                data = response.json()
                
                results = []
                for item in data.get('items', []):
                    results.append({
                        'title': item.get('title', ''),
                        'link': item.get('link', ''),
                        'snippet': item.get('snippet', ''),
                        'source': 'google_search'
                    })
                
                return {
                    'results': results,
                    'status': 'success',
                    'query': enhanced_query,
                    'total_results': len(results)
                }
            
            return {'results': [], 'status': f'API error: {response.status_code}'}
            
        except Exception as e:
            print(f"Error in market data search: {str(e)}")
            return self._search_manual_sources(query, species)

    def get_global_price_trends(self, species: str) -> Dict:
        """Get global price trends from reliable sources"""
        try:
            # Use known reliable sources for fish market data
            sources = [
                f"site:undercurrentnews.com {species} price",
                f"site:selinawamucii.com {species} market",
                f"site:fishsitecom {species} price trend",
                f"site:globalsalmoninitiative.org {species}"
            ]
            
            all_results = []
            for source_query in sources:
                try:
                    results = self.search_market_data(source_query, species)
                    if results.get('results'):
                        all_results.extend(results['results'][:3])  # Top 3 from each source
                except:
                    continue
            
            return {
                'trends': all_results,
                'status': 'success' if all_results else 'limited_data',
                'species': species,
                'sources_checked': len(sources)
            }
            
        except Exception as e:
            return {
                'trends': [],
                'status': f'error: {str(e)}',
                'species': species
            }

    def search_fishing_reports(self, region: str = 'Hawaii') -> Dict:
        """Search for fishing reports from reliable sources"""
        try:
            # Hawaii-specific fishing report sources
            hawaii_sources = [
                "site:dlnr.hawaii.gov fishing report",
                "site:hawaii-fishing.com report",
                "site:sportfishingmag.com hawaii",
                "hawaii fishing conditions report"
            ]
            
            all_reports = []
            for source_query in hawaii_sources:
                try:
                    results = self.search_market_data(source_query)
                    if results.get('results'):
                        all_reports.extend(results['results'][:2])
                except:
                    continue
            
            return {
                'reports': all_reports,
                'status': 'success' if all_reports else 'limited_data',
                'region': region,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            return {
                'reports': [],
                'status': f'error: {str(e)}',
                'region': region
            }

    def _search_manual_sources(self, query: str, species: str = None) -> Dict:
        """Manual data source checking when search APIs unavailable"""
        try:
            # Check known fish market data sources directly
            manual_sources = [
                {
                    'title': 'NOAA Fisheries Market Data',
                    'link': 'https://www.fisheries.noaa.gov/resource/data',
                    'snippet': 'Official NOAA fisheries market and landing data',
                    'source': 'manual_check'
                },
                {
                    'title': 'Hawaii DLNR Fish Market Reports',
                    'link': 'https://dlnr.hawaii.gov/dar/',
                    'snippet': 'Hawaii Department of Land and Natural Resources fishing data',
                    'source': 'manual_check'
                },
                {
                    'title': 'Pacific Fisheries Information Network',
                    'link': 'http://www.pifsc.noaa.gov/wpacfin/',
                    'snippet': 'West Pacific fisheries catch and market data',
                    'source': 'manual_check'
                }
            ]
            
            return {
                'results': manual_sources,
                'status': 'manual_sources_only',
                'query': query,
                'note': 'Using known reliable sources due to search API unavailability'
            }
            
        except Exception as e:
            return {
                'results': [],
                'status': f'error: {str(e)}',
                'query': query
            }