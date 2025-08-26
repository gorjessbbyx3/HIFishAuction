class WebSearchService:
    """Web search service for supplemental data gathering"""

    def __init__(self):
        self.enabled = False
        print("Web search service initialized in demo mode")

    def search_market_data(self, query: str, species: str = None):
        """Search for market data - placeholder implementation"""
        return {
            'results': [],
            'status': 'Demo mode - real web search not implemented',
            'query': query
        }

    def get_global_price_trends(self, species: str):
        """Get global price trends - placeholder implementation"""
        return {
            'trends': 'Demo data not available',
            'status': 'Demo mode',
            'species': species
        }

    def search_fishing_reports(self, region: str = 'Hawaii'):
        """Search for fishing reports - placeholder implementation"""
        return {
            'reports': [],
            'status': 'Demo mode',
            'region': region
        }