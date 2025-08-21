
import requests
import json
from bs4 import BeautifulSoup
import re
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import pandas as pd
import time
import urllib.parse
from groq import Groq
import os

class WebSearchService:
    """Service for searching the internet and collecting data from various sources"""
    
    def __init__(self):
        self.groq_client = None
        if os.getenv("GROQ_API_KEY"):
            self.groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        
        # Headers to mimic a real browser
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Accept-Encoding': 'gzip, deflate',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1'
        }
        
        # Common fish market and price data sources
        self.fish_market_sources = {
            'globefish': 'http://www.fao.org/in-action/globefish/market-reports/',
            'seafood_source': 'https://www.seafoodsource.com/markets-pricing',
            'fish_site': 'https://www.thefish.site/market-prices/',
            'undercurrent_news': 'https://www.undercurrentnews.com/category/markets/',
            'intrafish': 'https://www.intrafish.com/markets/',
            'seafood_news': 'https://www.seafoodnews.com/Prices',
            'urner_barry': 'https://www.urnerbarry.com/seafood-price-current',
            'tridge': 'https://www.tridge.com/intelligences/fish',
            'selinawamucii': 'https://www.selinawamucii.com/insights/prices/'
        }
        
        # NOAA and government data sources
        self.noaa_sources = {
            'fisheries_data': 'https://www.fisheries.noaa.gov/resources/data',
            'feat_system': 'https://apps-pifsc.fisheries.noaa.gov/FEAT/',
            'coastwatch': 'https://coastwatch.noaa.gov/',
            'erddap': 'https://coastwatch.pfeg.noaa.gov/erddap/',
            'data_gov': 'https://catalog.data.gov/dataset?tags=fisheries'
        }
    
    def search_for_fish_prices(self, species: str, location: str = "hawaii") -> Dict[str, Any]:
        """Search the internet for current fish prices"""
        search_results = {}
        
        # Create search queries
        queries = [
            f"{species} fish price {location} market auction",
            f"{species} seafood wholesale price today",
            f"hawaii {species} auction price current",
            f"{species} fish market price per pound",
            f"commercial {species} price {location} fishing"
        ]
        
        for i, query in enumerate(queries):
            try:
                print(f"Searching: {query}")
                results = self._web_search(query)
                search_results[f"query_{i+1}"] = results
                time.sleep(1)  # Rate limiting
            except Exception as e:
                print(f"Search failed for '{query}': {str(e)}")
                continue
        
        # Extract price data from results
        price_data = self._extract_price_data(search_results, species)
        
        return {
            'species': species,
            'location': location,
            'search_timestamp': datetime.now().isoformat(),
            'price_data': price_data,
            'sources_searched': len(search_results),
            'raw_results': search_results
        }
    
    def _web_search(self, query: str) -> List[Dict]:
        """Perform web search using multiple methods"""
        results = []
        
        # Method 1: DuckDuckGo Instant Answer API
        try:
            results.extend(self._duckduckgo_search(query))
        except Exception as e:
            print(f"DuckDuckGo search failed: {str(e)}")
        
        # Method 2: Direct source scraping
        try:
            results.extend(self._scrape_fish_market_sources(query))
        except Exception as e:
            print(f"Direct source scraping failed: {str(e)}")
        
        # Method 3: News and market report search
        try:
            results.extend(self._search_market_reports(query))
        except Exception as e:
            print(f"Market report search failed: {str(e)}")
        
        return results
    
    def _duckduckgo_search(self, query: str) -> List[Dict]:
        """Search using DuckDuckGo API"""
        try:
            # DuckDuckGo Instant Answer API
            encoded_query = urllib.parse.quote_plus(query)
            url = f"https://api.duckduckgo.com/?q={encoded_query}&format=json&no_html=1&skip_disambig=1"
            
            response = requests.get(url, headers=self.headers, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                results = []
                
                # Extract relevant results
                if data.get('RelatedTopics'):
                    for topic in data['RelatedTopics'][:5]:
                        if isinstance(topic, dict) and 'Text' in topic:
                            results.append({
                                'source': 'duckduckgo',
                                'title': topic.get('Text', '')[:100],
                                'url': topic.get('FirstURL', ''),
                                'snippet': topic.get('Text', ''),
                                'method': 'api'
                            })
                
                return results
            
        except Exception as e:
            print(f"DuckDuckGo API error: {str(e)}")
        
        return []
    
    def _scrape_fish_market_sources(self, query: str) -> List[Dict]:
        """Scrape specific fish market sources"""
        results = []
        
        for source_name, base_url in self.fish_market_sources.items():
            try:
                print(f"  Checking {source_name}...")
                
                response = requests.get(base_url, headers=self.headers, timeout=15)
                
                if response.status_code == 200:
                    soup = BeautifulSoup(response.text, 'html.parser')
                    
                    # Look for price-related content
                    price_elements = soup.find_all(text=re.compile(r'\$\d+\.?\d*', re.I))
                    fish_elements = soup.find_all(text=re.compile(r'tuna|mahi|marlin|opah|fish', re.I))
                    
                    if price_elements or fish_elements:
                        results.append({
                            'source': source_name,
                            'url': base_url,
                            'title': soup.title.string if soup.title else source_name,
                            'prices_found': len(price_elements),
                            'fish_mentions': len(fish_elements),
                            'content_preview': ' '.join([elem.strip() for elem in price_elements[:3]]),
                            'method': 'scraping'
                        })
                
                time.sleep(2)  # Rate limiting
                
            except Exception as e:
                print(f"  Error scraping {source_name}: {str(e)}")
                continue
        
        return results
    
    def _search_market_reports(self, query: str) -> List[Dict]:
        """Search for market reports and news"""
        results = []
        
        # Search news aggregators and market report sites
        news_sources = [
            'https://news.google.com/rss/search?q=',
            'https://www.seafoodnews.com/',
            'https://www.intrafish.com/'
        ]
        
        for source in news_sources[:2]:  # Limit to avoid rate limiting
            try:
                if 'google.com' in source:
                    search_url = source + urllib.parse.quote_plus(query + " fish market price")
                else:
                    search_url = source
                
                response = requests.get(search_url, headers=self.headers, timeout=10)
                
                if response.status_code == 200:
                    soup = BeautifulSoup(response.text, 'html.parser')
                    
                    # Extract article titles and links
                    articles = soup.find_all(['article', 'div'], class_=re.compile(r'article|post|news', re.I))[:3]
                    
                    for article in articles:
                        title = article.find(['h1', 'h2', 'h3', 'h4'])
                        link = article.find('a')
                        
                        if title and link:
                            results.append({
                                'source': 'market_news',
                                'title': title.get_text().strip()[:100],
                                'url': link.get('href', ''),
                                'snippet': article.get_text().strip()[:200],
                                'method': 'news_search'
                            })
                
                time.sleep(1)
                
            except Exception as e:
                print(f"  News search error for {source}: {str(e)}")
                continue
        
        return results
    
    def _extract_price_data(self, search_results: Dict, species: str) -> Dict:
        """Extract and analyze price data from search results"""
        prices_found = []
        sources_with_prices = []
        
        for query_key, results in search_results.items():
            for result in results:
                # Look for price patterns in text
                text = f"{result.get('title', '')} {result.get('snippet', '')} {result.get('content_preview', '')}"
                
                # Price extraction patterns
                price_patterns = [
                    r'\$(\d+\.?\d*)\s*(?:per\s*)?(?:lb|pound|kg)',
                    r'(\d+\.?\d*)\s*USD\s*(?:per\s*)?(?:lb|pound)',
                    r'price[:\s]*\$?(\d+\.?\d*)',
                    r'(\d+\.?\d*)\s*dollars?\s*(?:per\s*)?(?:lb|pound)'
                ]
                
                for pattern in price_patterns:
                    matches = re.findall(pattern, text, re.I)
                    for match in matches:
                        try:
                            price = float(match)
                            if 1.0 <= price <= 100.0:  # Reasonable price range
                                prices_found.append({
                                    'price': price,
                                    'source': result.get('source', 'unknown'),
                                    'url': result.get('url', ''),
                                    'context': text[:100]
                                })
                                sources_with_prices.append(result.get('source', 'unknown'))
                        except ValueError:
                            continue
        
        # Calculate statistics
        price_values = [p['price'] for p in prices_found]
        
        analysis = {
            'prices_found': len(prices_found),
            'unique_sources': len(set(sources_with_prices)),
            'price_range': {
                'min': min(price_values) if price_values else None,
                'max': max(price_values) if price_values else None,
                'avg': sum(price_values) / len(price_values) if price_values else None
            },
            'individual_prices': prices_found,
            'confidence': self._calculate_confidence(prices_found),
            'last_updated': datetime.now().isoformat()
        }
        
        return analysis
    
    def _calculate_confidence(self, prices_found: List[Dict]) -> str:
        """Calculate confidence level based on price data quality"""
        if len(prices_found) >= 5:
            return "High"
        elif len(prices_found) >= 3:
            return "Medium"
        elif len(prices_found) >= 1:
            return "Low"
        else:
            return "None"
    
    def search_weather_data(self, location: str = "hawaii") -> Dict:
        """Search for current weather and ocean conditions"""
        weather_results = {}
        
        # Weather search queries
        weather_queries = [
            f"{location} ocean conditions fishing weather",
            f"hawaii sea surface temperature current",
            f"pacific ocean conditions {location} fishing",
            f"hawaii weather marine forecast today"
        ]
        
        for query in weather_queries:
            try:
                results = self._web_search(query)
                weather_data = self._extract_weather_data(results)
                weather_results[query] = weather_data
                time.sleep(1)
            except Exception as e:
                print(f"Weather search failed: {str(e)}")
        
        return {
            'location': location,
            'weather_data': weather_results,
            'search_timestamp': datetime.now().isoformat()
        }
    
    def _extract_weather_data(self, search_results: List[Dict]) -> Dict:
        """Extract weather and ocean data from search results"""
        weather_data = {
            'temperature': None,
            'wind_speed': None,
            'wave_height': None,
            'conditions': None
        }
        
        for result in search_results:
            text = f"{result.get('title', '')} {result.get('snippet', '')}"
            
            # Temperature extraction
            temp_match = re.search(r'(\d+\.?\d*)[°\s]*[FCfc]', text)
            if temp_match:
                weather_data['temperature'] = float(temp_match.group(1))
            
            # Wind speed extraction
            wind_match = re.search(r'wind[:\s]*(\d+\.?\d*)\s*(?:mph|knots|kts)', text, re.I)
            if wind_match:
                weather_data['wind_speed'] = float(wind_match.group(1))
            
            # Wave height extraction
            wave_match = re.search(r'wave[s]?[:\s]*(\d+\.?\d*)\s*(?:ft|feet|m)', text, re.I)
            if wave_match:
                weather_data['wave_height'] = float(wave_match.group(1))
        
        return weather_data
    
    def ai_analyze_search_results(self, search_data: Dict, query_context: str) -> str:
        """Use AI to analyze and summarize search results"""
        if not self.groq_client:
            return "AI analysis unavailable - no API key"
        
        try:
            # Prepare data for AI analysis
            analysis_prompt = f"""
            Analyze the following fish market search results and provide insights:
            
            Context: {query_context}
            
            Search Data Summary:
            - Species: {search_data.get('species', 'Unknown')}
            - Prices found: {search_data.get('price_data', {}).get('prices_found', 0)}
            - Sources: {search_data.get('sources_searched', 0)}
            - Price range: {search_data.get('price_data', {}).get('price_range', {})}
            
            Raw search results (first 3):
            {json.dumps(list(search_data.get('raw_results', {}).values())[:3], indent=2)}
            
            Please provide:
            1. Current market insights for this fish species
            2. Price trend analysis based on the data found
            3. Market conditions assessment
            4. Recommendations for buyers
            5. Data reliability assessment
            
            Keep the analysis concise but informative.
            """
            
            response = self.groq_client.chat.completions.create(
                messages=[{
                    "role": "user",
                    "content": analysis_prompt
                }],
                model="llama3-8b-8192",
                temperature=0.3,
                max_tokens=1000
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            return f"AI analysis error: {str(e)}"
    
    def comprehensive_data_search(self, species: str, location: str = "hawaii") -> Dict:
        """Perform comprehensive search across all data sources"""
        print(f"🔍 Starting comprehensive search for {species} in {location}")
        
        # Search for price data
        price_data = self.search_for_fish_prices(species, location)
        
        # Search for weather data
        weather_data = self.search_weather_data(location)
        
        # Search for market reports
        market_queries = [
            f"{species} market report {location}",
            f"{species} fishing industry news",
            f"hawaii fish auction {species} trends"
        ]
        
        market_reports = {}
        for query in market_queries:
            try:
                results = self._web_search(query)
                market_reports[query] = results
            except Exception as e:
                print(f"Market search failed: {str(e)}")
        
        # AI analysis of all collected data
        context = f"Comprehensive market analysis for {species} fish in {location}"
        ai_insights = self.ai_analyze_search_results(price_data, context)
        
        comprehensive_results = {
            'species': species,
            'location': location,
            'search_timestamp': datetime.now().isoformat(),
            'price_analysis': price_data,
            'weather_conditions': weather_data,
            'market_reports': market_reports,
            'ai_insights': ai_insights,
            'data_quality': {
                'prices_confidence': price_data.get('price_data', {}).get('confidence', 'None'),
                'sources_checked': price_data.get('sources_searched', 0),
                'total_results': sum(len(results) for results in market_reports.values())
            }
        }
        
        print(f"✅ Search completed: {comprehensive_results['data_quality']['sources_checked']} sources checked")
        
        return comprehensive_results
    
    def save_search_results(self, results: Dict, filename: str = None):
        """Save search results to file"""
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            species = results.get('species', 'unknown').replace(' ', '_')
            filename = f"data/search_results_{species}_{timestamp}.json"
        
        try:
            os.makedirs(os.path.dirname(filename), exist_ok=True)
            with open(filename, 'w') as f:
                json.dump(results, f, indent=2, default=str)
            print(f"Search results saved to: {filename}")
            return filename
        except Exception as e:
            print(f"Error saving search results: {str(e)}")
            return None

def main():
    """Test the web search service"""
    search_service = WebSearchService()
    
    # Test comprehensive search
    results = search_service.comprehensive_data_search("yellowfin tuna", "hawaii")
    
    # Save results
    search_service.save_search_results(results)
    
    # Print summary
    print("\n📊 SEARCH SUMMARY:")
    print(f"Species: {results['species']}")
    print(f"Prices found: {results['price_analysis']['price_data']['prices_found']}")
    print(f"Price range: {results['price_analysis']['price_data']['price_range']}")
    print(f"Confidence: {results['data_quality']['prices_confidence']}")
    print(f"\n🤖 AI Insights:")
    print(results['ai_insights'][:300] + "..." if len(results['ai_insights']) > 300 else results['ai_insights'])

if __name__ == "__main__":
    main()
