
import requests
import pandas as pd
import json
from bs4 import BeautifulSoup
import re
from datetime import datetime, timedelta
import sqlite3
import time
from typing import Dict, List, Optional

class DLNRHawaiiIntegration:
    """Integration with Hawaii Department of Land and Natural Resources fishing data"""
    
    def __init__(self):
        self.base_urls = {
            'commercial_fishing': 'https://dlnr.hawaii.gov/dar/fishing/commercial-fishing/',
            'dealer_reports': 'https://dlnr.ehawaii.gov/odr/',
            'catch_statistics': 'https://dlnr.hawaii.gov/dar/fishing/commercial-fishing/commercial-fisheries-statistics/'
        }
        self.db_path = "fish_auction.db"
        
    def check_data_availability(self) -> Dict:
        """Check availability of DLNR Hawaii data sources"""
        results = {}
        
        for source_name, url in self.base_urls.items():
            try:
                response = requests.get(url, timeout=15)
                
                if response.status_code == 200:
                    content = response.text
                    soup = BeautifulSoup(content, 'html.parser')
                    
                    # Look for data files and reports
                    data_links = self._extract_data_links(soup, url)
                    
                    results[source_name] = {
                        'status': 'Accessible',
                        'url': url,
                        'data_links_found': len(data_links),
                        'data_links': data_links[:10],  # Top 10 links
                        'last_checked': datetime.now().isoformat()
                    }
                else:
                    results[source_name] = {
                        'status': f'HTTP {response.status_code}',
                        'url': url,
                        'accessible': False
                    }
                    
            except Exception as e:
                results[source_name] = {
                    'status': 'Connection Failed',
                    'error': str(e),
                    'url': url,
                    'accessible': False
                }
        
        return results
    
    def _extract_data_links(self, soup: BeautifulSoup, base_url: str) -> List[Dict]:
        """Extract potential data file links from DLNR pages"""
        data_links = []
        
        # Look for common data file patterns
        for link in soup.find_all('a', href=True):
            href = link['href']
            text = link.get_text().strip().lower()
            
            # Check for data files
            if any(ext in href.lower() for ext in ['.pdf', '.xlsx', '.xls', '.csv']):
                if any(term in text for term in ['report', 'data', 'statistics', 'catch', 'commercial', 'fishery']):
                    full_url = href if href.startswith('http') else f"{base_url.rstrip('/')}/{href.lstrip('/')}"
                    
                    data_links.append({
                        'text': link.get_text().strip(),
                        'url': full_url,
                        'file_type': self._get_file_type(href),
                        'relevance_score': self._calculate_relevance(text)
                    })
        
        # Sort by relevance
        data_links.sort(key=lambda x: x['relevance_score'], reverse=True)
        return data_links
    
    def _get_file_type(self, url: str) -> str:
        """Determine file type from URL"""
        if '.pdf' in url.lower():
            return 'PDF'
        elif '.xlsx' in url.lower():
            return 'Excel (XLSX)'
        elif '.xls' in url.lower():
            return 'Excel (XLS)'
        elif '.csv' in url.lower():
            return 'CSV'
        else:
            return 'Unknown'
    
    def _calculate_relevance(self, text: str) -> int:
        """Calculate relevance score for data links"""
        score = 0
        
        high_value_terms = ['commercial catch', 'fish prices', 'auction', 'dealer report', 'statistics']
        medium_value_terms = ['fishery', 'commercial', 'data', 'report', 'catch']
        low_value_terms = ['hawaii', 'fishing', 'marine']
        
        text_lower = text.lower()
        
        for term in high_value_terms:
            if term in text_lower:
                score += 10
        
        for term in medium_value_terms:
            if term in text_lower:
                score += 5
        
        for term in low_value_terms:
            if term in text_lower:
                score += 1
        
        return score
    
    def get_commercial_fisheries_data(self) -> Dict:
        """Get Hawaii commercial fisheries statistics"""
        try:
            url = self.base_urls['commercial_fishing']
            response = requests.get(url, timeout=15)
            
            if response.status_code == 200:
                soup = BeautifulSoup(response.content, 'html.parser')
                
                # Extract statistical information from the page
                stats_data = self._extract_fisheries_statistics(soup)
                
                return {
                    'status': 'Data Retrieved',
                    'source': 'Hawaii DLNR Commercial Fisheries',
                    'url': url,
                    'data': stats_data,
                    'last_updated': datetime.now().isoformat(),
                    'data_quality': 'Official Government Source'
                }
            else:
                return {
                    'status': f'HTTP {response.status_code}',
                    'source': 'Hawaii DLNR Commercial Fisheries',
                    'url': url
                }
                
        except Exception as e:
            return {
                'status': 'Error',
                'error': str(e),
                'source': 'Hawaii DLNR Commercial Fisheries'
            }
    
    def _extract_fisheries_statistics(self, soup: BeautifulSoup) -> Dict:
        """Extract fisheries statistics from DLNR pages"""
        stats = {}
        
        # Look for statistical tables and data
        tables = soup.find_all('table')
        for table in tables:
            rows = table.find_all('tr')
            for row in rows:
                cells = row.find_all(['td', 'th'])
                if len(cells) >= 2:
                    key = cells[0].get_text().strip()
                    value = cells[1].get_text().strip()
                    
                    # Extract numerical data
                    if any(term in key.lower() for term in ['catch', 'landing', 'volume', 'weight']):
                        stats[key] = value
        
        # Look for downloadable data files
        file_links = []
        for link in soup.find_all('a', href=True):
            if any(ext in link['href'].lower() for ext in ['.xlsx', '.csv', '.pdf']):
                file_links.append({
                    'title': link.get_text().strip(),
                    'url': link['href']
                })
        
        stats['downloadable_files'] = file_links
        return stats
    
    def download_fisheries_data(self, max_files: int = 3) -> List[Dict]:
        """Download available fisheries data files"""
        availability = self.check_data_availability()
        downloaded_files = []
        
        for source_name, source_data in availability.items():
            if source_data.get('status') == 'Accessible':
                data_links = source_data.get('data_links', [])
                
                for i, link in enumerate(data_links[:max_files]):
                    if link['file_type'] in ['CSV', 'Excel (XLSX)', 'Excel (XLS)']:
                        try:
                            downloaded_file = self._download_data_file(
                                link['url'], 
                                f"{source_name}_{i+1}", 
                                link['file_type']
                            )
                            if downloaded_file:
                                downloaded_files.append(downloaded_file)
                        except Exception as e:
                            print(f"Error downloading {link['url']}: {str(e)}")
                            continue
        
        return downloaded_files
    
    def _download_data_file(self, url: str, filename_base: str, file_type: str) -> Optional[Dict]:
        """Download a data file from DLNR"""
        try:
            response = requests.get(url, timeout=60)
            
            if response.status_code == 200:
                # Determine file extension
                if 'CSV' in file_type:
                    ext = 'csv'
                elif 'XLSX' in file_type:
                    ext = 'xlsx'
                elif 'XLS' in file_type:
                    ext = 'xls'
                else:
                    ext = 'dat'
                
                filename = f"data/dlnr_{filename_base}_{datetime.now().strftime('%Y%m%d')}.{ext}"
                
                import os
                os.makedirs("data", exist_ok=True)
                
                with open(filename, 'wb') as f:
                    f.write(response.content)
                
                # Try to preview the data
                preview = self._preview_downloaded_file(filename, file_type)
                
                return {
                    'filename': filename,
                    'source_url': url,
                    'file_type': file_type,
                    'preview': preview,
                    'download_date': datetime.now().isoformat(),
                    'source': 'Hawaii DLNR'
                }
            
            return None
            
        except Exception as e:
            print(f"Error downloading {url}: {str(e)}")
            return None
    
    def _preview_downloaded_file(self, filename: str, file_type: str) -> Optional[Dict]:
        """Preview downloaded data file"""
        try:
            if 'CSV' in file_type:
                df = pd.read_csv(filename, nrows=5)
            elif 'Excel' in file_type:
                df = pd.read_excel(filename, nrows=5)
            else:
                return None
            
            return {
                'rows_preview': len(df),
                'columns': len(df.columns),
                'column_names': list(df.columns),
                'sample_data': df.head(3).to_dict('records') if not df.empty else []
            }
            
        except Exception as e:
            return {'error': f'Preview failed: {str(e)}'}
    
    def generate_integration_report(self) -> str:
        """Generate comprehensive report on DLNR Hawaii integration"""
        availability = self.check_data_availability()
        
        report = [
            "🏝️ HAWAII DLNR FISHERIES DATA INTEGRATION REPORT",
            "=" * 55,
            "",
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "Source: Hawaii Department of Land and Natural Resources",
            ""
        ]
        
        # Data source status
        report.extend([
            "📊 DATA SOURCE STATUS:",
            ""
        ])
        
        for source_name, data in availability.items():
            status = data.get('status', 'Unknown')
            url = data.get('url', 'N/A')
            links_found = data.get('data_links_found', 0)
            
            report.append(f"🔗 {source_name.upper().replace('_', ' ')}")
            report.append(f"   Status: {status}")
            report.append(f"   URL: {url}")
            report.append(f"   Data Links Found: {links_found}")
            
            if links_found > 0:
                report.append("   Top Data Files:")
                for link in data.get('data_links', [])[:3]:
                    report.append(f"     - {link['text']} ({link['file_type']})")
            
            report.append("")
        
        # Integration benefits
        report.extend([
            "🎯 INTEGRATION BENEFITS:",
            "",
            "1. OFFICIAL GOVERNMENT DATA:",
            "   - Authoritative source for Hawaii fisheries",
            "   - Legally compliant data usage",
            "   - High data quality and reliability",
            "",
            "2. COMMERCIAL FISHING STATISTICS:",
            "   - Actual catch and landing data",
            "   - Fleet activity reports",
            "   - Seasonal fishing patterns",
            "",
            "3. DEALER REPORTING SYSTEM:",
            "   - Real purchase and sale data",
            "   - Price information by species",
            "   - Volume and market activity",
            "",
            "4. HISTORICAL DATA ACCESS:",
            "   - Long-term trend analysis",
            "   - Seasonal pattern validation",
            "   - Market cycle identification",
            ""
        ])
        
        # Next steps
        report.extend([
            "📋 NEXT STEPS FOR IMPLEMENTATION:",
            "",
            "1. Data Download and Processing:",
            "   - Download available CSV/Excel files",
            "   - Clean and standardize data formats",
            "   - Map species names to system standards",
            "",
            "2. Database Integration:",
            "   - Create DLNR data tables",
            "   - Import historical catch and price data",
            "   - Set up automated data updates",
            "",
            "3. Prediction Model Enhancement:",
            "   - Incorporate government catch statistics",
            "   - Use official fleet activity data",
            "   - Validate against dealer reports",
            "",
            "4. System Validation:",
            "   - Compare predictions with official data",
            "   - Adjust confidence intervals",
            "   - Improve accuracy with authoritative sources",
            ""
        ])
        
        return "\n".join(report)

def main():
    """Test DLNR Hawaii integration"""
    dlnr = DLNRHawaiiIntegration()
    
    print("Testing Hawaii DLNR data integration...")
    
    # Check data availability
    availability = dlnr.check_data_availability()
    
    # Generate report
    report = dlnr.generate_integration_report()
    print(report)
    
    # Save report
    with open('dlnr_hawaii_integration_report.txt', 'w') as f:
        f.write(report)
    
    print(f"\n📄 Report saved to: dlnr_hawaii_integration_report.txt")
    
    # Try to download some data files
    print(f"\n📥 Attempting to download data files...")
    downloaded_files = dlnr.download_fisheries_data(max_files=2)
    
    if downloaded_files:
        print(f"\n✅ Downloaded {len(downloaded_files)} files:")
        for file_info in downloaded_files:
            print(f"   📁 {file_info['filename']}")
            preview = file_info.get('preview', {})
            if 'columns' in preview:
                print(f"      📊 {preview['columns']} columns, preview: {preview.get('rows_preview', 0)} rows")
    else:
        print(f"\n⚠️  No files could be downloaded automatically")
        print(f"   Manual navigation to DLNR websites may be required")

if __name__ == "__main__":
    main()
