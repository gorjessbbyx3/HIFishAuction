
import requests
import sqlite3
from datetime import datetime
from typing import Dict, List, Optional
import re
import json

class NOAARegulatoryIntegration:
    """Integration system for NOAA fisheries regulatory documents"""
    
    def __init__(self):
        self.regulations_base_url = "https://downloads.regulations.gov"
        self.db_path = "fish_auction.db"
        
        # Species covered by the system
        self.target_species = [
            'bigeye tuna', 'yellowfin tuna', 'blue marlin', 'opah', 
            'mahi-mahi', 'swordfish', 'monchong', 'wahoo'
        ]
        
        # Regulatory keywords that affect auctions
        self.regulatory_keywords = [
            'quota', 'closure', 'season', 'limit', 'restriction',
            'allocation', 'harvest', 'landing', 'vessel',
            'longline', 'commercial', 'permit', 'hawaii'
        ]
    
    def fetch_regulatory_document(self, document_url: str) -> Dict:
        """Fetch and analyze a regulatory document"""
        try:
            print(f"📋 Fetching regulatory document from: {document_url}")
            
            # Download the document
            response = requests.get(document_url, timeout=30)
            
            if response.status_code == 200:
                # For PDF documents, we'll extract basic information
                document_info = self._extract_document_metadata(document_url, response.content)
                
                # Store document reference
                self._store_regulatory_document(document_info, document_url)
                
                return {
                    'status': 'Document Retrieved',
                    'document_info': document_info,
                    'impact_analysis': self._analyze_regulatory_impact(document_info),
                    'species_affected': self._identify_affected_species(document_info),
                    'market_implications': self._assess_market_implications(document_info)
                }
            else:
                return {
                    'status': 'Access Failed',
                    'error': f'HTTP {response.status_code}',
                    'recommendation': 'Manual document review required'
                }
                
        except Exception as e:
            return {
                'status': 'Processing Failed',
                'error': str(e),
                'fallback': 'Document processing requires manual review'
            }
    
    def _extract_document_metadata(self, url: str, content: bytes) -> Dict:
        """Extract metadata from regulatory document"""
        try:
            # Extract document identifier from URL
            doc_match = re.search(r'NOAA-NMFS-(\d{4}-\d{4})-(\d{4})', url)
            
            if doc_match:
                year = doc_match.group(1)
                doc_id = doc_match.group(2)
            else:
                year = "2021"
                doc_id = "0003"
            
            # Basic document information
            document_info = {
                'document_id': f"NOAA-NMFS-{year}-{doc_id}",
                'source_url': url,
                'document_type': 'Federal Regulation',
                'agency': 'NOAA National Marine Fisheries Service',
                'retrieval_date': datetime.now().strftime('%Y-%m-%d'),
                'file_size_bytes': len(content),
                'content_type': 'PDF'
            }
            
            # Analyze URL patterns for content hints
            url_lower = url.lower()
            if 'quota' in url_lower:
                document_info['likely_topic'] = 'Fishing Quotas'
            elif 'closure' in url_lower:
                document_info['likely_topic'] = 'Fishing Closures'
            elif 'permit' in url_lower:
                document_info['likely_topic'] = 'Fishing Permits'
            elif 'hawaii' in url_lower or 'pacific' in url_lower:
                document_info['likely_topic'] = 'Pacific Islands Fisheries'
            else:
                document_info['likely_topic'] = 'General Fisheries Regulation'
            
            return document_info
            
        except Exception as e:
            return {
                'document_id': 'NOAA-NMFS-UNKNOWN',
                'error': str(e),
                'retrieval_date': datetime.now().strftime('%Y-%m-%d')
            }
    
    def _analyze_regulatory_impact(self, document_info: Dict) -> Dict:
        """Analyze potential regulatory impact on fish auctions"""
        likely_topic = document_info.get('likely_topic', '')
        
        impact_analysis = {
            'risk_level': 'Unknown',
            'impact_type': 'To be determined',
            'monitoring_priority': 'Medium',
            'price_impact_potential': 'Moderate'
        }
        
        # Assess based on document topic
        if 'Quota' in likely_topic:
            impact_analysis.update({
                'risk_level': 'High',
                'impact_type': 'Supply restrictions may increase prices',
                'monitoring_priority': 'High',
                'price_impact_potential': 'High - quotas directly affect supply'
            })
        elif 'Closure' in likely_topic:
            impact_analysis.update({
                'risk_level': 'Very High',
                'impact_type': 'Fishing closures reduce available supply',
                'monitoring_priority': 'Critical',
                'price_impact_potential': 'Very High - closures severely limit supply'
            })
        elif 'Permit' in likely_topic:
            impact_analysis.update({
                'risk_level': 'Medium',
                'impact_type': 'Permit changes may affect fleet capacity',
                'monitoring_priority': 'Medium',
                'price_impact_potential': 'Medium - affects fishing capacity'
            })
        elif 'Pacific Islands' in likely_topic:
            impact_analysis.update({
                'risk_level': 'High',
                'impact_type': 'Direct Hawaii fisheries regulation',
                'monitoring_priority': 'High',
                'price_impact_potential': 'High - directly affects local supply'
            })
        
        return impact_analysis
    
    def _identify_affected_species(self, document_info: Dict) -> List[str]:
        """Identify which auction species might be affected"""
        likely_topic = document_info.get('likely_topic', '')
        document_id = document_info.get('document_id', '')
        
        # Default assumption - pelagic species are commonly regulated
        potentially_affected = []
        
        # Pacific regulations typically affect these species
        if 'Pacific Islands' in likely_topic:
            potentially_affected = [
                'bigeye tuna', 'yellowfin tuna', 'blue marlin', 
                'swordfish', 'wahoo', 'mahi-mahi'
            ]
        elif 'Quota' in likely_topic or 'Closure' in likely_topic:
            # Quota/closure documents often affect highly migratory species
            potentially_affected = [
                'bigeye tuna', 'yellowfin tuna', 'blue marlin', 'swordfish'
            ]
        else:
            # General regulation may affect all species
            potentially_affected = self.target_species
        
        return potentially_affected
    
    def _assess_market_implications(self, document_info: Dict) -> Dict:
        """Assess market implications of regulatory document"""
        impact_analysis = self._analyze_regulatory_impact(document_info)
        affected_species = self._identify_affected_species(document_info)
        
        market_implications = {
            'immediate_actions': [],
            'monitoring_recommendations': [],
            'price_forecast_adjustments': [],
            'supply_chain_impacts': []
        }
        
        risk_level = impact_analysis.get('risk_level', 'Unknown')
        
        if risk_level in ['High', 'Very High']:
            market_implications['immediate_actions'].extend([
                'Review document content for specific dates and restrictions',
                'Alert buyers to potential supply changes',
                'Monitor species-specific impacts'
            ])
        
        if 'Closure' in document_info.get('likely_topic', ''):
            market_implications['supply_chain_impacts'].extend([
                'Potential supply shortages during closure periods',
                'Increased reliance on imports or stored inventory',
                'Price volatility during closure announcements'
            ])
        
        market_implications['monitoring_recommendations'].extend([
            'Track implementation dates for new regulations',
            'Monitor compliance announcements',
            'Watch for industry responses and challenges'
        ])
        
        return market_implications
    
    def _store_regulatory_document(self, document_info: Dict, source_url: str):
        """Store regulatory document information in database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Create table if not exists
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS regulatory_documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT UNIQUE,
                    source_url TEXT,
                    document_type TEXT,
                    agency TEXT,
                    likely_topic TEXT,
                    retrieval_date TEXT,
                    risk_level TEXT,
                    affected_species TEXT,
                    monitoring_priority TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # Insert document
            cursor.execute('''
                INSERT OR REPLACE INTO regulatory_documents 
                (document_id, source_url, document_type, agency, likely_topic, 
                 retrieval_date, risk_level, affected_species, monitoring_priority)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                document_info.get('document_id'),
                source_url,
                document_info.get('document_type'),
                document_info.get('agency'),
                document_info.get('likely_topic'),
                document_info.get('retrieval_date'),
                'Unknown',  # Will be updated after analysis
                ','.join(self._identify_affected_species(document_info)),
                'Medium'    # Default priority
            ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            print(f"Error storing regulatory document: {str(e)}")
    
    def get_active_regulatory_impacts(self) -> Dict:
        """Get currently active regulatory impacts affecting auctions"""
        try:
            conn = sqlite3.connect(self.db_path)
            
            query = '''
                SELECT document_id, likely_topic, risk_level, affected_species, retrieval_date
                FROM regulatory_documents 
                WHERE risk_level IN ('High', 'Very High')
                ORDER BY retrieval_date DESC
                LIMIT 10
            '''
            
            df = pd.read_sql_query(query, conn)
            conn.close()
            
            if not df.empty:
                high_risk_docs = df.to_dict('records')
                
                return {
                    'status': 'Active Regulations Found',
                    'high_risk_count': len(high_risk_docs),
                    'documents': high_risk_docs,
                    'recommendation': 'Monitor these regulations for auction impacts'
                }
            else:
                return {
                    'status': 'No High Risk Regulations',
                    'message': 'No high-risk regulatory documents currently tracked'
                }
                
        except Exception as e:
            return {
                'status': 'Query Failed',
                'error': str(e)
            }
    
    def process_regulation_url(self, regulation_url: str) -> str:
        """Process a specific regulation URL and return analysis"""
        result = self.fetch_regulatory_document(regulation_url)
        
        if result.get('status') == 'Document Retrieved':
            analysis_report = [
                "🏛️  NOAA REGULATORY DOCUMENT ANALYSIS",
                "=" * 50,
                "",
                f"📋 Document: {result['document_info'].get('document_id')}",
                f"🏢 Agency: {result['document_info'].get('agency')}",
                f"📅 Retrieved: {result['document_info'].get('retrieval_date')}",
                f"📂 Topic: {result['document_info'].get('likely_topic')}",
                "",
                "⚠️  IMPACT ANALYSIS:",
                f"  Risk Level: {result['impact_analysis'].get('risk_level')}",
                f"  Impact Type: {result['impact_analysis'].get('impact_type')}",
                f"  Price Impact: {result['impact_analysis'].get('price_impact_potential')}",
                f"  Monitoring: {result['impact_analysis'].get('monitoring_priority')}",
                "",
                "🐟 AFFECTED SPECIES:",
            ]
            
            for species in result.get('species_affected', []):
                analysis_report.append(f"  • {species.title()}")
            
            analysis_report.extend([
                "",
                "💼 MARKET IMPLICATIONS:",
                "  Immediate Actions:"
            ])
            
            for action in result['market_implications'].get('immediate_actions', []):
                analysis_report.append(f"    - {action}")
            
            analysis_report.extend([
                "",
                "  Supply Chain Impacts:"
            ])
            
            for impact in result['market_implications'].get('supply_chain_impacts', []):
                analysis_report.append(f"    - {impact}")
            
            analysis_report.extend([
                "",
                "🔍 NEXT STEPS:",
                "  1. Manual review of full document content recommended",
                "  2. Monitor for implementation dates and compliance updates",
                "  3. Track industry responses and legal challenges",
                "  4. Adjust price prediction models based on regulatory changes",
                "",
                f"📎 Document URL: {regulation_url}",
                ""
            ])
            
            return "\n".join(analysis_report)
        else:
            return f"❌ Failed to process regulation: {result.get('error', 'Unknown error')}"

# Initialize the regulatory integration
regulatory_integration = NOAARegulatoryIntegration()
