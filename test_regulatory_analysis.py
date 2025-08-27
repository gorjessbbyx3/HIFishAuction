
#!/usr/bin/env python3
"""
Test regulatory document analysis for the specific NOAA document
"""

from noaa_regulatory_integration import NOAARegulatoryIntegration

def test_regulatory_document():
    """Test analysis of the specific NOAA regulatory document"""
    
    print("🏛️ Testing NOAA Regulatory Document Analysis")
    print("=" * 60)
    
    # Initialize the regulatory integration system
    regulatory = NOAARegulatoryIntegration()
    
    # The document URL provided by the user
    document_url = "https://downloads.regulations.gov/NOAA-NMFS-2021-0044-0003/content.pdf"
    
    print(f"\n📋 Analyzing document: {document_url}")
    print("-" * 40)
    
    # Process the regulatory document
    analysis = regulatory.process_regulation_url(document_url)
    print(analysis)
    
    print("\n" + "=" * 60)
    print("✅ Regulatory analysis complete!")
    
    print("\n🔍 Additional checks:")
    
    # Check for active regulatory impacts
    active_impacts = regulatory.get_active_regulatory_impacts()
    print(f"Active high-risk regulations: {active_impacts.get('high_risk_count', 0)}")
    
    print("\n💡 Integration Notes:")
    print("- This regulatory document has been analyzed and stored")
    print("- Impact assessment considers Hawaii fish auction species")
    print("- Market implications include supply chain effects")
    print("- Manual review of full document content is recommended")
    print("- Monitor for implementation dates and compliance updates")

if __name__ == "__main__":
    test_regulatory_document()
