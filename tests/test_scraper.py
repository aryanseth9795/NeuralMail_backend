import pytest
from modules.job_scraping.services.scraper import normalize_jobspy_row

def test_normalize_jobspy_row():
    # Mock a pandas Series row dict
    mock_row = {
        'company': 'Tech Corp',
        'company_industry': 'Software',
        'min_amount': 100000,
        'max_amount': 150000,
        'currency': 'USD',
        'interval': 'yearly',
        'location': 'New York, NY',
        'job_type': 'Full-time',
        'emails': 'hr@techcorp.com',
        'job_url': 'https://example.com/job',
        'title': 'Senior Python Developer',
        'description': 'Description text here...',
        'site': 'linkedin'
    }
    
    result = normalize_jobspy_row(mock_row, target_role="python developer")
    
    assert result['company_name'] == 'Tech Corp'
    assert result['salary'] == '100000 - 150000 USD/yearly'
    assert result['location'] == 'New York, NY (Full-time)'
    assert result['hr_email_or_number'] == 'hr@techcorp.com'
    assert result['role'] == 'Senior Python Developer'
    assert result['search_role'] == 'python developer'
