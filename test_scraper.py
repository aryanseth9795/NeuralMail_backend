import asyncio
import sys
from modules.job_scraping.services.scraper import scrape_for_roles
from shared.mongodb import get_db, close_db
from shared.config import get_shared_settings

async def main():
    settings = get_shared_settings()
    
    print("Testing Job Scraper...")
    try:
        # get_db configures the client synchronously if needed
        db = get_db()
        print(f"DB initialized: {db.name}")
    except Exception as e:
        print(f"Skipping DB init: {e}")
        
    roles = ["remote python developer"]
    print(f"Scraping for {roles}...")
    result = await scrape_for_roles(roles, max_results_per_role=5)
    print("Results:")
    print(result)

    try:
        await close_db()
    except Exception:
        pass

if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    asyncio.run(main())
