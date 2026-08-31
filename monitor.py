import time
import sys
from datetime import datetime
import urllib.request
import urllib.error

# Default Streamlit Cloud App URL (can be passed via CLI: python monitor.py <URL>)
DEFAULT_URL = "https://video-lecture-semantic-search-using-rag.streamlit.app"
CHECK_INTERVAL_SECONDS = 600  # Ping every 10 minutes

def ping_app(url: str):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Streamlit-KeepAlive-Monitor/1.0"}
    req = urllib.request.Request(url, headers=headers)
    
    try:
        start = time.time()
        with urllib.request.urlopen(req, timeout=30) as response:
            status = response.status
            elapsed = round((time.time() - start) * 1000, 1)
            print(f"[{timestamp}] [OK] App is AWAKE! HTTP {status} (Response time: {elapsed}ms) -> {url}")
    except urllib.error.HTTPError as e:
        print(f"[{timestamp}] [WARN] App returned HTTP {e.code} -> {url}")
    except Exception as e:
        print(f"[{timestamp}] [ERROR] Failed to reach app: {e}")

def main():
    target_url = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_URL
    print("==================================================")
    print(f"  Streamlit App 24/7 Keep-Alive Monitor Active")
    print(f"  Target URL: {target_url}")
    print(f"  Ping Interval: Every {CHECK_INTERVAL_SECONDS // 60} minutes")
    print("==================================================\n")

    while True:
        ping_app(target_url)
        time.sleep(CHECK_INTERVAL_SECONDS)

if __name__ == "__main__":
    main()
